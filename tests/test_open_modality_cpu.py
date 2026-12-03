# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for open modality registry, custom-modality regions, and cold-reload persistence."""

from __future__ import annotations

import copy
from pathlib import Path
import pytest
import torch

import omnispeed
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors import BlockDropSkip, LowRankFFNReplace, MWOPCompressor, WindowAttentionReplace
from omnispeed.core import (
    Compressor,
    ConfigValidationError,
    LayeredCache,
    Modality,
    ModalityMap,
    PlanConflictError,
    Region,
    Replace,
    RequestState,
    Skip,
    TokenPrune,
)


def test_open_modality_registry_end_to_end(tmp_path) -> None:
    """Verify dynamically registered modalities (e.g. 3D pointcloud & timeseries) across L1-L5 without core edits."""
    import pickle

    from omnispeed._runtime.dynamic import execute_ffn_skips
    from omnispeed._runtime.ffn import run_ffn_site_impl
    from omnispeed._runtime.linear_attn import _resolve_bucket_counts_and_mask
    from omnispeed._runtime.ops import (
        build_step_kv_tags,
        kv_tags_to_scope_mask_2d,
        resolve_block_skip_active_indices,
        scope_mask_2d,
    )
    from omnispeed.backbones._decode_graph_plan import kv_tags_mask_2d
    from omnispeed.backbones._packed_varlen import can_use_packed_1d_llm
    from omnispeed.compressors.probes.basic import AttnMassProbe
    from omnispeed.compressors.prune.basic import TokenMergePruner, TokenSelectPruner
    from omnispeed.compressors.prune.tome import ToMePruner
    from omnispeed.compressors.replace.low_rank_ffn import LowRankFFNReplace
    from omnispeed.compressors.replace.window import WindowAttentionReplace
    from omnispeed.core.modality import (
        CUSTOM_MODALITY_START,
        _modality_registry_scope,
        is_media_modality,
        modality_from_code,
        modality_name,
        resolve_target_modalities,
    )
    from omnispeed.core.compressor import SiteBinding
    from omnispeed.core.regions import region_overlap_2d, region_overlap_3d, scope_atoms
    from omnispeed.core.state import RequestState, SiteContext
    from omnispeed.core.types import ActionEffectSpec, Region, Skip

    with _modality_registry_scope():
        pc = omnispeed.register_modality("PointCloud")
        ts = omnispeed.register_modality("timeseries")
        assert omnispeed.register_modality("pointcloud") == pc
        assert omnispeed.register_modality("vision") == Modality.VISION
        assert int(pc) >= CUSTOM_MODALITY_START and int(ts) >= CUSTOM_MODALITY_START and pc != ts
        assert pc.scope_name == "pointcloud" and pc.name == "POINTCLOUD" and pc.value == int(pc)
        assert omnispeed.get_modality("PointCloud") == pc and modality_name(int(pc)) == "pointcloud"
        assert modality_from_code(int(pc)) == pc
        assert is_media_modality(pc) and is_media_modality(ts) and not is_media_modality(Modality.TEXT)
        assert {"pointcloud", "timeseries"}.issubset(set(omnispeed.list_modalities(include_text=False)))
        assert pc in (resolve_target_modalities("MULTIMODAL") or ()) and ts in (resolve_target_modalities("multimodal") or ())

        # Immutability, copy/deepcopy/pickle safety, and upfront code type validation (`M-02`, `M-13`).
        assert copy.copy(pc) is pc and copy.deepcopy(pc) is pc and copy.deepcopy({pc: 4}) == {pc: 4}
        assert pickle.loads(pickle.dumps(pc)) == pc
        with pytest.raises(AttributeError):
            pc.value = 99  # type: ignore[misc]
        with pytest.raises(AttributeError):
            pc.name = "hacked"  # type: ignore[misc]
        for bad_name in ("all", "bad-name!"):
            with pytest.raises(ConfigValidationError):
                omnispeed.register_modality(bad_name)
        for bad_code in (int(pc) + 1, 16.9, "16", True):
            with pytest.raises(ConfigValidationError):
                omnispeed.register_modality("pointcloud", code=bad_code)  # type: ignore[arg-type]
        with pytest.raises(ConfigValidationError):
            omnispeed.register_modality("vision", code=2.5)  # type: ignore[arg-type]

        # 1. Case-normalized Region & overlap algebra (`M-06`).
        r_pc = Region(target="attn", heads=(0, 1), query_scope="PointCloud", kv_scope=ts.name)
        r_ts = Region(target="attn", heads=(0, 1), query_scope="timeseries", kv_scope=pc.name)
        r_all = Region(target="attn", heads=(0, 1), query_scope="all", kv_scope="all")
        assert r_pc.query_scope == "pointcloud" and r_pc.kv_scope == "timeseries"
        assert scope_atoms("PointCloud") == frozenset({"pointcloud"})
        assert not region_overlap_3d(r_pc, r_ts, num_heads=4)
        assert region_overlap_3d(r_pc, r_all, num_heads=4)
        assert not region_overlap_2d(
            Region(target="ffn", token_scope="pointcloud", channels=(0, 1)),
            Region(target="ffn", token_scope="timeseries", channels=(0, 1)),
            width=8,
            is_attn=False,
        )

        # 2. ModalityMap (with 3D coords + shared media_id=0 across pc & ts + SYSTEM + post-media TEXT) & KV int8 tags.
        # Layout: [SYSTEM, PC, PC, PC, PC, TS, TS, TEXT(post_media)]
        n = 8
        mods = torch.tensor(
            [int(Modality.SYSTEM), int(pc), int(pc), int(pc), int(pc), int(ts), int(ts), int(Modality.TEXT)],
            dtype=torch.int8,
        )
        coords_3d = torch.arange(3 * n, dtype=torch.float32).view(3, n)
        mmap = ModalityMap(
            domain="llm", version=0, layout="padded_3d", batch_size=1, seq_len=n,
            sample_id=torch.zeros(n, dtype=torch.int64),
            media_id=torch.tensor([-1, 0, 0, 0, 0, 0, 0, -1], dtype=torch.int64),
            chunk_id=torch.zeros(n, dtype=torch.int64),
            modality=mods,
            valid_mask=torch.ones(n, dtype=torch.bool),
            protected=torch.tensor([True, False, False, False, False, False, False, True], dtype=torch.bool),
            native_coords=coords_3d,
            mass=torch.ones(n, dtype=torch.float32),
            host_valid_count=n, host_protected_count=2,
            host_modality_counts={Modality.SYSTEM: 1, Modality.TEXT: 1, pc: 4, ts: 2},
            host_unprotected_modality_counts={Modality.SYSTEM: 0, Modality.TEXT: 0, pc: 4, ts: 2},
            host_sample_valid_counts=(n,),
            host_sample_modality_counts=({Modality.SYSTEM: 1, Modality.TEXT: 1, pc: 4, ts: 2},),
            host_sample_unprotected_modality_counts=({Modality.SYSTEM: 0, Modality.TEXT: 0, pc: 4, ts: 2},),
        )
        req = RequestState(phase="prefill")
        assert scope_mask_2d(req, mmap, "TEXT", 1, n, torch.device("cpu")).tolist() == [[True, False, False, False, False, False, False, True]]
        assert scope_mask_2d(req, mmap, "PointCloud", 1, n, torch.device("cpu")).tolist() == [[False, True, True, True, True, False, False, False]]
        assert scope_mask_2d(req, mmap, "timeseries", 1, n, torch.device("cpu")).tolist() == [[False, False, False, False, False, True, True, False]]
        assert scope_mask_2d(req, mmap, "post_media_text", 1, n, torch.device("cpu")).tolist() == [[False, False, False, False, False, False, False, True]]
        assert scope_mask_2d(req, mmap, "post_vision_text", 1, n, torch.device("cpu")).tolist() == [[False] * n]

        tags = build_step_kv_tags(req, mmap, n, torch.device("cpu"))
        assert kv_tags_to_scope_mask_2d(tags, "PointCloud", torch.device("cpu")).tolist() == [[False, True, True, True, True, False, False, False]]
        assert kv_tags_to_scope_mask_2d(tags, "timeseries", torch.device("cpu")).tolist() == [[False, False, False, False, False, True, True, False]]
        assert kv_tags_to_scope_mask_2d(tags, "post_media_text", torch.device("cpu")).tolist() == [[False, False, False, False, False, False, False, True]]
        assert torch.equal(kv_tags_mask_2d(tags, "PointCloud"), kv_tags_to_scope_mask_2d(tags, "pointcloud", torch.device("cpu")))
        with pytest.raises(ConfigValidationError):
            kv_tags_mask_2d(tags, "no_such_modality")

        # 3. Block Skip, GDN buckets, Select/Merge/ToMe (strict modality isolation + preserved host counts -> downstream Skip!).
        act_cnt, act_idx, mask_fallback = resolve_block_skip_active_indices(mmap, Skip(Region(target="block", token_scope="PointCloud")), n, torch.device("cpu"))
        assert not mask_fallback
        assert act_cnt == 4 and act_idx is not None and act_idx.tolist() == [0, 5, 6, 7]
        gdn_mask, gdn_cnts, _ = _resolve_bucket_counts_and_mask(req, mmap, ("PointCloud",), 1, n, torch.device("cpu"))
        assert gdn_cnts == (4,) and gdn_mask is not None and gdn_mask.tolist() == [[True, False, False, False, False, True, True, True]]

        torch.manual_seed(7)
        h = torch.randn(1, n, 16)
        ctx = SiteContext(
            site="llm.layer.0.block", timing="post", phase="prefill", call_key=("llm", 0),
            hidden=h, modality_map=mmap, request_state=req, compressor_id=0,
        )
        sel_act = TokenSelectPruner(site="llm.layer[0].block", keep_ratio=0.5, target_modality="pointcloud").on_post_site(ctx)
        assert isinstance(sel_act, TokenPrune) and sel_act.keep_indices is not None and int(sel_act.keep_indices.shape[0]) == 6
        assert sel_act.modality_counts == {Modality.SYSTEM: 1, Modality.TEXT: 1, pc: 2, ts: 2}
        mrg_act = TokenMergePruner(site="llm.layer[0].block", position_policy="anchor", merge_factor=2, target_modality="timeseries").on_post_site(ctx)
        assert isinstance(mrg_act, TokenPrune) and mrg_act.num_out == 7 and mrg_act.modality_counts == {Modality.SYSTEM: 1, Modality.TEXT: 1, pc: 4, ts: 1}
        tome_mm = ToMePruner(merge_site="llm.layer.0.block", restore_site=None, keep_ratio=0.5, target_modality="multimodal").on_post_site(ctx)
        assert isinstance(tome_mm, TokenPrune) and tome_mm.num_out == 5
        assert tome_mm.modality_counts == {Modality.SYSTEM: 1, Modality.TEXT: 1, pc: 2, ts: 1}
        assert tome_mm.src_to_dst is not None and tome_mm.weights is not None
        # Commit ToMe merge -> downstream BlockDropSkip works with exact preserved host counts (`M-05`)!
        m_after_tome, _, _ = mmap.apply_merge(
            tome_mm.src_to_dst, tome_mm.weights, num_out=tome_mm.num_out, position_policy="anchor",
            rep_indices=tome_mm.rep_indices, sample_counts=tome_mm.sample_counts,
            updated_modality_counts=tome_mm.modality_counts, updated_sample_modality_counts=tome_mm.sample_modality_counts,
        )
        assert m_after_tome.host_modality_counts == {Modality.SYSTEM: 1, Modality.TEXT: 1, pc: 2, ts: 1}
        a_cnt2, _, mask_fallback = resolve_block_skip_active_indices(m_after_tome, Skip(Region(target="block", token_scope="pointcloud")), 5, torch.device("cpu"))
        assert not mask_fallback
        assert a_cnt2 == 3

        # 4. Real TinyLLM end-to-end: bind guards (`M-09`, `M-11`), dual-modality LowRankFFNReplace (`M-01`),
        #    cached custom-modality execute_ffn_skips (`M-12`), Decode-only post_media_text (`M-04`), MWOP & Probe (`M-14`).
        cfg_t = TinyLLMConfig(vocab_size=64, hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        mdl = TinyLLM(cfg_t).eval()
        spec_m = omnispeed.get_model_spec(mdl)
        ok_pk, _ = can_use_packed_1d_llm(omnispeed.bind(spec_m, [BlockDropSkip(site="llm.layer[0].block", token_scope="pointcloud")]))
        assert not ok_pk

        class _SysFFNSkip(Compressor):
            def bindings(self, spec):
                act = Skip(Region(target="ffn", token_scope="system", channels=(0, 1)))
                return (SiteBinding(site="llm.layer.0.ffn", timing="pre", phases=("prefill",), static_actions=(act,), declared_effects=(ActionEffectSpec(action_kind="skip", target="ffn", channel_axis="ffn_channel"),)),)

        with pytest.raises(PlanConflictError):
            omnispeed.bind(spec_m, [_SysFFNSkip()])

        # Dual disjoint LowRankFFNReplace on same site (`pointcloud` rank=4 + `timeseries` rank=8) + exact forward & checkpoint cold reload!
        lr_pc = LowRankFFNReplace(layers=(0,), rank=4, token_scope="PointCloud")
        lr_ts = LowRankFFNReplace(layers=(0,), rank=8, token_scope="timeseries")
        mwop_pc = MWOPCompressor(prefill_config={"ffn_by_scope": {"pointcloud": {1: [0, 1, 2, 3]}}})
        probe_pc = AttnMassProbe(site="llm.layer[0].attn", target_modality="pointcloud")
        with omnispeed.apply(mdl, [lr_pc, lr_ts, mwop_pc, probe_pc]) as rt_mm:
            req_fwd = RequestState(phase="prefill")
            req_fwd.register_domain(mmap)
            dec0 = mdl.layers[0]
            h_f = torch.randn(1, n, 16)
            out_dual = run_ffn_site_impl(
                rt_mm, req_state=req_fwd, site="llm.layer.0.ffn", call_key=("llm", 0), hidden_states=h_f, domain="llm",
                run_native_ffn=dec0.mlp, gate_proj=dec0.mlp.gate_proj, up_proj=dec0.mlp.up_proj,
                down_proj=dec0.mlp.down_proj, act_fn=torch.nn.functional.silu, inter_size=16,
            )
            br_pc = rt_mm._prepared_state.get_operator("llm.layer.0.ffn", compressor_idx=0).op_module
            br_ts = rt_mm._prepared_state.get_operator("llm.layer.0.ffn", compressor_idx=1).op_module
            assert torch.allclose(out_dual[:, 1:5], br_pc(h_f[:, 1:5]), atol=1e-5)
            assert torch.allclose(out_dual[:, 5:7], br_ts(h_f[:, 5:7]), atol=1e-5)
            assert torch.allclose(out_dual[:, [0, 7]], dec0.mlp(h_f[:, [0, 7]]), atol=1e-5)

            # Cached custom-modality FFN channel skip on layer 1 matches exact subset FFN (`M-12`).
            dec1 = mdl.layers[1]
            out_mwop = execute_ffn_skips(
                rt_mm, req_state=req_fwd, site="llm.layer.1.ffn", hidden=h_f, domain="llm",
                skips=[Skip(Region(target="ffn", token_scope="pointcloud", channels=(0, 1, 2, 3)))],
                run_native_ffn=dec1.mlp, gate_proj=dec1.mlp.gate_proj, up_proj=dec1.mlp.up_proj,
                down_proj=dec1.mlp.down_proj, act_fn=torch.nn.functional.silu, inter_size=16, in_map=mmap,
            )
            assert torch.allclose(out_mwop[:, [0, 5, 6, 7]], dec1.mlp(h_f[:, [0, 5, 6, 7]]), atol=1e-5)
            assert not torch.allclose(out_mwop[:, 1:5], dec1.mlp(h_f[:, 1:5]), atol=1e-5)
            from omnispeed._runtime.profile import to_profile_spec

            pspec = to_profile_spec(rt_mm.plan, cfg_t.to_dict(), seq_len=32, max_new_tokens=8, fuse_projections=False)
            op_ids = {op["op_id"]: op for op in pspec["ops"]}
            assert op_ids["L0.decode.gate_proj"]["shape"]["n"] == 16 and op_ids["L1.decode.gate_proj"]["shape"]["n"] == 16

            ckpt_dir = tmp_path / "open_mod_ckpt"
            omnispeed.save_compressed(mdl, rt_mm, ckpt_dir)

        # Decode-only `post_media_text` with `kv_scope="all"` records media presence during native Prefill (`M-04`).
        win_dec = WindowAttentionReplace(layers=(0,), query_scope="post_media_text", kv_scope="all", window_size=4, phases=("decode",))
        with omnispeed.apply(mdl, [win_dec], cache_mode="dynamic") as rt_w:
            pkv_w = LayeredCache(num_layers=2, mode="dynamic")
            req_w = RequestState(phase="prefill", cache=pkv_w)
            req_w.register_domain(mmap)
            from omnispeed._runtime.attn import run_attn_site_impl

            _ = run_attn_site_impl(
                rt_w, req_state=req_w, site="llm.layer.0.attn", layer_idx=0, call_key=("llm", 0),
                hidden_states=h_f, domain="llm", run_native_attn=lambda: (h_f, None),
                past_key_values=pkv_w, use_cache=True, q_proj=mdl.layers[0].self_attn.q_proj,
                k_proj=mdl.layers[0].self_attn.k_proj, v_proj=mdl.layers[0].self_attn.v_proj,
                o_proj=mdl.layers[0].self_attn.o_proj, num_heads=4, num_kv_heads=2, head_dim=4,
                scaling=0.5, apply_rope_fn=lambda q, k: (q, k),
            )
            assert pkv_w._had_media_sample is not None and bool(pkv_w._had_media_sample[0])

    # Registry is cleanly restored outside `_modality_registry_scope()`; cold reload re-registers exact codes (`M-03`, `M-15`)!
    assert omnispeed.get_modality("pointcloud") is None
    with _modality_registry_scope():
        mdl_rel, rt_rel = omnispeed.load_compressed(ckpt_dir, model_or_cls=lambda: TinyLLM(cfg_t))
        try:
            assert omnispeed.get_modality("pointcloud") == pc and omnispeed.get_modality("timeseries") == ts
            req_rel = RequestState(phase="prefill")
            req_rel.register_domain(mmap)
            dec0_r = mdl_rel.layers[0]
            out_rel = run_ffn_site_impl(
                rt_rel, req_state=req_rel, site="llm.layer.0.ffn", call_key=("llm", 0), hidden_states=h_f, domain="llm",
                run_native_ffn=dec0_r.mlp, gate_proj=dec0_r.mlp.gate_proj, up_proj=dec0_r.mlp.up_proj,
                down_proj=dec0_r.mlp.down_proj, act_fn=torch.nn.functional.silu, inter_size=16,
            )
            assert torch.allclose(out_rel, out_dual, atol=1e-5)
        finally:
            rt_rel.remove()
        # Recipe YAML `modalities:` header works standalone too (`M-03`).
        rec_loaded = omnispeed.parse_recipe({
            "modalities": {"radar": 33},
            "compressors": [{"method": "low_rank_ffn", "layers": [0], "rank": 4, "token_scope": "radar"}],
        })
        assert len(rec_loaded) == 1 and int(omnispeed.get_modality("radar") or 0) == 33
    assert omnispeed.get_modality("radar") is None



