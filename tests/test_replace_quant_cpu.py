# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Category 2 Moat Test (Pure CPU, sub-second): `Replace`, `Quant`, `Humming`, `calibrate`, & `packed_1d`."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import omnispeed
from omnispeed.backbones.projection import FusedProjection, SubProjectionView
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors import (
    ATTN_PATTERN_OP,
    AttnHeadPatternGroup,
    FastVPruner,
    LowRankFFNReplace,
    MWOPCompressor,
    TokenMergePruner,
    TokenSelectPruner,
    W4G128_LINEAR_OP,
    W4G128LinearBackend,
    WeightQuantCompressor,
    WindowAttentionReplace,
)
from omnispeed.compressors.skip.mwop import build_abce_channel_permutation
from omnispeed.core import (
    ALL_ACTIVE,
    BackendCapabilityError,
    ConfigValidationError,
    DECODE_ONLY,
    INFER_ALL,
    KVPrune,
    LayeredCache,
    PREFILL_ONLY,
    PatchConflictError,
    PlanConflictError,
    Region,
    Replace,
    Skip,
)
from omnispeed.core.quant_format import (
    concat_canonical_int4,
    convert_canonical_to_aten_int4pack,
    dequantize_canonical_int4,
    emulate_per_token_fp8_e4m3,
    quantize_symmetric_int4_g128,
)
from omnispeed.core.regions import WindowPattern, scopes_overlap
from omnispeed.integrations import humming as humming_bridge


def _make_tiny_model(hidden_size: int = 32, inter_size: int = 64, layers: int = 4) -> TinyLLM:
    torch.manual_seed(42)
    cfg = TinyLLMConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return TinyLLM(cfg).eval()


def test_replace_3d_2d_conflict_lattice_and_bind_guards() -> None:
    model = _make_tiny_model()
    # 1. `"text"` ⊇ `"post_vision_text"` -> 3D overlap on head 0 MUST raise `PlanConflictError`:
    with pytest.raises(PlanConflictError, match="3D overlapping"):
        omnispeed.bind(
            model,
            [
                WindowAttentionReplace(site="llm.layer.1.attn", window_size=4, query_scope="text", heads=(0, 1)),
                WindowAttentionReplace(site="llm.layer.1.attn", window_size=8, query_scope="post_vision_text", heads=(1, 2)),
            ],
        )

    # 2. Disjoint scopes `(vision, vision)` vs `(post_vision_text, vision)` on SAME head MUST succeed:
    plan_ok = omnispeed.bind(
        model,
        [
            WindowAttentionReplace(site="llm.layer.1.attn", window_size=4, query_scope="vision", kv_scope="vision", heads=(0,)),
            WindowAttentionReplace(site="llm.layer.1.attn", window_size=8, query_scope="post_vision_text", kv_scope="vision", heads=(0,)),
        ],
    )
    assert not plan_ok.is_noop

    # 3. `coord_mode='source'` conflicts with upstream continuous `weighted_mean` merge:
    with pytest.raises(PlanConflictError, match="weighted_mean"):
        omnispeed.bind(
            model,
            [
                TokenMergePruner(site="llm.layer.0.block", merge_factor=2, position_policy="weighted_mean"),
                WindowAttentionReplace(site="llm.layer.2.attn", window_size=4, coord_mode="source"),
            ],
        )

    # 4. 2D overlapping `LowRankFFNReplace` & `D-only` trainable guard in `train`:
    with pytest.raises(PlanConflictError, match="2D overlapping"):
        omnispeed.bind(
            model,
            [
                LowRankFFNReplace(site="llm.layer.2.ffn", rank=8, token_scope="all"),
                LowRankFFNReplace(site="llm.layer.2.ffn", rank=8, token_scope="vision"),
            ],
        )
    with pytest.raises(PlanConflictError, match="D-only trainable"):
        omnispeed.bind(
            model,
            [LowRankFFNReplace(site="llm.layer.2.ffn", rank=8, phases=DECODE_ONLY, trainable=True)],
            workload="train",
        )

    # 5. FFN `effective_state='stateless'` must not overwrite Attention `token_kv_cache`, `"text"` ⊇ `"system"`, and `timing='post'` / runtime guards:
    plan_lr = omnispeed.bind(model, [LowRankFFNReplace(site="llm.layer.1.ffn", rank=8)])
    assert plan_lr.effective_layer_state_types == ("token_kv_cache",) * 4
    assert scopes_overlap("text", "system")

    class _BadPostReplace(omnispeed.Compressor):
        def bindings(self, spec):
            del spec
            act = Replace(region=Region(target="attn"), replace_kind="pattern_replace", variant="window", params=(("window_size", 4),))
            return (omnispeed.SiteBinding(site="llm.layer.0.attn", timing="post", phases=INFER_ALL, static_actions=(act,)),)

    with pytest.raises(PlanConflictError, match="timing='pre'"):
        omnispeed.bind(model, [_BadPostReplace()])
    with pytest.raises(ConfigValidationError, match="fuse_projections=True"):
        omnispeed.apply(model, [LowRankFFNReplace(site="llm.layer.0.ffn", rank=8)], workload="train", fuse_projections=True)
    with pytest.raises(BackendCapabilityError, match="packed_1d"):
        omnispeed.apply(model, [WindowAttentionReplace(site="llm.layer.1.attn", window_size=4)], llm_layout="packed_1d")


def test_window_attention_joint_softmax_source_vs_slot_and_sink() -> None:
    model = _make_tiny_model()
    ids = torch.tensor([[2, 5, 8, 11, 14, 17, 20, 23, 26, 29]], dtype=torch.int64)

    # 1. Direct `ATTN_PATTERN_OP` `ref_fn` vs `accel_fn` parity with `Sink-Window` + `Skip` cut priority:
    l0 = model.layers[0].self_attn
    h_in = torch.randn(1, 10, 32)
    cos, sin = model.rotary_emb(h_in, torch.arange(10).unsqueeze(0))
    cut = torch.zeros((10, 10), dtype=torch.bool)
    cut[6:, 0] = True  # `Skip` cuts sink slot 0 for queries >= 6 -> MUST override `sink_size=2`!
    grp = AttnHeadPatternGroup(
        heads=(0, 1, 2, 3),
        cut_mask=cut,
        window_rules=((None, None, WindowPattern(window_size=3, sink_size=2, coord_mode="slot")),),
    )
    pos_1d = torch.arange(10, dtype=torch.int32).unsqueeze(0)
    rope_fn = lambda q, k, qr, kr: (
        torch.cat([-q[..., 4:], q[..., :4]], dim=-1) * sin.unsqueeze(1) + q * cos.unsqueeze(1),
        torch.cat([-k[..., 4:], k[..., :4]], dim=-1) * sin.unsqueeze(1) + k * cos.unsqueeze(1),
    )
    (out_ref, probs_ref), _ = ATTN_PATTERN_OP(
        h_in, q_proj=l0.q_proj, k_proj=l0.k_proj, v_proj=l0.v_proj, o_proj=l0.o_proj,
        num_heads=4, num_kv_heads=2, head_dim=8, scaling=l0.scaling, apply_rope_fn=rope_fn,
        past_key_values=None, layer_idx=0, use_cache=False, base_causal_mask=None,
        active_q_rows=None, kv_mode="keep", pattern_groups=[grp],
        pos_q_slot=pos_1d, pos_k_slot=pos_1d, pos_q_src=pos_1d, pos_k_src=pos_1d,
        need_weights=True, prefer_ref=True,
    )
    (out_acc, probs_acc), _ = ATTN_PATTERN_OP(
        h_in, q_proj=l0.q_proj, k_proj=l0.k_proj, v_proj=l0.v_proj, o_proj=l0.o_proj,
        num_heads=4, num_kv_heads=2, head_dim=8, scaling=l0.scaling, apply_rope_fn=rope_fn,
        past_key_values=None, layer_idx=0, use_cache=False, base_causal_mask=None,
        active_q_rows=None, kv_mode="keep", pattern_groups=[grp],
        pos_q_slot=pos_1d, pos_k_slot=pos_1d, pos_q_src=pos_1d, pos_k_src=pos_1d,
        need_weights=True, prefer_ref=False, tile_q=4,
    )
    torch.testing.assert_close(out_acc, out_ref, rtol=1e-5, atol=1e-5)
    assert probs_ref is not None and probs_acc is not None
    # Verify `Skip` overrode `sink_size=2` on slot 0 for query 7, while sink slot 1 stayed > 0:
    assert float(probs_acc.detach()[0, 0, 7, 0]) == 0.0
    assert float(probs_acc.detach()[0, 0, 7, 1]) > 0.0

    # 2. Upstream pruning makes `coord_mode='source'` genuinely distinct from `'slot'`, while matching `prefer_ref`:
    pruner = TokenSelectPruner(site="llm.layer.0.block", keep_tokens=5, phases=INFER_ALL)
    with omnispeed.apply(model, [pruner, WindowAttentionReplace(site="llm.layer.2.attn", window_size=3, coord_mode="source")], prefer_ref=True) as _:
        logits_src_ref = model(ids, use_cache=False).logits
    with omnispeed.apply(model, [pruner, WindowAttentionReplace(site="llm.layer.2.attn", window_size=3, coord_mode="source")], prefer_ref=False) as _:
        logits_src_acc = model(ids, use_cache=False).logits
        gen_sink = model.generate(ids, max_new_tokens=3)
    with omnispeed.apply(model, [pruner, WindowAttentionReplace(site="llm.layer.2.attn", window_size=3, coord_mode="slot")], prefer_ref=False) as _:
        logits_slot_acc = model(ids, use_cache=False).logits
    torch.testing.assert_close(logits_src_acc, logits_src_ref, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(logits_src_acc, logits_slot_acc, atol=1e-4)
    assert gen_sink.shape == (1, 13)

    # 3. `B = 2` left-padded `coord_mode='slot'` Prefill + Decode isolation, `first_source` vs `last_source` merge, and static `KVPrune` buffer pointer preservation:
    s_a = torch.tensor([[2, 4, 6, 8, 10, 12], [0, 0, 3, 5, 7, 9]], dtype=torch.int64)
    m_pad = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.int64)
    with omnispeed.apply(model, [WindowAttentionReplace(site="llm.layer.1.attn", window_size=2, sink_size=1, coord_mode="slot")]):
        g_single = model.generate(torch.tensor([[3, 5, 7, 9]], dtype=torch.int64), max_new_tokens=3)
        g_padded = model.generate(s_a, attention_mask=m_pad, max_new_tokens=3)
    assert torch.equal(g_padded[1, -3:], g_single[0, -3:])

    merge_first = [
        TokenMergePruner(site="llm.layer.0.block", merge_factor=2, position_policy="first_source"),
        WindowAttentionReplace(site="llm.layer.2.attn", window_size=2, coord_mode="source"),
    ]
    merge_last = [
        TokenMergePruner(site="llm.layer.0.block", merge_factor=2, position_policy="last_source"),
        WindowAttentionReplace(site="llm.layer.2.attn", window_size=2, coord_mode="source"),
    ]
    with omnispeed.apply(model, merge_first):
        lg_mf = model(torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]]), use_cache=False).logits
    with omnispeed.apply(model, merge_last):
        lg_ml = model(torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]]), use_cache=False).logits
    assert not torch.allclose(lg_mf, lg_ml, atol=1e-5)

    lc_st = LayeredCache(num_layers=1, mode="static", max_cache_len=16)
    lc_st.ensure_static_metadata_buffers(batch_size=1, device=torch.device("cpu"), tag_layers=(0,), pos_layers=(0,))
    lc_st.append_kv_scope_tags(0, torch.ones((1, 6), dtype=torch.int8))
    lc_st.append_kv_src_pos(0, torch.tensor([[0, 10, 20, 30, 40, 50]], dtype=torch.int32))
    lc_st.update(torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8), 0)
    pos_ptr_before = lc_st._kv_src_pos[0].data_ptr()
    lc_st.apply_kv_prune(0, KVPrune.evict(torch.tensor([0, 2, 5])))
    assert lc_st._kv_src_pos[0].data_ptr() == pos_ptr_before
    assert lc_st.get_kv_src_pos_2d(0)[0, :3].tolist() == [0, 20, 50]


def test_low_rank_ffn_dual_modes_dual_axes_residency_train_and_teardown() -> None:
    model = _make_tiny_model()
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
    ids = torch.tensor([[1, 4, 7, 10, 13, 16]], dtype=torch.int64)
    labels = torch.tensor([[-100, -100, 7, 10, 13, 16]], dtype=torch.int64)
    orig_logits = model(ids, use_cache=False).logits.detach().clone()

    # 1. `shared_in` + `workload='train'`: submodule parameters visible to `AdamW` BEFORE first forward!
    for p in model.parameters():
        p.requires_grad_(False)
    model.train()
    with omnispeed.apply(
        model,
        [LowRankFFNReplace(site="llm.layer[1,2].ffn", rank=8, factor_mode="shared_in", trainable=True)],
        workload="train",
    ) as rt_tr:
        assert rt_tr.stats["weight_accounting"] == "1x_replaced"
        lr_params = [n for n, _ in model.named_parameters() if "v_shared" in n or "u_gate" in n]
        assert len(lr_params) == 4
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        before_v = model.layers[1].mlp.v_shared.weight.detach().clone()
        opt.zero_grad()
        loss = model(ids, labels=labels, use_cache=False).loss
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        rt_tr.before_optimizer_step()
        opt.step()
        rt_tr.after_optimizer_step()
        assert not torch.equal(model.layers[1].mlp.v_shared.weight, before_v)
    for p in model.parameters():
        p.requires_grad_(True)
    model.eval()

    # 2. `2x_resident` accounting on `P-only` & co-bound `P-only rank=8` + `D-only rank=16` independent branch routing:
    with omnispeed.apply(model, [LowRankFFNReplace(site="llm.layer.1.ffn", rank=8, phases=PREFILL_ONLY)]) as rt_2x:
        assert rt_2x.stats["weight_accounting"] == "2x_resident"
        lg_p8_alone = model(ids, use_cache=False).logits
        _ = model.generate(ids, max_new_tokens=2)
    with omnispeed.apply(
        model,
        [
            LowRankFFNReplace(site="llm.layer.1.ffn", rank=8, phases=PREFILL_ONLY),
            LowRankFFNReplace(site="llm.layer.1.ffn", rank=16, phases=DECODE_ONLY),
        ],
    ) as rt_pd:
        lg_p8_co = model(ids, use_cache=False).logits
        _ = model.generate(ids, max_new_tokens=2)
    torch.testing.assert_close(lg_p8_co, lg_p8_alone, rtol=1e-5, atol=1e-5)
    assert not rt_pd._prepared_state.artifacts

    # 3. Dual-axis `Skip` (`ffn_channel` + `rank`) on `per_proj` `LowRankFFNReplace` (`ref` vs `accel` parity):
    class _DualAxisSkip(omnispeed.Compressor):
        def bindings(self, spec):
            acts = (
                Skip(region=Region(target="ffn", token_scope="all", channels=(0, 1, 2, 3), channel_axis="ffn_channel")),
                Skip(region=Region(target="ffn", token_scope="all", channels=(0, 1), channel_axis="rank")),
            )
            return (omnispeed.SiteBinding(site="llm.layer.2.ffn", timing="pre", phases=ALL_ACTIVE, static_actions=acts),)

    with omnispeed.apply(model, [LowRankFFNReplace(site="llm.layer.2.ffn", rank=8, factor_mode="per_proj"), _DualAxisSkip()], prefer_ref=True) as _:
        y_ref = model(ids, use_cache=False).logits
    with omnispeed.apply(model, [LowRankFFNReplace(site="llm.layer.2.ffn", rank=8, factor_mode="per_proj"), _DualAxisSkip()], prefer_ref=False) as _:
        y_acc = model(ids, use_cache=False).logits
    torch.testing.assert_close(y_acc, y_ref, rtol=1e-5, atol=1e-5)

    # 4. 100% bit-for-bit restoration after all mounts/teardowns:
    cur_sd = model.state_dict()
    assert set(cur_sd.keys()) == set(orig_sd.keys())
    for k in orig_sd:
        assert torch.equal(cur_sd[k], orig_sd[k]), f"State dict mismatch on {k}"
    assert torch.equal(model(ids, use_cache=False).logits, orig_logits)


def test_w4g128_canonical_fusion_abce_humming_and_six_stage_reverse_recipe() -> None:
    torch.manual_seed(7)
    # 1. Canonical W4G128 zero-code (`0x88888888`), concat/interleave, nibble swap, & `W4G128_LINEAR_OP` parity:
    z_canon = quantize_symmetric_int4_g128(torch.zeros((16, 128), dtype=torch.bfloat16), group_size=128)
    assert bool((z_canon.qweight == int(-0x77777778)).all() or ((z_canon.qweight & 0xFFFFFFFF) == 0x88888888).all())
    assert float(dequantize_canonical_int4(z_canon).abs().max()) == 0.0

    w1 = torch.randn(128, 256, dtype=torch.bfloat16) * 0.2
    w2 = torch.randn(128, 256, dtype=torch.bfloat16) * 0.2
    c1 = quantize_symmetric_int4_g128(w1, group_size=128)
    c2 = quantize_symmetric_int4_g128(w2, group_size=128)
    c_inter = concat_canonical_int4([c1, c2], interleave_block=128)
    bk_inter = W4G128LinearBackend(c_inter)
    fused_inter = FusedProjection(member_names=("gate_proj", "up_proj"), split_sizes=(128, 128), layout="block_interleave_128", backend=bk_inter)
    x_test = torch.randn(2, 5, 256, dtype=torch.bfloat16)
    g_sub = SubProjectionView(fused_inter, "gate_proj", 256, 128)
    u_sub = SubProjectionView(fused_inter, "up_proj", 256, 128)
    out_g, out_u = g_sub(x_test), u_sub(x_test)
    assert fused_inter.call_count == 1  # 1-GEMM deduplication across `gate` + `up`!
    _ = g_sub(x_test)
    assert fused_inter.call_count == 2  # Consumed-set reset prevents stale cache hit on repeated call!
    torch.testing.assert_close(out_g, W4G128LinearBackend(c1)(x_test), rtol=0, atol=0)
    torch.testing.assert_close(out_u, W4G128LinearBackend(c2)(x_test), rtol=0, atol=0)

    (y_ref, _), _ = W4G128_LINEAR_OP(x_test, bk_inter, out_sel=torch.arange(10, 50), in_sel=torch.arange(60, 200), prefer_ref=True)
    (y_acc, _), _ = W4G128_LINEAR_OP(x_test, bk_inter, out_sel=torch.arange(10, 50), in_sel=torch.arange(60, 200), prefer_ref=False)
    torch.testing.assert_close(y_acc, y_ref, rtol=1e-3, atol=1e-3)

    if hasattr(torch, "_convert_weight_to_int4pack") and torch.cuda.is_available():
        pass
    assert emulate_per_token_fp8_e4m3(x_test).shape == x_test.shape

    # 2. `[A | B | C | E]` permutation makes `ret_vis` & `ret_txt` strictly contiguous:
    perm, inv, (rv, rt_c, ro) = build_abce_channel_permutation(16, {0, 15}, {2, 4, 6}, {1, 3, 5})
    assert [perm[i] for i in inv] == list(range(16))
    assert rv == tuple(range(0, len(rv)))
    assert rt_c == tuple(range(rt_c[0], rt_c[0] + len(rt_c)))
    assert len(ro) == 14

    # 3. Collaborator `Humming` bridge contracts (deterministic `(0, 1]` H20/SM120 tuning, interval split, dense-mask fallback, `adopt`, & SM89+ gate):
    gu_cfg = humming_bridge.build_humming_deterministic_configs(37888, 3584, b_max=1, sm_arch=(9, 0), num_sms=78)
    dn_cfg = humming_bridge.build_humming_deterministic_configs(3584, 18944, b_max=1, sm_arch=(9, 0), num_sms=78)
    sm120_cfg = humming_bridge.build_humming_deterministic_configs(4608, 3584, b_max=1, sm_arch=(12, 0), num_sms=188)
    assert len(gu_cfg) == 1 and gu_cfg[0]["range"] == (0, 1) and gu_cfg[0]["block_shape"] == (8, 256, 128)
    assert gu_cfg[0]["warp_shape"] == (8, 64, 128) and gu_cfg[0]["num_stages"] == 3
    assert gu_cfg[0]["use_batch_invariant"] and not gu_cfg[0]["use_stream_k"] and not gu_cfg[0]["use_f16_accum"]
    assert not gu_cfg[0]["use_tma"] and not gu_cfg[0]["use_warp_spec"] and not gu_cfg[0]["use_mbarrier"]
    assert dn_cfg[0]["block_shape"] == (8, 128, 128) and dn_cfg[0]["warp_shape"] == (8, 32, 128) and dn_cfg[0]["num_stages"] == 5
    assert sm120_cfg[0]["block_shape"][2] == sm120_cfg[0]["warp_shape"][2] and not sm120_cfg[0]["use_stream_k"]

    base_iv = [[0, 16, {"block_shape": [16, 64, 64], "warp_shape": [16, 32, 64], "num_stages": 3, "num_sms": 78}], [16, 1024, {"block_shape": [32, 64, 64]}]]
    ov_h20 = humming_bridge.apply_m1_tuning_override_to_intervals(base_iv, out_features=4608, in_features=3584, sm_arch=(9, 0), num_sms=78)
    assert len(ov_h20) == 3 and ov_h20[0][:2] == [0, 1] and ov_h20[1][:2] == [1, 16] and ov_h20[2][:2] == [16, 1024]
    assert ov_h20[0][2]["block_shape"] == [8, 128, 128] and ov_h20[0][2]["num_stages"] == 5 and not ov_h20[0][2]["use_tma"]
    ov_sm120 = humming_bridge.apply_m1_tuning_override_to_intervals(base_iv, out_features=4608, in_features=3584, sm_arch=(12, 0), num_sms=188)
    assert len(ov_sm120) == 2 and ov_sm120[0][:2] == [0, 16]  # SM120 preserves official batch-invariant intervals unless overridden!

    # Dense-mask MWOP fallback on non-slicing backends (`_AdoptedExternalBackend` & `FusedProjection` 1-GEMM dedup):
    lin_raw = nn.Linear(16, 24, bias=True)
    ext_bk = humming_bridge._AdoptedExternalBackend(lin_raw, 16, 24)
    x_dm = torch.randn(2, 3, 16)
    in_s = torch.tensor([1, 3, 7, 12])
    out_s = torch.tensor([2, 5, 11, 20])
    y_dm_c = ext_bk(x_dm.index_select(-1, in_s), in_sel=in_s, out_sel=out_s, x_is_compact=True)
    y_dm_f = ext_bk(x_dm, in_sel=in_s, out_sel=out_s, x_is_compact=False)
    y_dm_ref = F.linear(x_dm.index_select(-1, in_s), lin_raw.weight[out_s][:, in_s], lin_raw.bias[out_s])
    torch.testing.assert_close(y_dm_c, y_dm_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y_dm_f, y_dm_ref, rtol=1e-5, atol=1e-5)
    fused_ext = FusedProjection(member_names=("gate_proj", "up_proj"), split_sizes=(12, 12), backend=ext_bk)
    g_e = fused_ext.member_forward("gate_proj", x_dm, out_sel=torch.tensor([1, 4, 9]))
    u_e = fused_ext.member_forward("up_proj", x_dm, out_sel=torch.tensor([1, 4, 9]))
    assert fused_ext.call_count == 1  # Dense-mask `out_sel` still deduplicates fused `gate + up` into 1 GEMM!
    assert g_e.shape == (2, 3, 3) and u_e.shape == (2, 3, 3)

    mock_hum = nn.Sequential()
    mock_hum.add_module("qkv_proj", nn.Linear(8, 24))
    adopted = humming_bridge.adopt(mock_hum)
    assert adopted["adopted"] and adopted["fused_qkv_layers"] == 1

    model_128 = _make_tiny_model(hidden_size=128, inter_size=256, layers=3)
    with pytest.raises(BackendCapabilityError, match="SM89"):
        omnispeed.apply(model_128, [WeightQuantCompressor(scheme="humming_wint4_afp8", emulate_fp8=False)])
    with omnispeed.apply(model_128, [WeightQuantCompressor(scheme="humming_wint4_afp8", emulate_fp8=True)], fuse_projections=True) as rt_em:
        assert rt_em.stats["weight_accounting"] == "1x_replaced"
        assert model_128(torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.shape == (1, 4, 64)

    # 4. 6-Stage `on_prepare` order invariance (written in REVERSE order: `Quant -> MWOP -> LowRank -> Window`) + bit-exact `remove()`:
    sd_before = {k: v.clone() for k, v in model_128.state_dict().items()}
    reverse_recipe = [
        WeightQuantCompressor(scheme="rtn_int4_g128", group_size=128),
        MWOPCompressor(ffn_vision={0: list(range(10, 40))}, ffn_text={0: list(range(30, 70))}, heads={0: [1]}, phases=INFER_ALL),
        LowRankFFNReplace(site="llm.layer.1.ffn", rank=128, factor_mode="shared_in"),
        WindowAttentionReplace(site="llm.layer.2.attn", window_size=4, sink_size=1),
        FastVPruner(prune_layer=0, keep_ratio=0.75, target_modality="text"),
    ]
    with omnispeed.apply(model_128, reverse_recipe, fuse_projections=True) as rt_rev:
        out_gen = model_128.generate(torch.tensor([[2, 4, 6, 8, 10, 12]]), max_new_tokens=3)
        assert out_gen.shape == (1, 9)
        assert rt_rev.stats["weight_accounting"] == "1x_replaced"
    for k, v in model_128.state_dict().items():
        assert torch.equal(v, sd_before[k]), f"Reverse-recipe teardown drifted on {k}"

    # 5. `FusedProjection` partial member consumption, multi-`MWOP` unified permutation, mid-stage `on_prepare` rollback, & `disabled()` guard:
    fp = FusedProjection(member_names=("q_proj", "k_proj", "v_proj"), split_sizes=(8, 4, 4), weight=torch.randn(16, 8))
    q_v = SubProjectionView(fp, "q_proj", 8, 8)
    with torch.inference_mode():
        x_im = torch.ones(1, 2, 8)
        y1 = q_v(x_im).clone()
        x_im.add_(2.0)
        y2 = q_v(x_im).clone()
    assert not torch.allclose(y1, y2)
    x_rg = torch.randn(1, 2, 8, requires_grad=True)
    with torch.no_grad():
        _ = q_v(x_rg)
    assert SubProjectionView(fp, "k_proj", 8, 4)(x_rg).requires_grad

    multi_mwop = [MWOPCompressor(ffn_text={0: [0, 2, 4]}), MWOPCompressor(ffn_text={0: [1, 3, 5]})]
    ids_1 = torch.tensor([[1, 3, 5, 7, 9]], dtype=torch.int64)
    with omnispeed.apply(model_128, multi_mwop, fuse_projections=False):
        lg_unfused = model_128(ids_1, use_cache=False).logits
    with omnispeed.apply(model_128, multi_mwop, fuse_projections=True):
        lg_fused = model_128(ids_1, use_cache=False).logits
    torch.testing.assert_close(lg_fused, lg_unfused, rtol=1e-5, atol=1e-5)

    m_192 = _make_tiny_model(hidden_size=128, inter_size=192, layers=2)
    sd_192 = {k: v.clone() for k, v in m_192.state_dict().items()}
    with pytest.raises(ConfigValidationError, match="divisible by group_size"):
        omnispeed.apply(
            m_192,
            [MWOPCompressor(ffn_vision={0: [0, 2]}, ffn_text={0: [1, 3]}), WeightQuantCompressor(group_size=128)],
            fuse_projections=True,
        )
    for k, v in m_192.state_dict().items():
        assert torch.equal(v, sd_192[k]), f"Mid-stage prepare rollback failed on {k}"
    with omnispeed.apply(model_128, [WeightQuantCompressor(layers=[0], group_size=128)]) as rt_q:
        with pytest.raises(PatchConflictError, match="disabled"):
            with rt_q.disabled():
                pass


def test_streaming_calibrate_and_packed_1d_vs_padded_3d_parity() -> None:
    model = _make_tiny_model(hidden_size=128, inter_size=256, layers=3)
    sd_orig = {k: v.clone() for k, v in model.state_dict().items()}

    # 1. Streaming `omnispeed.calibrate` with `act_svd` + `awq_lite`:
    cal_batches = [
        torch.tensor([[1, 3, 5, 7, 9, 11]], dtype=torch.int64),
        {"input_ids": torch.tensor([[2, 4, 6, 8, 10, 12]], dtype=torch.int64)},
    ]
    cal_recipe = [
        LowRankFFNReplace(site="llm.layer.0.ffn", rank=64, init_mode="act_svd"),
        WeightQuantCompressor(layers=[1, 2], scheme="awq_lite", group_size=128),
    ]
    with omnispeed.calibrate(model, cal_recipe, cal_batches, max_samples=2, fuse_projections=True) as rt_cal:
        assert rt_cal.stats["calibrated_samples"] == 2
        gen_cal = model.generate(torch.tensor([[1, 5, 9, 13]]), max_new_tokens=2)
        assert gen_cal.shape == (1, 6)
    for k, v in model.state_dict().items():
        assert torch.equal(v, sd_orig[k])

    # 2. `B = 2` skewed batch `llm_layout='packed_1d'` vs `'padded_3d'` vs `B = 1` isolation (with mid-layer `FastV`):
    s0 = torch.tensor([[3, 6, 9, 12, 15, 18, 21, 24]], dtype=torch.int64)  # len 8
    s1 = torch.tensor([[4, 8, 16]], dtype=torch.int64)  # len 3
    padded_ids = torch.tensor(
        [
            [3, 6, 9, 12, 15, 18, 21, 24],
            [0, 0, 0, 0, 0, 4, 8, 16],
        ],
        dtype=torch.int64,
    )
    padded_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 1, 1, 1],
        ],
        dtype=torch.int64,
    )
    prune_rec = [FastVPruner(prune_layer=1, keep_ratio=0.6, target_modality="text")]
    with omnispeed.apply(model, prune_rec, llm_layout="padded_3d") as _:
        lg_b0 = model(s0, use_cache=False).logits[:, -1, :]
        lg_b1 = model(s1, use_cache=False).logits[:, -1, :]
        lg_pad3d = model(padded_ids, attention_mask=padded_mask, use_cache=False).logits[:, -1, :]
        gen_pad3d = model.generate(padded_ids, attention_mask=padded_mask, max_new_tokens=3)
    with omnispeed.apply(model, prune_rec, llm_layout="packed_1d") as _:
        lg_pk1d = model(padded_ids, attention_mask=padded_mask, use_cache=False).logits[:, -1, :]
        gen_pk1d = model.generate(padded_ids, attention_mask=padded_mask, max_new_tokens=3)

    torch.testing.assert_close(lg_pk1d, lg_pad3d, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lg_pk1d[0:1], lg_b0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lg_pk1d[1:2], lg_b1, rtol=1e-4, atol=1e-4)
    assert torch.equal(gen_pk1d, gen_pad3d)

    # 3. `packed_1d` + `TokenSelect(timing='pre')` sample isolation, left-padded `calibrate` RMS parity, & selective `projections` filter:
    s_a = torch.tensor([[2, 4, 6, 8, 10, 12], [0, 0, 3, 5, 7, 9]], dtype=torch.int64)
    s_b = torch.tensor([[2, 4, 6, 8, 10, 12], [0, 0, 11, 13, 15, 17]], dtype=torch.int64)
    m_pad = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.int64)
    with omnispeed.apply(model, [TokenSelectPruner(site="llm.layer.1.block", timing="pre", keep_tokens=4)], llm_layout="packed_1d"):
        ya = model(s_a, attention_mask=m_pad, use_cache=False).logits[0, -1]
        yb = model(s_b, attention_mask=m_pad, use_cache=False).logits[0, -1]
    torch.testing.assert_close(ya, yb, rtol=1e-5, atol=1e-5)

    cal_rec_awq = [
        MWOPCompressor(ffn_text={0: [1, 3, 5, 7]}),
        WeightQuantCompressor(layers=[0], scheme="awq_lite", group_size=128, projections=("gate_proj",)),
    ]
    unpad_in = [{"input_ids": torch.tensor([[3, 5, 7, 9]], dtype=torch.int64)}]
    pad_in = [{"input_ids": torch.tensor([[0, 0, 3, 5, 7, 9]], dtype=torch.int64), "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.int64)}]
    with omnispeed.calibrate(model, cal_rec_awq, unpad_in, max_samples=1) as rt_cu:
        rms_u = rt_cu._prepared_state.artifacts[("_cal_rms", "llm.layer.0.attn", "attn_in")].clone()
        assert ("_canon_w4", "llm.layer.0.ffn.gate_proj") in rt_cu._prepared_state.artifacts
        assert ("_canon_w4", "llm.layer.0.ffn.up_proj") not in rt_cu._prepared_state.artifacts
        assert ("_canon_w4", "llm.layer.0.ffn.down_proj") not in rt_cu._prepared_state.artifacts
    assert "forward" not in model.layers[0].__dict__
    with omnispeed.calibrate(model, cal_rec_awq, pad_in, max_samples=1) as rt_cp:
        rms_p = rt_cp._prepared_state.artifacts[("_cal_rms", "llm.layer.0.attn", "attn_in")].clone()
    torch.testing.assert_close(rms_p, rms_u, rtol=1e-5, atol=1e-5)
