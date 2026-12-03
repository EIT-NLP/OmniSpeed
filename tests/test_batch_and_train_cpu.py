# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Category 2 Moat Test (Part B): `ToMe + Restore` lineage, `B > 1` padding isolation, GC, and `ms-swift`."""

from __future__ import annotations

import sys

import pytest
import torch

import omnispeed
from omnispeed.backbones.qwen25_vl import build_spec as build_qwen25_spec
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors import (
    FastVPruner,
    MWOPCompressor,
    RESTORE_TOKENS_OP,
    ShortVSkip,
    SnapKVPruner,
    ToMePruner,
    TokenMergePruner,
    TokenSelectPruner,
)
from omnispeed.core import (
    Compressor,
    ConfigValidationError,
    DeltaStatus,
    INFER_ALL,
    LayeredCache,
    LossContext,
    Modality,
    ModalityMap,
    PREFILL_ONLY,
    PlanConflictError,
    RequestContext,
    RequestState,
    SiteBinding,
    SiteContext,
    TokenPrune,
    TrainContext,
)
from omnispeed.integrations.ms_swift import OmniSpeedTrainerCallback, patch_ms_swift_template


def test_restore_op_tome_and_bubble_lineage() -> None:
    torch.manual_seed(101)
    src_r = torch.randn(2, 4, 8, requires_grad=True)
    src_a = src_r.detach().clone().requires_grad_(True)
    n2o = torch.tensor([-1, 0, 0, 1, 2, 3, 2, -1], dtype=torch.int64)
    vmask = n2o >= 0
    out_r, _ = RESTORE_TOKENS_OP(src_r, n2o, seq_dim=1, valid_mask=vmask, out_seq_len=4, prefer_ref=True)
    out_a, _ = RESTORE_TOKENS_OP(src_a, n2o, seq_dim=1, valid_mask=vmask, out_seq_len=4, prefer_ref=False)
    assert out_a.shape == (2, 4, 8) and torch.allclose(out_r, out_a, atol=1e-6)
    g_out = torch.randn_like(out_r)
    (out_r * g_out).sum().backward()
    (out_a * g_out).sum().backward()
    assert src_r.grad is not None and src_a.grad is not None
    assert torch.allclose(src_r.grad, src_a.grad, atol=1e-6)

    model = TinyLLM(TinyLLMConfig(num_hidden_layers=4)).eval()
    spec_t = omnispeed.get_model_spec(model)
    with pytest.raises(PlanConflictError):
        class _BadRestore(Compressor):
            def bindings(self, s):
                del s
                from omnispeed.core import ActionEffectSpec

                return (
                    SiteBinding(
                        site="llm.layer.2.block",
                        timing="pre",
                        phases=PREFILL_ONLY,
                        declared_effects=(ActionEffectSpec("token_prune", is_restore=True, restore_from_site="llm.layer.0.block"),),
                    ),
                )

        omnispeed.bind(spec_t, [_BadRestore()])

    qwen_s = build_qwen25_spec(
        {"model_type": "qwen2_5_vl", "text_config": {"num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4}}
    )
    with pytest.raises(PlanConflictError):
        omnispeed.bind(qwen_s, [ToMePruner(merge_site="vision.layer.7.block", restore_site="projector", restore_timing="post")])
    with pytest.raises(PlanConflictError):
        omnispeed.bind(qwen_s, [ToMePruner(merge_site="llm.layer.1.block", restore_site="projector")])
    with pytest.raises(PlanConflictError):
        omnispeed.bind(
            spec_t,
            [
                ToMePruner(merge_site="llm.layer.0.block", restore_site="llm.layer.2.block", r=1, target_modality="text"),
                TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.5, target_modality="text"),
            ],
        )

    req_bkt = RequestState(phase="prefill", debug_checks=True)
    for m_cnts, exp_out in (((1, 1), 4), ((1, 3), 5)):
        n_tot = sum(m_cnts) + 2
        mm_bkt = ModalityMap(
            domain="llm", version=0, layout="padded_3d", batch_size=1, seq_len=n_tot,
            sample_id=torch.zeros(n_tot, dtype=torch.int64),
            media_id=torch.tensor([0] * m_cnts[0] + [1] * m_cnts[1] + [-1, -1], dtype=torch.int64),
            chunk_id=torch.zeros(n_tot, dtype=torch.int64),
            modality=torch.tensor([int(Modality.VISION)] * sum(m_cnts) + [int(Modality.TEXT)] * 2, dtype=torch.int8),
            valid_mask=torch.ones(n_tot, dtype=torch.bool),
            protected=torch.tensor([False] * sum(m_cnts) + [True, True], dtype=torch.bool),
            native_coords=torch.arange(n_tot, dtype=torch.int64).unsqueeze(0),
            mass=torch.ones(n_tot, dtype=torch.float32),
            host_valid_count=n_tot, host_protected_count=2,
            host_modality_counts={Modality.VISION: sum(m_cnts), Modality.TEXT: 2},
            host_unprotected_modality_counts={Modality.VISION: sum(m_cnts), Modality.TEXT: 0},
            host_media_counts=m_cnts,
            host_sample_valid_counts=(n_tot,), host_sample_protected_counts=(2,),
            host_sample_unprotected_modality_counts=({Modality.VISION: sum(m_cnts), Modality.TEXT: 0},),
            host_sample_modality_counts=({Modality.VISION: sum(m_cnts), Modality.TEXT: 2},),
        )
        tome_bkt = ToMePruner(merge_site="llm.layer.0.block", restore_site=None, r=2, target_modality="vision")
        act_bkt = tome_bkt.on_post_site(
            SiteContext(site="llm.layer.0.block", timing="post", phase="prefill", call_key=0, hidden=torch.randn(1, n_tot, 8), modality_map=mm_bkt, request_state=req_bkt, compressor_id=1)
        )
        assert isinstance(act_bkt, TokenPrune) and act_bkt.num_out == exp_out
        _, d_bkt, _ = mm_bkt.apply_merge(act_bkt.src_to_dst, act_bkt.weights, num_out=act_bkt.num_out, position_policy="anchor", rep_indices=act_bkt.rep_indices)
        assert int(d_bkt.status[0]) == int(DeltaStatus.INTACT)
        assert d_bkt.status[-2:].tolist() == [int(DeltaStatus.INTACT), int(DeltaStatus.INTACT)]

    proj_33 = ModalityMap(
        domain="projector", version=0, layout="packed_1d", batch_size=2, seq_len=None,
        sample_id=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64),
        media_id=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64),
        chunk_id=torch.zeros(6, dtype=torch.int64),
        modality=torch.full((6,), int(Modality.VISION), dtype=torch.int8),
        valid_mask=torch.ones(6, dtype=torch.bool), protected=torch.zeros(6, dtype=torch.bool),
        native_coords=torch.arange(6, dtype=torch.int64).unsqueeze(0), mass=torch.ones(6, dtype=torch.float32),
        host_valid_count=6, host_protected_count=0,
        host_modality_counts={Modality.VISION: 6}, host_unprotected_modality_counts={Modality.VISION: 6},
        host_media_counts=(3, 3),
    )
    tm_33 = TokenMergePruner(site="projector", merge_factor=2, position_policy="last_source", target_modality="all")
    act_33 = tm_33.on_post_site(
        SiteContext(site="projector", timing="post", phase="prefill", call_key="projector", hidden=torch.randn(6, 8), modality_map=proj_33, request_state=req_bkt, compressor_id=2)
    )
    assert isinstance(act_33, TokenPrune) and act_33.num_out == 4 and act_33.media_counts == (2, 2)
    assert act_33.src_to_dst.tolist() == [0, 0, 1, 2, 2, 3]

    seen_lens: dict[str, int] = {}

    class _BubbleProbe(Compressor):
        def bindings(self, s):
            del s
            return (
                SiteBinding(site="llm.layer.1.block", timing="pre", phases=INFER_ALL, mode="read_only"),
                SiteBinding(site="llm.layer.2.block", timing="post", phases=INFER_ALL, mode="read_only"),
            )

        def on_pre_site(self, ctx: SiteContext):
            seen_lens[ctx.site] = int(ctx.hidden.shape[1])
            return None

        def on_post_site(self, ctx: SiteContext):
            seen_lens[ctx.site] = int(ctx.hidden.shape[1])
            res = ctx.resolve_positions("llm", 0, torch.arange(8, dtype=torch.int64))
            assert res.status.tolist() == [int(DeltaStatus.INTACT)] * 8
            assert res.seq_positions.tolist() == list(range(8))
            with pytest.raises(ConfigValidationError):
                ctx.compose_path("llm", 1, "llm", ctx.modality_map.version)
            return None

    tome = ToMePruner(merge_site="llm.layer.0.block", restore_site="llm.layer.2.block", r=2, target_modality="text")
    ids = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=torch.int64)
    with omnispeed.apply(model, [tome, _BubbleProbe()], debug_checks=True) as rt:
        c = rt.create_cache(raw_q_len=8, max_new_tokens=2)
        rt.begin_prefill()
        _ = model(ids, past_key_values=c, use_cache=True)
        assert seen_lens["llm.layer.1.block"] == 6
        assert seen_lens["llm.layer.2.block"] == 8
        assert c.layer_lengths_snapshot() == (8, 6, 8, 8)

    with omnispeed.apply(
        model,
        [ToMePruner(merge_site="llm.layer.0.block", restore_site="llm.layer.2.block", r=2, target_modality="text")],
        debug_checks=True,
    ) as rt_b2:
        c_b2 = rt_b2.create_cache(raw_q_len=8, max_new_tokens=2)
        b2_ids = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16], [3, 5, 7, 9, 11, 13, 15, 17]], dtype=torch.int64)
        b2_lbl = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16], [-100, -100, -100, -100, -100, -100, -100, 17]], dtype=torch.int64)
        with rt_b2.phase_scope("prefill"):
            _ = model(b2_ids, labels=b2_lbl, past_key_values=c_b2, use_cache=True)
        assert c_b2.get_sample_kv_lengths(1) == (8, 6)
        assert c_b2.get_kv_valid_mask(2) is None and c_b2.get_sample_kv_lengths(2) is None
        assert c_b2.get_kv_valid_mask(3) is None and c_b2.get_sample_kv_lengths(3) is None


def test_batched_padding_isolation_warm_cache_gc_and_ms_swift() -> None:
    assert "swift" not in sys.modules
    torch.manual_seed(2026)
    model = TinyLLM(TinyLLMConfig(num_hidden_layers=4)).eval()

    s1_ids = torch.tensor([[5, 9, 13, 17, 21, 25, 29]], dtype=torch.int64)
    s0_a = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16, 18, 20]], dtype=torch.int64)
    s0_b = torch.tensor([[31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53]], dtype=torch.int64)

    iso_recipe = [
        FastVPruner(prune_layer=0, keep_ratio=0.6, target_modality="text", min_keep=2),
        MWOPCompressor(prefill_config={"heads": {1: [0]}, "ffn_text": {1: [0, 1, 2, 3]}}, decode_config={"heads": {1: [0]}}),
        ShortVSkip(replaced_layers=(2,), target="block", token_scope="text", kv_mode="keep", phases=PREFILL_ONLY),
        SnapKVPruner(site="llm.layer[3].attn", keep_ratio=0.75, window_size=2, kernel_size=3, min_keep=3),
    ]
    with omnispeed.apply(model, iso_recipe, cache_mode="dynamic", debug_checks=True) as rt_iso:
        logits_1 = model(s1_ids, use_cache=False).logits
        gen_1 = model.generate(s1_ids, max_new_tokens=3)

        batch_a = torch.cat([s0_a, torch.cat([torch.zeros(1, 3, dtype=torch.int64), s1_ids], dim=1)], dim=0)
        mask_a = torch.tensor([[1] * 10, [0] * 3 + [1] * 7], dtype=torch.int64)
        batch_b = torch.cat([s0_b, torch.cat([torch.full((1, 5), 99, dtype=torch.int64), s1_ids], dim=1)], dim=0)
        mask_b = torch.tensor([[1] * 12, [0] * 5 + [1] * 7], dtype=torch.int64)

        logits_ba = model(batch_a, attention_mask=mask_a, use_cache=False).logits
        logits_bb = model(batch_b, attention_mask=mask_b, use_cache=False).logits
        assert torch.allclose(logits_ba[1, -1], logits_1[0, -1], atol=1e-5)
        assert torch.allclose(logits_bb[1, -1], logits_1[0, -1], atol=1e-5)

        gen_ba = model.generate(batch_a, attention_mask=mask_a, max_new_tokens=3)
        gen_bb = model.generate(batch_b, attention_mask=mask_b, max_new_tokens=3)
        assert torch.equal(gen_ba[1, -3:], gen_1[0, -3:])
        assert torch.equal(gen_bb[1, -3:], gen_1[0, -3:])

        batch_r = torch.cat([s0_a, torch.cat([s1_ids, torch.zeros(1, 3, dtype=torch.int64)], dim=1)], dim=0)
        mask_r = torch.tensor([[1] * 10, [1] * 7 + [0] * 3], dtype=torch.int64)
        gen_br = model.generate(batch_r, attention_mask=mask_r, max_new_tokens=3)
        assert torch.equal(gen_br[1, -3:], gen_1[0, -3:])

        warm_c = model(batch_a, attention_mask=mask_a, use_cache=True).past_key_values
        assert isinstance(warm_c, LayeredCache) and warm_c.logical_clock == 10
        turn2_ids = torch.tensor([[61, 62, 63, 64], [0, 71, 72, 73]], dtype=torch.int64)
        turn2_mask = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]], dtype=torch.int64)
        with rt_iso.phase_scope("prefill"):
            out_t2 = model(turn2_ids, attention_mask=turn2_mask, past_key_values=warm_c, use_cache=True)
        assert warm_c.logical_clock == 14 and torch.isfinite(out_t2.logits).all()
        with rt_iso.phase_scope("decode"):
            dec_t2 = model(out_t2.logits[:, -1:].argmax(dim=-1), past_key_values=warm_c, use_cache=True)
        assert warm_c.logical_clock == 15 and torch.isfinite(dec_t2.logits).all()

    beats: list[str] = []

    class _FourBeatHook(Compressor):
        def bindings(self, s):
            del s
            from omnispeed.core import TRAIN_ONLY

            return (SiteBinding(site="llm.layer.0.block", timing="pre", phases=TRAIN_ONLY, mode="read_only"),)

        def on_train_step_start(self, ctx: TrainContext) -> None:
            beats.append(f"start:{ctx.step}")

        def on_loss(self, ctx: LossContext, loss: torch.Tensor) -> torch.Tensor:
            assert isinstance(ctx, LossContext) and ctx.step == 5 and "logits" in ctx.outputs
            beats.append("loss")
            return loss * 1.0

        def on_before_optimizer_step(self, ctx: TrainContext) -> None:
            assert isinstance(ctx, TrainContext)
            beats.append("before_opt")

        def on_after_optimizer_step(self, ctx: TrainContext) -> None:
            assert isinstance(ctx, TrainContext)
            beats.append("after_opt")

    train_model = TinyLLM(TinyLLMConfig(num_hidden_layers=4)).train()
    train_recipe = [
        _FourBeatHook(),
        TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.75, target_modality="text"),
        ToMePruner(merge_site="llm.layer.1.block", restore_site="llm.layer.3.block", r=1, target_modality="text"),
    ]
    tr_ids = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16], [3, 5, 7, 9, 11, 13, 0, 0]], dtype=torch.int64)
    tr_mask = torch.tensor([[1] * 8, [1] * 6 + [0, 0]], dtype=torch.int64)
    tr_lbl = torch.tensor([[-100, -100, -100, -100, -100, -100, 14, 16], [-100, -100, -100, -100, 11, 13, -100, -100]], dtype=torch.int64)

    with omnispeed.apply(train_model, train_recipe, workload="train", debug_checks=True) as rt_tr:
        train_model.zero_grad(set_to_none=True)
        train_model.gradient_checkpointing_disable()
        rt_tr.train_step_start(5)
        loss_no_gc = train_model(tr_ids, attention_mask=tr_mask, labels=tr_lbl, use_cache=False).loss
        assert loss_no_gc is not None
        loss_no_gc.backward()
        rt_tr.before_optimizer_step()
        rt_tr.after_optimizer_step()
        assert beats == ["start:5", "loss", "before_opt", "after_opt"]
        grads_ref = {n: p.grad.detach().clone() for n, p in train_model.named_parameters() if p.grad is not None}

        train_model.zero_grad(set_to_none=True)
        train_model.gradient_checkpointing_enable()
        loss_gc = train_model(tr_ids, attention_mask=tr_mask, labels=tr_lbl, use_cache=False).loss
        assert loss_gc is not None and torch.allclose(loss_gc, loss_no_gc, atol=1e-6)
        loss_gc.backward()
        for name, p in train_model.named_parameters():
            assert p.grad is not None and not torch.isnan(p.grad).any(), f"NaN/missing grad at {name}"
            assert torch.allclose(p.grad, grads_ref[name], atol=1e-5), f"GC grad mismatch at {name}"

    class _MockSwiftTemplate:
        def _post_encode(self, mdl, inputs):
            del mdl
            return {"inputs_embeds": torch.zeros(1, 4, 8), "extra": inputs.get("extra")}

    tmpl = _MockSwiftTemplate()
    patch_ms_swift_template(tmpl)
    patch_ms_swift_template(tmpl)
    raw_in = {"input_ids": tr_ids[:1], "pixel_values": torch.ones(4, 8), "image_grid_thw": torch.tensor([[1, 2, 2]]), "extra": 1}
    assert "inputs_embeds" in tmpl._post_encode(train_model, raw_in)
    with omnispeed.apply(train_model, [_FourBeatHook()], workload="train") as rt_sw:
        bypassed = tmpl._post_encode(train_model, raw_in)
        assert "inputs_embeds" not in bypassed and "pixel_values" in bypassed and "image_grid_thw" in bypassed
        beats.clear()
        cb = OmniSpeedTrainerCallback(rt_sw)
        cb.on_step_begin(None, type("S", (), {"global_step": 12})(), None)
        cb.on_pre_optimizer_step(None, None, None)
        cb.on_optimizer_step(None, None, None)
        assert beats == ["start:12", "before_opt", "after_opt"]
    assert "swift" not in sys.modules


def test_layout_mixed_modality_and_kv_mass_invariants() -> None:
    """Guard `B>1` `sample_counts`, `last_source` `-1`, `apply_mix` `rep_indices` status, mixed `packed_1d`, & `_kv_mass`."""
    from omnispeed.core._kv_edit import apply_kv_prune_impl
    from omnispeed.core.layout import DeltaStatus, Modality, ModalityMap
    from omnispeed.core.state import LayeredCache, RequestState, SiteContext
    from omnispeed.core.types import ConfigValidationError, KVPrune

    # 1. `C-15`: `B > 1` `padded_3d` omitting `sample_counts` must fail-fast instead of guessing `(N // B,) * B`:
    m_b2 = ModalityMap.for_text_only(domain="llm", version=0, batch_size=2, seq_len=3, device=torch.device("cpu"))
    with pytest.raises(ConfigValidationError, match="sample_counts"):
        m_b2.apply_select(torch.tensor([0, 1, 2, 3], dtype=torch.int64))

    # 2. `C-22`: `last_source` empty output slot keeps `rep_old == -1`, and `apply_mix` explicit `rep_indices` promotes `DROPPED -> MERGED`:
    m_b1 = ModalityMap.for_text_only(domain="llm", version=0, batch_size=1, seq_len=3, device=torch.device("cpu"))
    _, d_last, _ = m_b1.apply_merge(torch.tensor([1, 1, -1], dtype=torch.int64), None, num_out=2, position_policy="last_source")
    assert d_last.rep_old is not None and int(d_last.rep_old[0]) == -1 and int(d_last.rep_old[1]) == 1
    _, d_mix, _ = m_b1.apply_mix(
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1.0]),
        num_out=2,
        position_policy="anchor",
        rep_indices=torch.tensor([0, 2], dtype=torch.int64),
        custom_values_used=True,
    )
    assert int(d_mix.old_to_new[2]) == 1 and int(d_mix.status[2]) == int(DeltaStatus.MERGED)

    # 3. `C-07 & C-08`: mixed `VISION + VIDEO` `packed_1d` with `target_modality='vision'` never OOBs or drops `VIDEO` / `host_modality_counts`:
    mm_mix = ModalityMap(
        domain="projector",
        version=0,
        layout="packed_1d",
        batch_size=1,
        seq_len=None,
        sample_id=torch.zeros(12, dtype=torch.int64),
        media_id=torch.tensor([0] * 4 + [1] * 8, dtype=torch.int64),
        chunk_id=torch.zeros(12, dtype=torch.int64),
        modality=torch.tensor([int(Modality.VISION)] * 4 + [int(Modality.VIDEO)] * 8, dtype=torch.int8),
        valid_mask=torch.ones(12, dtype=torch.bool),
        protected=torch.zeros(12, dtype=torch.bool),
        native_coords=torch.arange(12, dtype=torch.float32).unsqueeze(0),
        mass=torch.ones(12, dtype=torch.float32),
        host_valid_count=12,
        host_protected_count=0,
        host_media_counts=(4, 8),
        host_modality_counts={Modality.VISION: 4, Modality.VIDEO: 8},
        host_unprotected_modality_counts={Modality.VISION: 4, Modality.VIDEO: 8},
    )
    req = RequestState(phase="prefill")
    h_mix = torch.randn(12, 16)
    ctx_m = SiteContext(
        site="projector", timing="post", phase="prefill", compressor_id="t0", call_key=0, hidden=h_mix, modality_map=mm_mix, request_state=req
    )
    act_tm = TokenMergePruner(site="projector", merge_factor=2, position_policy="weighted_mean", target_modality="vision").on_post_site(ctx_m)
    assert act_tm is not None and act_tm.num_out == 10 and act_tm.modality_counts == {Modality.VISION: 2, Modality.VIDEO: 8}
    act_sel = TokenSelectPruner(site="projector", keep_ratio=0.5, target_modality="vision").on_post_site(ctx_m)
    assert act_sel is not None and int(act_sel.keep_indices.shape[0]) == 10 and act_sel.modality_counts == {Modality.VISION: 2, Modality.VIDEO: 8}
    tome_p = ToMePruner(merge_site="projector", restore_site=None, keep_ratio=0.5, target_modality="vision")
    tome_p.bindings(
        build_qwen25_spec(
            {"model_type": "qwen2_5_vl", "text_config": {"num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4}}
        )
    )
    act_tome = tome_p.on_post_site(ctx_m)
    assert act_tome is not None and act_tome.num_out == 10 and act_tome.modality_counts == {Modality.VISION: 2, Modality.VIDEO: 8}

    # 4. `C-11`: `LayeredCache.to_static()` compacts `_kv_mass` on left-padded `B=2`, and `KVPrune.merge_kv` conserves mass:
    lc = LayeredCache(layer_state_types=("token_kv_cache",), mode="dynamic")
    lc.append_kv_valid_mask(0, torch.tensor([[False, True, True], [True, True, True]]), sample_step_counts=(2, 3))
    lc.append_kv_mass(0, torch.tensor([[1.0, 4.0, 2.0], [1.0, 3.0, 1.0]]))
    lc.update(torch.randn(2, 2, 3, 8), torch.randn(2, 2, 3, 8), 0)
    lc.to_static(max_cache_len=8)
    assert lc._kv_mass[0] is not None and torch.allclose(lc._kv_mass[0][0, :2], torch.tensor([4.0, 2.0]))
    lc_m = LayeredCache(layer_state_types=("token_kv_cache",), mode="dynamic")
    lc_m.append_kv_mass(0, torch.tensor([[1.0, 1.0, 1.0]]))
    lc_m.update(torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8), 0)
    apply_kv_prune_impl(
        lc_m,
        0,
        KVPrune.merge_kv(torch.tensor([0, 0, 1], dtype=torch.int64), torch.tensor([0.5, 0.5, 1.0]), num_out=2),
    )
    assert lc_m._kv_mass[0] is not None and torch.allclose(lc_m._kv_mass[0], torch.tensor([[2.0, 1.0]]))


def test_streaming_session_lifecycle_and_global_chunk_counters_cpu() -> None:
    """Verify `rt.streaming_session()` preserves `compressor_states`, fires start/end once, & advances `stream_chunk_idx`."""
    from dataclasses import dataclass
    from typing import Sequence
    from omnispeed.core import Compressor, INFER_ALL, RequestContext, SiteBinding, SiteContext

    torch.manual_seed(23)
    cfg = TinyLLMConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)
    model = TinyLLM(cfg).eval()

    events: list[str] = []
    seen_chunks: list[tuple[str, int, int]] = []

    @dataclass
    class _StreamingObserver(Compressor):
        def bindings(self, spec: object) -> Sequence[SiteBinding]:
            del spec
            return (SiteBinding(site="llm.layer.0.block", phases=INFER_ALL, timing="pre", mode="read_only"),)

        def on_request_start(self, ctx: RequestContext) -> None:
            events.append(f"start:{ctx.stream_chunk_idx}")
            ctx.state_for(self)["chunks_seen"] = 0

        def on_pre_site(self, ctx: SiteContext) -> None:
            if ctx.phase == "prefill":
                ctx.state["chunks_seen"] = int(ctx.state.get("chunks_seen", 0)) + 1
            seen_chunks.append((ctx.phase, ctx.stream_chunk_idx, int(ctx.state.get("chunks_seen", 0))))

        def on_request_end(self, ctx: RequestContext) -> None:
            events.append(f"end:{ctx.state_for(self).get('chunks_seen', 0)}")
            ctx.record_result("stream_total_chunks", ctx.state_for(self).get("chunks_seen", 0))

    c0 = torch.randint(1, cfg.vocab_size, (1, 5))
    c1 = torch.randint(1, cfg.vocab_size, (1, 4))
    c2 = torch.randint(1, cfg.vocab_size, (1, 3))

    with omnispeed.apply(model, [_StreamingObserver()], cache_mode="dynamic") as rt:
        with rt.streaming_session() as scache:
            with torch.no_grad():
                with rt.phase_scope("prefill"):
                    out0 = model(c0, past_key_values=scache, use_cache=True)
                with rt.phase_scope("decode"):
                    _ = model(out0.logits[:, -1:].argmax(dim=-1), past_key_values=scache, use_cache=True)
                with rt.phase_scope("prefill"):
                    out1 = model(c1, past_key_values=scache, use_cache=True)
                with rt.phase_scope("decode"):
                    _ = model(out1.logits[:, -1:].argmax(dim=-1), past_key_values=scache, use_cache=True)
                with rt.phase_scope("prefill"):
                    _ = model(c2, past_key_values=scache, use_cache=True)
            # Still inside streaming session: `on_request_end` MUST NOT have fired prematurely!
            assert events == ["start:0"]
        # After exiting `streaming_session`: finalized exactly once with accumulated state!
        assert events == ["start:0", "end:3"]
        assert seen_chunks == [
            ("prefill", 0, 1),
            ("decode", 1, 1),
            ("prefill", 1, 2),
            ("decode", 2, 2),
            ("prefill", 2, 3),
        ]
        assert rt.results["stream_total_chunks"] == 3
        assert rt.stats["stream_chunks_processed"] == 3
        assert rt.stats["requests_completed"] == 1
        assert scache.logical_clock == 5 + 1 + 4 + 1 + 3


def test_ergonomics_helpers_and_static_effect_refinement_cpu() -> None:
    """Verify `ModalityMap.for_tower`, `validate_host_invariants`, `TokenPrune.select_from`, and refined static Loop guards."""
    from dataclasses import replace as dc_replace
    from omnispeed.core import (
        BackendCapabilityError,
        Compressor,
        ConfigValidationError,
        Modality,
        ModalityMap,
        Region,
        SiteBinding,
        Skip,
        TokenPrune,
    )

    # 1. `ModalityMap.for_tower` + `validate_host_invariants`:
    tmap = ModalityMap.for_tower(
        domain="vision",
        modality=Modality.VISION,
        native_coords=torch.arange(12, dtype=torch.int64).unsqueeze(0),
        media_counts=(4, 4, 4),
        batch_size=2,
        media_owner_samples=(0, 0, 1),
        chunk_counts=(2, 2, 4, 4),
        chunk_media_ids=(0, 0, 1, 2),
    )
    assert tmap.host_sample_valid_counts == (8, 4)
    assert tmap.host_modality_counts == {Modality.VISION: 12}
    assert tmap.host_sample_modality_counts == ({Modality.VISION: 8}, {Modality.VISION: 4})
    tmap.validate_host_invariants()
    with pytest.raises(ConfigValidationError, match="host_modality_counts"):
        dc_replace(tmap, host_modality_counts={Modality.VISION: 11}).validate_host_invariants()
    with pytest.raises(ConfigValidationError, match="host_sample_valid_counts"):
        dc_replace(tmap, host_sample_valid_counts=(7, 4)).validate_host_invariants()

    # 2. `TokenPrune.select_from` zero-sync (B=1 single-media) & dynamic multi-media/B=2 derivation:
    s1_map = ModalityMap.for_tower(
        domain="audio", modality=Modality.AUDIO,
        native_coords=torch.arange(6, dtype=torch.int64).unsqueeze(0), media_counts=(6,),
    )
    act_s1 = TokenPrune.select_from(s1_map, torch.tensor([0, 2, 4], dtype=torch.int64), allow_sync=False)
    assert act_s1.sample_counts == (3,) and act_s1.media_counts == (3,) and act_s1.modality_counts == {Modality.AUDIO: 3}

    keep_b2 = torch.tensor([0, 1, 4, 5, 6, 8, 9], dtype=torch.int64)
    act_b2 = TokenPrune.select_from(tmap, keep_b2, allow_sync=True)
    assert act_b2.sample_counts == (5, 2)
    assert act_b2.media_counts == (2, 3, 2)
    assert act_b2.chunk_counts == (2, 0, 3, 2)
    assert act_b2.modality_counts == {Modality.VISION: 7}
    assert act_b2.sample_modality_counts == ({Modality.VISION: 5}, {Modality.VISION: 2})
    pruned_map, _ = tmap.apply_select(
        keep_b2,
        sample_counts=act_b2.sample_counts,
        updated_media_counts=act_b2.media_counts,
        updated_chunk_counts=act_b2.chunk_counts,
        updated_modality_counts=act_b2.modality_counts,
        updated_sample_modality_counts=act_b2.sample_modality_counts,
    )
    pruned_map.validate_host_invariants()

    # 3. Refined `ActionEffectSpec.token_scope_all_tokens` & per-round block Skip static guards in `bind()`:
    loop_cfg = {
        "model_type": "qwen2_5_vl",
        "text_config": {"num_hidden_layers": 4, "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4},
        "vision_config": {"depth": 2, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "fullatt_block_indexes": [1]},
        "omnispeed_loop": {"body_layers": [1, 2], "num_rounds": 3},
    }

    class _LoopPartialHeadTextSkip(Compressor):
        def bindings(self, spec: object) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.1.attn", timing="pre", phases=("prefill",),
                    static_actions=(Skip(Region(target="attn", token_scope="text", heads=(0,)), kv_mode="keep"),),
                ),
            )

    class _LoopRoundBlockSkip(Compressor):
        def bindings(self, spec: object) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.1.block", timing="pre", phases=("prefill", "decode"), rounds=(0,),
                    static_actions=(Skip(Region(target="block", token_scope="all"), kv_mode="drop"),),
                ),
            )

    with pytest.raises(BackendCapabilityError, match="global head Skip"):
        omnispeed.bind(loop_cfg, _LoopPartialHeadTextSkip())
    with pytest.raises(BackendCapabilityError, match="rounds='all'"):
        omnispeed.bind(loop_cfg, _LoopRoundBlockSkip())


def test_calibrate_two_stage_fitprune_mixed_training_and_rollback_cpu() -> None:
    """Verify two-stage `calibrate()` with generator input, mixed submodule `training` restore, and FitPrune Stage-A."""
    from omnispeed.compressors.prune.image_llm import FitPrunePruner

    torch.manual_seed(77)
    cfg = TinyLLMConfig(num_hidden_layers=3, hidden_size=16, intermediate_size=32, num_attention_heads=4, num_key_value_heads=2, vocab_size=40)
    model = TinyLLM(cfg)
    model.train()
    model.layers[0].eval()
    model.layers[1].train()
    model.layers[2].eval()

    fit = FitPrunePruner(keep_ratio=0.5, stages=(1,), token_scope="text", min_keep=2)
    gen_inputs = (torch.randint(1, 30, (2, 10), dtype=torch.long) for _ in range(2))
    rt = omnispeed.calibrate(model, [fit], gen_inputs, max_samples=2)
    try:
        assert model.training is True
        assert model.layers[0].training is False
        assert model.layers[1].training is True
        assert model.layers[2].training is False
        assert fit.layer_scores and fit.layer_scores[0][0] == 1 and fit.layer_scores[0][1] > 0
        with torch.no_grad():
            out = model(torch.randint(1, 30, (2, 10), dtype=torch.long), use_cache=False)
        assert out.logits.shape[1] < 10 and torch.isfinite(out.logits).all()
    finally:
        rt.remove()

    # Mid-calibration exception must still restore mixed submodule `training` flags and leave model unmounted:
    bad_fit = FitPrunePruner(keep_ratio=0.5, stages=(1,), token_scope="text", min_keep=2)
    with pytest.raises(ConfigValidationError):
        omnispeed.calibrate(model, [bad_fit], [12345], max_samples=1)  # type: ignore[list-item]
    assert model.layers[0].training is False and model.layers[1].training is True
    assert "_omnispeed_runtime" not in model.__dict__


def test_disabled_allows_lossless_fusion_and_auxiliary_scope_preserves_gen_prev_phase_cpu() -> None:
    """Verify `disabled()` allows lossless `fuse_projections=True` and `auxiliary_scope()` preserves `_gen_prev_phase`."""
    from omnispeed.compressors.prune.basic import TokenSelectPruner

    torch.manual_seed(79)
    cfg = TinyLLMConfig(num_hidden_layers=2, hidden_size=16, intermediate_size=32, num_attention_heads=4, num_key_value_heads=2, vocab_size=40)
    model = TinyLLM(cfg).eval()
    ids = torch.randint(1, 30, (1, 8), dtype=torch.long)
    with torch.no_grad():
        dense_logits = model(ids, use_cache=False).logits
    with omnispeed.apply(model, [TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, target_modality="text")], fuse_projections=True) as rt:
        with rt.disabled(), torch.no_grad():
            dis_logits = model(ids, use_cache=False).logits
        torch.testing.assert_close(dis_logits, dense_logits, atol=1e-5, rtol=1e-5)

        rt.begin_prefill()
        rt.begin_generation_session()
        assert rt._gen_prev_phase == "prefill"
        with rt.auxiliary_scope(hooks="suspend"):
            assert rt._gen_prev_phase is None
            rt.begin_decode()
            rt.begin_generation_session()
            assert rt._gen_prev_phase == "decode"
        assert rt._gen_prev_phase == "prefill"
        rt.end_generation_session()
        assert rt._explicit_phase == "prefill"


def test_l0_kernels_standalone_ref_accel_cpu_parity() -> None:
    """Verify L0 `omnispeed._kernels.{int4,gdn,kv4}` CPU ref/accel parity."""
    from omnispeed._kernels import gdn as k_gdn, int4 as k_int4, kv4 as k_kv4

    torch.manual_seed(83)
    w = torch.randn(16, 32, dtype=torch.float32)
    qw, sc = k_int4.pack_symmetric_int4_ref(w, group_size=16)
    w_ref = k_int4.dequant_int4_ref(qw, sc, group_size=16, dtype=torch.float32)
    w_acc = k_int4.dequant_int4_accel(qw, sc, group_size=16, dtype=torch.float32)
    torch.testing.assert_close(w_ref, w_acc, atol=1e-5, rtol=1e-5)
    x = torch.randn(2, 4, 32, dtype=torch.float32)
    y_ref = k_int4.int4_mm_ref(x, qw, sc, group_size=16)
    torch.testing.assert_close(y_ref, torch.nn.functional.linear(x, w_ref), atol=1e-5, rtol=1e-5)

    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    g = -torch.rand(1, 2, 4).abs()
    beta = torch.sigmoid(torch.randn(1, 2, 4))
    o_ref, s_ref = k_gdn.chunk_gated_delta_rule_ref(q, k, v, g, beta, chunk_size=2)
    o_acc, s_acc = k_gdn.chunk_gated_delta_rule_accel(q, k, v, g, beta, chunk_size=2)
    torch.testing.assert_close(o_ref, o_acc, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_ref, s_acc, atol=1e-5, rtol=1e-5)

    # KV4 pack/unpack parity:
    kk = torch.randn(1, 2, 2, 8, 8)
    pk, ks, kz = k_kv4.pack_k_groups_ref(kk)
    uk = k_kv4.unpack_k_groups_ref(pk, ks, kz, out_dtype=torch.float32)
    assert uk.shape == kk.shape and torch.isfinite(uk).all()



