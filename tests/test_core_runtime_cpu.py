# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for core invariants, `LayeredCache`, `OpImpl`, `bind()`, and `TinyLLM`."""

from __future__ import annotations

import copy
import inspect
import time

import pytest
import torch

import omnispeed
from omnispeed.backbones.qwen25_vl import build_spec as build_qwen25_spec
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors import (
    ATTN_SUBSET_OP,
    AttnMassProbe,
    BifocalPruner,
    BlockDropSkip,
    COMPACT_SCATTER_OP,
    FFN_SUBSET_OP,
    FastVPruner,
    HiddenStatsProbe,
    LINEAR_MERGE_OP,
    MWOPCompressor,
    RESTORE_TOKENS_OP,
    SELECT_TOKENS_OP,
    SUBSET_LINEAR_OP,
    ShortVSkip,
    SnapKVPruner,
    ToMePruner,
    TokenMergePruner,
    TokenSelectPruner,
)
from omnispeed.core import (
    BackendCapabilityError,
    Compressor,
    ConfigValidationError,
    DECODE_ONLY,
    DeltaStatus,
    INFER_ALL,
    KVPrune,
    LayeredCache,
    LayoutDelta,
    LayoutGraph,
    Modality,
    ModalityMap,
    PREFILL_ONLY,
    PatchConflictError,
    PlanConflictError,
    PrepareContext,
    RequestContext,
    RequestState,
    SiteBinding,
    SiteContext,
    TokenPrune,
    UnsupportedGenerationModeError,
    VIT_ATTN_MASS,
    resolve_positions,
)


def test_layout_delta_semiring_and_resolve_positions() -> None:
    dev = torch.device("cpu")
    m0 = ModalityMap.for_text_only(domain="vis", version=0, batch_size=1, seq_len=8, device=dev)

    src_to_dst = torch.tensor([0, 0, 1, 1, 2, 3, 3, 3], dtype=torch.int64)
    m1, d01, _ = m0.apply_merge(src_to_dst, None, num_out=4, position_policy="last_source")
    assert m1.mass.tolist() == [2.0, 2.0, 1.0, 3.0]
    assert m1.native_coords[0].tolist() == [1, 3, 4, 7]
    assert d01.status.tolist() == [
        DeltaStatus.MERGED, DeltaStatus.MERGED, DeltaStatus.MERGED, DeltaStatus.MERGED,
        DeltaStatus.INTACT, DeltaStatus.MERGED, DeltaStatus.MERGED, DeltaStatus.MERGED,
    ]

    m2, d12 = m1.apply_select(torch.tensor([0, 2, 3], dtype=torch.int64))
    graph = LayoutGraph()
    graph.register_map(m0)
    graph.add_edge(d01, m1)
    graph.add_edge(d12, m2)

    resolved = resolve_positions(graph, "vis", 0, torch.tensor([0, 2, 4, 6], dtype=torch.int64), target_domain="vis")
    assert resolved.flat_indices.tolist() == [0, -1, 1, 2]
    assert resolved.status.tolist() == [DeltaStatus.MERGED, DeltaStatus.DROPPED, DeltaStatus.INTACT, DeltaStatus.MERGED]

    d_empty = LayoutDelta.from_old_to_new(
        src_domain="vis", src_version=2, dst_domain="vis", dst_version=3,
        num_in=3, num_out=0, old_to_new=torch.tensor([-1, -1, -1], dtype=torch.int64),
    )
    assert d_empty.status.tolist() == [DeltaStatus.DROPPED] * 3


def test_layered_cache_dynamic_and_static_modes_parity() -> None:
    torch.manual_seed(0)
    dyn = LayeredCache(num_layers=3, mode="dynamic")
    sta = LayeredCache(num_layers=3, mode="static", max_cache_len=16)

    for layer_idx, length in ((0, 6), (1, 4), (2, 2)):
        k = torch.randn(1, 2, length, 8)
        v = torch.randn(1, 2, length, 8)
        kd, vd = dyn.update(k, v, layer_idx)
        ks, vs = sta.update(k, v, layer_idx)
        assert kd.shape[2] == length
        assert ks.shape[2] == 16
        assert torch.allclose(kd, ks[:, :, :length, :])
        assert torch.allclose(vd, vs[:, :, :length, :])

    dyn.advance_logical_clock(10)
    sta.advance_logical_clock(10)
    assert dyn.get_seq_length() == 10 and dyn.get_seq_length(2) == 10
    assert sta.get_seq_length() == 10 and sta.get_seq_length(2) == 10
    assert dyn.layer_lengths_snapshot() == (6, 4, 2)
    assert sta.layer_lengths_snapshot() == (6, 4, 2)

    mask = sta.build_static_additive_mask(1, 1, batch_size=1, dtype=torch.float32, device=torch.device("cpu"))
    allowed = (mask[0, 0, 0] == 0.0).tolist()
    assert allowed == ([True] * 5 + [False] * 11)

    # Dynamic Prefill -> Static Decode handoff (`to_static` & pointer-preserving `adopt_dynamic_prefix` + `int32 seqused_k`).
    dyn.rope_deltas = torch.tensor([[-3]], dtype=torch.int64)
    reusable_sta = LayeredCache(num_layers=3, mode="static", max_cache_len=16)
    reusable_sta.adopt_dynamic_prefix(dyn)
    k0_ptr = reusable_sta.get_static_bshd_buffers(0)[0].data_ptr()
    seq0_ref = reusable_sta.get_seqused_k(0)
    assert seq0_ref.dtype == torch.int32 and seq0_ref.tolist() == [6]
    assert reusable_sta.get_seqused_k(1).tolist() == [4]
    assert reusable_sta.get_static_bshd_buffers(0)[0][0].shape == (16, 2, 8)
    assert torch.count_nonzero(reusable_sta.get_static_bshd_buffers(0)[0][:, 6:]) == 0
    assert reusable_sta.logical_clock == 10 and torch.equal(reusable_sta.rope_deltas, dyn.rope_deltas)

    # Second dynamic request with shorter KV must zero stale tail in-place and preserve buffer & `seqused_k` pointers!
    dyn2 = LayeredCache(num_layers=3, mode="dynamic")
    dyn2.update(torch.ones(1, 2, 3, 8), torch.ones(1, 2, 3, 8), 0)
    dyn2.advance_logical_clock(5)
    reusable_sta.adopt_dynamic_prefix(dyn2)
    assert reusable_sta.get_static_bshd_buffers(0)[0].data_ptr() == k0_ptr
    assert reusable_sta.get_seqused_k(0).data_ptr() == seq0_ref.data_ptr()
    assert seq0_ref.tolist() == [3] and reusable_sta.get_seqused_k(1).tolist() == [0]
    assert torch.count_nonzero(reusable_sta.get_static_bshd_buffers(0)[0][:, 3:]) == 0
    assert torch.count_nonzero(reusable_sta.get_static_bshd_buffers(1)[0]) == 0

    # In-place `to_static(max_cache_len)` conversion followed by 1-token Decode update.
    dyn_inplace = LayeredCache(num_layers=3, mode="dynamic")
    k_pre, v_pre = torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    dyn_inplace.update(k_pre, v_pre, 0)
    dyn_inplace.advance_logical_clock(5)
    dyn_inplace.to_static(12)
    assert dyn_inplace.mode == "static" and dyn_inplace.get_seqused_k(0).dtype == torch.int32
    k_dec, v_dec = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8)
    dyn_inplace.update(k_dec, v_dec, 0)
    assert dyn_inplace.get_seqused_k(0).tolist() == [6]
    k_buf_0, _ = dyn_inplace.get_static_bshd_buffers(0)
    assert torch.allclose(k_buf_0[:, :5].transpose(1, 2), k_pre)
    assert torch.allclose(k_buf_0[:, 5:6].transpose(1, 2), k_dec)


def test_op_impl_reference_parity_and_sentinel_safety() -> None:
    torch.manual_seed(7)
    x = torch.randn(1, 6, 16, requires_grad=True)
    keep = torch.tensor([0, 2, 4, 5], dtype=torch.int64)
    ref_sel, _ = SELECT_TOKENS_OP(x, keep, seq_dim=1, prefer_ref=True)
    acc_sel, cnt_sel = SELECT_TOKENS_OP(x, keep, seq_dim=1, prefer_ref=False)
    assert torch.allclose(ref_sel, acc_sel)
    assert cnt_sel.input_tokens == 6 and cnt_sel.output_tokens == 4

    # Non-unit weights + `-1` dropped entries must normalize per bucket and never corrupt slot `num_out - 1`.
    dst = torch.tensor([0, -1, 0, 1, -1, 1], dtype=torch.int64)
    w = torch.tensor([2.0, 99.0, 6.0, 4.0, 88.0, 6.0], dtype=torch.float32)
    ref_m, _ = LINEAR_MERGE_OP(x, dst, w, num_out=2, seq_dim=1, prefer_ref=True)
    acc_m, _ = LINEAR_MERGE_OP(x, dst, w, num_out=2, seq_dim=1, prefer_ref=False)
    assert torch.allclose(ref_m, acc_m, atol=1e-6)
    acc_m.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad[0, 1], torch.zeros(16))

    # Compact bypass scatter parity + backward identity gradient on skipped slots.
    res_full = torch.randn(1, 6, 16, requires_grad=True)
    sub_out = torch.randn(1, 3, 16, requires_grad=True)
    act_idx = torch.tensor([0, 3, 5], dtype=torch.int64)
    ref_sc, _ = COMPACT_SCATTER_OP(res_full, sub_out, act_idx, seq_dim=1, prefer_ref=True)
    acc_sc, _ = COMPACT_SCATTER_OP(res_full, sub_out, act_idx, seq_dim=1, prefer_ref=False)
    assert torch.allclose(ref_sc, acc_sc, atol=1e-6)
    acc_sc.sum().backward()
    assert res_full.grad is not None and sub_out.grad is not None

    lin = torch.nn.Linear(16, 12, bias=True)
    in_sel = torch.tensor([1, 3, 5, 7], dtype=torch.int64)
    out_sel = torch.tensor([0, 4, 9], dtype=torch.int64)
    ref_l, _ = SUBSET_LINEAR_OP(x.detach(), lin.weight, lin.bias, in_sel, out_sel, prefer_ref=True)
    acc_l, _ = SUBSET_LINEAR_OP(x.detach(), lin.weight, lin.bias, in_sel, out_sel, prefer_ref=False)
    assert torch.allclose(ref_l, acc_l, atol=1e-6)

    # Quantized/packed `ManagedProjection` compatibility: full call routes to `module(x)`; subset slice raises `BackendCapabilityError`.
    from omnispeed.backbones.spec import ManagedProjection
    from omnispeed.core import ProjectionAxisSpec

    class _FakeHummingLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("packed", torch.zeros((12, 2), dtype=torch.int32))

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return inp[..., :12] * 2.0

    mp_quant = ManagedProjection("llm.layer.0.attn.o_proj", _FakeHummingLayer(), {"head": ProjectionAxisSpec("head", 1, 4, 4)})
    assert torch.allclose(mp_quant.project(x.detach()), x.detach()[..., :12] * 2.0)
    with pytest.raises(BackendCapabilityError, match="2D floating-point weight"):
        mp_quant.project(x.detach(), in_sel=in_sel)

    # Pre-fused QKV / gate_up model (missing `q_proj` / `gate_proj` attributes) must still mount `TokenPrune / Skip` cleanly!
    fused_tiny = TinyLLM(TinyLLMConfig(num_hidden_layers=2)).eval()
    delattr(fused_tiny.layers[0].self_attn, "q_proj")
    delattr(fused_tiny.layers[0].mlp, "gate_proj")
    with omnispeed.apply(fused_tiny, [BlockDropSkip(site="llm.layer[0].block", token_scope="all", phases=INFER_ALL)]):
        out_fused = fused_tiny(torch.tensor([[1, 2, 3, 4]]), use_cache=False)
        assert out_fused.logits.shape == (1, 4, fused_tiny.config.vocab_size)


def test_bind_fast_preflight_and_conflict_checks() -> None:
    cfg = TinyLLMConfig(num_hidden_layers=6).to_dict()
    spec = omnispeed.get_model_spec(cfg)
    plan = omnispeed.bind(
        spec,
        [
            {"method": "token_select", "site": "llm.layer[1].block", "keep_ratio": 0.5},
            {"method": "block_drop", "site": "llm.layer[3].block", "token_scope": "all"},
        ],
    )
    assert spec.model_type == 'tiny_llm'
    assert plan.touched_layers("llm") == (1, 3)

    # Whole-block `kv_mode='drop'` on `prefill` only (missing `decode`) must fail-fast at `bind()`.
    with pytest.raises(PlanConflictError):
        omnispeed.bind(
            spec,
            [BlockDropSkip(site="llm.layer.2.block", token_scope="all", phases=PREFILL_ONLY)],
            workload="infer",
        )

    # `TokenPrune` on `.attn` / `.ffn` is forbidden, while `Skip` and `KVPrune` on sublayers succeed!
    with pytest.raises(PlanConflictError):
        omnispeed.bind(
            spec,
            [TokenSelectPruner(site="llm.layer.2.attn", timing="post", keep_ratio=0.5)],
        )
    spec_4l = omnispeed.get_model_spec(
        TinyLLMConfig(num_hidden_layers=4, hidden_size=32, intermediate_size=64, num_attention_heads=4).to_dict()
    )
    plan_1b = omnispeed.bind(
        spec_4l,
        [
            {"method": "mwop", "preset": "tiny_llm_mwop_demo"},
            {"method": "shortv", "replaced_layers": [3], "target": "block", "kv_mode": "keep"},
            {"method": "snapkv", "site": "llm.layer[2].attn", "max_capacity_prompt": 16, "window_size": 4, "min_keep": 4},
        ],
    )
    assert plan_1b.touched_layers("llm") == (0, 1, 2, 3)
    with pytest.raises(ConfigValidationError, match="num_layers"):
        omnispeed.bind(TinyLLMConfig(num_hidden_layers=6).to_dict(), [{"method": "mwop", "preset": "tiny_llm_mwop_demo"}])

    # Encoder `merge_unit=4` must reject incomplete 2x2 patch groups and `TokenMergePruner`.
    qwen_spec = build_qwen25_spec(
        {
            "model_type": "qwen2_5_vl",
            "text_config": {"num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4},
        }
    )
    with pytest.raises(ConfigValidationError):
        omnispeed.bind(qwen_spec, [TokenSelectPruner(site="vision.layer[7].block", keep_indices=(0, 1, 2, 4))])
    omnispeed.bind(qwen_spec, [TokenSelectPruner(site="vision.layer[7].block", keep_indices=(0, 1, 2, 3, 8, 9, 10, 11))])
    with pytest.raises(ConfigValidationError):
        omnispeed.bind(qwen_spec, [TokenMergePruner(site="vision.layer[7].block", position_policy="last_source")])

    # `Merge` without explicit `position_policy` must fail-fast.
    with pytest.raises(ConfigValidationError):
        TokenPrune(kind="merge", src_to_dst=torch.tensor([0, 0]), num_out=1, position_policy=None)


def test_tiny_llm_zero_vision_smoke_signature_deepcopy_and_restoration() -> None:
    torch.manual_seed(42)
    teacher = TinyLLM(TinyLLMConfig(num_hidden_layers=4)).eval()
    student = copy.deepcopy(teacher).eval()
    orig_sig = inspect.signature(student.forward)

    input_ids = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31]], dtype=torch.int64)
    native_gen = student.generate(input_ids, max_new_tokens=4)

    # 1. Empty recipe: zero patches, exact parity, and deepcopy guard still active.
    with omnispeed.apply(student, []) as rt_empty:
        assert rt_empty.plan.is_noop
        with pytest.raises(PatchConflictError):
            copy.deepcopy(student)
        assert torch.equal(student.generate(input_ids, max_new_tokens=4), native_gen)

    # 2. Full-keep `Select(keep=arange)` in both `pre` & `post` timings and dynamic/static `LayeredCache` == native!
    for c_mode in ("dynamic", "static"):
        with omnispeed.apply(
            student,
            [TokenSelectPruner(site="llm.layer[0].block", timing="pre", keep_ratio=1.0), TokenSelectPruner(site="llm.layer[1].block", timing="post", keep_ratio=1.0)],
            cache_mode=c_mode, max_cache_len=32 if c_mode == "static" else None, debug_checks=True,
        ) as rt_id:
            assert inspect.signature(student.forward) == orig_sig
            with pytest.raises(PatchConflictError):
                copy.deepcopy(student)
            assert torch.equal(student.generate(input_ids, max_new_tokens=4), native_gen)
            assert rt_id.stats["layer_kv_lengths"] == (11, 11, 11, 11) and rt_id.stats["logical_clock"] == 11

    # 3. `timing='pre'` prune + `min_keep > pool` clamp + static vs dynamic partial `BlockDrop` logits parity!
    class _SubsetSkip(Compressor):
        def bindings(self, spec):
            del spec
            return (SiteBinding(site="llm.layer.2.block", timing="pre", phases=INFER_ALL),)

        def on_pre_site(self, ctx):
            del ctx
            from omnispeed.core import Region, Skip

            return Skip(region=Region(target="block", token_scope=torch.tensor([1, 2], dtype=torch.int64)), kv_mode="drop")

    combo_recipe = [
        TokenSelectPruner(site="llm.layer[0].block", timing="pre", keep_tokens=4, min_keep=99),
        _SubsetSkip(),
    ]
    with omnispeed.apply(student, combo_recipe, cache_mode="dynamic", debug_checks=True):
        out_dyn = student.generate(input_ids, max_new_tokens=3)
    with omnispeed.apply(student, combo_recipe, cache_mode="static", max_cache_len=32, debug_checks=True):
        out_sta = student.generate(input_ids, max_new_tokens=3)
    assert torch.equal(out_dyn, out_sta)

    # 4. Multi-site Prune + Merge + Static BlockDrop + Multi-turn warm-cache phase check + Restoration.
    seen_phases: list[str] = []

    class _PhaseProbe(Compressor):
        def bindings(self, spec):
            del spec
            return (SiteBinding(site="llm.layer.0.block", timing="pre", phases=INFER_ALL, mode="read_only"),)

        def on_request_start(self, ctx: RequestContext) -> None:
            seen_phases.append(f"start:{ctx.phase}")

        def on_pre_site(self, ctx):
            seen_phases.append(ctx.phase)
            return None

    recipe = [
        _PhaseProbe(),
        TokenSelectPruner(site="llm.layer[0].block", keep_tokens=6),
        TokenMergePruner(site="llm.layer[1].block", merge_factor=2, position_policy="last_source"),
        BlockDropSkip(site="llm.layer[2].block", token_scope="all", phases=INFER_ALL),
    ]
    rt = omnispeed.apply(student, recipe, debug_checks=True)
    try:
        assert inspect.signature(student.forward) == orig_sig
        assert torch.equal(teacher.generate(input_ids, max_new_tokens=4), native_gen)

        shared_cache = rt.create_cache(raw_q_len=8, max_new_tokens=8)
        comp_gen = student.generate(input_ids, max_new_tokens=3, past_key_values=shared_cache)
        assert comp_gen.shape == (1, 11)
        assert rt.stats["layer_kv_lengths"] == (10, 9, 0, 6)
        assert rt.stats["logical_clock"] == 10
        assert shared_cache.request_state is None

        # Turn 2 reusing `shared_cache` (`logical_clock == 10 > 0`) MUST still start at `phase == 'prefill'`!
        seen_phases.clear()
        _ = student.generate(input_ids[:, :4], max_new_tokens=2, past_key_values=shared_cache)
        assert seen_phases[:3] == ["start:prefill", "prefill", "decode"]

        # Contiguous left-padding succeeds; discontiguous internal zeros fail-fast!
        padded_ok = student(input_ids, attention_mask=torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]]), use_cache=False)
        assert torch.isfinite(padded_ok.logits).all()
        with pytest.raises(ConfigValidationError):
            student(input_ids, attention_mask=torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1]]), use_cache=False)
    finally:
        rt.remove()
        rt.remove()

    # 5. `on_teardown` exception resilience: must still execute remaining teardowns and clean `_omnispeed_runtime`.
    teardown_log: list[str] = []

    class _TeardownRecorder(Compressor):
        def __init__(self, tag: str, fail: bool = False) -> None:
            self.tag = tag
            self.fail = fail

        def bindings(self, spec):
            del spec
            return (SiteBinding(site="llm.layer.0.block", timing="post", phases=PREFILL_ONLY, mode="read_only"),)

        def on_teardown(self, ctx: PrepareContext) -> None:
            del ctx
            teardown_log.append(self.tag)
            if self.fail:
                raise RuntimeError("boom")

    rt_td = omnispeed.apply(student, [_TeardownRecorder("first"), _TeardownRecorder("second", fail=True)])
    with pytest.raises(RuntimeError, match="boom"):
        rt_td.remove()
    assert teardown_log == ["second", "first"]
    assert "_omnispeed_runtime" not in student.__dict__
    assert torch.equal(student.generate(input_ids, max_new_tokens=4), native_gen)


def test_tiny_llm_train_shift_labels_alignment_and_protection() -> None:
    torch.manual_seed(99)
    model = TinyLLM(TinyLLMConfig(num_hidden_layers=3)).train()
    input_ids = torch.tensor([[2, 4, 6, 8, 10, 12]], dtype=torch.int64)
    labels = torch.tensor([[-100, -100, 6, -100, 10, 12]], dtype=torch.int64)

    # Full-keep training loss must match native `TinyLLM` exactly.
    native_loss = model(input_ids, labels=labels, use_cache=False).loss
    assert native_loss is not None
    with omnispeed.apply(model, [TokenSelectPruner(site="llm.layer[0].block", keep_ratio=1.0)], workload="train"):
        id_loss = model(input_ids, labels=labels, use_cache=False).loss
        assert id_loss is not None and torch.allclose(id_loss, native_loss, atol=1e-6)

    # Interleaved supervised labels split unprotected pool into multiple odd segments: `TokenMergePruner` must not drop protected slots!
    with omnispeed.apply(
        model,
        [
            TokenMergePruner(site="llm.layer[0].block", merge_factor=2, position_policy="last_source"),
            BlockDropSkip(site="llm.layer[1].block", token_scope="all", phases=INFER_ALL),
        ],
        workload="train",
        debug_checks=True,
    ):
        out = model(input_ids, labels=labels, use_cache=False)
        assert out.loss is not None and out.loss.requires_grad
        out.loss.backward()
        # Layer 1 skip is `INFER_ALL` (not `train`), so layer 1 parameters MUST receive gradients in `train` phase!
        assert model.layers[1].mlp.down_proj.weight.grad is not None

    with omnispeed.apply(
        model,
        [TokenSelectPruner(site="llm.layer[0].block", keep_indices=(0, 1, 4, 5))],
        workload="train",
    ):
        with pytest.raises(ConfigValidationError, match="shift_labels != -100"):
            model(input_ids, labels=labels, use_cache=False)


def test_mwop_shortv_ref_vs_accel_and_p_neq_d() -> None:
    torch.manual_seed(123)
    model = TinyLLM(TinyLLMConfig(num_hidden_layers=4, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)).eval()
    input_ids = torch.tensor([[2, 5, 8, 11, 14, 17, 20, 23, 26, 29]], dtype=torch.int64)
    native_gen = model.generate(input_ids, max_new_tokens=4)

    # 1. Direct `FFN_SUBSET_OP` & `ATTN_SUBSET_OP` `ref_fn` vs `accel_fn` parity across partitions & all-`-inf` rows.
    x = torch.randn(1, 6, 32)
    vis_idx = torch.tensor([1, 2, 3], dtype=torch.int64)
    txt_idx = torch.tensor([0, 4, 5], dtype=torch.int64)
    ch_vis = torch.tensor([0, 2, 4, 8, 16], dtype=torch.int64)
    ch_txt = torch.arange(64, dtype=torch.int64)
    mlp = model.layers[0].mlp
    ffn_ref, _ = FFN_SUBSET_OP(
        x, mlp.gate_proj, mlp.up_proj, mlp.down_proj, torch.nn.functional.silu, 64,
        [(vis_idx, ch_vis), (txt_idx, ch_txt)], seq_dim=1, prefer_ref=True,
    )
    ffn_acc, _ = FFN_SUBSET_OP(
        x, mlp.gate_proj, mlp.up_proj, mlp.down_proj, torch.nn.functional.silu, 64,
        [(vis_idx, ch_vis), (txt_idx, ch_txt)], seq_dim=1, prefer_ref=False,
    )
    assert torch.allclose(ffn_ref, ffn_acc, atol=1e-5)

    attn = model.layers[0].self_attn
    pos_ids = torch.arange(6, dtype=torch.int64)[None, :]
    cos, sin = model.rotary_emb(x, pos_ids)
    from omnispeed.backbones.tiny_llm import _rotate_1d_single

    def _rope(q_t, k_t, qr, kr):
        if q_t.shape[2] > 0:
            q_t = _rotate_1d_single(q_t, cos.index_select(1, qr) if qr is not None else cos, sin.index_select(1, qr) if qr is not None else sin)
        if k_t.shape[2] > 0:
            k_t = _rotate_1d_single(k_t, cos.index_select(1, kr) if kr is not None else cos, sin.index_select(1, kr) if kr is not None else sin)
        return q_t, k_t

    # Cut row 0 self-attention on head 0 (all-`-inf` row!) + disable head 1 completely + freeze visual rows!
    cut_m = torch.zeros((6, 6), dtype=torch.bool)
    cut_m[0, :] = True
    cut_m[4:, 1:4] = True
    c_mask = torch.where(
        torch.tril(torch.ones((6, 6), dtype=torch.bool))[None, None],
        torch.zeros((), dtype=torch.float32),
        torch.full((), torch.finfo(torch.float32).min, dtype=torch.float32),
    )
    (a_ref, _), _ = ATTN_SUBSET_OP(
        x, q_proj=attn.q_proj, k_proj=attn.k_proj, v_proj=attn.v_proj, o_proj=attn.o_proj,
        num_heads=4, num_kv_heads=2, head_dim=8, scaling=attn.scaling, apply_rope_fn=_rope,
        past_key_values=None, layer_idx=0, use_cache=False, base_causal_mask=c_mask,
        active_q_rows=txt_idx, kv_mode="keep", head_groups=[((0, 2), cut_m), ((3,), None)], prefer_ref=True,
    )
    (a_acc, _), _ = ATTN_SUBSET_OP(
        x, q_proj=attn.q_proj, k_proj=attn.k_proj, v_proj=attn.v_proj, o_proj=attn.o_proj,
        num_heads=4, num_kv_heads=2, head_dim=8, scaling=attn.scaling, apply_rope_fn=_rope,
        past_key_values=None, layer_idx=0, use_cache=False, base_causal_mask=c_mask,
        active_q_rows=txt_idx, kv_mode="keep", head_groups=[((0, 2), cut_m), ((3,), None)], prefer_ref=False,
    )
    assert not torch.isnan(a_acc).any() and torch.allclose(a_ref, a_acc, atol=1e-5)

    # 1b. Non-zero `down_proj.bias` with 0 retained channels & `float16` all-cut row anti-causal leak check.
    down_biased = torch.nn.Linear(64, 32, bias=True)
    ch_empty = torch.empty(0, dtype=torch.int64)
    fb_ref, _ = FFN_SUBSET_OP(
        x, mlp.gate_proj, mlp.up_proj, down_biased, torch.nn.functional.silu, 64,
        [(vis_idx, ch_empty), (txt_idx, ch_vis)], seq_dim=1, prefer_ref=True,
    )
    fb_acc, _ = FFN_SUBSET_OP(
        x, mlp.gate_proj, mlp.up_proj, down_biased, torch.nn.functional.silu, 64,
        [(vis_idx, ch_empty), (txt_idx, ch_vis)], seq_dim=1, prefer_ref=False,
    )
    assert torch.allclose(fb_ref, fb_acc, atol=1e-5)

    x_fp16 = x.to(torch.float16)
    c_mask_fp16 = torch.where(
        torch.tril(torch.ones((6, 6), dtype=torch.bool))[None, None],
        torch.zeros((), dtype=torch.float16),
        torch.full((), torch.finfo(torch.float16).min, dtype=torch.float16),
    )
    attn16 = copy.deepcopy(attn).half()
    id_o = torch.nn.Linear(32, 32, bias=False, dtype=torch.float16)
    torch.nn.init.eye_(id_o.weight)
    (a16_acc, probs16), _ = ATTN_SUBSET_OP(
        x_fp16, q_proj=attn16.q_proj, k_proj=attn16.k_proj, v_proj=attn16.v_proj, o_proj=id_o,
        num_heads=4, num_kv_heads=2, head_dim=8, scaling=attn16.scaling, apply_rope_fn=lambda q_t, k_t, qr, kr: (q_t, k_t),
        past_key_values=None, layer_idx=0, use_cache=False, base_causal_mask=c_mask_fp16,
        active_q_rows=None, kv_mode="keep", head_groups=[((0, 1, 2, 3), cut_m)], prefer_ref=False,
    )
    assert probs16 is None and torch.all(a16_acc[:, 0, :] == 0)

    # 2. `MWOP` 4-state `P-only / D-only / P==D / P!=D` (with active `all_text` routes & `static` cache parity!).
    p_cfg = {"text_scope": "all_text", "heads": {0: [0, 1]}, "t2t": {1: [2]}, "ffn_all": {2: list(range(32))}, "ffn_text": {3: [0, 1, 2, 3]}}
    d_cfg = {"text_scope": "all_text", "heads": {0: [2]}, "t2t": {1: [0]}, "ffn_text": {2: list(range(16))}}
    for mwop_inst in (
        MWOPCompressor(prefill_config=p_cfg, decode_config=None, kv_mode="drop"),  # P-only (auto-promotes KV to keep!)
        MWOPCompressor(prefill_config=None, decode_config=d_cfg),  # D-only
        MWOPCompressor(heads={0: [0, 1]}, t2t={1: [2]}, text_scope="all_text", ffn_text={2: list(range(16))}, phases=INFER_ALL, kv_mode="drop"),
        MWOPCompressor(prefill_config=p_cfg, decode_config=d_cfg, kv_mode="drop"),  # P != D
    ):
        with omnispeed.apply(model, [mwop_inst], prefer_ref=True, debug_checks=True) as rt_ref:
            c_ref = rt_ref.create_cache(raw_q_len=10, max_new_tokens=6)
            rt_ref.begin_prefill()
            o_ref0 = model(input_ids, past_key_values=c_ref, use_cache=True).logits
            rt_ref.begin_decode()
            o_ref1 = model(input_ids[:, -1:], past_key_values=c_ref, use_cache=True).logits
        for c_mode in ("dynamic", "static"):
            with omnispeed.apply(model, [mwop_inst], cache_mode=c_mode, max_cache_len=32, prefer_ref=False, debug_checks=True) as rt_acc:
                assert rt_acc.stats["weight_accounting"] == "1x_shared"
                c_acc = rt_acc.create_cache(raw_q_len=10, max_new_tokens=6)
                rt_acc.begin_prefill()
                o_acc0 = model(input_ids, past_key_values=c_acc, use_cache=True).logits
                rt_acc.begin_decode()
                o_acc1 = model(input_ids[:, -1:], past_key_values=c_acc, use_cache=True).logits
                # Warm-cache 2nd turn Prefill (`P-only` & `P!=D` historical `_kv_scope_tags` check):
                rt_acc.begin_prefill()
                _ = model(input_ids[:, :4], past_key_values=c_acc, use_cache=True).logits
            assert torch.allclose(o_ref0, o_acc0, atol=1e-5)
            assert torch.allclose(o_ref1, o_acc1, atol=1e-5)

    # Verify `inference_mode` -> `train` backward & `MWOP(decode)` + other-layer `BlockDropSkip` compatibility!
    combo_bd = [
        MWOPCompressor(prefill_config={"text_scope": "all_text", "t2t": {1: [2]}}, decode_config=d_cfg),
        BlockDropSkip(site="llm.layer[3].block", token_scope="all", kv_mode="drop", phases=INFER_ALL),
    ]
    with torch.inference_mode():
        with omnispeed.apply(model, combo_bd, cache_mode="static", max_cache_len=32) as rt_bd:
            _ = model.generate(input_ids, max_new_tokens=3)
    train_m = TinyLLM(TinyLLMConfig(num_hidden_layers=4)).train()
    with omnispeed.apply(train_m, [MWOPCompressor(ffn_text={1: [0, 1, 2, 3]}, phases=("train",))], workload="train"):
        loss = train_m(input_ids, labels=input_ids).loss
        assert loss is not None
        loss.backward()

    # 3. `ShortV` (`target='block' | 'ffn' | 'attn'`, `kv_mode='keep'`) `ref_fn` vs `accel_fn` parity & KV preservation.
    shortv_recipe = [
        ShortVSkip(replaced_layers=(1,), target="block", token_scope="text", kv_mode="keep", phases=PREFILL_ONLY),
        ShortVSkip(replaced_layers=(2,), target="ffn", token_scope="text", phases=PREFILL_ONLY),
        ShortVSkip(replaced_layers=(3,), target="attn", token_scope="text", kv_mode="keep", phases=PREFILL_ONLY),
    ]
    with omnispeed.apply(model, shortv_recipe, prefer_ref=True) as rt_sv_ref:
        c_svr = rt_sv_ref.create_cache(raw_q_len=10, max_new_tokens=3)
        rt_sv_ref.begin_prefill()
        sv_ref0 = model(input_ids, past_key_values=c_svr, use_cache=True).logits
        rt_sv_ref.begin_decode()
        sv_ref1 = model(input_ids[:, -1:], past_key_values=c_svr, use_cache=True).logits
    with omnispeed.apply(model, shortv_recipe, prefer_ref=False) as rt_sv_acc:
        c_sva = rt_sv_acc.create_cache(raw_q_len=10, max_new_tokens=3)
        rt_sv_acc.begin_prefill()
        sv_acc0 = model(input_ids, past_key_values=c_sva, use_cache=True).logits
        assert c_sva.layer_lengths_snapshot() == (10, 10, 10, 10)
        rt_sv_acc.begin_decode()
        sv_acc1 = model(input_ids[:, -1:], past_key_values=c_sva, use_cache=True).logits
    assert torch.allclose(sv_ref0, sv_acc0, atol=1e-5)
    assert torch.allclose(sv_ref1, sv_acc1, atol=1e-5)
    assert torch.equal(model.generate(input_ids, max_new_tokens=4), native_gen)


def test_snapkv_fastv_probes_and_bifocal_math() -> None:
    torch.manual_seed(77)
    model = TinyLLM(TinyLLMConfig(num_hidden_layers=4)).eval()
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]], dtype=torch.int64)

    # 1. `SnapKV` (`KVPrune`) + `FastV` (`AttnScoreQuery` -> `TokenPrune`) + `Probes` across dynamic & static `LayeredCache`!
    kv_recipe = [
        FastVPruner(prune_layer=0, keep_tokens=8, target_modality="text", min_keep=1),
        SnapKVPruner(site="llm.layer[2].attn", max_capacity_prompt=5, window_size=3, kernel_size=3, min_keep=4),
        HiddenStatsProbe(site="llm.layer[0,2].block"),
        AttnMassProbe(site="llm.layer[1].attn"),
    ]
    with omnispeed.apply(model, kv_recipe, cache_mode="dynamic", debug_checks=True) as rt_dyn:
        gen_dyn = model.generate(input_ids, max_new_tokens=3)
        assert rt_dyn.stats["layer_kv_lengths"] == (14, 11, 7, 11)
        assert rt_dyn.stats["logical_clock"] == 14
        assert "hidden_stats/llm.layer.0.block:post" in rt_dyn.results
        assert "attn_mass/llm.layer.1.attn" in rt_dyn.results
    with omnispeed.apply(model, kv_recipe, cache_mode="static", max_cache_len=32, debug_checks=True) as rt_sta:
        gen_sta = model.generate(input_ids, max_new_tokens=3)
        assert rt_sta.stats["layer_kv_lengths"] == (14, 11, 7, 11)
    assert torch.equal(gen_dyn, gen_sta)

    # 2. Standalone `BifocalPruner` cross-stage (`vision_image -> projector`) zero-sync math & lineage check.
    bifocal = BifocalPruner(s1_frac=0.5, block=2, respool=True, respool_pos=True, s1_merge="near")
    req = RequestState(phase="prefill", debug_checks=True)
    dev = torch.device("cpu")
    vis_m = ModalityMap.for_text_only(domain="vision_image", version=1, batch_size=1, seq_len=64, device=dev)
    proj_m = ModalityMap(
        domain="projector", version=0, layout="packed_1d", batch_size=1, seq_len=None,
        sample_id=torch.zeros(16, dtype=torch.int64), media_id=torch.zeros(16, dtype=torch.int64),
        chunk_id=torch.zeros(16, dtype=torch.int64), modality=torch.full((16,), int(Modality.VISION), dtype=torch.int8),
        valid_mask=torch.ones(16, dtype=torch.bool), protected=torch.zeros(16, dtype=torch.bool),
        native_coords=torch.arange(16, dtype=torch.int64).unsqueeze(0).expand(3, 16).clone(),
        mass=torch.full((16,), 4.0), host_valid_count=16, host_protected_count=0,
        host_modality_counts={Modality.VISION: 16}, host_unprotected_modality_counts={Modality.VISION: 16},
    )
    req.register_domain(vis_m)
    req.layout_graph.add_edge(
        LayoutDelta.from_old_to_new(
            src_domain="vision_image", src_version=1, dst_domain="projector", dst_version=0,
            num_in=64, num_out=16, old_to_new=torch.arange(16, dtype=torch.int64).repeat_interleave(4),
        ),
        proj_m,
    )
    req_ctx = RequestContext(
        phase="prefill", request_state=req,
        raw_inputs={"image_grid_thw": torch.tensor([[1, 8, 8]]), "input_ids": torch.tensor([[1, 99, 99, 99, 99, 5, 6]])},
        embed_tokens_fn=model.embed_tokens,
    )
    bifocal.on_request_start(req_ctx)
    req.signals[(("vision", 3), "vision.layer.3.block", VIT_ATTN_MASS)] = torch.rand(64) + 0.1
    v_ctx = SiteContext(
        site="vision.layer.3.block", timing="post", phase="prefill", call_key=("vision", 3),
        hidden=torch.randn(64, 32), modality_map=vis_m, request_state=req, compressor_id=id(bifocal),
    )
    assert bifocal.on_post_site(v_ctx) is None
    p_ctx = SiteContext(
        site="projector", timing="post", phase="prefill", call_key="projector",
        hidden=torch.randn(16, 32), modality_map=proj_m, request_state=req, compressor_id=id(bifocal),
    )
    act = bifocal.on_post_site(p_ctx)
    assert isinstance(act, TokenPrune) and act.kind == "merge" and act.num_out == 8
    assert act.rep_indices is not None and int(act.rep_indices.shape[0]) == 8
    assert bool((act.rep_indices[1:] > act.rep_indices[:-1]).all())

    # 3. 2D per-KV-head `KVPrune` (`evict` & `merge_kv`) dynamic vs static parity + `SnapKV(keep_ratio)` + JSON roundtrip + conflict gates!
    import json

    c_d2 = LayeredCache(num_layers=1, mode="dynamic")
    c_s2 = LayeredCache(num_layers=1, mode="static", max_cache_len=16)
    k_in = torch.randn(1, 2, 6, 8)
    v_in = torch.randn(1, 2, 6, 8)
    c_d2.update(k_in, v_in, 0)
    c_s2.update(k_in, v_in, 0)
    keep_2d = torch.tensor([[0, 2, 4, 5], [1, 2, 3, 5]], dtype=torch.int64)
    c_d2.apply_kv_prune(0, KVPrune.evict(keep_2d))
    c_s2.apply_kv_prune(0, KVPrune.evict(keep_2d))
    assert torch.allclose(c_d2._k_store[0], c_s2.get_static_bshd_buffers(0)[0][:, :4].transpose(1, 2))
    dst_2d = torch.tensor([[0, 0, 1, -1], [0, 1, 1, 1]], dtype=torch.int64)
    w_2d = torch.tensor([[1.0, 3.0, 2.0, 0.0], [1.0, 1.0, 2.0, 0.0]], dtype=torch.float32)
    c_d2.apply_kv_prune(0, KVPrune.merge_kv(dst_2d, w_2d, num_out=2))
    c_s2.apply_kv_prune(0, KVPrune.merge_kv(dst_2d, w_2d, num_out=2))
    assert torch.allclose(c_d2._k_store[0], c_s2.get_static_bshd_buffers(0)[0][:, :2].transpose(1, 2), atol=1e-5)

    skv_ratio = SnapKVPruner(site="llm.layer[1].attn", keep_ratio=0.5, window_size=2, kernel_size=3, min_keep=2)
    with omnispeed.apply(model, [skv_ratio], cache_mode="dynamic") as rt_skv:
        _ = model.generate(input_ids, max_new_tokens=2)
        assert rt_skv.stats["layer_kv_lengths"][1] == 6 + 1  # 12 * 0.5 == 6 + 1 decode step
        json_str = json.dumps(rt_skv.plan.to_dict())
        re_parsed = omnispeed.recipe.parse_recipe(json.loads(json_str)["recipe"])
        assert len(re_parsed) == 1 and isinstance(re_parsed[0], SnapKVPruner) and re_parsed[0].keep_ratio == 0.5

    spec_t = omnispeed.get_model_spec(model)
    with pytest.raises(PlanConflictError):
        omnispeed.bind(spec_t, [ShortVSkip(replaced_layers=(1,), target="block", kv_mode="keep"), MWOPCompressor(heads={1: [0]})])
    with pytest.raises(ConfigValidationError):
        FastVPruner(prune_layer=1, timing="pre")
    with pytest.raises(PlanConflictError):
        omnispeed.bind(spec_t, [SnapKVPruner(site="llm.layer[1].attn")], workload="train")


def test_layout_graph_project_mass_conserves_across_restore() -> None:
    """Mass-conserving extensive signal projection across one-to-many `ToMe` Restore + `2x2` projector merge."""
    g = LayoutGraph()
    dev = torch.device("cpu")
    m0 = ModalityMap.for_text_only(domain="vision_image", version=0, batch_size=1, seq_len=4, device=dev)
    m1 = ModalityMap.for_text_only(domain="vision_image", version=1, batch_size=1, seq_len=3, device=dev)
    m2 = ModalityMap.for_text_only(domain="vision_image", version=2, batch_size=1, seq_len=4, device=dev)
    mp = ModalityMap.for_text_only(domain="projector", version=0, batch_size=1, seq_len=2, device=dev)
    for mm in (m0, m1, m2, mp):
        g.register_map(mm)
    # ToMe merges patch {0, 1} -> cluster 0, keeps patch 2 -> 1, patch 3 -> 2:
    g.add_edge(
        LayoutDelta(
            src_domain="vision_image", src_version=0, dst_domain="vision_image", dst_version=1,
            num_in=4, num_out=3, old_to_new=torch.tensor([0, 0, 1, 2]),
            status=torch.zeros(4, dtype=torch.int8), rep_old=torch.tensor([0, 2, 3]),
        )
    )
    # Restore broadcasts cluster 0 -> {0, 1} (multiplicity m_0 = 2), cluster 1 -> {2} (m_1 = 1), cluster 2 -> {3} (m_2 = 1);
    # matches real `ModalityMap.apply_restore` where `num_in == anc.num_tokens == 4` while `new_to_old` indexes `[0, 3)`:
    g.add_edge(
        LayoutDelta(
            src_domain="vision_image", src_version=1, dst_domain="vision_image", dst_version=2,
            num_in=4, num_out=4, old_to_new=torch.arange(4, dtype=torch.int64),
            status=torch.zeros(4, dtype=torch.int8), rep_old=torch.arange(4, dtype=torch.int64),
            new_to_old=torch.tensor([0, 0, 1, 2]), restore_from_node=("vision_image", 0),
        )
    )
    # Projector merges {0, 2} -> bin 0 and {1, 3} -> bin 1:
    g.add_edge(
        LayoutDelta(
            src_domain="vision_image", src_version=2, dst_domain="projector", dst_version=0,
            num_in=4, num_out=2, old_to_new=torch.tensor([0, 1, 0, 1]),
            status=torch.zeros(4, dtype=torch.int8), rep_old=torch.tensor([0, 1]),
        )
    )

    # `compose_path` still rejects crossing Restore, while `project_mass` splits cluster 0 evenly (6.0 -> 3.0 + 3.0):
    with pytest.raises(ConfigValidationError, match="Restore"):
        g.compose_path("vision_image", 1, "projector", 0)
    mass_v1 = torch.tensor([6.0, 2.0, 4.0], dtype=torch.float32)
    mass_restored = g.project_mass("vision_image", 1, mass_v1, target_domain="vision_image", target_version=2)
    torch.testing.assert_close(mass_restored, torch.tensor([3.0, 3.0, 2.0, 4.0]))
    mass_proj = g.project_mass("vision_image", 1, mass_v1, target_domain="projector", target_version=0)
    torch.testing.assert_close(mass_proj, torch.tensor([5.0, 7.0]))
    assert torch.isclose(mass_proj.sum(), mass_v1.sum())



