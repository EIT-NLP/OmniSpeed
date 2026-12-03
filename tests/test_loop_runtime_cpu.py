# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for `TinyLoopLLM`, cross-round KV reading, `LoopCacheManager`, & early-exit compaction."""

from __future__ import annotations


from dataclasses import dataclass
import time
from typing import Sequence

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import omnispeed
from omnispeed.backbones.projection import ManagedProjection
from omnispeed.backbones.qwen35 import build_spec as build_qwen35_spec
from omnispeed.backbones.tiny_loop_llm import TinyLoopLLM, TinyLoopLLMConfig
from omnispeed.compressors import (
    ATTN_SUBSET_OP,
    AttnMassProbe,
    FFN_SUBSET_OP,
    GDN_BUCKET_OP,
    GDNStateGroupBucket,
    LowRankFFNReplace,
    MWOPCompressor,
    SnapKVPruner,
    TokenSelectPruner,
    WeightQuantCompressor,
    WindowAttentionReplace,
)
from omnispeed.core import (
    ActionEffectSpec,
    AxisSegment,
    Compressor,
    ConfigValidationError,
    INFER_ALL,
    KVPrune,
    Modality,
    ModalityMap,
    PlanConflictError,
    ProjectionAxisSpec,
    Quant,
    Region,
    Replace,
    SingleSitePruner,
    SiteBinding,
    SiteContext,
    Skip,
    TokenPrune,
)
from omnispeed.core._gdn_math import (
    causal_conv1d_step_ref,
    compute_gdn_gates,
    recurrent_gated_delta_step_ref,
    rms_norm_gated,
    rms_norm_zero_centered,
)



def test_tiny_loop_llm_four_facts_cross_round_kv_reading() -> None:
    """Verify `report.html` §11.11 `[14, 12, 10]` frozen KV reads, non-resurrection, integrity guard, & head liveness."""
    torch.manual_seed(11)
    cfg = TinyLoopLLMConfig(num_hidden_layers=1, num_rounds=3, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)
    model = TinyLoopLLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 14))

    # Tokens 2, 5 exit after round 0 (d=0 -> 12 active in r=1); tokens 8, 11 exit after round 1 (d=1 -> 10 active in r=2):
    exit_depths = torch.full((1, 14), 2, dtype=torch.int64)
    exit_depths[0, [2, 5]] = 0
    exit_depths[0, [8, 11]] = 1

    # Fact 1 & Fact 3: `[14, 12, 10]` active queries, while round 2 still reads all 14 visible positions via `min(r, d_j)`!
    out = model(ids, token_exit_depths=exit_depths)
    assert model.last_round_query_lengths == [14, 12, 10]
    assert out.logits.shape == (1, 14, cfg.vocab_size)
    assert out.past_key_values is not None and out.past_key_values.loop_cache is not None
    lc = out.past_key_values.loop_cache
    assert lc.get_round_length(0, 0) == 14
    assert lc.get_round_length(0, 1) == 12
    assert lc.get_round_length(0, 2) == 10

    # Fact 2: `TokenPrune` at round 0 permanently removes positions from `_visible_mask` AND syncs `loop_h0`!
    @dataclass
    class _DropTwoRound0(Compressor):
        def bindings(self, spec: object) -> Sequence[SiteBinding]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.0.block",
                    phases=INFER_ALL,
                    timing="post",
                    rounds=(0,),
                    declared_effects=(ActionEffectSpec(action_kind="token_prune", target="tokens"),),
                ),
            )

        def on_post_site(self, ctx: SiteContext) -> TokenPrune:
            keep = torch.tensor([0, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13], dtype=torch.int64, device=ctx.hidden.device)
            return TokenPrune(
                kind="select", keep_indices=keep, sample_counts=(12,),
                modality_counts={Modality.TEXT: 12}, sample_modality_counts=({Modality.TEXT: 12},),
            )

    with omnispeed.apply(model, [_DropTwoRound0()]) as rt_prune:
        del rt_prune
        out_p = model(ids)
        assert model.last_round_query_lengths == [14, 12, 12]
        assert out_p.logits.shape == (1, 12, cfg.vocab_size)
        assert out_p.past_key_values is not None and out_p.past_key_values.loop_cache is not None
        vis_m = out_p.past_key_values.loop_cache._visible_mask
        assert vis_m is not None and int(vis_m.sum().item()) == 12
        assert not bool(vis_m[0, 2].item()) and not bool(vis_m[0, 5].item())

    # Fact 4a: `KVPrune` deleting a still-referenced frozen `d_j=0` slot raises `ConfigValidationError` immediately!
    @dataclass
    class _EvictFrozenSource(Compressor):
        visibility: str = "source_only"

        def bindings(self, spec: object) -> Sequence[SiteBinding]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.0.attn",
                    phases=INFER_ALL,
                    timing="post",
                    rounds=(0,),
                    declared_effects=(ActionEffectSpec(action_kind="kv_prune", target="kv_cache"),),
                ),
            )

        def on_post_site(self, ctx: SiteContext) -> KVPrune:
            # Drop position 2 (which exits at d_j = 0!) from round 0 KV cache:
            keep = torch.tensor([0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=torch.int64, device=ctx.hidden.device)
            return KVPrune(kind="evict", keep_indices=keep, visibility=self.visibility)  # type: ignore[arg-type]

    with omnispeed.apply(model, [_EvictFrozenSource("source_only")]):
        with pytest.raises(ConfigValidationError, match="physical source integrity violation"):
            model(ids, token_exit_depths=exit_depths)

    # With `visibility='remove_from_reads'`, position 2 is explicitly retired from `_visible_mask` and succeeds:
    with omnispeed.apply(model, [_EvictFrozenSource("remove_from_reads")]):
        out_rem = model(ids, token_exit_depths=exit_depths)
        assert out_rem.logits.shape == (1, 13, cfg.vocab_size)

    # Fact 4b: Intermediate-round `Head Skip(kv_mode='drop')` retains KV heads needed by later full-head rounds!
    @dataclass
    class _Round0HeadDrop(Compressor):
        def bindings(self, spec: object) -> Sequence[SiteBinding]:
            del spec
            act = Skip(Region("attn", token_scope="all", heads=(0, 1)), kv_mode="drop")
            return (
                SiteBinding(
                    site="llm.layer.0.attn",
                    phases=INFER_ALL,
                    timing="pre",
                    rounds=(0,),
                    static_actions=(act,),
                    declared_effects=(ActionEffectSpec(action_kind="skip", target="attn", kv_mode="drop", uses_partial_heads=True),),
                ),
            )

    with omnispeed.apply(model, [_Round0HeadDrop()]):
        out_hd = model(ids, token_exit_depths=exit_depths)
        assert out_hd.past_key_values is not None and out_hd.past_key_values.loop_cache is not None
        slot_r0 = out_hd.past_key_values.loop_cache._slots[(0, 0)]
        assert slot_r0.produced_kv_heads == frozenset({0, 1})

    # Fact 2b + Early-Exit Composition: tokens [2, 5] exit at `r=0`, then `r=1` prunes active slot 1 (canonical pos 1) —
    # exited tokens [2, 5] MUST remain visible in `_visible_mask` and `compose_path`!
    @dataclass
    class _DropOneAtRound(Compressor):
        round_idx: int = 1
        phases: tuple[str, ...] = INFER_ALL

        def bindings(self, spec: object) -> Sequence[SiteBinding]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.0.block",
                    phases=self.phases,  # type: ignore[arg-type]
                    timing="post",
                    rounds=(self.round_idx,),
                    declared_effects=(ActionEffectSpec(action_kind="token_prune", target="tokens"),),
                ),
            )

        def on_post_site(self, ctx: SiteContext) -> TokenPrune:
            n_cur = ctx.modality_map.num_tokens
            keep = torch.tensor([i for i in range(n_cur) if i != 1], dtype=torch.int64, device=ctx.hidden.device)
            n_out = int(keep.shape[0])
            return TokenPrune(
                kind="select", keep_indices=keep, sample_counts=(n_out,),
                modality_counts={Modality.TEXT: n_out}, sample_modality_counts=({Modality.TEXT: n_out},),
            )

    with omnispeed.apply(model, [_DropOneAtRound(round_idx=1, phases=INFER_ALL)]):
        out_ex_pr = model(ids, token_exit_depths=exit_depths)
        assert out_ex_pr.past_key_values is not None and out_ex_pr.past_key_values.loop_cache is not None
        vm_ep = out_ex_pr.past_key_values.loop_cache._visible_mask
        assert vm_ep is not None
        assert bool(vm_ep[0, 2].item()) and bool(vm_ep[0, 5].item())
        assert not bool(vm_ep[0, 1].item())
        assert int(vm_ep.sum().item()) == 13 == int(out_ex_pr.logits.shape[1])

    # Pruned `workload="train"` `labels` alignment on `TinyLoopLLM` (`loss > 0` and backward grads!):
    labels_tr = torch.full_like(ids, -100)
    labels_tr[:, -3:] = ids[:, -3:]
    model.train()
    try:
        model.zero_grad(set_to_none=True)
        with omnispeed.apply(
            model,
            [_DropOneAtRound(round_idx=0, phases=("train",))],
            workload="train",
        ):
            tr_loop = model(ids, labels=labels_tr, token_exit_depths=exit_depths)
            assert tr_loop.loss is not None and float(tr_loop.loss.item()) > 0.0
            tr_loop.loss.backward()
            assert model.embed_tokens.weight.grad is not None and float(model.embed_tokens.weight.grad.abs().sum().item()) > 0.0
        model.zero_grad(set_to_none=True)
    finally:
        model.eval()


def test_multimod_packed_scoring_and_2layer_mlp_invariants() -> None:
    """Guard Bug 1 (`packed_1d` multi-modality `SingleSitePruner`) and Bug 4 (2-layer non-gated MLP `gate_proj=None`)."""
    # 1. `packed_1d` multi-modality `SingleSitePruner` (`VISION + AUDIO` in one stream):
    @dataclass
    class _SimpleScorePruner(SingleSitePruner):
        site: str = "llm.layer.0.block"
        timing: str = "pre"  # type: ignore[assignment]
        keep_ratio: float | None = 0.5
        target_modality: str = "all"

        def score(self, ctx: SiteContext) -> torch.Tensor:
            return torch.arange(ctx.modality_map.num_tokens, dtype=torch.float32, device=ctx.hidden.device)

    pruner = _SimpleScorePruner()
    mmap = ModalityMap(
        domain="llm", version=0, layout="packed_1d", batch_size=2, seq_len=None,
        sample_id=torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64),
        media_id=torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int64),
        chunk_id=torch.zeros(10, dtype=torch.int64),
        modality=torch.tensor(
            [int(Modality.VISION)] * 4 + [int(Modality.AUDIO)] * 2 + [int(Modality.VISION)] * 2 + [int(Modality.AUDIO)] * 2,
            dtype=torch.int8,
        ),
        valid_mask=torch.ones(10, dtype=torch.bool),
        protected=torch.zeros(10, dtype=torch.bool),
        native_coords=torch.zeros((1, 10), dtype=torch.int64),
        mass=torch.ones(10, dtype=torch.float32),
        host_valid_count=10, host_protected_count=0,
        host_modality_counts={Modality.VISION: 6, Modality.AUDIO: 4},
        host_unprotected_modality_counts={Modality.VISION: 6, Modality.AUDIO: 4},
        host_sample_valid_counts=(6, 4),
        host_sample_protected_counts=(0, 0),
        host_sample_modality_counts=({Modality.VISION: 4, Modality.AUDIO: 2}, {Modality.VISION: 2, Modality.AUDIO: 2}),
        host_sample_unprotected_modality_counts=({Modality.VISION: 4, Modality.AUDIO: 2}, {Modality.VISION: 2, Modality.AUDIO: 2}),
    )
    req = omnispeed.core.RequestState(phase="prefill")
    req.register_domain(mmap)
    ctx = SiteContext(
        site="llm.layer.0.block", timing="pre", phase="prefill", call_key=("llm", 0),
        hidden=torch.randn(1, 10, 16), modality_map=mmap, request_state=req, compressor_id=1,
    )
    act = pruner.on_pre_site(ctx)
    assert isinstance(act, TokenPrune) and act.keep_indices is not None and int(act.keep_indices.numel()) == 5
    assert act.sample_counts == (3, 2)

    # 2. 2-layer non-gated GELU MLP (`gate_proj=None`) `FFN_SUBSET_OP` ref == accel:
    fc1 = nn.Linear(16, 32, bias=True)
    fc2 = nn.Linear(32, 16, bias=True)
    x_mlp = torch.randn(4, 16)
    ch_sel = torch.tensor([1, 4, 7, 15], dtype=torch.int64)
    out_r, _ = FFN_SUBSET_OP(x_mlp, None, fc1, fc2, F.gelu, 32, [(None, ch_sel)], seq_dim=0, prefer_ref=True)
    out_a, _ = FFN_SUBSET_OP(x_mlp, None, fc1, fc2, F.gelu, 32, [(None, ch_sel)], seq_dim=0, prefer_ref=False)
    assert torch.allclose(out_r, out_a, atol=1e-6, rtol=1e-6)

    # 3. Text-only `Qwen3NextForCausalLM` (`has_vision=False`) mounted `forward` + `generate` + `labels` smoke:
    from transformers.models.qwen3_next import Qwen3NextConfig, Qwen3NextForCausalLM

    q3n_cfg = Qwen3NextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        pad_token_id=0, eos_token_id=1,
    )
    q3n_cfg._attn_implementation = "eager"
    q3n = Qwen3NextForCausalLM(q3n_cfg).eval()
    in_n = torch.tensor([[0, 0, 11, 12, 13, 14], [21, 22, 23, 24, 25, 26]], dtype=torch.int64)
    am_n = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.int64)
    with torch.no_grad():
        base_n = q3n(input_ids=in_n, attention_mask=am_n, use_cache=False).logits
    with omnispeed.apply(q3n, [TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.75), MWOPCompressor(heads={3: (0,)}, phases=INFER_ALL)]) as rt_n:
        with torch.no_grad():
            gen_n = q3n.generate(input_ids=in_n, attention_mask=am_n, max_new_tokens=3, do_sample=False)
        assert gen_n.shape == (2, 9)
        assert len(rt_n.stats["op_counts"]) > 0
    with torch.no_grad():
        after_n = q3n(input_ids=in_n, attention_mask=am_n, use_cache=False).logits
    assert torch.allclose(base_n, after_n, atol=1e-5)


def test_loop_cache_batched_tier1_fastpath_and_tier2_parity_cpu() -> None:
    """Verify `LoopCacheManager` `B >= 1` zero-sync batched assembly, Tier-1 zero-copy fastpath, & 2D `KVPrune`."""
    from omnispeed.core._loop_cache import LoopCacheManager
    from omnispeed.core.types import KVPrune

    torch.manual_seed(17)
    bsz, h_kv, seq_len, head_dim = 2, 2, 6, 8

    # 1. Tier-1 uniform depth: zero-copy fastpath returns the round's tensor directly (`data_ptr` identical):
    lc_uni = LoopCacheManager(max_rounds=3)
    pos_u = lc_uni.init_step_positions(bsz, seq_len, torch.device("cpu"))
    k0 = torch.randn(bsz, h_kv, seq_len, head_dim)
    v0 = torch.randn(bsz, h_kv, seq_len, head_dim)
    k_eff, v_eff, p_eff, m_eff, is_fast = lc_uni.store_and_assemble_round_kv_batched(
        layer_idx=0, round_idx=0, k_new=k0, v_new=v0, active_positions_2d=pos_u
    )
    assert is_fast and k_eff.data_ptr() == k0.data_ptr() and v_eff.data_ptr() == v0.data_ptr()
    assert bool(m_eff.all()) and torch.equal(p_eff, pos_u)

    # 2. Tier-2 heterogeneous per-sample exit with left padding (`B = 2`), cross-round `min(r, d_j)` & gradient flow:
    valid_2d = torch.tensor([[False, False, True, True, True, True], [True, True, True, True, True, True]])
    lc_het = LoopCacheManager(max_rounds=3)
    pos_h = lc_het.init_step_positions(bsz, seq_len, torch.device("cpu"), valid_mask_2d=valid_2d)

    k_r0 = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)
    v_r0 = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)
    lc_het.store_and_assemble_round_kv_batched(
        layer_idx=0, round_idx=0, k_new=k_r0, v_new=v_r0, active_positions_2d=pos_h, active_valid_2d=valid_2d
    )
    # Sample 0 exits positions 2,3 at round 0; Sample 1 exits positions 0,1,2 at round 0:
    ex_r0 = torch.tensor([[False, False, True, True, False, False], [True, True, True, False, False, False]])
    lc_het.mark_exited_after_round(pos_h, ex_r0, round_idx=0)

    k_r1 = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)
    v_r1 = torch.randn(bsz, h_kv, seq_len, head_dim, requires_grad=True)
    k_ass, v_ass, p_ass, m_ass, is_fast_1 = lc_het.store_and_assemble_round_kv_batched(
        layer_idx=0, round_idx=1, k_new=k_r1, v_new=v_r1, active_positions_2d=pos_h, active_valid_2d=valid_2d & (~ex_r0)
    )
    assert not is_fast_1 and torch.equal(m_ass, valid_2d) and p_ass.shape == (bsz, seq_len)
    # Sample 0 pos 2,3 come from `k_r0`, pos 4,5 come from `k_r1`; Sample 1 pos 0,1,2 from `k_r0`, pos 3,4,5 from `k_r1`:
    assert torch.allclose(k_ass[0, :, 2:4], k_r0[0, :, 2:4])
    assert torch.allclose(k_ass[0, :, 4:6], k_r1[0, :, 4:6])
    assert torch.allclose(k_ass[1, :, 0:3], k_r0[1, :, 0:3])
    assert torch.allclose(k_ass[1, :, 3:6], k_r1[1, :, 3:6])
    # Autograd flows back through both frozen round-0 and active round-1 KV:
    (k_ass.sum() + v_ass.sum()).backward()
    assert k_r0.grad is not None and float(k_r0.grad[0, :, 2:4].abs().sum()) > 0.0
    assert k_r1.grad is not None and float(k_r1.grad[0, :, 4:6].abs().sum()) > 0.0

    # 3. `B = 2` batched `KVPrune` (`source_only` catches missing frozen source; `remove_from_reads` retires cleanly):
    keep_2d = torch.tensor([[0, 1, 3, 4, 5], [1, 2, 3, 4, 5]], dtype=torch.int64)
    lc_het.apply_kv_prune(0, KVPrune(kind="evict", keep_indices=keep_2d, call_key=("llm", 0, 0), visibility="source_only"))
    with pytest.raises(ConfigValidationError, match="physical source integrity violation"):
        lc_het.store_and_assemble_round_kv_batched(
            layer_idx=0, round_idx=2, k_new=k_r1.detach(), v_new=v_r1.detach(),
            active_positions_2d=pos_h, active_valid_2d=valid_2d & (~ex_r0),
        )
    # Retire via `remove_from_reads` on a clean manager:
    lc_rem = LoopCacheManager(max_rounds=3)
    pos_r = lc_rem.init_step_positions(bsz, seq_len, torch.device("cpu"))
    lc_rem.store_and_assemble_round_kv_batched(layer_idx=0, round_idx=0, k_new=k0, v_new=v0, active_positions_2d=pos_r)
    lc_rem.mark_exited_after_round(pos_r, torch.tensor([[True, False, False, False, False, False]] * 2), round_idx=0)
    lc_rem.apply_kv_prune(
        0, KVPrune(kind="evict", keep_indices=torch.tensor([1, 2, 3, 4, 5]), call_key=("llm", 0, 0), visibility="remove_from_reads")
    )
    _, _, _, vis_after, _ = lc_rem.store_and_assemble_round_kv_batched(
        layer_idx=0, round_idx=1, k_new=k0, v_new=v0, active_positions_2d=pos_r
    )
    assert not bool(vis_after[:, 0].any()) and bool(vis_after[:, 1:].all())


def test_qwen25_vl_loop_spec_and_configure_roundtrip_cpu() -> None:
    """Verify `configure_hf_loop` + `qwen25_vl.build_spec` declares `LoopSpec` and restores cleanly on exit."""
    from types import SimpleNamespace
    from omnispeed.backbones._loop_runner import configure_hf_loop

    dummy = SimpleNamespace(
        config=SimpleNamespace(
            model_type="qwen2_5_vl",
            text_config=SimpleNamespace(num_hidden_layers=8, hidden_size=64, intermediate_size=128, num_attention_heads=4),
            vision_config=SimpleNamespace(depth=4, hidden_size=32, intermediate_size=64, num_heads=4, fullatt_block_indexes=[3]),
            to_dict=lambda: {
                "model_type": "qwen2_5_vl",
                "text_config": {"num_hidden_layers": 8, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4},
                "vision_config": {"depth": 4, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "fullatt_block_indexes": [3]},
                **({"omnispeed_loop": dummy.config.omnispeed_loop} if hasattr(dummy.config, "omnispeed_loop") else {}),
            },
        )
    )
    assert not hasattr(dummy.config, "omnispeed_loop")
    with configure_hf_loop(
        dummy,  # type: ignore[arg-type]
        body_layers=(2, 3, 4),
        num_rounds=3,
        reinject_h0=True,
        exit_policy="modality",
        modality_exit_rounds={"vision": 0, "text": 2},
    ):
        spec = omnispeed.get_model_spec(dummy.config.to_dict())
        assert spec.loop_spec is not None
        assert spec.loop_spec.body_layers == (2, 3, 4) and spec.loop_spec.max_rounds == 3
        assert spec.components["llm"].max_rounds == 3
        assert any(sp.name == "loop_h0" for sp in spec.side_paths)
        plan = omnispeed.bind(spec, [])
        assert plan.spec.loop_spec is not None
    assert not hasattr(dummy.config, "omnispeed_loop")


def test_hf_loop_masked_freeze_then_compact_preserves_early_exits_cpu() -> None:
    """Lock Opus Stage-2 P1-1: r0 mask-frozen tokens survive r1 physical compaction without zeroing."""
    from omnispeed.backbones._loop_runner import LoopTransformConfig, run_hf_loop_body
    from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
    from omnispeed.core import Modality, ModalityMap, RequestState

    torch.manual_seed(41)
    cfg = TinyLLMConfig(num_hidden_layers=2, hidden_size=16, intermediate_size=32, num_attention_heads=2, num_key_value_heads=2)
    m = TinyLLM(cfg).eval()
    dev = torch.device("cpu")
    # B=2, q=5: Sample 0 = [VIDEO, TEXT*4] (5 valid), Sample 1 = [PAD, VISION, VISION, TEXT, TEXT] (4 valid).
    # modality_exit_rounds={"image": 0, "video": 1}:
    # - r0: Sample 1's 2 VISION tokens exit (next_cnts=(5,2), max=5 == cur_len -> will_compact=False, mask-frozen!).
    # - r1: Sample 0's 1 VIDEO token exits (next_cnts=(4,2), max=4 < 5 -> will_compact=True, physically compacts!).
    # At loop exit, Sample 1's VISION positions (indices 1, 2) MUST retain their non-zero r0 frozen states!
    mod_2d = torch.tensor(
        [
            [int(Modality.VIDEO), int(Modality.TEXT), int(Modality.TEXT), int(Modality.TEXT), int(Modality.TEXT)],
            [int(Modality.PAD), int(Modality.VISION), int(Modality.VISION), int(Modality.TEXT), int(Modality.TEXT)],
        ],
        dtype=torch.int8,
    )
    val_2d = torch.tensor([[True, True, True, True, True], [False, True, True, True, True]])
    entry_map = ModalityMap(
        domain="llm", version=0, layout="padded_3d", batch_size=2, seq_len=5,
        sample_id=torch.tensor([0] * 5 + [1] * 5, dtype=torch.int64),
        media_id=torch.full((10,), -1, dtype=torch.int64),
        chunk_id=torch.zeros(10, dtype=torch.int64),
        modality=mod_2d.reshape(-1), valid_mask=val_2d.reshape(-1),
        protected=torch.zeros(10, dtype=torch.bool),
        native_coords=torch.arange(5, dtype=torch.int64).repeat(2).unsqueeze(0),
        mass=torch.ones(10, dtype=torch.float32),
        host_valid_count=9, host_protected_count=0,
        host_modality_counts={Modality.VIDEO: 1, Modality.VISION: 2, Modality.TEXT: 6},
        host_unprotected_modality_counts={Modality.VIDEO: 1, Modality.VISION: 2, Modality.TEXT: 6},
        host_sample_valid_counts=(5, 4), host_sample_protected_counts=(0, 0),
        host_sample_modality_counts=({Modality.VIDEO: 1, Modality.TEXT: 4}, {Modality.VISION: 2, Modality.TEXT: 2}),
        host_sample_unprotected_modality_counts=({Modality.VIDEO: 1, Modality.TEXT: 4}, {Modality.VISION: 2, Modality.TEXT: 2}),
    )
    lcfg = LoopTransformConfig(body_layers=(0,), num_rounds=3, exit_policy="modality", modality_exit_rounds=(("image", 0), ("video", 1)))
    h_in = torch.randn(2, 5, 16)

    def _rope(h_t: torch.Tensor, mp: ModalityMap) -> tuple[torch.Tensor, torch.Tensor]:
        del mp
        s = int(h_t.shape[1])
        return torch.ones((int(h_t.shape[0]), s, 8), dtype=h_t.dtype), torch.zeros((int(h_t.shape[0]), s, 8), dtype=h_t.dtype)

    def _rot(_a: Any, x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        del c, s
        return x

    with omnispeed.apply(m, []) as rt:
        req = RequestState(phase="prefill")
        req.register_domain(entry_map)
        with torch.no_grad():
            h_out, _, _, _ = run_hf_loop_body(
                language_model=m, body_layers=(0,), loop_cfg=lcfg, hidden_states=h_in,
                position_embeddings=_rope(h_in, entry_map), cache_position=torch.arange(5, dtype=torch.int64),
                past_key_values=None, use_cache=False, cur_map=entry_map, req_state=req, runtime=rt,
                recompute_rope_fn=_rope, rotate_single_fn=_rot,
            )
            # Sample 1 alone (B=1) exits VISION at r0 and compacts immediately -> exact reference for Sample 1 VISION!
            m_s1 = ModalityMap(
                domain="llm", version=0, layout="padded_3d", batch_size=1, seq_len=4,
                sample_id=torch.zeros(4, dtype=torch.int64), media_id=torch.full((4,), -1, dtype=torch.int64),
                chunk_id=torch.zeros(4, dtype=torch.int64), modality=mod_2d[1, 1:], valid_mask=torch.ones(4, dtype=torch.bool),
                protected=torch.zeros(4, dtype=torch.bool), native_coords=torch.arange(4, dtype=torch.int64).unsqueeze(0),
                mass=torch.ones(4, dtype=torch.float32), host_valid_count=4, host_protected_count=0,
                host_modality_counts={Modality.VISION: 2, Modality.TEXT: 2},
                host_unprotected_modality_counts={Modality.VISION: 2, Modality.TEXT: 2},
                host_sample_valid_counts=(4,), host_sample_protected_counts=(0,),
                host_sample_modality_counts=({Modality.VISION: 2, Modality.TEXT: 2},),
                host_sample_unprotected_modality_counts=({Modality.VISION: 2, Modality.TEXT: 2},),
            )
            req1 = RequestState(phase="prefill")
            req1.register_domain(m_s1)
            h_s1, _, _, _ = run_hf_loop_body(
                language_model=m, body_layers=(0,), loop_cfg=lcfg, hidden_states=h_in[1:2, 1:, :],
                position_embeddings=_rope(h_in[1:2, 1:, :], m_s1), cache_position=torch.arange(4, dtype=torch.int64),
                past_key_values=None, use_cache=False, cur_map=m_s1, req_state=req1, runtime=rt,
                recompute_rope_fn=_rope, rotate_single_fn=_rot,
            )
        assert float(h_out[1, 1:3].abs().sum()) > 1e-3
        assert torch.allclose(h_out[1, 1:5], h_s1[0], atol=1e-5)


