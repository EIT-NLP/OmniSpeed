# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for public extension contracts, MoE, and `SFT / KD / DPO / GRPO / RSI` invariants."""

from __future__ import annotations

import torch
from torch import nn

import omnispeed
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.backbones.tiny_loop_llm import TinyLoopLLM, TinyLoopLLMConfig
from omnispeed.compressors import (
    BlockDropSkip,
    LowRankFFNReplace,
    MWOPCompressor,
    TokenSelectPruner,
    WeightQuantCompressor,
    WindowAttentionReplace,
)
from omnispeed.core import (
    AttnScoreQuery,
    AuxModelSpec,
    BackendCapabilityError,
    Compressor,
    ConfigValidationError,
    INFER_ALL,
    IndexSelection,
    LLM_ATTN_O_IN,
    LLM_ATTN_OUT,
    LLM_ATTN_QK,
    LLM_FFN_OUT,
    LLM_MOE_ROUTER_LOGITS,
    LLM_ROPE_COS_SIN,
    Modality,
    PatchConflictError,
    PlanConflictError,
    PrepareContext,
    Region,
    RequestContext,
    SiteBinding,
    SiteContext,
    Skip,
    TokenPrune,
)
from omnispeed.integrations.ms_swift_rl import (
    compute_compressed_dpo_logps,
    compute_compressed_per_token_logps,
    compute_compressor_reinforce_loss,
    compute_self_kd_loss,
)
import pytest


def _make_dense_tiny(num_layers: int = 4, hidden_size: int = 32, inter_size: int = 64) -> TinyLLM:
    torch.manual_seed(7)
    cfg = TinyLLMConfig(
        vocab_size=96,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return TinyLLM(cfg).eval()


def _make_moe_tiny(num_layers: int = 3) -> TinyLLM:
    torch.manual_seed(11)
    cfg = TinyLLMConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
    )
    return TinyLLM(cfg).eval()


def test_prepare_context_public_contract_and_aux_model_lifecycle() -> None:
    """`PrepareContext` exposes zero `.runtime` leak, manages submodules/operators, and unloads `AuxModelSpec` on `remove()`."""
    assert "runtime" not in PrepareContext.__dataclass_fields__
    loaded_flag = {"count": 0}

    class _CustomPublicCompressor(Compressor):
        def aux_models(self) -> tuple[AuxModelSpec, ...]:
            return (
                AuxModelSpec(
                    name="tiny_scorer",
                    model_id_or_path="in_memory",
                    loader_kind="custom",
                    custom_loader=lambda: (loaded_flag.__setitem__("count", loaded_flag["count"] + 1) or nn.Linear(32, 1)),
                ),
            )

        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (SiteBinding(site="llm.layer.1.block", timing="pre", phases=INFER_ALL, mode="read_only"),)

        def on_prepare(self, ctx: PrepareContext) -> None:
            blk = ctx.get_module("llm.layer.1.block", role="block")
            probe_head = nn.Linear(32, 4, bias=False)
            ctx.attach_submodule(blk, "_ext_probe_head", probe_head)
            scorer = ctx.aux_model("tiny_scorer")
            assert isinstance(scorer, nn.Linear)
            assert not scorer.weight.requires_grad

        def on_pre_site(self, ctx: SiteContext) -> None:
            scorer = ctx.aux_model("tiny_scorer")
            val = scorer(ctx.hidden.to(torch.float32)).mean()
            ctx.publish_result("aux_score", float(val.detach().cpu()))

    model = _make_dense_tiny()
    blk1 = model.layers[1]
    assert not hasattr(blk1, "_ext_probe_head")
    with omnispeed.apply(model, [_CustomPublicCompressor()]) as rt:
        assert hasattr(blk1, "_ext_probe_head")
        assert loaded_flag["count"] == 1
        _ = model(input_ids=torch.tensor([[1, 2, 3, 4]]))
        assert "aux_score" in rt.results
    assert not hasattr(blk1, "_ext_probe_head")


def test_auxiliary_scope_run_layers_and_readout_isolation_during_generate() -> None:
    """Nested `run_auxiliary`, `SiteContext.run_layers`, `LLM_ROPE_COS_SIN`, and `readout_*` never corrupt outer `generate()`."""
    model = _make_dense_tiny(num_layers=4, hidden_size=128, inter_size=128)
    input_ids = torch.tensor([[3, 5, 7, 9, 11, 13]])
    base_gen = model.generate(input_ids=input_ids, max_new_tokens=4)

    class _NestedInspector(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.1.block",
                    timing="pre",
                    phases=("prefill",),
                    mode="read_only",
                    signals=(LLM_ROPE_COS_SIN,),
                ),
            )

        def on_request_start(self, ctx: RequestContext) -> None:
            if ctx.phase == "prefill":
                aux_out = ctx.run_auxiliary(input_ids=torch.tensor([[2, 4, 6]]), use_cache=False)
                ctx.publish_result("aux_prefill_shape", tuple(aux_out.logits.shape))

        def on_pre_site(self, ctx: SiteContext) -> None:
            cos_sin = ctx.signal(LLM_ROPE_COS_SIN)
            assert isinstance(cos_sin, tuple) and len(cos_sin) == 2
            spec_h = ctx.run_layers(ctx.hidden, start_layer=1, end_layer=3)
            lp = ctx.readout_logprobs(spec_h, positions=torch.tensor([0, 2]))
            top_v, top_i = ctx.readout_topk(spec_h, k=5, positions=torch.tensor([-1 % spec_h.shape[1]]))
            assert lp.shape == (1, 2, 96)
            assert top_v.shape == (1, 1, 5) and top_i.shape == (1, 1, 5)
            ctx.publish_result("spec_checked", True)

    with omnispeed.apply(model, [_NestedInspector(), WeightQuantCompressor(bits=4, group_size=128)]) as rt:
        q_base = None
        with rt.auxiliary_scope(hooks="suspend"):
            q_base = model(input_ids=input_ids, use_cache=False).logits
        gen_out = model.generate(input_ids=input_ids, max_new_tokens=4)
        assert gen_out.shape == base_gen.shape
        assert rt.results["aux_prefill_shape"] == (1, 3, 96)
        assert rt.results["spec_checked"] is True
        assert q_base is not None and q_base.shape == (1, 6, 96)


def test_weighted_attn_query_index_selection_post_attn_mix_restore_and_log_mass() -> None:
    """Covers `AttnScoreQuery('weighted')`, `IndexSelection`, `post_attn`, `merge(normalize_weights=False)`, `mix`, `restore('value')`, & `log_mass_bias`."""
    model = _make_dense_tiny(num_layers=4)
    ids = torch.tensor([[4, 8, 12, 16, 20, 24]])

    # 1. Weighted AttnScoreQuery + post_attn + unnormalized merge + log_mass_bias:
    q_sig = AttnScoreQuery(query_mode="weighted", reduce_heads="mean", weight_key="sparse_q_w")

    class _WeightedAndUnnormMerge(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(site="llm.layer.0.block", timing="pre", phases=("prefill",), mode="read_only"),
                SiteBinding(site="llm.layer.0.post_attn", timing="post", phases=("prefill",), signals=(q_sig,)),
            )

        def on_pre_site(self, ctx: SiteContext) -> None:
            w = torch.tensor([[0.0, 0.2, 0.0, 0.8, 0.0, 0.0]], dtype=torch.float32)
            ctx.publish_query_weights("sparse_q_w", w)

        def on_post_site(self, ctx: SiteContext) -> TokenPrune:
            scores = ctx.signal(q_sig)
            assert scores is not None and scores.shape[-1] == 6
            # Merge slots (1, 2) -> slot 1 with unnormalized weights=1.0 (sum instead of mean):
            dst = torch.tensor([0, 1, 1, 2, 3, 4], dtype=torch.int64)
            w_m = torch.ones(6, dtype=torch.float32)
            rep = torch.tensor([0, 1, 3, 4, 5], dtype=torch.int64)
            return TokenPrune.merge(
                dst, w_m, num_out=5, position_policy="anchor", rep_indices=rep, normalize_weights=False, sample_counts=(5,)
            )

    win_mass = WindowAttentionReplace(site="llm.layer.2.attn", window_size=4, sink_size=1, log_mass_bias=True)
    with omnispeed.apply(model, [_WeightedAndUnnormMerge(), win_mass]) as rt:
        out = model(input_ids=ids, use_cache=False)
        assert out.logits.shape == (1, 5, 96)
        assert rt.stats["requests_completed"] == 1

    # 2. IndexSelection non-destructive sparse KV read (prefer_ref=True vs False parity):
    class _DynamicSparseKV(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            from omnispeed.core import ActionEffectSpec

            eff = ActionEffectSpec("skip", "attn", kv_mode="keep", uses_kv_scope=True)
            return (SiteBinding(site="llm.layer.1.attn", timing="pre", phases=("decode",), declared_effects=(eff,)),)

        def on_pre_site(self, ctx: SiteContext) -> Skip | None:
            if ctx.phase != "decode" or not ctx.has_cache:
                return None
            kv_len = ctx.layer_kv_length(1)
            keep_k = min(3, kv_len)
            idx = torch.arange(kv_len - keep_k, kv_len, dtype=torch.int64)[None, :]
            cnt = torch.tensor([keep_k], dtype=torch.int32)
            return Skip(Region(target="attn", kv_scope=IndexSelection(idx, cnt, capacity=4)), kv_mode="keep")

    with omnispeed.apply(model, [_DynamicSparseKV()], prefer_ref=True) as rt_ref:
        c_ref = rt_ref.create_cache()
        _ = model(input_ids=ids, past_key_values=c_ref, use_cache=True)
        d_ref = model(input_ids=torch.tensor([[28]]), past_key_values=c_ref, use_cache=True).logits
        assert c_ref.layer_lengths_snapshot()[1] == 7  # Full KV preserved!
    with omnispeed.apply(model, [_DynamicSparseKV()], prefer_ref=False) as rt_acc:
        c_acc = rt_acc.create_cache()
        _ = model(input_ids=ids, past_key_values=c_acc, use_cache=True)
        d_acc = model(input_ids=torch.tensor([[28]]), past_key_values=c_acc, use_cache=True).logits
    assert torch.allclose(d_ref, d_acc, atol=1e-5)

    # 3. TokenPrune.mix + TokenPrune.restore(mode="value") + TinyLoopLLM post_attn:
    class _MixAndValueRestore(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(site="llm.layer.0.block", timing="post", phases=("prefill",)),
                SiteBinding(site="llm.layer.2.block", timing="post", phases=("prefill",)),
            )

        def on_post_site(self, ctx: SiteContext) -> TokenPrune:
            if ctx.site == "llm.layer.0.block":
                # Mix 6 tokens -> 4 tokens with overlapping lineage (token 2 contributes to dst 1 & dst 2):
                rows = torch.tensor([0, 1, 2, 2, 3, 3, 3], dtype=torch.int64)
                cols = torch.tensor([0, 1, 2, 2, 3, 4, 5], dtype=torch.int64)
                ws = torch.tensor([1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
                reps = torch.tensor([0, 1, 3, 5], dtype=torch.int64)
                return TokenPrune.mix(rows, cols, ws, num_out=4, rep_indices=reps, sample_counts=(4,))
            full_vals = torch.zeros((1, 6, 32), dtype=ctx.hidden.dtype)
            return TokenPrune.restore("llm.layer.0.block", mode="value", values=full_vals)

    with omnispeed.apply(model, [_MixAndValueRestore()]):
        restored_out = model(input_ids=ids, use_cache=False)
        assert restored_out.logits.shape == (1, 6, 96)

    loop_m = TinyLoopLLM(
        TinyLoopLLMConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_rounds=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    pruner_pa = TokenSelectPruner(site="llm.layer.0.post_attn", keep_ratio=0.75, phases=("prefill",), rounds=(0,))
    with omnispeed.apply(loop_m, [pruner_pa]):
        assert loop_m(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])).logits.shape[1] == 6


@pytest.mark.parametrize("gc_mode", ["none", "reentrant", "non_reentrant"])
def test_autograd_observe_and_retain_single_fire_under_gradient_checkpointing(gc_mode: str) -> None:
    """`autograd='observe'` and `'retain'` fire once per site and populate signal `.grad` across eager & GC."""
    model = _make_dense_tiny(num_layers=3).train()
    if gc_mode == "reentrant":
        model.gradient_checkpointing_enable({"use_reentrant": True})
    elif gc_mode == "non_reentrant":
        model.gradient_checkpointing_enable({"use_reentrant": False})

    fire_counts: dict[str, int] = {"obs": 0}
    grad_norms: dict[str, float] = {}

    class _TaylorGradProbe(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.1.block",
                    timing="post",
                    phases=("train",),
                    mode="read_only",
                    autograd="observe",
                ),
                SiteBinding(
                    site="llm.layer.1.attn",
                    timing="post",
                    phases=("train",),
                    mode="read_only",
                    autograd="retain",
                    signals=(LLM_ATTN_O_IN, LLM_ATTN_OUT, LLM_ATTN_QK),
                ),
                SiteBinding(
                    site="llm.layer.1.ffn",
                    timing="post",
                    phases=("train",),
                    mode="read_only",
                    autograd="retain",
                    signals=(LLM_FFN_OUT,),
                ),
            )

        def on_post_site(self, ctx: SiteContext) -> None:
            st = ctx.state
            if ctx.site == "llm.layer.1.attn":
                st["o_in"] = ctx.signal(LLM_ATTN_O_IN)
                st["attn_out"] = ctx.signal(LLM_ATTN_OUT)
                st["qk"] = ctx.signal(LLM_ATTN_QK)
            elif ctx.site == "llm.layer.1.ffn":
                st["ffn_out"] = ctx.signal(LLM_FFN_OUT)

        def on_site_grad(self, ctx: SiteContext, grad: torch.Tensor) -> None:
            if ctx.site == "llm.layer.1.block":
                fire_counts["obs"] += 1
                grad_norms["block_grad"] = float(grad.norm().detach().cpu())

        def on_request_end(self, ctx: RequestContext) -> None:
            st = ctx.state_for(self)
            if "o_in" in st and st["o_in"] is not None and st["o_in"].grad is not None:
                grad_norms["o_in_grad"] = float(st["o_in"].grad.norm().detach().cpu())
            if "ffn_out" in st and st["ffn_out"] is not None and st["ffn_out"].grad is not None:
                grad_norms["ffn_out_grad"] = float(st["ffn_out"].grad.norm().detach().cpu())
            if "qk" in st and st["qk"] is not None and st["qk"][0].grad is not None:
                grad_norms["q_grad"] = float(st["qk"][0].grad.norm().detach().cpu())

    with omnispeed.apply(model, [_TaylorGradProbe()], workload="train") as rt:
        ids = torch.tensor([[2, 5, 8, 11, 14]])
        labels = torch.tensor([[-100, -100, 8, 11, 14]])
        out = model(input_ids=ids, labels=labels)
        assert rt.stats["requests_completed"] == 0  # Deferred until finish_backward!
        out.loss.backward()
        rt.finish_backward()
        assert rt.stats["requests_completed"] == 1
        assert fire_counts["obs"] == 1
        assert grad_norms.get("block_grad", 0.0) > 0.0
        assert grad_norms.get("o_in_grad", 0.0) > 0.0
        assert grad_norms.get("ffn_out_grad", 0.0) > 0.0
        assert grad_norms.get("q_grad", 0.0) > 0.0


def test_moe_backbone_contracts_router_signals_and_honest_capability_guards() -> None:
    """`TinyMoEMLP` supports `TokenPrune`, `attn` ops, `LLM_MOE_ROUTER_LOGITS`, `aux_loss`, and guards dense-only FFN ops."""
    moe = _make_moe_tiny(num_layers=3)
    spec = omnispeed.bind(moe, []).spec
    assert spec.ffn_schemas[0].is_moe and spec.ffn_schemas[0].num_experts == 4

    # Dense-FFN transforms on MoE FFN must fail-fast with BackendCapabilityError:
    with pytest.raises(BackendCapabilityError, match="MoE"):
        omnispeed.bind(moe, [LowRankFFNReplace(rank=8, site="llm.layer.0.ffn")])
    with pytest.raises(BackendCapabilityError, match="MoE"):
        omnispeed.bind(moe, [MWOPCompressor(ffn_all={0: [0, 1, 2, 3]})])
    from omnispeed.backbones._decode_graph_plan import compile_decode_plan

    with omnispeed.apply(moe, []) as rt_moe_chk:
        ok_dg, dg_reason, _ = compile_decode_plan(moe, rt_moe_chk.plan, rt_moe_chk)
        assert not ok_dg and "MoE" in dg_reason

    # Attention-only MWOP / Window / TokenPrune + LLM_MOE_ROUTER_LOGITS + training aux_loss succeed cleanly:
    class _RouterProbe(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.1.ffn",
                    timing="post",
                    phases=("prefill", "train"),
                    mode="read_only",
                    signals=(LLM_MOE_ROUTER_LOGITS,),
                ),
            )

        def on_post_site(self, ctx: SiteContext) -> None:
            rl = ctx.signal(LLM_MOE_ROUTER_LOGITS)
            assert rl is not None and rl.shape[-1] == 4
            ctx.publish_result("router_tokens", int(rl.shape[0]))

    moe.train()
    with omnispeed.apply(
        moe,
        [_RouterProbe(), TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.75, phases=("prefill", "train"))],
        workload="train",
    ) as rt:
        ids = torch.tensor([[3, 6, 9, 12, 15, 18, 21, 24]])
        lbl = torch.tensor([[-100, -100, -100, -100, -100, 18, 21, 24]])
        out = moe(input_ids=ids, labels=lbl, output_router_logits=True)
        assert out.aux_loss is not None and out.aux_loss.requires_grad
        out.loss.backward()
        assert rt.results["router_tokens"] < 8


def test_b_gt_1_unequal_pruning_right_pad_grpo_dpo_bool_keep_and_teacher_kd_rsi() -> None:
    """Proves exact `B > 1` right-padded unequal pruning alignment (`GRPO/DPO/bool`), `teacher_scope()`, Self-KD, & RSI `update_knobs`."""
    model = _make_dense_tiny(num_layers=3)

    # Construct B=2 right-padded batch (L0=12):
    # Sample 0: 8 prompt tokens + 4 completion tokens + 0 pad (valid=12)
    # Sample 1: 4 prompt tokens + 4 completion tokens + 4 right-pad? Wait: in GRPO `input_ids[:, -K:]` puts completion at tail OR in right-padded DPO!
    # Let's test BOTH:
    # (A) GRPO left-padded prompt + right-aligned completion OR unequal per-sample prompt pruning with right-padding!
    ids_grpo = torch.tensor(
        [
            [10, 11, 12, 13, 14, 15, 21, 22, 23, 24],  # 6 prompt + 4 completion
            [0, 0, 30, 31, 32, 33, 41, 42, 43, 44],    # 2 left-pad + 4 prompt + 4 completion
        ],
        dtype=torch.int64,
    )
    mask_grpo = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.int64,
    )

    class _UnequalPrefixPruner(Compressor):
        """Drops 4 unprotected prefix tokens in sample 0, and only 1 unprotected prefix token in sample 1!"""

        def __init__(self, drop_s0: int = 4, drop_s1: int = 1) -> None:
            self.drop_s0 = drop_s0
            self.drop_s1 = drop_s1

        def knobs(self) -> dict[str, int]:
            return {"drop_s0": self.drop_s0, "drop_s1": self.drop_s1}

        def set_knobs(self, **kwargs: int) -> None:
            if "drop_s0" in kwargs:
                self.drop_s0 = int(kwargs["drop_s0"])
            if "drop_s1" in kwargs:
                self.drop_s1 = int(kwargs["drop_s1"])

        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (SiteBinding(site="llm.layer.1.block", timing="pre", phases=("prefill", "train")),)

        def on_pre_site(self, ctx: SiteContext) -> TokenPrune:
            m = ctx.modality_map
            bsz = m.batch_size
            s_len = m.seq_len or (m.num_tokens // bsz)
            v2 = m.valid_mask.view(bsz, s_len)
            p2 = m.protected.view(bsz, s_len)
            keep_spans: list[torch.Tensor] = []
            cnts: list[int] = []
            for b, drop_n in enumerate((self.drop_s0, self.drop_s1)[:bsz]):
                valid_cols = torch.argsort((~v2[b]).to(torch.uint8), stable=True)[: int(v2[b].sum())]
                unprot = [int(c) for c in valid_cols.tolist() if not bool(p2[b, c])]
                dropped_set = set(unprot[:drop_n])
                kept = [b * s_len + int(c) for c in valid_cols.tolist() if int(c) not in dropped_set]
                keep_spans.append(torch.tensor(kept, dtype=torch.int64))
                cnts.append(len(kept))
            return TokenPrune.select(torch.cat(keep_spans), sample_counts=tuple(cnts))

    # Note: after _UnequalPrefixPruner on `ids_grpo` in `train` phase (`pad_side="right"` after scatter_compact_to_padded!):
    # Sample 0 has 10 - 4 = 6 surviving tokens (0 right-pad); Sample 1 has 8 - 1 = 7 surviving tokens!
    # So compact `hidden_states` has `S_cur = 7`, Sample 0 has 1 RIGHT-PAD at col 6, while Sample 1 has 0 right-pad!
    # Naive `logits[:, -5:-1]` on Sample 0 would include the right-pad slot and shift every completion token by 1!
    model.train()
    with omnispeed.apply(model, [_UnequalPrefixPruner(drop_s0=4, drop_s1=1)], workload="rl") as rt:
        logps, ent = compute_compressed_per_token_logps(
            model, rt, input_ids=ids_grpo, logits_to_keep=4, attention_mask=mask_grpo, compute_entropy=True
        )
        assert logps.shape == (2, 4) and ent is not None and ent.shape == (2, 4)

        # Verify against full-sequence `align_to_output` ground truth on the exact same compressed forward:
        with rt.output_scope(positions=torch.arange(5, 10), require_intact=True):
            full_h_logits = model(input_ids=ids_grpo, attention_mask=mask_grpo, use_cache=False).logits
            aligned_5 = rt.align_to_output(full_h_logits, origin_positions=5, require_intact=True).tensor[:, :-1, :]
            ref_lp = torch.log_softmax(aligned_5.to(torch.float32), dim=-1).gather(-1, ids_grpo[:, -4:].unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(logps, ref_lp, atol=1e-5)

        # Boolean 1D and 2D `logits_to_keep` (`ms-swift` prepare_logits_to_keep contract):
        bool_1d = torch.tensor([False, False, False, False, False, True, True, True, True, True])
        b1_logits = model(input_ids=ids_grpo[:1], logits_to_keep=bool_1d, use_cache=False).logits
        assert b1_logits.shape == (1, 5, 96)
        bool_2d = torch.stack([bool_1d, torch.tensor([False, False, False, False, False, False, True, True, True, True])])
        b2_logits = model(input_ids=ids_grpo, attention_mask=mask_grpo, logits_to_keep=bool_2d, use_cache=False).logits
        assert b2_logits.shape == (2, 5, 96)

        # DPO right-padded batch with `labels` popped:
        dpo_labels = torch.full_like(ids_grpo, -100)
        dpo_labels[0, 6:10] = ids_grpo[0, 6:10]
        dpo_labels[1, 6:9] = ids_grpo[1, 6:9]  # Sample 1 has shorter 3-token chosen response
        seq_lp, tok_lp, l_mask = compute_compressed_dpo_logps(
            model, rt, {"input_ids": ids_grpo, "attention_mask": mask_grpo, "labels": dpo_labels}
        )
        assert seq_lp.shape == (2,) and tok_lp.shape == (2, 9) and int(l_mask.sum()) == 7

        # RSI `update_knobs` + `export_recipe`:
        rt.update_knobs({"drop_s0": 2, "drop_s1": 2})
        exported = rt.export_recipe()
        assert exported[0]["params"]["drop_s0"] == 2

    # Teacher scope (`LowRankFFN(keep_gpu)` + `MWOP`) exact dense parity + Self-KD + Compressor-RL:
    model.eval()
    dense_ref = model(input_ids=ids_grpo[:1], use_cache=False).logits.detach()
    lr_rep = LowRankFFNReplace(rank=8, site="llm.layer.0.ffn", orig_weight_policy="keep_gpu")
    mwop = MWOPCompressor(ffn_all={1: [0, 1, 2, 3, 4, 5, 6, 7]}, phases=("prefill", "train"))

    class _LearnableGate(Compressor):
        def __init__(self) -> None:
            self.logit_p = nn.Parameter(torch.tensor(0.5))

        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.2.block",
                    timing="pre",
                    phases=("train",),
                    mode="read_only",
                    autograd="retain",
                ),
            )

        def on_pre_site(self, ctx: SiteContext) -> None:
            log_pi = torch.nn.functional.logsigmoid(self.logit_p) * ctx.hidden.new_ones((ctx.hidden.shape[0],))
            ctx.record_trainable("gate_logp", log_pi)

    gate = _LearnableGate()
    model.train()
    with omnispeed.apply(model, [lr_rep, mwop, gate], workload="train") as rt_kd:
        with pytest.raises(PatchConflictError):
            with rt_kd.disabled():
                pass
        model.eval()
        with torch.no_grad(), rt_kd.teacher_scope():
            t_logits = model(input_ids=ids_grpo[:1], use_cache=False).logits
        assert torch.allclose(t_logits, dense_ref, atol=1e-5)

        model.train()
        kd_loss = compute_self_kd_loss(
            model, rt_kd, {"input_ids": ids_grpo[:1], "labels": dpo_labels[:1]}, temperature=1.5, sft_weight=0.2
        )
        rl_loss = compute_compressor_reinforce_loss(rt_kd, advantages=torch.tensor([1.5]))
        (kd_loss + rl_loss).backward()
        assert gate.logit_p.grad is not None and float(gate.logit_p.grad.abs()) > 0.0
        rt_kd.finish_backward()
        assert rt_kd.trainable_outputs == {}
        assert rt_kd.online_stats()["counted_requests"] >= 1


def test_moe_reentrant_gc_down_in_sparse_kv_and_multiturn_dpo() -> None:
    """Invariants for MoE reentrant GC + PAD mask, DOWN_IN autograd retain, sparse KV sentinel parity, & multi-turn DPO."""
    from omnispeed.compressors import TokenSelectPruner, WeightQuantCompressor
    from omnispeed.core.types import BackendCapabilityError, LLM_FFN_DOWN_IN, PlanConflictError, Skip

    # 1. Sparse-MoE `use_reentrant=True` GC + `B=2` right-padding + mid-layer `TokenPrune` + MoE `WeightQuant` binding:
    moe_cfg = TinyLLMConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        output_router_logits=True,
    )
    moe_m = TinyLLM(moe_cfg)
    # Default `projections='all'` and `projections=('q_proj',)` bind to `.attn` on MoE without error; `.ffn` quant fails:
    assert omnispeed.bind(moe_m, [WeightQuantCompressor(projections="all")]) is not None
    assert omnispeed.bind(moe_m, [WeightQuantCompressor(projections=("q_proj", "v_proj"))]) is not None
    with pytest.raises(BackendCapabilityError):
        omnispeed.bind(moe_m, [WeightQuantCompressor(projections=("gate_proj",))])
    # Non-PEFT trainable weights in `workload='train'` must reject `WeightQuantCompressor`:
    dense_m = TinyLLM(TinyLLMConfig(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=2))
    with pytest.raises(BackendCapabilityError, match="requires_grad=False"):
        omnispeed.apply(dense_m, [WeightQuantCompressor(projections=("q_proj",), phases=("train",))], workload="train")

    moe_m.gradient_checkpointing_enable()
    setattr(moe_m, "_gc_use_reentrant", True)
    moe_m.train()
    ids_pad = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 0, 0, 0]], dtype=torch.int64)
    msk_pad = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.int64)
    lbl_pad = torch.full_like(ids_pad, -100)
    lbl_pad[0, 5:] = ids_pad[0, 5:]
    lbl_pad[1, 3:5] = ids_pad[1, 3:5]
    with omnispeed.apply(moe_m, [TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.5, phases=("train",))], workload="train") as rt_m:
        out_m = moe_m(input_ids=ids_pad, attention_mask=msk_pad, labels=lbl_pad, output_router_logits=True, use_cache=False)
        assert out_m.loss is not None and out_m.aux_loss is not None
        out_m.loss.backward()
        assert moe_m.layers[0].mlp.gate.weight.grad is not None
        assert float(moe_m.layers[0].mlp.gate.weight.grad.abs().sum()) > 0.0
        with pytest.raises(PlanConflictError):
            rt_m.update_knobs({"layers": (0,)})

    # 2. `LLM_FFN_DOWN_IN` with `autograd='retain'` captures real in-graph tensor (`grad is not None`):
    captured_down_grads: list[torch.Tensor] = []

    class _DownInGradProbe(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    site="llm.layer.0.ffn",
                    timing="post",
                    phases=("train",),
                    mode="read_only",
                    signals=(LLM_FFN_DOWN_IN,),
                    autograd="retain",
                ),
            )

        def on_post_site(self, ctx: SiteContext) -> None:
            t_dn = ctx.signal(LLM_FFN_DOWN_IN)
            t_dn.register_hook(lambda g: captured_down_grads.append(g.detach().clone()))

    dense_m.zero_grad(set_to_none=True)
    dense_m.train()
    with omnispeed.apply(dense_m, [_DownInGradProbe()], workload="train") as rt_dn:
        loss_dn = dense_m(input_ids=ids_pad[:1], labels=lbl_pad[:1], use_cache=False).loss
        assert loss_dn is not None
        loss_dn.backward()
        rt_dn.finish_backward()
    assert len(captured_down_grads) == 1 and float(captured_down_grads[0].abs().sum()) > 0.0

    # 3. `IndexSelection` with `-1` sentinels (both `counts=None` and `-1` inside `[:counts]` on CPU & CUDA FA2): `accel` == `ref`:
    class _SentSparseKV(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (SiteBinding(site="llm.layer.1.attn", timing="pre", phases=("decode",)),)

        def on_pre_site(self, ctx: SiteContext) -> Skip:
            dev_c = ctx.hidden.device
            sel = omnispeed.IndexSelection(
                indices=torch.tensor([[0, -1, 2, -1], [-1, 0, 1, -1]], dtype=torch.int64, device=dev_c),
                counts=torch.tensor([3, 3], dtype=torch.int32, device=dev_c),
                capacity=4,
            )
            return Skip(region=omnispeed.Region(target="attn", query_scope="all", kv_scope=sel))

    dense_m.eval()
    dec_tok = torch.tensor([[9], [10]], dtype=torch.int64)
    outs_kv: list[torch.Tensor] = []
    for pref_flag in (True, False):
        with omnispeed.apply(dense_m, [_SentSparseKV()], prefer_ref=pref_flag) as rt_s:
            pkv = rt_s.create_cache(raw_q_len=8, max_new_tokens=2)
            with torch.no_grad():
                dense_m(input_ids=ids_pad, attention_mask=msk_pad, past_key_values=pkv, use_cache=True)
                outs_kv.append(dense_m(input_ids=dec_tok, past_key_values=pkv, use_cache=True).logits)
    assert torch.allclose(outs_kv[0], outs_kv[1], atol=1e-5)

    # 4. Multi-turn / variable-length `B=2` DPO & Self-KD where unsupervised middle tokens are pruned:
    mt_labels = torch.full_like(ids_pad, -100)
    mt_labels[0, 1:3] = ids_pad[0, 1:3]  # Turn 1 supervised, cols 3..5 unsupervised (prunable!), cols 6..7 Turn 2 supervised!
    mt_labels[0, 6:8] = ids_pad[0, 6:8]
    mt_labels[1, 3:5] = ids_pad[1, 3:5]
    dense_m.train()
    with omnispeed.apply(dense_m, [TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, phases=("train", "prefill"))], workload="rl") as rt_mt:
        seq_dpo, _, _ = compute_compressed_dpo_logps(
            dense_m, rt_mt, {"input_ids": ids_pad, "attention_mask": msk_pad, "labels": mt_labels}
        )
        assert seq_dpo.shape == (2,) and torch.isfinite(seq_dpo).all()
        kd_mt = compute_self_kd_loss(dense_m, rt_mt, {"input_ids": ids_pad, "attention_mask": msk_pad, "labels": mt_labels})
        assert torch.isfinite(kd_mt)


def test_reentrant_gc_learnable_merge_coidx_grad_and_mix_norm() -> None:
    """Guard learnable merge/side-stream grads under reentrant/non-reentrant GC & right-pad `logits_to_keep`."""
    from omnispeed.core._recurrent_cache import CoIndexedStream, transform_coindexed_stream
    from omnispeed.core.layout import Modality, ModalityMap

    # 1. `C-16 (Astra #03)` & `C-14 (Grok P1-4)`: CoIndexedStream preserves `d(out)/d(theta) == -2` and zeros missing `restore_slots`:
    theta = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
    in_m = ModalityMap(
        domain="llm", version=0, layout="packed_1d", batch_size=1, seq_len=None,
        sample_id=torch.zeros(2, dtype=torch.int64), media_id=torch.zeros(2, dtype=torch.int64),
        chunk_id=torch.zeros(2, dtype=torch.int64), modality=torch.full((2,), int(Modality.VISION), dtype=torch.int8),
        valid_mask=torch.ones(2, dtype=torch.bool), protected=torch.zeros(2, dtype=torch.bool),
        native_coords=torch.arange(2, dtype=torch.float32).unsqueeze(0), mass=torch.ones(2, dtype=torch.float32),
        host_valid_count=2, host_protected_count=0, host_modality_counts={Modality.VISION: 2},
    )
    w_th = torch.stack([theta, 1.0 - theta])
    dst = torch.tensor([0, 0], dtype=torch.int64)
    new_m, delta_m, _ = in_m.apply_merge(dst, w_th.detach(), num_out=1, position_policy="first_source", updated_modality_counts={Modality.VISION: 1})
    st = CoIndexedStream(
        domain="llm", name="ds_0", tensor=torch.tensor([[1.0], [3.0]]), seq_dim=0,
        slot_positions=torch.tensor([0, 1], dtype=torch.int64), slot_modality=Modality.VISION,
    )
    transform_coindexed_stream(
        st, kind="merge", in_map=in_m, new_map=new_m, delta=delta_m, site="llm.layer.0.block",
        src_to_dst=dst, weights=[w_th], num_out=1, normalize_weights=False, record_restore_anchor=True,
    )
    y_mat = st.materialize().sum()
    y_mat.backward()
    assert theta.grad is not None and torch.allclose(theta.grad, torch.tensor(-2.0), atol=1e-5)

    # Restore with missing slot (`new_to_old = [0, -1]`) must zero row 1 instead of copying row 0 (`[2.5, 0.0]`):
    n2o = torch.tensor([0, -1], dtype=torch.int64)
    res_m, delta_r, _ = new_m.apply_restore(anchor_map=in_m, bubble_delta=delta_m, allow_missing=True)
    # Override `new_to_old` with explicit missing slot `-1`:
    transform_coindexed_stream(
        st, kind="restore", in_map=new_m, new_map=res_m, delta=delta_r, site="llm.layer.1.block",
        new_to_old=n2o, restore_from_site="llm.layer.0.block",
    )
    restored_ds = st.materialize().detach()
    assert float(restored_ds[1, 0]) == 0.0 and float(restored_ds[0, 0]) != 0.0

    # 2. `C-16 (Astra #02)` & `C-13 (Grok P1-1)`: `use_reentrant=True` GC recomputes `softmax(theta)` weights & `mix(normalize_weights=True)`:
    class _LearnableMixComp(Compressor):
        def __init__(self) -> None:
            self.logits_p = torch.nn.Parameter(torch.tensor([0.0, 1.0], dtype=torch.float32))

        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (SiteBinding(site="llm.layer.0.block", timing="pre", phases=("train",)),)

        def on_pre_site(self, ctx: SiteContext) -> TokenPrune:
            n = ctx.modality_map.num_tokens
            rows = torch.arange(n, dtype=torch.int64)
            cols = torch.arange(n, dtype=torch.int64)
            w_p = torch.softmax(self.logits_p, dim=0)
            ws = torch.cat([w_p[:1].expand(1), w_p[1:].expand(n - 1)])
            return TokenPrune.mix(
                torch.cat([rows, torch.zeros(1, dtype=torch.int64)]),
                torch.cat([cols, torch.ones(1, dtype=torch.int64)]),
                torch.cat([ws, w_p[1:]]),
                num_out=n,
                position_policy="weighted_mean",
                normalize_weights=True,
                sample_counts=(n,),
            )

    m_gc = TinyLLM(TinyLLMConfig(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2)).train()
    m_gc.gradient_checkpointing_enable()
    setattr(m_gc, "_gc_use_reentrant", True)
    mix_c = _LearnableMixComp()
    ids_1 = torch.tensor([[2, 3, 4, 5]], dtype=torch.int64)
    lbl_1 = torch.tensor([[-100, -100, -100, 5]], dtype=torch.int64)
    with omnispeed.apply(m_gc, [mix_c], workload="train") as _:
        loss_mix = m_gc(input_ids=ids_1, labels=lbl_1, use_cache=False).loss
        assert loss_mix is not None
        loss_mix.backward()
    assert mix_c.logits_p.grad is not None and float(mix_c.logits_p.grad.abs().sum()) > 0.0

    # 3. `C-24`: Right-padded `B=2` prefill with integer `logits_to_keep > valid_len[0]` zeros leading out-of-bounds slots:
    m_gc.eval()
    with omnispeed.apply(m_gc, [TokenSelectPruner(site="llm.layer.0.block", keep_ratio=1.0)]) as _:
        with torch.no_grad():
            out_rp = m_gc(
                input_ids=torch.tensor([[4, 5, 0, 0, 0], [4, 5, 6, 7, 8]], dtype=torch.int64),
                attention_mask=torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.int64),
                logits_to_keep=4,
                use_cache=False,
            ).logits
    assert out_rp.shape[:2] == (2, 4) and torch.equal(out_rp[0, 0], out_rp[0, 1]) and not torch.equal(out_rp[0, 1], out_rp[0, 3])
