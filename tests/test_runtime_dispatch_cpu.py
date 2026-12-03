# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Numerical, gradient, batching, and replay contracts for thin runtime extensions."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import omnispeed
from omnispeed._runtime.attn import run_attn_site_impl
from omnispeed._runtime.attn_keep_kv import run_keep_kv_decoder_block
from omnispeed._runtime.dynamic import execute_ffn_skips
from omnispeed._runtime.ffn import run_ffn_site_impl
from omnispeed._runtime.op_ctx import actions_equal
from omnispeed._runtime.ops import kv_tags_to_scope_mask_2d, resolve_block_skip_active_indices, scope_mask_2d
from omnispeed._runtime.stream import _run_batched_block_drop, execute_block_site_impl
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors.functional import carrier_update_share, patch_recompute_or_reuse, dynamic_token_route_mask, hilbert_order_2d, core_neuron_select
from omnispeed.compressors.ops_attn_pattern import ATTN_PATTERN_OP, AttnHeadPatternGroup, CustomAttnPatternHook
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import ConfigValidationError, PlanConflictError, OpExecutionCount, Region, Replace, Skip, TokenPrune
from omnispeed.core.types import LLM_ATTN_O_IN, LLM_ATTN_QK, LLM_FFN_DOWN_IN


pytestmark = pytest.mark.usefixtures("one_cpu_thread")


def _state(bsz=2, length=4, padded=True, phase="prefill"):
    valid = torch.ones(bsz, length, dtype=torch.bool)
    if padded:
        valid[-1, -1] = False
    mmap = ModalityMap.for_text_only(
        batch_size=bsz, seq_len=length, device=torch.device("cpu"), valid_mask=valid,
        host_sample_valid_counts=tuple(int(v.sum()) for v in valid), pad_side="right",
    )
    req = RequestState(phase=phase)
    req.register_domain(mmap)
    return req, mmap


def _rt():
    return SimpleNamespace(prefer_ref=False, _prepared_state=SimpleNamespace(artifacts={}),
                           _resolve_block_skip_active_indices=resolve_block_skip_active_indices)


@pytest.mark.parametrize("scope,expected", [
    (torch.tensor([[0, -1], [1, -1]]), [[1, 0, 0, 0], [0, 1, 0, 0]]),
    (torch.tensor([-1, 0, 5, 7]), [[1, 0, 0, 0], [0, 1, 0, 0]]),
    (torch.tensor([[True, False, False, False], [False, True, False, True]]), [[1, 0, 0, 0], [0, 1, 0, 0]]),
    (torch.tensor([], dtype=torch.int32), [[0, 0, 0, 0], [0, 0, 0, 0]]),
])
def test_tensor_scopes_no_cross_sample_or_sentinel_alias(scope, expected):
    req, mmap = _state()
    actual = scope_mask_2d(req, mmap, scope, 2, 4, torch.device("cpu"))
    assert torch.equal(actual, torch.tensor(expected, dtype=torch.bool))
    kv = kv_tags_to_scope_mask_2d(torch.ones(2, 4, dtype=torch.int8), scope, torch.device("cpu"))
    assert torch.equal(kv & mmap.valid_mask.view(2, 4), actual)


def test_skip_tristate_and_tensor_action_equality():
    _, mmap = _state(padded=False)
    action = Skip(Region("block", token_scope=torch.tensor([[0], [1]], dtype=torch.int32)), kv_mode="keep")
    count, idx, fallback = resolve_block_skip_active_indices(mmap, action, 8, torch.device("cpu"))
    assert count == 6 and not fallback and idx.tolist() == [1, 2, 3, 4, 6, 7]
    assert actions_equal(action, replace(action, region=replace(action.region, token_scope=action.region.token_scope.clone())))
    boolean = replace(action, region=Region("block", token_scope=torch.zeros(2, 4, dtype=torch.bool)))
    assert resolve_block_skip_active_indices(mmap, boolean, 8, torch.device("cpu")) == (8, None, True)
    # Padded batch with dynamic Tensor indices safely falls back to exact zero-sync masked execution (no PAD double-count):
    _, mmap_pad = _state(padded=True)
    assert resolve_block_skip_active_indices(mmap_pad, action, 8, torch.device("cpu")) == (8, None, True)
    with pytest.raises(ConfigValidationError):
        resolve_block_skip_active_indices(mmap, action, 4, torch.device("cpu"))


@pytest.mark.parametrize("boolean", [False, True])
@pytest.mark.parametrize("bsz", [1, 2])
def test_keep_kv_freezes_both_residuals_and_compacts_mlp(boolean, bsz):
    req, mmap = _state(bsz=bsz, padded=False)
    h = torch.randn(bsz, 4, 4, requires_grad=True)
    idx = torch.zeros(bsz, 1, dtype=torch.int64)
    scope = torch.zeros(bsz, 4, dtype=torch.bool).scatter_(1, idx, True) if boolean else idx
    action = Skip(Region("block", token_scope=scope), kv_mode="keep")
    req.step_cache[("_blk_replay", "llm.layer.0.block")] = (False, mmap, action)
    calls = []
    def mlp(x):
        calls.append(x.shape)
        return x * 0 + 3
    rt = _rt()
    rt.plan = SimpleNamespace(layers_needing_kv_tags=lambda _: (), layers_needing_kv_positions=lambda _: (), layers_needing_kv_mass=lambda _: ())
    cache = LayeredCache(1)
    out = run_keep_kv_decoder_block(
        rt, req_state=req, layer_idx=0, hidden_states=h, active_idx=None,
        input_layernorm=nn.Identity(), post_attention_layernorm=nn.Identity(), mlp_fn=mlp,
        past_key_values=cache, use_cache=True, base_causal_mask=None, in_map=mmap,
        **_attn_args(),
    )[0]
    assert torch.equal(out[:, 0], h[:, 0])
    assert cache.layer_length(0) == 4
    assert calls[0][1] == (4 if boolean else mmap.host_valid_count - bsz)
    out.sum().backward()
    assert torch.isfinite(h.grad).all()


@pytest.mark.parametrize("boolean,mode", [(False, "drop"), (False, None), (True, None), (True, "drop")])
def test_batched_block_drop_and_boolean_freeze(boolean, mode):
    req, mmap = _state(padded=False)
    h = torch.arange(32.0).view(2, 4, 4).requires_grad_()
    scope = torch.tensor([[0], [1]])
    if boolean:
        scope = torch.zeros(2, 4, dtype=torch.bool).scatter_(1, scope, True)
    action = Skip(Region("block", token_scope=scope), kv_mode=mode)
    shapes = []
    def native(x, idx):
        shapes.append(x.shape)
        if not boolean:
            sub = req.step_cache[("_sub_block_map", "llm")][0]
            assert sub.host_sample_valid_counts == (3, 3)
        return (x + 10,)
    kwargs = dict(req_state=req, mmap=mmap, block_skip=action, cur_h=h, run_native=native,
                  returns_tuple=True, output_attentions=False, any_pre_replay=False)
    if boolean and mode == "drop":
        with pytest.raises(ConfigValidationError):
            _run_batched_block_drop(_rt(), **kwargs)
        assert not shapes
        return
    out = _run_batched_block_drop(_rt(), **kwargs)[0]
    expected = h.detach() + 10
    expected[0, 0] = h.detach()[0, 0]
    expected[1, 1] = h.detach()[1, 1]
    torch.testing.assert_close(out, expected)
    assert shapes[0][1] == (4 if boolean else 3)
    assert ("_sub_block_map", "llm") not in req.step_cache
    out.sum().backward()
    assert torch.equal(h.grad, torch.ones_like(h))


def test_padded_dynamic_route_mask_no_pad_double_count_and_negative_nan():
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    scores = torch.tensor([[-1.0, -5.0, float("nan"), -2.0], [-3.0, -4.0, float("nan"), float("nan")]])
    skip, keep = dynamic_token_route_mask(scores, 2, valid_mask=valid)
    # Row 0: keep top-2 (-1.0 at 0, -2.0 at 3), skip [1, 2]; Row 1: keep valid [0, 1], skip PAD [2, 3].
    assert keep.tolist() == [[0, 3], [0, 1]]
    assert skip.tolist() == [[1, 2], [2, 3]]
    mmap = ModalityMap.for_text_only(
        batch_size=2, seq_len=4, device=torch.device("cpu"), valid_mask=valid,
        host_sample_valid_counts=(4, 2), pad_side="right",
    )
    req = RequestState(phase="prefill")
    req.register_domain(mmap)
    h = torch.arange(32.0).view(2, 4, 4)
    action = Skip(Region("block", token_scope=skip), kv_mode=None)
    out = _run_batched_block_drop(
        _rt(), req_state=req, mmap=mmap, block_skip=action, cur_h=h,
        run_native=lambda x, idx: (x + 10,), returns_tuple=True, output_attentions=False, any_pre_replay=False,
    )[0]
    # Sample 1 valid tokens [0, 1] MUST NOT be dropped despite skip[1] == [2, 3] (PAD):
    torch.testing.assert_close(out[1, 0], h[1, 0] + 10)
    torch.testing.assert_close(out[1, 1], h[1, 1] + 10)
    torch.testing.assert_close(out[0, 1], h[0, 1])  # Skipped valid token frozen
    torch.testing.assert_close(out[0, 0], h[0, 0] + 10)


class _LoRALinear(nn.Module):
    def __init__(self, width_in, width_out):
        super().__init__()
        self.base = nn.Linear(width_in, width_out)
        self.a = nn.Parameter(torch.randn(width_in, 2) * .1)
        self.b = nn.Parameter(torch.randn(2, width_out) * .1)
    def forward(self, x):
        return self.base(x) + x @ self.a @ self.b


@pytest.mark.parametrize("mode", ["physical", "overlap", "lora", "boolean", "per_batch", "token", "signal", "whole"])
def test_ffn_dynamic_exact_values_gradients_and_reduced_count(mode):
    torch.manual_seed(9)
    req, mmap = _state(padded=False)
    h = torch.randn(2, 4, 4, requires_grad=True)
    cls = _LoRALinear if mode == "lora" else nn.Linear
    gate, up, down = cls(4, 6), cls(4, 6), cls(6, 4)
    channels = torch.tensor([0, 2])
    token_scope = "all"
    if mode == "boolean":
        channels = torch.tensor([1, 0, 1, 0, 0, 0], dtype=torch.bool)
    elif mode == "per_batch":
        channels = torch.tensor([[0, 2], [1, 3]])
    elif mode in ("token", "whole"):
        token_scope = torch.tensor([[True, False, True, False], [False, True, False, True]])
    if mode == "whole":
        channels = "all"
    skips = [Skip(Region("ffn", channels=channels, token_scope=token_scope))]
    if mode == "overlap":
        skips += [Skip(Region("ffn", channels=(2, 4)))]
    native = lambda x: down(F.silu(gate(x)) * up(x))
    rt = _rt()
    out = execute_ffn_skips(rt, req_state=req, site="llm.layer.0.ffn", hidden=h, domain="llm",
                            skips=skips, run_native_ffn=native, gate_proj=gate, up_proj=up, down_proj=down,
                            act_fn=F.silu, inter_size=6, want_down_in=mode == "signal")
    mask = torch.ones(2, 4, 6)
    if mode == "per_batch":
        mask[0, :, [0, 2]] = 0
        mask[1, :, [1, 3]] = 0
    else:
        mask[..., [0, 2, 4] if mode == "overlap" else [0, 2]] = 0
    if mode == "token":
        mask = torch.where(token_scope[..., None], mask, 1)
    ref = down(F.silu(gate(h)) * up(h) * mask)
    if mode == "whole":
        ref = torch.where(token_scope[..., None], 0, native(h))
    torch.testing.assert_close(out, ref)
    variables = (h, *gate.parameters(), *up.parameters(), *down.parameters())
    g1 = torch.autograd.grad(out.square().sum(), variables, retain_graph=True)
    g2 = torch.autograd.grad(ref.square().sum(), variables)
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    if mode == "physical":
        assert req.op_counts[-1].active_tokens == 6  # ceil(8 * 4 / 6)
    assert not rt._prepared_state.artifacts


def _attn_args():
    return dict(q_proj=nn.Linear(4, 4, bias=False), k_proj=nn.Linear(4, 4, bias=False),
                v_proj=nn.Linear(4, 4, bias=False), o_proj=nn.Linear(4, 4, bias=False),
                num_heads=2, num_kv_heads=2, head_dim=2, scaling=2 ** -.5,
                apply_rope_fn=lambda q, k, *_: (q, k))


@pytest.mark.parametrize("prefer_ref", [False, True])
def test_custom_attention_scope_bias_cut_priority_and_safe_grad(prefer_ref):
    torch.manual_seed(3)
    h = torch.randn(2, 4, 4, requires_grad=True)
    bias = torch.randn(1, 2, 4, 4, requires_grad=True)
    qscope = torch.tensor([[False, True, True, True]]).expand(2, -1)
    kscope = torch.tensor([[False, True, True, True]]).expand(2, -1)
    cut = torch.zeros(2, 4, 4, dtype=torch.bool)
    cut[:, 3] = True
    allow = lambda qs, qe, k: (torch.arange(k)[None, None] != 2).expand(1, qe - qs, k)
    group = AttnHeadPatternGroup((0, 1), cut_mask=cut, can_use_fa2_window=True,
                                custom_rules=((qscope, kscope, allow, lambda qs, qe, k: bias[:, :, qs:qe, :k]),))
    pos = torch.arange(4)[None].expand(2, -1)
    args = _attn_args()
    (out, probs), _ = ATTN_PATTERN_OP(h, **args, past_key_values=None, layer_idx=0, use_cache=False,
        base_causal_mask=None, active_q_rows=None, kv_mode="keep", pattern_groups=[group],
        pos_q_slot=pos, pos_k_slot=pos, pos_q_src=pos, pos_k_src=pos, need_weights=True, prefer_ref=prefer_ref)
    q = args["q_proj"](h).view(2, 4, 2, 2).transpose(1, 2)
    k = args["k_proj"](h).view(2, 4, 2, 2).transpose(1, 2)
    v = args["v_proj"](h).view(2, 4, 2, 2).transpose(1, 2)
    scope = qscope[:, :, None] & kscope[:, None, :]
    ok = torch.ones(4, 4, dtype=torch.bool).tril()[None] & (~scope | allow(0, 4, 4)) & ~cut
    scores = q @ k.transpose(-2, -1) * args["scaling"] + torch.where(scope[:, None], bias, 0)
    scores = scores.masked_fill(~ok[:, None], float("-inf"))
    has = ok[:, None].any(-1, keepdim=True)
    p = torch.softmax(torch.where(has, scores, 0), -1) * has
    ref = args["o_proj"]((p @ v).transpose(1, 2).reshape_as(h))
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(probs, p)
    assert torch.equal(out[:, 3], torch.zeros_like(out[:, 3]))
    out.square().sum().backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(bias.grad).all()
    assert torch.equal(bias.grad[..., 3, :], torch.zeros_like(bias.grad[..., 3, :]))


class _SiteOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []
    def forward_site(self, h, ctx):
        self.seen.append(ctx)
        if not ctx.is_replay:
            ctx.scratch["writes"] = ctx.scratch.get("writes", 0) + 1
        ctx.report_op_count(OpExecutionCount("site_test", "ref", 4, 4, 4))
        if ctx.site.endswith("attn"):
            return ctx.run_native()
        if ctx.site.endswith("block"):
            return ctx.run_native(h, None)
        return ctx.run_native(h)


class _OperatorCompressor(Compressor):
    def __init__(self, target, op, actions=None, static=False):
        self.target, self.op, self.static = target, op, static
        self.site = f"llm.layer.0.{target}"
        self.actions = actions if actions is not None else (Replace(Region(target), "operator_replace", "test"),)
    def bindings(self, spec):
        return (SiteBinding(self.site, ("prefill", "decode", "train"), timing="pre",
                            static_actions=self.actions if self.static else ()),)
    def on_prepare(self, ctx):
        if self.op is not None:
            ctx.register_operator(self.site, self.op)
    def on_pre_site(self, ctx):
        return self.actions


def _model():
    return TinyLLM(TinyLLMConfig(num_hidden_layers=1, hidden_size=8, intermediate_size=16,
                               num_attention_heads=2, num_key_value_heads=2)).eval()


def _invoke(rt, comp, req, h, **extra):
    common = dict(req_state=req, site=comp.site, call_key=0, hidden_states=h, domain="llm")
    if comp.target == "attn":
        return run_attn_site_impl(rt, **common, layer_idx=0, run_native_attn=lambda: (h * 2, None),
                                 past_key_values=None, use_cache=False, **_attn_args(), **extra)[0]
    if comp.target == "ffn":
        return run_ffn_site_impl(rt, **common, run_native_ffn=lambda x: x * 2,
                                gate_proj=nn.Linear(4, 6), up_proj=nn.Linear(4, 6), down_proj=nn.Linear(6, 4),
                                act_fn=F.silu, inter_size=6)
    return execute_block_site_impl(rt, **common, run_native=lambda x, idx: (x * 2,))[0]


@pytest.mark.parametrize("target", ["attn", "ffn", "block"])
def test_prepared_site_dispatch_replay_and_tiny_llm_integration(target):
    op = _SiteOperator()
    comp = _OperatorCompressor(target, op, static=True)
    model = _model()
    with omnispeed.apply(model, [comp]) as rt:
        req, _ = _state(bsz=1, padded=False, phase="train")
        h = torch.randn(1, 4, 4, requires_grad=True)
        torch.testing.assert_close(_invoke(rt, comp, req, h), h * 2)
        torch.testing.assert_close(_invoke(rt, comp, req, h), h * 2)
        assert [c.is_replay for c in op.seen] == [False, True]
        assert len(req.op_counts) == 1 and op.seen[0].scratch["writes"] == 1
        assert op.seen[1].scratch.get("writes", 0) == 0  # Replay sees pre-call snapshot, not post-call mutation.
        with torch.no_grad():
            result = model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=False)
        assert torch.isfinite(result.logits).all() and len(op.seen) == 3


@pytest.mark.parametrize("target", ["attn", "ffn", "block"])
@pytest.mark.parametrize("conflict", ["double", "skip", "missing", "no_method"])
def test_prepared_site_conflicts_and_registration_validation(target, conflict):
    rep = Replace(Region(target), "operator_replace", "test")
    actions = [rep]
    op = _SiteOperator()
    error = PlanConflictError
    if conflict == "double":
        actions.append(rep)
    elif conflict == "skip":
        actions.append(Skip(Region(target), kv_mode="keep" if target != "ffn" else None))
    else:
        op = None if conflict == "missing" else nn.Identity()
        error = ConfigValidationError
    comp = _OperatorCompressor(target, op, actions)
    with omnispeed.apply(_model(), [comp]) as rt:
        req, _ = _state(bsz=1, padded=False)
        with pytest.raises(error):
            _invoke(rt, comp, req, torch.randn(1, 4, 4))


@pytest.mark.parametrize("bsz", [1, 2])
def test_block_subset_context_restores_nested_map_and_rejects_late_prune(bsz):
    class Subset(_SiteOperator):
        def forward_site(self, h, ctx):
            idx = torch.arange(0, bsz * 4, 2)
            flat = h.reshape(-1, 4)
            out = ctx.run_native_subset(flat[idx].view(bsz, 2, 4), idx)[0]
            return flat.index_copy(0, idx, out.reshape(-1, 4)).view_as(h)
    comp = _OperatorCompressor("block", Subset())
    with omnispeed.apply(_model(), [comp]) as rt:
        req, mmap = _state(bsz=bsz, padded=False)
        old = (mmap, None, None)
        req.step_cache[("_sub_block_map", "llm")] = old
        h = torch.randn(bsz, 4, 4)
        out = _invoke(rt, comp, req, h)
        torch.testing.assert_close(out[:, [0, 2]], h[:, [0, 2]] * 2)
        assert req.step_cache[("_sub_block_map", "llm")] is old
    comp.actions = (*comp.actions, TokenPrune.select(torch.tensor([0, 2])))
    with omnispeed.apply(_model(), [comp]) as rt:
        req, _ = _state(bsz=bsz, padded=False)
        with pytest.raises(PlanConflictError):
            _invoke(rt, comp, req, h)


def test_carrier_sharing_exact_passthrough_chunks_and_zero_bucket_grad():
    torch.manual_seed(7)
    x = torch.randn(2, 6, 3, requires_grad=True)
    delta = torch.randn(2, 2, 3, requires_grad=True)
    idx = torch.tensor([[0, 2], [1, 3]])
    buckets = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1]])
    out = carrier_update_share(x, idx, delta, bucket_ids=buckets, chunk_size=2)
    torch.testing.assert_close(out, carrier_update_share(x, idx, delta, bucket_ids=buckets, chunk_size=100))
    assert torch.equal(out.gather(1, idx[..., None].expand_as(delta)), delta)
    assert torch.equal(out[:, 4:], torch.zeros_like(out[:, 4:]))
    out.square().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(delta.grad).all()
    for k in (0, 2):
        z = torch.randn(6, 3, requires_grad=True)
        dz = torch.randn(k, 3, requires_grad=True)
        zero = carrier_update_share(z, torch.arange(k), dz, valid_mask=torch.zeros(6, dtype=torch.bool))
        assert torch.equal(zero, torch.zeros_like(zero))
        zero.sum().backward()
        assert torch.equal(z.grad, torch.zeros_like(z.grad)) and torch.equal(dz.grad, torch.zeros_like(dz.grad))
    with pytest.raises(ValueError):
        carrier_update_share(x, idx, delta, similarity_temp=0)


def test_patch_reuse_boundaries_sorted_callback_and_grad():
    prev = torch.zeros(6, 3)
    cur = torch.arange(18.0).view(6, 3).requires_grad_()
    prev_out = torch.randn(6, 3, requires_grad=True)
    seen = []
    def recompute(x, idx):
        seen.append(idx)
        return x * 2
    out, idx = patch_recompute_or_reuse(cur, prev, prev_out, keep_count=2, recompute_fn=recompute)
    assert idx.tolist() == [4, 5] and torch.equal(seen[-1], idx)
    torch.testing.assert_close(out[:4], prev_out[:4])
    torch.testing.assert_close(out[4:], cur[4:] * 2)
    out.sum().backward()
    assert torch.equal(cur.grad[:4], torch.zeros_like(cur.grad[:4]))
    for old, keep in ((None, 0), (prev[:2], 2), (prev, 6)):
        full, all_idx = patch_recompute_or_reuse(cur, old, prev_out, keep_count=keep, recompute_fn=recompute)
        torch.testing.assert_close(full, cur * 2)
        assert all_idx.tolist() == list(range(6))
    reused, empty = patch_recompute_or_reuse(cur, prev, prev_out, keep_count=0, recompute_fn=recompute)
    assert reused is prev_out and empty.numel() == 0


@pytest.mark.parametrize("shape", [(3, 5), (1, 9), (7, 2), (0, 4), (4, 4)])
def test_hilbert_arbitrary_rectangle_bijection(shape):
    order, rank = hilbert_order_2d(*shape, return_rank=True)
    assert torch.equal(order.sort().values, torch.arange(shape[0] * shape[1]))
    assert torch.equal(rank[order], torch.arange(order.numel()))


def test_dynamic_route_priority_and_core_selection():
    scores = torch.tensor([[float("nan"), 5., 100., -20.], [1., 2., 3., 4.]])
    valid = torch.tensor([[1, 1, 0, 1], [1, 1, 1, 0]], dtype=torch.bool)
    prot = torch.tensor([[0, 0, 0, 1], [1, 0, 0, 0]], dtype=torch.bool)
    skip, keep = dynamic_token_route_mask(scores, 2, valid_mask=valid, protected_mask=prot)
    assert keep.tolist() == [[1, 3], [0, 2]] and skip.tolist() == [[0, 2], [1, 3]]
    assert dynamic_token_route_mask(scores[0], 0)[1].numel() == 0
    assert dynamic_token_route_mask(scores, 10)[0].shape == (2, 0)
    acts = torch.tensor([[[1., 2., 3.], [100., 0., 0.]]])
    disabled, kept = core_neuron_select(acts, 1, valid_mask=torch.tensor([[True, False]]))
    assert disabled.tolist() == [0, 1] and kept.tolist() == [2]
    assert core_neuron_select(acts, 1, valid_mask=torch.zeros(1, 2, dtype=torch.bool))[1].tolist() == [0]


@pytest.mark.parametrize("target,other", [("attn", "pattern"), ("attn", "kv4"),
                                         ("ffn", "moe_skip"), ("ffn", "moe_replace"), ("ffn", "low_rank")])
def test_operator_extended_conflict_matrix(target, other):
    rep = Replace(Region(target), "operator_replace", "test")
    actions = [rep]
    if other == "pattern":
        actions.append(Replace(Region("attn"), "pattern_replace", "custom_pattern", params=(("artifact_key", "x"),)))
    elif other == "moe_skip":
        actions.append(Skip(Region("ffn", experts=(0,))))
    elif other == "moe_replace":
        actions.append(Replace(Region("ffn"), "operator_replace", "moe_topk"))
    elif other == "low_rank":
        actions.append(Replace(Region("ffn"), "operator_replace", "low_rank_ffn"))
    comp = _OperatorCompressor(target, _SiteOperator(), actions)
    with omnispeed.apply(_model(), [comp]) as rt:
        req, _ = _state(bsz=1, padded=False)
        h = torch.randn(1, 4, 4)
        with pytest.raises(PlanConflictError):
            if other == "kv4":
                cache = LayeredCache(1)
                cache.is_kv_quant_layer = lambda _: True
                run_attn_site_impl(rt, req_state=req, site=comp.site, call_key=0, layer_idx=0,
                    hidden_states=h, domain="llm", run_native_attn=lambda: (h, None),
                    past_key_values=cache, use_cache=True, **_attn_args())
            else:
                _invoke(rt, comp, req, h)


@pytest.mark.parametrize("mode", [None, "drop", "keep"])
def test_single_sample_boolean_block_dispatch(mode):
    scope = torch.tensor([True, False, True, False])
    action = Skip(Region("block", token_scope=scope), kv_mode=mode)
    comp = _OperatorCompressor("block", None, [action])
    with omnispeed.apply(_model(), [comp]) as rt:
        req, _ = _state(bsz=1, padded=False)
        h = torch.randn(1, 4, 4)
        def keep(x, idx):
            assert idx is None
            assert req.step_cache[("_blk_replay", comp.site)][2] is action
            return (torch.where(scope[None, :, None], x, x * 2),)
        kwargs = dict(req_state=req, site=comp.site, call_key=0, hidden_states=h, domain="llm",
                      run_native=lambda x, idx: (x * 2,), run_keep_kv=keep)
        if mode == "drop":
            with pytest.raises(ConfigValidationError):
                execute_block_site_impl(rt, **kwargs)
        else:
            out = execute_block_site_impl(rt, **kwargs)[0]
            torch.testing.assert_close(out, torch.where(scope[None, :, None], h, h * 2))


def test_runtime_custom_hook_resolution_and_heterogeneous_head_groups():
    actions = tuple(Replace(Region("attn", heads=(head,)), "pattern_replace", "custom_pattern",
                            params=(("artifact_key", key),)) for head, key in enumerate(("deny", "allow")))
    comp = _OperatorCompressor("attn", None, actions, static=True)
    with omnispeed.apply(_model(), [comp]) as rt:
        req, _ = _state(bsz=1, padded=False)
        deny = CustomAttnPatternHook(allow_fn=lambda qs, qe, k: torch.zeros(1, qe-qs, k, dtype=torch.bool))
        allow = CustomAttnPatternHook(allow_fn=lambda qs, qe, k: torch.ones(1, qe-qs, k, dtype=torch.bool))
        rt._prepared_state.artifacts.update(deny=allow, allow=deny)
        req.step_cache[("_custom_attn_hook", 0, comp.site, "deny")] = deny
        req.step_cache["allow"] = allow
        h = torch.randn(1, 4, 4)
        kwargs = dict(req_state=req, site=comp.site, call_key=0, layer_idx=0, hidden_states=h,
                      domain="llm", run_native_attn=lambda: (h, None), past_key_values=None,
                      use_cache=False, output_attentions=True, **_attn_args())
        _, probs = run_attn_site_impl(rt, **kwargs)
        assert torch.equal(probs[:, 0], torch.zeros_like(probs[:, 0]))
        torch.testing.assert_close(probs[:, 1].sum(-1), torch.ones(1, 4))
        del req.step_cache["allow"]
        del rt._prepared_state.artifacts["allow"]
        # Replay with the same call_key=0 still reads the call-scoped snapshot (P0-4 replay safety):
        _, probs_rep = run_attn_site_impl(rt, **kwargs)
        torch.testing.assert_close(probs_rep[:, 1], probs[:, 1])
        # A brand-new call_key=1 without the artifact raises ConfigValidationError:
        kwargs_new = dict(kwargs, call_key=1)
        req.step_cache[("_custom_attn_hook", 1, comp.site, "deny")] = deny
        with pytest.raises(ConfigValidationError, match="CustomAttnPatternHook"):
            run_attn_site_impl(rt, **kwargs_new)


def test_attn_operator_cache_metadata_and_normalization_fields():
    class CachedOperator(_SiteOperator):
        def forward_site(self, h, ctx):
            self.seen.append(ctx)
            assert ctx.q_norm is qnorm and ctx.k_norm is knorm
            assert ctx.extra["sliding_window"] == 7
            return (h, None) if ctx.is_replay else ctx.run_native()
    qnorm, knorm = nn.Identity(), nn.Identity()
    op = CachedOperator()
    comp = _OperatorCompressor("attn", op)
    with omnispeed.apply(_model(), [comp]) as rt:
        req, _ = _state(bsz=1, padded=False, phase="train")
        cache = LayeredCache(1)
        req.cache = cache
        h = torch.randn(1, 4, 4)
        def native():
            kv = h.view(1, 4, 2, 2).transpose(1, 2)
            cache.update(kv, kv, 0)
            return h, None
        kwargs = dict(req_state=req, site=comp.site, layer_idx=0, hidden_states=h, domain="llm",
                      run_native_attn=native, past_key_values=cache, use_cache=True,
                      track_kv_tags=True, track_kv_pos=True, extra={"q_norm": qnorm, "k_norm": knorm, "sliding_window": 7}, **_attn_args())
        for key in (0, 0, 1):
            run_attn_site_impl(rt, call_key=key, **kwargs)
        assert cache.layer_length(0) == 8
        assert cache.get_kv_scope_tags_2d(0).shape == (1, 8)
        assert cache.get_kv_src_pos_2d(0).shape == (1, 8)
        assert [ctx.is_replay for ctx in op.seen] == [False, True, False]


@pytest.mark.parametrize("prefer_ref", [False, True])
def test_custom_pattern_all_false_does_not_leak_output_bias(prefer_ref):
    h = torch.randn(1, 3, 4, requires_grad=True)
    args = _attn_args()
    args["o_proj"] = nn.Linear(4, 4, bias=True)
    pos = torch.arange(3)[None]
    group = AttnHeadPatternGroup((0, 1), custom_rules=((None, None,
        lambda qs, qe, k: torch.zeros(1, qe-qs, k, dtype=torch.bool), None),))
    (out, _), _ = ATTN_PATTERN_OP(h, **args, past_key_values=None, layer_idx=0, use_cache=False,
        base_causal_mask=None, active_q_rows=None, kv_mode="keep", pattern_groups=[group],
        pos_q_slot=pos, pos_k_slot=pos, pos_q_src=pos, pos_k_src=pos, prefer_ref=prefer_ref)
    assert torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert torch.equal(h.grad, torch.zeros_like(h.grad))
    assert torch.equal(args["o_proj"].bias.grad, torch.zeros(4))


@pytest.mark.parametrize("target,capture", [("attn", True), ("attn", False), ("ffn", True), ("ffn", False)])
def test_operator_signal_callbacks_reject_missing_or_partial_capture(target, capture):
    signal = LLM_ATTN_O_IN if target == "attn" else LLM_FFN_DOWN_IN
    class SignalOperator(_SiteOperator):
        def forward_site(self, h, ctx):
            if target == "ffn":
                # A partial native down call must not leak through its original pre-hook.
                ctx.down_proj(torch.zeros(1, 1, ctx.inter_size))
                if capture:
                    ctx.capture_down_in_cb(torch.ones(*h.shape[:-1], ctx.inter_size))
            elif capture:
                ctx.capture_o_in_cb(h * 0 + 7)
                ctx.capture_qk_cb(h, h)
            return h if target == "ffn" else (h, None)
    class Probe(Compressor):
        def bindings(self, spec):
            return (SiteBinding(f"llm.layer.0.{target}", ("prefill",), timing="post", mode="read_only",
                                signals=(signal, LLM_ATTN_QK) if target == "attn" else (signal,)),)
    comp = _OperatorCompressor(target, SignalOperator())
    with omnispeed.apply(_model(), [comp, Probe()]) as rt:
        req, _ = _state(bsz=1, padded=False)
        h = torch.randn(1, 4, 4)
        if not capture:
            with pytest.raises(ConfigValidationError, match="capture"):
                _invoke(rt, comp, req, h)
        else:
            _invoke(rt, comp, req, h)
            result = req.signals[(0, comp.site, signal)]
            assert result.shape[:2] == (1, 4)
            assert torch.equal(result, torch.full_like(result, 7 if target == "attn" else 1))


def test_dynamic_ffn_native_managed_projection_and_saturated_width():
    from omnispeed.backbones.projection import ManagedProjection
    req, mmap = _state(bsz=1, padded=False)
    h = torch.randn(1, 4, 4, requires_grad=True)
    raw = [nn.Linear(4, 6), nn.Linear(4, 6), nn.Linear(6, 4)]
    gate, up, down = [ManagedProjection(str(i), m, {}) for i, m in enumerate(raw)]
    native = lambda x: raw[2](F.silu(raw[0](x)) * raw[1](x))
    kwargs = dict(req_state=req, site="llm.layer.0.ffn", hidden=h, domain="llm", run_native_ffn=native,
                  gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=6)
    out = execute_ffn_skips(_rt(), skips=[Skip(Region("ffn", channels=torch.tensor([0, 1, 2])))], **kwargs)
    assert req.op_counts[-1].active_tokens == 2
    assert torch.isfinite(torch.autograd.grad(out.sum(), h)[0]).all()
    zero = execute_ffn_skips(_rt(), skips=[Skip(Region("ffn", channels=torch.arange(6)))], **kwargs)
    assert torch.equal(zero, torch.zeros_like(zero))
    assert req.op_counts[-1].active_tokens == 0
