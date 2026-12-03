# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Numerical and lifecycle contracts for the fifteen general operation methods."""

from dataclasses import replace
import importlib
import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import omnispeed
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig, build_spec
from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, BUILTIN_METHOD_PROVENANCE
from omnispeed.compressors.skip import static_schedule as static, dynamic_routing as routing, dynamic_width as width
from omnispeed.compressors.replace import sparse_attn as sparse, decomposed_attn as decomposed
from omnispeed.compressors.ops_attn_pattern import ATTN_PATTERN_OP, AttnHeadPatternGroup
from omnispeed.core.layout import ModalityMap
from omnispeed.core.modality import Modality
from omnispeed.core.state import LayeredCache, RequestContext, RequestState, SiteContext
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError

MODULES = (static, routing, width, sparse, decomposed)
_MOD_NAMES = {m.__name__ for m in MODULES}
CATALOG = {k: v for k, v in BUILTIN_COMPRESSOR_CATALOG.items() if v[0] in _MOD_NAMES}
PROVENANCE = {k: BUILTIN_METHOD_PROVENANCE[k] for k in CATALOG}
CLASSES = {k: getattr(importlib.import_module(m), c) for k, (m, c) in CATALOG.items()}


pytestmark = pytest.mark.usefixtures("one_cpu_thread")


def _model(layers=3):
    torch.manual_seed(18)
    return TinyLLM(TinyLLMConfig(num_hidden_layers=layers, hidden_size=16, intermediate_size=24,
                               num_attention_heads=4, num_key_value_heads=2, vocab_size=40)).eval()


def _vision_map(mmap, protected_visual=False):
    b, length = mmap.batch_size, mmap.seq_len
    if length < 6:
        return mmap
    tags = mmap.modality.clone().view(b, length)
    tags[:, 1:5] = int(Modality.VISION)
    tags = torch.where(mmap.valid_mask.view(b, length), tags, int(Modality.PAD))
    protected = mmap.protected.clone().view(b, length)
    if protected_visual:
        protected[:, 1] = True
    sm = tuple({code: int(((tags[i] == code) & mmap.valid_mask.view(b, length)[i]).sum())
                for code in (Modality.TEXT, Modality.VISION)} for i in range(b))
    su = tuple({code: int(((tags[i] == code) & ~protected[i] & mmap.valid_mask.view(b, length)[i]).sum())
                for code in (Modality.TEXT, Modality.VISION)} for i in range(b))
    return replace(mmap, modality=tags.reshape(-1), protected=protected.reshape(-1),
                   media_id=torch.where(tags.reshape(-1) == int(Modality.VISION), mmap.sample_id, -1),
                   host_modality_counts={c: sum(row[c] for row in sm) for c in sm[0]},
                   host_unprotected_modality_counts={c: sum(row[c] for row in su) for c in su[0]},
                   host_sample_modality_counts=sm, host_sample_unprotected_modality_counts=su,
                   host_protected_count=int(protected.sum()),
                   host_sample_protected_counts=tuple(int(row.sum()) for row in protected),
                   host_bucket_counts=None, host_sample_bucket_counts=None)


@pytest.fixture
def vision_runtime(monkeypatch):
    original = ModalityMap.for_text_only
    monkeypatch.setattr(ModalityMap, "for_text_only", classmethod(lambda cls, **kw: _vision_map(original(**kw))))


def _context(comp, b=2, *, site="llm.layer.1.block", phase="prefill", padded=True, protected=True):
    length = 8
    valid = torch.ones(b, length, dtype=torch.bool)
    if padded:
        valid[-1, -1] = False
    mmap = ModalityMap.for_text_only(batch_size=b, seq_len=length, device=torch.device("cpu"),
                                    valid_mask=valid, host_sample_valid_counts=tuple(int(r.sum()) for r in valid))
    mmap = _vision_map(mmap, protected_visual=protected)
    req = RequestState(phase=phase)
    req.register_domain(mmap)
    hidden = torch.randn(b, length, 16, requires_grad=phase == "train")
    ctx = SiteContext(site=site, timing="pre", phase=phase, call_key=0, hidden=hidden,
                      modality_map=mmap, request_state=req, compressor_id=id(comp))
    comp.on_request_start(RequestContext(phase=phase, request_state=req, raw_inputs={}))
    return ctx, req


def _instances():
    return {
        "opskip": static.OpSkipCompressor(attn_layers=(0,), ffn_layers=(1,), block_layers=(2,)),
        "dop": static.DOPCompressor(attn_cutoff_layer=1, ffn_cutoff_layer=2),
        "halfv": static.HalfVCompressor(saturation_layer=1),
        "hidrop": static.HiDropCompressor(inject_layer=1, exit_layer=2),
        "vica": static.ViCACompressor(refresh_layers=(0,)),
        "yopo": static.YOPOCompressor(local_layers=(0,), subunit_layers=(1,), attn_heads=(0,), ffn_channels=(0, 2), freeze_layer=2),
        "reroute": routing.RerouteCompressor(route_layers=(0, 1), keep_count=2),
        "todre": routing.ToDRECompressor(exit_layer=2, prune_layer=1, keep_ratio=1),
        "visipruner_op": routing.VisiPrunerOpCompressor(),
        "group_route": routing.GroupRouteCompressor(num_groups=2),
        "adavskip": routing.AdaVSkipCompressor(weights_loaded=True),
        "core_matching": width.CoreMatchingCompressor(keep_channels=8),
        "hilberta": sparse.HilbertAReplace(),
        "zipvl": sparse.ZipVLReplace(block_size=1),
        "d_attn": decomposed.DAttnReplace(),
    }


def test_general_op_catalog_membership_and_domain_tags():
    assert len(CATALOG) == 15 and CATALOG.keys() == PROVENANCE.keys()
    own = {"hidrop", "vica", "group_route"}
    for key in CLASSES:
        entry = PROVENANCE[key]
        assert entry.kind == ("original" if key in own else "clean_room")
        assert entry.category == "operation" and entry.domain_tags == ("image", "general")


@pytest.mark.parametrize("key", tuple(CATALOG))
@pytest.mark.parametrize("batch", [1, 2])
def test_all_methods_tiny_llm_prefill(key, batch, vision_runtime):
    model, comp = _model(), _instances()[key]
    ids = torch.arange(8).repeat(batch, 1)
    mask = torch.ones_like(ids)
    if batch == 2:
        mask[-1, -1] = 0
    with torch.no_grad():
        base_logits = model(ids, attention_mask=mask, use_cache=False).logits
    with omnispeed.apply(model, [comp]), torch.no_grad():
        out = model(ids, attention_mask=mask, use_cache=True, output_hidden_states=True)
        assert out.logits.shape == (batch, 8, 40) and torch.isfinite(out.logits).all()
        if key in ("halfv", "vica"):
            torch.testing.assert_close(out.hidden_states[1][:, 1:5], out.hidden_states[2][:, 1:5], rtol=0, atol=0)
    with torch.no_grad():
        restored_logits = model(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(restored_logits, base_logits, rtol=0, atol=0)


def test_calibrated_schedules_and_pruning(vision_runtime):
    op = static.OpSkipCompressor.from_op_scores({(0, "attn"): 2., (1, "attn"): .1, (1, "ffn"): .2, (2, "block"): .3}, target_skip_count=2)
    assert op.attn_layers == (1,) and op.ffn_layers == (1,) and not op.block_layers
    yopo = static.YOPOCompressor.from_calibration_scores({0: 1., 1: .1, 2: .2}, target_skip_count=1,
        head_scores={0: .1, 1: .2}, channel_scores={0: .4, 1: .1, 2: .3}, skip_heads=1, skip_channels=2)
    assert yopo.block_layers == (1,) and yopo.attn_heads == (0,) and yopo.ffn_channels == (1, 2)
    for comp in (static.HalfVCompressor(saturation_layer=1, tail_keep_ratio=.5),
                 static.HiDropCompressor(inject_layer=0, exit_layer=3, prune_layers=(0, 1), final_keep_ratio=.25),
                 routing.ToDRECompressor(prune_layer=0, exit_layer=2, keep_ratio=.5)):
        model = _model()
        with omnispeed.apply(model, [comp]), torch.no_grad():
            out = model(torch.arange(8)[None], use_cache=True)
            assert out.logits.shape[1] < 8


@pytest.mark.parametrize("batch", [1, 2])
def test_reroute_exact_budget_protection_batch_isolation_and_recovery(batch, vision_runtime):
    comp = routing.RerouteCompressor(route_layers=(0,), keep_count=1)
    ctx, req = _context(comp, batch, protected=True)
    action = comp.on_pre_site(ctx)
    idx = action.region.token_scope
    assert idx.numel() == batch * 2  # three eligible visual tokens, keep one
    assert not torch.isin(idx, torch.arange(batch) * 8 + 1).any()
    assert ctx.modality_map.valid_mask[idx].all()
    assert (ctx.modality_map.modality[idx] == int(Modality.VISION)).all()
    assert not ctx.state["previous"].requires_grad
    model = _model()
    with omnispeed.apply(model, [comp]), torch.no_grad():
        out = model(torch.arange(8).repeat(batch, 1), use_cache=True, output_hidden_states=True)
        request = out.past_key_values.request_state
        # Replay records carry the actual per-layer routing decision.
        assert out.past_key_values.layer_length(0) == 8
        before, frozen, recovered = out.hidden_states[:3]
        skip = comp.on_pre_site(SiteContext(site="llm.layer.0.block", timing="pre", phase="prefill", call_key=99,
            hidden=before, modality_map=request.current_map("llm"), request_state=RequestState(phase="prefill"), compressor_id=id(comp))).region.token_scope
        torch.testing.assert_close(before.reshape(-1, 16)[skip], frozen.reshape(-1, 16)[skip])
        assert not torch.allclose(frozen.reshape(-1, 16)[skip], recovered.reshape(-1, 16)[skip])


@pytest.mark.parametrize("factory", [lambda: routing.AdaVSkipCompressor(),
                                     lambda: routing.GroupRouteCompressor(mode="router", num_groups=2)])
def test_trainable_routers_fail_fast_gradients_and_loaded_inference(factory, vision_runtime):
    comp, model = factory(), _model()
    with pytest.raises(ConfigValidationError, match="weights_loaded"):
        omnispeed.apply(model, [comp])
    with omnispeed.apply(model.train(), [comp], workload="train"):
        result = model(torch.arange(8)[None], use_cache=False)
        result.logits.square().mean().backward()
        routers = [m for m in model.modules() if isinstance(m, nn.Sequential)]
        assert routers and all(any(p.grad is not None and p.grad.abs().sum() > 0 for p in r.parameters()) for r in routers)
        saved = {k: v.clone() for k, v in model.state_dict().items()}
    comp.weights_loaded = True
    with omnispeed.apply(model.eval(), [comp]), torch.no_grad():
        model.load_state_dict(saved)
        out = model(torch.arange(8)[None], use_cache=True)
        assert torch.isfinite(out.logits).all() and out.past_key_values.layer_length(1) == 8
    assert not comp._routers


@pytest.mark.parametrize("ffn_only", [False, True])
def test_group_route_sample_conditioning(ffn_only):
    comp = routing.GroupRouteCompressor(route_layers=(1,), num_groups=2, keep_ratio=.5, ffn_only=ffn_only)
    ctx, _ = _context(comp)
    action = comp.on_pre_site(ctx)
    mask = action.region.token_scope.reshape(2, 8)
    assert action.region.target == ("ffn" if ffn_only else "block")
    assert not mask[:, [0, 1, 5, 6, 7]].any()
    assert mask[:, 2:5].any(1).all()


class _LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(base.in_features, 2) * .01)
        self.b = nn.Parameter(torch.randn(2, base.out_features) * .01)
        self.in_features, self.out_features = base.in_features, base.out_features
    @property
    def weight(self):
        return self.base.weight
    @property
    def bias(self):
        return self.base.bias
    def forward(self, x):
        return self.base(x) + x @ self.a @ self.b


@pytest.mark.parametrize("lora", [False, True])
def test_core_matching_width_and_lora_fallback(lora, vision_runtime):
    model, comp = _model(), width.CoreMatchingCompressor(layers=(0,), keep_channels=8)
    if lora:
        for name in ("up_proj", "gate_proj", "down_proj"):
            setattr(model.layers[0].mlp, name, _LoRA(getattr(model.layers[0].mlp, name)))
    with omnispeed.apply(model, [comp]), torch.no_grad():
        out = model(torch.arange(8)[None], use_cache=True)
        req = out.past_key_values.request_state
        disabled = req.state_for(id(comp))[("llm.layer.0.ffn", "disabled_channels")]
        assert disabled.shape == (16,) and disabled.dtype == torch.int64
        counts = [c for c in req.op_counts if "ffn" in c.op_name.lower()]
        assert counts
        if not lora:
            assert any(c.active_tokens is not None and c.active_tokens < c.input_tokens for c in counts)
        assert torch.isfinite(out.logits).all()


@pytest.mark.parametrize("kind", ["zipvl", "d_attn"])
@pytest.mark.parametrize("batch", [1, 2])
def test_attention_operator_prefill_decode_and_reduced_counts(kind, batch, vision_runtime):
    model, comp = _model(1), _instances()[kind]
    with omnispeed.apply(model, [comp]), torch.no_grad():
        out = model(torch.arange(8).repeat(batch, 1), use_cache=True)
        counts = [c for c in out.past_key_values.request_state.op_counts if c.op_name == f"{kind}_attention"]
        assert counts and all(dict(c.extra)["attention_pairs"] < dict(c.extra)["dense_attention_pairs"] for c in counts)
        cache = out.past_key_values
        out = model(torch.full((batch, 1), 8), use_cache=True, past_key_values=cache)
        assert out.logits.shape == (batch, 1, 40) and cache.layer_length(0) == 9
        assert torch.isfinite(out.logits).all()


def _operator_context(comp, batch=2, cache=None):
    site_ctx, req = _context(comp, batch, site="llm.layer.0.attn", padded=False, protected=False)
    h = site_ctx.hidden
    counts, captures = [], []
    qnorm, knorm = nn.LayerNorm(4), nn.LayerNorm(4)
    ctx = SimpleNamespace(site=site_ctx.site, layer_idx=0, mmap=site_ctx.modality_map, is_replay=False,
        q_proj=nn.Linear(16, 16, bias=False), k_proj=nn.Linear(16, 8, bias=False),
        v_proj=nn.Linear(16, 8, bias=False), o_proj=nn.Linear(16, 16, bias=False),
        num_heads=4, num_kv_heads=2, head_dim=4, scaling=.5, q_norm=qnorm, k_norm=knorm,
        apply_rope_fn=lambda q, k, qr, kr: (q, k), past_key_values=cache, use_cache=cache is not None,
        base_causal_mask=None, output_attentions=True, scratch={"attention": {}}, extra={},
        capture_qk_cb=lambda q, k: captures.append((q, k)), capture_o_in_cb=None, report_op_count=counts.append)
    return h, ctx, counts, captures


@pytest.mark.parametrize("comp", [sparse.ZipVLReplace(block_size=1), decomposed.DAttnReplace(alpha=.7)])
def test_attention_operator_norms_replay_and_text_isolation(comp):
    cache = LayeredCache(1)
    h, ctx, counts, captures = _operator_context(comp, cache=cache)
    op = comp.make_operator()
    out, weights = op.forward_site(h, ctx)
    assert cache.layer_length(0) == 8
    q, k = captures[-1]
    expected_q = ctx.q_norm(ctx.q_proj(h).view(2, 8, 4, 4)).transpose(1, 2)
    torch.testing.assert_close(q, expected_q)
    v = ctx.v_proj(h).view(2, 8, 2, 4).transpose(1, 2).repeat_interleave(2, dim=1)
    dense, _ = sparse.attend(q, k.repeat_interleave(2, dim=1), v,
                             sparse.attention_bias(ctx, h, 8), .5, True)
    reference = ctx.o_proj(dense.transpose(1, 2).reshape(2, 8, 16))
    torch.testing.assert_close(out[:, [0, 5, 6, 7]], reference[:, [0, 5, 6, 7]])
    ctx.is_replay = True
    ctx.report_op_count = lambda _: None
    again, again_weights = op.forward_site(h, ctx)
    torch.testing.assert_close(again, out)
    torch.testing.assert_close(again_weights, weights)
    assert cache.layer_length(0) == 8 and len(counts) == 1
    again.square().sum().backward()
    assert ctx.q_norm.weight.grad is not None and ctx.k_norm.weight.grad is not None


def test_hilbert_shift_and_scoped_cut_mask_priority():
    masks = []
    for layer in (0, 1):
        comp = sparse.HilbertAReplace(window_radius=1)
        ctx, req = _context(comp, b=1, site=f"llm.layer.{layer}.attn", padded=False, protected=False)
        action = comp.on_pre_site(ctx)
        hook = req.step_cache[("_custom_attn_hook", 0, ctx.site, dict(action.params)["artifact_key"])]
        masks.append(hook.allow_fn(0, 8, 8))
    assert not torch.equal(masks[0], masks[1])
    comp = sparse.HilbertAReplace(window_radius=0)
    ctx, req = _context(comp, b=1, site="llm.layer.0.attn", padded=False, protected=False)
    action = comp.on_pre_site(ctx)
    hook = req.step_cache[("_custom_attn_hook", 0, ctx.site, dict(action.params)["artifact_key"])]
    scope = static.scope_mask(ctx.modality_map, "vision").view(1, 8)
    cut = torch.zeros(1, 8, 8, dtype=torch.bool)
    cut[:, 3] = True
    group = AttnHeadPatternGroup((0, 1), cut_mask=cut, custom_rules=((scope, scope, hook.allow_fn, None),))
    h = torch.randn(1, 8, 4, requires_grad=True)
    pos = torch.arange(8)[None]
    (out, weights), _ = ATTN_PATTERN_OP(h, q_proj=nn.Identity(), k_proj=nn.Identity(), v_proj=nn.Identity(),
        o_proj=nn.Identity(), num_heads=2, num_kv_heads=2, head_dim=2, scaling=2 ** -.5,
        apply_rope_fn=lambda q, k, qr, kr: (q, k), past_key_values=None, layer_idx=0, use_cache=False,
        base_causal_mask=None, active_q_rows=None, kv_mode="keep", pattern_groups=[group],
        pos_q_slot=pos, pos_k_slot=pos, pos_q_src=pos, pos_k_src=pos, need_weights=True, prefer_ref=True)
    assert weights[:, :, 3].count_nonzero() == 0 and out[:, 3].count_nonzero() == 0
    assert weights[:, :, 6, 1:5].gt(0).all()  # text still reads all visual KV
    assert weights[:, :, 4, 1:4].count_nonzero() == 0
    out.square().sum().backward()
    assert torch.isfinite(h.grad).all()


@pytest.mark.parametrize("kind", ["todre", "visipruner_op"])
def test_optional_dynamic_exit_executes_and_freezes_both_residuals(kind, vision_runtime):
    comp = (routing.ToDRECompressor(exit_layer=3, prune_layer=0, keep_ratio=1,
                                   candidate_layers=(0, 1), text_threshold=2, vision_threshold=2, allow_sync=True)
            if kind == "todre" else routing.VisiPrunerOpCompressor(exit_layer=3,
                                   perturbation_threshold=1e6, allow_sync=True))
    model = _model()
    with omnispeed.apply(model, [comp]), torch.no_grad():
        result = model(torch.arange(8).repeat(2, 1), use_cache=True, output_hidden_states=True)
        before, after = result.hidden_states[1:3]
        torch.testing.assert_close(before[:, 1:5], after[:, 1:5], atol=0, rtol=0)
        assert not torch.equal(before[:, 5:], after[:, 5:])
        assert result.past_key_values.layer_lengths_snapshot() == (8, 8, 8)


def test_todre_thresholds_are_per_sample_and_default_is_static():
    comp = routing.ToDRECompressor(allow_sync=True, text_threshold=.2, vision_threshold=.2)
    ctx, req = _context(comp, padded=False)
    # Sample zero puts mass on the first text key; sample one puts it on vision.
    q = torch.ones(2, 2, 8, 1)
    k = torch.full_like(q, -20)
    k[0, :, 0] = 20
    k[1, :, 1:5] = 20
    from omnispeed.core.types import LLM_ATTN_QK
    req.signals[(0, ctx.site, LLM_ATTN_QK)] = (q, k)
    comp.on_post_site(ctx)
    assert ctx.state["exited"].tolist() == [True, False]
    for default in (routing.ToDRECompressor(), routing.VisiPrunerOpCompressor()):
        assert not default.allow_sync
        assert all(not b.signals for b in default.bindings(build_spec(_model().config.to_dict())))


@pytest.mark.parametrize("factory", [lambda: routing.AdaVSkipCompressor(route_layers=(0,), target="both"),
                                     lambda: routing.AdaVSkipCompressor(route_layers=(0,), target="block"),
                                     lambda: routing.GroupRouteCompressor(route_layers=(0,), mode="router", num_groups=2),
                                     lambda: routing.GroupRouteCompressor(route_layers=(0,), mode="router", num_groups=2, ffn_only=True)])
def test_router_checkpoint_replay_rebuilds_task_gradients(factory, vision_runtime):
    model, comp = _model(1).train(), factory()
    model.gradient_checkpointing = True
    with omnispeed.apply(model, [comp], workload="train"):
        out = model(torch.arange(8).repeat(2, 1), use_cache=False)
        out.logits.square().mean().backward()
        router = comp._routers[0]
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in router.parameters())
        assert sum(p.grad.abs().sum() for p in router.parameters()) > 0


@pytest.mark.parametrize("kind", ["zipvl", "d_attn"])
@pytest.mark.parametrize("cache_mode", ["dynamic", "static"])
def test_attention_warm_prefix_replay_survives_later_cache_appends(kind, cache_mode):
    comp = _instances()[kind]
    cache = LayeredCache(1, mode=cache_mode, max_cache_len=32 if cache_mode == "static" else None)
    prefix = torch.randn(2, 2, 3, 4)
    cache.update(prefix, prefix, 0)
    h, ctx, counts, _ = _operator_context(comp, cache=cache)
    op = comp.make_operator()
    first, _ = op.forward_site(h, ctx)
    cache.update(prefix[:, :, :2], prefix[:, :, :2], 0)
    assert cache.layer_length(0) == 13
    ctx.is_replay, ctx.report_op_count = True, lambda _: None
    again, _ = op.forward_site(h, ctx)
    torch.testing.assert_close(again, first)
    assert cache.layer_length(0) == 13 and len(counts) == 1


def test_zipvl_has_no_future_token_dependence_and_exact_count():
    comp = sparse.ZipVLReplace(block_size=2, keep_ratio=.25, sink_size=1, local_window=1)
    h, ctx, counts, _ = _operator_context(comp)
    op = comp.make_operator()
    out, _ = op.forward_site(h, ctx)
    changed = h.clone()
    changed[:, 3:] += torch.randn_like(changed[:, 3:]) * 100
    again, _ = op.forward_site(changed, ctx)
    torch.testing.assert_close(out[:, :3], again[:, :3])
    # Two visual blocks/sample: K=max(ceil(8*.25), 1+2*1)=3.
    expected = 2 * 4 * (4 * 8 + 4 * 3)
    assert dict(counts[0].extra)["attention_pairs"] == expected
    assert dict(counts[0].extra)["probe_pairs"] == 2 * 2 * 4 * 8


@pytest.mark.parametrize("comp", [static.DOPCompressor(attn_cutoff_layer=1, kv_mode="drop"),
                                  static.ViCACompressor(attn_only=True, refresh_layers=(0,), query_scope="vision", kv_scope="vision")])
def test_static_alternate_attention_policies(comp, vision_runtime):
    model = _model()
    with omnispeed.apply(model, [comp]), torch.no_grad():
        result = model(torch.arange(8)[None], use_cache=True)
        assert torch.isfinite(result.logits).all()
        if isinstance(comp, static.DOPCompressor):
            assert result.past_key_values.layer_lengths_snapshot() == (8, 4, 4)
        else:
            assert result.past_key_values.layer_lengths_snapshot() == (8, 8, 8)


@pytest.mark.parametrize("method_key", sorted(BUILTIN_COMPRESSOR_CATALOG))
def test_all_builtin_compressors_bindings_idempotent(method_key: str) -> None:
    """Every catalog compressor must have idempotent `bindings(spec)` across repeated calls."""
    from _factories import qwen25_omni_spec
    from omnispeed.recipe import get_method_class

    cls = get_method_class(method_key)
    preset_kwargs = {
        "shortv": {"site": "llm.layer.0.attn"},
        "token_select": {"site": "llm.layer.0.block", "keep_ratio": 0.5},
    }
    kw = preset_kwargs.get(method_key, {})
    sig = inspect.signature(cls.__init__)
    missing_required = [
        name
        for name, param in list(sig.parameters.items())[1:]
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and param.default is inspect.Parameter.empty
        and name not in kw
    ]
    if missing_required:
        pytest.skip(f"{method_key} requires mandatory constructor args: {missing_required}")
    inst = cls(**kw)
    spec = qwen25_omni_spec(vision_depth=4)
    try:
        first = tuple(inst.bindings(spec))
    except (ConfigValidationError, BackendCapabilityError):
        spec = build_spec(TinyLLMConfig(num_hidden_layers=4, hidden_size=16, intermediate_size=32, num_attention_heads=4, num_key_value_heads=2))
        try:
            first = tuple(inst.bindings(spec))
        except (ConfigValidationError, BackendCapabilityError):
            pytest.skip(f"{method_key} default config does not match generic test specs")
    state_after_first = {k: repr(v) for k, v in vars(inst).items()}
    second = tuple(inst.bindings(spec))
    state_after_second = {k: repr(v) for k, v in vars(inst).items()}
    assert first == second, f"{method_key}.bindings(spec) is not idempotent!"
    assert state_after_first == state_after_second, f"{method_key}.bindings(spec) mutated instance vars on 2nd call!"
