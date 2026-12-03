# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU lineage, budgeting and attention-routing contracts for audio methods."""

from dataclasses import fields, replace
import importlib
import inspect
import json

import pytest
import torch

from _factories import qwen25_omni_spec, qwen3_omni_moe_spec
import omnispeed
from omnispeed.backbones.qwen35 import build_spec as build_hybrid
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, BUILTIN_METHOD_PROVENANCE
from omnispeed.compressors.prune import audio_encoder as enc, audio_llm as dec
from omnispeed.core.layout import LayoutDelta, ModalityMap
from omnispeed.core.modality import Modality
from omnispeed.core.state import RequestState, SiteContext
from omnispeed.core.types import AttnScoreQuery, ConfigValidationError

_AUDIO_MODS = {enc.__name__, dec.__name__}
CATALOG = {k: v for k, v in BUILTIN_COMPRESSOR_CATALOG.items() if v[0] in _AUDIO_MODS}
PROVENANCE = {k: BUILTIN_METHOD_PROVENANCE[k] for k in CATALOG}
CLASSES = {key: getattr(importlib.import_module(module), name) for key, (module, name) in CATALOG.items()}

pytestmark = pytest.mark.usefixtures("one_cpu_thread")


def _spec(qwen3=False):
    return qwen3_omni_moe_spec(vision_depth=2) if qwen3 else qwen25_omni_spec(vision_depth=2)


def _ctx(comp, batch=1, frames=15, *, site=None, multi=False, protected=False, packed=False):
    if site is None:
        site = "llm.layer.1.block" if isinstance(comp, dec.DecoderAudioCompressor) else "projector_audio"
    domain = "llm" if site.startswith("llm") else ("audio" if site.startswith("audio.") else site)
    text = 3 if domain == "llm" else 0
    length = frames + text + 1
    valid = torch.ones(batch, length, dtype=torch.bool)
    valid[:, -1] = False
    prot = torch.zeros_like(valid)
    if protected:
        prot[:, 0] = True
    mmap = ModalityMap.for_text_only(batch_size=batch, seq_len=length, device=torch.device("cpu"),
        valid_mask=valid, host_sample_valid_counts=(frames + text,) * batch,
        protected_mask=prot, host_protected_count=batch if protected else 0,
        host_sample_protected_counts=(int(protected),) * batch)
    mods = mmap.modality.reshape(batch, length).clone()
    mods[:, :frames] = int(Modality.AUDIO)
    media = torch.full((batch, length), -1, dtype=torch.int64)
    chunks = torch.zeros_like(media)
    split = frames // 2
    for b in range(batch):
        media[b, :frames] = b * 2
        if multi:
            media[b, split:frames] += 1
            chunks[b, split:frames] = 1
    counts = {Modality.AUDIO: frames * batch}
    sample = {Modality.AUDIO: frames}
    if text:
        counts[Modality.TEXT], sample[Modality.TEXT] = text * batch, text
    unprot = dict(sample)
    unprot[Modality.AUDIO] -= int(protected)
    bucket = (split - int(protected), frames - split) if multi else (frames - int(protected),)
    mmap = replace(mmap, domain=domain, modality=mods.flatten(), media_id=media.flatten(), chunk_id=chunks.flatten(),
        host_modality_counts=counts, host_unprotected_modality_counts={m: c * batch for m, c in unprot.items()},
        host_sample_modality_counts=tuple(dict(sample) for _ in range(batch)),
        host_sample_unprotected_modality_counts=tuple(dict(unprot) for _ in range(batch)),
        host_sample_bucket_counts=(bucket,) * batch)
    torch.manual_seed(71)
    x = torch.randn(batch, length, 8)
    x[:, -1] = float("nan")
    if packed:
        keep = valid.flatten().nonzero().flatten()
        mmap, _ = mmap.apply_select(keep, sample_counts=(frames + text,) * batch)
        mmap = replace(mmap, layout="packed_1d", seq_len=None, host_sample_bucket_counts=(bucket,) * batch)
        x = x.reshape(-1, 8)[keep]
    state = RequestState(phase="prefill", debug_checks=True)
    state.register_domain(mmap)
    ctx = SiteContext(site=site, timing="post", phase="prefill", call_key=0, hidden=x,
                      modality_map=mmap, request_state=state, compressor_id=id(comp))
    width = mmap.seq_len if mmap.layout == "padded_3d" else mmap.num_tokens
    b = batch if mmap.layout == "padded_3d" else 1
    raw = torch.arange(b * width).reshape(b, width).float() + 1
    state.signals[(0, site, AttnScoreQuery(query_mode="text_only"))] = raw
    state.signals[(0, site, AttnScoreQuery(query_mode="text_only", reduce_heads="none"))] = raw[:, None].repeat(1, 3, 1)
    return ctx, state


def _apply(ctx, action):
    mmap, x = ctx.modality_map, ctx.hidden.reshape(ctx.modality_map.num_tokens, -1)
    kw = dict(sample_counts=action.sample_counts, updated_modality_counts=action.modality_counts,
              updated_sample_modality_counts=action.sample_modality_counts)
    if action.kind == "select":
        reps = action.keep_indices
        out, _ = mmap.apply_select(reps, **kw)
        values = x[reps]
    else:
        reps = action.rep_indices
        out, _, _ = mmap.apply_merge(action.src_to_dst, action.weights, num_out=action.num_out,
            rep_indices=reps, position_policy="anchor", **kw)
        values = []
        for j in range(action.num_out):
            src = torch.where(action.src_to_dst == j)[0]
            assert src.numel() > 0
            weight = action.weights[src]
            values.append((x[src].float() * weight[:, None]).sum(0) / weight.sum())
            for attr in ("sample_id", "media_id", "chunk_id", "modality"):
                assert (getattr(mmap, attr)[src] == getattr(mmap, attr)[reps[j]]).all()
        values = torch.stack(values)
        assert out.mass.sum() == mmap.mass[mmap.valid_mask].sum()
    assert torch.isfinite(values).all()
    assert torch.all(reps[1:] > reps[:-1])
    assert mmap.valid_mask[reps].all()
    untouched = mmap.valid_mask & ((mmap.modality != int(Modality.AUDIO)) | mmap.protected)
    for idx in torch.where(untouched)[0]:
        dst = torch.where(reps == idx)[0]
        assert dst.numel() == 1 and torch.equal(values[dst[0]], x[idx])
    assert out.host_protected_count == mmap.host_protected_count
    return out, values


@pytest.mark.parametrize("key", sorted(CATALOG))
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("frames", [15, 21, 33])
def test_all_methods_odd_audio_counts(key, batch, frames):
    comp = CLASSES[key]()
    comp.bindings(_spec())
    ctx, _ = _ctx(comp, batch, frames)
    action = comp.on_post_site(ctx)
    out, _ = _apply(ctx, action)
    expected = max(round(frames * 0.5), (frames + 1) // 2) if key == "a_tome" else round(frames * 0.5)
    assert out.count(Modality.AUDIO) == batch * expected
    assert action.sample_counts == (expected + (3 if ctx.modality_map.domain == "llm" else 0),) * batch


@pytest.mark.parametrize("key", sorted(CATALOG))
@pytest.mark.parametrize("packed", [False, True])
def test_multi_clip_protected_and_chunk_isolation(key, packed):
    comp = CLASSES[key]()
    comp.bindings(_spec())
    ctx, _ = _ctx(comp, 2, 21, multi=True, protected=True, packed=packed)
    action = comp.on_post_site(ctx)
    out, _ = _apply(ctx, action)
    assert out.count(Modality.AUDIO) < 42
    assert len(action.sample_counts) == 2


@pytest.mark.parametrize("key", sorted(CATALOG))
def test_catalog_serialization_qwen_specs_and_projector_noninterference(key):
    comp = CLASSES[key]()
    assert "modalities" not in inspect.signature(type(comp)).parameters
    knobs = {f.name: getattr(comp, f.name) for f in fields(comp) if f.init}
    reconstructed = type(comp)(**json.loads(json.dumps(knobs)))
    assert reconstructed.token_scope == "audio"
    for qwen3 in (False, True):
        assert comp.bindings(_spec(qwen3))
    for domain in ("projector", "projector_video"):
        ctx, _ = _ctx(comp, site=domain)
        assert comp.on_post_site(ctx) is None
        assert comp.on_pre_site(ctx) is None
    assert PROVENANCE[key].kind == "clean_room"
    assert PROVENANCE[key].category == "token" and PROVENANCE[key].domain_tags == ("audio",)
    assert PROVENANCE[key].paper and "xxxxx" not in PROVENANCE[key].paper
    assert set(CATALOG) == set(PROVENANCE) and len(CATALOG) == 10


@pytest.mark.parametrize("frames", [15, 21, 33])
def test_atome_stride_two_restore_and_odd_tail(frames):
    spec = _spec()
    assert spec.sites["audio.layer.0.block"].merge_unit == 2
    comp = enc.AToMePruner(merge_site="audio.layer.0.block")
    bindings = comp.bindings(spec)
    assert bindings[0].declared_effects[0].is_temporary_merge
    assert bindings[1].site == "projector_audio" and bindings[1].timing == "pre"
    ctx, state = _ctx(comp, 2, frames, site="audio.layer.0.block")
    action = comp.on_post_site(ctx)
    _apply(ctx, action)
    for b in range(2):
        assert (action.rep_indices == b * (frames + 1) + frames - 1).any()
    restore_ctx = SiteContext(
        site="projector_audio",
        timing="pre",
        phase="prefill",
        call_key=0,
        hidden=ctx.hidden,
        modality_map=ctx.modality_map,
        request_state=state,
        compressor_id=id(comp),
    )
    restore = comp.on_pre_site(restore_ctx)
    assert restore.kind == "restore" and restore.restore_from_site == "audio.layer.0.block"
    assert comp.on_pre_site(restore_ctx) is None
    with pytest.raises(ConfigValidationError, match="paired"):
        enc.AToMePruner(merge_site="audio.layer.0.block", restore_site=None).bindings(spec)
    with pytest.raises(ConfigValidationError, match="paired"):
        enc.AToMePruner(merge_site="audio.layer.0.block", restore_timing="post").bindings(spec)


@pytest.mark.parametrize("batch", [1, 2])
def test_headrouter_different_from_uniform_head_mean(batch):
    comp = dec.HeadRouterPruner(keep_ratio=0.25)
    comp.bindings(_spec())
    ctx, state = _ctx(comp, batch, 4)
    # Focused head votes for token 0. Diffuse head votes for token 1, but
    # spends most of its mass on text; uniform averaging wrongly favors 1.
    raw = torch.zeros(batch, 2, 8)
    raw[:, 0, 0] = 0.9
    raw[:, 0, 4] = 0.1
    raw[:, 1, 1] = 1.0
    raw[:, 1, 4:7] = 10.0
    state.signals[(0, ctx.site, AttnScoreQuery(query_mode="text_only", reduce_heads="none"))] = raw
    action = comp.on_post_site(ctx)
    routed = action.keep_indices[ctx.modality_map.modality[action.keep_indices] == int(Modality.AUDIO)]
    assert routed.tolist() == [b * 8 for b in range(batch)]
    assert raw.mean(1)[:, :4].argmax(-1).tolist() == [1] * batch
    _apply(ctx, action)
    if batch == 1:
        state.signals[(0, ctx.site, AttnScoreQuery(query_mode="text_only", reduce_heads="none"))] = raw[0]
        assert torch.equal(comp.on_post_site(ctx).keep_indices, action.keep_indices)


def test_audio_flux_composes_pooling_and_llm_pruning_edges():
    comp = dec.AudioTETRISPruner(flux_weight=1.0, keep_ratio=0.5)
    bindings = comp.bindings(_spec())
    assert bindings[0].mode == "read_only" and bindings[0].signals == ()
    tower, state = _ctx(comp, frames=7, site="audio.layer.0.block")
    x = torch.tensor([0., 1., 3., 6., 10., 15., 21., 0.]).view(1, 8, 1)
    tower = SiteContext(site=tower.site, timing="pre", phase="prefill", call_key=0, hidden=x,
        modality_map=tower.modality_map, request_state=state, compressor_id=id(comp))
    assert comp.on_pre_site(tower) is None
    flux, version = state.state_for(id(comp))["acoustic_flux"]
    assert flux.tolist() == [0., 1., 2., 3., 4., 5., 6., 0.]
    llm, _ = _ctx(comp, frames=3)
    mmap = replace(llm.modality_map, version=2)
    state.register_domain(mmap)
    state.layout_graph.add_edge(LayoutDelta.from_old_to_new(src_domain="audio", src_version=version,
        dst_domain="projector_audio", dst_version=0, num_in=8, num_out=4,
        old_to_new=torch.tensor([0, 0, 1, 1, 2, 2, 3, -1])))
    state.layout_graph.add_edge(LayoutDelta.from_old_to_new(src_domain="projector_audio", src_version=0,
        dst_domain="llm", dst_version=1, num_in=4, num_out=8,
        old_to_new=torch.tensor([0, 1, 2, 3])))
    state.layout_graph.add_edge(LayoutDelta.from_old_to_new(src_domain="llm", src_version=1,
        dst_domain="llm", dst_version=2, num_in=8, num_out=7,
        old_to_new=torch.tensor([0, -1, 1, 2, 3, 4, 5, 6])))
    ctx = SiteContext(site=llm.site, timing="post", phase="prefill", call_key=0, hidden=llm.hidden,
        modality_map=mmap, request_state=state, compressor_id=id(comp))
    state.signals[(0, ctx.site, AttnScoreQuery(query_mode="text_only"))] = torch.ones(1, 7)
    assert comp.projected_flux(ctx).tolist() == [0.5, 4.5, 6., 0., 0., 0., 0.]
    action = comp.on_post_site(ctx)
    assert action.keep_indices.tolist() == [1, 2, 3, 4, 5]
    _apply(ctx, action)


def test_unseg_exact_boundaries_and_segment_means():
    comp = enc.UnSegPruner(target_segments=3)
    x = torch.tensor([[1., 0.]] * 3 + [[0., 1.]] * 4 + [[-1., 0.]] * 2)
    plan = comp.pick(x, 5, x.norm(dim=-1), torch.zeros(9, 3, dtype=torch.int64))
    assert plan.rep_indices.tolist() == [0, 3, 7]
    assert plan.src_to_dst.tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2]


def test_local_matching_multipass_and_segment_floor():
    x = torch.randn(33, 8)
    buckets = torch.zeros(33, 3, dtype=torch.int64)
    comp = enc.LTBMPruner(keep_ratio=0.1, num_iters=5, window_size=1)
    plan = comp.pick(x, 3, x.norm(dim=-1), buckets)
    assert plan.num_out == 3 and (plan.src_to_dst >= 0).all()
    assert sorted(set(plan.src_to_dst.tolist())) == [0, 1, 2]
    scores = torch.arange(33).float()
    idx = enc.segment_select(x, 8, scores, num_segments=4, floor=2)
    assert torch.bincount(idx * 4 // 33, minlength=4).tolist() == [2, 2, 2, 2]
    recycle = enc.TimePrunePruner(recycle=True).pick(x, 8, scores, buckets)
    assert recycle.num_out == 8 and (recycle.src_to_dst >= 0).all()


@pytest.mark.parametrize("cls", [dec.SpeechPrunePruner, dec.HeadRouterPruner, dec.AudioTETRISPruner])
def test_attention_methods_resolve_hybrid_full_attention(cls):
    spec = build_hybrid({"model_type": "qwen3_5", "text_config": {
        "num_hidden_layers": 4, "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}})
    assert cls(prune_layer=1).bindings(spec)[-1].site == "llm.layer.3.block"
    with pytest.raises(ConfigValidationError, match="full attention"):
        cls(prune_layer=1, auto_snap_full_attn=False).bindings(spec)


@pytest.mark.parametrize("cls", [dec.FastAdaSPPruner, dec.SpeechPrunePruner, dec.HeadRouterPruner, dec.AudioTETRISPruner])
@pytest.mark.parametrize("batch", [1, 2])
def test_tiny_runtime_text_preservation_and_teardown(cls, batch):
    model = TinyLLM(TinyLLMConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2)).eval()
    ids = torch.arange(7)[None].expand(batch, -1)
    with torch.no_grad():
        expected = model(ids, use_cache=False).logits
        runtime = omnispeed.apply(model, [cls()])
        try:
            assert torch.allclose(model(ids, use_cache=False).logits, expected, atol=1e-6)
        finally:
            runtime.remove()
        assert torch.equal(model(ids, use_cache=False).logits, expected)


def test_affinity_optional_decoder_stage_and_missing_bucket_rejection():
    comp = dec.AffinityPoolingPruner(llm_layer=2)
    assert len(comp.bindings(_spec())) == 2
    ctx, _ = _ctx(comp, 2, 21, site="llm.layer.2.block")
    _apply(ctx, comp.on_post_site(ctx))
    broken, state = _ctx(comp, multi=True)
    mmap = replace(broken.modality_map, host_sample_bucket_counts=None)
    broken = SiteContext(site=broken.site, timing="post", phase="prefill", call_key=0,
        hidden=broken.hidden, modality_map=mmap, request_state=state, compressor_id=id(comp))
    with pytest.raises(ConfigValidationError, match="bucket counts"):
        comp.on_post_site(broken)


@pytest.mark.parametrize("key", ["fastadasp", "speechprune", "headrouter", "audiotetris", "dap_audio"])
def test_mixed_modalities_and_chunks_within_same_media(key):
    comp = CLASSES[key](**({"llm_layer": 1} if key == "dap_audio" else {}))
    comp.bindings(_spec())
    ctx, state = _ctx(comp, 2, 15, multi=True, site="llm.layer.1.block")
    mmap = ctx.modality_map
    modality = mmap.modality.reshape(2, 19).clone()
    modality[:, 15:18] = torch.tensor([int(Modality.TEXT), int(Modality.VISION), int(Modality.VIDEO)])
    sample = {Modality.AUDIO: 15, Modality.TEXT: 1, Modality.VISION: 1, Modality.VIDEO: 1}
    # Both audio chunks now belong to one media instance. chunk_id alone
    # must still prevent affinity and adjacent matching across this boundary.
    media = mmap.media_id.reshape(2, 19).clone()
    media[:, :15] = torch.arange(2)[:, None]
    mmap = replace(mmap, modality=modality.flatten(), media_id=media.flatten(),
        host_modality_counts={m: c * 2 for m, c in sample.items()},
        host_unprotected_modality_counts={m: c * 2 for m, c in sample.items()},
        host_sample_modality_counts=(sample, sample), host_sample_unprotected_modality_counts=(sample, sample))
    ctx = SiteContext(site=ctx.site, timing="post", phase="prefill", call_key=0,
        hidden=ctx.hidden, modality_map=mmap, request_state=state, compressor_id=id(comp))
    out, _ = _apply(ctx, comp.on_post_site(ctx))
    for modality in (Modality.TEXT, Modality.VISION, Modality.VIDEO):
        assert out.count(modality) == 2


@pytest.mark.parametrize("cls,kwargs", [
    (enc.UnSegPruner, {"target_segments": 2.5}),
    (enc.LTBMPruner, {"num_iters": True}),
    (enc.LTBMPruner, {"window_size": 0}),
    (enc.SegmentwiseTopKPruner, {"seg_floor": -1}),
    (enc.TimePrunePruner, {"novelty_weight": float("nan")}),
    (enc.AToMePruner, {"token_scope": "text"}),
])
def test_invalid_recipe_knobs_fail_before_execution(cls, kwargs):
    with pytest.raises(ConfigValidationError):
        cls(**kwargs)
