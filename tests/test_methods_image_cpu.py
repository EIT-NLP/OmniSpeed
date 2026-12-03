# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU references and runtime contracts for image token compression."""

from dataclasses import replace
import importlib
import inspect
import json

import pytest
import torch
from torch.nn import functional as F

import omnispeed
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, BUILTIN_METHOD_PROVENANCE
from omnispeed.compressors.functional import _image_ops as ops
from omnispeed.compressors.prune import image_encoder as enc, image_projector as proj, image_llm as dec
from omnispeed.core.layout import ModalityMap
from omnispeed.core.modality import Modality
from omnispeed.core.state import RequestContext, RequestState, SiteContext
from omnispeed.core.types import AttnScoreQuery, ConfigValidationError
from omnispeed.recipe import dump_recipe, parse_recipe

_IMAGE_MODS = {enc.__name__, proj.__name__, dec.__name__}
_DEC_KEYS = {k for k, v in BUILTIN_COMPRESSOR_CATALOG.items() if v[0] == dec.__name__}
CATALOG = {k: v for k, v in BUILTIN_COMPRESSOR_CATALOG.items() if v[0] in _IMAGE_MODS}
PROVENANCE = {k: BUILTIN_METHOD_PROVENANCE[k] for k in CATALOG}
CLASSES = {key: getattr(importlib.import_module(module), name) for key, (module, name) in CATALOG.items()}


pytestmark = pytest.mark.usefixtures("one_cpu_thread")


def _spec(kind="qwen2_5_vl"):
    cfg = {"model_type": kind, "vision_config": {"depth": 4, "num_hidden_layers": 4,
            "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
            "num_attention_heads": 4, "spatial_merge_size": 2},
           "text_config": {"num_hidden_layers": 4, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4, "full_attention_interval": 4}}
    if kind == "llava":
        cfg.update(cfg["text_config"])
        cfg.update(architectures=["LlavaQwenForCausalLM"], mm_hidden_size=32, mm_vision_select_layer=-2)
    return omnispeed.get_model_spec(cfg)


def _context(batch=1, *, site="projector", padded=True, compressor=None):
    length = 12
    valid = torch.ones(batch, length, dtype=torch.bool)
    valid[:, 0] = False
    if batch == 2:
        valid[1, 1] = False
    protected = torch.zeros_like(valid)
    protected[:, 2] = True
    mmap = ModalityMap.for_text_only(batch_size=batch, seq_len=length, device=torch.device("cpu"),
        valid_mask=valid, host_sample_valid_counts=tuple(int(r.sum()) for r in valid),
        protected_mask=protected, host_protected_count=batch, host_sample_protected_counts=(1,) * batch)
    modality = mmap.modality.clone().view(batch, length)
    modality[:, 2:10] = int(Modality.VISION)
    sample_mods = tuple({Modality.VISION: 8, Modality.TEXT: int(valid[b].sum()) - 8} for b in range(batch))
    sample_unprotected = tuple({Modality.VISION: 7, Modality.TEXT: row[Modality.TEXT]} for row in sample_mods)
    mmap = replace(mmap, domain="llm" if site.startswith("llm") else "projector", modality=modality.reshape(-1),
        media_id=torch.where(modality.reshape(-1) == int(Modality.VISION), mmap.sample_id, -1),
        host_modality_counts={Modality.VISION: 8 * batch, Modality.TEXT: sum(row[Modality.TEXT] for row in sample_mods)},
        host_unprotected_modality_counts={Modality.VISION: 7 * batch, Modality.TEXT: sum(row[Modality.TEXT] for row in sample_mods)},
        host_sample_modality_counts=sample_mods, host_sample_unprotected_modality_counts=sample_unprotected)
    torch.manual_seed(13)
    x = torch.randn(batch, length, 8).masked_fill(~valid[:, :, None], float("nan"))
    state = RequestState(phase="prefill", debug_checks=True)
    state.register_domain(mmap)
    ctx = SiteContext(site=site, timing="post", phase="prefill", call_key=0, hidden=x,
        modality_map=mmap, request_state=state, compressor_id=id(compressor))
    for mode in ("last_text_token", "text_only"):
        state.signals[(0, site, AttnScoreQuery(query_mode=mode, reduce_heads="mean"))] = torch.arange(batch * length).reshape(batch, length).float()
    return ctx, state


def _materialize(ctx, action):
    mmap = ctx.modality_map
    x = ctx.hidden.reshape(mmap.num_tokens, -1)
    metadata = dict(sample_counts=action.sample_counts, updated_modality_counts=action.modality_counts,
        updated_sample_modality_counts=action.sample_modality_counts,
        updated_media_counts=action.media_counts, updated_chunk_counts=action.chunk_counts)
    if action.kind == "select":
        out_map, _ = mmap.apply_select(action.keep_indices, **metadata)
        values = x[action.keep_indices]
        reps = action.keep_indices
    else:
        out_map, _, _ = mmap.apply_merge(action.src_to_dst, action.weights, num_out=action.num_out,
            position_policy="anchor", rep_indices=action.rep_indices, **metadata)
        mapping = action.src_to_dst
        values = []
        for j in range(action.num_out):
            src = torch.where(mapping == j)[0]
            weight = action.weights[src]
            values.append((x[src].float() * weight[:, None]).sum(0) / weight.sum())
        values = torch.stack(values) if values else x[:0]
        reps = action.rep_indices
    assert torch.all(reps[1:] > reps[:-1])
    assert mmap.valid_mask[reps].all()
    assert torch.isfinite(values).all()
    assert out_map.host_protected_count == mmap.host_protected_count
    for p in torch.where(mmap.protected)[0]:
        j = torch.where(reps == p)[0]
        assert j.numel() == 1
        assert torch.equal(values[j[0]], x[p])
    if action.kind == "merge":
        for src in torch.where(action.src_to_dst >= 0)[0]:
            dst = reps[action.src_to_dst[src]]
            assert mmap.sample_id[src] == mmap.sample_id[dst]
            assert mmap.media_id[src] == mmap.media_id[dst]
            assert mmap.chunk_id[src] == mmap.chunk_id[dst]
    return out_map, values


def test_dpp_matches_naive_schur_complement_and_invalid_nan():
    torch.manual_seed(4)
    x = torch.randn(10, 5)
    valid = torch.arange(10) != 8
    x[8] = float("nan")
    quality = torch.linspace(0.5, 2, 10)
    quality[8] = float("nan")
    buckets = torch.arange(10) // 5
    protected = torch.arange(10) == 7
    f = F.normalize(torch.nan_to_num(x), dim=-1) * torch.nan_to_num(quality)[:, None]
    kernel = (f @ f.t()) * (buckets[:, None] == buckets[None, :]) + 1e-5 * torch.eye(10)
    chosen = [7]
    for _ in range(4):
        scores = []
        for i in range(10):
            if not valid[i] or i in chosen:
                scores.append(-float("inf"))
            else:
                cross = kernel[i, chosen]
                scores.append(float(kernel[i, i] - cross @ torch.linalg.solve(kernel[chosen][:, chosen], cross)))
        chosen.append(max(range(10), key=lambda i: scores[i]))
    actual = ops.dpp_select(x, 5, quality=quality, bucket_ids=buckets, valid_mask=valid, protected_mask=protected)
    assert actual.tolist() == sorted(chosen)
    assert ops.dpp_select(x, 0).numel() == 0
    assert torch.equal(ops.dpp_select(torch.eye(4), 8), torch.arange(4))


@pytest.mark.parametrize("batch", [1, 2])
def test_primitives_batch_bucket_isolation(batch):
    x = torch.eye(6).repeat(batch, 1, 1)
    selected = ops.dpp_select(x, 3 * batch)
    assert selected.dtype == torch.int64 and selected.numel() == 3 * batch
    valid = torch.ones(batch, 6, dtype=torch.bool)
    valid[:, -1] = False
    x[:, -1] = float("nan")
    plan = ops.cluster_merge(x, 3 * batch, valid_mask=valid, apply_merge=True)
    assert torch.isfinite(plan.merged_x).all()
    for i, dst in enumerate(plan.src_to_dst.tolist()):
        if dst >= 0:
            assert i // 6 == int(plan.rep_indices[dst]) // 6


def test_mad_exact_and_cold_threshold_reference():
    scores = torch.tensor([1., 2., 2., 3., 20., 50., float("nan")])
    valid = torch.arange(7) < 6
    protected = torch.arange(7) == 0
    expected = torch.tensor([0, 4, 5])
    assert torch.equal(ops.mad_adaptive_select(scores, k_fixed=3, valid_mask=valid, protected_mask=protected), expected)
    assert torch.equal(ops.mad_adaptive_select(scores, allow_sync=True, valid_mask=valid, protected_mask=protected), expected)
    assert ops.mad_adaptive_select(torch.ones(5), allow_sync=True).numel() == 1
    assert ops.mad_adaptive_select(scores, allow_sync=True, valid_mask=torch.zeros(7, dtype=torch.bool)).numel() == 0
    with pytest.raises(ValueError, match="k_fixed"):
        ops.mad_adaptive_select(scores)


def test_dpc_density_reference_mass_and_protection():
    torch.manual_seed(18)
    x = torch.randn(9, 4)
    buckets = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1])
    valid = torch.arange(9) != 8
    x[8] = float("nan")
    protected = torch.arange(9) == 0
    f = F.normalize(torch.nan_to_num(x), dim=-1)
    distance = (1 - f @ f.t()).clamp_min(0)
    rho = []
    for i in range(9):
        candidates = [j for j in range(9) if valid[j] and valid[i] and j != i and buckets[j] == buckets[i]]
        rho.append(torch.exp(-distance[i, candidates].sort().values[:2].mean()) if candidates else torch.tensor(1.))
    score = []
    for i in range(9):
        higher = [j for j in range(9) if valid[j] and buckets[i] == buckets[j] and (rho[j] > rho[i] or (rho[j] == rho[i] and j < i))]
        peers = [j for j in range(9) if valid[j] and buckets[i] == buckets[j]]
        delta = distance[i, higher].min() if higher else distance[i, peers].max() + 1e-6
        score.append(float(rho[i] * delta) if valid[i] else -float("inf"))
    score[0] = float("inf")
    centers = sorted(sorted(range(9), key=lambda i: -score[i])[:4])
    mass = torch.arange(1, 10).float()
    plan = ops.cluster_merge(x, 4, bucket_ids=buckets, valid_mask=valid, protected_mask=protected,
                              mass=mass, density_k=2, apply_merge=True)
    assert plan.rep_indices.tolist() == centers
    assert torch.equal(plan.merged_x[centers.index(0)], x[0])
    assert torch.isfinite(plan.merged_x).all()
    for j in range(4):
        ids = torch.where(plan.src_to_dst == j)[0]
        assert torch.allclose(plan.merged_x[j], (x[ids] * mass[ids, None]).sum(0) / mass[ids].sum())
        assert plan.merged_mass[j] == mass[ids].sum()


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("target", [1, 4, 7, 16])
def test_spatial_exact_budget_and_naive_weighted_reduction(batch, target):
    x = torch.arange(batch * 16 * 3).reshape(batch, 16, 3).float()
    mass = torch.arange(1, batch * 16 + 1).reshape(batch, 16).float()
    plan = ops.multiscale_pool_or_quadtree(x, (4, 4), target_tokens=target, mass=mass, apply_merge=True)
    assert plan.num_out == batch * target
    assert torch.all(plan.rep_indices[1:] > plan.rep_indices[:-1])
    for j in range(plan.num_out):
        ids = torch.where(plan.src_to_dst == j)[0]
        assert ids.numel() and (ids // 16 == j // target).all()
        expected = (x.reshape(-1, 3)[ids] * mass.reshape(-1)[ids, None]).sum(0) / mass.reshape(-1)[ids].sum()
        assert torch.allclose(plan.merged_x[j], expected)
    assert plan.merged_mass.sum() == mass.sum()


@pytest.mark.parametrize("key", sorted(CATALOG))
def test_catalog_bindings_hybrid_and_recipe_roundtrip(key):
    cls = CLASSES[key]
    instance = cls()
    for kind in ("qwen2_5_vl", "llava", "qwen3_5"):
        bindings = instance.bindings(_spec(kind))
        assert bindings
        for binding in bindings:
            if binding.signals and binding.site.startswith("llm."):
                layer = int(binding.site.split(".")[2])
                assert _spec(kind).layer_state_types[layer] == "token_kv_cache"
        omnispeed.bind(_spec(kind), [instance])
    # Directly verify real public catalog roundtrip (no monkeypatch backfill):
    dumped = json.loads(json.dumps(dump_recipe([instance])))
    restored = parse_recipe(dumped)[0]
    assert dump_recipe([restored]) == dumped
    assert PROVENANCE[key].kind == "clean_room" and PROVENANCE[key].domain_tags == ("image",)


def test_exact_catalog_and_strict_hybrid_site():
    expected = {"illava", "ficoco_v", "flowcut", "visionzip", "vispruner", "divprune", "dart", "cdpruner",
                "prumerge", "mmtok", "pact", "zoo_prune", "pyramid_drop", "sparsevlm", "vtw", "fitprune", "feather", "mustdrop", "q_cal"}
    assert set(CATALOG) == set(PROVENANCE) == expected
    with pytest.raises(ConfigValidationError, match="full attention"):
        dec.PyramidDropPruner(site="llm.layer.0.block", auto_snap_full_attn=False).bindings(_spec("qwen3_5"))
    with pytest.raises(ConfigValidationError, match="restore_site"):
        enc.FiCoCoVPruner(restore_site=None).bindings(_spec())


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("key", sorted(CATALOG))
def test_image_actions_padding_protected_and_bucket_lineage(key, batch):
    instance = CLASSES[key]()
    site = "llm.layer.2.block" if key in _DEC_KEYS else "projector"
    ctx, _ = _context(batch, site=site, compressor=instance)
    ratio = 0.0 if key == "vtw" else 0.5
    action = instance.compress(ctx, ratio=ratio)
    out_map, _ = _materialize(ctx, action)
    assert out_map.host_valid_count < ctx.modality_map.host_valid_count
    assert action.sample_counts is not None and len(action.sample_counts) == batch
    assert out_map.count(Modality.TEXT) == ctx.modality_map.count(Modality.TEXT)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("key", sorted(CATALOG))
def test_real_tiny_forward_and_remove(key, batch):
    torch.manual_seed(2)
    model = TinyLLM(TinyLLMConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2)).eval()
    kwargs = dict(token_scope="text", min_keep=2)
    if key not in _DEC_KEYS:
        kwargs["site"] = "llm.layer.1.block"
    if key == "mustdrop":
        kwargs["projector_site"] = None
    instance = CLASSES[key](**kwargs)
    ids = torch.arange(12).reshape(1, -1).expand(batch, -1)
    with torch.no_grad():
        original = model(ids, use_cache=False).logits
        rt = omnispeed.apply(model, [instance])
        try:
            compressed = model(ids, use_cache=False).logits
            assert compressed.shape[0] == batch and compressed.shape[1] < 12
            assert torch.isfinite(compressed).all()
        finally:
            rt.remove()
        assert torch.equal(model(ids, use_cache=False).logits, original)


def test_qcal_prior_and_calibration_schedule():
    qcal = dec.QCalPruner()
    qcal.bindings(_spec())
    ctx, state = _context(site="llm.layer.0.block", compressor=qcal)
    assert qcal.on_post_site(ctx) is None
    later = SiteContext(site="llm.layer.2.block", timing="post", phase="prefill", call_key=0,
        hidden=ctx.hidden, modality_map=ctx.modality_map, request_state=state, compressor_id=id(qcal))
    query = torch.arange(ctx.modality_map.num_tokens).float()
    state.signals[(0, later.site, AttnScoreQuery(query_mode="last_text_token", reduce_heads="mean"))] = query
    prior = torch.where(ctx.modality_map.valid_mask, enc.visual_scores(ctx), 0.0)
    expected = 0.5 * prior / prior.abs().max() + 0.5 * query / query.max()
    assert torch.allclose(qcal.score(later), expected)
    fit = dec.FitPrunePruner.from_layer_scores([0., 3., 1., 2.])
    fit.bindings(_spec())
    ratios = list(fit.schedule(_spec(), (0, 1, 2, 3)).values())
    assert ratios[1] > ratios[0] and abs(torch.tensor(ratios).prod() - fit.keep_ratio) < 1e-6
    fit.on_calibrate_start(None)
    with pytest.raises(ConfigValidationError):
        fit.on_calibrate_end(None)
    fit.on_calibrate_start(None)
    ctx, state_fit = _context(site="llm.layer.2.block", compressor=fit)
    cal_ctx = SiteContext(
        site=ctx.site, timing=ctx.timing, phase="calibrate", call_key=ctx.call_key,
        hidden=ctx.hidden, modality_map=ctx.modality_map, request_state=state_fit, compressor_id=id(fit),
    )
    assert fit.on_post_site(cal_ctx) is None
    fit.on_calibrate_end(None)
    assert fit.layer_scores[0][0] == 2 and fit.layer_scores[0][1] > 0


def test_packed_media_quotas_and_temporary_restore():
    instance = enc.FiCoCoVPruner()
    bindings = instance.bindings(_spec())
    assert bindings[0].declared_effects[0].is_temporary_merge
    ctx, _ = _context(site="projector", compressor=instance)
    restore = instance.on_pre_site(ctx)
    assert restore.kind == "restore" and restore.restore_from_site == bindings[0].site
    n = 16
    mmap = ModalityMap.for_text_only(batch_size=1, seq_len=n, device=torch.device("cpu"))
    mmap = replace(mmap, domain="projector", layout="packed_1d", seq_len=None,
        modality=torch.full((n,), int(Modality.VISION), dtype=torch.int8), media_id=torch.arange(n) // 8,
        host_modality_counts={Modality.VISION: n}, host_unprotected_modality_counts={Modality.VISION: n},
        host_sample_modality_counts=({Modality.VISION: n},), host_sample_unprotected_modality_counts=({Modality.VISION: n},),
        host_media_counts=(8, 8))
    state = RequestState(phase="prefill")
    ctx = SiteContext(site="projector", timing="post", phase="prefill", call_key=0,
        hidden=torch.randn(n, 8), modality_map=mmap, request_state=state, compressor_id=id(instance))
    action = instance.compress(ctx)
    assert action.media_counts == (4, 4) and action.sample_counts == (8,)
    _materialize(ctx, action)


@pytest.mark.parametrize("key", sorted(CATALOG))
def test_padded_multi_media_odd_buckets(key):
    instance = CLASSES[key]()
    site = "llm.layer.2.block" if key in _DEC_KEYS else "projector"
    ctx, state = _context(2, site=site, compressor=instance)
    mmap = ctx.modality_map
    # Per sample: one protected image token, then unprotected buckets 3+4.
    media = mmap.media_id.clone().reshape(2, 12)
    for b in range(2):
        media[b, 2:6], media[b, 6:10] = 2 * b, 2 * b + 1
    mmap = replace(mmap, media_id=media.reshape(-1), host_sample_bucket_counts=((3, 4), (3, 4)),
        host_media_counts=(4, 4, 4, 4), host_media_protected_counts=(1, 0, 1, 0))
    ctx = SiteContext(site=site, timing="post", phase="prefill", call_key=0, hidden=ctx.hidden,
        modality_map=mmap, request_state=state, compressor_id=id(instance))
    action = instance.compress(ctx, ratio=0.0 if key == "vtw" else 0.5)
    assert action.media_counts is not None and len(action.media_counts) == 4
    assert sum(action.media_counts) == sum(row[Modality.VISION] for row in action.sample_modality_counts)
    _materialize(ctx, action)


def test_spatial_empty_cell_nan_and_fine_singletons():
    x = torch.arange(48).reshape(16, 3).float()
    valid = torch.ones(16, dtype=torch.bool)
    valid[torch.tensor([0, 1, 4, 5])] = False
    x[~valid] = float("nan")
    plan = ops.multiscale_pool_or_quadtree(x, (4, 4), target_tokens=7, valid_mask=valid, apply_merge=True)
    assert torch.isfinite(plan.merged_x).all() and valid[plan.rep_indices].all()
    assert (plan.src_to_dst[~valid] == -1).all()
    assert plan.merged_mass.sum() == 12
    assert int((plan.merged_mass == 1).sum()) >= 4


def test_query_capture_sample_isolation_and_coverage_reference():
    method = proj.CDPruner()
    ctx, state = _context(2, compressor=method)
    embeddings = torch.eye(8)[None].expand(2, -1, -1)
    request = RequestContext(phase="prefill", request_state=state,
        raw_inputs={"input_ids": torch.arange(8).expand(2, -1), "image_token_id": 0},
        embed_tokens_fn=lambda ids: embeddings)
    method.on_request_start(request)
    assert torch.allclose(ctx.state["query_embeddings"][0, 0], embeddings[0, 1:].mean(0))
    before = method.score(ctx)[:12]
    changed = ctx.hidden.clone()
    changed[1] = changed[1] * 100
    changed_ctx = SiteContext(site=ctx.site, timing="post", phase="prefill", call_key=0, hidden=changed,
        modality_map=ctx.modality_map, request_state=state, compressor_id=id(method))
    assert torch.equal(method.score(changed_ctx)[:12], before)
    torch.manual_seed(21)
    x, scores = torch.randn(7, 5), torch.rand(7, 2)
    buckets = (torch.arange(7) // 4)[:, None]
    f = F.normalize(x, dim=-1)
    similarity = (f @ f.t()).masked_fill(buckets != buckets.t(), 0.0)
    coverage, chosen = torch.zeros(7), []
    for _ in range(3):
        gains = torch.relu(similarity - coverage) @ (scores[:, 0] / scores[:, 0].max()) + 0.7 * scores[:, 1]
        gains[chosen] = -torch.inf
        best = int(gains.argmax())
        chosen.append(best)
        coverage = torch.maximum(coverage, similarity[best])
    assert proj.MMTokPruner(lam=0.7).pick(x, 3, scores, buckets).tolist() == sorted(chosen)


def test_qcal_aligns_prior_through_layout_select():
    method = dec.QCalPruner(alpha=0)
    method.bindings(_spec())
    ctx, state = _context(site="llm.layer.0.block", compressor=method)
    method.on_post_site(ctx)
    keep = torch.tensor([2, 4, 6, 10, 11])
    mmap, delta = ctx.modality_map.apply_select(keep, sample_counts=(5,))
    state.layout_graph.add_edge(delta, mmap)
    later = SiteContext(site="llm.layer.2.block", timing="post", phase="prefill", call_key=0,
        hidden=ctx.hidden.reshape(-1, 8)[keep][None], modality_map=mmap, request_state=state, compressor_id=id(method))
    state.signals[(0, later.site, AttnScoreQuery(query_mode="last_text_token", reduce_heads="mean"))] = torch.ones(5)
    expected = enc.visual_scores(ctx)[keep]
    assert torch.allclose(method.score(later), expected / expected.max())


def test_fixed_primitives_never_use_scalar_extraction(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("fixed-budget path performed scalar extraction")
    x, score = torch.randn(8, 4), torch.arange(8).float()
    for name in ("item", "tolist", "cpu", "numpy", "nonzero", "masked_select"):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    ops.dpp_select(x, 4)
    ops.mad_adaptive_select(score, k_fixed=4)
    ops.cluster_merge(x, 4)
    ops.multiscale_pool_or_quadtree(x, (2, 4), target_tokens=4)
    ops.sads_select(x, 4, score)


@pytest.mark.parametrize("kind", ["qwen2_5_vl", "llava", "qwen3_5"])
def test_optional_encoder_and_mustdrop_stages_bind(kind):
    spec = _spec(kind)
    illava = enc.ILLaVAPruner(llm_layer=3)
    mustdrop = dec.MustDropPruner(vision_site="vision.layer[0].block")
    for method in (illava, mustdrop):
        assert len(method.bindings(spec)) >= 3
        omnispeed.bind(spec, [method])


def test_method_aliases_resolve_and_preflight(tmp_path):
    from omnispeed.cli._preflight import run_stdlib_preflight
    from omnispeed.compressors._catalog import get_method_provenance, resolve_method_name
    from omnispeed.recipe import get_method_class

    assert resolve_method_name("pdrop") == "pyramid_drop"
    assert resolve_method_name("zoo-prune") == "zoo_prune"
    assert resolve_method_name("zooprune") == "zoo_prune"
    assert get_method_class("pdrop") is dec.PyramidDropPruner
    assert get_method_class("zoo-prune") is proj.ZOOPrunePruner
    assert get_method_provenance("pdrop") == get_method_provenance("pyramid_drop")
    assert get_method_provenance("zoo-prune") == get_method_provenance("zoo_prune")
    # Aliases do not duplicate canonical catalog entries in list_methods().
    listed = set(omnispeed.list_methods())
    assert {"pyramid_drop", "zoo_prune"}.issubset(listed)
    assert "pdrop" not in listed and "zoo-prune" not in listed

    parsed = parse_recipe([{"method": "pdrop", "keep_ratio": 0.4}, {"method": "zoo-prune", "keep_ratio": 0.25}])
    assert isinstance(parsed[0], dec.PyramidDropPruner) and parsed[0].keep_ratio == 0.4
    assert isinstance(parsed[1], proj.ZOOPrunePruner) and parsed[1].keep_ratio == 0.25
    dumped = dump_recipe(parsed)
    assert [entry["method"] for entry in dumped] == ["pyramid_drop", "zoo_prune"]

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2_5_vl"}), encoding="utf-8")
    recipe_file = tmp_path / "recipe.json"
    recipe_file.write_text(
        json.dumps([{"method": "pdrop", "keep_ratio": 0.5}, {"method": "zoo-prune", "keep_ratio": 0.5}]),
        encoding="utf-8",
    )
    run_stdlib_preflight(model_path=model_dir, recipe_path=recipe_file)


def test_sads_select_matches_naive_reference_and_bucket_isolation():
    torch.manual_seed(7)
    x = torch.randn(10, 6)
    sens = torch.tensor([0.2, 1.5, 0.4, 2.0, 0.9, 1.1, 0.3, 1.8, float("nan"), 0.7])
    valid = torch.arange(10) != 8
    x[8] = float("nan")
    # Single-bucket exact reference against official ZOO-Prune SADS formula:
    x_v, s_v = x[valid], sens[valid]
    f = F.normalize(x_v.float(), dim=-1, eps=1e-8)
    norm_s = (s_v - s_v.min()) / (s_v.max() - s_v.min() + 1e-8)
    chosen = [int(norm_s.argmax())]
    max_sim = f @ f[chosen[0]]
    for _ in range(1, 4):
        sc = norm_s * (1.0 - max_sim)
        for idx in chosen:
            sc[idx] = -float("inf")
        best = int(sc.argmax())
        chosen.append(best)
        max_sim = torch.maximum(max_sim, f @ f[best])
    valid_ids = torch.where(valid)[0]
    expected = valid_ids[torch.tensor(sorted(chosen))]
    actual = ops.sads_select(x, 4, sens, valid_mask=valid)
    assert torch.equal(actual, expected)

    # Protected tokens are kept first and condition diversity; buckets stay isolated.
    buckets = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    protected = torch.arange(10) == 2
    out = ops.sads_select(x, 4, sens, bucket_ids=buckets, valid_mask=valid, protected_mask=protected)
    assert out.numel() == 4 and 2 in out.tolist() and 8 not in out.tolist()


@pytest.mark.parametrize("layout", ["qwen25", "qwen3"])
@pytest.mark.parametrize("proxy_mode", ["low_rank", "full"])
def test_zoo_prune_projector_proxy_reference_and_lifecycle(layout, proxy_mode):
    from torch import nn
    from omnispeed.core._prepare import PrepareContext, PreparedState
    from omnispeed.core.types import PROJ_IN

    torch.manual_seed(11)
    if layout == "qwen25":
        class _Merger(nn.Module):
            def __init__(self):
                super().__init__()
                self.ln_q = nn.LayerNorm(4)
                self.mlp = nn.Sequential(nn.Linear(16, 12), nn.GELU(), nn.Linear(12, 8))
        merger = _Merger().eval()
        raw_layers = tuple(merger.mlp.children())
        pre_norm = merger.ln_q
    else:
        class _Merger3(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(16)
                self.linear_fc1 = nn.Linear(16, 12)
                self.act_fn = nn.GELU()
                self.linear_fc2 = nn.Linear(12, 8)
        merger = _Merger3().eval()
        raw_layers = (merger.linear_fc1, merger.act_fn, merger.linear_fc2)
        pre_norm = merger.norm

    class _StubRuntime:
        def locate_site_module(self, site, role="site"):
            assert site == "projector"
            return merger

    spec = _spec("qwen2_5_vl" if layout == "qwen25" else "qwen3_5")
    pruner = proj.ZOOPrunePruner(
        site="projector", keep_ratio=0.5, num_directions=8, step_size=0.02,
        projector_proxy=proxy_mode, low_rank_rank=6, direction_batch_size=3, seed=5,
    )
    bindings = pruner.bindings(spec)
    assert len(bindings) == 1 and PROJ_IN in bindings[0].signals

    before_keys = set(merger.state_dict().keys())
    pctx = PrepareContext(spec=spec, prepared_state=PreparedState(), _runtime=_StubRuntime())
    pruner.on_prepare(pctx)
    assert set(merger.state_dict().keys()) == before_keys

    ctx, state = _context(1, site="projector", compressor=pruner)
    proj_in = torch.randn(ctx.modality_map.num_tokens, 16)
    proj_in[~ctx.modality_map.valid_mask] = float("nan")
    state.signals[(0, "projector", PROJ_IN)] = proj_in

    scores = pruner.score(ctx)
    assert scores.shape == (ctx.modality_map.num_tokens,) and torch.isfinite(scores).all()
    assert scores[~ctx.modality_map.valid_mask].eq(0.0).all()
    assert scores[ctx.modality_map.valid_mask].gt(0.0).all()

    if proxy_mode == "full":
        clean_in = torch.where(ctx.modality_map.valid_mask[:, None], proj_in, 0.0)
        h_in = pre_norm(clean_in.reshape(-1, 4)).reshape_as(clean_in) if layout == "qwen25" else pre_norm(clean_in)
        gen = torch.Generator().manual_seed(5)
        dirs = F.normalize(torch.randn(8, 16, generator=gen), dim=-1, eps=1e-12)
        ref = torch.zeros(ctx.modality_map.num_tokens)
        for d in dirs:
            p, m = h_in + 0.02 * d, h_in - 0.02 * d
            for layer in raw_layers:
                p, m = layer(p), layer(m)
            ref += (p - m).norm(dim=-1) / 0.04
        ref = torch.where(ctx.modality_map.valid_mask, ref / 8.0, 0.0)
        assert torch.allclose(scores, ref, atol=1e-5, rtol=1e-5)

    action = pruner.on_post_site(ctx)
    out_map, _ = _materialize(ctx, action)
    assert out_map.host_valid_count < ctx.modality_map.host_valid_count

    pruner.on_teardown(pctx)
    assert not pruner._site_projectors and not pruner._proxy_cache and not pruner._dir_cache

    with pytest.raises(ConfigValidationError):
        proj.ZOOPrunePruner(num_directions=0)
    with pytest.raises(ConfigValidationError):
        proj.ZOOPrunePruner(projector_proxy="invalid")
