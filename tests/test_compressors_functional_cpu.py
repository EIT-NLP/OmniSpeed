# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU moat: numerical references, fixed-size budgets, and runtime lineage bridges."""

from dataclasses import replace
import math

import pytest
import torch
from torch.nn import functional as F

from omnispeed.compressors import BifocalPruner, ShortVSkip, SnapKVPruner
from omnispeed.compressors.functional import budget, merging, routing, scoring, selection, MergePlan
from omnispeed.core.compressor import allocate_modality_budget
from omnispeed.core.layout import LayoutDelta, ModalityMap
from omnispeed.core.state import RequestState, SiteContext
from omnispeed.core.types import ConfigValidationError, PlanConflictError


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("reduce", ["mean", "sum", "max"])
def test_attention_masked_reductions(batch, reduce):
    a = torch.arange(batch * 2 * 3 * 4).reshape(batch, 2, 3, 4).float()
    qm = torch.tensor([[True, False, True]]).expand(batch, -1)
    km = torch.tensor([[True, True, False, True]]).expand(batch, -1)
    hw = torch.tensor([1.0, 3.0])
    expected = []
    for b in range(batch):
        rows = torch.stack([a[b, h, q] * hw[h] for h in range(2) for q in (0, 2)])
        expected.append(rows.max(0).values if reduce == "max" else rows.sum(0) / (8 if reduce == "mean" else 1))
    out = scoring.attn_importance(a, query_mask=qm, key_mask=km, head_weights=hw, reduce=reduce)
    assert torch.equal(out, torch.stack(expected).masked_fill(~km, -torch.inf))
    assert not scoring.attn_importance(a, query_mask=torch.zeros_like(qm), reduce=reduce).any()
    assert not scoring.attn_importance(a, head_weights=torch.zeros(2), reduce=reduce).any()
    aggregated = a[:, 0, 0]
    assert torch.equal(scoring.attn_importance(aggregated), aggregated)
    assert torch.equal(scoring.attn_importance(aggregated[0]), aggregated[0])
    assert torch.equal(scoring.attn_importance(a[:, 0], query_mask=qm), a[:, 0, (0, 2)].mean(1))
    assert torch.equal(scoring.attn_importance(a[0, :, 0], head_weights=hw), (a[0, :, 0] * hw[:, None]).sum(0) / 4)


@pytest.mark.parametrize("batch", [1, 2])
def test_feature_salience_and_bucket_means(batch):
    x = torch.arange(batch * 4 * 3).reshape(batch, 4, 3).float() - 3
    buckets = torch.tensor([0, 1, 0, 1]).expand(batch, -1)
    valid = torch.tensor([True, True, True, False]).expand(batch, -1)
    for mode, ref in (("l1", x.abs().sum(-1)), ("l2", x.norm(dim=-1))):
        assert torch.equal(scoring.feature_salience(x, mode=mode, valid_mask=valid), ref.masked_fill(~valid, -torch.inf))
    expected = torch.full((batch, 4), -torch.inf)
    for b in range(batch):
        for group in (0, 1):
            ids = [i for i in range(4) if valid[b, i] and buckets[b, i] == group]
            mean = x[b, ids].mean(0)
            for i in ids:
                expected[b, i] = (x[b, i] - mean).norm()
    assert torch.allclose(scoring.feature_salience(x, mode="mean_dev", bucket_ids=buckets, valid_mask=valid), expected)
    for norm in ("abs", "softmax"):
        p = x.softmax(-1) if norm == "softmax" else x.abs() / x.abs().sum(-1, keepdim=True)
        expected = -(p * p.clamp_min(1e-12).log()).sum(-1)
        assert torch.allclose(scoring.feature_salience(x, mode="entropy", entropy_norm=norm), expected)
    assert torch.allclose(scoring.feature_salience(x, mode="cls_sim", ref=x[:, 0]), F.cosine_similarity(x, x[:, :1], dim=-1))
    assert torch.equal(scoring.feature_salience(torch.zeros(2, 3), mode="entropy"), torch.zeros(2))


@pytest.mark.parametrize("mode", ["adjacent", "prev_frame", "global_max", "global_mean"])
def test_redundancy_matches_naive_bucket_reference(mode):
    torch.manual_seed(14)
    x = torch.randn(12, 5)
    # Repeated noncontiguous keys, four independent boundary coordinates.
    keys = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 1]])
    buckets = keys[torch.tensor([0, 0, 1, 0, 1, 1, 2, 2, 3, 2, 3, 3])]
    frames = torch.tensor([0, 1, 0, 2, 1, 2, 0, 1, 0, 2, 1, 2])
    valid = torch.arange(12) != 7
    f = F.normalize(x, dim=-1)
    expected = []
    for i in range(12):
        neighbors = [j for j in range(12) if i != j and valid[i] and valid[j]
                     and torch.equal(buckets[i], buckets[j]) and abs(i-j) <= 8
                     and (mode != "adjacent" or abs(i-j) == 1)
                     and (mode != "prev_frame" or frames[j] == frames[i]-1)]
        sim = f[i] @ f[neighbors].t()
        expected.append(-1.0 if not neighbors else float(sim.mean() if mode == "global_mean" else sim.max()))
    actual = scoring.cosine_redundancy(x, mode=mode, bucket_ids=buckets, frame_ids=frames, valid_mask=valid, window=8, chunk_size=3)
    assert torch.allclose(actual, torch.tensor(expected), atol=1e-6)
    assert torch.equal(scoring.cosine_redundancy(x, valid_mask=torch.zeros(12, dtype=torch.bool)), torch.full((12,), -1.0))


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("descending", [False, True])
def test_topk_protection_and_batch_slots(batch, descending):
    scores = torch.tensor([[9.0, 3, 7, 1, 8]]).expand(batch, -1)
    valid = torch.tensor([[True, True, True, True, False]]).expand(batch, -1)
    protected = torch.tensor([[True, False, False, False, False]]).expand(batch, -1)
    out = selection.topk_preserve_order(scores, 2, valid_mask=valid, protected_mask=protected, descending=descending)
    assert out.tolist() == ([[0, 2]] if descending else [[0, 3]]) * batch
    flat = selection.batch_indices_to_flat(out, 5)
    assert flat.tolist() == [5*b+i for b in range(batch) for i in out[b].tolist()]
    assert selection.topk_preserve_order(scores, 0).shape == (batch, 0)
    assert torch.equal(selection.topk_preserve_order(scores, 99), torch.arange(5).expand(batch, -1))
    assert selection.topk_preserve_order(scores[0], 0).dtype == torch.int64


def test_maxmin_protected_initialization_and_coverage_reference():
    x = torch.tensor([[1.0, 0], [0.999, 0.001], [0.0, 1], [-1.0, 0], [0.0, -1]])
    protected = torch.tensor([True, False, False, False, False])
    assert selection.maxmin_diversity_select(x, 2, protected_mask=protected).tolist() == [0, 3]
    assert selection.maxmin_diversity_select(x, 1).tolist() == [0]
    assert selection.maxmin_diversity_select(x, 0).numel() == 0
    assert selection.maxmin_diversity_select(x, 2, protected_mask=protected, bucket_ids=torch.tensor([0, 0, 1, 0, 0])).tolist() == [0, 2]
    torch.manual_seed(8)
    x = torch.randn(9, 5)
    sal, query = torch.rand(9), torch.rand(9)
    seeds = torch.tensor([0, 2])
    blocked = torch.tensor([True, False, True, False, False, False, False, False, True])
    valid = torch.tensor([True, True, True, True, True, False, True, True, True])
    c = F.normalize(x, dim=-1) @ F.normalize(x, dim=-1).t()
    weights = sal.masked_fill(~valid, 0)
    weights = weights / weights.max()
    chosen = []
    coverage = c[seeds].max(0).values.clamp_min(0)
    for _ in range(3):
        gains = [float(((c[i]-coverage).relu()*weights).sum() + 0.4*query[i]) if valid[i] and not blocked[i] and i not in chosen else -math.inf for i in range(9)]
        pick = max(range(9), key=lambda i: gains[i])
        chosen.append(pick)
        coverage = torch.maximum(coverage, c[pick])
    got = selection.submodular_coverage_select(x, 3, seeds=seeds, blocked_mask=blocked, salience=sal, query_scores=query, lam=0.4, valid_mask=valid)
    assert got.tolist() == chosen
    assert selection.submodular_coverage_select(x, 0).numel() == 0


def test_segment_budget_conservation_capacity_floors_and_selection():
    torch.manual_seed(19)
    for _ in range(30):
        capacities = torch.randint(0, 12, (7,))
        floors = capacities // 3
        total = int(floors.sum()) + int((capacities-floors).sum()) // 2
        scores = torch.randn(7) * 50
        alloc = budget.allocate_segment_budget(total, scores, seg_capacities=capacities, seg_floors=floors)
        assert alloc.dtype == torch.int64 and int(alloc.sum()) == total
        assert torch.all(alloc >= floors) and torch.all(alloc <= capacities)
        ids = torch.repeat_interleave(torch.arange(7), capacities)
        token_scores = torch.rand(ids.numel())
        protected = torch.zeros(ids.numel(), dtype=torch.bool)
        for s in range(7):
            protected[(ids == s).nonzero().flatten()[:int(floors[s])]] = True
        # Invalid/out-of-range IDs must never steal valid budgets.
        ids = torch.cat((ids, torch.tensor([-1, 99])))
        token_scores = torch.cat((token_scores, torch.tensor([100.0, 200.0])))
        protected = torch.cat((protected, torch.tensor([False, False])))
        selected = selection.segmentwise_select_by_ids(token_scores, ids, alloc, total, protected_mask=protected)
        expected = []
        for s in range(7):
            pool = [i for i in range(ids.numel()) if ids[i] == s]
            expected.extend(sorted(pool, key=lambda i: (not bool(protected[i]), -float(token_scores[i]), i))[:int(alloc[s])])
        assert selected.tolist() == sorted(expected)
    assert budget.allocate_segment_budget(2, torch.zeros(3), seg_capacities=torch.ones(3, dtype=torch.int64)).tolist() == [1, 1, 0]
    assert selection.segmentwise_select_by_ids(torch.empty(0), torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64), 0).numel() == 0
    assert budget.allocate_segment_budget(0, torch.zeros(2), seg_capacities=torch.zeros(2, dtype=torch.int64)).sum() == 0


def _packed_map(n, mass=None):
    mmap = ModalityMap.for_text_only(domain="projector", version=0, batch_size=1, seq_len=n, device=torch.device("cpu"))
    return replace(mmap, layout="packed_1d", seq_len=None, mass=torch.arange(1, n+1).float() if mass is None else mass)


@pytest.mark.parametrize("mode", ["nearest_cosine", "top1_mean", "softmax_attn"])
def test_merge_plan_mass_lineage_and_naive_values(mode):
    torch.manual_seed(20)
    x = torch.randn(8, 3, requires_grad=True)
    mmap = _packed_map(8)
    keep = torch.tensor([6, 0, 4, 2])
    buckets = torch.tensor([[i//4, 0, 0, 1] for i in range(8)])
    plan = merging.anchor_recycle_merge(x, keep, bucket_ids=buckets, mode=mode, mass=mmap.mass, keep_weight=2.0, apply_merge=True)
    assert isinstance(plan, MergePlan) and plan.rep_indices.tolist() == [0, 2, 4, 6]
    action = plan.to_token_prune(media_counts=(4,), chunk_counts=(4,))
    assert action.custom_values is None and action.media_counts == (4,) and action.chunk_counts == (4,)
    common = dict(num_out=4, position_policy="anchor", rep_indices=plan.rep_indices)
    if plan.kind == "merge":
        new, delta, _ = mmap.apply_merge(action.src_to_dst, action.weights, **common)
        reference = LayoutDelta.from_old_to_new(src_domain="projector", src_version=0, dst_domain="projector", dst_version=1, num_in=8, num_out=4, old_to_new=action.src_to_dst)
        assert torch.equal(delta.old_to_new, reference.old_to_new)
        rows, cols = plan.src_to_dst, torch.arange(8)
    else:
        new, delta, _ = mmap.apply_mix(action.row_idx, action.col_idx, action.weights, **common)
        rows, cols = plan.row_idx, plan.col_idx
        # Mass changes never alter mix coefficients (no mass-squared bug).
        unweighted = merging.anchor_recycle_merge(x, keep, bucket_ids=buckets, mode=mode, keep_weight=2.0)
        assert torch.equal(plan.weights, unweighted.weights)
    assert torch.allclose(new.mass, plan.merged_mass)
    expected = []
    for r in range(4):
        edges = [e for e in range(rows.numel()) if rows[e] == r and cols[e] >= 0]
        assert all(torch.equal(buckets[cols[e]], buckets[plan.rep_indices[r]]) for e in edges)
        expected.append(sum(x[cols[e]] * plan.weights[e] for e in edges) / sum(plan.weights[e] for e in edges))
    assert torch.allclose(plan.merged_x, torch.stack(expected), atol=1e-6)
    assert torch.equal(delta.old_to_new[plan.rep_indices], torch.arange(4))
    plan.merged_x.sum().backward()
    assert torch.isfinite(x.grad).all()
    deferred = merging.anchor_recycle_merge(x.detach(), keep, mode=mode)
    assert deferred.merged_x is None and deferred.merged_mass is None


@pytest.mark.parametrize("batch", [1, 2])
def test_bipartite_four_axis_isolation_padding_and_protection(batch):
    torch.manual_seed(21)
    n = batch * 12
    x = torch.randn(n, 4)
    buckets = torch.tensor([[i//12, i//6 % 2, i//3 % 2, i//3 % 2] for i in range(n)])
    valid = torch.arange(n) % 12 != 11
    protected = torch.arange(n) % 12 == 0
    plan = merging.bipartite_soft_match_merge(x, batch*3, bucket_ids=buckets, valid_mask=valid, protected_mask=protected)
    assert bool(plan.can_merge) and plan.num_out == n-batch*3 and plan.merged_x is None
    for i in range(n):
        dst = int(plan.src_to_dst[i])
        if valid[i]:
            assert torch.equal(buckets[i], buckets[plan.rep_indices[dst]])
            if protected[i]:
                assert plan.rep_indices[dst] == i
        else:
            assert dst == -1
    impossible = merging.bipartite_soft_match_merge(x, 1, bucket_ids=torch.arange(n))
    assert not bool(impossible.can_merge)
    identity = merging.bipartite_soft_match_merge(x, 0, apply_merge=True)
    assert torch.equal(identity.merged_x, x)
    blocked = merging.bipartite_soft_match_merge(x, 1, valid_mask=torch.zeros(n, dtype=torch.bool))
    assert not bool(blocked.can_merge)
    # A window of one only admits neighboring original slots.
    local = merging.bipartite_soft_match_merge(x, 2, window=1)
    assert torch.all((local.rep_indices[local.src_to_dst] - torch.arange(n)).abs() <= 1)


def test_host_schedules_hybrid_resolution_and_skip_factory():
    from omnispeed.backbones.qwen35 import build_spec as build_qwen35_spec
    import omnispeed
    from omnispeed.recipe import dump_recipe, parse_recipe

    assert budget.allocate_modality_budget is allocate_modality_budget
    for shape in ("linear", "concave", "pyramid", "step"):
        absolute = budget.stage_layer_schedule(8, (1, 3, 7), shape=shape)
        relative = budget.stage_layer_schedule(8, (1, 3, 7), shape=shape, relative_to="current")
        assert absolute[7] == pytest.approx(0.25)
        assert math.prod(relative.values()) == pytest.approx(0.25)
    assert budget.stage_layer_schedule(4, (1, 3), (0.5, 0.25), relative_to="current") == {1: 0.5, 3: 0.5}
    spec = build_qwen35_spec({"model_type": "qwen3_5", "text_config": {
        "num_hidden_layers": 4, "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2,
        "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8,
        "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4},
        "vision_config": {"depth": 2, "hidden_size": 32, "num_heads": 4, "spatial_merge_size": 2}})
    assert budget.resolve_eligible_layers(spec, "all_full_attn")[0] == (1, 3)
    assert budget.resolve_eligible_layers(spec, "first_full_attn", after_layer=2)[0] == (3,)
    assert budget.resolve_eligible_layers(spec, "all")[0] == (0, 1, 2, 3)
    with pytest.raises(ConfigValidationError):
        budget.resolve_eligible_layers(spec, (0,), require_full_attn=True)
    assert budget.resolve_eligible_layers(spec, (0,), require_full_attn=True, auto_snap=True)[0] == (1,)
    with pytest.raises(PlanConflictError):
        omnispeed.bind(spec, [SnapKVPruner(site="llm.layer.0.attn")])
    assert tuple(b.site for b in SnapKVPruner().bindings(spec)) == ("llm.layer.1.attn", "llm.layer.3.attn")
    assert routing.calibrate_op_skip_plan({0: 0.0, 1: 0.2, 2: 0.1}, target_skip_count=1) == {2: ("block",)}
    assert routing.calibrate_op_skip_plan({(1, "attn"): 0.2, (1, "ffn"): 0.1, (2, "ffn"): 0.8}, threshold=0.2) == {1: ("attn", "ffn")}
    skip = ShortVSkip.from_layer_importance({0: 0.0, 1: 0.2, 2: 0.1}, target_skip_count=1, target="ffn")
    assert skip.replaced_layers == (2,) and skip.kv_mode is None
    loaded = parse_recipe(dump_recipe([skip]))[0]
    assert loaded.replaced_layers == skip.replaced_layers and loaded.knobs() == skip.knobs()


@pytest.mark.parametrize("domain", ["projector", "projector_video", "projector_audio"])
def test_bifocal_projector_video_regression(domain):
    torch.manual_seed(25)
    pruner = BifocalPruner(metric="norm", no_query=True, block=2, s1_frac=0.5)
    mmap = replace(_packed_map(16), domain=domain)
    ctx = SiteContext(site=domain, timing="post", phase="prefill", call_key=domain,
                      hidden=torch.randn(16, 8), modality_map=mmap,
                      request_state=RequestState(phase="prefill"), compressor_id=id(pruner))
    act = pruner.on_post_site(ctx)
    if domain == "projector_audio":
        assert act is None
    else:
        assert act is not None and act.kind == "merge" and act.num_out == 8


def test_functional_edge_case_invariants():
    from omnispeed.core.types import VIT_ATTN_MASS

    # allocate_segment_budget capacity ceiling + remainder redistribution + large int64 precision:
    caps = torch.tensor([1, 100, 100, 100, 100, 100, 100, 100, 100, 100])
    sc = torch.tensor([1000.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alloc = budget.allocate_segment_budget(10, sc, seg_capacities=caps)
    assert alloc.tolist() == [1, 9, 0, 0, 0, 0, 0, 0, 0, 0]
    big_caps = torch.tensor([16_777_220, 10], dtype=torch.int64)
    big_alloc = budget.allocate_segment_budget(16_777_219, torch.tensor([1e9, 0.0]), seg_capacities=big_caps)
    assert int(big_alloc.sum()) == 16_777_219 and big_alloc.tolist() == [16_777_219, 0]

    # bipartite_soft_match_merge never crashes or emits OOB src_to_dst when r > n//2 or can_merge is False:
    x6 = torch.randn(6, 4)
    p_imp = merging.bipartite_soft_match_merge(x6, 2, bucket_ids=torch.arange(6))
    assert not bool(p_imp.can_merge) and int(p_imp.src_to_dst.max()) < p_imp.num_out
    p_hi = merging.bipartite_soft_match_merge(x6, 4)
    assert not bool(p_hi.can_merge) and p_hi.num_out == 2 and int(p_hi.src_to_dst.max()) < 2
    p_half = merging.bipartite_soft_match_merge(x6, 3)
    assert bool(p_half.can_merge) and p_half.num_out == 3 and int(p_half.src_to_dst.max()) < 3
    p_v = merging.bipartite_soft_match_merge(x6, 1, valid_mask=torch.tensor([True, True, True, False, False, False]), host_valid_count=3)
    assert bool(p_v.can_merge) and p_v.num_out == 2 and int(p_v.src_to_dst.max()) < 2

    # segmentwise_select_by_ids & topk_preserve_order handle +inf / NaN vs protected_mask:
    s_inf = torch.tensor([float("inf"), 0.0])
    prot = torch.tensor([False, True])
    assert selection.segmentwise_select_by_ids(s_inf, torch.tensor([0, 0]), torch.tensor([1]), 1, protected_mask=prot).tolist() == [1]
    assert selection.topk_preserve_order(s_inf, 1, protected_mask=prot).tolist() == [1]

    # NaN in invalid slots never pollutes valid scores/selections:
    x_nan = torch.tensor([[1.0, 0.0], [0.0, 1.0], [float("nan"), float("nan")]])
    val3 = torch.tensor([True, True, False])
    assert torch.isfinite(scoring.feature_salience(x_nan, mode="l2", valid_mask=val3)[:2]).all()
    assert torch.isfinite(scoring.cosine_redundancy(x_nan, mode="adjacent", valid_mask=val3)[:2]).all()
    assert selection.maxmin_diversity_select(x_nan, 2, valid_mask=val3).tolist() == [0, 1]
    assert selection.submodular_coverage_select(x_nan, 2, valid_mask=val3).tolist() == [0, 1]

    # anchor_recycle_merge distinct top1_mean vs nearest_cosine + top_m + k==0 kind:
    x4 = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    mass4 = torch.tensor([10.0, 1.0, 10.0, 1.0])
    p_nc = merging.anchor_recycle_merge(x4, torch.tensor([0, 2]), mode="nearest_cosine", mass=mass4, apply_merge=True)
    p_tm = merging.anchor_recycle_merge(x4, torch.tensor([0, 2]), mode="top1_mean", mass=mass4, apply_merge=True)
    assert not torch.allclose(p_nc.merged_x, p_tm.merged_x)
    p_sm = merging.anchor_recycle_merge(x4, torch.tensor([0, 2]), mode="softmax_attn", top_m=1, apply_merge=True)
    assert p_sm.kind == "mix" and p_sm.row_idx.numel() == 6 and int((p_sm.row_idx >= 0).sum()) == 4
    p_k0 = merging.anchor_recycle_merge(x4, torch.empty(0, dtype=torch.int64), mode="softmax_attn")
    assert p_k0.kind == "mix" and p_k0.num_out == 0

    # attn_importance signed weights + empty Q/H:
    a_signed = torch.tensor([[[[2.0, 4.0]], [[1.0, 1.0]]]])
    out_sum = scoring.attn_importance(a_signed, head_weights=torch.tensor([1.0, -1.0]), reduce="sum")
    assert torch.allclose(out_sum, torch.tensor([[1.0, 3.0]]))
    assert scoring.attn_importance(torch.empty(1, 2, 0, 4)).shape == (1, 4)

    # calibrate_op_skip_plan rejects bool & duplicate semantic keys:
    with pytest.raises(ValueError):
        routing.calibrate_op_skip_plan({1: 0.1, (1, "block"): 0.2}, target_skip_count=1)
    with pytest.raises(ValueError):
        routing.calibrate_op_skip_plan({1: True}, target_skip_count=1)
    with pytest.raises(ValueError):
        routing.calibrate_op_skip_plan({1: 0.1}, target_skip_count=True)

    # BifocalPruner metric="vit_attn" on vision_video -> projector_video + image/video isolation:
    pruner = BifocalPruner(metric="vit_attn", no_query=True, block=2, s1_frac=0.5)
    req = RequestState(phase="prefill")
    v_img_map = replace(_packed_map(16), domain="vision_image", version=1)
    v_vid_map = replace(_packed_map(16), domain="vision_video", version=1)
    p_vid_map = replace(_packed_map(16), domain="projector_video", version=1)
    delta_vid = LayoutDelta.from_old_to_new(
        src_domain="vision_video", src_version=1, dst_domain="projector_video", dst_version=1,
        num_in=16, num_out=16, old_to_new=torch.arange(16, dtype=torch.int64),
    )
    req.layout_graph.register_map(v_vid_map)
    req.layout_graph.add_edge(delta_vid, p_vid_map)
    req.signals[("vision_img", "vision.layer.1.block", VIT_ATTN_MASS)] = torch.ones(16)
    req.signals[("vision_vid", "vision.layer.1.block", VIT_ATTN_MASS)] = torch.linspace(0.1, 2.0, 16)
    ctx_vimg = SiteContext(
        site="vision.layer.1.block", timing="post", phase="prefill", call_key="vision_img",
        hidden=torch.randn(16, 8), modality_map=v_img_map, request_state=req, compressor_id=id(pruner),
    )
    ctx_vvid = SiteContext(
        site="vision.layer.1.block", timing="post", phase="prefill", call_key="vision_vid",
        hidden=torch.randn(16, 8), modality_map=v_vid_map, request_state=req, compressor_id=id(pruner),
    )
    ctx_pvid = SiteContext(
        site="projector", timing="post", phase="prefill", call_key="projector_video",
        hidden=torch.randn(16, 8), modality_map=p_vid_map, request_state=req, compressor_id=id(pruner),
    )
    assert pruner.on_post_site(ctx_vimg) is None
    assert pruner.on_post_site(ctx_vvid) is None
    act_vid = pruner.on_post_site(ctx_pvid)
    assert act_vid is not None and act_vid.kind == "merge" and act_vid.num_out == 8


def test_public_catalog_provenance_and_json_roundtrip():
    """Verify the REAL public `BUILTIN_COMPRESSOR_CATALOG` (zero test-side monkeypatching) & JSON recipe roundtrip."""
    import importlib
    import inspect
    import json

    from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, BUILTIN_METHOD_PROVENANCE
    from omnispeed.core.types import ConfigValidationError
    from omnispeed.recipe import dump_recipe, parse_recipe

    assert len(BUILTIN_COMPRESSOR_CATALOG) == 88
    assert set(BUILTIN_COMPRESSOR_CATALOG) == set(BUILTIN_METHOD_PROVENANCE)
    roundtripped = 0
    for key, (mod_path, cls_name) in BUILTIN_COMPRESSOR_CATALOG.items():
        prov = BUILTIN_METHOD_PROVENANCE[key]
        assert prov.method_key == key
        if prov.kind != "original":
            assert prov.paper and "xxxxx" not in prov.paper.lower()
        elif prov.paper is not None:
            assert "xxxxx" not in prov.paper.lower()
        cls = getattr(importlib.import_module(mod_path), cls_name)
        assert "modalities" not in inspect.signature(cls).parameters, f"{key} must not declare `modalities`"
        try:
            inst = cls()
        except (TypeError, ConfigValidationError):
            continue
        dumped = json.loads(json.dumps(dump_recipe([inst])))
        restored = parse_recipe(dumped)[0]
        assert dump_recipe([restored]) == dumped
        roundtripped += 1
    assert roundtripped >= 70
