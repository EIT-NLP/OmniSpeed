# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for video primitives and offline/streaming video token compressors."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import pytest
import torch
from torch.nn import functional as F

from _factories import (
    qwen25_omni_spec as _qwen25_omni_spec,
    qwen25_vl_spec as _qwen25_vl_spec,
    qwen35_hybrid_spec as _qwen35_hybrid_spec,
)
import omnispeed
from omnispeed.backbones._tiny_modules import TinyLLM, TinyLLMConfig
from omnispeed.compressors.functional._video_ops import (
    adjacent_similarity_merge,
    dynamic_semantic_chunk,
    temporal_change,
)
from omnispeed.compressors.prune import video_offline, video_streaming
from omnispeed.compressors.prune.video_offline import (
    DyCokePruner,
    DynVidPruner,
    FastVIDPruner,
    FlashGazePruner,
    FrameFusionPruner,
    HoliTomPruner,
    LongVUPruner,
    PruneVidPruner,
    SlowFastPruner,
)
from omnispeed.compressors.prune.video_streaming import (
    BGStreamPruner,
    StreamPrunePruner,
    StreamingTOMPruner,
    TimeChatDTDPruner,
    ViCoStreamCompressor,
)
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import RequestState, SiteContext
from omnispeed.core.types import AttnScoreQuery, ConfigValidationError


def _make_video_projector_map(
    *, batch_size: int = 1, num_frames: int = 4, tokens_per_frame: int = 4, domain: str = "projector_video"
) -> ModalityMap:
    per_sample = num_frames * tokens_per_frame
    n = batch_size * per_sample
    sample_id = torch.arange(batch_size, dtype=torch.int64).repeat_interleave(per_sample)
    media_id = sample_id.clone()
    chunk_id = torch.arange(num_frames, dtype=torch.int64).repeat_interleave(tokens_per_frame).repeat(batch_size)
    mod = Modality.AUDIO if domain == "projector_audio" else Modality.VIDEO
    return ModalityMap(
        domain=domain, version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
        sample_id=sample_id, media_id=media_id, chunk_id=chunk_id,
        modality=torch.full((n,), int(mod), dtype=torch.int8),
        valid_mask=torch.ones(n, dtype=torch.bool),
        protected=torch.zeros(n, dtype=torch.bool),
        native_coords=torch.arange(n, dtype=torch.int64).unsqueeze(0),
        mass=torch.ones(n, dtype=torch.float32),
        host_valid_count=n, host_protected_count=0,
        host_modality_counts={mod: n},
        host_unprotected_modality_counts={mod: n},
        host_media_counts=tuple(per_sample for _ in range(batch_size)),
        host_sample_valid_counts=tuple(per_sample for _ in range(batch_size)),
        host_sample_protected_counts=tuple(0 for _ in range(batch_size)),
        host_sample_modality_counts=tuple({mod: per_sample} for _ in range(batch_size)),
        host_sample_unprotected_modality_counts=tuple({mod: per_sample} for _ in range(batch_size)),
    )


def _make_llm_video_map(*, batch_size: int = 1, n_text_pre: int = 2, n_video: int = 12, n_text_post: int = 2) -> ModalityMap:
    seq_l = n_text_pre + n_video + n_text_post
    n = batch_size * seq_l
    row_mod = [int(Modality.TEXT)] * n_text_pre + [int(Modality.VIDEO)] * n_video + [int(Modality.TEXT)] * n_text_post
    row_chunk = [0] * n_text_pre + [i // 4 for i in range(n_video)] + [0] * n_text_post
    row_prot = [True] * n_text_pre + [False] * n_video + [True] * n_text_post
    n_prot = n_text_pre + n_text_post
    return ModalityMap(
        domain="llm", version=0, layout="padded_3d", batch_size=batch_size, seq_len=seq_l,
        sample_id=torch.arange(batch_size, dtype=torch.int64).repeat_interleave(seq_l),
        media_id=torch.cat([torch.where(torch.tensor(row_mod) == int(Modality.VIDEO), b, -1) for b in range(batch_size)]),
        chunk_id=torch.tensor(row_chunk * batch_size, dtype=torch.int64),
        modality=torch.tensor(row_mod * batch_size, dtype=torch.int8),
        valid_mask=torch.ones(n, dtype=torch.bool),
        protected=torch.tensor(row_prot * batch_size, dtype=torch.bool),
        native_coords=torch.arange(seq_l, dtype=torch.int64).repeat(batch_size).unsqueeze(0),
        mass=torch.ones(n, dtype=torch.float32),
        host_valid_count=n, host_protected_count=batch_size * n_prot,
        host_modality_counts={Modality.TEXT: batch_size * n_prot, Modality.VIDEO: batch_size * n_video},
        host_unprotected_modality_counts={Modality.TEXT: 0, Modality.VIDEO: batch_size * n_video},
        host_sample_valid_counts=(seq_l,) * batch_size,
        host_sample_protected_counts=(n_prot,) * batch_size,
        host_sample_modality_counts=tuple({Modality.TEXT: n_prot, Modality.VIDEO: n_video} for _ in range(batch_size)),
        host_sample_unprotected_modality_counts=tuple({Modality.TEXT: 0, Modality.VIDEO: n_video} for _ in range(batch_size)),
    )


def _walk_tensors(obj: Any) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_walk_tensors(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_walk_tensors(v))
    return out


@pytest.mark.parametrize("mode", ["cosine_diff", "l2_diff"])
@pytest.mark.parametrize("aligned", [True, False])
def test_temporal_change_matches_naive_reference_and_nan_safety(mode: str, aligned: bool) -> None:
    torch.manual_seed(101)
    # 2 buckets x 3 frames x 3 tokens = 18 tokens, with 1 invalid NaN slot.
    x = torch.randn(18, 6)
    buckets = torch.tensor([0] * 9 + [1] * 9, dtype=torch.int64)
    frames = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2] * 2, dtype=torch.int64)
    valid = torch.ones(18, dtype=torch.bool)
    valid[14] = False
    x_nan = x.clone()
    x_nan[14] = float("nan")

    got = temporal_change(x_nan, frames, bucket_ids=buckets, mode=mode, valid_mask=valid, aligned=aligned)
    assert torch.isfinite(got).all() and float(got[14]) == 0.0

    # Naive reference:
    fn = F.normalize(torch.where(valid[:, None], x, 0.0), dim=-1)
    expected = torch.zeros(18)
    for b in (0, 1):
        b_diffs: list[float] = []
        raw_b: dict[int, float] = {}
        first_idx: list[int] = []
        for f_id in (0, 1, 2):
            cur = [i for i in range(18) if valid[i] and buckets[i] == b and frames[i] == f_id]
            prev = [i for i in range(18) if valid[i] and buckets[i] == b and frames[i] == f_id - 1]
            for rank, i in enumerate(cur):
                if not prev:
                    first_idx.append(i)
                elif aligned:
                    ref = x[prev[rank]] if rank < len(prev) else x[prev].mean(dim=0)
                    val_d = float(0.5 * (1.0 - (fn[i] * F.normalize(ref, dim=-1)).sum())) if mode == "cosine_diff" else float((x[i] - ref).norm())
                    raw_b[i] = val_d
                    b_diffs.append(val_d)
                else:
                    if mode == "cosine_diff":
                        val_d = float(0.5 * (1.0 - (fn[i] @ fn[prev].t()).max()))
                    else:
                        val_d = float(torch.stack([(x[i] - x[j]).norm() for j in prev]).min())
                    raw_b[i] = val_d
                    b_diffs.append(val_d)
        fill = 1.0 if mode == "cosine_diff" else (max(b_diffs) if b_diffs and max(b_diffs) > 0 else 1.0)
        for i in first_idx:
            expected[i] = fill
        for i, v in raw_b.items():
            expected[i] = v
    assert torch.allclose(got, expected, atol=1e-5)

    # Batched [B=2, L=6, D] implicit sample isolation:
    xb = torch.randn(2, 6, 4)
    fb = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]])
    out_b = temporal_change(xb, fb, mode=mode, aligned=aligned)
    assert out_b.shape == (2, 6) and torch.isfinite(out_b).all()


def test_adjacent_similarity_merge_protection_buckets_and_nan() -> None:
    # Identical adjacent pairs [a, a, b, b] -> must keep one a and one b!
    a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0, 0.0])
    x4 = torch.stack([a, a, b, b])
    p4 = adjacent_similarity_merge(x4, 2, apply_merge=True)
    assert p4.kind == "merge" and p4.num_out == 2 and p4.rep_indices.tolist() == [0, 2]
    assert torch.allclose(p4.merged_x, torch.stack([a, b]), atol=1e-6)

    # Bucket isolation + protected_mask + invalid NaN + aggressive num_out < N//2:
    torch.manual_seed(102)
    x = torch.randn(12, 4)
    x[11] = float("nan")
    buckets = torch.tensor([0] * 6 + [1] * 6)
    frames = torch.tensor([0, 0, 1, 1, 2, 2] * 2)
    valid = torch.arange(12) != 11
    prot = torch.tensor([True] + [False] * 5 + [True] + [False] * 5)
    plan = adjacent_similarity_merge(x, 4, bucket_ids=buckets, frame_ids=frames, valid_mask=valid, protected_mask=prot, apply_merge=True)
    assert plan.num_out == 4 and 0 in plan.rep_indices.tolist() and 6 in plan.rep_indices.tolist()
    assert int(plan.src_to_dst[11]) == -1 and torch.isfinite(plan.merged_x).all()
    for i in range(11):
        dst = int(plan.src_to_dst[i])
        assert 0 <= dst < 4 and int(buckets[plan.rep_indices[dst]]) == int(buckets[i])


def test_dynamic_semantic_chunk_matches_naive_reference() -> None:
    # Bucket 0: 4 frames [e0, e0, e1, e1] -> 1 cut at frame 2; Bucket 1: [e0, e1, e1, e2] -> cuts at 1 & 3.
    e0, e1, e2 = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), torch.tensor([0.0, 0.0, 1.0])
    x = torch.stack([e0, e0, e0, e0, e1, e1, e1, e1,  e0, e0, e1, e1, e1, e1, e2, e2])
    frames = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3] * 2)
    buckets = torch.tensor([0] * 8 + [1] * 8)
    valid = torch.ones(16, dtype=torch.bool)
    valid[1] = False
    x_nan = x.clone()
    x_nan[1] = float("nan")

    c2 = dynamic_semantic_chunk(x_nan, frames, 2, bucket_ids=buckets, valid_mask=valid)
    assert c2.dtype == torch.int64 and c2.shape == (16,)
    assert c2[:8].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    c3 = dynamic_semantic_chunk(x_nan, frames, 3, bucket_ids=buckets, valid_mask=valid)
    assert c3[8:].tolist() == [0, 0, 1, 1, 1, 1, 2, 2]
    assert int(c3.min()) >= 0 and int(c3.max()) < 3
    assert dynamic_semantic_chunk(x, frames, 1).tolist() == [0] * 16


@pytest.mark.parametrize("batch_size", [1, 2])
def test_all_9_offline_video_pruners_forward_and_audio_guard(batch_size: int) -> None:
    torch.manual_seed(201)
    q25, q35, omni = _qwen25_vl_spec(), _qwen35_hybrid_spec(), _qwen25_omni_spec()

    offline_cases = [
        ("fastvid", FastVIDPruner(keep_ratio=0.5, num_segments=2)),
        ("dycoke", DyCokePruner(stage1_keep_ratio=0.5, stage2_keep_ratio=0.5, prune_layer=2)),
        ("prunevid", PruneVidPruner(keep_ratio=0.5, llm_keep_ratio=0.5, prune_layer=2)),
        ("longvu", LongVUPruner(temporal_keep_ratio=0.5, llm_keep_ratio=0.5, prune_layer=2, num_segments=2)),
        ("framefusion", FrameFusionPruner(merge_layers=(0, 1), prune_layer=2, merge_keep_ratio=0.75, prune_keep_ratio=0.5)),
        ("slowfast_merge", SlowFastPruner(keep_ratio=0.5, slow_stride=2, pool_fast=True)),
        ("slowfast_sel", SlowFastPruner(keep_ratio=0.5, slow_stride=2, pool_fast=False)),
        ("holitom", HoliTomPruner(keep_ratio=0.5, num_segments=2, llm_keep_ratio=0.5, prune_layer=2)),
        ("dynvid", DynVidPruner(keep_ratio=0.5, num_segments=2)),
        ("flashgaze", FlashGazePruner(keep_ratio=0.5, coarse_block=2)),
    ]

    for name, comp in offline_cases:
        plan_q25 = omnispeed.bind(q25, [comp])
        plan_q35 = omnispeed.bind(q35, [comp])
        plan_omni = omnispeed.bind(omni, [comp])
        assert "projector_audio" not in plan_omni.touched_sites("projector_audio"), f"{name} touched projector_audio!"

        # Hybrid Qwen3.5 auto_snap check for LLM attention pruners:
        if isinstance(comp, (DyCokePruner, PruneVidPruner, LongVUPruner, FrameFusionPruner, HoliTomPruner)):
            assert "llm.layer.3.block" in plan_q35.touched_sites("llm"), f"{name} failed to auto-snap 2->3 on Qwen3.5"

        # Projector forward execution (B=1 and B=2) + projector_audio non-interference:
        if not isinstance(comp, FrameFusionPruner):
            # Audio projector MUST return None!
            aud_map = _make_video_projector_map(batch_size=batch_size, num_frames=4, tokens_per_frame=4, domain="projector_audio")
            ctx_aud = SiteContext(
                site="projector_audio", timing="post", phase="prefill", call_key="aud",
                hidden=torch.randn(aud_map.num_tokens, 16), modality_map=aud_map,
                request_state=RequestState(phase="prefill"), compressor_id=id(comp),
            )
            assert comp.on_post_site(ctx_aud) is None, f"{name} must ignore projector_audio"

            vid_map = _make_video_projector_map(batch_size=batch_size, num_frames=4, tokens_per_frame=4, domain="projector_video")
            h_vid = torch.randn(vid_map.num_tokens, 16)
            req = RequestState(phase="prefill")
            if isinstance(comp, LongVUPruner):
                req.state_for(id(comp))["dinov2_features"] = torch.randn(vid_map.num_tokens, 8)
            ctx_vid = SiteContext(
                site="projector", timing="post", phase="prefill", call_key="vid",
                hidden=h_vid, modality_map=vid_map, request_state=req, compressor_id=id(comp),
            )
            act = comp.on_post_site(ctx_vid)
            assert act is not None, f"{name} returned None on projector_video"
            if act.kind == "select":
                assert act.keep_indices is not None and int(act.keep_indices.numel()) == vid_map.num_tokens // 2
                assert torch.equal(act.keep_indices, act.keep_indices.sort().values)
                new_m, _ = vid_map.apply_select(
                    act.keep_indices, sample_counts=act.sample_counts, updated_modality_counts=act.modality_counts
                )
                assert new_m.host_valid_count == vid_map.num_tokens // 2
            else:
                assert act.kind == "merge" and act.num_out == vid_map.num_tokens // 2
                assert act.rep_indices is not None and torch.equal(act.rep_indices, act.rep_indices.sort().values)
                new_m, _, _ = vid_map.apply_merge(
                    act.src_to_dst, act.weights, num_out=act.num_out, position_policy="anchor",
                    rep_indices=act.rep_indices, sample_counts=act.sample_counts, updated_modality_counts=act.modality_counts,
                )
                assert new_m.host_valid_count == vid_map.num_tokens // 2

        # LLM-stage forward execution (B=1 and B=2) with protected TEXT + VIDEO tokens:
        if isinstance(comp, (DyCokePruner, PruneVidPruner, LongVUPruner, FrameFusionPruner, HoliTomPruner)):
            llm_map = _make_llm_video_map(batch_size=batch_size, n_text_pre=2, n_video=12, n_text_post=2)
            req_l = RequestState(phase="prefill")
            b_list = comp.bindings(q25)
            llm_b = [b for b in b_list if b.site.startswith("llm.")]
            for b in llm_b:
                if b.signals:
                    for sig in b.signals:
                        if isinstance(sig, AttnScoreQuery):
                            req_l.signals[("llm", b.site, sig)] = torch.rand(batch_size, llm_map.seq_len)
                ctx_l = SiteContext(
                    site=b.site, timing="post", phase="prefill", call_key="llm",
                    hidden=torch.randn(batch_size, llm_map.seq_len, 16), modality_map=llm_map,
                    request_state=req_l, compressor_id=id(comp),
                )
                act_l = comp.on_post_site(ctx_l)
                assert act_l is not None, f"{name} LLM site {b.site} returned None"
                if act_l.kind == "select":
                    new_lm, _ = llm_map.apply_select(
                        act_l.keep_indices, sample_counts=act_l.sample_counts,
                        updated_modality_counts=act_l.modality_counts, updated_sample_modality_counts=act_l.sample_modality_counts,
                    )
                    assert new_lm.host_valid_count < llm_map.host_valid_count
                    assert new_lm.count(Modality.TEXT) == batch_size * 4
                else:
                    new_lm, _, _ = llm_map.apply_merge(
                        act_l.src_to_dst, act_l.weights, num_out=act_l.num_out, position_policy="anchor",
                        rep_indices=act_l.rep_indices, sample_counts=act_l.sample_counts,
                        updated_modality_counts=act_l.modality_counts, updated_sample_modality_counts=act_l.sample_modality_counts,
                    )
                    assert new_lm.host_valid_count < llm_map.host_valid_count
                    assert new_lm.count(Modality.TEXT) == batch_size * 4

    # Strict auto_snap_full_attn=False check on Qwen3.5 linear layer 2:
    with pytest.raises(ConfigValidationError):
        omnispeed.bind(q35, [DyCokePruner(prune_layer=2, auto_snap_full_attn=False)])


def test_framefusion_and_vicostream_real_tinyllm_forward_and_remove() -> None:
    torch.manual_seed(303)
    cfg = TinyLLMConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
    model = TinyLLM(cfg).eval()
    ids = torch.randint(1, 64, (2, 12))

    # 1. FrameFusionPruner real forward + rt.remove():
    ff = FrameFusionPruner(merge_layers=(0,), prune_layer=2, merge_keep_ratio=0.75, prune_keep_ratio=0.5, token_scope="all", num_frames=3)
    with omnispeed.apply(model, [ff]) as rt:
        with torch.no_grad():
            out = model(ids, use_cache=False)
        assert out.logits.shape[0] == 2 and out.logits.shape[1] < 12 and torch.isfinite(out.logits).all()
    assert rt._removed

    # 2. ViCoStreamCompressor + StreamingTOMPruner inside real rt.streaming_session() on TinyLLM:
    vico = ViCoStreamCompressor(keep_ratio=0.5, sink_tokens=2, window_size=8, max_history_tokens=8)
    stom = StreamingTOMPruner(site="llm.layer.0.block", keep_ratio=0.5, max_history_tokens=8, token_scope="all")
    with omnispeed.apply(model, [vico, stom], cache_mode="dynamic") as rt_s:
        with rt_s.streaming_session() as scache:
            with torch.no_grad():
                for step in range(4):
                    chunk = torch.randint(1, 64, (1, 8))
                    with rt_s.phase_scope("prefill"):
                        out_c = model(chunk, past_key_values=scache, use_cache=True)
                    # 1 protected last token + round(7 * 0.5) = 5 surviving tokens (< 8 input tokens)
                    assert out_c.logits.shape[1] == 5 and torch.isfinite(out_c.logits).all()
                    with rt_s.phase_scope("decode"):
                        _ = model(out_c.logits[:, -1:].argmax(dim=-1), past_key_values=scache, use_cache=True)
        assert rt_s.stats["stream_chunks_processed"] == 4
    assert rt_s._removed


@pytest.mark.parametrize(
    "factory",
    [
        lambda: StreamingTOMPruner(keep_ratio=0.5, max_history_tokens=8, merge_dropped=False),
        lambda: StreamingTOMPruner(keep_ratio=0.5, max_history_tokens=8, merge_dropped=True),
        lambda: TimeChatDTDPruner(keep_ratio=0.5, max_history_tokens=8, allow_sync=False),
        lambda: TimeChatDTDPruner(keep_ratio=0.5, diff_threshold=0.2, max_history_tokens=8, allow_sync=True),
        lambda: StreamPrunePruner(keep_ratio=0.5, ema_decay=0.7, max_history_tokens=8),
        lambda: BGStreamPruner(keep_ratio=0.5, max_history_tokens=8),
        lambda: ViCoStreamCompressor(keep_ratio=0.5, sink_tokens=4, window_size=32, max_history_tokens=8),
    ],
)
def test_all_5_streaming_pruners_dual_mode_causality_detach_and_bounded_memory(factory) -> None:
    torch.manual_seed(404)
    q25, q35, omni = _qwen25_vl_spec(), _qwen35_hybrid_spec(), _qwen25_omni_spec()
    comp = factory()

    # Bindings & audio non-interference:
    plan_q35 = omnispeed.bind(q35, [comp])
    plan_omni = omnispeed.bind(omni, [comp])
    assert "projector_audio" not in plan_omni.touched_sites("projector_audio")
    if isinstance(comp, ViCoStreamCompressor):
        assert plan_q35.touched_sites("llm") == ("llm.layer.3.attn", "llm.layer.7.attn")
    aud_map = _make_video_projector_map(batch_size=1, num_frames=3, tokens_per_frame=4, domain="projector_audio")
    assert comp.on_post_site(SiteContext(
        site="projector_audio", timing="post", phase="prefill", call_key="aud",
        hidden=torch.randn(12, 8), modality_map=aud_map, request_state=RequestState(phase="prefill"), compressor_id=id(comp),
    )) is None

    # --- MODE 1: Offline single-forward causal mode (`chunk_id = [0]*4 + [1]*4 + [2]*4`) ---
    mmap = _make_video_projector_map(batch_size=1, num_frames=3, tokens_per_frame=4, domain="projector_video")
    x_orig = torch.randn(12, 8)
    x_pert = x_orig.clone()
    x_pert[8:] = torch.randn(4, 8) * 50.0  # Massive perturbation to frame 2 ONLY!

    act_orig = comp.on_post_site(SiteContext(
        site="projector", timing="post", phase="prefill", call_key="c0",
        hidden=x_orig, modality_map=mmap, request_state=RequestState(phase="prefill"), compressor_id=id(comp),
    ))
    act_pert = comp.on_post_site(SiteContext(
        site="projector", timing="post", phase="prefill", call_key="c0",
        hidden=x_pert, modality_map=mmap, request_state=RequestState(phase="prefill"), compressor_id=id(comp),
    ))
    assert act_orig is not None and act_pert is not None
    if act_orig.kind == "select":
        idx_o = [i for i in act_orig.keep_indices.tolist() if i < 8]
        idx_p = [i for i in act_pert.keep_indices.tolist() if i < 8]
        assert idx_o == idx_p, f"Causality violation in {type(comp).__name__}: {idx_o} != {idx_p}"
    else:
        rep_o = [i for i in act_orig.rep_indices.tolist() if i < 8]
        rep_p = [i for i in act_pert.rep_indices.tolist() if i < 8]
        assert rep_o == rep_p, f"Merge causality violation in {type(comp).__name__}: {rep_o} != {rep_p}"
        assert torch.equal(act_orig.src_to_dst[:8], act_pert.src_to_dst[:8])

    # --- MODE 2: Online cross-chunk mode (20 chunks, requires_grad=True inputs, bounded detached state) ---
    req_stream = RequestState(phase="prefill")
    chunk_map = _make_video_projector_map(batch_size=1, num_frames=1, tokens_per_frame=6, domain="projector_video")
    mem_sizes: list[int] = []
    for step in range(20):
        req_stream.stream_chunk_idx = step
        cm = replace(chunk_map, chunk_id=torch.full((6,), step, dtype=torch.int64))
        h_step = torch.randn(6, 8, requires_grad=True)
        act_s = comp.on_post_site(SiteContext(
            site="projector", timing="post", phase="prefill", call_key=f"chunk_{step}",
            hidden=h_step, modality_map=cm, request_state=req_stream, compressor_id=id(comp),
        ))
        if not (isinstance(comp, TimeChatDTDPruner) and comp.allow_sync):
            assert act_s is not None
        st = req_stream.state_for(id(comp))
        tensors = _walk_tensors(st)
        assert tensors, f"{type(comp).__name__} stored no history tensor in ctx.state"
        assert all(not t.requires_grad for t in tensors), f"{type(comp).__name__} leaked grad tensor into ctx.state!"
        mem_sizes.append(sum(t.numel() for t in tensors))

    assert req_stream.state_for(id(comp))["chunks_seen"] == 20
    # Strict bounded memory: after warm-up, tensor elements NEVER grow unboundedly!
    assert max(mem_sizes) <= 2 * comp.max_history_tokens * 8
    assert mem_sizes[-1] == mem_sizes[5], f"{type(comp).__name__} state grew across chunks: {mem_sizes}"


def test_video_catalog_membership_and_deferred_notes() -> None:
    from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, BUILTIN_METHOD_PROVENANCE

    expected_offline = {"fastvid", "dycoke", "prunevid", "longvu", "framefusion", "slowfast", "holitom", "dynvid", "flashgaze"}
    expected_streaming = {"streamingtom", "timechat_dtd", "streamprune", "bgstream", "vicostream"}
    off_keys = {k for k, (m, _) in BUILTIN_COMPRESSOR_CATALOG.items() if m == video_offline.__name__}
    st_keys = {k for k, (m, _) in BUILTIN_COMPRESSOR_CATALOG.items() if m == video_streaming.__name__}
    assert off_keys == expected_offline
    assert st_keys == expected_streaming
    all_prov = {k: BUILTIN_METHOD_PROVENANCE[k] for k in off_keys | st_keys}
    assert all_prov["vicostream"].kind == "original"
    assert "decode KV eviction is deferred to v1.1" in all_prov["dycoke"].notes
    assert "DINOv2" in all_prov["longvu"].notes
    assert "pixel-level ViT-pre binding is deferred to v1.1" in all_prov["flashgaze"].notes
