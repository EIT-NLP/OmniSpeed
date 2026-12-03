# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU end-to-end contract suite for `Qwen2.5-Omni-3B` (`Thinker`) dual-entry, 2s AV spans, streaming, & zero-sync."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import pytest
import torch

Image = pytest.importorskip("PIL.Image")

from conftest import (
    cuda_zero_sync_guard,
    make_sine_wave,
    make_video_frames,
    release_cuda_model,
    resolve_checkpoint_dir,
)
import omnispeed
from omnispeed.compressors import (
    AttnMassProbe,
    BlockDropSkip,
    FastVPruner,
    HiddenStatsProbe,
    MWOPCompressor,
    ShortVSkip,
    SnapKVPruner,
    TokenSelectPruner,
    WeightQuantCompressor,
)
from omnispeed.core import (
    ActionEffectSpec,
    Compressor,
    ConfigValidationError,
    INFER_ALL,
    KVPrune,
    Modality,
    PREFILL_ONLY,
    SiteBinding,
    SiteContext,
    UnsupportedGenerationModeError,
)

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def qwen25_omni_bundle() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required.")
    ckpt = resolve_checkpoint_dir("QWEN25_OMNI_3B_PATH", "Qwen2.5-Omni-3B")
    if ckpt is None:
        pytest.skip("Qwen2.5-Omni-3B checkpoint directory not configured.")

    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    dev = torch.device("cuda")
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        str(ckpt), torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to(dev).eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(str(ckpt))

    img = Image.new("RGB", (224, 224), (180, 70, 90))
    conv_ia = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "audio", "audio": "placeholder"},
                {"type": "text", "text": "Say hello in three words."},
            ],
        }
    ]
    txt_ia = processor.apply_chat_template(conv_ia, add_generation_prompt=True, tokenize=False)
    inputs_ia = None
    for n_samp in (39680, 39840, 40000, 40160):
        wav = make_sine_wave(n_samp).numpy()
        cand = processor(text=[txt_ia], images=[img], audio=[wav], return_tensors="pt", padding=True)
        mel_l = int(cand["feature_attention_mask"].sum().item())
        if (((mel_l - 1) // 2 + 1) % 2) == 1:
            inputs_ia = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in cand.items()}
            break
    assert inputs_ia is not None, "Failed to construct odd post-CNN mel length"

    v_frames = make_video_frames(num_frames=6, size=168)
    conv_av = [{"role": "user", "content": [{"type": "video", "video": v_frames}, {"type": "text", "text": "Summarize the video and audio."}]}]
    txt_av = processor.apply_chat_template(conv_av, add_generation_prompt=True, tokenize=False)
    av_in = None
    for n_samp in (71680, 71840, 72000, 72160):
        wav_av = make_sine_wave(n_samp, freq=520.0).numpy()
        cand_av = processor(text=[txt_av], videos=[v_frames], audio=[wav_av], return_tensors="pt", padding=True, use_audio_in_video=True)
        mel_l = int(cand_av["feature_attention_mask"].sum().item())
        if (((mel_l - 1) // 2 + 1) % 2) == 1:
            av_in = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in cand_av.items()}
            break
    assert av_in is not None
    av_in["use_audio_in_video"] = True

    with torch.no_grad():
        base_logits = model.thinker(**inputs_ia, use_cache=False).logits
        base_gen = model.generate(**inputs_ia, return_audio=False, max_new_tokens=10, do_sample=False)

    try:
        yield {
            "dev": dev,
            "model": model,
            "processor": processor,
            "img": img,
            "txt_ia": txt_ia,
            "inputs_ia": inputs_ia,
            "av_in": av_in,
            "base_logits": base_logits,
            "base_gen": base_gen,
        }
    finally:
        release_cuda_model(model)


def test_qwen25_omni_dual_entry_tower_order_and_restore(qwen25_omni_bundle: dict[str, Any]) -> None:
    model = qwen25_omni_bundle["model"]
    inputs_ia = qwen25_omni_bundle["inputs_ia"]
    base_logits = qwen25_omni_bundle["base_logits"]
    base_gen = qwen25_omni_bundle["base_gen"]

    with pytest.raises(ConfigValidationError, match="deferred"):
        omnispeed.bind(model, [BlockDropSkip(site="talker.layer.0.block")])

    with omnispeed.apply(model, []) as rt_noop:
        assert rt_noop.plan.is_noop
        with torch.no_grad():
            assert torch.equal(model.generate(**inputs_ia, return_audio=False, max_new_tokens=10, do_sample=False), base_gen)

    probe = [HiddenStatsProbe(site="llm.layer.0.block")]
    with omnispeed.apply(model, probe, decode_graph=True) as rt_outer:
        with pytest.raises(UnsupportedGenerationModeError, match="return_audio=False"):
            model.generate(**inputs_ia, return_audio=True, max_new_tokens=4)
        with torch.no_grad():
            outer_logits = model(**inputs_ia, use_cache=False).logits
            outer_gen = model.generate(**inputs_ia, max_new_tokens=10, do_sample=False)
        assert torch.allclose(outer_logits.float(), base_logits.float(), atol=0.25, rtol=0.02)
        assert torch.equal(outer_gen, base_gen)
        assert rt_outer.stats["decode_graph_captures"] >= 1
        assert rt_outer.stats["decode_graph_replays"] >= max(1, int(outer_gen.shape[1] - inputs_ia["input_ids"].shape[1]) - 1)

    with omnispeed.apply(model.thinker, probe, decode_graph=True):
        with torch.no_grad():
            inner_logits = model.thinker(**inputs_ia, use_cache=False).logits
            inner_gen = model.thinker.generate(**inputs_ia, max_new_tokens=10, do_sample=False)
        assert torch.equal(inner_gen, outer_gen)
        assert torch.allclose(inner_logits.float(), outer_logits.float(), atol=1e-2, rtol=1e-2)

    enc_order: list[str] = []

    class _AudioFirstProbe(Compressor):
        def bindings(self, spec: object) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding("audio.layer.0.block", phases=PREFILL_ONLY, timing="post", mode="read_only"),
                SiteBinding("vision.layer.0.block", phases=PREFILL_ONLY, timing="post", mode="read_only", depends_on_towers=("audio",)),
            )

        def on_post_site(self, ctx: object) -> None:
            enc_order.append(ctx.site)  # type: ignore[attr-defined]

    with omnispeed.apply(model, [HiddenStatsProbe(site="llm.layer.0.block")]) as rt_ord0:
        with torch.no_grad():
            _ = model(**inputs_ia, use_cache=False)
        mid_def = rt_ord0._last_layout_graph.get_map("llm", 0).media_id.clone()
    with omnispeed.apply(model, [_AudioFirstProbe()]) as rt_ord1:
        assert rt_ord1.plan.tower_execution_order() == ("audio", "vision")
        with torch.no_grad():
            _ = model(**inputs_ia, use_cache=False)
        mid_rev = rt_ord1._last_layout_graph.get_map("llm", 0).media_id.clone()
    assert enc_order == ["audio.layer.0.block", "vision.layer.0.block"]
    assert torch.equal(mid_def, mid_rev)

    with torch.no_grad():
        assert float((model.thinker(**inputs_ia, use_cache=False).logits - base_logits).abs().max().item()) == 0.0


def test_qwen25_omni_interleaved_av_single_pass_and_heterogeneous_batch(qwen25_omni_bundle: dict[str, Any]) -> None:
    dev = qwen25_omni_bundle["dev"]
    model = qwen25_omni_bundle["model"]
    processor = qwen25_omni_bundle["processor"]
    img = qwen25_omni_bundle["img"]
    txt_ia = qwen25_omni_bundle["txt_ia"]
    inputs_ia = qwen25_omni_bundle["inputs_ia"]
    av_in = qwen25_omni_bundle["av_in"]

    with omnispeed.apply(model, [HiddenStatsProbe(site="audio.layer.0.block")]) as rt_odd:
        with torch.no_grad():
            _ = model(**av_in, use_cache=False)
        assert "hidden_stats/audio.layer.0.block:post" in rt_odd.results

    cal_rt = omnispeed.calibrate(model, [WeightQuantCompressor(layers=(0,), scheme="awq_lite")], [inputs_ia], max_samples=1)
    assert cal_rt.stats["calibrated_samples"] == 1
    cal_rt.remove()

    vis_calls = aud_calls = 0

    def _inc_vis(*_a: object) -> None:
        nonlocal vis_calls
        vis_calls += 1

    def _inc_aud(*_a: object) -> None:
        nonlocal aud_calls
        aud_calls += 1

    hv = model.thinker.visual.patch_embed.register_forward_pre_hook(_inc_vis)
    ha = model.thinker.audio_tower.conv1.register_forward_pre_hook(_inc_aud)
    try:
        av_recipe = [
            TokenSelectPruner(site="audio.layer.4.block", timing="post", keep_ratio=0.75),
            TokenSelectPruner(site="projector", timing="post", keep_ratio=0.5),
            TokenSelectPruner(site="projector_audio", timing="post", keep_ratio=0.75),
            MWOPCompressor(heads={2: (0, 1)}, phases=INFER_ALL),
        ]
        with omnispeed.apply(model, av_recipe, decode_graph=True) as rt_av:
            vis_calls = aud_calls = 0
            pkv_av = rt_av.create_cache(raw_q_len=int(av_in["input_ids"].shape[1]), max_new_tokens=6, hf_compatible=True)
            rt_av.begin_generation_session()
            entered_av = False
            prev_s = torch.cuda.get_sync_debug_mode()

            def _enter_av() -> None:
                nonlocal entered_av
                entered_av = True
                torch.cuda.set_sync_debug_mode("error")

            try:
                rt_av._on_hot_path_enter = _enter_av
                with torch.no_grad():
                    pf_av = model(**av_in, past_key_values=pkv_av, use_cache=True)
                torch.cuda.set_sync_debug_mode(prev_s)
                rt_av._on_hot_path_enter = None
                assert vis_calls == 1 and aud_calls == 1
                nxt_av = pf_av.logits[:, -1:, :].argmax(dim=-1)
                with cuda_zero_sync_guard(immediate=True), torch.no_grad():
                    for _ in range(3):
                        nxt_av = model(input_ids=nxt_av, past_key_values=pkv_av, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            finally:
                torch.cuda.set_sync_debug_mode(prev_s)
                rt_av._on_hot_path_enter = None
                rt_av.end_generation_session(pkv_av)
            assert entered_av and pf_av.logits.shape[1] < av_in["input_ids"].shape[1]
    finally:
        hv.remove()
        ha.remove()

    # Non-interleaved 2s audio chunk preservation + AttnMassProbe on audio encoder:
    plan_t = omnispeed.bind(model, [])
    assert tuple(t.name for t in plan_t.spec.towers) == ("vision", "audio")
    cand_ni = processor(text=[txt_ia], images=[img], audio=[make_sine_wave(72000).numpy()], return_tensors="pt", padding=True)
    in_ni = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in cand_ni.items()}
    with omnispeed.apply(model, [AttnMassProbe(site="audio.layer.2.block")]) as rt_ni:
        with torch.no_grad():
            _ = model(**in_ni, use_cache=False)
        assert "attn_mass/audio.layer.2.block" in rt_ni.results
        llm_ni = rt_ni._last_layout_graph.get_map("llm", 0)
        assert int(llm_ni.chunk_id[llm_ni.modality == int(Modality.AUDIO)].max().item()) >= 2

    # Tri-site simultaneous prune + decode_graph == eager + zero syncs:
    tri_recipe = [
        TokenSelectPruner(site="vision.layer.7.block", timing="post", keep_ratio=0.75),
        TokenSelectPruner(site="audio.layer.4.block", timing="post", keep_ratio=0.75),
        FastVPruner(prune_layer=2, keep_ratio=0.75, target_modality=("audio", "video")),
        ShortVSkip(replaced_layers=(4,), target="ffn", token_scope=("audio", "video"), phases=INFER_ALL),
    ]
    av_in_len = int(av_in["input_ids"].shape[1])
    with omnispeed.apply(model, tri_recipe, decode_graph=False):
        with torch.no_grad():
            gen_tri_eager = model.thinker.generate(**av_in, max_new_tokens=4, do_sample=False)
    with omnispeed.apply(model, tri_recipe, decode_graph=True) as rt_graph:
        pkv_tri = rt_graph.create_cache(raw_q_len=av_in_len, max_new_tokens=6, hf_compatible=True)
        rt_graph.begin_generation_session()
        try:
            with cuda_zero_sync_guard(rt_graph), torch.no_grad():
                pf_tri = model(**av_in, past_key_values=pkv_tri, use_cache=True)
                nxt_t = pf_tri.logits[:, -1:, :].argmax(dim=-1)
                toks_graph = [nxt_t]
                for _ in range(3):
                    nxt_t = model(input_ids=nxt_t, past_key_values=pkv_tri, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                    toks_graph.append(nxt_t)
        finally:
            rt_graph.end_generation_session(pkv_tri)
        assert rt_graph.stats["decode_graph_captures"] >= 1 and rt_graph.stats["decode_graph_replays"] >= 2
        assert torch.equal(torch.cat(toks_graph, dim=1), gen_tri_eager[:, av_in_len : av_in_len + 4])

    # B=2 heterogeneous batch ([image+audio, pure text], left padding) + zero syncs:
    txt_only = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "Reply with one short word."}]}], add_generation_prompt=True, tokenize=False)
    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        cand_b2 = processor(text=[txt_ia, txt_only], images=[img], audio=[make_sine_wave(39680).numpy()], return_tensors="pt", padding=True)
    finally:
        processor.tokenizer.padding_side = orig_side
    in_b2 = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in cand_b2.items()}
    het_recipe = [
        TokenSelectPruner(site="audio.layer.2.block", keep_ratio=0.75),
        TokenSelectPruner(site="projector", keep_ratio=0.5),
        FastVPruner(prune_layer=2, keep_ratio=0.75, target_modality=("audio", "vision")),
        ShortVSkip(replaced_layers=(3,), target="ffn", token_scope=("audio", "vision")),
    ]
    with omnispeed.apply(model, het_recipe) as rt_het:
        with cuda_zero_sync_guard(rt_het), torch.no_grad():
            out_het = model(**in_b2, use_cache=False)
        assert out_het.logits.shape[0] == 2 and torch.isfinite(out_het.logits).all()
        llm_het = rt_het._last_layout_graph.get_map("llm", 0)
        assert llm_het.count(Modality.VISION, sample=1) == 0 and llm_het.count(Modality.AUDIO, sample=1) == 0


def test_qwen25_omni_train_and_full_tower_gc_shift_labels(qwen25_omni_bundle: dict[str, Any]) -> None:
    model = qwen25_omni_bundle["model"]
    inputs_ia = qwen25_omni_bundle["inputs_ia"]

    labels = torch.full_like(inputs_ia["input_ids"], -100)
    aud_tid = int(getattr(model.config.thinker_config, "audio_token_index", -1))
    aud_pos = (inputs_ia["input_ids"][0] == aud_tid).nonzero(as_tuple=False).view(-1)
    assert aud_pos.numel() >= 1
    after_aud = int(aud_pos[-1].item()) + 1
    assert after_aud < inputs_ia["input_ids"].shape[1]
    labels[:, after_aud] = inputs_ia["input_ids"][:, after_aud]  # verifies shift_labels immediately after audio span
    labels[:, -4:] = inputs_ia["input_ids"][:, -4:]

    model.thinker.train()
    try:
        model.thinker.zero_grad(set_to_none=True)
        with omnispeed.apply(
            model,
            [TokenSelectPruner(site="audio.layer.2.block", keep_ratio=0.75), TokenSelectPruner(site="projector", keep_ratio=0.5)],
            workload="train",
        ):
            tr_out = model(**inputs_ia, labels=labels, use_cache=False)
            assert tr_out.loss is not None and torch.isfinite(tr_out.loss)
            tr_out.loss.backward()
            for grad in (model.thinker.audio_tower.proj.weight.grad, model.thinker.model.layers[0].self_attn.q_proj.weight.grad):
                assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum().item()) > 0.0
        model.thinker.zero_grad(set_to_none=True)

        model.thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        gc_recipe = [
            TokenSelectPruner(site="vision.layer.7.block", keep_ratio=0.75),
            TokenSelectPruner(site="audio.layer.2.block", keep_ratio=0.75),
            FastVPruner(prune_layer=2, keep_ratio=0.75, target_modality=("audio", "vision")),
        ]
        with omnispeed.apply(model, gc_recipe, workload="train"):
            tr_gc = model(**inputs_ia, labels=labels, use_cache=False)
            assert tr_gc.loss is not None and torch.isfinite(tr_gc.loss)
            tr_gc.loss.backward()
            for grad in (
                model.thinker.visual.merger.mlp[0].weight.grad,
                model.thinker.audio_tower.proj.weight.grad,
                model.thinker.model.layers[0].self_attn.q_proj.weight.grad,
            ):
                assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum().item()) > 0.0
        model.thinker.zero_grad(set_to_none=True)
    finally:
        model.thinker.gradient_checkpointing_disable()
        model.thinker.eval()


def test_qwen25_omni_streaming_multichunk_prefill_decode_and_kv_prune(qwen25_omni_bundle: dict[str, Any]) -> None:
    dev = qwen25_omni_bundle["dev"]
    model = qwen25_omni_bundle["model"]
    processor = qwen25_omni_bundle["processor"]

    @dataclass
    class _StreamingSinkWindowKVPruner(Compressor):
        site: str = "llm.layer.12.attn"
        sink_tokens: int = 8
        window_tokens: int = 32

        def bindings(self, spec: object) -> Sequence[SiteBinding]:
            del spec
            return (SiteBinding(site=self.site, phases=PREFILL_ONLY, timing="post", declared_effects=(ActionEffectSpec(action_kind="kv_prune", target="kv_cache"),)),)

        def on_post_site(self, ctx: SiteContext) -> KVPrune | None:
            if not ctx.has_cache:
                return None
            cur_kv = ctx.layer_kv_length(int(self.site.split(".")[2]))
            if cur_kv <= self.sink_tokens + self.window_tokens:
                return None
            d = ctx.hidden.device
            keep = torch.cat([torch.arange(0, self.sink_tokens, dtype=torch.int64, device=d), torch.arange(cur_kv - self.window_tokens, cur_kv, dtype=torch.int64, device=d)], dim=0)
            return KVPrune.evict(keep, timing="post_prefill")

    def _make_chunk(freq: float, shift: int, text: str, with_tpl: bool) -> dict[str, object]:
        frames = [Image.new("RGB", (168, 168), ((50 + 40 * (i + shift)) % 255, (100 + 25 * shift) % 255, (200 - 30 * i) % 255)) for i in range(4)]
        wav = make_sine_wave(32000, freq=freq).numpy()
        prompt = (
            processor.apply_chat_template([{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": text}]}], add_generation_prompt=False, tokenize=False)
            if with_tpl
            else f"<|vision_bos|><|VIDEO|><|vision_eos|>{text}"
        )
        raw = processor(text=[prompt], videos=[frames], audio=[wav], return_tensors="pt", padding=True, use_audio_in_video=True)
        out: dict[str, object] = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in raw.items()}
        out["use_audio_in_video"] = True
        return out

    vis_calls = aud_calls = 0

    def _inc_vis(*_a: object) -> None:
        nonlocal vis_calls
        vis_calls += 1

    def _inc_aud(*_a: object) -> None:
        nonlocal aud_calls
        aud_calls += 1

    hv = model.thinker.visual.patch_embed.register_forward_pre_hook(_inc_vis)
    ha = model.thinker.audio_tower.conv1.register_forward_pre_hook(_inc_aud)
    try:
        c0 = _make_chunk(440.0, 0, "Chunk 0.", True)
        c1 = _make_chunk(520.0, 1, "Chunk 1.", False)
        c2 = _make_chunk(660.0, 2, "Chunk 2.", False)
        lens = [int(c["input_ids"].shape[1]) for c in (c0, c1, c2)]  # type: ignore[union-attr]
        with torch.no_grad():
            base_c0 = model.thinker(**c0, use_cache=False).logits  # type: ignore[arg-type]

        stream_events: list[str] = []
        seen_stream_idx: list[int] = []
        seen_media_mins: list[int] = []
        seen_chunk_mins: list[int] = []

        @dataclass
        class _StreamMetaProbe(Compressor):
            def bindings(self, spec: object) -> Sequence[SiteBinding]:
                del spec
                return (SiteBinding(site="llm.layer.0.block", phases=PREFILL_ONLY, timing="pre", mode="read_only"),)

            def on_request_start(self, ctx: object) -> None:
                stream_events.append("start")
                ctx.state_for(self)["n_chunks"] = 0  # type: ignore[attr-defined]

            def on_pre_site(self, ctx: SiteContext) -> None:
                ctx.state["n_chunks"] = int(ctx.state.get("n_chunks", 0)) + 1
                seen_stream_idx.append(ctx.stream_chunk_idx)
                m_t = ctx.modality_map.media_id
                seen_media_mins.append(int(m_t[m_t >= 0].min().item()))
                seen_chunk_mins.append(int(ctx.modality_map.chunk_id.min().item()))

            def on_request_end(self, ctx: object) -> None:
                stream_events.append(f"end:{ctx.state_for(self).get('n_chunks', 0)}")  # type: ignore[attr-defined]

        stream_recipe = [
            TokenSelectPruner(site="audio.layer.4.block", timing="post", keep_ratio=0.75),
            TokenSelectPruner(site="projector", timing="post", keep_ratio=0.5),
            TokenSelectPruner(site="projector_audio", timing="post", keep_ratio=0.75),
            MWOPCompressor(heads={2: (0, 1)}, phases=INFER_ALL),
            _StreamingSinkWindowKVPruner(site="llm.layer.12.attn", sink_tokens=8, window_tokens=32),
            _StreamMetaProbe(),
        ]
        with omnispeed.apply(model, stream_recipe, cache_mode="dynamic") as rt:
            cache = rt.create_cache(raw_q_len=lens[0], hf_compatible=True)
            exp_clk = 0
            prev_delta: int | None = None
            with rt.streaming_session(cache):
                for chk, lk in zip((c0, c1, c2), lens):
                    vis_calls = aud_calls = 0
                    with torch.no_grad(), rt.phase_scope("prefill"):
                        out_p = model(**chk, past_key_values=cache, use_cache=True)  # type: ignore[arg-type]
                    exp_clk += lk
                    assert vis_calls == 1 and aud_calls == 1
                    assert cache.logical_clock == exp_clk and torch.isfinite(out_p.logits).all()
                    assert cache.layer_length(12) == 40 and cache.layer_length(0) > 40
                    cur_delta = int(cache.rope_deltas.reshape(-1)[0].item())
                    if prev_delta is not None:
                        assert cur_delta < prev_delta
                    prev_delta = cur_delta

                    nxt = out_p.logits[:, -1:, :].argmax(dim=-1)
                    dec_outs: list[torch.Tensor] = []
                    with cuda_zero_sync_guard(immediate=True), torch.no_grad(), rt.phase_scope("decode"):
                        for _ in range(2):
                            od = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                            exp_clk += 1
                            dec_outs.append(od.logits)
                            nxt = od.logits[:, -1:, :].argmax(dim=-1)
                    assert cache.logical_clock == exp_clk and cache.layer_length(12) == 42
                    assert all(torch.isfinite(x).all() for x in dec_outs)
                assert stream_events == ["start"]
            assert stream_events == ["start", "end:3"]
            assert seen_stream_idx == [0, 1, 2]
            assert seen_media_mins[0] == 0 and seen_media_mins[1] > seen_media_mins[0] and seen_media_mins[2] > seen_media_mins[1]
            assert seen_chunk_mins[0] == 0 and seen_chunk_mins[1] > seen_chunk_mins[0] and seen_chunk_mins[2] > seen_chunk_mins[1]
            assert rt.stats["stream_chunks_processed"] == 3 and rt.stats["requests_completed"] == 1

        # Strict 0-sync Prefill verification without the host-inspecting probe:
        with omnispeed.apply(model, stream_recipe[:-1], cache_mode="dynamic") as rt_z:
            c_z = rt_z.create_cache(raw_q_len=lens[0], hf_compatible=True)
            with rt_z.streaming_session(c_z):
                for chk in (c0, c1):
                    with cuda_zero_sync_guard(rt_z), torch.no_grad(), rt_z.phase_scope("prefill"):
                        _ = model(**chk, past_key_values=c_z, use_cache=True)  # type: ignore[arg-type]

        # Built-in `SnapKVPruner` across 2 warm-cache AV Prefill chunks + Decode:
        with omnispeed.apply(
            model,
            [
                TokenSelectPruner(site="projector", timing="post", keep_ratio=0.5),
                SnapKVPruner(site="llm.layer.14.attn", max_capacity_prompt=48, window_size=8, kernel_size=3, min_keep=8),
            ],
            cache_mode="dynamic",
        ) as rt_s:
            cache_s = rt_s.create_cache(raw_q_len=lens[0], hf_compatible=True)
            with torch.no_grad():
                with rt_s.phase_scope("prefill"):
                    out_s0 = model(**c0, past_key_values=cache_s, use_cache=True)  # type: ignore[arg-type]
                with rt_s.phase_scope("prefill"):
                    out_s1 = model(**c1, past_key_values=cache_s, use_cache=True)  # type: ignore[arg-type]
                assert torch.isfinite(out_s0.logits).all() and torch.isfinite(out_s1.logits).all()
                assert cache_s.layer_length(14) == 48 and cache_s.layer_length(0) > 200
                with rt_s.phase_scope("decode"):
                    out_sd = model(input_ids=out_s1.logits[:, -1:, :].argmax(dim=-1), past_key_values=cache_s, use_cache=True)
                assert torch.isfinite(out_sd.logits).all() and cache_s.layer_length(14) == 49

        with torch.no_grad():
            assert float((model.thinker(**c0, use_cache=False).logits - base_c0).abs().max().item()) == 0.0  # type: ignore[arg-type]
    finally:
        hv.remove()
        ha.remove()
