# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU end-to-end contract suite for `Qwen2.5-VL-3B-Instruct`."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch

Image = pytest.importorskip("PIL.Image")

from conftest import cuda_zero_sync_guard, make_quadrant_image, release_cuda_model, resolve_checkpoint_dir
import omnispeed
from omnispeed.backbones._loop_runner import configure_hf_loop
from omnispeed.compressors import (
    AttnMassProbe,
    BifocalPruner,
    BlockDropSkip,
    FastVPruner,
    HiddenStatsProbe,
    LowRankFFNReplace,
    MWOPCompressor,
    ShortVSkip,
    SnapKVPruner,
    ToMePruner,
    TokenMergePruner,
    TokenSelectPruner,
    WeightQuantCompressor,
    WindowAttentionReplace,
)
from omnispeed.core import ConfigValidationError, INFER_ALL, PREFILL_ONLY, UnsupportedGenerationModeError

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def qwen25_bundle() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for @pytest.mark.gpu Qwen2.5-VL tests.")
    ckpt = resolve_checkpoint_dir("QWEN25_VL_3B_PATH", "Qwen2.5-VL-3B-Instruct")
    if ckpt is None:
        pytest.skip("QWEN25_VL_3B_PATH is not configured or directory does not exist.")

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(ckpt),
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(str(ckpt), local_files_only=True)

    img = make_quadrant_image(224)
    messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Name the top-left and bottom-right colors in five words."}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = dict(processor(text=[prompt], images=[img], return_tensors="pt").to("cuda:0"))
    with torch.inference_mode():
        native_out = model.generate(**inputs, min_new_tokens=6, max_new_tokens=6, do_sample=False)
    try:
        yield model, processor, inputs, native_out
    finally:
        release_cuda_model(model)


def test_qwen25_vl_noop_full_keep_chain_shift_labels_zero_sync_and_restore(qwen25_bundle: Any) -> None:
    model, _, inputs, native_out = qwen25_bundle
    orig_sig = inspect.signature(model.forward)
    max_new = 6

    with torch.inference_mode(), omnispeed.apply(model, []) as rt_noop:
        assert rt_noop.plan.is_noop
        assert torch.equal(model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False), native_out)

    id_recipe = [
        TokenSelectPruner(site="vision.layer[7].block", keep_ratio=1.0, target_modality="vision"),
        TokenSelectPruner(site="llm.layer[4].block", keep_ratio=1.0, target_modality="vision"),
    ]
    for c_mode in ("dynamic", "static"):
        with torch.inference_mode(), omnispeed.apply(
            model, id_recipe, cache_mode=c_mode, max_cache_len=256 if c_mode == "static" else None, debug_checks=True
        ):
            assert inspect.signature(model.forward) == orig_sig
            assert torch.equal(model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False), native_out)

    image_token_id = int(model.config.image_token_id)
    l0 = int(inputs["input_ids"].shape[1])
    is_img = inputs["input_ids"][0] == image_token_id
    g0 = int(is_img.sum().item())
    n_text = l0 - g0
    last_img_pos = int(torch.nonzero(is_img, as_tuple=False)[-1].item())

    chain_recipe = [
        TokenSelectPruner(site="vision.layer[7].block", keep_tokens=32 * 4, target_modality="vision"),
        TokenMergePruner(site="projector", merge_factor=2, position_policy="last_source", target_modality="vision"),
        TokenSelectPruner(site="llm.layer[10].block", keep_tokens=8, target_modality="vision"),
        BlockDropSkip(site="llm.layer[18].block", token_scope="vision", kv_mode="drop", phases=INFER_ALL),
        BlockDropSkip(site="llm.layer[24].block", token_scope="all", kv_mode="drop", phases=INFER_ALL),
    ]
    with torch.inference_mode():
        with omnispeed.apply(model, chain_recipe, cache_mode="static", max_cache_len=256, debug_checks=True) as rt_sta:
            comp_sta = model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False)
            assert rt_sta.stats["layer_kv_lengths"][24] == 0

        rt = omnispeed.apply(model, chain_recipe, cache_mode="dynamic", debug_checks=True)
        try:
            assert inspect.signature(model.forward) == orig_sig
            img_feats = model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
            assert len(img_feats) == 1 and int(img_feats[0].shape[0]) == 16

            comp_out = model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False)
            assert comp_out.shape == (1, l0 + max_new) and torch.equal(comp_out, comp_sta)

            decode_appends = max_new - 1
            kv_lens = rt.stats["layer_kv_lengths"]
            assert len(kv_lens) == 36
            for idx in range(0, 11):
                assert kv_lens[idx] == n_text + 16 + decode_appends
            for idx in (*range(11, 18), *range(19, 24), *range(25, 36)):
                assert kv_lens[idx] == n_text + 8 + decode_appends
            assert kv_lens[18] == n_text + decode_appends and kv_lens[24] == 0
            assert rt.stats["logical_clock"] == l0 + decode_appends

            labels = torch.full_like(inputs["input_ids"], -100)
            labels[:, last_img_pos + 1] = inputs["input_ids"][:, last_img_pos + 1]
            labels[:, -2:] = inputs["input_ids"][:, -2:]
            loss_out = model(**inputs, labels=labels, use_cache=False)
            assert loss_out.loss is not None and torch.isfinite(loss_out.loss)

            bad_mask = inputs["attention_mask"].clone()
            bad_mask[:, 1] = 0
            with pytest.raises(ConfigValidationError):
                model(**{**inputs, "attention_mask": bad_mask}, use_cache=False)
            with pytest.raises(UnsupportedGenerationModeError):
                model(**inputs, cu_seq_lens_q=torch.tensor([0, 4, l0], dtype=torch.int32, device=inputs["input_ids"].device), use_cache=False)

            cache_sync = rt.create_cache(raw_q_len=l0, max_new_tokens=4, hf_compatible=True)
            with cuda_zero_sync_guard(rt):
                with rt.phase_scope("prefill"):
                    out_prefill = model(**inputs, past_key_values=cache_sync, use_cache=True)
                next_tok = out_prefill.logits[:, -1:, :].argmax(dim=-1)
                with rt.phase_scope("decode"):
                    _ = model(input_ids=next_tok, past_key_values=cache_sync, use_cache=True)
        finally:
            rt.remove()

    assert inspect.signature(model.forward) == orig_sig and "_omnispeed_runtime" not in model.__dict__
    with torch.inference_mode():
        assert torch.equal(model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False), native_out)


def test_qwen25_vl_mwop_shortv_parity_and_flagship_combo_zero_sync(qwen25_bundle: Any) -> None:
    model, _, inputs, native_out = qwen25_bundle
    max_new = 6
    l0 = int(inputs["input_ids"].shape[1])
    g0 = int((inputs["input_ids"][0] == int(model.config.image_token_id)).sum().item())
    n_text = l0 - g0

    mwop_shortv_recipe = [
        MWOPCompressor(
            prefill_config={
                "heads": {2: [0, 1]}, "v2v": {4: [2, 3]}, "t2v": {6: [0, 4]}, "t2t": {8: [1]},
                "ffn_vision": {10: list(range(256))}, "ffn_text": {10: list(range(256, 384))},
            },
            decode_config={"heads": {2: [0]}, "t2v": {6: [0]}, "ffn_text": {10: list(range(128))}},
        ),
        ShortVSkip(replaced_layers=(20, 21), target="block", token_scope="vision", kv_mode="keep", phases=PREFILL_ONLY),
    ]
    with torch.inference_mode():
        with omnispeed.apply(model, mwop_shortv_recipe, prefer_ref=True, debug_checks=True) as rt_ref:
            c_ref = rt_ref.create_cache(raw_q_len=l0, max_new_tokens=4, hf_compatible=True)
            rt_ref.begin_prefill()
            logits_ref_p = model(**inputs, past_key_values=c_ref, use_cache=True).logits[:, -1:, :].float()
            tok1 = logits_ref_p.argmax(dim=-1)
            rt_ref.begin_decode()
            logits_ref_d = model(input_ids=tok1, past_key_values=c_ref, use_cache=True).logits[:, -1:, :].float()

        with omnispeed.apply(model, mwop_shortv_recipe, prefer_ref=False, debug_checks=True) as rt_acc:
            c_acc = rt_acc.create_cache(raw_q_len=l0, max_new_tokens=4, hf_compatible=True)
            rt_acc.begin_prefill()
            logits_acc_p = model(**inputs, past_key_values=c_acc, use_cache=True).logits[:, -1:, :].float()
            assert c_acc.layer_length(20) == l0 and c_acc.layer_length(21) == l0
            rt_acc.begin_decode()
            logits_acc_d = model(input_ids=tok1, past_key_values=c_acc, use_cache=True).logits[:, -1:, :].float()

        assert torch.equal(logits_ref_p.argmax(dim=-1), logits_acc_p.argmax(dim=-1))
        assert torch.equal(logits_ref_d.argmax(dim=-1), logits_acc_d.argmax(dim=-1))
        assert torch.nn.functional.cosine_similarity(logits_ref_p.view(1, -1), logits_acc_p.view(1, -1)).item() > 0.9995
        assert torch.nn.functional.cosine_similarity(logits_ref_d.view(1, -1), logits_acc_d.view(1, -1)).item() > 0.9995
        assert torch.allclose(logits_ref_p, logits_acc_p, atol=0.35, rtol=3e-2)
        assert torch.allclose(logits_ref_d, logits_acc_d, atol=0.35, rtol=3e-2)

        flagship = [
            BifocalPruner(s1_frac=0.5, vit_block=-1, respool=True, respool_pos=True, s1_merge="near"),
            MWOPCompressor(
                prefill_config={"heads": {2: [0, 1]}, "t2v": {6: [0, 2]}, "ffn_vision": {10: list(range(128))}},
                decode_config={"t2v": {6: [0]}, "ffn_text": {10: list(range(64))}},
            ),
            FastVPruner(prune_layer=4, keep_tokens=16, target_modality="vision"),
            BlockDropSkip(site="llm.layer[16].block", token_scope="vision", kv_mode="drop", phases=INFER_ALL),
            ShortVSkip(replaced_layers=(18,), target="block", token_scope="vision", kv_mode="keep", phases=PREFILL_ONLY),
            SnapKVPruner(site="llm.layer[24].attn", max_capacity_prompt=n_text + 8, window_size=8, kernel_size=3, min_keep=8),
            HiddenStatsProbe(site="llm.layer[4].block"),
            AttnMassProbe(site="vision.layer[-1].block"),
        ]
        with omnispeed.apply(model, flagship, cache_mode="static", max_cache_len=256, debug_checks=True):
            logits_sta = model(**inputs, use_cache=True).logits[:, -1:, :].float()
            assert model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False).shape == (1, l0 + max_new)

        with omnispeed.apply(model, flagship, cache_mode="dynamic", debug_checks=True) as rt_flag:
            img_feats = model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
            assert len(img_feats) == 1 and int(img_feats[0].shape[0]) == g0 // 2
            logits_dyn = model(**inputs, use_cache=True).logits[:, -1:, :].float()
            assert torch.nn.functional.cosine_similarity(logits_sta.view(1, -1), logits_dyn.view(1, -1)).item() > 0.9995
            assert model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False).shape == (1, l0 + max_new)
            kv_f = rt_flag.stats["layer_kv_lengths"]
            dec_app = max_new - 1
            assert kv_f[0] > kv_f[5] == n_text + 16 + dec_app
            assert kv_f[16] == n_text + dec_app and kv_f[18] == n_text + 16 + dec_app and kv_f[24] == n_text + 8 + dec_app
            assert "hidden_stats/llm.layer.4.block:post" in rt_flag.results
            assert "attn_mass/vision.layer.31.block" in rt_flag.results

            c_sync = rt_flag.create_cache(raw_q_len=l0, max_new_tokens=4, hf_compatible=True)
            with cuda_zero_sync_guard(rt_flag):
                with rt_flag.phase_scope("prefill"):
                    p_out = model(**inputs, past_key_values=c_sync, use_cache=True)
                ntok = p_out.logits[:, -1:, :].argmax(dim=-1)
                with rt_flag.phase_scope("decode"):
                    _ = model(input_ids=ntok, past_key_values=c_sync, use_cache=True)

        assert torch.equal(model.generate(**inputs, min_new_tokens=max_new, max_new_tokens=max_new, do_sample=False), native_out)


def test_qwen25_vl_batched_isolation_multimodal_warm_cache_zero_sync(qwen25_bundle: Any) -> None:
    model, processor, inputs, _ = qwen25_bundle
    image = make_quadrant_image(224)
    alt_img = make_quadrant_image(280)
    prompt_text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Name the top-left and bottom-right colors in five words."}]}], tokenize=False, add_generation_prompt=True)
    prompt_txt_only = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "What is 2 + 2? Reply with one digit."}]}], tokenize=False, add_generation_prompt=True)
    prompt_alt = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": alt_img}, {"type": "text", "text": "Give a detailed description of all four colors and corners in this picture."}]}], tokenize=False, add_generation_prompt=True)

    orig_side = processor.tokenizer.padding_side
    try:
        processor.tokenizer.padding_side = "left"
        single_txt_in = processor(text=[prompt_txt_only], padding=True, return_tensors="pt").to("cuda")
        batch_mix_a = processor(text=[prompt_text, prompt_txt_only], images=[image], padding=True, return_tensors="pt").to("cuda")
        batch_mix_b = processor(text=[prompt_alt, prompt_txt_only], images=[alt_img], padding=True, return_tensors="pt").to("cuda")
        processor.tokenizer.padding_side = "right"
        batch_mix_r = processor(text=[prompt_text, prompt_txt_only], images=[image], padding=True, return_tensors="pt").to("cuda")
        processor.tokenizer.padding_side = "left"

        iso_recipe = [
            BifocalPruner(s1_frac=0.5, vit_block=-1, respool=True, respool_pos=True, s1_merge="near"),
            FastVPruner(prune_layer=2, keep_tokens=16, target_modality="vision"),
            MWOPCompressor(prefill_config={"t2v": {6: [0, 1]}}, decode_config={"t2v": {6: [0]}}),
            BlockDropSkip(site="llm.layer[16].block", token_scope="vision", kv_mode="drop", phases=INFER_ALL),
            ShortVSkip(replaced_layers=(18,), target="block", token_scope="vision", kv_mode="keep", phases=PREFILL_ONLY),
        ]
        with torch.inference_mode():
            with omnispeed.apply(model, iso_recipe, cache_mode="dynamic", debug_checks=True) as rt_iso:
                gen_s0 = model.generate(**inputs, min_new_tokens=4, max_new_tokens=4, do_sample=False)
                gen_s1 = model.generate(**single_txt_in, min_new_tokens=4, max_new_tokens=4, do_sample=False)
                gen_a = model.generate(**batch_mix_a, min_new_tokens=4, max_new_tokens=4, do_sample=False)
                gen_b = model.generate(**batch_mix_b, min_new_tokens=4, max_new_tokens=4, do_sample=False)
                gen_r = model.generate(**batch_mix_r, min_new_tokens=4, max_new_tokens=4, do_sample=False)
                assert torch.equal(gen_a[0, -4:], gen_s0[0, -4:]) and torch.equal(gen_a[1, -4:], gen_s1[0, -4:])
                assert torch.equal(gen_b[1, -4:], gen_s1[0, -4:])
                assert torch.equal(gen_r[0, -4:], gen_s0[0, -4:]) and torch.equal(gen_r[1, -4:], gen_s1[0, -4:])

                c_b2 = rt_iso.create_cache(raw_q_len=int(batch_mix_a["input_ids"].shape[1]), max_new_tokens=3, hf_compatible=True)
                with cuda_zero_sync_guard(rt_iso):
                    with rt_iso.phase_scope("prefill"):
                        p_b2 = model(**batch_mix_a, past_key_values=c_b2, use_cache=True)
                    with rt_iso.phase_scope("decode"):
                        _ = model(input_ids=p_b2.logits[:, -1:, :].argmax(dim=-1), past_key_values=c_b2, use_cache=True)

            # Multi-image + video + ToMe/Restore + multi-turn warm-cache prefill/decode zero-sync:
            vid_frames = [image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
            prompt_mm = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "image", "image": alt_img}, {"type": "video", "video": vid_frames}, {"type": "text", "text": "Compare the two images and the short video clip concisely."}]}],
                tokenize=False, add_generation_prompt=True,
            )
            mm_inputs = processor(text=[prompt_mm], images=[image, alt_img], videos=[vid_frames], fps=2.0, padding=True, return_tensors="pt").to("cuda")
            assert int(mm_inputs["image_grid_thw"].shape[0]) == 2 and int(mm_inputs["video_grid_thw"][0, 0].item()) >= 2

            tome_mm_recipe = [
                ToMePruner(merge_site="vision.layer.7.block", restore_site="projector", keep_ratio=0.5),
                FastVPruner(prune_layer=2, keep_ratio=0.5, target_modality="vision"),
                FastVPruner(prune_layer=6, keep_ratio=0.5, target_modality="video"),
                MWOPCompressor(
                    prefill_config={"t2v": {10: [0, 1]}, "ffn_vision": {12: list(range(64))}, "ffn_text": {12: list(range(64, 128))}},
                    decode_config={"t2v": {10: [0]}, "ffn_text": {12: list(range(64))}},
                ),
                SnapKVPruner(site="llm.layer[20].attn", keep_ratio=0.75, window_size=4, kernel_size=3, min_keep=8),
            ]
            with omnispeed.apply(model, tome_mm_recipe, cache_mode="dynamic", debug_checks=True) as rt_mm:
                vid_feats = model.get_video_features(mm_inputs["pixel_values_videos"], mm_inputs["video_grid_thw"])
                exp_vid = int((mm_inputs["video_grid_thw"][0].prod().item()) // int(model.model.visual.spatial_merge_unit))
                assert len(vid_feats) == 1 and int(vid_feats[0].shape[0]) == exp_vid
                assert model.generate(**mm_inputs, min_new_tokens=3, max_new_tokens=3, do_sample=False).shape == (1, int(mm_inputs["input_ids"].shape[1]) + 3)

                mm_l0 = int(mm_inputs["input_ids"].shape[1])
                warm_pkv = rt_mm.create_cache(raw_q_len=mm_l0 + 16, max_new_tokens=8, hf_compatible=True)
                turn2_toks = processor.tokenizer(" Now summarize in three words.", return_tensors="pt")["input_ids"].to("cuda")
                with cuda_zero_sync_guard(rt_mm):
                    with rt_mm.phase_scope("prefill"):
                        t1_out = model(**mm_inputs, past_key_values=warm_pkv, use_cache=True)
                    with rt_mm.phase_scope("decode"):
                        _ = model(input_ids=t1_out.logits[:, -1:, :].argmax(dim=-1), past_key_values=warm_pkv, use_cache=True)
                    assert warm_pkv.logical_clock == mm_l0 + 1
                    with rt_mm.phase_scope("prefill"):
                        t2_out = model(input_ids=turn2_toks, past_key_values=warm_pkv, use_cache=True)
                    with rt_mm.phase_scope("decode"):
                        d2_out = model(input_ids=t2_out.logits[:, -1:, :].argmax(dim=-1), past_key_values=warm_pkv, use_cache=True)
                    assert warm_pkv.logical_clock == mm_l0 + 1 + int(turn2_toks.shape[1]) + 1
                assert warm_pkv._had_vis_sample is not None and bool(warm_pkv._had_vis_sample[0])
                assert bool(torch.isfinite(d2_out.logits).all())
    finally:
        processor.tokenizer.padding_side = orig_side


def test_qwen25_vl_train_gc_parity_and_accel_zero_sync(qwen25_bundle: Any) -> None:
    model, processor, inputs, native_out = qwen25_bundle
    grad_img = Image.new("RGB", (224, 224))
    g_pix = grad_img.load()
    assert g_pix is not None
    for gy in range(224):
        for gx in range(224):
            g_pix[gx, gy] = ((gx * 5 + gy * 3) % 256, (gx * 11 + 40) % 256, (gy * 7 + 90) % 256)
    grad_vid = [grad_img, grad_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    long_txt = " ".join(["Analyze token layout invariants carefully."] * 32)
    tr_p_long = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": long_txt}]}], tokenize=False, add_generation_prompt=True)
    tr_p_mm = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": grad_img}, {"type": "video", "video": grad_vid}, {"type": "text", "text": "Describe the gradient."}]}], tokenize=False, add_generation_prompt=True)

    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "right"
    tr_batch = processor(text=[tr_p_long, tr_p_mm], images=[grad_img], videos=[grad_vid], fps=2.0, padding=True, return_tensors="pt").to("cuda")
    tr_labels = tr_batch["input_ids"].clone()
    tr_labels[tr_batch["attention_mask"] == 0] = -100
    for b_i in range(2):
        val_len = int(tr_batch["attention_mask"][b_i].sum().item())
        tr_labels[b_i, : max(0, val_len - 3)] = -100

    gc_recipe = [
        ToMePruner(merge_site="vision.layer.7.block", restore_site="projector", keep_ratio=0.5),
        TokenSelectPruner(site="llm.layer.2.block", keep_ratio=0.5, target_modality="multimodal"),
        MWOPCompressor(ffn_vision={4: list(range(64))}, ffn_text={4: list(range(64, 128))}, phases=("train",)),
    ]
    probe_params = [
        ("merger", model.model.visual.merger.mlp[0].weight),
        ("vis_0", model.model.visual.blocks[0].mlp.down_proj.weight),
        ("llm_0", model.model.language_model.layers[0].mlp.down_proj.weight),
        ("llm_4", model.model.language_model.layers[4].mlp.down_proj.weight),
    ]
    orig_req_grads = [(p, p.requires_grad) for p in model.parameters()]
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        for _, p in probe_params:
            p.requires_grad_(True)
        model.model.visual.patch_embed.proj.weight.requires_grad_(True)
        model.train()

        with omnispeed.apply(model, gc_recipe, workload="train", prefer_ref=True, debug_checks=True) as rt_gc:
            model.gradient_checkpointing_disable()
            model.zero_grad(set_to_none=True)
            rt_gc.train_step_start(1)
            stale_cu = torch.tensor([0, int(tr_batch["input_ids"].shape[1])], dtype=torch.int32, device="cuda")
            loss_ref = model(**tr_batch, labels=tr_labels, cu_seq_lens_q=stale_cu, use_cache=False).loss
            assert loss_ref is not None and torch.isfinite(loss_ref)
            loss_ref.backward()
            rt_gc.before_optimizer_step()
            rt_gc.after_optimizer_step()
            ref_grads = {k: p.grad.detach().float().clone() for k, p in probe_params if p.grad is not None}
            assert len(ref_grads) == len(probe_params)

            model.gradient_checkpointing_enable()
            model.zero_grad(set_to_none=True)
            loss_ckpt = model(**tr_batch, labels=tr_labels, use_cache=False).loss
            assert loss_ckpt is not None and torch.allclose(loss_ckpt.float(), loss_ref.float(), atol=1e-4)
            loss_ckpt.backward()
            rt_gc.before_optimizer_step()
            for k, p in probe_params:
                assert p.grad is not None and not torch.isnan(p.grad).any()
                g_f = p.grad.float()
                assert torch.allclose(g_f.norm(), ref_grads[k].norm(), rtol=2e-3, atol=1e-4)
                diff_g = (g_f - ref_grads[k]).abs()
                outlier_rate = float((diff_g > (5e-2 + 5e-2 * ref_grads[k].abs())).float().mean().item())
                assert float(diff_g.max().item()) <= 0.35 and outlier_rate < 1e-5
                assert torch.nn.functional.cosine_similarity(g_f.reshape(1, -1), ref_grads[k].reshape(1, -1)).item() > 0.9998

        with omnispeed.apply(model, gc_recipe, workload="train", prefer_ref=False, debug_checks=True) as rt_tr_sync:
            model.gradient_checkpointing_enable()
            model.zero_grad(set_to_none=True)
            with cuda_zero_sync_guard(rt_tr_sync):
                loss_acc_gc = model(**tr_batch, labels=tr_labels, use_cache=False).loss
                assert loss_acc_gc is not None
                loss_acc_gc.backward()
            rt_tr_sync.before_optimizer_step()
            assert bool(torch.isfinite(loss_acc_gc))
            for _, p in probe_params:
                assert p.grad is not None and bool(torch.isfinite(p.grad).all())
    finally:
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        model.eval()
        for p, rg in orig_req_grads:
            p.requires_grad_(rg)
        processor.tokenizer.padding_side = orig_side

    with torch.inference_mode():
        assert torch.equal(model.generate(**inputs, min_new_tokens=6, max_new_tokens=6, do_sample=False), native_out)


def test_qwen25_vl_decode_graph_bucket_tail_noise_and_four_action_zero_sync(qwen25_bundle: Any) -> None:
    model, processor, inputs, _ = qwen25_bundle
    in_len = int(inputs["input_ids"].shape[1])

    img_q = make_quadrant_image(224)
    cross_prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": img_q}, {"type": "text", "text": " ".join(["Name the four quadrant colors accurately."] * 10)}]}],
        tokenize=False, add_generation_prompt=True,
    )
    cross_inputs = dict(processor(text=[cross_prompt], images=[img_q], return_tensors="pt").to("cuda:0"))
    cross_in_len = int(cross_inputs["input_ids"].shape[1])

    het_recipe = [
        BifocalPruner(s1_frac=0.5),
        BlockDropSkip(site="llm.layer[5,11].block", token_scope="all", kv_mode="drop", phases=INFER_ALL),
        SnapKVPruner(site="llm.layer[2,8].attn", max_capacity_prompt=96, window_size=8, min_keep=16),
    ]
    cross_bkt_tokens = 18
    with torch.inference_mode():
        with omnispeed.apply(model, het_recipe, cache_mode="dynamic"):
            dyn_tokens = model.generate(**cross_inputs, min_new_tokens=cross_bkt_tokens, max_new_tokens=cross_bkt_tokens, do_sample=False)

        with omnispeed.apply(model, het_recipe, decode_graph=True, fuse_projections=True, max_cache_len=512) as rt_dg:
            dg_req1 = model.generate(**cross_inputs, min_new_tokens=cross_bkt_tokens, max_new_tokens=cross_bkt_tokens, do_sample=False)
            runner = rt_dg._decode_graph_runner
            assert runner is not None and runner.capture_count >= 2
            caps_req1 = runner.capture_count
            k0_ptr_req1 = runner.k_pool[0].data_ptr()

            for kb, vb in zip(runner.k_pool, runner.v_pool):
                kb[:, 200:].fill_(1e4)
                vb[:, 200:].fill_(-1e4)
            pkv_noise = rt_dg.create_cache(raw_q_len=cross_in_len, max_new_tokens=8, hf_compatible=True)
            rt_dg.begin_generation_session()
            try:
                out_p = model(**cross_inputs, past_key_values=pkv_noise, use_cache=True)
                step1 = model(input_ids=out_p.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_noise, use_cache=True)
                for l_i in range(runner.num_layers):
                    u_l = pkv_noise.layer_length(l_i)
                    runner.k_pool[l_i][:, u_l + 2 : 256].fill_(1e4)
                    runner.v_pool[l_i][:, u_l + 2 : 256].fill_(1e4)
                step2 = model(input_ids=step1.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_noise, use_cache=True)
                tok3 = step2.logits[:, -1:, :].argmax(dim=-1)
            finally:
                rt_dg.end_generation_session(pkv_noise)

            dg_req2 = model.generate(**cross_inputs, min_new_tokens=cross_bkt_tokens, max_new_tokens=cross_bkt_tokens, do_sample=False)
            assert runner.k_pool[0].data_ptr() == k0_ptr_req1 and runner.capture_count == caps_req1

    assert torch.equal(dg_req1, dyn_tokens) and torch.equal(dg_req2, dyn_tokens)
    assert int(tok3[0, 0]) == int(dyn_tokens[0, cross_in_len + 2])

    # 4-action same-layer composition under strict zero-sync:
    four_action_recipe = [
        BifocalPruner(s1_frac=0.5),
        FastVPruner(prune_layer=2, keep_ratio=0.75),
        MWOPCompressor(heads={4: [0, 1]}, t2v={4: [2, 3]}, ffn_vision={4: list(range(0, 256))}, ffn_text={4: list(range(128, 384))}, phases=INFER_ALL),
        WindowAttentionReplace(site="llm.layer.4.attn", window_size=64, sink_size=4, heads=(4, 5, 6, 7)),
        WindowAttentionReplace(site="llm.layer.8.attn", window_size=64, sink_size=4, heads="all"),
        LowRankFFNReplace(site="llm.layer.6.ffn", rank=256, factor_mode="shared_in"),
        WeightQuantCompressor(layers=[0, 4, 6, 10], scheme="rtn_int4_g128", group_size=128),
    ]
    with torch.inference_mode():
        with omnispeed.apply(model, four_action_recipe, decode_graph=True, fuse_projections=True, max_cache_len=512) as rt_4a:
            pkv_4a = rt_4a.create_cache(raw_q_len=in_len, max_new_tokens=6, hf_compatible=True)
            rt_4a.begin_generation_session()
            try:
                with cuda_zero_sync_guard(rt_4a):
                    out_pf = model(**inputs, past_key_values=pkv_4a, use_cache=True)
                cur_t = model(input_ids=out_pf.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_4a, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                with cuda_zero_sync_guard(immediate=True):
                    for _ in range(3):
                        step_o = model(input_ids=cur_t, past_key_values=pkv_4a, use_cache=True)
                        cur_t = step_o.logits[:, -1:, :].argmax(dim=-1)
            finally:
                rt_4a.end_generation_session(pkv_4a)
            assert torch.isfinite(step_o.logits).all()


def test_qwen25_vl_calibrate_packed_1d_pool_lease_and_window_train(qwen25_bundle: Any) -> None:
    model, processor, inputs, native_baseline = qwen25_bundle
    in_len = int(inputs["input_ids"].shape[1])

    img_a = make_quadrant_image(224)
    cross_prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": img_a}, {"type": "text", "text": " ".join(["Name the four quadrant colors accurately."] * 10)}]}],
        tokenize=False, add_generation_prompt=True,
    )
    cross_inputs = dict(processor(text=[cross_prompt], images=[img_a], return_tensors="pt").to("cuda:0"))
    cross_in_len = int(cross_inputs["input_ids"].shape[1])

    with torch.inference_mode():
        with omnispeed.calibrate(
            model,
            [BifocalPruner(s1_frac=0.5), WeightQuantCompressor(layers=[0, 1], scheme="awq_lite", group_size=128)],
            [inputs], max_samples=1, fuse_projections=True, decode_graph=True,
        ) as rt_cal:
            assert rt_cal.stats["calibrated_samples"] == 1
            assert model.generate(**inputs, min_new_tokens=4, max_new_tokens=4, do_sample=False).shape == (1, in_len + 4)

        p_s = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}], tokenize=False, add_generation_prompt=True)
        p_m = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img_a}, {"type": "text", "text": "Name colors."}]}], tokenize=False, add_generation_prompt=True)
        orig_side = processor.tokenizer.padding_side
        processor.tokenizer.padding_side = "left"
        try:
            b2_in = processor(text=[p_s, p_m], images=[img_a], padding=True, return_tensors="pt").to("cuda")
        finally:
            processor.tokenizer.padding_side = orig_side
        b2_rec = [BifocalPruner(s1_frac=0.5), FastVPruner(prune_layer=2, keep_ratio=0.5)]
        with omnispeed.apply(model, b2_rec, llm_layout="padded_3d"):
            lg_pad = model(**b2_in, use_cache=False).logits[:, -1, :].float()
        with omnispeed.apply(model, b2_rec, llm_layout="packed_1d"):
            lg_pk = model(**b2_in, use_cache=False).logits[:, -1, :].float()
        assert bool((torch.nn.functional.cosine_similarity(lg_pk, lg_pad, dim=-1) > 0.9995).all())

        # `cache_A -> cache_B -> cache_A` pool lease + Warm-Cache Turn 2 Prefill -> Graph `source` resync:
        with omnispeed.apply(
            model,
            [BifocalPruner(s1_frac=0.5), WindowAttentionReplace(site="llm.layer.4.attn", window_size=48, sink_size=4, coord_mode="source")],
            decode_graph=True, max_cache_len=512,
        ) as rt_lease:
            pkv_ref = rt_lease.create_cache(raw_q_len=in_len, max_new_tokens=8, hf_compatible=True)
            with rt_lease.phase_scope("prefill"):
                t1_r = model(**inputs, past_key_values=pkv_ref, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            with rt_lease.phase_scope("decode"):
                t2_r = model(input_ids=t1_r, past_key_values=pkv_ref, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                out2_r = model(input_ids=t2_r, past_key_values=pkv_ref, use_cache=True)

            pkv_a = rt_lease.create_cache(raw_q_len=in_len, max_new_tokens=8, hf_compatible=True)
            pkv_b = rt_lease.create_cache(raw_q_len=cross_in_len, max_new_tokens=8, hf_compatible=True)
            with rt_lease.phase_scope("prefill"):
                t1_a = model(**inputs, past_key_values=pkv_a, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                t1_b = model(**cross_inputs, past_key_values=pkv_b, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            with rt_lease.phase_scope("decode"):
                t2_a = model(input_ids=t1_a, past_key_values=pkv_a, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                _ = model(input_ids=t1_b, past_key_values=pkv_b, use_cache=True)
                out2_a = model(input_ids=t2_a, past_key_values=pkv_a, use_cache=True)
            assert torch.equal(out2_a.logits, out2_r.logits)

            with rt_lease.phase_scope("prefill"):
                t_turn2 = model(input_ids=inputs["input_ids"][:, -4:], past_key_values=pkv_a, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            with rt_lease.phase_scope("decode"):
                out_t2 = model(input_ids=t_turn2, past_key_values=pkv_a, use_cache=True)
            assert torch.isfinite(out_t2.logits).all() and pkv_a._src_clk_samples == (pkv_a.logical_clock,)

    # `WindowAttentionReplace(coord_mode='slot')` backward safety:
    orig_req = [(p, p.requires_grad) for p in model.parameters()]
    l4_o = model.model.language_model.layers[4].self_attn.o_proj.weight
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        l4_o.requires_grad_(True)
        model.train()
        with omnispeed.apply(model, [WindowAttentionReplace(site="llm.layer.4.attn", window_size=32, coord_mode="slot")], workload="train"):
            lbl = inputs["input_ids"].clone()
            lbl[:, :-4] = -100
            tr_loss = model(**inputs, labels=lbl, use_cache=False).loss
            assert tr_loss is not None and torch.isfinite(tr_loss)
            tr_loss.backward()
            assert l4_o.grad is not None and torch.isfinite(l4_o.grad).all()
    finally:
        l4_o.grad = None
        for p, rg in orig_req:
            p.requires_grad_(rg)
        model.eval()

    with torch.inference_mode():
        assert torch.equal(model.generate(**inputs, min_new_tokens=6, max_new_tokens=6, do_sample=False), native_baseline)


def test_qwen25_vl_tier2_gpu_loop_end_to_end(qwen25_bundle: Any) -> None:
    """Real GPU (`Qwen2.5-VL-3B`) Tier-1/Tier-2 Loop: uniform fastpath, modality compaction, `B=2`, 0-sync, & train."""
    model, processor, _, _ = qwen25_bundle
    img = make_quadrant_image(224)
    p_mm = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Name colors."}]}], tokenize=False, add_generation_prompt=True)
    p_txt = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "2+2=?"}]}], tokenize=False, add_generation_prompt=True)
    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        inp_b1 = processor(text=[p_mm], images=[img], return_tensors="pt").to("cuda")
        inp_b2 = processor(text=[p_mm, p_txt], images=[img], padding=True, return_tensors="pt").to("cuda")
    finally:
        processor.tokenizer.padding_side = orig_side
    l_b1, l_b2 = int(inp_b1["input_ids"].shape[1]), int(inp_b2["input_ids"].shape[1])
    n_txt = l_b1 - int((inp_b1["input_ids"] == int(model.config.image_token_id)).sum().item())

    with torch.inference_mode():
        native_gen = model.generate(**inp_b1, min_new_tokens=3, max_new_tokens=3, do_sample=False)
        with configure_hf_loop(model, body_layers=(12, 13), num_rounds=2, exit_policy="uniform"):
            with omnispeed.apply(model, [], cache_mode="dynamic") as rt_u:
                gen_u = model.generate(**inp_b1, min_new_tokens=3, max_new_tokens=3, do_sample=False)
                assert gen_u.shape == (1, l_b1 + 3) and rt_u.stats["loop_round_query_lengths"] == [1, 1]
                with cuda_zero_sync_guard(rt_u):
                    c_u = rt_u.create_cache(raw_q_len=l_b2, hf_compatible=True)
                    with rt_u.phase_scope("prefill"):
                        out_u2 = model(**inp_b2, past_key_values=c_u, use_cache=True)
                    assert out_u2.logits.shape[:2] == (2, l_b2) and (12, 0) in rt_u.stats.get("loop_fastpath_rounds", [])
                    with rt_u.phase_scope("decode"):
                        assert model(input_ids=out_u2.logits[:, -1:, :].argmax(dim=-1), past_key_values=c_u, use_cache=True).logits.shape[:2] == (2, 1)

        with configure_hf_loop(model, body_layers=(12, 13), num_rounds=3, reinject_h0=True, h0_scale=0.05, exit_policy="modality", modality_exit_rounds={"vision": 0, "text": 2}):
            with omnispeed.apply(model, [], cache_mode="dynamic") as rt_mod:
                with cuda_zero_sync_guard(rt_mod):
                    c_m = rt_mod.create_cache(raw_q_len=l_b1, hf_compatible=True)
                    with rt_mod.phase_scope("prefill"):
                        out_mod = model(**inp_b1, past_key_values=c_m, use_cache=True)
                    assert rt_mod.stats["loop_round_query_lengths"] == [l_b1, n_txt, n_txt]
                    with rt_mod.phase_scope("decode"):
                        assert model(input_ids=out_mod.logits[:, -1:, :].argmax(dim=-1), past_key_values=c_m, use_cache=True).logits.shape[:2] == (1, 1)
                c_m2 = rt_mod.create_cache(raw_q_len=l_b2, hf_compatible=True)
                with rt_mod.phase_scope("prefill"):
                    assert model(**inp_b2, past_key_values=c_m2, use_cache=True).logits.shape[:2] == (2, l_b2)

        ex_t = torch.where(inp_b1["input_ids"] == int(model.config.image_token_id), 0, 2)
        with configure_hf_loop(model, body_layers=(12, 13), num_rounds=3, reinject_h0=True, h0_scale=0.05, exit_policy="tensor"):
            with omnispeed.apply(model, [], cache_mode="dynamic") as rt_ten:
                out_ten = model(**inp_b1, token_exit_depths=ex_t, use_cache=True)
                assert rt_ten.stats["loop_round_query_lengths"] == [l_b1, l_b1, l_b1]
                assert torch.nn.functional.cosine_similarity(out_mod.logits[:, -1].float(), out_ten.logits[:, -1].float(), dim=-1).item() > 0.9995

    orig_req = [(p, p.requires_grad) for p in model.parameters()]
    l12_q = model.model.language_model.layers[12].self_attn.q_proj.weight
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        l12_q.requires_grad_(True)
        model.train()
        labels_tr = torch.full_like(inp_b1["input_ids"], -100)
        labels_tr[:, -4:] = inp_b1["input_ids"][:, -4:]
        with configure_hf_loop(model, body_layers=(12, 13), num_rounds=2, exit_policy="modality", modality_exit_rounds={"vision": 0, "text": 1}):
            with omnispeed.apply(model, [], workload="train"):
                tr_out = model(**inp_b1, labels=labels_tr, use_cache=False)
                assert tr_out.loss is not None and torch.isfinite(tr_out.loss)
                tr_out.loss.backward()
                assert l12_q.grad is not None and torch.isfinite(l12_q.grad).all() and float(l12_q.grad.abs().sum().item()) > 0.0
    finally:
        l12_q.grad = None
        for p, rg in orig_req:
            p.requires_grad_(rg)
        model.eval()
    assert not hasattr(model.config, "omnispeed_loop")
    with torch.inference_mode():
        assert torch.equal(model.generate(**inp_b1, min_new_tokens=3, max_new_tokens=3, do_sample=False), native_gen)
