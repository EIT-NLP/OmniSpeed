# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU end-to-end contract suite for `llava-onevision-qwen2-0.5b-ov` (`grid_locked` SigLip & `-200` seam)."""

from __future__ import annotations

from typing import Any

import pytest
import torch

Image = pytest.importorskip("PIL.Image")

from conftest import cuda_zero_sync_guard, release_cuda_model, resolve_checkpoint_dir
import omnispeed
from omnispeed.compressors import (
    HiddenStatsProbe,
    MWOPCompressor,
    ToMePruner,
    TokenSelectPruner,
    WeightQuantCompressor,
)
from omnispeed.core import INFER_ALL
from omnispeed.integrations.llava_next import load_llava_onevision_model

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def llava_ov_bundle() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required.")
    ckpt = resolve_checkpoint_dir("LLAVA_OV_05B_PATH", "llava-onevision-qwen2-0.5b-ov")
    if ckpt is None:
        pytest.skip("llava-onevision-qwen2-0.5b-ov checkpoint directory not configured.")

    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.mm_utils import process_images, tokenizer_image_token

    dev = torch.device("cuda")
    tokenizer, model, image_processor = load_llava_onevision_model(
        ckpt, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2", device=dev
    )
    img1 = Image.new("RGB", (520, 360), (210, 70, 60))
    img2 = Image.new("RGB", (720, 720), (50, 140, 220))
    img_tensors = [
        t.to(device=dev, dtype=torch.bfloat16)
        for t in process_images([img1, img2], image_processor, model.config)
    ]
    img_sizes = [img1.size, img2.size]
    prompt_2img = (
        f"<|im_start|>user\n{DEFAULT_IMAGE_TOKEN}\n{DEFAULT_IMAGE_TOKEN}\n"
        "Count from 1 to 4.<|im_end|>\n<|im_start|>assistant\n"
    )
    ids_2img = tokenizer_image_token(prompt_2img, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(dev)
    with torch.no_grad():
        base_logits = model(input_ids=ids_2img, images=img_tensors, image_sizes=img_sizes, use_cache=False).logits
        base_gen = model.generate(ids_2img, images=img_tensors, image_sizes=img_sizes, max_new_tokens=10, do_sample=False)

    try:
        yield {
            "dev": dev,
            "tokenizer": tokenizer,
            "model": model,
            "image_processor": image_processor,
            "img1": img1,
            "img2": img2,
            "img_tensors": img_tensors,
            "img_sizes": img_sizes,
            "ids_2img": ids_2img,
            "base_logits": base_logits,
            "base_gen": base_gen,
        }
    finally:
        torch._dynamo.reset()
        release_cuda_model(model)


def test_llava_ov_noop_probe_expanded_clock_zero_sync_and_restore(llava_ov_bundle: dict[str, Any]) -> None:
    model = llava_ov_bundle["model"]
    ids_2img = llava_ov_bundle["ids_2img"]
    img_tensors = llava_ov_bundle["img_tensors"]
    img_sizes = llava_ov_bundle["img_sizes"]
    base_logits = llava_ov_bundle["base_logits"]
    base_gen = llava_ov_bundle["base_gen"]

    raw_short_len = int(ids_2img.shape[1])
    exp_full_len = int(base_logits.shape[1])
    assert exp_full_len > raw_short_len + 1000  # 2 anyres images expand far beyond raw `-200` token count

    with omnispeed.apply(model, []) as rt_noop:
        assert rt_noop.plan.is_noop
        with torch.no_grad():
            assert torch.equal(
                model.generate(ids_2img, images=img_tensors, image_sizes=img_sizes, max_new_tokens=10, do_sample=False),
                base_gen,
            )

    with omnispeed.apply(model, [HiddenStatsProbe(site="llm.layer.0.block")], decode_graph=True) as rt0:
        with torch.no_grad():
            m_logits = model(input_ids=ids_2img, images=img_tensors, image_sizes=img_sizes, use_cache=False).logits
            m_gen = model.generate(ids_2img, images=img_tensors, image_sizes=img_sizes, max_new_tokens=10, do_sample=False)
        assert torch.allclose(m_logits.float(), base_logits.float(), atol=0.25, rtol=0.02)
        assert torch.equal(m_gen, base_gen)
        assert rt0.stats["logical_clock"] >= exp_full_len
        assert rt0.stats["decode_graph_captures"] >= 1
        assert rt0.stats["decode_graph_replays"] >= max(1, int(m_gen.shape[1]) - 1)

        pkv0 = rt0.create_cache(raw_q_len=exp_full_len + 16, max_new_tokens=6, hf_compatible=True)
        rt0.begin_generation_session()
        entered = False
        prev_s = torch.cuda.get_sync_debug_mode()

        def _enter_llm() -> None:
            nonlocal entered
            entered = True
            torch.cuda.set_sync_debug_mode("error")

        try:
            rt0._on_hot_path_enter = _enter_llm
            with torch.no_grad():
                pf = model(input_ids=ids_2img, images=img_tensors, image_sizes=img_sizes, past_key_values=pkv0, use_cache=True)
            torch.cuda.set_sync_debug_mode(prev_s)
            rt0._on_hot_path_enter = None
            assert pkv0.logical_clock == exp_full_len
            nxt = pf.logits[:, -1:, :].argmax(dim=-1)
            with cuda_zero_sync_guard(immediate=True), torch.no_grad():
                for _ in range(3):
                    nxt = model(input_ids=nxt, past_key_values=pkv0, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
        finally:
            torch.cuda.set_sync_debug_mode(prev_s)
            rt0._on_hot_path_enter = None
            rt0.end_generation_session(pkv0)
        assert entered

    with torch.no_grad():
        after_logits = model(input_ids=ids_2img, images=img_tensors, image_sizes=img_sizes, use_cache=False).logits
    assert float((after_logits - base_logits).abs().max().item()) == 0.0


def test_llava_ov_tome_restore_video_and_batched_gen(llava_ov_bundle: dict[str, Any]) -> None:
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.mm_utils import tokenizer_image_token

    dev = llava_ov_bundle["dev"]
    tokenizer = llava_ov_bundle["tokenizer"]
    model = llava_ov_bundle["model"]
    image_processor = llava_ov_bundle["image_processor"]
    img1, img2 = llava_ov_bundle["img1"], llava_ov_bundle["img2"]
    ids_2img = llava_ov_bundle["ids_2img"]
    img_tensors = llava_ov_bundle["img_tensors"]
    img_sizes = llava_ov_bundle["img_sizes"]

    vid_frames = [Image.new("RGB", (384, 384), (40 * i, 120, 200)) for i in range(4)]
    vid_tensor = image_processor.preprocess(vid_frames, return_tensors="pt")["pixel_values"].to(device=dev, dtype=torch.bfloat16)
    prompt_vid = f"<|im_start|>user\n{DEFAULT_IMAGE_TOKEN}\nDescribe this clip briefly.<|im_end|>\n<|im_start|>assistant\n"
    ids_vid = tokenizer_image_token(prompt_vid, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(dev)

    joint_recipe = [
        ToMePruner(merge_site="vision.layer.4.block", restore_site="vision.layer.20.block", keep_ratio=0.6),
        TokenSelectPruner(site="projector", timing="post", keep_ratio=0.5),
        TokenSelectPruner(site="llm.layer.2.block", timing="post", keep_ratio=0.75),
        MWOPCompressor(heads={4: (0, 1)}, phases=INFER_ALL),
        WeightQuantCompressor(layers=(4, 6), scheme="rtn_int4_g128"),
    ]
    with omnispeed.apply(model, joint_recipe, cache_mode="static", max_cache_len=4096, decode_graph=False) as rt_eg:
        with torch.no_grad():
            eager_2img = model.generate(ids_2img, images=img_tensors, image_sizes=img_sizes, max_new_tokens=8, do_sample=False)
            eager_vid = model.generate(ids_vid, images=[vid_tensor], modalities=["video"], max_new_tokens=8, do_sample=False)
            pkv_eg = rt_eg.create_cache(raw_q_len=1024, max_new_tokens=4, hf_compatible=True)
            pf_eg = model(input_ids=ids_vid, images=[vid_tensor], modalities=["video"], past_key_values=pkv_eg, use_cache=True)
            dec_eg = model(input_ids=pf_eg.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_eg, use_cache=True).logits[:, -1, :]
    with omnispeed.apply(model, joint_recipe, decode_graph=True) as rt_gr:
        with torch.no_grad():
            graph_2img = model.generate(ids_2img, images=img_tensors, image_sizes=img_sizes, max_new_tokens=8, do_sample=False)
            graph_vid = model.generate(ids_vid, images=[vid_tensor], modalities=["video"], max_new_tokens=8, do_sample=False)
            pkv_gr = rt_gr.create_cache(raw_q_len=1024, max_new_tokens=4, hf_compatible=True)
            pf_gr = model(input_ids=ids_vid, images=[vid_tensor], modalities=["video"], past_key_values=pkv_gr, use_cache=True)
            dec_gr = model(input_ids=pf_gr.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_gr, use_cache=True).logits[:, -1, :]
    assert torch.equal(eager_2img, graph_2img)
    assert torch.allclose(dec_eg.float(), dec_gr.float(), atol=0.35, rtol=0.05)
    assert torch.equal(eager_vid[:, :5], graph_vid[:, :5])

    p_short = f"<|im_start|>user\n{DEFAULT_IMAGE_TOKEN}\nHi.<|im_end|>\n<|im_start|>assistant\n"
    p_long = f"<|im_start|>user\n{DEFAULT_IMAGE_TOKEN}\nPlease describe colors and shapes in detail.<|im_end|>\n<|im_start|>assistant\n"
    t_s = tokenizer_image_token(p_short, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    t_l = tokenizer_image_token(p_long, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    max_t = max(int(t_s.shape[0]), int(t_l.shape[0]))
    pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
    b2_ids = torch.full((2, max_t), pad_id, dtype=torch.int64, device=dev)
    b2_attn = torch.zeros((2, max_t), dtype=torch.int64, device=dev)
    b2_ids[0, -int(t_s.shape[0]) :] = t_s.to(dev)
    b2_attn[0, -int(t_s.shape[0]) :] = 1
    b2_ids[1, -int(t_l.shape[0]) :] = t_l.to(dev)
    b2_attn[1, -int(t_l.shape[0]) :] = 1
    sq1 = image_processor.preprocess([img1], return_tensors="pt")["pixel_values"].to(device=dev, dtype=torch.bfloat16)
    sq2 = image_processor.preprocess([img2], return_tensors="pt")["pixel_values"].to(device=dev, dtype=torch.bfloat16)
    model.config.tokenizer_padding_side = "left"
    try:
        with omnispeed.apply(
            model,
            [TokenSelectPruner(site="projector", keep_ratio=0.5), TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.75)],
        ) as rt_b2:
            with torch.no_grad():
                b2_gen = model.generate(
                    b2_ids, attention_mask=b2_attn, images=[sq1, sq2], image_sizes=[img1.size, img2.size],
                    max_new_tokens=6, do_sample=False,
                )
                s0_gen = model.generate(t_s.unsqueeze(0).to(dev), images=[sq1], image_sizes=[img1.size], max_new_tokens=6, do_sample=False)
            assert b2_gen.shape == (2, 6)
            assert len(rt_b2.stats["op_counts"]) >= 2
            assert torch.equal(b2_gen[0, :2], s0_gen[0, :2])
    finally:
        model.config.tokenizer_padding_side = "right"


def test_llava_ov_train_gc_and_shift_labels(llava_ov_bundle: dict[str, Any]) -> None:
    from llava.constants import IMAGE_TOKEN_INDEX

    model = llava_ov_bundle["model"]
    ids_2img = llava_ov_bundle["ids_2img"]
    img_tensors = llava_ov_bundle["img_tensors"]
    img_sizes = llava_ov_bundle["img_sizes"]

    labels = torch.full_like(ids_2img, -100)
    img_positions = (ids_2img[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False).view(-1)
    assert img_positions.numel() >= 1
    after_img = int(img_positions[-1].item()) + 1
    assert after_img < ids_2img.shape[1]
    labels[:, after_img] = ids_2img[:, after_img]  # verifies shift_labels immediately following `-200` seam
    labels[:, -4:] = ids_2img[:, -4:]

    vt_mod = model.get_vision_tower().vision_tower
    vt_mod.requires_grad_(True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vt_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        assert vt_mod.vision_model.encoder.gradient_checkpointing is True
        model.zero_grad(set_to_none=True)
        with omnispeed.apply(
            model,
            [
                ToMePruner(merge_site="vision.layer.4.block", restore_site="vision.layer.20.block", keep_ratio=0.75),
                TokenSelectPruner(site="projector", keep_ratio=0.5),
                TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.75),
            ],
            workload="train",
        ):
            tr_out = model(input_ids=ids_2img, images=img_tensors, image_sizes=img_sizes, labels=labels, use_cache=False)
            assert tr_out.loss is not None and torch.isfinite(tr_out.loss)
            tr_out.loss.backward()
            for grad in (
                vt_mod.vision_model.encoder.layers[0].self_attn.q_proj.weight.grad,
                vt_mod.vision_model.encoder.layers[10].self_attn.q_proj.weight.grad,
                model.model.mm_projector[2].weight.grad,
                model.model.layers[0].self_attn.q_proj.weight.grad,
            ):
                assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum().item()) > 0.0
        model.zero_grad(set_to_none=True)
    finally:
        vt_mod.gradient_checkpointing_disable()
        vt_mod.requires_grad_(False)
        model.gradient_checkpointing_disable()
        model.eval()
