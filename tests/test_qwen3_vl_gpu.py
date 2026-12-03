# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU end-to-end contract suite for `Qwen3-VL-2B-Instruct` (`DeepStack` 4-position & `Packed 1D`)."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from conftest import cuda_zero_sync_guard, make_quadrant_image, release_cuda_model, resolve_checkpoint_dir
import omnispeed
from omnispeed.compressors import (
    HiddenStatsProbe,
    LowRankFFNReplace,
    MWOPCompressor,
    TokenMergePruner,
    TokenSelectPruner,
    WeightQuantCompressor,
    WindowAttentionReplace,
)
from omnispeed.core import INFER_ALL

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def qwen3_vl_bundle() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required.")
    ckpt = resolve_checkpoint_dir("QWEN3_VL_2B_PATH", "Qwen3-VL-2B-Instruct")
    if ckpt is None:
        pytest.skip("Qwen3-VL-2B-Instruct checkpoint directory not configured.")

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dev = torch.device("cuda")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(ckpt), torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to(dev).eval()
    processor = AutoProcessor.from_pretrained(str(ckpt))
    img = make_quadrant_image(224, seed=10)
    msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Count from 1 to 5."}]}]
    txt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in processor(text=[txt], images=[img], return_tensors="pt").items()}
    with torch.no_grad():
        base_logits = model(**inputs, use_cache=False).logits
        base_gen = model.generate(**inputs, max_new_tokens=12, do_sample=False)
    try:
        yield {
            "dev": dev,
            "model": model,
            "processor": processor,
            "img": img,
            "inputs": inputs,
            "base_logits": base_logits,
            "base_gen": base_gen,
        }
    finally:
        release_cuda_model(model)


def test_qwen3_vl_noop_probe_zero_sync_and_restore(qwen3_vl_bundle: dict[str, Any]) -> None:
    model = qwen3_vl_bundle["model"]
    inputs = qwen3_vl_bundle["inputs"]
    base_logits = qwen3_vl_bundle["base_logits"]
    base_gen = qwen3_vl_bundle["base_gen"]

    with omnispeed.apply(model, []) as rt_noop:
        assert rt_noop.plan.is_noop
        with torch.no_grad():
            assert torch.equal(model.generate(**inputs, max_new_tokens=12, do_sample=False), base_gen)

    with omnispeed.apply(model, [HiddenStatsProbe(site="llm.layer.0.block")], decode_graph=True) as rt0:
        with torch.no_grad():
            mounted_logits = model(**inputs, use_cache=False).logits
            mounted_gen = model.generate(**inputs, max_new_tokens=12, do_sample=False)
        assert torch.allclose(mounted_logits.float(), base_logits.float(), atol=0.25, rtol=0.02)
        assert torch.equal(mounted_gen, base_gen)
        assert rt0.stats["decode_graph_captures"] >= 1
        assert rt0.stats["decode_graph_replays"] >= 11

        pkv0 = rt0.create_cache(raw_q_len=int(inputs["input_ids"].shape[1]), max_new_tokens=4, hf_compatible=True)
        rt0.begin_generation_session()
        entered = False
        prev_sync = torch.cuda.get_sync_debug_mode()

        def _enter_guard() -> None:
            nonlocal entered
            entered = True
            torch.cuda.set_sync_debug_mode("error")

        try:
            rt0._on_hot_path_enter = _enter_guard
            with torch.no_grad():
                pf = model(**inputs, past_key_values=pkv0, use_cache=True)
            torch.cuda.set_sync_debug_mode(prev_sync)
            rt0._on_hot_path_enter = None
            nxt = pf.logits[:, -1:, :].argmax(dim=-1)
            with cuda_zero_sync_guard(immediate=True), torch.no_grad():
                for _ in range(3):
                    nxt = model(input_ids=nxt, past_key_values=pkv0, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync)
            rt0._on_hot_path_enter = None
            rt0.end_generation_session(pkv0)
        assert entered

    with torch.no_grad():
        after_logits = model(**inputs, use_cache=False).logits
        after_gen = model.generate(**inputs, max_new_tokens=12, do_sample=False)
    assert float((after_logits - base_logits).abs().max().item()) == 0.0
    assert torch.equal(after_gen, base_gen)


def test_qwen3_vl_deepstack_four_pos_and_packed_1d(qwen3_vl_bundle: dict[str, Any]) -> None:
    dev = qwen3_vl_bundle["dev"]
    model = qwen3_vl_bundle["model"]
    processor = qwen3_vl_bundle["processor"]
    img = qwen3_vl_bundle["img"]
    inputs = qwen3_vl_bundle["inputs"]

    recipe_4pos = [
        TokenSelectPruner(site="vision.layer.2.block", timing="post", keep_ratio=0.75),
        TokenSelectPruner(site="vision.layer.8.block", timing="post", keep_ratio=0.75),
        TokenMergePruner(site="projector", position_policy="first_source", merge_factor=2, weight_by_mass=False),
        TokenSelectPruner(site="llm.layer.1.block", timing="post", keep_ratio=0.75),
        MWOPCompressor(heads={4: (0, 1)}, ffn_vision={5: (0, 1, 2, 3)}, phases=INFER_ALL),
        WindowAttentionReplace(layers=(6,), window_size=32, sink_size=4, phases=INFER_ALL),
        LowRankFFNReplace(layers=(7,), rank=64, phases=INFER_ALL),
        WeightQuantCompressor(layers=(4, 6), scheme="rtn_int4_g128"),
    ]
    in_len_4p = int(inputs["input_ids"].shape[1])
    with omnispeed.apply(model, recipe_4pos, cache_mode="static", max_cache_len=2048, decode_graph=False) as rt_eg4:
        with torch.no_grad():
            eager_4pos = model.generate(**inputs, max_new_tokens=10, do_sample=False)
            pkv_e4 = rt_eg4.create_cache(raw_q_len=in_len_4p, max_new_tokens=4, hf_compatible=True)
            pf_e4 = model(**inputs, past_key_values=pkv_e4, use_cache=True)
            dec_e4 = model(input_ids=pf_e4.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_e4, use_cache=True).logits[:, -1, :]
    with omnispeed.apply(model, recipe_4pos, decode_graph=True) as rt_4p:
        with torch.no_grad():
            graph_4pos = model.generate(**inputs, max_new_tokens=10, do_sample=False)
            pkv_g4 = rt_4p.create_cache(raw_q_len=in_len_4p, max_new_tokens=4, hf_compatible=True)
            pf_g4 = model(**inputs, past_key_values=pkv_g4, use_cache=True)
            dec_g4 = model(input_ids=pf_g4.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_g4, use_cache=True).logits[:, -1, :]
        assert torch.allclose(dec_e4.float(), dec_g4.float(), atol=0.15, rtol=0.03)
        assert torch.equal(eager_4pos[:, : in_len_4p + 6], graph_4pos[:, : in_len_4p + 6])
        assert rt_4p.stats["decode_graph_replays"] >= 9

    img_b = make_quadrant_image(224, seed=90)
    msg_a = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Hi."}]}]
    msg_b = [{"role": "user", "content": [{"type": "image", "image": img_b}, {"type": "text", "text": "Describe every quadrant carefully."}]}]
    txt_a = processor.apply_chat_template(msg_a, tokenize=False, add_generation_prompt=True)
    txt_b = processor.apply_chat_template(msg_b, tokenize=False, add_generation_prompt=True)
    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        b2_in = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
            for k, v in processor(text=[txt_a, txt_b], images=[img, img_b], padding=True, return_tensors="pt").items()
        }
        with omnispeed.apply(
            model,
            [
                TokenSelectPruner(site="vision.layer.2.block", keep_ratio=0.75),
                TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.75),
            ],
            llm_layout="packed_1d",
        ) as rt_pk:
            with cuda_zero_sync_guard(rt_pk), torch.no_grad():
                pk_out = model(**b2_in, use_cache=False)
            assert pk_out.logits.shape[0] == 2 and pk_out.logits.shape[1] < b2_in["input_ids"].shape[1]
    finally:
        processor.tokenizer.padding_side = orig_side


def test_qwen3_vl_video_and_train_gc_shift_labels(qwen3_vl_bundle: dict[str, Any]) -> None:
    dev = qwen3_vl_bundle["dev"]
    model = qwen3_vl_bundle["model"]
    processor = qwen3_vl_bundle["processor"]
    inputs = qwen3_vl_bundle["inputs"]

    vid_frames = [make_quadrant_image(168, seed=10 + i) for i in range(4)]
    msg_v = [{"role": "user", "content": [{"type": "video", "video": vid_frames}, {"type": "text", "text": "Summarize clip."}]}]
    txt_v = processor.apply_chat_template(msg_v, tokenize=False, add_generation_prompt=True)
    vid_in = {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
        for k, v in processor(text=[txt_v], videos=[vid_frames], return_tensors="pt").items()
    }
    with omnispeed.apply(model, [TokenSelectPruner(site="vision.layer.2.block", timing="pre", keep_ratio=0.75)]):
        with torch.no_grad():
            v_out = model(**vid_in, use_cache=False)
        assert v_out.logits.shape[1] < vid_in["input_ids"].shape[1]

    labels = torch.full_like(inputs["input_ids"], -100)
    img_tid = int(getattr(model.config, "image_token_id", -1))
    img_pos = (inputs["input_ids"][0] == img_tid).nonzero(as_tuple=False).view(-1)
    assert img_pos.numel() >= 1
    after_img = int(img_pos[-1].item()) + 1
    assert after_img < inputs["input_ids"].shape[1]
    labels[:, after_img] = inputs["input_ids"][:, after_img]  # verifies shift_labels alignment after `<|image_pad|>`
    labels[:, -4:] = inputs["input_ids"][:, -4:]

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        model.zero_grad(set_to_none=True)
        with omnispeed.apply(
            model,
            [
                TokenSelectPruner(site="vision.layer.2.block", timing="pre", keep_ratio=0.75),
                TokenSelectPruner(site="vision.layer.8.block", timing="post", keep_ratio=0.75),
                TokenSelectPruner(site="llm.layer.1.block", timing="post", keep_ratio=0.75),
            ],
            workload="train",
        ):
            tr_out = model(**inputs, labels=labels, use_cache=False)
            assert tr_out.loss is not None and torch.isfinite(tr_out.loss)
            tr_out.loss.backward()
            ds_grad = model.model.visual.deepstack_merger_list[0].linear_fc2.weight.grad
            lm_grad = model.model.language_model.layers[0].self_attn.q_proj.weight.grad
            assert ds_grad is not None and torch.isfinite(ds_grad).all() and float(ds_grad.abs().sum().item()) > 0.0
            assert lm_grad is not None and torch.isfinite(lm_grad).all() and float(lm_grad.abs().sum().item()) > 0.0
        model.zero_grad(set_to_none=True)
    finally:
        model.gradient_checkpointing_disable()
        model.eval()
