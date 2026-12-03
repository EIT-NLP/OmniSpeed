# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU end-to-end contract suite for `Qwen3.5-0.8B (G=1)` & `Qwen3.5-4B (G=2)` hybrid GatedDeltaNet models."""

from __future__ import annotations

from typing import Any

import pytest
import torch

Image = pytest.importorskip("PIL.Image")

from conftest import cuda_zero_sync_guard, make_quadrant_image, release_cuda_model, resolve_checkpoint_dir
import omnispeed
from omnispeed.backbones._qwen35_compat import get_qwen35_classes
from omnispeed.compressors import (
    LowRankFFNReplace,
    MWOPCompressor,
    TokenSelectPruner,
    WeightQuantCompressor,
    WindowAttentionReplace,
)
from omnispeed.compressors.prune.attn_pruners import FastVPruner
from omnispeed.core import INFER_ALL

pytestmark = pytest.mark.gpu


def _build_vl_inputs(
    processor: Any,
    prompt: str,
    device: torch.device,
    image: Image.Image | None = None,
    *,
    enable_thinking: bool = False,
) -> dict[str, torch.Tensor]:
    content: list[dict[str, Any]] = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    raw = processor(text=[text], images=[image] if image is not None else None, padding=True, return_tensors="pt")
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in raw.items()}


_Q35_QUAD_COLORS = ((230, 50, 50), (40, 190, 70), (50, 90, 230), (240, 210, 60))


@pytest.fixture(scope="module")
def qwen35_08b_bundle() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for @pytest.mark.gpu Qwen3.5 tests.")
    ckpt = resolve_checkpoint_dir("QWEN35_08B_PATH", "Qwen3.5-0.8B")
    if ckpt is None:
        pytest.skip("Qwen3.5-0.8B checkpoint directory not configured.")

    from transformers import AutoProcessor

    q35_cls = get_qwen35_classes()["ForConditionalGeneration"]
    model = q35_cls.from_pretrained(
        str(ckpt), torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).cuda().eval()
    processor = AutoProcessor.from_pretrained(str(ckpt))
    inputs = _build_vl_inputs(
        processor,
        "Describe the four colors in this image briefly.",
        torch.device("cuda"),
        make_quadrant_image(224, colors=_Q35_QUAD_COLORS),
    )
    with torch.no_grad():
        base_logits = model(**inputs, use_cache=False).logits.detach().clone()
        base_gen = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    try:
        yield {
            "model": model,
            "processor": processor,
            "inputs": inputs,
            "base_logits": base_logits,
            "base_gen": base_gen,
        }
    finally:
        release_cuda_model(model)


def test_qwen35_08b_noop_hybrid_graph_zero_sync_and_restore(qwen35_08b_bundle: dict[str, Any]) -> None:
    model = qwen35_08b_bundle["model"]
    inputs = qwen35_08b_bundle["inputs"]
    base_logits = qwen35_08b_bundle["base_logits"]
    base_gen = qwen35_08b_bundle["base_gen"]

    sync_entered = False

    def _enter_sync_guard() -> None:
        nonlocal sync_entered
        torch.cuda.set_sync_debug_mode("error")
        sync_entered = True

    with omnispeed.apply(model, [], decode_graph=True) as rt:
        dg = rt._prepared_state.artifacts.get(("_decode_graph_runner", "llm"))
        assert dg is not None and dg.enabled
        with torch.no_grad():
            mounted_gen = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        assert torch.equal(base_gen, mounted_gen)
        assert dg.k_pool[0] is None and dg.k_pool[1] is None and dg.k_pool[2] is None
        assert dg.k_pool[3] is not None
        assert rt.stats["decode_graph_captures"] >= 1
        assert rt.stats["decode_graph_replays"] >= 15

        pkv_0 = rt.create_cache(raw_q_len=int(inputs["input_ids"].shape[1]), max_new_tokens=6, hf_compatible=True)
        rt.begin_generation_session()
        prev_sync = torch.cuda.get_sync_debug_mode()
        try:
            rt._on_hot_path_enter = _enter_sync_guard
            with torch.no_grad():
                pf_out = model(**inputs, past_key_values=pkv_0, use_cache=True)
            torch.cuda.set_sync_debug_mode(prev_sync)
            rt._on_hot_path_enter = None
            nxt = pf_out.logits[:, -1:, :].argmax(dim=-1)
            with cuda_zero_sync_guard(immediate=True), torch.no_grad():
                for _ in range(3):
                    nxt = model(input_ids=nxt, past_key_values=pkv_0, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync)
            rt._on_hot_path_enter = None
            rt.end_generation_session(pkv_0)
        assert sync_entered

    with torch.no_grad():
        after_logits = model(**inputs, use_cache=False).logits
        after_gen = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    assert float((after_logits - base_logits).abs().max().item()) == 0.0
    assert torch.equal(after_gen, base_gen)


def test_qwen35_08b_warm_cache_padded_batch_pool_adoption_and_train(qwen35_08b_bundle: dict[str, Any]) -> None:
    model = qwen35_08b_bundle["model"]
    processor = qwen35_08b_bundle["processor"]
    inputs = qwen35_08b_bundle["inputs"]
    dev = torch.device("cuda")

    # Warm-Cache 2-turn incremental Prefill (`RecurrentLayerState` continuation across `seq_len > 1`):
    t1_ids = torch.tensor([[100, 200, 300, 400, 500]], dtype=torch.int64, device=dev)
    t2_ids = torch.tensor([[600, 700, 800]], dtype=torch.int64, device=dev)
    cat_ids = torch.cat([t1_ids, t2_ids], dim=1)
    with omnispeed.apply(model, [MWOPCompressor(ffn_all={0: (0, 1)})]) as rt_wc:
        with torch.no_grad():
            full_out = model(input_ids=cat_ids, use_cache=False).logits
            c_wc = rt_wc.create_cache(raw_q_len=8, hf_compatible=True)
            _ = model(input_ids=t1_ids, past_key_values=c_wc, use_cache=True)
            inc_out = model(input_ids=t2_ids, past_key_values=c_wc, use_cache=True).logits
        cos_wc = torch.nn.functional.cosine_similarity(full_out[:, -3:, :].float(), inc_out.float(), dim=-1)
        assert bool((cos_wc > 0.9995).all())
        assert torch.equal(full_out[:, -3:, :].argmax(dim=-1), inc_out.argmax(dim=-1))
        assert torch.allclose(full_out[:, -3:, :].float(), inc_out.float(), atol=0.25, rtol=0.05)

    # `B=2` left-padded multimodal batch under `set_sync_debug_mode("error")` + A->B->A pool adoption:
    img_a = make_quadrant_image(224)
    img_b = make_quadrant_image(224, seed=20)
    txt_a = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img_a}, {"type": "text", "text": "Hi."}]}], tokenize=False, add_generation_prompt=True)
    txt_b = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img_b}, {"type": "text", "text": "Please describe all four quadrants in detail."}]}], tokenize=False, add_generation_prompt=True)
    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        b2_raw = processor(text=[txt_a, txt_b], images=[img_a, img_b], padding=True, return_tensors="pt")
    finally:
        processor.tokenizer.padding_side = orig_side
    b2_in = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b2_raw.items()}

    with omnispeed.apply(
        model,
        [
            TokenSelectPruner(site="projector", timing="post", keep_ratio=0.5),
            MWOPCompressor(state_groups_vision={0: (0, 2), 1: (1, 3)}, heads={3: (0,)}, phases=INFER_ALL),
        ],
    ) as rt_b2:
        with torch.no_grad():
            b2_gen = model.generate(**b2_in, max_new_tokens=6, do_sample=False)
        assert b2_gen.shape[0] == 2 and b2_gen.shape[1] == b2_in["input_ids"].shape[1] + 6

        pkv_b2 = rt_b2.create_cache(raw_q_len=int(b2_in["input_ids"].shape[1]), max_new_tokens=4, hf_compatible=True)
        rt_b2.begin_generation_session()
        try:
            with cuda_zero_sync_guard(rt_b2), torch.no_grad():
                b2_pf = model(**b2_in, past_key_values=pkv_b2, use_cache=True)
                b2_tok = b2_pf.logits[:, -1:, :].argmax(dim=-1)
                b2_attn_dec = torch.cat([b2_in["attention_mask"], torch.ones((2, 1), dtype=b2_in["attention_mask"].dtype, device=dev)], dim=1)
                _ = model(input_ids=b2_tok, attention_mask=b2_attn_dec, past_key_values=pkv_b2, use_cache=True)
        finally:
            rt_b2.end_generation_session(pkv_b2)

    with omnispeed.apply(
        model,
        [TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.6), MWOPCompressor(heads={3: (0,)}, phases=INFER_ALL)],
        decode_graph=True,
    ) as rt_sw:
        with torch.no_grad():
            ca = rt_sw.create_cache(raw_q_len=int(b2_in["input_ids"].shape[1]), max_new_tokens=6, hf_compatible=True)
            cb = rt_sw.create_cache(raw_q_len=int(b2_in["input_ids"].shape[1]), max_new_tokens=6, hf_compatible=True)
            rt_sw.begin_generation_session()
            try:
                pfa = model(**b2_in, past_key_values=ca, use_cache=True)
                ta1 = model(input_ids=pfa.logits[:, -1:, :].argmax(dim=-1), past_key_values=ca, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                pfb = model(**b2_in, past_key_values=cb, use_cache=True)
                _ = model(input_ids=pfb.logits[:, -1:, :].argmax(dim=-1), past_key_values=cb, use_cache=True)
                ta2_re = model(input_ids=ta1, past_key_values=ca, use_cache=True).logits
            finally:
                rt_sw.end_generation_session(cb)
            ca_ref = rt_sw.create_cache(raw_q_len=int(b2_in["input_ids"].shape[1]), max_new_tokens=6, hf_compatible=True)
            rt_sw.begin_generation_session()
            try:
                pfa_r = model(**b2_in, past_key_values=ca_ref, use_cache=True)
                ta1_r = model(input_ids=pfa_r.logits[:, -1:, :].argmax(dim=-1), past_key_values=ca_ref, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                ta2_ref = model(input_ids=ta1_r, past_key_values=ca_ref, use_cache=True).logits
            finally:
                rt_sw.end_generation_session(ca_ref)
            assert torch.allclose(ta2_re.float(), ta2_ref.float(), atol=0.15, rtol=0.03)

    # `workload="train"` `labels` alignment (including token immediately following `<|image_pad|>`) + GDN backward:
    seq_len_in = int(inputs["input_ids"].shape[1])
    labels = torch.full_like(inputs["input_ids"], -100)
    img_tid = int(getattr(model.config, "image_token_id", -1))
    img_pos = (inputs["input_ids"][0] == img_tid).nonzero(as_tuple=False).view(-1)
    assert img_pos.numel() >= 1
    after_img = int(img_pos[-1].item()) + 1
    assert after_img < seq_len_in
    labels[:, after_img] = inputs["input_ids"][:, after_img]
    labels[:, -4:] = inputs["input_ids"][:, -4:]
    model.train()
    try:
        model.zero_grad(set_to_none=True)
        with omnispeed.apply(
            model,
            [
                TokenSelectPruner(site="projector", timing="post", keep_ratio=0.5),
                MWOPCompressor(state_groups_vision={0: (0, 1)}, phases=("train",)),
            ],
            workload="train",
        ):
            tr_out = model(**inputs, labels=labels, use_cache=False)
            assert tr_out.loss is not None and torch.isfinite(tr_out.loss)
            assert tr_out.logits.shape[1] < seq_len_in
            tr_out.loss.backward()
            g_qkv = model.model.language_model.layers[0].linear_attn.in_proj_qkv.weight.grad
            g_q = model.model.language_model.layers[3].self_attn.q_proj.weight.grad
            assert g_qkv is not None and torch.isfinite(g_qkv).all() and float(g_qkv.abs().sum().item()) > 0.0
            assert g_q is not None and torch.isfinite(g_q).all() and float(g_q.abs().sum().item()) > 0.0
        model.zero_grad(set_to_none=True)
    finally:
        model.eval()


def test_qwen35_4b_g2_full_orthogonal_composition_and_hybrid_decode_graph() -> None:
    """Verify `Qwen3.5-4B` (`G=2`: 16 key heads, 32 value heads) full 5-primitive stack + zero-sync Graph==Eager."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required.")
    ckpt = resolve_checkpoint_dir("QWEN35_4B_PATH", "Qwen3.5-4B")
    if ckpt is None:
        pytest.skip("Qwen3.5-4B checkpoint directory not configured.")

    from transformers import AutoProcessor

    q35_cls = get_qwen35_classes()["ForConditionalGeneration"]
    model = q35_cls.from_pretrained(
        str(ckpt), torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).cuda().eval()
    try:
        processor = AutoProcessor.from_pretrained(str(ckpt))
        inputs_1 = _build_vl_inputs(processor, "Continue counting integers separated by commas: 1, 2, 3, 4, 5,", torch.device("cuda"), make_quadrant_image(224))
        inputs_2 = _build_vl_inputs(processor, "Count the colored regions.", torch.device("cuda"), make_quadrant_image(224, seed=5))

        recipe = [
            TokenSelectPruner(site="projector", timing="post", keep_ratio=0.75),
            MWOPCompressor(
                state_groups_vision={0: (0, 2, 4, 6), 1: (1, 3, 5)},
                heads={3: (0, 1)},
                v2v={7: (2, 3)},
                ffn_vision={0: tuple(range(128)), 3: tuple(range(128))},
                phases=INFER_ALL,
            ),
            WindowAttentionReplace(site="llm.layer.7.attn", window_size=64, sink_size=4, phases=INFER_ALL),
            LowRankFFNReplace(site="llm.layer.5.ffn", rank=512, phases=INFER_ALL),
            WeightQuantCompressor(layers=(0, 3, 4, 7), scheme="rtn_int4_g128"),
        ]

        with omnispeed.apply(model, recipe, decode_graph=False) as rt_eager:
            la0 = model.model.language_model.layers[0].linear_attn
            assert la0.in_proj_qkv.weight.numel() == 0
            assert la0.in_proj_z.weight.numel() == 0
            assert la0.out_proj.weight.numel() == 0
            assert la0.in_proj_a.weight.numel() == 32 * 2560 and la0.in_proj_a.weight.dtype == torch.bfloat16
            assert la0.in_proj_b.weight.numel() == 32 * 2560 and la0.in_proj_b.weight.dtype == torch.bfloat16

            with torch.no_grad():
                eager_gen = model.generate(**inputs_1, max_new_tokens=16, do_sample=False)

            pkv_e = rt_eager.create_cache(raw_q_len=int(inputs_1["input_ids"].shape[1]), max_new_tokens=4, hf_compatible=True)
            rt_eager.begin_generation_session()
            try:
                with cuda_zero_sync_guard(rt_eager), torch.no_grad():
                    e_pf = model(**inputs_1, past_key_values=pkv_e, use_cache=True)
                    _ = model(input_ids=e_pf.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_e, use_cache=True)
            finally:
                rt_eager.end_generation_session(pkv_e)

        with omnispeed.apply(model, recipe, decode_graph=True) as rt_graph:
            with torch.no_grad():
                graph_gen_1 = model.generate(**inputs_1, max_new_tokens=16, do_sample=False)
                caps_after_1 = rt_graph.stats["decode_graph_captures"]
                _ = model.generate(**inputs_2, max_new_tokens=16, do_sample=False)
                caps_after_2 = rt_graph.stats["decode_graph_captures"]

            assert torch.equal(eager_gen, graph_gen_1)
            assert caps_after_1 >= 1 and caps_after_2 == caps_after_1

            pkv_g = rt_graph.create_cache(raw_q_len=int(inputs_1["input_ids"].shape[1]), max_new_tokens=6, hf_compatible=True)
            rt_graph.begin_generation_session()
            try:
                with cuda_zero_sync_guard(rt_graph), torch.no_grad():
                    g_pf = model(**inputs_1, past_key_values=pkv_g, use_cache=True)
                    g_tok = g_pf.logits[:, -1:, :].argmax(dim=-1)
                    for _ in range(3):
                        g_tok = model(input_ids=g_tok, past_key_values=pkv_g, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            finally:
                rt_graph.end_generation_session(pkv_g)

        with omnispeed.apply(model, [FastVPruner(prune_layer=2, keep_ratio=0.5, query_mode="last_text_token")]) as rt_fv:
            assert rt_fv.plan.touched_sites("llm") == ("llm.layer.3.block",)
            pkv_fv = rt_fv.create_cache(raw_q_len=int(inputs_1["input_ids"].shape[1]), max_new_tokens=4, hf_compatible=True)
            rt_fv.begin_generation_session()
            try:
                with cuda_zero_sync_guard(rt_fv), torch.no_grad():
                    fv_out = model(**inputs_1, past_key_values=pkv_fv, use_cache=True)
            finally:
                rt_fv.end_generation_session(pkv_fv)
            assert fv_out.logits.shape[1] < int(inputs_1["input_ids"].shape[1])
            assert torch.isfinite(fv_out.logits).all()
    finally:
        release_cuda_model(model)
