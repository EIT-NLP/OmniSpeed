# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU end-to-end contract suite for `Qwen3-Omni-30B-A3B-Instruct` (Sparse-MoE Thinker + zero-sync AV)."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from typing import Any

import pytest
import torch

Image = pytest.importorskip("PIL.Image")

from conftest import cuda_zero_sync_guard, make_sine_wave, release_cuda_model, resolve_checkpoint_dir
import omnispeed
from omnispeed.compressors import BlockDropSkip, LowRankFFNReplace, TokenSelectPruner
from omnispeed.core import (
    BackendCapabilityError,
    Compressor,
    ConfigValidationError,
    INFER_ALL,
    LLM_MOE_ROUTER_LOGITS,
    SiteBinding,
    SiteContext,
    UnsupportedGenerationModeError,
)
from omnispeed.core.types import Region, Replace, Skip

pytestmark = pytest.mark.gpu


class _OmniMoEProbe(Compressor):
    def __init__(self, num_experts: int) -> None:
        self.num_experts = num_experts

    def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
        del spec
        return (
            SiteBinding(site="llm.layer.0.block", timing="post", phases=INFER_ALL, mode="read_only"),
            SiteBinding(
                site="llm.layer.1.ffn",
                timing="post",
                phases=("prefill",),
                mode="read_only",
                signals=(LLM_MOE_ROUTER_LOGITS,),
            ),
        )

    def on_post_site(self, ctx: SiteContext) -> None:
        if ctx.site == "llm.layer.0.block" and ctx.phase == "prefill":
            last_pos = torch.full((1,), ctx.hidden.shape[1] - 1, dtype=torch.int64, device=ctx.hidden.device)
            top_v, top_i = ctx.readout_topk(ctx.hidden, k=4, positions=last_pos)
            ctx.publish_result("l0_top_v", top_v.detach())
            ctx.publish_result("l0_top_i", top_i.detach())
        elif ctx.site == "llm.layer.1.ffn":
            rl = ctx.signal(LLM_MOE_ROUTER_LOGITS)
            assert rl is not None and rl.shape[-1] == self.num_experts
            ctx.publish_result("router_toks", int(rl.shape[0]))


@contextmanager
def _exempt_upstream_hf_moe_nonzero(model: Any) -> Iterator[None]:
    """Exempt only upstream HF `Qwen3OmniMoeSparseMoeBlock.forward` `.nonzero()` routing from sync-debug errors."""
    moe_cls = type(model.thinker.model.layers[0].mlp)
    orig_moe_fwd = moe_cls.forward

    def _moe_fwd_exempt(self_m: torch.nn.Module, *m_args: object, **m_kw: object) -> object:
        cur_m = torch.cuda.get_sync_debug_mode()
        if cur_m != 0:
            torch.cuda.set_sync_debug_mode(0)
        try:
            return orig_moe_fwd(self_m, *m_args, **m_kw)
        finally:
            if cur_m != 0:
                torch.cuda.set_sync_debug_mode(cur_m)

    moe_cls.forward = _moe_fwd_exempt  # type: ignore[method-assign]
    try:
        yield
    finally:
        moe_cls.forward = orig_moe_fwd  # type: ignore[method-assign]


@pytest.fixture(scope="module")
def qwen3_omni_moe_bundle() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required.")
    ckpt = resolve_checkpoint_dir("QWEN3_OMNI_30B_PATH", "Qwen3-Omni-30B-A3B-Instruct")
    if ckpt is None:
        pytest.skip("Qwen3-Omni-30B-A3B-Instruct checkpoint directory not found.")

    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

    release_cuda_model()
    dev = torch.device("cuda")
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        str(ckpt),
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        enable_audio_output=False,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
    ).eval()
    processor = Qwen3OmniMoeProcessor.from_pretrained(str(ckpt))
    img = Image.new("RGB", (224, 224), (90, 140, 200))
    wav = make_sine_wave(24000, amp=0.25).numpy()
    conv = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "audio", "audio": wav},
                {"type": "text", "text": "Reply with one short word."},
            ],
        }
    ]
    txt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    raw = processor(text=[txt], images=[img], audio=[wav], return_tensors="pt", padding=True)
    inputs = {
        k: (
            v.to(device=dev, dtype=torch.bfloat16)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to(dev) if isinstance(v, torch.Tensor) else v)
        )
        for k, v in raw.items()
    }
    with torch.no_grad():
        base_logits = model.thinker(**inputs, use_cache=False).logits
    try:
        yield {"model": model, "inputs": inputs, "base_logits": base_logits}
    finally:
        for sub in list(model.modules()):
            sub._parameters.clear()
            sub._buffers.clear()
            sub._modules.clear()
        release_cuda_model(model, processor)


def test_qwen3_omni_moe_bind_and_av_prefill_decode_zero_sync(qwen3_omni_moe_bundle: dict[str, Any]) -> None:
    model = qwen3_omni_moe_bundle["model"]
    inputs = qwen3_omni_moe_bundle["inputs"]
    base_logits = qwen3_omni_moe_bundle["base_logits"]

    plan0 = omnispeed.bind(model, [])
    assert plan0.spec.ffn_schemas[0].is_moe
    assert "projector.fc1" in plan0.spec.projections
    assert "projector_audio.fc1" in plan0.spec.projections
    with pytest.raises(ConfigValidationError, match="deferred"):
        omnispeed.bind(model, [BlockDropSkip(site="talker.layer.0.block")])
    with pytest.raises(BackendCapabilityError, match="MoE"):
        omnispeed.bind(model, [LowRankFFNReplace(rank=16, site="llm.layer.0.ffn")])

    recipe = [
        TokenSelectPruner(site="vision.layer.4.block", keep_ratio=0.5, phases=("prefill",)),
        TokenSelectPruner(site="audio.layer.4.post_attn", keep_ratio=0.75, phases=("prefill",)),
        TokenSelectPruner(site="llm.layer.4.block", keep_ratio=0.75, phases=("prefill",)),
        _OmniMoEProbe(plan0.spec.ffn_schemas[1].num_experts),
    ]
    with _exempt_upstream_hf_moe_nonzero(model):
        with omnispeed.apply(model, recipe) as rt:
            assert isinstance(rt.locate_site_module("projector", role="fc1"), torch.nn.Linear)
            with pytest.raises(UnsupportedGenerationModeError, match="return_audio=True"):
                model.generate(**inputs, return_audio=True, max_new_tokens=2)

            # Verify zero-sync across BOTH compressed prefill AND explicit decode steps (exempting only upstream HF MoE):
            pkv = rt.create_cache(raw_q_len=int(inputs["input_ids"].shape[1]), max_new_tokens=6, hf_compatible=True)
            rt.begin_generation_session()
            try:
                with cuda_zero_sync_guard(rt), torch.no_grad():
                    comp_out = model(**inputs, past_key_values=pkv, use_cache=True)
                assert comp_out.logits.shape[1] < base_logits.shape[1]
                nxt = comp_out.logits[:, -1:, :].argmax(dim=-1)
                with cuda_zero_sync_guard(immediate=True), torch.no_grad():
                    for _ in range(3):
                        nxt = model.thinker(input_ids=nxt, past_key_values=pkv, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            finally:
                rt.end_generation_session(pkv)

            with torch.no_grad():
                gen_comp = model.generate(**inputs, return_audio=False, max_new_tokens=6, do_sample=False)
            gen_seq = gen_comp[0] if isinstance(gen_comp, tuple) else gen_comp
            assert gen_seq.shape[1] > inputs["input_ids"].shape[1]
            assert rt.results["router_toks"] < base_logits.shape[1]
            assert "l0_top_i" in rt.results and torch.isfinite(rt.results["l0_top_v"]).all()


def test_qwen3_omni_moe_expert_interventions_and_restore(qwen3_omni_moe_bundle: dict[str, Any]) -> None:
    model = qwen3_omni_moe_bundle["model"]
    inputs = qwen3_omni_moe_bundle["inputs"]
    base_logits = qwen3_omni_moe_bundle["base_logits"]
    num_experts = omnispeed.bind(model, []).spec.ffn_schemas[1].num_experts

    class _MoEExpertRecipe(Compressor):
        def bindings(self, spec: object) -> tuple[SiteBinding, ...]:
            del spec
            return (
                SiteBinding(
                    "llm.layer.1.ffn",
                    phases=INFER_ALL,
                    timing="pre",
                    static_actions=(
                        Skip(region=Region(target="ffn", token_scope="vision", experts=(0, 1, 2, 3))),
                        Replace(
                            region=Region(target="ffn", token_scope="vision", experts=None),
                            replace_kind="operator_replace",
                            variant="moe_topk",
                            params={"top_k": 4},
                        ),
                    ),
                ),
            )

    with _exempt_upstream_hf_moe_nonzero(model):
        with omnispeed.apply(model, [_MoEExpertRecipe(), _OmniMoEProbe(num_experts)]) as rt_moe:
            with torch.no_grad():
                moe_out = model(**inputs, use_cache=False)
            assert torch.isfinite(moe_out.logits).all()
            assert any(op.op_name == "moe_route" for op in rt_moe.stats.get("op_counts", []))
            assert rt_moe.results["router_toks"] == base_logits.shape[1]

    with torch.no_grad():
        after_logits = model.thinker(**inputs, use_cache=False).logits
        assert torch.equal(after_logits, base_logits)
