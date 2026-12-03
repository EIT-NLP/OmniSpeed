# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU operator contract suite: KIVI KV-4bit Triton kernels, CUDA Graph pool reuse, Hybrid auto-filter, & sparse KV."""

from __future__ import annotations

import pytest
import torch

from conftest import cuda_zero_sync_guard, release_cuda_model, resolve_checkpoint_dir
import omnispeed
from omnispeed._kernels.kv4 import kv4_decode_attn_accel, kv4_ring_flush_accel
from omnispeed.backbones._qwen35_compat import get_qwen35_classes
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors.ops_kv_quant import kv4_decode_attn_ref
from omnispeed.compressors.quant.kv_quant import KVCacheQuantCompressor
from omnispeed.core import Compressor, IndexSelection, Region, SiteBinding, SiteContext, Skip
from omnispeed.core._kv_quant_cache import (
    KV4LayerSpec,
    allocate_kv4_buffer,
    append_decode_step_kv4_ref,
    pack_prefill_into_kv4_ref,
)

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-4), (torch.bfloat16, 1e-2)])
def test_triton_kv4_kernels_exact_parity_and_staggered_batch_gpu(dtype: torch.dtype, atol: float) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(42)
    dev = torch.device("cuda")
    spec = KV4LayerSpec(bits=4, group_size=32, residual_length=128)
    bsz, h_q, h_kv, head_dim = 3, 16, 2, 128
    init_counts = (127, 159, 64)
    s_max = max(init_counts)
    k_init = torch.randn(bsz, h_kv, s_max, head_dim, device=dev, dtype=dtype)
    v_init = torch.randn(bsz, h_kv, s_max, head_dim, device=dev, dtype=dtype)
    vm = torch.zeros(bsz, s_max, dtype=torch.bool, device=dev)
    for b, c in enumerate(init_counts):
        vm[b, :c] = True

    buf_tri = allocate_kv4_buffer(spec=spec, batch_size=bsz, num_kv_heads=h_kv, head_dim=head_dim, max_groups=16, dtype=dtype, device=dev)
    buf_ref = allocate_kv4_buffer(spec=spec, batch_size=bsz, num_kv_heads=h_kv, head_dim=head_dim, max_groups=16, dtype=dtype, device=dev)
    pack_prefill_into_kv4_ref(buf_tri, k_init, v_init, valid_mask_2d=vm, sample_counts=init_counts)
    pack_prefill_into_kv4_ref(buf_ref, k_init, v_init, valid_mask_2d=vm, sample_counts=init_counts)

    with cuda_zero_sync_guard(immediate=True):
        for _ in range(40):
            kn = torch.randn(bsz, h_kv, 1, head_dim, device=dev, dtype=dtype)
            vn = torch.randn(bsz, h_kv, 1, head_dim, device=dev, dtype=dtype)
            kv4_ring_flush_accel(buf_tri, kn, vn)
            append_decode_step_kv4_ref(buf_ref, kn, vn)

        q = torch.randn(bsz, h_q, 1, head_dim, device=dev, dtype=dtype)
        scaling = head_dim**-0.5
        out_tri = kv4_decode_attn_accel(q, buf_tri, scaling=scaling)
        out_ref, _, _, _ = kv4_decode_attn_ref(q, buf_ref, scaling=scaling, max_len=s_max + 40)

    assert out_tri is not None
    assert torch.equal(buf_tri.k_pack, buf_ref.k_pack)
    assert torch.equal(buf_tri.v_pack, buf_ref.v_pack)
    diff = (out_tri.float() - out_ref.float()).abs().max().item()
    assert diff < atol, f"Triton vs Ref max diff {diff:.6f} >= {atol} for dtype={dtype}"


def test_tiny_llm_sparse_kv_sentinel_bf16_cuda_parity() -> None:
    """CUDA BF16 parity between `prefer_ref=True` and `prefer_ref=False` when sparse KV Skip carries `-1` sentinels."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(11)

    class _SentSparseKV(Compressor):
        def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
            del spec
            return (SiteBinding(site="llm.layer.1.attn", timing="pre", phases=("decode",)),)

        def on_pre_site(self, ctx: SiteContext) -> Skip:
            dev_c = ctx.hidden.device
            sel = IndexSelection(
                indices=torch.tensor([[0, -1, 2, -1], [-1, 0, 1, -1]], dtype=torch.int64, device=dev_c),
                counts=torch.tensor([3, 3], dtype=torch.int32, device=dev_c),
                capacity=4,
            )
            return Skip(region=Region(target="attn", query_scope="all", kv_scope=sel))

    ids_pad = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 0, 0, 0]], dtype=torch.int64, device="cuda")
    msk_pad = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.int64, device="cuda")
    dec_tok = torch.tensor([[9], [10]], dtype=torch.int64, device="cuda")
    cuda_m = TinyLLM(TinyLLMConfig(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=2)).to(
        device="cuda", dtype=torch.bfloat16
    ).eval()
    try:
        outs: list[torch.Tensor] = []
        for pref_flag in (True, False):
            with omnispeed.apply(cuda_m, [_SentSparseKV()], prefer_ref=pref_flag) as rt_c:
                pkv_c = rt_c.create_cache(raw_q_len=8, max_new_tokens=2)
                with torch.no_grad():
                    cuda_m(input_ids=ids_pad, attention_mask=msk_pad, past_key_values=pkv_c, use_cache=True)
                    outs.append(cuda_m(input_ids=dec_tok, past_key_values=pkv_c, use_cache=True).logits.float().cpu())
        assert torch.allclose(outs[0], outs[1], atol=2e-3)
    finally:
        release_cuda_model(cuda_m)


def test_qwen25_vl_kv4_dynamic_static_graph_aba_and_storage_gpu() -> None:
    ckpt = resolve_checkpoint_dir("QWEN25_VL_3B_PATH", "Qwen2.5-VL-3B-Instruct")
    if not torch.cuda.is_available() or ckpt is None:
        pytest.skip("CUDA + Qwen2.5-VL-3B-Instruct required")
    import transformers

    model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(ckpt), torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).cuda().eval()
    try:
        tok = transformers.AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
        prompt = "Explain why KV cache quantization reduces memory bandwidth during autoregressive decoding. " * 14
        enc = tok(prompt, return_tensors="pt").to("cuda")
        q_len = int(enc["input_ids"].shape[1])
        assert q_len > 140  # crosses R=128 so packed main region is exercised

        with torch.no_grad():
            dense_logits = model(**enc, use_cache=True).logits[:, -1, :].float()

        kv4_comp = KVCacheQuantCompressor(layers="all", bits=4, group_size=32, residual_length=128)
        with omnispeed.apply(model, [kv4_comp], cache_mode="dynamic") as rt_dyn:
            pkv_dyn = rt_dyn.create_cache(raw_q_len=q_len, max_new_tokens=6, hf_compatible=True)
            with torch.no_grad():
                o_dyn = model(**enc, past_key_values=pkv_dyn, use_cache=True)
                nxt_dyn = o_dyn.logits[:, -1:, :].argmax(dim=-1)
                dyn_toks = [int(nxt_dyn.item())]
                for _ in range(4):
                    nxt_dyn = model(input_ids=nxt_dyn, past_key_values=pkv_dyn, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                    dyn_toks.append(int(nxt_dyn.item()))
            assert torch.nn.functional.cosine_similarity(dense_logits, o_dyn.logits[:, -1, :].float(), dim=-1).item() > 0.99

        with omnispeed.apply(
            model, [kv4_comp], cache_mode="static", decode_graph="auto", fuse_projections=True, max_cache_len=2560
        ) as rt:
            assert rt._decode_graph_runner is not None and rt._decode_graph_runner.enabled
            assert all(kp is None for kp in rt._decode_graph_runner.k_pool)

            pkv_a = rt.create_cache(raw_q_len=q_len, max_new_tokens=16, hf_compatible=True)
            with torch.no_grad():
                rt.begin_generation_session()
                try:
                    o_p = model(**enc, past_key_values=pkv_a, use_cache=True)
                    kv4_logits = o_p.logits[:, -1, :].float()
                    nxt = o_p.logits[:, -1:, :].argmax(dim=-1)
                    gen_a = [nxt]
                    nxt = model(input_ids=nxt, past_key_values=pkv_a, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                    gen_a.append(nxt)
                    with cuda_zero_sync_guard(immediate=True):
                        for _ in range(9):
                            nxt = model(input_ids=nxt, past_key_values=pkv_a, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                            gen_a.append(nxt)
                finally:
                    rt.end_generation_session(pkv_a)

            assert rt.stats.get("decode_graph_replays", 0) >= 10
            assert torch.nn.functional.cosine_similarity(dense_logits, kv4_logits, dim=-1).item() > 0.99
            assert [int(t.item()) for t in gen_a[:5]] == dyn_toks

            # Cache A -> B -> A pool adoption idempotency:
            pkv_a_clean = rt.create_cache(raw_q_len=q_len, max_new_tokens=16, hf_compatible=True)
            with torch.no_grad():
                nxt_c = model(**enc, past_key_values=pkv_a_clean, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                for _ in range(10):
                    nxt_c = model(input_ids=nxt_c, past_key_values=pkv_a_clean, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                o_clean_11 = model(input_ids=nxt_c, past_key_values=pkv_a_clean, use_cache=True).logits[:, -1, :].float()

            enc_b = tok("Short second request prompt for cache B. " * 20, return_tensors="pt").to("cuda")
            pkv_b = rt.create_cache(raw_q_len=int(enc_b["input_ids"].shape[1]), max_new_tokens=8, hf_compatible=True)
            with torch.no_grad():
                o_b = model(**enc_b, past_key_values=pkv_b, use_cache=True)
                _ = model(input_ids=o_b.logits[:, -1:, :].argmax(dim=-1), past_key_values=pkv_b, use_cache=True)
                o_a_back = model(input_ids=gen_a[-1], past_key_values=pkv_a, use_cache=True).logits[:, -1, :].float()
                assert torch.allclose(o_a_back, o_clean_11, atol=5e-2, rtol=1e-2)

            # Cache storage compression ratio at L=2048 derived from `model.config` geometry:
            long_cap = 2176
            long_ids = enc["input_ids"].repeat(1, 2048 // q_len + 1)[:, :2048].contiguous()
            pkv_long = rt.create_cache(raw_q_len=2048, max_new_tokens=16, max_cache_len=long_cap, hf_compatible=True)
            with torch.no_grad():
                nxt_l = model(input_ids=long_ids, past_key_values=pkv_long, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                for _ in range(4):
                    nxt_l = model(input_ids=nxt_l, past_key_values=pkv_long, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            cfg = getattr(model.config, "text_config", model.config)
            head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // int(cfg.num_attention_heads)))
            bf16_equiv = int(cfg.num_hidden_layers) * 2 * 1 * long_cap * int(cfg.num_key_value_heads) * head_dim * 2
            ratio = bf16_equiv / max(1, pkv_long.kv_memory_bytes())
            assert ratio > 2.6, f"Expected >2.6x KV storage reduction at L=2048, got {ratio:.2f}x"
    finally:
        release_cuda_model(model)


def test_qwen35_hybrid_kv4_auto_filter_and_decode_graph_gpu() -> None:
    ckpt = resolve_checkpoint_dir("QWEN35_4B_PATH", "Qwen3.5-4B")
    if not torch.cuda.is_available() or ckpt is None:
        pytest.skip("CUDA + Qwen3.5-4B required")
    import transformers

    q35_cls = get_qwen35_classes()["ForConditionalGeneration"]
    model = q35_cls.from_pretrained(
        str(ckpt), torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).cuda().eval()
    try:
        tok = transformers.AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
        enc = tok("Hybrid GatedDeltaNet + KV-4bit full attention verification test. " * 18, return_tensors="pt").to("cuda")
        q_len = int(enc["input_ids"].shape[1])

        tc = model.config.text_config
        layer_types = getattr(tc, "layer_types", None)
        if layer_types:
            expected_full_layers = {i for i, lt in enumerate(layer_types) if lt == "full_attention"}
        else:
            interval = int(getattr(tc, "full_attention_interval", 4))
            expected_full_layers = {i for i in range(int(tc.num_hidden_layers)) if (i + 1) % interval == 0}

        kv4_comp = KVCacheQuantCompressor(layers="all", bits=4, group_size=32, residual_length=128)
        with omnispeed.apply(model, [kv4_comp], cache_mode="dynamic") as rt_dyn:
            pkv_dyn = rt_dyn.create_cache(raw_q_len=q_len, max_new_tokens=4, hf_compatible=True)
            with torch.no_grad():
                o_dp = model(**enc, past_key_values=pkv_dyn, use_cache=True)
                nxt_d = o_dp.logits[:, -1:, :].argmax(dim=-1)
                dyn_dec_logits = model(input_ids=nxt_d, past_key_values=pkv_dyn, use_cache=True).logits[:, -1, :].float()

        with omnispeed.apply(
            model, [kv4_comp], cache_mode="static", decode_graph="auto", fuse_projections=True, max_cache_len=512
        ) as rt:
            assert set(rt.plan.kv_quant_layers()) == expected_full_layers
            assert rt._decode_graph_runner is not None and rt._decode_graph_runner.enabled

            pkv = rt.create_cache(raw_q_len=q_len, max_new_tokens=8, hf_compatible=True)
            with torch.no_grad():
                rt.begin_generation_session()
                try:
                    o_p = model(**enc, past_key_values=pkv, use_cache=True)
                    nxt = o_p.logits[:, -1:, :].argmax(dim=-1)
                    st_dec_out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                    st_dec_logits = st_dec_out.logits[:, -1, :].float()
                    nxt = st_dec_out.logits[:, -1:, :].argmax(dim=-1)
                    with cuda_zero_sync_guard(immediate=True):
                        for _ in range(5):
                            nxt = model(input_ids=nxt, past_key_values=pkv, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                finally:
                    rt.end_generation_session(pkv)

            assert rt.stats.get("decode_graph_replays", 0) >= 6
            assert torch.isfinite(o_p.logits).all()
            assert torch.nn.functional.cosine_similarity(dyn_dec_logits, st_dec_logits, dim=-1).item() > 0.995
    finally:
        release_cuda_model(model)
