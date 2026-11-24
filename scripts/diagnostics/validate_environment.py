"""Offline installation smoke checks; pass --cuda only on an allocated GPU."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    assert sys.version_info[:2] == (3, 11), sys.version
    from packaging.requirements import Requirement

    versions = {}
    for line in (root / "constraints/unified-cu128.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        req = Requirement(line)
        version = metadata.version(req.name)
        assert version in req.specifier, f"{req.name}: {version}, expected {req.specifier}"
        versions[req.name] = version

    sources = {}
    for module, relative in {
        "omnispeed": "omnispeed",
        "lmms_eval": "third_party/frameworks/lmms-eval/lmms_eval",
        "swift": "third_party/frameworks/ms-swift/swift",
        "llava": "third_party/backbones/LLaVA-NeXT/llava",
    }.items():
        origin = Path(importlib.util.find_spec(module).origin).resolve()
        assert origin.is_relative_to((root / relative).resolve()), (module, origin)
        sources[module] = str(origin)

    import torch
    import torchvision
    import flash_attn
    import decord
    from compressed_tensors import BitmaskConfig, load_compressed, save_compressed
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from torchcodec.decoders import AudioDecoder, VideoDecoder
    from datasets import Audio, Dataset
    from omnispeed.integrations.lmms_eval.model_bridge import _media_content_item

    torch.set_num_threads(2)
    torch.manual_seed(0)
    torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([1.]), 0.5)
    with tempfile.TemporaryDirectory(prefix="omnispeed-smoke-") as temporary:
        directory = Path(temporary)
        tensor = torch.tensor([[0., 0., 0.], [1., 2., 0.]])
        sparse = directory / "sparse.safetensors"
        config = BitmaskConfig()
        save_compressed({"test": tensor}, str(sparse), compression_format=config.format)
        restored = dict(load_compressed(str(sparse), compression_config=config))
        torch.testing.assert_close(restored["test"], tensor)

        # A randomly initialized local model needs no checkpoint, dataset or network.
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64,
        ))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, **{f"t{i}": i for i in range(1, 32)}}, unk_token="[UNK]")
        ), unk_token="[UNK]")
        compressed = directory / "quantized"
        oneshot(model=model, processor=tokenizer, recipe=[QuantizationModifier(
            targets=["Linear"], scheme="W8A16", ignore=["lm_head"]
        )], output_dir=str(compressed))
        saved = json.loads((compressed / "config.json").read_text())
        assert saved.get("quantization_config"), "No compression configuration saved"
        reloaded = AutoModelForCausalLM.from_pretrained(compressed)
        with torch.no_grad():
            logits = reloaded(torch.tensor([[1, 2, 3]])).logits
        assert logits.shape == (1, 3, 32) and torch.isfinite(logits).all()

        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:sample_rate=16000", "-t", "0.1",
                        str(directory / "audio.wav")], check=True)
        assert AudioDecoder(str(directory / "audio.wav")).get_all_samples().data.numel() > 0
        dataset = Dataset.from_dict({"audio": [str(directory / "audio.wav")]}).cast_column("audio", Audio())
        audio = _media_content_item(dataset[0]["audio"], audio_sample_rate=16000)
        assert audio["type"] == "audio" and audio["audio"].shape == (1600,)
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=black:s=32x32:r=2", "-t", "1", "-c:v", "mpeg4",
                        str(directory / "video.mp4")], check=True)
        assert VideoDecoder(str(directory / "video.mp4"))[0].shape == (3, 32, 32)
        assert decord.VideoReader(str(directory / "video.mp4"), num_threads=1)[0].shape == (32, 32, 3)

    gpu = "not requested"
    if args.cuda:
        assert torch.cuda.is_available(), "No CUDA device is visible"
        q, k, v = [torch.randn(1, 32, 4, 32, device="cuda", dtype=torch.bfloat16,
                               requires_grad=True) for _ in range(3)]
        actual = flash_attn.flash_attn_func(q, k, v, causal=True)
        reference = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        ).transpose(1, 2)
        torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.02)
        actual.float().square().mean().backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v))
        torch.cuda.synchronize()
        gpu = torch.cuda.get_device_name(0)
    print(json.dumps({"status": "passed", "python": sys.version, "prefix": sys.prefix,
                      "versions": versions, "sources": sources, "cuda": gpu,
                      "checks": ["torchvision", "compression_roundtrip", "llmcompressor_W8A16",
                                 "quantized_model_reload", "audio_decode", "datasets_audio_bridge",
                                 "video_decode", "decord_video_decode"]}, indent=2))


if __name__ == "__main__":
    main()
