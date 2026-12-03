# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Deterministic offline multimodal input preparation for `omnispeed profile`.

Layer L5 (`omnispeed.cli`): builds identical, reproducible text or multimodal inputs
(`local_files_only=True`, fixed RNG seed, SHA-256 input digest) across isolated
`--compare native,baseline,full` subprocesses without requiring external downloads.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

from omnispeed.cli._preflight import CLIPreflightError


@dataclass(frozen=True)
class PreparedProfileInputs:
    """Deterministic model input kwargs and exact post-expansion prefill length."""

    model_kwargs: dict[str, Any]
    actual_prefill_tokens: int
    batch_size: int
    input_digest: str
    media_summary: dict[str, Any]


def _parse_image_size(spec: str | tuple[int, int]) -> tuple[int, int]:
    if isinstance(spec, tuple):
        return max(28, int(spec[0])), max(28, int(spec[1]))
    txt = str(spec).lower().replace("x", ",")
    parts = [p.strip() for p in txt.split(",") if p.strip()]
    if len(parts) == 1:
        v = max(28, int(parts[0]))
        return v, v
    if len(parts) == 2:
        return max(28, int(parts[0])), max(28, int(parts[1]))
    raise CLIPreflightError(f"Invalid --image_size {spec!r}; expected 'H,W' or 'HxW' (e.g. '448x448').")


def _make_synthetic_pil_image(height: int, width: int, seed_offset: int) -> Any:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(42 + int(seed_offset))
    arr = rng.integers(0, 256, size=(int(height), int(width), 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_synthetic_audio(audio_sec: float, sr: int = 16000) -> Any:
    import numpy as np

    n_samples = max(sr // 10, int(round(float(audio_sec) * sr)))
    t = np.linspace(0.0, float(audio_sec), n_samples, dtype=np.float32)
    return (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _compute_digest(model_kwargs: dict[str, Any]) -> str:
    """Full-content cold-path SHA-256 digest over all input tensors and metadata (guarantees fair compare)."""
    h = hashlib.sha256()
    for k in sorted(model_kwargs):
        v = model_kwargs[k]
        h.update(k.encode("utf-8"))
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            h.update(str(tuple(v.shape)).encode("utf-8"))
            h.update(str(v.dtype).encode("utf-8"))
            flat = v.detach().cpu().contiguous()
            if flat.numel() > 0:
                import torch

                if flat.dtype == torch.bfloat16:
                    h.update(flat.view(torch.uint16).numpy().tobytes())
                else:
                    h.update(flat.numpy().tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()[:16]


def _pad_or_trim_text_ids(
    input_ids: Any,
    target_seq_len: int,
    *,
    pad_token_id: int,
    fill_token_id: int,
) -> tuple[Any, Any]:
    """Extend prompt tail with deterministic non-special text tokens when `target_seq_len > cur_len`."""
    import torch

    bsz, cur_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if target_seq_len <= cur_len:
        return input_ids, torch.ones((bsz, cur_len), dtype=torch.long, device=input_ids.device)
    extra = target_seq_len - cur_len
    tail = torch.full((bsz, extra), int(fill_token_id), dtype=input_ids.dtype, device=input_ids.device)
    ext_ids = torch.cat([input_ids, tail], dim=1)
    mask = torch.ones((bsz, target_seq_len), dtype=torch.long, device=input_ids.device)
    del pad_token_id
    return ext_ids, mask


def prepare_profile_inputs(
    *,
    model: Any,
    model_dir: Path,
    model_type: str,
    device: str,
    seq_len: int = 128,
    batch_size: int = 1,
    num_images: int = 0,
    image_size: str | tuple[int, int] = "448x448",
    video_frames: int = 0,
    audio_sec: float = 0.0,
    image_path: str | None = None,
    video_path: str | None = None,
    audio_path: str | None = None,
    prompt: str | None = None,
) -> PreparedProfileInputs:
    """Construct deterministic text or multimodal inputs on `device` (`local_files_only=True`)."""
    import torch

    dev = torch.device(device)
    bsz = max(1, int(batch_size))
    has_media = any(
        (
            int(num_images) > 0,
            int(video_frames) > 0,
            float(audio_sec) > 0.0,
            bool(image_path),
            bool(video_path),
            bool(audio_path),
        )
    )
    if not has_media:
        cfg = getattr(model, "config", None)
        vocab_sz = int(getattr(cfg, "vocab_size", getattr(getattr(cfg, "text_config", None), "vocab_size", 64)) or 64)
        gen = torch.Generator(device="cpu").manual_seed(42)
        ids = torch.randint(1, max(2, min(vocab_sz, 1024)), (bsz, max(4, int(seq_len))), generator=gen, dtype=torch.long).to(dev)
        kwargs: dict[str, Any] = {"input_ids": ids}
        if bsz > 1:
            kwargs["attention_mask"] = torch.ones((bsz, int(ids.shape[1])), dtype=torch.long, device=dev)
        return PreparedProfileInputs(
            model_kwargs=kwargs,
            actual_prefill_tokens=int(ids.shape[1]),
            batch_size=bsz,
            input_digest=_compute_digest(kwargs),
            media_summary={"mode": "text_only", "seq_len": int(ids.shape[1])},
        )

    if model_type == "tiny_llm":
        raise CLIPreflightError(
            "Multimodal flags (--num_images/--video_frames/--audio_sec/--image/--video/--audio) are not supported on TinyLLM."
        )

    h_img, w_img = _parse_image_size(image_size)
    images_list: list[Any] = []
    if image_path:
        from PIL import Image

        p_img = Path(image_path)
        if not p_img.is_file():
            raise CLIPreflightError(f"--image file does not exist: {p_img}")
        images_list.append(Image.open(p_img).convert("RGB").resize((w_img, h_img)))
    for i in range(max(0, int(num_images))):
        images_list.append(_make_synthetic_pil_image(h_img, w_img, seed_offset=i))

    videos_list: list[list[Any]] = []
    if int(video_frames) > 0:
        videos_list.append([_make_synthetic_pil_image(h_img, w_img, seed_offset=100 + i) for i in range(int(video_frames))])
    elif video_path:
        raise CLIPreflightError("--video file decoding requires --video_frames synthetic profiling or pre-extracted frames.")

    audios_list: list[Any] = []
    if float(audio_sec) > 0.0:
        audios_list.append(_make_synthetic_audio(float(audio_sec)))
    elif audio_path:
        raise CLIPreflightError("--audio file decoding requires --audio_sec synthetic profiling.")

    # LLaVA-OneVision custom offline multimodal path:
    if model_type in ("llava", "llava_qwen"):
        if not images_list:
            raise CLIPreflightError("LLaVA-OneVision multimodal profiling requires --num_images >= 1 or --image.")
        import transformers  # check_public: allow-lazy-hf

        tok = transformers.AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        img_proc = getattr(getattr(model, "get_vision_tower", lambda: None)(), "image_processor", None)
        if img_proc is None:
            raise CLIPreflightError(f"Could not resolve image_processor on LLaVA model at {model_dir}.")
        px = img_proc(images=images_list, return_tensors="pt")["pixel_values"]
        px = px.to(device=dev, dtype=next(model.parameters()).dtype)
        text_prompt = prompt or "Describe the image in detail."
        tok_ids = tok(text_prompt, return_tensors="pt")["input_ids"].to(dev)
        img_tok_t = torch.full((1, len(images_list)), -200, dtype=torch.long, device=dev)
        ids_1 = torch.cat([img_tok_t, tok_ids], dim=1)
        # Estimate expanded token length from actual processor crop count (supports 4D single-crop & 5D AnyRes):
        vt = getattr(model, "get_vision_tower", lambda: None)()
        per_crop = int(getattr(vt, "num_patches", 729) or 729)
        crops_per_img = int(px.shape[1]) if px.ndim == 5 else 1
        per_img_exp = max(per_crop, crops_per_img * per_crop + (per_crop if crops_per_img > 1 else 0))
        raw_t = int(ids_1.shape[1]) - len(images_list)
        if int(seq_len) > raw_t + len(images_list) * per_img_exp:
            extra_t = int(seq_len) - (raw_t + len(images_list) * per_img_exp)
            fill_id = int(tok.eos_token_id or 1)
            ids_1 = torch.cat([ids_1, torch.full((1, extra_t), fill_id, dtype=torch.long, device=dev)], dim=1)
        ids_b = ids_1.expand(bsz, -1).contiguous()
        px_b = px.repeat(bsz, *([1] * (px.ndim - 1))) if bsz > 1 else px
        actual_exp = int(ids_b.shape[1]) - len(images_list) + len(images_list) * per_img_exp
        kw_llava: dict[str, Any] = {
            "input_ids": ids_b,
            "attention_mask": torch.ones_like(ids_b),
            "images": px_b,
            "image_sizes": [(h_img, w_img)] * (len(images_list) * bsz),
        }
        return PreparedProfileInputs(
            model_kwargs=kw_llava,
            actual_prefill_tokens=actual_exp,
            batch_size=bsz,
            input_digest=_compute_digest(kw_llava),
            media_summary={
                "mode": "llava_image",
                "num_images": len(images_list),
                "num_crops": crops_per_img * len(images_list),
                "image_size": [h_img, w_img],
            },
        )

    # Standard HF AutoProcessor path (Qwen2.5-VL / Qwen3-VL / Qwen3.5 / Qwen2.5-Omni / Qwen3-Omni):
    try:
        import transformers  # check_public: allow-lazy-hf

        processor = transformers.AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    except Exception as exc:
        raise CLIPreflightError(
            f"Offline AutoProcessor load failed for {model_dir} (local_files_only=True): {exc}"
        ) from exc

    content: list[dict[str, Any]] = []
    for _ in images_list:
        content.append({"type": "image"})
    for _ in videos_list:
        content.append({"type": "video"})
    for _ in audios_list:
        content.append({"type": "audio"})
    content.append({"type": "text", "text": prompt or "Describe all visual and audio details concisely."})
    messages = [{"role": "user", "content": content}]
    try:
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        rendered = (prompt or "Describe the input.") + " "

    proc_kw: dict[str, Any] = {"text": [rendered] * bsz, "return_tensors": "pt", "padding": True}
    if images_list:
        proc_kw["images"] = images_list * bsz
    if videos_list:
        proc_kw["videos"] = videos_list * bsz
    if audios_list:
        proc_kw["audio"] = audios_list * bsz
    try:
        batch = processor(**proc_kw)
    except TypeError:
        proc_kw.pop("audio", None)
        if audios_list:
            proc_kw["audios"] = audios_list * bsz
        batch = processor(**proc_kw)

    model_dtype = next(model.parameters()).dtype if hasattr(model, "parameters") else torch.bfloat16
    model_kwargs: dict[str, Any] = {}
    for k, v in dict(batch).items():
        if isinstance(v, torch.Tensor):
            model_kwargs[k] = v.to(device=dev, dtype=model_dtype) if v.is_floating_point() else v.to(device=dev)
        else:
            model_kwargs[k] = v

    if "input_ids" in model_kwargs and int(seq_len) > int(model_kwargs["input_ids"].shape[1]):
        old_s = int(model_kwargs["input_ids"].shape[1])
        tok_obj = getattr(processor, "tokenizer", processor)
        pad_id = int(getattr(tok_obj, "pad_token_id", 0) or 0)
        enc_hi = tok_obj.encode(" hello", add_special_tokens=False) if hasattr(tok_obj, "encode") else [1]
        fill_id = int(enc_hi[0]) if enc_hi else 1
        ext_ids, ext_mask = _pad_or_trim_text_ids(
            model_kwargs["input_ids"], int(seq_len), pad_token_id=pad_id, fill_token_id=fill_id
        )
        extra_s = int(ext_ids.shape[1]) - old_s
        model_kwargs["input_ids"] = ext_ids
        model_kwargs["attention_mask"] = ext_mask
        # Keep any auxiliary sequence-aligned processor tensors (`position_ids`, `mm_token_type_ids`, etc.) in sync:
        for aux_k in ("mm_token_type_ids", "token_type_ids"):
            aux_v = model_kwargs.get(aux_k)
            if isinstance(aux_v, torch.Tensor) and aux_v.ndim >= 2 and int(aux_v.shape[-1]) == old_s:
                pad_tail = torch.zeros((*aux_v.shape[:-1], extra_s), dtype=aux_v.dtype, device=aux_v.device)
                model_kwargs[aux_k] = torch.cat([aux_v, pad_tail], dim=-1)
        pos_v = model_kwargs.get("position_ids")
        if isinstance(pos_v, torch.Tensor) and pos_v.ndim >= 2 and int(pos_v.shape[-1]) == old_s:
            last_p = pos_v[..., -1:]
            step_p = torch.arange(1, extra_s + 1, dtype=pos_v.dtype, device=pos_v.device).view(*([1] * (pos_v.ndim - 1)), extra_s)
            model_kwargs["position_ids"] = torch.cat([pos_v, last_p + step_p], dim=-1)

    actual_len = int(model_kwargs["input_ids"].shape[1]) if "input_ids" in model_kwargs else int(seq_len)
    return PreparedProfileInputs(
        model_kwargs=model_kwargs,
        actual_prefill_tokens=actual_len,
        batch_size=bsz,
        input_digest=_compute_digest(model_kwargs),
        media_summary={
            "mode": "multimodal",
            "num_images": len(images_list),
            "image_size": [h_img, w_img] if images_list else None,
            "video_frames": int(video_frames),
            "audio_sec": float(audio_sec),
            "actual_prefill_tokens": actual_len,
        },
    )


__all__ = [
    "PreparedProfileInputs",
    "prepare_profile_inputs",
]
