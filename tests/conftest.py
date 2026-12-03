# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Thin shared pytest fixtures and GPU/CPU test infrastructure (no heavy top-level imports)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import gc
import math
import os
from pathlib import Path
import sys
from typing import Any

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_env_var(name: str) -> str | None:
    """Resolve an environment variable from `os.environ` or repository-local `.env`."""
    val = os.environ.get(name)
    if val:
        return val
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def resolve_checkpoint_dir(env_name: str, folder_name: str) -> Path | None:
    """Locate a local checkpoint directory via explicit env var or configured checkpoint root."""
    direct = read_env_var(env_name)
    if direct and Path(direct).is_dir():
        return Path(direct)
    for anchor_key in ("OMNISPEED_CHECKPOINT_ROOT", "QWEN25_VL_3B_PATH"):
        anchor = read_env_var(anchor_key)
        if anchor:
            p = Path(anchor)
            cand = (p / folder_name) if p.name == "official" else (p.parent / folder_name)
            if cand.is_dir():
                return cand
    return None


def make_quadrant_image(
    size: int = 224,
    seed: int = 0,
    *,
    colors: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]] | None = None,
) -> Any:
    """Create a spatially asymmetric 4-quadrant RGB image sensitive to 2D window & M-RoPE order."""
    from PIL import Image

    img = Image.new("RGB", (size, size))
    half = size // 2
    pixels = img.load()
    assert pixels is not None
    if colors is not None:
        c0, c1, c2, c3 = colors
    else:
        c0 = ((220 + seed) % 255, (40 + seed) % 255, 40)
        c1 = (40, (200 + seed) % 255, 60)
        c2 = (40, 80, (220 + seed) % 255)
        c3 = (230, 200, (50 + seed) % 255)
    for y in range(size):
        for x in range(size):
            if y < half and x < half:
                pixels[x, y] = c0
            elif y < half:
                pixels[x, y] = c1
            elif x < half:
                pixels[x, y] = c2
            else:
                pixels[x, y] = c3
    return img


def make_sine_wave(num_samples: int = 24000, sr: int = 16000, freq: float = 440.0, amp: float = 0.3) -> Any:
    """Create a deterministic 1D mono sine wave tensor for audio/AV end-to-end tests."""
    import torch

    t = torch.arange(num_samples, dtype=torch.float32) / float(sr)
    return amp * torch.sin(2.0 * math.pi * freq * t)


def make_video_frames(num_frames: int = 4, size: int = 168) -> list[Any]:
    """Create deterministic RGB frames with distinct per-frame colors."""
    from PIL import Image

    return [
        Image.new("RGB", (size, size), ((50 + 40 * i) % 255, 120, (200 - 30 * i) % 255))
        for i in range(num_frames)
    ]


def release_cuda_model(*objs: Any) -> None:
    """Drop references and reclaim CUDA allocator memory between GPU test modules."""
    import torch

    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def cuda_zero_sync_guard(rt: Any | None = None, *, immediate: bool = False) -> Iterator[None]:
    """Arm `torch.cuda.set_sync_debug_mode('error')` on hot-path entry (or immediately) and always restore."""
    import torch

    prev_mode = torch.cuda.get_sync_debug_mode()
    prev_hook = getattr(rt, "_on_hot_path_enter", None) if rt is not None else None
    if rt is not None:
        rt._on_hot_path_enter = lambda: torch.cuda.set_sync_debug_mode("error")
    if immediate:
        torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        if rt is not None:
            rt._on_hot_path_enter = prev_hook
        torch.cuda.set_sync_debug_mode(prev_mode)


@pytest.fixture
def one_cpu_thread() -> Iterator[None]:
    """Opt-in fixture pinning PyTorch CPU intra-op threads to 1 and restoring on teardown."""
    import torch

    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)
