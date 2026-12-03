# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lightweight cold-path standard-library logging for OmniSpeed (zero `torch`, zero hot-path overhead).

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library.
Follows Python library hygiene: attaches `NullHandler()` by default so importing `omnispeed` never
hijacks host (`ms-swift` / `lmms-eval` / user) root loggers. Hot-path forward/decode code MUST NOT
invoke logger calls; use opt-in `rt.trace_scope()` / `rt.explain()` instead.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import logging
import os
import sys

_ROOT_NAME = "omnispeed"
_ENV_LEVEL = "OMNISPEED_LOG_LEVEL"


def _is_rank_zero() -> bool:
    for key in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        val = os.environ.get(key)
        if val is not None and val.strip() != "":
            try:
                return int(val) == 0
            except ValueError:
                return True
    return True


class _RankZeroFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        del record
        return _is_rank_zero()


def _ensure_root_logger() -> logging.Logger:
    root = logging.getLogger(_ROOT_NAME)
    if not root.handlers:
        root.addHandler(logging.NullHandler())
    env_lvl = os.environ.get(_ENV_LEVEL, "").strip().upper()
    if env_lvl in ("DEBUG", "INFO", "WARNING", "WARN", "ERROR", "CRITICAL"):
        configure_cli_logging(env_lvl)
    return root


def configure_cli_logging(level: str | None = None) -> logging.Logger:
    """Attach a rank0-only `stderr` handler on the `omnispeed` namespace without touching `stdout`."""
    root = logging.getLogger(_ROOT_NAME)
    lvl_name = (level or os.environ.get(_ENV_LEVEL) or "INFO").strip().upper()
    lvl = getattr(logging, lvl_name, logging.INFO)
    root.setLevel(lvl)
    has_stream = any(getattr(h, "_omnispeed_stderr_handler", False) for h in root.handlers)
    if not has_stream:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("[%(name)s %(levelname)s] %(message)s"))
        h.addFilter(_RankZeroFilter())
        setattr(h, "_omnispeed_stderr_handler", True)
        root.addHandler(h)
    root.propagate = False
    return root


def get_logger(name: str = _ROOT_NAME) -> logging.Logger:
    """Return a namespaced cold-path logger (`omnispeed.*`)."""
    _ensure_root_logger()
    full = name if name == _ROOT_NAME or name.startswith(f"{_ROOT_NAME}.") else f"{_ROOT_NAME}.{name}"
    return logging.getLogger(full)


__all__ = [
    "configure_cli_logging",
    "get_logger",
]
