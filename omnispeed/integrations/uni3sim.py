# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Host-side `Uni³Sim` subprocess isolation bridge (`0` `sys.modules["src"]` pollution).

Layer L5 (`omnispeed.integrations.uni3sim`): validates optional `third_party/simulators/uni3sim`
(or `OMNISPEED_UNI3SIM_ROOT`) installation, `build/lru_sim.so` shared library, and Git LFS pointer
status with actionable setup instructions, and manages a persistent JSON-RPC `_uni3sim_worker`
subprocess reusing `KernelPredictionMemo` across invocations.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import atexit
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Mapping, Sequence

from omnispeed.runtime import ExecutionPlan, ExecutionRecord, to_profile_spec
from omnispeed.core.types import BackendCapabilityError

_GIT_LFS_HEADER = "version https://git-lfs.github.com/spec/v1"


def resolve_uni3sim_root(explicit_root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve `Uni³Sim` checkout root via explicit argument, `OMNISPEED_UNI3SIM_ROOT`, or submodule path."""
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()
    env_root = os.environ.get("OMNISPEED_UNI3SIM_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root / "third_party" / "simulators" / "uni3sim").resolve()


def _is_git_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        if path.stat().st_size > 1024:
            return False
        head = path.read_text(encoding="utf-8", errors="ignore")[:128]
        return head.startswith(_GIT_LFS_HEADER)
    except OSError:
        return False


def validate_uni3sim_installation(
    uni3sim_root: str | os.PathLike[str] | None = None,
    *,
    hardware: str = "nvidia_a800",
    require_lru_so: bool | None = None,
) -> Path:
    """Validate `Uni³Sim` submodule presence, Git LFS status, and `build/lru_sim.so` C library."""
    root = resolve_uni3sim_root(uni3sim_root)
    hw_yaml = root / "configs" / "hardware" / f"{hardware}.yaml"
    kernel_init = root / "src" / "kernel" / "hardware_spec.py"

    if not root.is_dir() or not kernel_init.is_file():
        raise BackendCapabilityError(
            f"Uni³Sim optional simulator not initialized at {root}. "
            "Run: `git submodule update --init third_party/simulators/uni3sim` "
            "(or set `OMNISPEED_UNI3SIM_ROOT=/path/to/uni3sim`)."
        )
    if not hw_yaml.is_file():
        raise BackendCapabilityError(
            f"Unsupported or missing Uni³Sim hardware specification `{hardware}.yaml` under {root / 'configs' / 'hardware'}."
        )
    if _is_git_lfs_pointer(hw_yaml):
        raise BackendCapabilityError(
            f"Uni³Sim hardware config {hw_yaml} is an unpulled Git LFS pointer. "
            f"Run: `git -C {root} lfs pull`."
        )

    check_so = (sys.platform == "linux") if require_lru_so is None else bool(require_lru_so)
    lru_so = root / "build" / "lru_sim.so"
    if check_so and not lru_so.is_file():
        raise BackendCapabilityError(
            f"Uni³Sim L2 cache simulator library `{lru_so}` is not compiled. "
            f"Run: `cd {root} && mkdir -p build && gcc -O3 -shared -fPIC -o build/lru_sim.so src/kernel/csrc/lru_sim.c -lm`."
        )
    return root


class Uni3SimSession:
    """Persistent isolated subprocess session keeping `KernelPredictionMemo` warm with zero host `src` imports."""

    def __init__(self, uni3sim_root: str | os.PathLike[str] | None = None, *, hardware: str = "nvidia_a800") -> None:
        self.root = validate_uni3sim_installation(uni3sim_root, hardware=hardware)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=64)
        self._start_worker()

    @staticmethod
    def _readline_with_timeout(stream: Any, timeout_s: float) -> str:
        box: list[Any] = []

        def _reader() -> None:
            try:
                box.append(("ok", stream.readline()))
            except Exception as exc:  # noqa: BLE001
                box.append(("err", exc))

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout_s)
        if not box:
            raise TimeoutError(f"Uni³Sim worker did not respond within {timeout_s:.1f}s.")
        kind, val = box[0]
        if kind == "err":
            raise val
        return str(val)

    def _start_worker(self) -> None:
        env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parents[2])
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{prev_pp}" if prev_pp else repo_root
        self._stderr_tail.clear()
        proc = subprocess.Popen(
            [sys.executable, "-m", "omnispeed.integrations._uni3sim_worker", "--uni3sim-root", str(self.root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

        def _drain_stderr(stream: Any, sink: deque[str]) -> None:
            try:
                for line in stream:
                    sink.append(line.rstrip("\r\n"))
            except Exception:  # noqa: BLE001
                pass

        if proc.stderr is not None:
            threading.Thread(target=_drain_stderr, args=(proc.stderr, self._stderr_tail), daemon=True).start()

        try:
            assert proc.stdout is not None
            ready_line = self._readline_with_timeout(proc.stdout, 30.0).strip()
            if not ready_line:
                err_txt = "\n".join(self._stderr_tail)
                raise BackendCapabilityError(f"Uni³Sim worker failed to start: {err_txt.strip()}")
            banner = json.loads(ready_line)
            if not isinstance(banner, dict) or banner.get("status") != "ready":
                raise BackendCapabilityError(f"Unexpected Uni³Sim worker banner: {banner!r}")
        except Exception as exc:
            proc.kill()
            proc.wait()
            if isinstance(exc, BackendCapabilityError):
                raise
            raise BackendCapabilityError(f"Invalid Uni³Sim worker handshake: {exc}") from exc
        self._proc = proc

    def request(self, payload: Mapping[str, Any], *, timeout_s: float = 30.0) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start_worker()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                resp_line = self._readline_with_timeout(self._proc.stdout, timeout_s).strip()
                if not resp_line:
                    err_txt = "\n".join(self._stderr_tail)
                    raise BackendCapabilityError(f"Uni³Sim worker terminated unexpectedly: {err_txt.strip()}")
                resp = json.loads(resp_line)
            except Exception as exc:
                if self._proc is not None:
                    self._proc.kill()
                    self._proc.wait()
                    self._proc = None
                if isinstance(exc, BackendCapabilityError):
                    raise
                raise BackendCapabilityError(f"Uni³Sim worker communication failure: {exc}") from exc
            if not resp.get("ok", False):
                raise BackendCapabilityError(f"Uni³Sim simulation error: {resp.get('error')}")
            return resp

    def simulate_spec(self, profile_spec: Mapping[str, Any], *, hardware: str = "nvidia_a800") -> dict[str, Any]:
        validate_uni3sim_installation(self.root, hardware=hardware)
        resp = self.request({"cmd": "simulate", "hardware": hardware, "profile_spec": dict(profile_spec)})
        return dict(resp["report"])

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                        proc.stdin.flush()
                    proc.wait(timeout=2.0)
                except Exception:  # noqa: BLE001
                    proc.kill()

    def __enter__(self) -> Uni3SimSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()


_DEFAULT_SESSION: Uni3SimSession | None = None
_DEFAULT_SESSION_LOCK = threading.Lock()


def _close_default_session() -> None:
    global _DEFAULT_SESSION
    with _DEFAULT_SESSION_LOCK:
        if _DEFAULT_SESSION is not None:
            _DEFAULT_SESSION.close()
            _DEFAULT_SESSION = None


atexit.register(_close_default_session)


def get_shared_uni3sim_session(
    uni3sim_root: str | os.PathLike[str] | None = None,
    *,
    hardware: str = "nvidia_a800",
) -> Uni3SimSession:
    global _DEFAULT_SESSION
    target_root = resolve_uni3sim_root(uni3sim_root)
    with _DEFAULT_SESSION_LOCK:
        if _DEFAULT_SESSION is None or _DEFAULT_SESSION.root != target_root:
            if _DEFAULT_SESSION is not None:
                _DEFAULT_SESSION.close()
            _DEFAULT_SESSION = Uni3SimSession(target_root, hardware=hardware)
        return _DEFAULT_SESSION


def run_uni3sim_profile(
    *,
    plan: ExecutionPlan,
    config_dict: Mapping[str, Any],
    hardware: str = "nvidia_a800",
    seq_len: int = 128,
    max_new_tokens: int = 8,
    batch_size: int = 1,
    records: Sequence[ExecutionRecord | Mapping[str, Any]] | None = None,
    fuse_projections: bool = True,
    decode_graph: bool = False,
    uni3sim_root: str | os.PathLike[str] | None = None,
    session: Uni3SimSession | None = None,
) -> dict[str, Any]:
    """Lower `plan + config_dict` to `ProfileSpec` and execute GPU-free `Uni³Sim` simulation in an isolated worker."""
    prof_spec = to_profile_spec(
        plan,
        config_dict,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        records=records,
        fuse_projections=fuse_projections,
        decode_graph=decode_graph,
    )
    sess = session or get_shared_uni3sim_session(uni3sim_root, hardware=hardware)
    return sess.simulate_spec(prof_spec, hardware=hardware)


__all__ = [
    "Uni3SimSession",
    "get_shared_uni3sim_session",
    "resolve_uni3sim_root",
    "run_uni3sim_profile",
    "validate_uni3sim_installation",
]
