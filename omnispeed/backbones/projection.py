# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`ManagedProjection`, `FusedProjection`, and `SubProjectionView` for orthogonal slicing, fusion, and quantization.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Mapping
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.core.backend_registry import LinearBackend
from omnispeed.core.regions import get_contiguous_span
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError, ProjectionAxisSpec


def is_group_aligned_indices(sel: torch.Tensor | tuple[int, ...], group_size: int) -> tuple[bool, torch.Tensor | None]:
    """Check whether 1D sorted/contiguous indices consist strictly of complete `group_size` blocks.

    Returns `(is_aligned, group_indices_or_None)`. Uses host checks only on Python tuples or CPU tensors;
    for CUDA tensors checks shape divisibility and returns block start division `sel[::group_size] // group_size`.
    """
    if group_size <= 1:
        t = sel if isinstance(sel, torch.Tensor) else torch.tensor(sel, dtype=torch.int64)
        return True, t
    if isinstance(sel, tuple):
        n = len(sel)
        if n % group_size != 0:
            return False, None
        groups: list[int] = []
        for off in range(0, n, group_size):
            g0 = sel[off]
            if g0 % group_size != 0 or sel[off : off + group_size] != tuple(range(g0, g0 + group_size)):
                return False, None
            groups.append(g0 // group_size)
        return True, torch.tensor(groups, dtype=torch.int64)
    n = int(sel.shape[0])
    if n % group_size != 0:
        return False, None
    if sel.device.type == "cpu":
        vals = [int(v) for v in sel.reshape(-1)]
        groups = []
        for off in range(0, n, group_size):
            g0 = vals[off]
            if g0 % group_size != 0 or vals[off : off + group_size] != list(range(g0, g0 + group_size)):
                return False, None
            groups.append(g0 // group_size)
        return True, torch.tensor(groups, dtype=torch.int64)
    span = get_contiguous_span(sel)
    if span is not None:
        c0, c1 = span
        if c0 % group_size == 0 and (c1 - c0) == n and n % group_size == 0:
            return True, torch.arange(c0 // group_size, c1 // group_size, device=sel.device, dtype=torch.int64)
    return False, None


class ManagedProjection:
    """Controlled linear projection view honoring logical unit size, coupled axes, and attached `LinearBackend`."""

    def __init__(self, name: str, module: nn.Module, axes: Mapping[str, ProjectionAxisSpec]) -> None:
        self._name = name
        self._module = module
        self._axes: dict[str, ProjectionAxisSpec] = dict(axes)
        self._backend: LinearBackend | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def module(self) -> nn.Module:
        return getattr(self._module, "base_layer", self._module)

    @property
    def raw_module(self) -> nn.Module:
        return self._module

    @property
    def axes(self) -> Mapping[str, ProjectionAxisSpec]:
        return self._axes

    @property
    def backend(self) -> LinearBackend | None:
        return self._backend

    def set_module(self, module: nn.Module) -> None:
        self._module = module

    def add_axis(self, spec: ProjectionAxisSpec) -> None:
        self._axes[spec.axis_name] = spec

    def reset_axes(self, axes: Mapping[str, ProjectionAxisSpec]) -> None:
        self._axes = dict(axes)

    def attach_backend(self, backend: LinearBackend | None) -> None:
        self._backend = backend

    def expand_axis_indices(
        self,
        axis_name: str,
        unit_indices: torch.Tensor,
        *,
        fields: tuple[str, ...] | None = None,
    ) -> torch.Tensor:
        if axis_name not in self._axes:
            raise ConfigValidationError(f"Axis {axis_name!r} not declared on projection {self._name!r}.")
        spec = self._axes[axis_name]
        idx = unit_indices.to(dtype=torch.int64)
        if spec.segments:
            sel_segs = tuple(s for s in spec.segments if fields is None or s.field in fields)
            if not sel_segs:
                raise ConfigValidationError(f"No segments matched fields={fields!r} on {self._name!r}.")
            if idx.numel() == 0:
                return idx[:0]
            intra_unit = (
                len({s.unit_stride for s in sel_segs}) == 1
                and all(s.offset + s.width <= s.unit_stride for s in sel_segs)
            )
            if intra_unit:
                stride = sel_segs[0].unit_stride
                u_off = torch.cat(
                    [torch.arange(s.offset, s.offset + s.width, device=idx.device, dtype=torch.int64) for s in sel_segs],
                    dim=0,
                )
                return (idx[:, None] * stride + u_off[None, :]).reshape(-1)
            return torch.cat(
                [
                    (
                        s.offset
                        + idx[:, None] * s.unit_stride
                        + torch.arange(s.width, device=idx.device, dtype=torch.int64)[None, :]
                    ).reshape(-1)
                    for s in sel_segs
                ],
                dim=0,
            )
        u = spec.unit_size
        if u == 1:
            return idx
        if spec.interleaved_fields:
            num_fields = len(spec.interleaved_fields)
            sub_u = u // num_fields
            stride = spec.num_units * sub_u
            f_indices = (
                range(num_fields)
                if fields is None
                else [spec.interleaved_fields.index(f) for f in fields if f in spec.interleaved_fields]
            )
            sub_off = torch.arange(sub_u, device=idx.device, dtype=torch.int64)
            return torch.cat(
                [(f_idx * stride) + (idx[:, None] * sub_u + sub_off[None, :]).reshape(-1) for f_idx in f_indices],
                dim=0,
            )
        offsets = torch.arange(u, device=idx.device, dtype=torch.int64)
        return (idx[:, None] * u + offsets[None, :]).reshape(-1)

    def project(
        self,
        x: torch.Tensor,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        *,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        if self._backend is not None:
            if hasattr(self._module, "base_layer"):
                if in_sel is not None or out_sel is not None:
                    raise BackendCapabilityError(
                        f"Subset projection on {self._name!r} wraps an unmerged PEFT/LoRA adapter."
                    )
                lora_fn = getattr(self._module, "_omni_lora_delta", None)
                if callable(lora_fn):
                    return self._backend(x, prefer_ref=prefer_ref) + lora_fn(x)
                return self._module(x)
            return self._backend(
                x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=prefer_ref
            )

        if in_sel is None and out_sel is None:
            return self._module(x)
        base = self.module
        if hasattr(self._module, "base_layer"):
            raise BackendCapabilityError(
                f"Subset projection on {self._name!r} ({type(self._module).__name__}) wraps an unmerged PEFT/LoRA adapter; "
                "merge adapter weights before applying subset Skip."
            )
        proj_fn = getattr(base, "project_subset", None)
        if callable(proj_fn):
            return proj_fn(x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=prefer_ref)

        w_raw = getattr(base, "weight", None)
        if not isinstance(w_raw, torch.Tensor) or w_raw.ndim != 2 or not w_raw.is_floating_point():
            raise BackendCapabilityError(
                f"Subset projection on {self._name!r} ({type(base).__name__}) requires a 2D floating-point weight; "
                "quantized/packed layers (e.g., Humming WINT4) do not support runtime weight slicing."
            )
        w_sub: torch.Tensor = w_raw
        b_sub: torch.Tensor | None = getattr(base, "bias", None)
        x_sub = x
        if out_sel is not None:
            o_idx = out_sel.to(device=w_sub.device, dtype=torch.int64)
            w_sub = w_sub.index_select(0, o_idx)
            if isinstance(b_sub, torch.Tensor):
                b_sub = b_sub.index_select(0, o_idx)
        if in_sel is not None:
            i_idx = in_sel.to(device=w_sub.device, dtype=torch.int64)
            w_sub = w_sub.index_select(1, i_idx)
            if not x_is_compact:
                x_sub = x_sub.index_select(-1, i_idx.to(device=x.device))
        return F.linear(x_sub, w_sub, b_sub)


@dataclass(frozen=True)
class FusionGroupSpec:
    """Backbone-declared output-dimension projection fusion group (e.g. `qkv`, `gate_up`)."""

    group_name: str
    parent_attr_path: str
    fused_attr_name: str
    member_Projection_keys: tuple[str, ...]
    member_attrs: tuple[str, ...]
    split_sizes: tuple[int, ...]


class FusedProjection(nn.Module):
    """Output-dimension fused projection (`QKV` or `gate_up`) supporting BF16, `W4G128`, and Humming backends."""

    def __init__(
        self,
        *,
        member_names: tuple[str, ...],
        split_sizes: tuple[int, ...],
        layout: Literal["concat", "block_interleave_128"] = "concat",
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        backend: LinearBackend | None = None,
    ) -> None:
        super().__init__()
        if len(member_names) != len(split_sizes):
            raise ConfigValidationError("FusedProjection member_names and split_sizes must have equal length.")
        self.member_names = member_names
        self.split_sizes = split_sizes
        self.layout = layout
        self._backend = backend
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None  # type: ignore[assignment]
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None  # type: ignore[assignment]

        offsets: list[tuple[int, int]] = []
        cur = 0
        for sz in split_sizes:
            offsets.append((cur, cur + sz))
            cur += sz
        self._member_slices: dict[str, tuple[int, int]] = dict(zip(member_names, offsets))
        self._ephemeral_x_ref: weakref.ref[torch.Tensor] | None = None
        self._ephemeral_key: tuple[Any, ...] | None = None
        self._ephemeral_splits: dict[str, torch.Tensor] | None = None
        self._consumed_members: set[str] = set()
        self.call_count: int = 0

    def clear_ephemeral_cache(self) -> None:
        self._ephemeral_x_ref = None
        self._ephemeral_key = None
        self._ephemeral_splits = None
        self._consumed_members.clear()

    def _raw_full_gemm(self, x: torch.Tensor, *, prefer_ref: bool = False) -> torch.Tensor:
        self.call_count += 1
        if self._backend is not None:
            return self._backend(x, prefer_ref=prefer_ref)
        assert isinstance(self.weight, torch.Tensor)
        return F.linear(x, self.weight, self.bias)

    def forward_split(self, x: torch.Tensor, *, prefer_ref: bool = False) -> tuple[torch.Tensor, ...]:
        full = self._raw_full_gemm(x, prefer_ref=prefer_ref)
        if self.layout == "block_interleave_128":
            n_blk = self.split_sizes[0] // 128
            reshaped = full.view(*x.shape[:-1], n_blk, 2, 128)
            g = reshaped[..., 0, :].reshape(*x.shape[:-1], self.split_sizes[0])
            u = reshaped[..., 1, :].reshape(*x.shape[:-1], self.split_sizes[1])
            return (g, u)
        return tuple(torch.split(full, self.split_sizes, dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._raw_full_gemm(x, prefer_ref=False)

    def member_forward(
        self,
        member: str,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        s0, s1 = self._member_slices[member]
        # Full-width call deduplication: calling `q_proj(x), k_proj(x), v_proj(x)` on the SAME `x` executes 1 GEMM!
        # Clearing once `member` repeats or all members are consumed prevents stale hits when CPython/CUDAGraph recycles `id(x)`.
        if in_sel is None and out_sel is None:
            ver = x._version if not torch.is_inference_mode_enabled() else 0
            cpu_sig = (
                ctypes.string_at(x.data_ptr(), min(16, x.numel() * x.element_size()))
                if (not x.is_cuda and x.is_contiguous() and x.numel() > 0)
                else b""
            )
            ekey = (
                id(x),
                x.data_ptr(),
                ver,
                tuple(x.shape),
                prefer_ref,
                torch.is_grad_enabled(),
                torch.cuda.is_current_stream_capturing() if x.is_cuda else False,
                cpu_sig,
            )
            same_live_x = self._ephemeral_x_ref is not None and self._ephemeral_x_ref() is x
            if (not same_live_x) or self._ephemeral_key != ekey or self._ephemeral_splits is None or member in self._consumed_members:
                parts = self.forward_split(x, prefer_ref=prefer_ref)
                self_ref = weakref.ref(self)
                self._ephemeral_x_ref = weakref.ref(
                    x, lambda _r, sr=self_ref: (s := sr()) is not None and s.clear_ephemeral_cache()
                )
                self._ephemeral_key = ekey
                self._ephemeral_splits = dict(zip(self.member_names, parts))
                self._consumed_members = {member}
            else:
                self._consumed_members.add(member)
            out = self._ephemeral_splits[member]
            if len(self._consumed_members) >= len(self.member_names):
                self.clear_ephemeral_cache()
            return out

        if self.layout == "block_interleave_128":
            m_idx = self.member_names.index(member)
            n_blk = self.split_sizes[0] // 128
            dev = x.device
            base_rows = (
                (torch.arange(n_blk, device=dev, dtype=torch.int64)[:, None] * 256 + m_idx * 128)
                + torch.arange(128, device=dev, dtype=torch.int64)[None, :]
            ).reshape(-1)
            eff_rows = base_rows.index_select(0, out_sel.to(dev)) if out_sel is not None else base_rows
        else:
            dev = x.device
            eff_rows = (
                (out_sel.to(device=dev, dtype=torch.int64) + s0)
                if out_sel is not None
                else torch.arange(s0, s1, device=dev, dtype=torch.int64)
            )

        if self._backend is not None:
            if not self._backend.supports_row_slice:
                if out_sel is not None and int(out_sel.shape[0]) == 0:
                    return x.new_zeros((*x.shape[:-1], 0))
                if in_sel is None:
                    m_out = self.member_forward(member, x, prefer_ref=prefer_ref)
                    return m_out.index_select(-1, out_sel.to(dev)) if out_sel is not None else m_out
                if int(in_sel.shape[0]) == 0:
                    return self._backend(x, in_sel=in_sel, out_sel=eff_rows, x_is_compact=x_is_compact, prefer_ref=prefer_ref)
                i_idx = in_sel.to(device=dev, dtype=torch.int64)
                if x_is_compact:
                    x_eff = x.new_zeros((*x.shape[:-1], self._backend.in_features))
                    x_eff.index_copy_(-1, i_idx, x)
                else:
                    col_m = x.new_zeros(self._backend.in_features)
                    col_m.index_fill_(0, i_idx, 1.0)
                    x_eff = x * col_m
                parts = self.forward_split(x_eff, prefer_ref=prefer_ref)
                m_out = parts[self.member_names.index(member)]
                return m_out.index_select(-1, out_sel.to(dev)) if out_sel is not None else m_out
            return self._backend(x, in_sel=in_sel, out_sel=eff_rows, x_is_compact=x_is_compact, prefer_ref=prefer_ref)

        assert isinstance(self.weight, torch.Tensor)
        w_sub = self.weight.index_select(0, eff_rows.to(self.weight.device))
        b_sub = self.bias.index_select(0, eff_rows.to(self.bias.device)) if isinstance(self.bias, torch.Tensor) else None
        x_sub = x
        if in_sel is not None:
            i_idx = in_sel.to(device=w_sub.device, dtype=torch.int64)
            w_sub = w_sub.index_select(1, i_idx)
            if not x_is_compact:
                x_sub = x_sub.index_select(-1, i_idx.to(x.device))
        return F.linear(x_sub, w_sub, b_sub)


class SubProjectionView(nn.Module):
    """Independent `q/k/v/gate/up` module view backed by a `FusedProjection`."""

    def __init__(
        self,
        fused: FusedProjection,
        member: str,
        in_features: int,
        out_features: int,
        *,
        orig_mod: nn.Module | None = None,
        runtime: Any = None,
    ) -> None:
        super().__init__()
        self._fused = fused
        self.member = member
        self.in_features = in_features
        self.out_features = out_features
        object.__setattr__(self, "_orig_mod", orig_mod)
        object.__setattr__(self, "_runtime", runtime)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rt = getattr(self, "_runtime", None)
        orig_m = getattr(self, "_orig_mod", None)
        if (
            orig_m is not None
            and rt is not None
            and rt.is_bypassed
        ):
            w = getattr(orig_m, "weight", None)
            if isinstance(w, torch.Tensor) and w.numel() > 0 and w.device.type != "cpu":
                return orig_m(x)
        return self._fused.member_forward(self.member, x)

    def project_subset(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        return self._fused.member_forward(
            self.member, x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=prefer_ref
        )


def add_swiglu_ffn_specs(projections: dict[str, ProjectionAxisSpec], prefix: str, inter_size: int) -> None:
    """Register coupled `gate_proj / up_proj / down_proj` SwiGLU projection axes."""
    g, u, d = f"{prefix}.gate_proj", f"{prefix}.up_proj", f"{prefix}.down_proj"
    projections[g] = ProjectionAxisSpec("ffn_channel", 0, inter_size, 1, coupled_projections=(u, d), role="ffn_gate")
    projections[u] = ProjectionAxisSpec("ffn_channel", 0, inter_size, 1, coupled_projections=(g, d), role="ffn_up")
    projections[d] = ProjectionAxisSpec("ffn_channel", 1, inter_size, 1, coupled_projections=(g, u), role="ffn_down")


def add_2layer_mlp_specs(
    projections: dict[str, ProjectionAxisSpec],
    prefix: str,
    inter_size: int,
    *,
    up_name: str = "up_proj",
    down_name: str = "down_proj",
    quantizable: bool = True,
) -> None:
    """Register coupled 2-layer non-gated MLP (`fc1/up_proj` + `fc2/down_proj`) projection axes."""
    u, d = f"{prefix}.{up_name}", f"{prefix}.{down_name}"
    projections[u] = ProjectionAxisSpec(
        "ffn_channel", 0, inter_size, 1, coupled_projections=(d,), role="ffn_up", quantizable=quantizable
    )
    projections[d] = ProjectionAxisSpec(
        "ffn_channel", 1, inter_size, 1, coupled_projections=(u,), role="ffn_down", quantizable=quantizable
    )


def _resolve_optional_attr(root: Any, dotted_path: str) -> Any:
    cur = root
    for part in dotted_path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def bind_layer_projections(
    spec: Any,
    prefix: str,
    layers: Iterable[nn.Module],
    extractors: tuple[tuple[str, str | Callable[[nn.Module], Any]], ...],
    out: dict[str, ManagedProjection] | None = None,
) -> dict[str, ManagedProjection]:
    """Defensively bind `ManagedProjection` wrappers (skips missing attributes on pre-fused QKV/gate_up layers)."""
    projs = {} if out is None else out
    for i, blk in enumerate(layers):
        for suffix, getter in extractors:
            mod = _resolve_optional_attr(blk, getter) if isinstance(getter, str) else getter(blk)
            if mod is None:
                continue
            key = f"{prefix}.layer.{i}.{suffix}"
            if key not in spec.projections:
                continue
            ax = spec.projections[key]
            projs[key] = ManagedProjection(key, mod, {ax.axis_name: ax})
    return projs


def build_decoder_fusion_groups(
    num_layers: int,
    *,
    layer_prefix: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    inter_size: int,
    component: str = "llm",
    ffn_schemas: tuple[Any, ...] = (),
) -> tuple[FusionGroupSpec, ...]:
    """Build standard `(qkv_proj, gate_up_proj)` `FusionGroupSpec` descriptors across `num_layers`."""
    q_sz, kv_sz = num_heads * head_dim, num_kv_heads * head_dim
    groups: list[FusionGroupSpec] = []
    for i in range(num_layers):
        l_attr = f"{layer_prefix}.{i}" if layer_prefix else str(i)
        p_key = f"{component}.layer.{i}"
        groups.append(
            FusionGroupSpec(
                group_name=f"{p_key}.attn.qkv",
                parent_attr_path=f"{l_attr}.self_attn",
                fused_attr_name="qkv_proj",
                member_Projection_keys=(f"{p_key}.attn.q_proj", f"{p_key}.attn.k_proj", f"{p_key}.attn.v_proj"),
                member_attrs=("q_proj", "k_proj", "v_proj"),
                split_sizes=(q_sz, kv_sz, kv_sz),
            )
        )
        if i < len(ffn_schemas) and getattr(ffn_schemas[i], "is_moe", False):
            continue
        eff_inter = (
            int(ffn_schemas[i].dense_inter_size)
            if (i < len(ffn_schemas) and getattr(ffn_schemas[i], "dense_inter_size", 0) > 0)
            else inter_size
        )
        groups.append(
            FusionGroupSpec(
                group_name=f"{p_key}.ffn.gate_up",
                parent_attr_path=f"{l_attr}.mlp",
                fused_attr_name="gate_up_proj",
                member_Projection_keys=(f"{p_key}.ffn.gate_proj", f"{p_key}.ffn.up_proj"),
                member_attrs=("gate_proj", "up_proj"),
                split_sizes=(eff_inter, eff_inter),
            )
        )
    return tuple(groups)


def bind_projector_mlp(
    spec: Any,
    projs: dict[str, ManagedProjection],
    prefix: str,
    merger: Any,
    *,
    up_name: str = "fc1",
    down_name: str = "fc2",
) -> None:
    """Bind 2-layer projector MLP (`merger.mlp[0/2]` or `merger.linear_fc1/linear_fc2` or `merger.fc1/fc2`)."""
    if merger is None:
        return
    mlp_seq = getattr(merger, "mlp", None)
    if isinstance(mlp_seq, nn.Sequential) and len(mlp_seq) >= 3:
        m_up, m_dn = mlp_seq[0], mlp_seq[2]
    else:
        m_up = getattr(merger, "linear_fc1", getattr(merger, "fc1", getattr(merger, "proj1", None)))
        m_dn = getattr(merger, "linear_fc2", getattr(merger, "fc2", getattr(merger, "proj2", None)))
    u_key, d_key = f"{prefix}.{up_name}", f"{prefix}.{down_name}"
    if isinstance(m_up, nn.Module) and u_key in spec.projections:
        ax_u = spec.projections[u_key]
        projs[u_key] = ManagedProjection(u_key, m_up, {ax_u.axis_name: ax_u})
    if isinstance(m_dn, nn.Module) and d_key in spec.projections:
        ax_d = spec.projections[d_key]
        projs[d_key] = ManagedProjection(d_key, m_dn, {ax_d.axis_name: ax_d})


def clear_ephemeral_on_proj(*projs: Any) -> None:
    """Clear `FusedProjection` ephemeral split caches on any `SubProjectionView` / `ManagedProjection`."""
    for p in projs:
        mod = getattr(p, "raw_module", p)
        fused = getattr(mod, "_fused", mod)
        if isinstance(fused, FusedProjection):
            fused.clear_ephemeral_cache()


__all__ = [
    "FusedProjection",
    "FusionGroupSpec",
    "ManagedProjection",
    "SubProjectionView",
    "add_2layer_mlp_specs",
    "add_swiglu_ffn_specs",
    "bind_layer_projections",
    "bind_projector_mlp",
    "build_decoder_fusion_groups",
    "clear_ephemeral_on_proj",
    "is_group_aligned_indices",
]
