# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Dual-axis `LowRankFFNReplace` (`operator_replace`) with `per_proj / shared_in` & `1x / 2x` residency.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `omnispeed.compressors.ops`,
`torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.compressors.ops import _call_proj
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.state import PrepareContext
from omnispeed.core.types import (
    ALL_ACTIVE,
    ActionEffectSpec,
    ConfigValidationError,
    LLM_FFN_DOWN_IN,
    LLM_FFN_IN,
    ModelSpecProtocol,
    Phase,
    ProjectionAxisSpec,
    Region,
    Replace,
)


def _make_empty_or_std_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool,
    device: torch.device | None,
    dtype: torch.dtype | None,
    empty_init: bool,
) -> nn.Linear:
    if not empty_init:
        return nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
    mod = nn.Linear.__new__(nn.Linear)
    nn.Module.__init__(mod)
    mod.in_features = int(in_features)
    mod.out_features = int(out_features)
    kw: dict[str, Any] = {}
    if device is not None:
        kw["device"] = device
    if dtype is not None:
        kw["dtype"] = dtype
    mod.weight = nn.Parameter(torch.empty((out_features, in_features), **kw))
    if bias:
        mod.bias = nn.Parameter(torch.empty((out_features,), **kw))
    else:
        mod.register_parameter("bias", None)
    return mod


def _svd_factorize_2d(
    weight: torch.Tensor,
    rank: int,
    scale_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(U: [N, r], V: [r, K])` in FP32 with max-abs positive sign canonicalization."""
    w_f32 = weight.detach().to(torch.float32)
    if scale_in is not None:
        s = scale_in.to(device=w_f32.device, dtype=torch.float32).clamp(min=1e-6)
        w_scaled = w_f32 * s[None, :]
        u_svd, s_vals, vh_svd = torch.linalg.svd(w_scaled, full_matrices=False)
        r_eff = min(rank, int(s_vals.shape[0]))
        u_sub = u_svd[:, :r_eff]
        vh_sub = vh_svd[:r_eff, :]
        if r_eff > 0 and int(u_sub.shape[0]) > 0:
            max_r = u_sub.abs().argmax(dim=0, keepdim=True)
            signs = torch.where(u_sub.gather(0, max_r).squeeze(0) < 0, -1.0, 1.0)
            u_sub = u_sub * signs[None, :]
            vh_sub = vh_sub * signs[:, None]
        s_root = s_vals[:r_eff].sqrt()
        u_out = u_sub * s_root[None, :]
        v_out = (s_root[:, None] * vh_sub) / s[None, :]
    else:
        u_svd, s_vals, vh_svd = torch.linalg.svd(w_f32, full_matrices=False)
        r_eff = min(rank, int(s_vals.shape[0]))
        u_sub = u_svd[:, :r_eff]
        vh_sub = vh_svd[:r_eff, :]
        if r_eff > 0 and int(u_sub.shape[0]) > 0:
            max_r = u_sub.abs().argmax(dim=0, keepdim=True)
            signs = torch.where(u_sub.gather(0, max_r).squeeze(0) < 0, -1.0, 1.0)
            u_sub = u_sub * signs[None, :]
            vh_sub = vh_sub * signs[:, None]
        s_root = s_vals[:r_eff].sqrt()
        u_out = u_sub * s_root[None, :]
        v_out = s_root[:, None] * vh_sub

    if r_eff < rank:
        u_out = F.pad(u_out, (0, rank - r_eff))
        v_out = F.pad(v_out, (0, 0, 0, rank - r_eff))
    return u_out.to(weight.dtype).contiguous(), v_out.to(weight.dtype).contiguous()


class LowRankLinear(nn.Module):
    """Factored linear projection `y = u_proj(v_proj(x))` supporting outer channel & inner `rank` slicing."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        bias: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        empty_init: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.v_proj = _make_empty_or_std_linear(self.in_features, self.rank, bias=False, device=device, dtype=dtype, empty_init=empty_init)
        self.u_proj = _make_empty_or_std_linear(self.rank, self.out_features, bias=bias, device=device, dtype=dtype, empty_init=empty_init)
        self.v_wrap: Any = None
        self.u_wrap: Any = None

    @property
    def bias(self) -> torch.Tensor | None:
        return self.u_proj.bias

    def forward(self, x: torch.Tensor, *, rank_sel: torch.Tensor | None = None) -> torch.Tensor:
        v_ref = self.v_wrap if self.v_wrap is not None else self.v_proj
        u_ref = self.u_wrap if self.u_wrap is not None else self.u_proj
        if rank_sel is None:
            return _call_proj(u_ref, _call_proj(v_ref, x))
        r_idx = rank_sel.to(device=x.device, dtype=torch.int64)
        if int(r_idx.shape[0]) == 0:
            b = self.u_proj.bias
            if isinstance(b, torch.Tensor):
                return b.to(device=x.device, dtype=x.dtype).view(*([1] * (x.ndim - 1)), -1).expand(*x.shape[:-1], self.out_features).clone()
            return x.new_zeros((*x.shape[:-1], self.out_features))
        z = _call_proj(v_ref, x, out_sel=r_idx)
        return _call_proj(u_ref, z, in_sel=r_idx, x_is_compact=True)

    def project_subset(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        rank_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        v_ref = self.v_wrap if self.v_wrap is not None else self.v_proj
        u_ref = self.u_wrap if self.u_wrap is not None else self.u_proj
        if prefer_ref:
            x_eff = x
            if in_sel is not None and not x_is_compact:
                m_in = torch.zeros(self.in_features, dtype=x.dtype, device=x.device)
                m_in.index_fill_(0, in_sel.to(device=x.device, dtype=torch.int64), 1.0)
                x_eff = x * m_in
            z = v_ref.project(x_eff, in_sel=(in_sel if x_is_compact else None), x_is_compact=x_is_compact, prefer_ref=True) if hasattr(v_ref, "project") else _call_proj(v_ref, x_eff, in_sel=(in_sel if x_is_compact else None), x_is_compact=x_is_compact)
            if rank_sel is not None:
                m_r = torch.zeros(self.rank, dtype=z.dtype, device=z.device)
                m_r.index_fill_(0, rank_sel.to(device=z.device, dtype=torch.int64), 1.0)
                z = z * m_r
            y = u_ref.project(z, prefer_ref=True) if hasattr(u_ref, "project") else _call_proj(u_ref, z)
            return y.index_select(-1, out_sel.to(device=y.device, dtype=torch.int64)) if out_sel is not None else y

        z = _call_proj(v_ref, x, in_sel=in_sel, out_sel=rank_sel, x_is_compact=x_is_compact)
        return _call_proj(u_ref, z, in_sel=rank_sel, out_sel=out_sel, x_is_compact=(rank_sel is not None))


class SharedInMemberView(nn.Module):
    """Adapter exposing `gate_proj` or `up_proj` on a `shared_in` `LowRankSwiGLUBranch`."""

    def __init__(self, branch: LowRankSwiGLUBranch, u_name: Literal["u_gate", "u_up"]) -> None:
        super().__init__()
        self._branch_ref = [branch]  # list avoids cyclic submodule registration while keeping module clean
        self.u_name = u_name
        self.in_features = branch.in_features
        self.out_features = branch.inter_size

    @property
    def bias(self) -> torch.Tensor | None:
        u_mod = getattr(self._branch_ref[0], self.u_name)
        return u_mod.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project_subset(x)

    def project_subset(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        rank_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        br = self._branch_ref[0]
        v_ref = br.v_shared_wrap if br.v_shared_wrap is not None else br.v_shared
        u_ref = (br.u_gate_wrap if self.u_name == "u_gate" else br.u_up_wrap) or getattr(br, self.u_name)
        if prefer_ref:
            z = v_ref.project(x, in_sel=in_sel, x_is_compact=x_is_compact, prefer_ref=True) if hasattr(v_ref, "project") else _call_proj(v_ref, x, in_sel=in_sel, x_is_compact=x_is_compact)
            if rank_sel is not None:
                m_r = torch.zeros(br.rank, dtype=z.dtype, device=z.device)
                m_r.index_fill_(0, rank_sel.to(device=z.device, dtype=torch.int64), 1.0)
                z = z * m_r
            y = u_ref.project(z, prefer_ref=True) if hasattr(u_ref, "project") else _call_proj(u_ref, z)
            return y.index_select(-1, out_sel.to(device=y.device, dtype=torch.int64)) if out_sel is not None else y
        z = _call_proj(v_ref, x, in_sel=in_sel, out_sel=rank_sel, x_is_compact=x_is_compact)
        return _call_proj(u_ref, z, in_sel=rank_sel, out_sel=out_sel, x_is_compact=(rank_sel is not None))


class LowRankSwiGLUBranch(nn.Module):
    """Trainable & quantizable SwiGLU replacement supporting `per_proj` and `shared_in` factorizations."""

    def __init__(
        self,
        *,
        in_features: int,
        inter_size: int,
        rank: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        factor_mode: Literal["per_proj", "shared_in"] = "per_proj",
        gate_bias: bool = False,
        up_bias: bool = False,
        down_bias: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        empty_init: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.inter_size = int(inter_size)
        self.rank = int(rank)
        self.act_fn = act_fn
        self.factor_mode = factor_mode
        self.v_shared_wrap: Any = None
        self.u_gate_wrap: Any = None
        self.u_up_wrap: Any = None

        if factor_mode == "per_proj":
            self.gate_proj = LowRankLinear(in_features, inter_size, rank, bias=gate_bias, device=device, dtype=dtype, empty_init=empty_init)
            self.up_proj = LowRankLinear(in_features, inter_size, rank, bias=up_bias, device=device, dtype=dtype, empty_init=empty_init)
        elif factor_mode == "shared_in":
            self.v_shared = _make_empty_or_std_linear(in_features, rank, bias=False, device=device, dtype=dtype, empty_init=empty_init)
            self.u_gate = _make_empty_or_std_linear(rank, inter_size, bias=gate_bias, device=device, dtype=dtype, empty_init=empty_init)
            self.u_up = _make_empty_or_std_linear(rank, inter_size, bias=up_bias, device=device, dtype=dtype, empty_init=empty_init)
            self.gate_proj = SharedInMemberView(self, "u_gate")  # type: ignore[assignment]
            self.up_proj = SharedInMemberView(self, "u_up")  # type: ignore[assignment]
        else:
            raise ConfigValidationError(f"Unsupported LowRankFFN factor_mode={factor_mode!r}.")
        self.down_proj = LowRankLinear(inter_size, in_features, rank, bias=down_bias, device=device, dtype=dtype, empty_init=empty_init)

    @torch.no_grad()
    def init_from_dense(
        self,
        orig_gate: nn.Module,
        orig_up: nn.Module,
        orig_down: nn.Module,
        *,
        scale_ffn_in: torch.Tensor | None = None,
        scale_down_in: torch.Tensor | None = None,
    ) -> None:
        wg, wu, wd = orig_gate.weight.detach(), orig_up.weight.detach(), orig_down.weight.detach()
        if self.factor_mode == "per_proj":
            assert isinstance(self.gate_proj, LowRankLinear) and isinstance(self.up_proj, LowRankLinear)
            ug, vg = _svd_factorize_2d(wg, self.rank, scale_ffn_in)
            uu, vu = _svd_factorize_2d(wu, self.rank, scale_ffn_in)
            self.gate_proj.u_proj.weight.copy_(ug)
            self.gate_proj.v_proj.weight.copy_(vg)
            self.up_proj.u_proj.weight.copy_(uu)
            self.up_proj.v_proj.weight.copy_(vu)
            if orig_gate.bias is not None and self.gate_proj.u_proj.bias is not None:
                self.gate_proj.u_proj.bias.copy_(orig_gate.bias.detach())
            if orig_up.bias is not None and self.up_proj.u_proj.bias is not None:
                self.up_proj.u_proj.bias.copy_(orig_up.bias.detach())
        else:
            w_cat = torch.cat([wg, wu], dim=0)
            u_cat, v_sh = _svd_factorize_2d(w_cat, self.rank, scale_ffn_in)
            self.v_shared.weight.copy_(v_sh)
            self.u_gate.weight.copy_(u_cat[: self.inter_size])
            self.u_up.weight.copy_(u_cat[self.inter_size :])
            if orig_gate.bias is not None and self.u_gate.bias is not None:
                self.u_gate.bias.copy_(orig_gate.bias.detach())
            if orig_up.bias is not None and self.u_up.bias is not None:
                self.u_up.bias.copy_(orig_up.bias.detach())

        ud, vd = _svd_factorize_2d(wd, self.rank, scale_down_in)
        self.down_proj.u_proj.weight.copy_(ud)
        self.down_proj.v_proj.weight.copy_(vd)
        if orig_down.bias is not None and self.down_proj.u_proj.bias is not None:
            self.down_proj.u_proj.bias.copy_(orig_down.bias.detach())

    def forward_subset(
        self,
        x: torch.Tensor,
        *,
        ch_sel: torch.Tensor | None = None,
        rank_sel: torch.Tensor | None = None,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        if rank_sel is not None and int(rank_sel.shape[0]) == 0:
            b = self.down_proj.bias
            return (
                b.to(device=x.device, dtype=x.dtype).view(*([1] * (x.ndim - 1)), -1).expand_as(x).clone()
                if isinstance(b, torch.Tensor)
                else torch.zeros_like(x)
            )
        if ch_sel is not None and int(ch_sel.shape[0]) == 0:
            b = self.down_proj.bias
            return (
                b.to(device=x.device, dtype=x.dtype).view(*([1] * (x.ndim - 1)), -1).expand_as(x).clone()
                if isinstance(b, torch.Tensor)
                else torch.zeros_like(x)
            )

        if self.factor_mode == "shared_in" and not prefer_ref:
            v_ref = self.v_shared_wrap if self.v_shared_wrap is not None else self.v_shared
            ug_ref = self.u_gate_wrap if self.u_gate_wrap is not None else self.u_gate
            uu_ref = self.u_up_wrap if self.u_up_wrap is not None else self.u_up
            z = _call_proj(v_ref, x, out_sel=rank_sel)
            g = _call_proj(ug_ref, z, in_sel=rank_sel, out_sel=ch_sel, x_is_compact=(rank_sel is not None))
            u = _call_proj(uu_ref, z, in_sel=rank_sel, out_sel=ch_sel, x_is_compact=(rank_sel is not None))
            mid = self.act_fn(g) * u
            return self.down_proj.project_subset(
                mid, in_sel=ch_sel, rank_sel=rank_sel, x_is_compact=(ch_sel is not None), prefer_ref=False
            )

        g = self.gate_proj.project_subset(x, out_sel=ch_sel, rank_sel=rank_sel, prefer_ref=prefer_ref)
        u = self.up_proj.project_subset(x, out_sel=ch_sel, rank_sel=rank_sel, prefer_ref=prefer_ref)
        mid = self.act_fn(g) * u
        return self.down_proj.project_subset(
            mid,
            in_sel=ch_sel,
            rank_sel=rank_sel,
            x_is_compact=(ch_sel is not None),
            prefer_ref=prefer_ref,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_subset(x)


@dataclass
class LowRankFFNReplace(Compressor):
    """Low-Rank SwiGLU FFN `operator_replace` compressor (`prepare_stage = 10`).

    - Supports `factor_mode='per_proj' | 'shared_in'` and `token_scope='all' | 'vision'`.
    - Registers `LowRankSwiGLUBranch` via `PatchSpec(kind='submodule')` prior to optimizer construction.
    - Tracks `1x_replaced` vs `2x_resident` weight residency and exposes both `'ffn_channel'` & `'rank'` axes.
    """

    prepare_stage: int = field(default=10, init=False, repr=False)

    site: str | Sequence[str] = "llm.layer[*].ffn"
    rank: int | None = None
    rank_ratio: float | None = 0.25
    rank_align: int = 1
    factor_mode: Literal["per_proj", "shared_in"] = "per_proj"
    token_scope: str = "all"
    init_mode: Literal["svd", "act_svd", "empty"] = "svd"
    trainable: bool = True
    orig_weight_policy: Literal["cpu_offload", "keep_gpu"] = "cpu_offload"
    layers: Sequence[int] | None = None
    component: str = "llm"
    phases: tuple[Phase, ...] = ALL_ACTIVE

    _saved_projections: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _added_proj_keys: list[str] = field(default_factory=list, init=False, repr=False)
    _offloaded_orig: list[tuple[nn.Module, torch.device]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.factor_mode not in ("per_proj", "shared_in"):
            raise ConfigValidationError(f"Invalid factor_mode={self.factor_mode!r}; expected 'per_proj' or 'shared_in'.")
        from omnispeed.core.modality import ffn_bucket_scopes, normalize_scope_name

        self.token_scope = normalize_scope_name(self.token_scope)
        if self.token_scope != "all" and self.token_scope not in ffn_bucket_scopes():
            raise ConfigValidationError(
                f"Invalid LowRankFFN token_scope={self.token_scope!r}; expected 'all' or one of {ffn_bucket_scopes()}."
            )
        if self.init_mode not in ("svd", "act_svd", "empty"):
            raise ConfigValidationError(f"Invalid init_mode={self.init_mode!r}; expected 'svd', 'act_svd', or 'empty'.")
        if self.rank is None and (self.rank_ratio is None or not (0.0 < float(self.rank_ratio) <= 1.0)):
            raise ConfigValidationError("Provide either positive `rank` or `rank_ratio` in `(0, 1]`.")
        if self.rank is not None and int(self.rank) <= 0:
            raise ConfigValidationError(f"LowRankFFN rank must be >= 1, got {self.rank}.")
        if self.layers is not None:
            self.layers = tuple(int(l) for l in self.layers)

    def _resolve_rank(self, in_features: int, inter_size: int) -> int:
        if self.rank is not None:
            return int(self.rank)
        assert self.rank_ratio is not None
        raw = max(1, int(round(min(in_features, inter_size) * float(self.rank_ratio))))
        if self.rank_align > 1:
            raw = max(self.rank_align, ((raw + self.rank_align - 1) // self.rank_align) * self.rank_align)
        return raw

    def _resolve_sites(self, spec: ModelSpecProtocol) -> tuple[str, ...]:
        if self.layers is not None:
            out: list[str] = []
            for l_idx in self.layers:
                s_name = f"{self.component}.layer.{int(l_idx)}.ffn"
                if s_name not in spec.sites:
                    raise ConfigValidationError(f"Unknown FFN site {s_name!r} for model {spec.model_type!r}.")
                if s_name not in out:
                    out.append(s_name)
            return tuple(out)
        patterns = (self.site,) if isinstance(self.site, str) else tuple(self.site)
        seen: list[str] = []
        for pat in patterns:
            for s_name in spec.expand_sites(pat):
                if s_name not in seen:
                    seen.append(s_name)
        return tuple(seen)

    def _is_full_replacement(self, workload: str = "infer") -> bool:
        if self.token_scope != "all":
            return False
        if workload == "train":
            return "train" in self.phases
        if workload == "rl":
            return "prefill" in self.phases and "decode" in self.phases and "train" in self.phases
        return "prefill" in self.phases and "decode" in self.phases

    def _make_action(self) -> Replace:
        return Replace(
            region=Region(target="ffn", token_scope=self.token_scope),
            replace_kind="operator_replace",
            variant=f"low_rank_ffn_{self.factor_mode}",
            params=(
                ("factor_mode", self.factor_mode),
                ("init_mode", self.init_mode),
                ("rank", self.rank),
                ("rank_align", int(self.rank_align)),
                ("rank_ratio", self.rank_ratio),
                ("trainable", self.trainable),
            ),
            effective_state="stateless",
        )

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        expanded = self._resolve_sites(spec)
        act = self._make_action()
        eff = ActionEffectSpec(
            action_kind="replace",
            target="ffn",
            replace_kind="operator_replace",
            effective_state="stateless",
            trainable=self.trainable,
        )
        cal_sigs = (LLM_FFN_IN, LLM_FFN_DOWN_IN) if self.init_mode == "act_svd" else ()
        out: list[SiteBinding] = []
        for s_name in expanded:
            out.append(
                SiteBinding(
                    site=s_name,
                    timing="pre",
                    phases=self.phases,
                    mode="composable",
                    static_actions=(act,),
                    declared_effects=(eff,),
                )
            )
            if cal_sigs:
                out.append(
                    SiteBinding(
                        site=s_name,
                        timing="post",
                        phases=("calibrate",),
                        mode="read_only",
                        signals=cal_sigs,
                    )
                )
        return tuple(out)

    def on_prepare(self, ctx: PrepareContext) -> None:
        spec = ctx.spec
        workload = ctx.workload
        full_replace = self._is_full_replacement(workload)
        expanded = self._resolve_sites(spec)

        td_key = ("_lr_td", id(self))
        td_state = ctx.get_artifact(td_key)
        if not isinstance(td_state, dict):
            td_state = {"added": [], "saved": {}, "offload": [], "op_sites": []}
            ctx.set_artifact(td_key, td_state)
        added_keys: list[str] = td_state["added"]
        saved_projs: dict[str, Any] = td_state["saved"]
        offload_list: list[tuple[nn.Module, torch.device]] = td_state["offload"]
        op_sites: list[str] = td_state["op_sites"]

        for s_name in expanded:
            s_spec = spec.sites[s_name]
            if ctx.layer_scope is not None and (s_spec.component, s_spec.layer_idx) != ctx.layer_scope:
                continue
            g_key, u_key, d_key = f"{s_name}.gate_proj", f"{s_name}.up_proj", f"{s_name}.down_proj"
            if not ctx.has_projection(g_key):
                continue
            gp: Any = ctx.get_projection(g_key)
            up: Any = ctx.get_projection(u_key)
            dp: Any = ctx.get_projection(d_key)
            orig_g, orig_u, orig_d = gp.module, up.module, dp.module
            in_feat = int(orig_g.in_features)
            inter_sz = int(orig_g.out_features)
            r_val = self._resolve_rank(in_feat, inter_sz)
            w_ref = orig_g.weight
            dev, dt = w_ref.device, w_ref.dtype

            dec_block = ctx.get_module(s_name, role="block")
            orig_mlp = ctx.get_module(s_name, role="site")
            mlp_attr = next(
                (a for a in ("mlp", "feed_forward", "ffn") if getattr(dec_block, a, None) is orig_mlp),
                "mlp",
            )
            act_fn = getattr(orig_mlp, "act_fn", getattr(orig_mlp, "activation_fn", F.silu))

            branch = LowRankSwiGLUBranch(
                in_features=in_feat,
                inter_size=inter_sz,
                rank=r_val,
                act_fn=act_fn,
                factor_mode=self.factor_mode,
                gate_bias=(orig_g.bias is not None),
                up_bias=(orig_u.bias is not None),
                down_bias=(orig_d.bias is not None),
                device=dev,
                dtype=dt,
                empty_init=(self.init_mode == "empty" or dev.type == "meta"),
            )
            scale_in = ctx.get_artifact(("_cal_rms", s_name, "ffn_in"))
            scale_down = ctx.get_artifact(("_cal_rms", s_name, "down_in"))
            preloaded_sd = ctx.get_artifact(("_preloaded_low_rank_sd", s_name, ctx.compressor_idx))
            if not isinstance(preloaded_sd, dict):
                preloaded_sd = ctx.get_artifact(("_preloaded_low_rank_sd", s_name))
            if isinstance(preloaded_sd, dict):
                branch.load_state_dict(preloaded_sd, strict=False, assign=(dev.type == "meta"))
            elif self.init_mode in ("svd", "act_svd") and dev.type != "meta":
                branch.init_from_dense(orig_g, orig_u, orig_d, scale_ffn_in=scale_in, scale_down_in=scale_down)
            branch.requires_grad_(bool(self.trainable))

            if full_replace:
                if self.orig_weight_policy == "cpu_offload" and dev.type not in ("cpu", "meta"):
                    orig_mlp.to("cpu")
                    offload_list.append((orig_mlp, dev))
                ctx.replace_submodule(dec_block, mlp_attr, branch)
                res_val = "1x_replaced" if (dev.type == "meta" or self.orig_weight_policy == "cpu_offload") else "2x_resident"
                ctx.register_operator(
                    s_name,
                    branch,
                    full_replace=True,
                    orig_module=orig_mlp,
                    owner=dec_block,
                    attr=mlp_attr,
                    residency=res_val,
                    role="ffn",
                )
                op_sites.append(s_name)

                for k_str, mp_obj in ((g_key, gp), (u_key, up), (d_key, dp)):
                    if k_str not in saved_projs:
                        saved_projs[k_str] = (mp_obj.raw_module, dict(mp_obj.axes))
                gp.set_module(branch.gate_proj)
                up.set_module(branch.up_proj)
                dp.set_module(branch.down_proj)
                gp.add_axis(ProjectionAxisSpec("rank", 0, r_val, 1))
                up.add_axis(ProjectionAxisSpec("rank", 0, r_val, 1))
                dp.add_axis(ProjectionAxisSpec("rank", 0, r_val, 1))
                _register_factor_projections(ctx, s_name, branch, added_keys)
            else:
                if workload in ("train", "rl") and not self.trainable:
                    branch.requires_grad_(False)
                sub_attr = "low_rank_branch"
                sfx_i = 1
                while hasattr(orig_mlp, sub_attr):
                    sub_attr = f"low_rank_branch_{sfx_i}"
                    sfx_i += 1
                ctx.attach_submodule(orig_mlp, sub_attr, branch)
                ctx.register_operator(
                    s_name,
                    branch,
                    full_replace=False,
                    orig_module=orig_mlp,
                    owner=orig_mlp,
                    attr=sub_attr,
                    residency="2x_resident",
                    role="ffn",
                )
                op_sites.append(s_name)
                _register_factor_projections(ctx, f"{s_name}.{sub_attr}", branch, added_keys)

    def on_teardown(self, ctx: PrepareContext) -> None:
        td_state = ctx.pop_artifact(("_lr_td", id(self)), None)
        if not isinstance(td_state, dict):
            return
        for k_add in td_state["added"]:
            ctx.unregister_projection(k_add)
        for s_op in td_state["op_sites"]:
            ctx.unregister_operator(s_op)
        for k_str, (orig_mod, orig_axes) in td_state["saved"].items():
            if ctx.has_projection(k_str):
                mp: Any = ctx.get_projection(k_str)
                mp.set_module(orig_mod)
                mp.reset_axes(orig_axes)
        while td_state["offload"]:
            orig_mlp, orig_dev = td_state["offload"].pop()
            orig_mlp.to(orig_dev)


def _register_factor_projections(
    ctx: PrepareContext,
    prefix: str,
    branch: LowRankSwiGLUBranch,
    added_keys: list[str],
) -> None:
    """Expose underlying `nn.Linear` factors as `ManagedProjection`s via `PrepareContext`."""

    def _reg(name: str, mod: nn.Module, attr_target: Any, attr_name: str) -> None:
        mp = ctx.register_factor_projection(
            name, mod, {"out": ProjectionAxisSpec("out", 0, int(mod.out_features), 1)}
        )
        setattr(attr_target, attr_name, mp)
        added_keys.append(name)

    if branch.factor_mode == "per_proj":
        assert isinstance(branch.gate_proj, LowRankLinear) and isinstance(branch.up_proj, LowRankLinear)
        _reg(f"{prefix}.gate_proj.v_proj", branch.gate_proj.v_proj, branch.gate_proj, "v_wrap")
        _reg(f"{prefix}.gate_proj.u_proj", branch.gate_proj.u_proj, branch.gate_proj, "u_wrap")
        _reg(f"{prefix}.up_proj.v_proj", branch.up_proj.v_proj, branch.up_proj, "v_wrap")
        _reg(f"{prefix}.up_proj.u_proj", branch.up_proj.u_proj, branch.up_proj, "u_wrap")
    else:
        _reg(f"{prefix}.v_shared", branch.v_shared, branch, "v_shared_wrap")
        _reg(f"{prefix}.u_gate", branch.u_gate, branch, "u_gate_wrap")
        _reg(f"{prefix}.u_up", branch.u_up, branch, "u_up_wrap")
    _reg(f"{prefix}.down_proj.v_proj", branch.down_proj.v_proj, branch.down_proj, "v_wrap")
    _reg(f"{prefix}.down_proj.u_proj", branch.down_proj.u_proj, branch.down_proj, "u_wrap")


__all__ = [
    "LowRankFFNReplace",
    "LowRankLinear",
    "LowRankSwiGLUBranch",
    "SharedInMemberView",
]
