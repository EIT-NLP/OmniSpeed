# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Generic HuggingFace causal-decoder Tier-2/Tier-1 GPU zero-sync Loop execution engine.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib (zero top-level `transformers` import).

Supports transforming any standard HF multimodal/text causal decoder (e.g. `Qwen2.5-VL`) in-place
into a recursive-depth Loop model (`body_layers` executed for `num_rounds` rounds) without
changing `type(model)`:
- **Tier-1 Uniform Depth Fast Path**: zero-copy single-round KV + native fused SDPA/FlashAttention;
- **Tier-2 Modality-Level Early Exit** (e.g., vision exits after round 0, text runs all rounds):
  host-known `ModalityMap.host_sample_modality_counts` enables **zero-sync physical Query compaction**,
  truly skipping Attention & MLP FLOPs for exited vision tokens while text tokens read round-0 frozen
  vision KV via `LoopCacheManager`;
- **Tier-2 Arbitrary Per-Token Dynamic Exit** (`token_exit_depths` tensor or router callback):
  GPU zero-sync fixed-capacity masked freezing + batched `B >= 1` 2D cross-round `min(r, d_j)` KV
  assembly, mathematically identical to physical compaction and 100% autograd-safe for training.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
from typing import Any, Callable, Literal, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones.projection import clear_ephemeral_on_proj
from omnispeed.core._loop_cache import LoopCacheManager
from omnispeed.core.layout import LayoutDelta, Modality, ModalityMap
from omnispeed.core.modality import ModalityCode, get_modality
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    BackendCapabilityError,
    ConfigValidationError,
    KVPrune,
    LoopSpec,
    Skip,
)


def _resolve_loop_modality(name: str) -> ModalityCode | None:
    key = name.strip().lower()
    if key == "image":
        return Modality.VISION
    return get_modality(key)


@dataclass(frozen=True)
class LoopTransformConfig:
    """Declarative in-place Loop transformation configuration stored under `model.config.omnispeed_loop`."""

    body_layers: tuple[int, ...]
    num_rounds: int = 3
    reinject_h0: bool = False
    h0_scale: float = 0.1
    exit_policy: Literal["uniform", "modality", "tensor"] = "uniform"
    modality_exit_rounds: tuple[tuple[str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_layers": list(self.body_layers),
            "num_rounds": int(self.num_rounds),
            "reinject_h0": bool(self.reinject_h0),
            "h0_scale": float(self.h0_scale),
            "exit_policy": self.exit_policy,
            "modality_exit_rounds": {k: int(v) for k, v in self.modality_exit_rounds},
        }


def parse_loop_config(raw: Mapping[str, Any] | LoopTransformConfig | None, num_layers: int) -> LoopTransformConfig | None:
    """Parse and validate `omnispeed_loop` config dict into a normalized `LoopTransformConfig`."""
    if raw is None:
        return None
    if isinstance(raw, LoopTransformConfig):
        cfg = raw
    elif isinstance(raw, Mapping):
        body = tuple(int(x) for x in raw.get("body_layers", ()))
        n_rounds = int(raw.get("num_rounds", 3))
        reinject = bool(raw.get("reinject_h0", False))
        h0_scale = float(raw.get("h0_scale", 0.1))
        pol = str(raw.get("exit_policy", "uniform"))
        if pol not in ("uniform", "modality", "tensor"):
            raise ConfigValidationError(f"Unsupported loop exit_policy={pol!r}.")
        raw_mod = raw.get("modality_exit_rounds") or {}
        if isinstance(raw_mod, Mapping):
            mod_ex = tuple(sorted((str(k).lower(), int(v)) for k, v in raw_mod.items()))
        else:
            mod_ex = tuple(sorted((str(k).lower(), int(v)) for k, v in raw_mod))
        cfg = LoopTransformConfig(
            body_layers=body,
            num_rounds=n_rounds,
            reinject_h0=reinject,
            h0_scale=h0_scale,
            exit_policy=pol,  # type: ignore[arg-type]
            modality_exit_rounds=mod_ex,
        )
    else:
        raise ConfigValidationError(f"Expected dict or LoopTransformConfig for omnispeed_loop, got {type(raw).__name__}.")

    if not cfg.body_layers:
        raise ConfigValidationError("omnispeed_loop.body_layers must be non-empty.")
    if cfg.num_rounds < 1:
        raise ConfigValidationError(f"omnispeed_loop.num_rounds must be >= 1, got {cfg.num_rounds}.")
    sorted_body = tuple(sorted(set(cfg.body_layers)))
    if len(sorted_body) != len(cfg.body_layers) or sorted_body != tuple(range(sorted_body[0], sorted_body[-1] + 1)):
        raise ConfigValidationError(f"omnispeed_loop.body_layers must be a contiguous ascending range, got {cfg.body_layers!r}.")
    if sorted_body[0] < 0 or sorted_body[-1] >= num_layers:
        raise ConfigValidationError(f"omnispeed_loop.body_layers {sorted_body} out of range [0, {num_layers}).")
    for m_name, r_lim in cfg.modality_exit_rounds:
        if _resolve_loop_modality(m_name) is None:
            raise ConfigValidationError(f"Unknown modality {m_name!r} in modality_exit_rounds.")
        if not (0 <= r_lim < cfg.num_rounds):
            raise ConfigValidationError(f"modality_exit_rounds[{m_name!r}]={r_lim} out of [0, {cfg.num_rounds}).")
    return cfg


def build_loop_spec_from_config(raw: Mapping[str, Any] | LoopTransformConfig | None, num_layers: int) -> LoopSpec | None:
    cfg = parse_loop_config(raw, num_layers)
    if cfg is None:
        return None
    return LoopSpec(
        component="llm",
        body_layers=cfg.body_layers,
        max_rounds=cfg.num_rounds,
        inject_h0_residual=cfg.reinject_h0,
        exit_policy="none" if cfg.exit_policy == "uniform" else "token_exit",
        exit_kv_source="last_executed_round",
    )


class _LoopConfigHandle:
    """Reversible in-place handle returned by `configure_hf_loop(model, ...)`."""

    def __init__(
        self,
        model: nn.Module,
        prev_cfg_val: Any,
        had_cfg_attr: bool,
        prev_fn: Any,
        had_fn_attr: bool,
    ) -> None:
        self._model = model
        self._prev_cfg_val = prev_cfg_val
        self._had_cfg_attr = had_cfg_attr
        self._prev_fn = prev_fn
        self._had_fn_attr = had_fn_attr
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._removed = True
        cfg = getattr(self._model, "config", None)
        if cfg is not None:
            if self._had_cfg_attr:
                setattr(cfg, "omnispeed_loop", self._prev_cfg_val)
            elif hasattr(cfg, "omnispeed_loop"):
                delattr(cfg, "omnispeed_loop")
        if self._had_fn_attr:
            setattr(self._model, "_omnispeed_loop_exit_fn", self._prev_fn)
        elif hasattr(self._model, "_omnispeed_loop_exit_fn"):
            delattr(self._model, "_omnispeed_loop_exit_fn")

    def __enter__(self) -> _LoopConfigHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        self.remove()
        return False


def configure_hf_loop(
    model: nn.Module,
    *,
    body_layers: tuple[int, ...] | list[int],
    num_rounds: int = 3,
    reinject_h0: bool = False,
    h0_scale: float = 0.1,
    exit_policy: Literal["uniform", "modality", "tensor"] = "uniform",
    modality_exit_rounds: Mapping[str, int] | None = None,
    exit_depths_fn: Callable[[ModalityMap, RequestState], torch.Tensor | None] | None = None,
) -> _LoopConfigHandle:
    """Attach a reversible Loop configuration onto an HF model in-place (preserves `type(model)`).

    Use before `omnispeed.apply(model, recipe)` (or as nested `with` contexts) so `build_spec()`
    declares `ModelSpec.loop_spec` and `language_model.forward` executes `body_layers` recursively.
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ConfigValidationError("configure_hf_loop requires a model with `.config`.")
    m_type = str(getattr(cfg, "model_type", ""))
    if m_type not in ("qwen2_5_vl",):
        raise BackendCapabilityError(
            f"configure_hf_loop is currently wired for 'qwen2_5_vl' (got model_type={m_type!r})."
        )
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    loop_cfg = parse_loop_config(
        {
            "body_layers": tuple(int(x) for x in body_layers),
            "num_rounds": int(num_rounds),
            "reinject_h0": bool(reinject_h0),
            "h0_scale": float(h0_scale),
            "exit_policy": exit_policy,
            "modality_exit_rounds": dict(modality_exit_rounds or {}),
        },
        num_layers=num_layers,
    )
    assert loop_cfg is not None
    had_cfg = hasattr(cfg, "omnispeed_loop")
    prev_cfg = getattr(cfg, "omnispeed_loop", None)
    had_fn = hasattr(model, "_omnispeed_loop_exit_fn")
    prev_fn = getattr(model, "_omnispeed_loop_exit_fn", None)
    setattr(cfg, "omnispeed_loop", loop_cfg.to_dict())
    if exit_depths_fn is not None:
        setattr(model, "_omnispeed_loop_exit_fn", exit_depths_fn)
    return _LoopConfigHandle(model, prev_cfg, had_cfg, prev_fn, had_fn)


def _h_set(subunits: Any, width: int) -> set[int]:
    if subunits == "all":
        return set(range(width))
    return {int(x) for x in subunits if 0 <= int(x) < width} if isinstance(subunits, tuple) else set()


def _resolve_loop_attn_heads(
    *,
    a_mod: nn.Module,
    a_site: str,
    r_idx: int,
    num_rounds: int,
    ckey: tuple[str, int, int],
    normed_1: torch.Tensor,
    active_rt: Any,
    req_state: RequestState,
) -> tuple[torch.Tensor, tuple[int, ...], tuple[int, ...]]:
    cfg_a = getattr(a_mod, "config", None)
    num_heads = int(a_mod.num_heads if hasattr(a_mod, "num_heads") else getattr(cfg_a, "num_attention_heads"))
    num_kv_heads = int(a_mod.num_key_value_heads if hasattr(a_mod, "num_key_value_heads") else getattr(cfg_a, "num_key_value_heads", num_heads))
    pre_a = active_rt.plan.bindings_at(a_site, "pre", req_state.phase, round_idx=r_idx)
    _, normed_1 = active_rt.run_read_only_hooks(
        pre_a, site=a_site, timing="pre", call_key=ckey, cur_h=normed_1, domain="llm", req_state=req_state
    )
    dis_q: set[int] = set()
    drops_kv = False
    for entry in pre_a:
        if entry.binding.mode == "read_only":
            continue
        acts, _, _ = active_rt.eval_or_replay_actions(
            entry=entry, site=a_site, timing="pre", call_key=ckey, cur_h=normed_1, domain="llm", req_state=req_state
        )
        for act in acts:
            if isinstance(act, Skip) and act.region.target == "attn":
                reg = act.region
                if (
                    reg.token_scope not in (None, "all")
                    or reg.query_scope is not None
                    or reg.kv_scope not in (None, "all")
                ):
                    raise BackendCapabilityError(
                        f"HF Loop attention Skip at {a_site!r} only supports global head Skip (token_scope='all', query_scope=None, kv_scope='all'), got {reg!r}."
                    )
                dis_q |= _h_set(reg.heads, num_heads)
                if act.kv_mode == "drop":
                    drops_kv = True

    act_q = tuple(h for h in range(num_heads) if h not in dis_q)
    if not drops_kv:
        return normed_1, act_q, tuple(range(num_kv_heads))

    live_q = set(act_q)
    consumer_slots: list[tuple[str, int]] = [(req_state.phase, r_f) for r_f in range(r_idx + 1, num_rounds)]
    if req_state.phase == "prefill" and req_state.cache is not None:
        consumer_slots.extend(("decode", r_d) for r_d in range(r_idx, num_rounds))
    for ph_c, r_fut in consumer_slots:
        fut_drop: set[int] = set()
        for e_f in active_rt.plan.bindings_at(a_site, "pre", ph_c, round_idx=r_fut):
            for a_f in e_f.binding.static_actions:
                if (
                    isinstance(a_f, Skip)
                    and a_f.region.query_scope is None
                    and a_f.region.token_scope in (None, "all")
                    and a_f.kv_mode == "drop"
                ):
                    fut_drop |= _h_set(a_f.region.heads, num_heads)
        live_q |= set(range(num_heads)) - fut_drop
    grp = num_heads // num_kv_heads
    need_kv = tuple(g for g in range(num_kv_heads) if any((g * grp + o) in live_q for o in range(grp)))
    return normed_1, act_q, need_kv


def _run_hf_loop_attn(
    *,
    a_mod: nn.Module,
    l_idx: int,
    r_idx: int,
    num_rounds: int,
    ckey: tuple[str, int, int],
    a_site: str,
    normed_1: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    active_pos_2d: torch.Tensor,
    active_valid_2d: torch.Tensor | None,
    loop_cache: LoopCacheManager,
    runtime: Any,
    req_state: RequestState,
) -> torch.Tensor:
    bsz, q_len, _ = normed_1.shape
    dev = normed_1.device
    if q_len == 0:
        return normed_1.clone()

    cfg = getattr(a_mod, "config", None)
    num_heads = int(a_mod.num_heads if hasattr(a_mod, "num_heads") else getattr(cfg, "num_attention_heads"))
    num_kv_heads = int(a_mod.num_key_value_heads if hasattr(a_mod, "num_key_value_heads") else getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(a_mod.head_dim if hasattr(a_mod, "head_dim") else (int(getattr(cfg, "hidden_size")) // num_heads))
    num_kv_groups = num_heads // num_kv_heads
    scaling = float(getattr(a_mod, "scaling", head_dim**-0.5))
    q_norm_fn = getattr(a_mod, "q_norm", None)
    k_norm_fn = getattr(a_mod, "k_norm", None)

    normed_1, act_q, need_kv = _resolve_loop_attn_heads(
        a_mod=a_mod, a_site=a_site, r_idx=r_idx, num_rounds=num_rounds,
        ckey=ckey, normed_1=normed_1, active_rt=runtime, req_state=req_state,
    )

    q_p = runtime.get_projection_or_module(f"{a_site}.q_proj", a_mod.q_proj)
    k_p = runtime.get_projection_or_module(f"{a_site}.k_proj", a_mod.k_proj)
    v_p = runtime.get_projection_or_module(f"{a_site}.v_proj", a_mod.v_proj)
    o_p = runtime.get_projection_or_module(f"{a_site}.o_proj", a_mod.o_proj)

    def _proj(p_obj: Any, x_t: torch.Tensor, **kw: Any) -> torch.Tensor:
        return p_obj.project(x_t, **kw) if hasattr(p_obj, "project") else p_obj(x_t)

    cos, sin = position_embeddings
    try:
        prod_kv_set = frozenset(need_kv)
        if len(need_kv) == num_kv_heads:
            k_4d = _proj(k_p, normed_1).view(bsz, q_len, num_kv_heads, head_dim)
            v_4d = _proj(v_p, normed_1).view(bsz, q_len, num_kv_heads, head_dim)
            k_new = (k_norm_fn(k_4d) if k_norm_fn is not None else k_4d).transpose(1, 2)
            v_new = v_4d.transpose(1, 2)
        elif len(need_kv) == 0:
            k_new = normed_1.new_zeros((bsz, num_kv_heads, q_len, head_dim))
            v_new = normed_1.new_zeros((bsz, num_kv_heads, q_len, head_dim))
        else:
            kv_cols = torch.tensor(
                [g * head_dim + d for g in need_kv for d in range(head_dim)], dtype=torch.int64
            ).to(dev)
            kv_h_idx = torch.tensor(list(need_kv), dtype=torch.int64).to(dev)
            ks_4d = (
                k_p.project(normed_1, out_sel=kv_cols)
                if hasattr(k_p, "project")
                else k_p(normed_1).index_select(-1, kv_cols)
            ).view(bsz, q_len, len(need_kv), head_dim)
            ks = (k_norm_fn(ks_4d) if k_norm_fn is not None else ks_4d).transpose(1, 2)
            vs = (
                v_p.project(normed_1, out_sel=kv_cols)
                if hasattr(v_p, "project")
                else v_p(normed_1).index_select(-1, kv_cols)
            ).view(bsz, q_len, len(need_kv), head_dim).transpose(1, 2)
            k_new = normed_1.new_zeros((bsz, num_kv_heads, q_len, head_dim)).index_copy(1, kv_h_idx, ks)
            v_new = normed_1.new_zeros((bsz, num_kv_heads, q_len, head_dim)).index_copy(1, kv_h_idx, vs)

        k_new = rotate_single_fn(a_mod, k_new, cos, sin)
        req_kv_set = frozenset(h // num_kv_groups for h in act_q)
        k_eff, v_eff, vis_pos_2d, vis_val_2d, is_fast = loop_cache.store_and_assemble_round_kv_batched(
            layer_idx=l_idx,
            round_idx=r_idx,
            k_new=k_new,
            v_new=v_new,
            active_positions_2d=active_pos_2d,
            active_valid_2d=active_valid_2d,
            produced_kv_heads=prod_kv_set,
            required_kv_heads=req_kv_set,
        )
        if is_fast:
            req_state.metadata.setdefault("loop_fastpath_rounds", set()).add((l_idx, r_idx))

        if len(act_q) == 0:
            a_out = normed_1.new_zeros((bsz, q_len, num_heads * head_dim))
        else:
            if len(act_q) == num_heads:
                q_4d = _proj(q_p, normed_1).view(bsz, q_len, num_heads, head_dim)
                q_act = (q_norm_fn(q_4d) if q_norm_fn is not None else q_4d).transpose(1, 2)
                q_cols = None
            else:
                q_cols = torch.tensor(
                    [h * head_dim + d for h in act_q for d in range(head_dim)], dtype=torch.int64
                ).to(dev)
                q_4d = (
                    q_p.project(normed_1, out_sel=q_cols)
                    if hasattr(q_p, "project")
                    else q_p(normed_1).index_select(-1, q_cols)
                ).view(bsz, q_len, len(act_q), head_dim)
                q_act = (q_norm_fn(q_4d) if q_norm_fn is not None else q_4d).transpose(1, 2)
            q_act = rotate_single_fn(a_mod, q_act, cos, sin)

            if len(act_q) == num_heads:
                k_sel = k_eff.repeat_interleave(num_kv_groups, dim=1, output_size=num_heads) if num_kv_groups > 1 else k_eff
                v_sel = v_eff.repeat_interleave(num_kv_groups, dim=1, output_size=num_heads) if num_kv_groups > 1 else v_eff
            else:
                kv_for_q = torch.tensor([h // num_kv_groups for h in act_q], dtype=torch.int64).to(dev)
                k_sel = k_eff.index_select(1, kv_for_q)
                v_sel = v_eff.index_select(1, kv_for_q)

            k_len = int(k_sel.shape[2])
            if is_fast and active_valid_2d is None and k_len == q_len and q_len > 1:
                # Tier-1 uniform-depth zero-overhead fused Flash/SDPA fast path:
                ctx_4d = F.scaled_dot_product_attention(q_act, k_sel, v_sel, is_causal=True, scale=scaling)
            elif is_fast and active_valid_2d is None and q_len == 1:
                ctx_4d = F.scaled_dot_product_attention(q_act, k_sel, v_sel, is_causal=False, scale=scaling)
            else:
                # Batched causal + validity mask over `vis_pos <= active_pos` (NaN-safe for all-masked padded/inactive rows):
                causal_ok = (vis_pos_2d[:, None, :] <= active_pos_2d[:, :, None]) & vis_val_2d[:, None, :]
                if active_valid_2d is not None:
                    causal_ok = causal_ok & active_valid_2d[:, :, None]
                has_any = causal_ok.any(dim=-1, keepdim=True)
                safe_ok = causal_ok | (~has_any)
                neg_inf = torch.finfo(q_act.dtype).min
                attn_bias = torch.where(safe_ok.unsqueeze(1), q_act.new_zeros(()), q_act.new_full((), neg_inf))
                ctx_4d = F.scaled_dot_product_attention(q_act, k_sel, v_sel, attn_mask=attn_bias, scale=scaling)
                ctx_4d = torch.where(has_any.unsqueeze(1), ctx_4d, torch.zeros_like(ctx_4d))

            ctx = ctx_4d.transpose(1, 2).contiguous().view(bsz, q_len, len(act_q) * head_dim)
            if q_cols is None:
                a_out = _proj(o_p, ctx)
            elif hasattr(o_p, "project"):
                a_out = o_p.project(ctx, in_sel=q_cols, x_is_compact=True)
            else:
                a_out = F.linear(ctx, o_p.weight.index_select(1, q_cols), getattr(o_p, "bias", None))
    finally:
        clear_ephemeral_on_proj(q_p, k_p, v_p, o_p)

    # Round-scoped `attn:post` (`KVPrune` + read-only probes):
    post_a = runtime.plan.bindings_at(a_site, "post", req_state.phase, round_idx=r_idx)
    if post_a:
        any_rep, a_out = runtime.run_read_only_hooks(
            post_a, site=a_site, timing="post", call_key=ckey, cur_h=a_out, domain="llm", req_state=req_state
        )
        for entry in post_a:
            if entry.binding.mode == "read_only":
                continue
            acts, is_rep, _ = runtime.eval_or_replay_actions(
                entry=entry, site=a_site, timing="post", call_key=ckey, cur_h=a_out, domain="llm", req_state=req_state
            )
            for act in acts:
                if not isinstance(act, KVPrune):
                    raise ConfigValidationError(f"Only KVPrune is valid at ({a_site!r}, 'post').")
                if not is_rep and not any_rep:
                    eff_kv = (
                        KVPrune(
                            kind=act.kind, keep_indices=act.keep_indices, src_to_dst=act.src_to_dst,
                            weights=act.weights, num_out=act.num_out, layer_indices=act.layer_indices,
                            heads=act.heads, timing=act.timing, call_key=ckey,
                            batch_aligned=act.batch_aligned, sample_counts=act.sample_counts,
                            visibility=act.visibility,
                        )
                        if act.call_key is None
                        else act
                    )
                    req_state.op_counts.append(loop_cache.apply_kv_prune(l_idx, eff_kv))
    return a_out


def _build_modality_exit_plan(
    loop_cfg: LoopTransformConfig,
    cur_map: ModalityMap,
    bsz: int,
    q_now: int,
    dev: torch.device,
) -> tuple[torch.Tensor, dict[int, tuple[int, ...]] | None]:
    """Build zero-sync `exit_depths_2d` and host-known per-round surviving counts for modality-level early exit."""
    mod_map: dict[ModalityCode, int] = {}
    for k, v in loop_cfg.modality_exit_rounds:
        m_code = _resolve_loop_modality(k)
        if m_code is None:
            raise ConfigValidationError(f"Unknown modality {k!r} in modality_exit_rounds.")
        mod_map[m_code] = int(v)
    default_r = loop_cfg.num_rounds - 1
    mod_2d = cur_map.modality.to(dev).view(bsz, q_now)
    depths = torch.full((bsz, q_now), default_r, dtype=torch.int64, device=dev)
    for m_enum, r_ex in mod_map.items():
        depths = torch.where(mod_2d == int(m_enum), torch.full_like(depths, r_ex), depths)

    host_round_counts: dict[int, tuple[int, ...]] | None = None
    smc = cur_map.host_sample_modality_counts
    if smc is not None and len(smc) == bsz:
        host_round_counts = {}
        for r_next in range(1, loop_cfg.num_rounds):
            cnts: list[int] = []
            for b in range(bsz):
                c_b = 0
                for m_e, m_cnt in smc[b].items():
                    if mod_map.get(m_e, default_r) >= r_next:
                        c_b += int(m_cnt)
                cnts.append(c_b)
            host_round_counts[r_next] = tuple(cnts)
    return depths, host_round_counts


def _delta_new_to_old(delta: Any, n_new: int, dev: torch.device) -> torch.Tensor:
    """Resolve slot-exact `new_to_old: [n_new]` (`-1` for padding) from `LayoutDelta` with zero GPU->CPU sync."""
    if getattr(delta, "new_to_old", None) is not None:
        return delta.new_to_old.to(dev)
    o2n = delta.old_to_new.to(dev)
    n2o_ext = torch.full((n_new + 1,), -1, dtype=torch.int64, device=dev)
    valid = (o2n >= 0) & (o2n < n_new)
    safe_dst = torch.where(valid, o2n, torch.full_like(o2n, n_new))
    src_ids = torch.arange(int(o2n.shape[0]), dtype=torch.int64, device=dev)
    n2o_ext.scatter_(0, safe_dst, torch.where(valid, src_ids, torch.full_like(src_ids, -1)))
    return n2o_ext[:n_new]


def _compact_round_state_zero_sync(
    *,
    cur_h: torch.Tensor,
    active_pos_2d: torch.Tensor,
    exit_depths_2d: torch.Tensor,
    stay_mask_2d: torch.Tensor,
    next_counts: tuple[int, ...],
    cur_map: ModalityMap,
    req_state: RequestState,
    recompute_rope_fn: Callable[[torch.Tensor, ModalityMap], tuple[torch.Tensor, torch.Tensor]],
    r_idx: int,
    h0_tensor: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor],
    ModalityMap,
    torch.Tensor | None,
]:
    """Zero-sync physical Query compaction for `B >= 1` using `ModalityMap.apply_select` (`pad_side`-exact)."""
    bsz, q_cur, h_dim = cur_h.shape
    dev = cur_h.device
    max_next = max(next_counts) if next_counts else 0
    if max_next == 0:
        empty_h = cur_h.new_empty((bsz, 0, h_dim))
        empty_p = active_pos_2d.new_empty((bsz, 0))
        empty_d = exit_depths_2d.new_empty((bsz, 0))
        return empty_h, empty_p, empty_d, None, (cur_h.new_empty((1, 0, 1)), cur_h.new_empty((1, 0, 1))), cur_map, (
            h0_tensor.new_empty((bsz, 0, h_dim)) if h0_tensor is not None else None
        )

    # Extract flat valid surviving indices in sample order (zero GPU->CPU sync):
    total_next = sum(next_counts)
    keep_flat = torch.argsort((~stay_mask_2d.reshape(-1)).to(torch.uint8), stable=True)[:total_next]

    next_map, d_ex = cur_map.to_device(dev).apply_select(
        keep_flat,
        sample_counts=next_counts,
        updated_modality_counts=None,
        updated_sample_modality_counts=None,
    )
    req_state.layout_graph.add_edge(d_ex, next_map)
    dst_slots_co = d_ex.old_to_new.index_select(0, keep_flat) if keep_flat.numel() > 0 else keep_flat
    req_state.transform_coindexed_streams(
        "llm", kind="select", in_map=cur_map, new_map=next_map,
        delta=d_ex, site=f"llm.round.{r_idx}.exit", keep_indices=keep_flat,
        dst_slots=dst_slots_co, out_seq_len=max_next,
    )

    # Gather every tensor strictly via `new_to_old` so left/right `pad_side` matches `next_map` slot-for-slot:
    n_slots = bsz * max_next
    n2o = _delta_new_to_old(d_ex, n_slots, dev)
    valid_flat = n2o >= 0
    safe_o = n2o.clamp(min=0, max=max(0, bsz * q_cur - 1))

    flat_h = cur_h.reshape(bsz * q_cur, h_dim)
    next_h = torch.where(valid_flat.unsqueeze(-1), flat_h.index_select(0, safe_o), flat_h.new_zeros((n_slots, h_dim))).view(bsz, max_next, h_dim)

    flat_p = active_pos_2d.reshape(bsz * q_cur)
    next_pos = torch.where(valid_flat, flat_p.index_select(0, safe_o), torch.full((n_slots,), -1, dtype=torch.int64, device=dev)).view(bsz, max_next)

    flat_d = exit_depths_2d.reshape(bsz * q_cur)
    next_ed = torch.where(valid_flat, flat_d.index_select(0, safe_o), torch.zeros((n_slots,), dtype=torch.int64, device=dev)).view(bsz, max_next)

    next_h0: torch.Tensor | None = None
    if h0_tensor is not None:
        flat_h0 = h0_tensor.reshape(bsz * q_cur, h_dim)
        next_h0 = torch.where(valid_flat.unsqueeze(-1), flat_h0.index_select(0, safe_o), flat_h0.new_zeros((n_slots, h_dim))).view(bsz, max_next, h_dim)

    has_next_pad = total_next < n_slots
    next_val_2d = valid_flat.view(bsz, max_next) if has_next_pad else None
    next_pe = recompute_rope_fn(next_h, next_map)
    return next_h, next_pos, next_ed, next_val_2d, next_pe, next_map, next_h0


def run_hf_loop_body(
    *,
    language_model: nn.Module,
    body_layers: tuple[int, ...],
    loop_cfg: LoopTransformConfig,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cache_position: torch.Tensor,
    past_key_values: Any,
    use_cache: bool,
    cur_map: ModalityMap,
    req_state: RequestState,
    runtime: Any,
    recompute_rope_fn: Callable[[torch.Tensor, ModalityMap], tuple[torch.Tensor, torch.Tensor]],
    rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    exit_depths_fn: Callable[[ModalityMap, RequestState], torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor, ModalityMap]:
    """Execute HF `body_layers` across `loop_cfg.num_rounds` rounds with Tier-1/Tier-2 GPU zero-sync support."""
    bsz, q_entry, h_dim = hidden_states.shape
    dev = hidden_states.device
    num_rounds = loop_cfg.num_rounds
    entry_map = cur_map.to_device(dev)

    if use_cache and isinstance(past_key_values, LayeredCache):
        loop_cache = past_key_values.enable_loop_cache(num_rounds)
    else:
        loop_cache = LoopCacheManager(num_rounds)
        req_state.metadata["_ephemeral_loop_cache"] = loop_cache

    entry_val_2d = entry_map.valid_mask.to(dev).view(bsz, q_entry) if entry_map.has_padding else None
    step_start = loop_cache._total_positions
    step_pos_2d = loop_cache.init_step_positions(bsz, q_entry, dev, valid_mask_2d=entry_val_2d)

    # Resolve exit depths (`uniform` vs `modality` vs dynamic per-token tensor):
    raw_exit = req_state.step_cache.get("_loop_token_exit_depths")
    if raw_exit is None:
        raw_exit = req_state.metadata.pop("_loop_token_exit_depths", None)
    if raw_exit is None and exit_depths_fn is not None:
        raw_exit = exit_depths_fn(entry_map, req_state)

    host_round_counts: dict[int, tuple[int, ...]] | None = None
    exit_depths_2d: torch.Tensor | None = None
    if raw_exit is not None:
        exit_depths_2d = raw_exit.to(device=dev, dtype=torch.int64)
        if exit_depths_2d.shape != (bsz, q_entry):
            raise ConfigValidationError(
                f"token_exit_depths shape {tuple(exit_depths_2d.shape)} != loop entry shape {(bsz, q_entry)}."
            )
    elif loop_cfg.exit_policy == "modality" and req_state.phase != "decode":
        exit_depths_2d, host_round_counts = _build_modality_exit_plan(loop_cfg, entry_map, bsz, q_entry, dev)

    # Track whether any token has exited (for reassembly at loop exit):
    did_phys_compact = False
    has_frozen_exits = False
    saved_exit_h = hidden_states.new_zeros((bsz, q_entry, h_dim))
    cur_h = hidden_states
    cur_pe = position_embeddings
    cur_cpos = cache_position
    active_pos_2d = step_pos_2d
    active_val_2d: torch.Tensor | None = entry_val_2d
    active_mask_2d: torch.Tensor | None = (
        (entry_val_2d.clone() if entry_val_2d is not None else torch.ones((bsz, q_entry), dtype=torch.bool, device=dev))
        if exit_depths_2d is not None
        else None
    )
    h0_buf: torch.Tensor | None = hidden_states if loop_cfg.reinject_h0 else None
    if loop_cfg.reinject_h0:
        req_state.register_coindexed("llm", "loop_h0", hidden_states, seq_dim=1, unit_ratio=1)

    round_q_lens: list[int] = []
    # Check if any mid-loop TokenPrune bindings exist (if so, disable modality physical compaction re-map mismatch):
    has_body_prune = any(
        any(e.binding.declares_action("token_prune") for e in runtime.plan.bindings_at(f"llm.layer.{li}.{kind}", t_m, req_state.phase))
        for li in body_layers
        for kind, t_m in (("block", "pre"), ("block", "post"), ("post_attn", "post"))
    )
    if has_body_prune:
        host_round_counts = None

    static_blk_skips = runtime.plan.static_whole_block_skips("llm")

    def _sync_after_stream_prune(prev_v: int, prev_pos: torch.Tensor, prev_val: torch.Tensor | None) -> None:
        nonlocal cur_map, cur_pe, active_pos_2d, active_val_2d, active_mask_2d, exit_depths_2d
        latest = req_state.current_map("llm")
        if latest.version == prev_v:
            return
        q_new = int(cur_h.shape[1])
        cur_map = latest
        cur_pe = recompute_rope_fn(cur_h, cur_map)
        edge = req_state.layout_graph.compose_path("llm", prev_v, "llm", cur_map.version)
        n2o = _delta_new_to_old(edge, bsz * q_new, dev)
        if n2o.numel() == bsz * q_new:
            flat_old = prev_pos.reshape(-1)
            safe_o = n2o.clamp(min=0, max=max(0, flat_old.numel() - 1))
            active_pos_2d = torch.where(n2o >= 0, flat_old.index_select(0, safe_o), torch.full_like(n2o, -1)).view(bsz, q_new)
            active_val_2d = cur_map.valid_mask.to(dev).view(bsz, q_new) if cur_map.has_padding else None
            if active_mask_2d is not None:
                flat_am = active_mask_2d.reshape(-1)
                active_mask_2d = torch.where(n2o >= 0, flat_am.index_select(0, safe_o), torch.zeros_like(n2o, dtype=torch.bool)).view(bsz, q_new)
            if exit_depths_2d is not None:
                flat_ed = exit_depths_2d.reshape(-1)
                exit_depths_2d = torch.where(n2o >= 0, flat_ed.index_select(0, safe_o), torch.zeros_like(n2o)).view(bsz, q_new)
        loop_cache.mark_token_pruned_positions(
            active_pos_2d, step_start,
            prev_active_positions_2d=prev_pos,
            surviving_valid_2d=active_val_2d,
            prev_active_valid_2d=prev_val,
        )

    try:
        for r_idx in range(num_rounds):
            req_state.step_cache["_cur_loop_round_idx"] = r_idx
            round_q_lens.append(int(cur_h.shape[1]))
            if int(cur_h.shape[1]) == 0:
                break

            if r_idx > 0 and loop_cfg.reinject_h0:
                h0_cur = h0_buf if (did_phys_compact and h0_buf is not None) else req_state.get_coindexed("llm", "loop_h0").tensor
                if active_mask_2d is not None:
                    cur_h = torch.where(active_mask_2d.unsqueeze(-1), cur_h + loop_cfg.h0_scale * h0_cur, cur_h)
                else:
                    cur_h = cur_h + loop_cfg.h0_scale * h0_cur

            for l_idx in body_layers:
                dec_layer = language_model.layers[l_idx]
                ckey = ("llm", l_idx, r_idx)
                b_site = f"llm.layer.{l_idx}.block"
                a_site = f"llm.layer.{l_idx}.attn"
                pa_site = f"llm.layer.{l_idx}.post_attn"
                req_state.step_cache["_cur_llm_layer_idx"] = l_idx
                l_maps = req_state.metadata.get("_llm_layer_in_map")
                if isinstance(l_maps, dict):
                    l_maps[l_idx] = cur_map
                if l_idx in static_blk_skips and req_state.phase in static_blk_skips[l_idx]:
                    continue

                # 1. `block:pre` (round-scoped `TokenPrune` + probes):
                prev_ver, prev_act_pos, prev_act_val = cur_map.version, active_pos_2d, active_val_2d
                cur_h = runtime.execute_stream_site(
                    req_state=req_state, site=b_site, timing="pre", call_key=ckey,
                    hidden=cur_h, domain="llm", seq_dim=1,
                )
                _sync_after_stream_prune(prev_ver, prev_act_pos, prev_act_val)

                # 2. Loop-aware self-attention with 2D `(layer_idx, round_idx)` `LoopCacheManager`:
                eff_val_for_attn = active_mask_2d if active_mask_2d is not None else active_val_2d
                norm1 = dec_layer.input_layernorm(cur_h)
                a_out = _run_hf_loop_attn(
                    a_mod=dec_layer.self_attn, l_idx=l_idx, r_idx=r_idx, num_rounds=num_rounds,
                    ckey=ckey, a_site=a_site, normed_1=norm1, position_embeddings=cur_pe,
                    rotate_single_fn=rotate_single_fn, active_pos_2d=active_pos_2d,
                    active_valid_2d=eff_val_for_attn, loop_cache=loop_cache, runtime=runtime, req_state=req_state,
                )
                h_mid = cur_h + a_out
                if active_mask_2d is not None:
                    h_mid = torch.where(active_mask_2d.unsqueeze(-1), h_mid, cur_h)

                # 2b. `post_attn:post`:
                if runtime.plan.has_any_binding_at(pa_site):
                    prev_v_pa, prev_p_pa, prev_val_pa = cur_map.version, active_pos_2d, active_val_2d
                    h_mid = runtime.execute_stream_site(
                        req_state=req_state, site=pa_site, timing="post", call_key=ckey,
                        hidden=h_mid, domain="llm", seq_dim=1,
                    )
                    if req_state.current_map("llm").version != prev_v_pa:
                        cur_h = h_mid
                        _sync_after_stream_prune(prev_v_pa, prev_p_pa, prev_val_pa)

                # 3. FFN (goes through mounted `_patched_mlp`, automatically picking up `_cur_loop_round_idx`):
                mlp_res = dec_layer.mlp(dec_layer.post_attention_layernorm(h_mid))
                mlp_out = mlp_res[0] if isinstance(mlp_res, tuple) else mlp_res
                h_next = h_mid + mlp_out

                # Freeze exited tokens out-of-place whenever `active_mask_2d` is active:
                cur_h = torch.where(active_mask_2d.unsqueeze(-1), h_next, cur_h) if active_mask_2d is not None else h_next

                # 4. `block:post` (round-scoped `TokenPrune` + probes):
                prev_ver_p, prev_act_p, prev_val_p = cur_map.version, active_pos_2d, active_val_2d
                cur_h = runtime.execute_stream_site(
                    req_state=req_state, site=b_site, timing="post", call_key=ckey,
                    hidden=cur_h, domain="llm", seq_dim=1,
                )
                _sync_after_stream_prune(prev_ver_p, prev_act_p, prev_val_p)

            # 5. End-of-round early exit (`r_idx < num_rounds - 1`):
            if exit_depths_2d is not None and active_mask_2d is not None and r_idx < num_rounds - 1 and int(cur_h.shape[1]) > 0:
                next_cnts = host_round_counts.get(r_idx + 1) if host_round_counts is not None else None
                cur_cnts = cur_map.host_sample_valid_counts
                host_may_exit = not (next_cnts is not None and cur_cnts is not None and next_cnts == cur_cnts)
                exiting_now = active_mask_2d & (exit_depths_2d <= r_idx)
                loop_cache.mark_exited_after_round(active_pos_2d, exiting_now, r_idx, host_may_exit=host_may_exit)
                if host_may_exit:
                    has_frozen_exits = True
                stay_mask = active_mask_2d & (~exiting_now)

                will_compact = next_cnts is not None and max(next_cnts, default=0) < int(cur_h.shape[1])
                if host_may_exit and (will_compact or did_phys_compact):
                    cur_valid = active_val_2d if active_val_2d is not None else torch.ones_like(active_mask_2d)
                    save_m = cur_valid & (~stay_mask)
                    rel_pos = active_pos_2d - step_start
                    ex_valid = save_m & (rel_pos >= 0) & (rel_pos < q_entry)
                    saved_ext = torch.cat([saved_exit_h, saved_exit_h.new_zeros((bsz, 1, h_dim))], dim=1)
                    safe_rel = torch.where(ex_valid, rel_pos, torch.full_like(rel_pos, q_entry))
                    idx_s = safe_rel.unsqueeze(-1).expand(-1, -1, h_dim)
                    cur_slot_val = torch.gather(saved_ext, 1, idx_s)
                    upd_val = torch.where(ex_valid.unsqueeze(-1), cur_h, cur_slot_val)
                    saved_ext = saved_ext.scatter(1, idx_s, upd_val)
                    saved_exit_h = saved_ext[:, :q_entry, :]

                if will_compact:
                    assert next_cnts is not None
                    did_phys_compact = True
                    cur_h, active_pos_2d, exit_depths_2d, active_val_2d, cur_pe, cur_map, h0_buf = _compact_round_state_zero_sync(
                        cur_h=cur_h, active_pos_2d=active_pos_2d, exit_depths_2d=exit_depths_2d,
                        stay_mask_2d=stay_mask, next_counts=next_cnts, cur_map=cur_map,
                        req_state=req_state, recompute_rope_fn=recompute_rope_fn, r_idx=r_idx, h0_tensor=h0_buf,
                    )
                    max_n = int(cur_h.shape[1])
                    if max_n > 0:
                        active_mask_2d = (
                            active_val_2d.clone()
                            if active_val_2d is not None
                            else torch.ones((bsz, max_n), dtype=torch.bool, device=dev)
                        )
                    else:
                        active_mask_2d = torch.empty((bsz, 0), dtype=torch.bool, device=dev)
                elif host_may_exit:
                    active_mask_2d = stay_mask

        # 6. Reassemble physically compacted active tokens with early-exited frozen tokens at loop body exit:
        if did_phys_compact and has_frozen_exits:
            full_ext = torch.cat([saved_exit_h, saved_exit_h.new_zeros((bsz, 1, h_dim))], dim=1)
            if int(cur_h.shape[1]) > 0:
                rel_a = active_pos_2d - step_start
                a_valid = (rel_a >= 0) & (rel_a < q_entry)
                if active_mask_2d is not None:
                    a_valid = a_valid & active_mask_2d
                elif active_val_2d is not None:
                    a_valid = a_valid & active_val_2d
                safe_a = torch.where(a_valid, rel_a, torch.full_like(rel_a, q_entry))
                idx_a = safe_a.unsqueeze(-1).expand(-1, -1, h_dim)
                full_ext = full_ext.scatter(1, idx_a, torch.where(a_valid.unsqueeze(-1), cur_h, torch.gather(full_ext, 1, idx_a)))
            cur_h = full_ext[:, :q_entry, :]
            next_v = cur_map.version + 1
            n_ent = entry_map.num_tokens
            ident_ent = torch.arange(n_ent, dtype=torch.int64, device=dev)
            restored_map = dc_replace(entry_map, version=next_v)
            d_rest = LayoutDelta(
                src_domain="llm", src_version=cur_map.version, dst_domain="llm", dst_version=next_v,
                num_in=n_ent, num_out=n_ent, old_to_new=ident_ent, new_to_old=ident_ent,
                status=torch.zeros((n_ent,), dtype=torch.int8, device=dev),
                rep_old=ident_ent, restore_from_node=("llm", entry_map.version),
            )
            req_state.layout_graph.add_edge(d_rest, restored_map)
            cur_map = restored_map
            cur_pe = recompute_rope_fn(cur_h, cur_map)

        req_state.metadata["loop_round_query_lengths"] = round_q_lens
        cur_cpos = (
            cur_cpos[:1].to(dev) + torch.arange(int(cur_h.shape[1]), device=dev, dtype=cur_cpos.dtype)
            if cur_cpos.numel() > 0
            else torch.arange(int(cur_h.shape[1]), device=dev, dtype=torch.int64)
        )
        return cur_h, cur_pe, cur_cpos, cur_map
    finally:
        req_state.step_cache.pop("_cur_loop_round_idx", None)


__all__ = [
    "LoopTransformConfig",
    "build_loop_spec_from_config",
    "configure_hf_loop",
    "parse_loop_config",
    "run_hf_loop_body",
]
