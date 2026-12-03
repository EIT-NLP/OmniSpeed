# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Static Decode-Graph plan compiler and scope-tag helpers (`_decode_graph_plan.py`).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Supports both pure `token_kv_cache` decoders and hybrid `3:1 GatedDeltaNet` (`recurrent_conv_state`)
decoders (`Qwen3.5 / Qwen3.8`), gated `q_proj` (`[query, gate]`), and explicit `head_dim`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from omnispeed.core.modality import (
    TAG_AUDIO as _TAG_AUDIO,
    TAG_PAD as _TAG_PAD,
    TAG_POST_AUDIO_TEXT as _TAG_POST_AUDIO_TEXT,
    TAG_POST_VIS_AND_MEDIA as _TAG_POST_VIS_AND_MEDIA,
    TAG_POST_VIS_TEXT as _TAG_POST_VIS_TEXT,
    TAG_SYSTEM as _TAG_SYSTEM,
    TAG_TEXT as _TAG_TEXT,
    TAG_VIDEO as _TAG_VIDEO,
    TAG_VISION as _TAG_VISION,
    is_non_decode_scope,
    normalize_scope_name,
    scope_to_kv_tag,
)
from omnispeed.core.regions import (
    WindowPattern,
    decode_query_scope_matches,
    kv_tags_to_scope_mask_2d as _l1_kv_tags_to_scope_mask_2d,
    parse_window_pattern,
)
from omnispeed.core.types import ConfigValidationError, LayerStateKind, Quant, Replace, ScopeSpec, Skip


def kv_tags_mask_2d(tags_2d: torch.Tensor, scope: ScopeSpec) -> torch.Tensor:
    return _l1_kv_tags_to_scope_mask_2d(tags_2d, scope, strict=True)


@dataclass(frozen=True)
class DecodeHeadCluster:
    heads: tuple[int, ...]
    local_q_indices: tuple[int, ...]
    kv_head_indices: tuple[int, ...]
    route_cuts: tuple[tuple[ScopeSpec, ScopeSpec], ...]
    win_rules: tuple[tuple[ScopeSpec, ScopeSpec, WindowPattern], ...]
    use_aten_varlen: bool
    aten_win_left: int
    aten_win_right: int


@dataclass(frozen=True)
class CompiledDecodeLayer:
    layer_idx: int
    state_kind: LayerStateKind
    skip_whole_block: bool
    writes_kv: bool
    active_heads: tuple[int, ...]
    q_col_sel: tuple[int, ...] | None  # `[len(active_heads) * head_dim]` (`in_sel` for `o_proj`)
    q_proj_sel: tuple[int, ...] | None  # `[len(active_heads) * (2*head_dim if gated else head_dim)]`
    attn_output_gate: Literal["none", "sigmoid", "silu"]
    needed_kv_heads: tuple[int, ...]
    clusters: tuple[DecodeHeadCluster, ...]
    active_state_groups: tuple[int, ...]
    gdn_qkv_sel: tuple[int, ...] | None
    gdn_v_sel: tuple[int, ...] | None
    gdn_vh_sel: tuple[int, ...] | None
    ffn_skip_whole: bool
    ffn_ret_txt: tuple[int, ...] | None
    ffn_rank_txt: tuple[int, ...] | None
    low_rank_branch: Any = None
    kv_quant_spec: Any = None


def _compile_layer_ffn(
    plan: Any,
    runtime: Any,
    ffn_site: str,
    inter_size: int,
) -> tuple[bool, str, bool, tuple[int, ...] | None, tuple[int, ...] | None, Any]:
    ffn_skips: list[Skip] = []
    active_lr_act: Replace | None = None
    active_lr_comp_idx: int | None = None
    for fe in plan.bindings_at(ffn_site, "pre", "decode"):
        if fe.binding.mode == "read_only":
            continue
        for fact in fe.binding.static_actions:
            if isinstance(fact, Skip):
                sc_s = fact.region.token_scope or "all"
                if is_non_decode_scope(sc_s):
                    continue
                if sc_s not in ("all", "text"):
                    return False, f"Unsupported Decode FFN Skip token_scope={sc_s!r} at {ffn_site!r}.", False, None, None, None
                ffn_skips.append(fact)
            elif isinstance(fact, Replace):
                sc_r = fact.region.token_scope or "all"
                if is_non_decode_scope(sc_r):
                    continue
                if sc_r not in ("all", "text"):
                    return False, f"Unsupported Decode FFN Replace token_scope={sc_r!r} at {ffn_site!r}.", False, None, None, None
                active_lr_act = fact
                active_lr_comp_idx = fe.compressor_idx

    artifacts = runtime.prepared_state.artifacts
    op_reg = (
        runtime.prepared_state.get_operator(ffn_site, compressor_idx=active_lr_comp_idx)
        if hasattr(runtime.prepared_state, "get_operator")
        else None
    )
    lr_branch = None
    if active_lr_act is not None:
        if op_reg is not None:
            lr_branch = op_reg.op_module
        else:
            rec_by_id = artifacts.get(("_low_rank_branch_by_id", ffn_site, dict(active_lr_act.params).get("instance_id")))
            if rec_by_id is not None:
                lr_branch = rec_by_id[0]
            else:
                rec_def = artifacts.get(("_low_rank_branch", ffn_site))
                if rec_def is not None:
                    lr_branch = rec_def[0]
    else:
        if op_reg is not None and op_reg.is_full_replace:
            lr_branch = op_reg.op_module
        else:
            full_rec = artifacts.get(("_low_rank_full_branch", ffn_site))
            if full_rec is not None:
                lr_branch = full_rec

    ffn_skip_whole = False
    ffn_ret_txt: tuple[int, ...] | None = None
    ffn_rank_txt: tuple[int, ...] | None = None
    if any(s.region.experts is not None for s in ffn_skips) or (
        active_lr_act is not None and active_lr_act.variant == "moe_topk"
    ):
        return (
            False,
            f"MoE Region.experts / moe_topk at {ffn_site!r} cannot be captured in static CUDA Graph.",
            False,
            None,
            None,
            None,
        )
    if ffn_skips:
        if all(s.region.channels == "all" and s.region.experts is None for s in ffn_skips) and any(
            (s.region.token_scope or "all") in ("all", "text") for s in ffn_skips
        ):
            ffn_skip_whole = True
        else:
            dis_txt: set[int] = set()
            for s in ffn_skips:
                if s.region.channel_axis != "ffn_channel":
                    continue
                if s.region.token_scope in ("all", "text"):
                    d_set = set(range(inter_size)) if s.region.channels == "all" else {int(x) for x in s.region.channels if 0 <= int(x) < inter_size}
                    dis_txt |= d_set
            if dis_txt:
                inv = artifacts.get(("_ffn_perm_inv", ffn_site))
                if isinstance(inv, (list, tuple)) and len(inv) == inter_size:
                    dis_perm = {int(inv[c]) for c in dis_txt}
                    ffn_ret_txt = tuple(sorted(c for c in range(inter_size) if c not in dis_perm))
                else:
                    ffn_ret_txt = tuple(c for c in range(inter_size) if c not in dis_txt)
                if len(ffn_ret_txt) == inter_size:
                    ffn_ret_txt = None

            if lr_branch is not None and any(s.region.channel_axis == "rank" for s in ffn_skips):
                r_w = int(lr_branch.rank)
                dis_r: set[int] = set()
                for s in ffn_skips:
                    if s.region.channel_axis == "rank" and s.region.token_scope in ("all", "text"):
                        d_set = set(range(r_w)) if s.region.channels == "all" else {int(x) for x in s.region.channels if 0 <= int(x) < r_w}
                        dis_r |= d_set
                if dis_r:
                    ffn_rank_txt = tuple(c for c in range(r_w) if c not in dis_r)
                    if len(ffn_rank_txt) == r_w:
                        ffn_rank_txt = None
    return True, "", ffn_skip_whole, ffn_ret_txt, ffn_rank_txt, lr_branch


def compile_decode_plan(
    language_model: nn.Module,
    plan: Any,
    runtime: Any,
    component: str = "llm",
) -> tuple[bool, str, tuple[CompiledDecodeLayer, ...]]:
    """Statically analyze whether `plan` is 100% Decode-Graph capturable; return `(ok, reason, layers)`."""
    dec_state_types: tuple[LayerStateKind, ...] = (
        plan.effective_layer_state_types_for("decode")
        if hasattr(plan, "effective_layer_state_types_for")
        else plan.effective_layer_state_types
    )
    has_kv_layers = any(st == "token_kv_cache" for st in dec_state_types)
    if has_kv_layers and not hasattr(torch.ops.aten, "_flash_attention_forward"):
        return False, "PyTorch build lacks `torch.ops.aten._flash_attention_forward`.", ()

    if any(st not in ("token_kv_cache", "recurrent_conv_state", "stateless") for st in dec_state_types):
        return False, f"Component {component!r} has unsupported Decode layer state types {set(dec_state_types)!r}.", ()

    if plan.spec.loop_spec is not None or plan.spec.components[component].max_rounds > 1:
        return False, "Multi-round Loop backbones use eager round execution.", ()

    cfg = language_model.config
    num_layers = len(language_model.layers)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // num_heads))
    inter_size = int(getattr(cfg, "intermediate_size", None) or getattr(cfg, "moe_intermediate_size", None) or 0)
    kv_groups = num_heads // num_kv_heads
    static_blk_skips = plan.static_whole_block_skips(component)
    kv_quant_specs = plan.kv_quant_specs() if hasattr(plan, "kv_quant_specs") else {}

    from omnispeed.core.compressor import Compressor as _BaseComp

    for entry in plan.entries:
        b = entry.binding
        if "decode" not in b.phases:
            continue
        s_spec = plan.spec.sites[b.site]
        if s_spec.component != component:
            continue
        if b.signals:
            return False, f"Decode signal subscription at {b.site!r} requires eager path.", ()
        if b.mode == "read_only":
            comp_cls = runtime.compressor_type_at(entry.compressor_idx)
            if (
                all(eff.action_kind == "quant" for eff in b.declared_effects)
                and comp_cls.on_post_site is _BaseComp.on_post_site
                and comp_cls.on_pre_site is _BaseComp.on_pre_site
            ):
                continue
            return False, f"Decode read_only Python hook at {b.site!r} cannot be captured in CUDAGraph.", ()
        if not b.static_actions:
            return False, f"Dynamic Decode hook at {b.site!r} cannot be captured in CUDAGraph.", ()
        for act in b.static_actions:
            if isinstance(act, Quant):
                if act.target_kind in ("weight", "kv_cache"):
                    continue
                return False, f"Quant(target_kind={act.target_kind!r}) in Decode at {b.site!r} is not graph compatible.", ()
            if b.timing != "pre":
                return False, f"Decode action {type(act).__name__} at {b.site!r} requires timing='pre'.", ()
            if not isinstance(act, (Skip, Replace)):
                return False, f"Action {type(act).__name__} in Decode at {b.site!r} is not static-graph compatible.", ()
            if not act.region.is_static():
                return False, f"Dynamic Tensor Region in Decode at {b.site!r} is not graph compatible.", ()

    compiled_layers: list[CompiledDecodeLayer] = []
    for l_idx in range(num_layers):
        st_kind = dec_state_types[l_idx]
        l_schema = plan.spec.layer_schemas[l_idx] if l_idx < len(plan.spec.layer_schemas) else None
        dec_layer = language_model.layers[l_idx]
        s_attn_mod = getattr(dec_layer, "self_attn", None)
        g_kind: Literal["none", "sigmoid", "silu"] = (
            l_schema.attn_output_gate
            if l_schema is not None
            else ("sigmoid" if bool(getattr(s_attn_mod, "attn_output_gate", False)) else "none")
        )

        if l_idx in static_blk_skips and "decode" in static_blk_skips[l_idx]:
            compiled_layers.append(
                CompiledDecodeLayer(
                    layer_idx=l_idx, state_kind=st_kind, skip_whole_block=True, writes_kv=False,
                    active_heads=(), q_col_sel=None, q_proj_sel=None, attn_output_gate=g_kind,
                    needed_kv_heads=(), clusters=(), active_state_groups=(),
                    gdn_qkv_sel=None, gdn_v_sel=None, gdn_vh_sel=None,
                    ffn_skip_whole=True, ffn_ret_txt=None, ffn_rank_txt=None, low_rank_branch=None,
                    kv_quant_spec=kv_quant_specs.get(l_idx),
                )
            )
            continue

        blk_entries = plan.bindings_at(f"{component}.layer.{l_idx}.block", "pre", "decode")
        for be in blk_entries:
            if be.binding.mode != "read_only":
                for ba in be.binding.static_actions:
                    if isinstance(ba, Skip) and is_non_decode_scope(ba.region.token_scope):
                        continue
                    return False, f"Non-media block action {ba!r} in Decode at layer {l_idx}.", ()

        attn_site = f"{component}.layer.{l_idx}.attn"
        ffn_site = f"{component}.layer.{l_idx}.ffn"
        ok_ffn, reason_ffn, ffn_skip_whole, ffn_ret_txt, ffn_rank_txt, lr_branch = _compile_layer_ffn(
            plan, runtime, ffn_site, inter_size
        )
        if not ok_ffn:
            return False, reason_ffn, ()
        is_moe_ffn = (
            (l_idx < len(plan.spec.ffn_schemas) and plan.spec.ffn_schemas[l_idx].is_moe)
            or hasattr(getattr(dec_layer, "mlp", None), "experts")
        )
        if is_moe_ffn and not ffn_skip_whole:
            return (
                False,
                f"Layer {l_idx} uses dynamic Sparse-MoE routing incompatible with static CUDA Graph capture.",
                (),
            )

        if st_kind == "recurrent_conv_state":
            rec_spec = plan.spec.recurrent_state_specs.get(l_idx)
            if rec_spec is None:
                return False, f"Missing RecurrentStateSpec for recurrent_conv_state layer {l_idx}.", ()
            num_sg = rec_spec.num_state_groups
            dis_sg: set[int] = set()
            for ae in plan.bindings_at(attn_site, "pre", "decode"):
                if ae.binding.mode == "read_only":
                    continue
                for act in ae.binding.static_actions:
                    if isinstance(act, Skip):
                        sc = act.region.token_scope or "all"
                        if is_non_decode_scope(sc):
                            continue
                        if sc in ("all", "text"):
                            sg_raw = "all" if act.region.state_groups is None else act.region.state_groups
                            sg_set = set(range(num_sg)) if sg_raw == "all" else {int(x) for x in sg_raw if 0 <= int(x) < num_sg}
                            dis_sg |= sg_set
                        else:
                            return False, f"Unsupported Decode linear-attn Skip {act!r} at {attn_site!r}.", ()
                    elif isinstance(act, Replace):
                        return False, f"Unsupported Decode linear-attn Replace {act!r} at {attn_site!r}.", ()

            act_sg = tuple(m for m in range(num_sg) if m not in dis_sg)
            if len(act_sg) == num_sg or len(act_sg) == 0:
                qkv_s, v_s, vh_s = None, None, None
            else:
                g_rat = rec_spec.v_heads_per_group
                dk = rec_spec.k_head_dim
                dv = rec_spec.v_head_dim
                ktot = num_sg * dk
                vw = g_rat * dv
                qkv_s = tuple(
                    [m * dk + d for m in act_sg for d in range(dk)]
                    + [ktot + m * dk + d for m in act_sg for d in range(dk)]
                    + [2 * ktot + m * vw + d for m in act_sg for d in range(vw)]
                )
                v_s = tuple(m * vw + d for m in act_sg for d in range(vw))
                vh_s = tuple(m * g_rat + g for m in act_sg for g in range(g_rat))

            compiled_layers.append(
                CompiledDecodeLayer(
                    layer_idx=l_idx, state_kind="recurrent_conv_state", skip_whole_block=False, writes_kv=False,
                    active_heads=(), q_col_sel=None, q_proj_sel=None, attn_output_gate="none",
                    needed_kv_heads=(), clusters=(), active_state_groups=act_sg,
                    gdn_qkv_sel=qkv_s, gdn_v_sel=v_s, gdn_vh_sel=vh_s,
                    ffn_skip_whole=ffn_skip_whole, ffn_ret_txt=ffn_ret_txt,
                    ffn_rank_txt=ffn_rank_txt, low_rank_branch=lr_branch,
                )
            )
            continue

        # `token_kv_cache` layer compilation:
        attn_type = getattr(dec_layer, "attention_type", "full_attention")
        native_sw = getattr(cfg, "sliding_window", None) if attn_type == "sliding_attention" else None
        disabled_q: set[int] = set()
        drops_kv = False
        cuts_by_h: dict[int, list[tuple[ScopeSpec, ScopeSpec]]] = {h: [] for h in range(num_heads)}
        wins_by_h: dict[int, list[tuple[ScopeSpec, ScopeSpec, WindowPattern]]] = {h: [] for h in range(num_heads)}
        if native_sw is not None and int(native_sw) > 0:
            nat_wp = WindowPattern(window_size=int(native_sw), coord_mode="slot")
            for h in range(num_heads):
                wins_by_h[h].append(("all", "all", nat_wp))

        for ae in plan.bindings_at(attn_site, "pre", "decode"):
            if ae.binding.mode == "read_only":
                continue
            for act in ae.binding.static_actions:
                if isinstance(act, Skip):
                    reg = act.region
                    h_set = set(range(num_heads)) if reg.heads == "all" else {int(x) for x in reg.heads if 0 <= int(x) < num_heads}
                    if reg.query_scope is not None:
                        for h in h_set:
                            cuts_by_h[h].append((reg.query_scope, reg.kv_scope))
                    elif reg.token_scope == "all" and (reg.heads != "all" or act.kv_mode == "drop"):
                        disabled_q |= h_set
                        if act.kv_mode == "drop":
                            drops_kv = True
                    elif is_non_decode_scope(reg.token_scope):
                        continue
                    else:
                        return False, f"Unsupported Decode attention Skip {act!r} at {attn_site!r}.", ()
                elif isinstance(act, Replace):
                    if act.replace_kind != "pattern_replace":
                        return False, f"Unsupported Decode attention Replace {act!r} at {attn_site!r}.", ()
                    wpat = parse_window_pattern(act)
                    if wpat.coord_mode == "native_2d":
                        return False, "native_2d WindowAttention is ViT-only.", ()
                    if wpat.log_mass_bias:
                        return False, "WindowAttentionReplace(log_mass_bias=True) uses eager Decode mass tracking.", ()
                    q_sc: ScopeSpec = act.region.query_scope or act.region.token_scope or "all"
                    k_sc: ScopeSpec = act.region.kv_scope
                    h_set = set(range(num_heads)) if act.region.heads == "all" else {int(x) for x in act.region.heads if 0 <= int(x) < num_heads}
                    for h in h_set:
                        wins_by_h[h].append((q_sc, k_sc, wpat))

        act_heads = tuple(h for h in range(num_heads) if h not in disabled_q)
        h_to_loc = {h: idx_loc for idx_loc, h in enumerate(act_heads)}
        q_row_w = (2 * head_dim) if g_kind != "none" else head_dim
        q_col_sel = None if len(act_heads) == num_heads else tuple(h * head_dim + d for h in act_heads for d in range(head_dim))
        q_proj_sel = None if len(act_heads) == num_heads else tuple(h * q_row_w + d for h in act_heads for d in range(q_row_w))
        needed_kv = (
            tuple(g for g in range(num_kv_heads) if any((g * kv_groups + o) in act_heads for o in range(kv_groups)))
            if drops_kv
            else tuple(range(num_kv_heads))
        )
        writes_kv = len(needed_kv) > 0

        grp_map: dict[tuple[Any, ...], list[int]] = {}
        for h in act_heads:
            grp_map.setdefault((tuple(cuts_by_h[h]), tuple(wins_by_h[h])), []).append(h)

        clusters: list[DecodeHeadCluster] = []
        for (c_tup, w_tup), hl in grp_map.items():
            h_tup = tuple(hl)
            loc_tup = tuple(h_to_loc[h] for h in h_tup)
            kv_tup = tuple(h // kv_groups for h in h_tup)
            use_aten = False
            w_l, w_r = -1, -1
            if not c_tup and len(w_tup) == 0:
                use_aten = True
            elif (
                not c_tup
                and len(w_tup) == 1
                and w_tup[0][0] == "all"
                and w_tup[0][1] == "all"
                and w_tup[0][2].sink_size == 0
                and w_tup[0][2].coord_mode == "slot"
            ):
                use_aten = True
                w_l = max(0, w_tup[0][2].window_size - 1)
                w_r = w_tup[0][2].window_right
            clusters.append(
                DecodeHeadCluster(
                    heads=h_tup, local_q_indices=loc_tup, kv_head_indices=kv_tup,
                    route_cuts=c_tup, win_rules=w_tup, use_aten_varlen=use_aten,
                    aten_win_left=w_l, aten_win_right=w_r,
                )
            )

        kvq_spec = kv_quant_specs.get(l_idx)
        if kvq_spec is not None:
            if head_dim < 32 or (head_dim & (head_dim - 1)) != 0:
                return (
                    False,
                    f"KV-4bit Decode CUDA Graph at layer {l_idx} requires power-of-2 head_dim >= 32, got {head_dim}.",
                    (),
                )
            from omnispeed._kernels.kv4 import is_triton_kv4_available

            if not is_triton_kv4_available():
                return (
                    False,
                    f"KV-4bit Decode CUDA Graph at layer {l_idx} requires Triton kernels, which are unavailable.",
                    (),
                )
        compiled_layers.append(
            CompiledDecodeLayer(
                layer_idx=l_idx, state_kind="token_kv_cache", skip_whole_block=False, writes_kv=writes_kv,
                active_heads=act_heads, q_col_sel=q_col_sel, q_proj_sel=q_proj_sel, attn_output_gate=g_kind,
                needed_kv_heads=needed_kv, clusters=tuple(clusters),
                active_state_groups=(), gdn_qkv_sel=None, gdn_v_sel=None, gdn_vh_sel=None,
                ffn_skip_whole=ffn_skip_whole, ffn_ret_txt=ffn_ret_txt,
                ffn_rank_txt=ffn_rank_txt, low_rank_branch=lr_branch, kv_quant_spec=kvq_spec,
            )
        )

    return True, "", tuple(compiled_layers)
