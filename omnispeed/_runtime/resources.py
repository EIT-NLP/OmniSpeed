# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""3D/2D `Replace` conflict checks, `1x/2x` residency accounting, Stage-40 fusion, and 6-stage `on_prepare`.

Layer L4 (`omnispeed._runtime.resources`): internal companion to `omnispeed.runtime`.
Enforces the deterministic 6-stage preparation order:
  10 `operator_replace` (`LowRankFFNReplace`)
  20 `static_permute_subset` (`MWOP` `[A|B|C|E]` coupled channel permutation)
  30 `canonical_quant` (`WeightQuantCompressor` canonical `W4G128` encoding)
  40 `fusion_and_transform` (`QKV / gate_up` `FusedProjection` + `int4pack / Humming` backend attachment)
  50 `backbone_patches` (`Compressor` stage 50 + `backbone_mod.install`)
  60 `decode_graph` (`DecodeGraphRunner` lazy bucketed graph attachment)
With strict LIFO reverse teardown in `rt.remove()`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn

from omnispeed.backbones.projection import FusedProjection, SubProjectionView
from omnispeed.core.backend_registry import get_linear_backend_factory
from omnispeed.core.quant_format import concat_canonical_int4
from omnispeed.core.regions import parse_window_pattern, region_overlap_2d, region_overlap_3d
from omnispeed.core.state import PrepareContext
from omnispeed.core.types import (
    BackendCapabilityError,
    ConfigValidationError,
    PatchConflictError,
    PatchSpec,
    PlanConflictError,
    Replace,
)


def _resolve_dotted_module(root: nn.Module, dotted_path: str) -> nn.Module | None:
    cur: Any = root
    for part in dotted_path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur if isinstance(cur, nn.Module) else None


def validate_replace_and_quant_conflicts(
    raw_entries: Sequence[Any],
    spec: Any,
    workload: str,
    has_continuous_merge: bool,
) -> None:
    """Enforce 3D `pattern_replace` & 2D `operator_replace` conflict lattices, `D-only` train guard, and `source` Window guard."""
    # `(site, phase) -> list[Replace]`
    pat_by_slot: dict[tuple[str, str], list[Replace]] = {}
    op_by_slot: dict[tuple[str, str], list[Replace]] = {}

    for entry in raw_entries:
        b = entry.binding
        s_spec = spec.sites[b.site]
        all_effs = b.declared_effects

        # Reject `D-only` trainable `operator_replace` in `train`/`rl` workload (receives zero gradients -> breaks DDP!):
        for eff in all_effs:
            if (
                workload in ("train", "rl")
                and eff.action_kind == "replace"
                and eff.replace_kind == "operator_replace"
                and eff.trainable
                and "train" not in b.phases
            ):
                raise PlanConflictError(
                    f"Trainable operator_replace at {b.site!r} binds phases={b.phases!r} without 'train'; "
                    f"D-only trainable branches receive zero gradients under workload={workload!r}."
                )
            if eff.action_kind == "replace" and eff.uses_kv_positions and has_continuous_merge:
                raise PlanConflictError(
                    f"WindowAttentionReplace(coord_mode='source') at {b.site!r} conflicts with upstream "
                    "continuous `position_policy='weighted_mean'` merge; use 'anchor'/'first_source'/'last_source' or coord_mode='slot'."
                )

        for st_act in b.static_actions:
            if not isinstance(st_act, Replace):
                continue
            if st_act.region.target in ("attn", "ffn", "block") and s_spec.kind != st_act.region.target:
                raise PlanConflictError(
                    f"Replace(target={st_act.region.target!r}) cannot bind to site {b.site!r} (kind={s_spec.kind!r})."
                )
            if st_act.replace_kind == "pattern_replace":
                wpat = None if st_act.variant == "custom_pattern" else parse_window_pattern(st_act)
                if wpat is not None and wpat.coord_mode == "source" and has_continuous_merge:
                    raise PlanConflictError(
                        f"WindowAttentionReplace(coord_mode='source') at {b.site!r} conflicts with upstream "
                        "`weighted_mean` merge; use coord_mode='slot' or discrete representative merge policy."
                    )
                for ph in b.phases:
                    pat_by_slot.setdefault((b.site, ph), []).append(st_act)
            elif st_act.replace_kind == "operator_replace":
                for ph in b.phases:
                    op_by_slot.setdefault((b.site, ph), []).append(st_act)

    # 1. 3D `(heads, query_scope, kv_scope)` overlap check for `pattern_replace`:
    for (s_name, ph), reps in pat_by_slot.items():
        if len(reps) <= 1:
            continue
        q_key = f"{s_name}.q_proj"
        num_heads = spec.projections[q_key].num_units if q_key in spec.projections else 128
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                if region_overlap_3d(reps[i].region, reps[j].region, num_heads):
                    raise PlanConflictError(
                        f"3D overlapping pattern_replace rules at ({s_name!r}, phase={ph!r}): "
                        f"{reps[i].region!r} vs {reps[j].region!r} (note: 'text' overlaps 'post_vision_text')."
                    )

    # 2. 2D `(heads|state_groups|channels, scope)` overlap check for `operator_replace`:
    for (s_name, ph), reps in op_by_slot.items():
        if len(reps) <= 1:
            continue
        s_spec = spec.sites[s_name]
        is_attn = s_spec.kind == "attn"
        if is_attn and s_spec.layer_idx is not None and s_spec.layer_idx in getattr(spec, "recurrent_state_specs", {}):
            width = spec.recurrent_state_specs[s_spec.layer_idx].num_state_groups
        else:
            p_key = f"{s_name}.q_proj" if is_attn else f"{s_name}.gate_proj"
            if p_key not in spec.projections and not is_attn:
                p_key = f"{s_name}.up_proj"
            width = spec.projections[p_key].num_units if p_key in spec.projections else 4096
        n_exp = (
            spec.ffn_schemas[s_spec.layer_idx].num_experts
            if (s_spec.layer_idx is not None and s_spec.layer_idx < len(getattr(spec, "ffn_schemas", ())))
            else 0
        )
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                if region_overlap_2d(reps[i].region, reps[j].region, width, is_attn=is_attn, num_experts=n_exp):
                    raise PlanConflictError(
                        f"2D overlapping operator_replace rules at ({s_name!r}, phase={ph!r}): "
                        f"{reps[i].region!r} vs {reps[j].region!r}."
                    )


def summarize_weight_accounting(residency: dict[str, str], has_quant: bool) -> str:
    vals = set(residency.values())
    if "2x_resident" in vals:
        return "2x_resident"
    if "1x_replaced" in vals or has_quant:
        return "1x_replaced"
    return "1x_shared"


@torch.no_grad()
def _install_stage40_fusion_and_backends(rt: Any) -> None:
    """Stage 40: fuse eligible `QKV / gate_up` groups BEFORE hardware transform, then attach all backends."""
    p_state = rt._prepared_state
    projs = p_state.projections
    spec = rt.plan.spec
    unwrapped = rt._unwrapped
    fused_member_keys: set[str] = set()

    if rt.fuse_projections and spec.fusion_groups:
        for fg in spec.fusion_groups:
            # Skip group if any member is missing (pre-fused model), replaced by LowRankFFN, or wrapped by unmerged LoRA:
            if not all(k in projs for k in fg.member_Projection_keys):
                continue
            member_mps = [projs[k] for k in fg.member_Projection_keys]
            if any(hasattr(mp.raw_module, "base_layer") or isinstance(mp.raw_module, SubProjectionView) for mp in member_mps):
                continue
            parent_mod = _resolve_dotted_module(unwrapped, fg.parent_attr_path)
            if (
                parent_mod is None
                or isinstance(parent_mod, FusedProjection)
                or isinstance(getattr(parent_mod, fg.fused_attr_name, None), FusedProjection)
            ):
                continue
            # Skip `gate_up` fusion if Stage 10 replaced `mlp` with `LowRankSwiGLUBranch`:
            if "LowRank" in type(parent_mod).__name__:
                continue

            canon_recs = [p_state.artifacts.get(("_canon_w4", k)) for k in fg.member_Projection_keys]
            has_all_canon = all(r is not None for r in canon_recs)
            has_any_canon = any(r is not None for r in canon_recs)
            if has_any_canon and not has_all_canon:
                # Partial quantization within a fusion group (e.g. quantizing `q_proj` but not `k_proj`): keep unfused!
                continue

            if has_all_canon:
                canons = [r[0] for r in canon_recs]  # type: ignore[index]
                b_scheme = canon_recs[0][1]  # type: ignore[index]
                inv_sc = canon_recs[0][2]  # type: ignore[index]
                em_fp8 = canon_recs[0][3]  # type: ignore[index]
                same_meta = all(
                    r[1] == b_scheme and r[0].group_size == canons[0].group_size and bool(r[3]) == bool(em_fp8)  # type: ignore[index]
                    for r in canon_recs
                )
                same_sc = (
                    all(r[2] is None for r in canon_recs)  # type: ignore[index]
                    if inv_sc is None
                    else all(
                        r[2] is not None and torch.equal(r[2].detach().to("cpu"), inv_sc.detach().to("cpu"))  # type: ignore[index]  # check_public: allow-cold-sync
                        for r in canon_recs
                    )
                )
                if not (same_meta and same_sc):
                    continue
                fused_canon = concat_canonical_int4(canons, interleave_block=0)
                factory = get_linear_backend_factory(b_scheme)
                fused_backend = factory(fused_canon, input_scale_inv=inv_sc, emulate_fp8=em_fp8)
                split_sz = tuple(int(c.out_features) for c in canons)
                in_feat = int(fused_canon.in_features)
                fused_mod = FusedProjection(
                    member_names=fg.member_attrs,
                    split_sizes=split_sz,
                    layout="concat",
                    backend=fused_backend,
                )
            else:
                mods = [mp.module for mp in member_mps]
                if not all(isinstance(getattr(m, "weight", None), torch.Tensor) and m.weight.ndim == 2 for m in mods):
                    continue
                ws = [m.weight.detach() for m in mods]
                split_sz = tuple(int(w.shape[0]) for w in ws)
                in_feat = int(ws[0].shape[1])
                w_cat = torch.cat(ws, dim=0).contiguous()
                if any(isinstance(getattr(m, "bias", None), torch.Tensor) for m in mods):
                    ref_b = next(m.bias for m in mods if isinstance(getattr(m, "bias", None), torch.Tensor))
                    b_cat: torch.Tensor | None = torch.cat(
                        [
                            m.bias.detach()
                            if isinstance(getattr(m, "bias", None), torch.Tensor)
                            else torch.zeros(int(m.weight.shape[0]), dtype=ref_b.dtype, device=ref_b.device)
                            for m in mods
                        ],
                        dim=0,
                    ).contiguous()
                else:
                    b_cat = None
                fused_mod = FusedProjection(
                    member_names=fg.member_attrs,
                    split_sizes=split_sz,
                    layout="concat",
                    weight=w_cat,
                    bias=b_cat,
                )
                # Offload original split BF16 weights to CPU immediately in `rt._stage40_offloaded` so mid-stage errors roll back cleanly!
                if w_cat.device.type != "cpu" and rt._plan.workload == "infer":
                    for m in mods:
                        orig_p = m.weight
                        orig_b = m.bias if isinstance(getattr(m, "bias", None), nn.Parameter) else None
                        saved_w = nn.Parameter(orig_p.detach().to("cpu"), requires_grad=orig_p.requires_grad)
                        saved_b = nn.Parameter(orig_b.detach().to("cpu"), requires_grad=orig_b.requires_grad) if orig_b is not None else None
                        rt._stage40_offloaded.append((m, saved_w, saved_b))
                        m.weight = nn.Parameter(torch.empty(0, dtype=orig_p.dtype, device=orig_p.device), requires_grad=False)

            rt._apply_patch(PatchSpec(owner=parent_mod, attr=fg.fused_attr_name, attr_value=fused_mod, kind="submodule"))
            for m_key, m_attr, out_sz in zip(fg.member_Projection_keys, fg.member_attrs, split_sz):
                mp_ref = projs[m_key]
                orig_raw = mp_ref.raw_module
                sub_view = SubProjectionView(fused_mod, m_attr, in_feat, out_sz, orig_mod=orig_raw, runtime=rt)
                rt._apply_patch(PatchSpec(owner=parent_mod, attr=m_attr, attr_value=sub_view, kind="submodule"))
                p_state.artifacts.setdefault("_stage40_orig_mp_mod", {})[m_key] = orig_raw
                mp_ref.set_module(sub_view)
                fused_member_keys.add(m_key)

    # Attach `LinearBackend` to all remaining unfused quantized projections (`o_proj`, `down_proj`, `LowRankFFN` factors, or unfused QKV/gate_up):
    for p_key, mp in list(projs.items()):
        if p_key in fused_member_keys:
            continue
        rec = p_state.artifacts.get(("_canon_w4", p_key))
        if rec is None:
            continue
        canon, b_scheme, inv_sc, em_fp8 = rec
        factory = get_linear_backend_factory(b_scheme)
        backend = factory(canon, input_scale_inv=inv_sc, emulate_fp8=em_fp8)
        mp.attach_backend(backend)
        target_mod = mp.module

        def _make_q_fwd(orig_fn: Any, b_ref: Any = backend, rt_ref: Any = rt) -> Any:
            def _q_forward(x: torch.Tensor) -> torch.Tensor:
                if rt_ref._disabled_depth > 0 or getattr(rt_ref, "_teacher_depth", 0) > 0 or rt_ref._removed:
                    return orig_fn(x)
                return b_ref(x, prefer_ref=rt_ref.prefer_ref)

            return _q_forward

        rt._apply_patch(PatchSpec(owner=target_mod, attr="forward", make_fn=_make_q_fwd, kind="method"))


def run_staged_prepare(
    rt: Any,
    backbone_mod: Any,
    *,
    calibration_artifacts: dict[Any, Any] | None = None,
) -> None:
    """Execute the deterministic 6-stage `on_prepare` pipeline independent of recipe writing order."""
    unwrapped = rt._unwrapped
    plan = rt.plan
    if calibration_artifacts:
        rt._prepared_state.artifacts.update(calibration_artifacts)

    if hasattr(backbone_mod, "register_projections"):
        rt._prepared_state.projections.update(backbone_mod.register_projections(unwrapped, plan.spec))

    for comp in rt._compressors:
        for aux_spec in comp.aux_models():
            prev_aux = rt._aux_model_specs.get(aux_spec.name)
            if prev_aux is not None and prev_aux != aux_spec:
                raise ConfigValidationError(f"Conflicting AuxModelSpec registrations for name={aux_spec.name!r}.")
            rt._aux_model_specs[aux_spec.name] = aux_spec

    prep_ctx = PrepareContext(spec=plan.spec, prepared_state=rt._prepared_state, _runtime=rt)

    # Sort compressors stably by `(prepare_stage, original_recipe_idx)` while preserving LIFO order in `rt._prepared_order`!
    indexed_comps = list(enumerate(rt._compressors))
    stage_le_30 = sorted(
        [(idx, c) for idx, c in indexed_comps if getattr(c, "prepare_stage", 50) <= 30],
        key=lambda item: (int(getattr(item[1], "prepare_stage", 50)), item[0]),
    )
    stage_31_to_50 = sorted(
        [(idx, c) for idx, c in indexed_comps if 30 < getattr(c, "prepare_stage", 50) <= 50],
        key=lambda item: (int(getattr(item[1], "prepare_stage", 50)), item[0]),
    )
    stage_gt_50 = sorted(
        [(idx, c) for idx, c in indexed_comps if getattr(c, "prepare_stage", 50) > 50],
        key=lambda item: (int(getattr(item[1], "prepare_stage", 50)), item[0]),
    )

    from dataclasses import replace as dc_replace

    # Stages 10 (`operator_replace`) -> 20 (`static_permute_subset`) -> 30 (`canonical_quant`):
    for idx, comp in stage_le_30:
        rt._prepared_order.append(idx)
        comp.on_prepare(dc_replace(prep_ctx, compressor_idx=idx))

    # Stage 40 (`fusion_and_transform`):
    _install_stage40_fusion_and_backends(rt)

    # Stage 50 (`backbone_patches`):
    for idx, comp in stage_31_to_50:
        rt._prepared_order.append(idx)
        comp.on_prepare(dc_replace(prep_ctx, compressor_idx=idx))

    if (
        not plan.is_noop
        or rt.fuse_projections
        or rt.decode_graph
        or rt.llm_layout == "packed_1d"
        or plan.spec.loop_spec is not None
    ):
        for p_spec in backbone_mod.install(unwrapped, plan, rt):
            rt._apply_patch(p_spec)

    # Stage 60 (`decode_graph`):
    for idx, comp in stage_gt_50:
        rt._prepared_order.append(idx)
        comp.on_prepare(dc_replace(prep_ctx, compressor_idx=idx))

    if rt.decode_graph:
        if hasattr(backbone_mod, "install_decode_graph"):
            for p_spec in backbone_mod.install_decode_graph(unwrapped, plan, rt):
                rt._apply_patch(p_spec)
        elif rt.decode_graph is True:
            raise BackendCapabilityError(
                f"Backbone {plan.spec.model_type!r} does not implement `decode_graph=True`."
            )

    has_quant = any(isinstance(k, tuple) and len(k) == 2 and k[0] == "_canon_w4" for k in rt._prepared_state.artifacts)
    has_perm = any(isinstance(k, tuple) and len(k) == 2 and k[0] == "_ffn_perm_inv" for k in rt._prepared_state.artifacts)
    has_weight_mutation = (
        has_quant
        or has_perm
        or bool(rt._prepared_state.operators)
        or bool(rt._stage40_offloaded)
        or bool(rt._prepared_state.artifacts.get("_stage40_orig_mp_mod"))
    )
    if has_weight_mutation:
        def _make_save_guard(orig_save: Any, rt_ref: Any = rt) -> Any:
            def _guarded_save_pretrained(*s_args: Any, **s_kw: Any) -> Any:
                if not getattr(rt_ref, "_allow_raw_save_pretrained", False) and not rt_ref._removed:
                    raise PatchConflictError(
                        "Direct model.save_pretrained() is blocked while quantized, low-rank, fused, or MWOP-permuted "
                        "OmniSpeed patches are mounted; use omnispeed.save_compressed(model, rt, save_dir) or call rt.remove() first."
                    )
                return orig_save(*s_args, **s_kw)

            return _guarded_save_pretrained

        targets_sp = [unwrapped]
        if rt._model is not unwrapped and hasattr(rt._model, "save_pretrained"):
            targets_sp.append(rt._model)
        for sp_mod in targets_sp:
            if hasattr(sp_mod, "save_pretrained") and callable(getattr(sp_mod, "save_pretrained")):
                rt._apply_patch(PatchSpec(owner=sp_mod, attr="save_pretrained", make_fn=_make_save_guard, kind="method"))

    rt._stats["weight_accounting"] = summarize_weight_accounting(rt._prepared_state.residency, has_quant)
    rt._stats["residency_by_site"] = dict(rt._prepared_state.residency)


def run_staged_teardown(rt: Any) -> Exception | None:
    """Restore Stage-40 fused projections and invoke `Compressor.on_teardown` in strict LIFO reverse order."""
    p_state = rt._prepared_state
    orig_mp_mods: dict[str, Any] = p_state.artifacts.pop("_stage40_orig_mp_mod", {})
    for m_key, orig_mod in orig_mp_mods.items():
        if m_key in p_state.projections:
            p_state.projections[m_key].set_module(orig_mod)

    while rt._stage40_offloaded:
        m_mod, saved_w, saved_b = rt._stage40_offloaded.pop()
        dev = m_mod.weight.device
        m_mod.weight = nn.Parameter(saved_w.data.to(dev), requires_grad=saved_w.requires_grad)
        if saved_b is not None:
            m_mod.bias = nn.Parameter(saved_b.data.to(dev), requires_grad=saved_b.requires_grad)

    from dataclasses import replace as dc_replace

    prep_ctx = PrepareContext(spec=rt.plan.spec, prepared_state=p_state, _runtime=rt)
    teardown_err: Exception | None = None
    while rt._prepared_order:
        comp_idx = rt._prepared_order.pop()
        try:
            rt._compressors[comp_idx].on_teardown(dc_replace(prep_ctx, compressor_idx=comp_idx))
        except Exception as exc:
            if teardown_err is None:
                teardown_err = exc
    rt._loaded_aux_models.clear()
    rt._aux_model_specs.clear()
    if rt._decode_graph_runner is not None and hasattr(rt._decode_graph_runner, "reset"):
        rt._decode_graph_runner.reset()
        rt._decode_graph_runner = None
    return teardown_err


__all__ = [
    "run_staged_prepare",
    "run_staged_teardown",
    "summarize_weight_accounting",
    "validate_replace_and_quant_conflicts",
]
