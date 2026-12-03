# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Re-entrant `auxiliary_scope`, `teacher_scope`, `output_scope`, `run_layers`, and `Readout` helpers.

Layer L4 (`omnispeed._runtime.scopes`): internal companion to `omnispeed.runtime`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Literal, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed._runtime.plan import bind
from omnispeed.backbones.spec import build_causal_mask
from omnispeed.core._alignment import (
    OutputAlignment,
    gather_origin_columns,
    normalize_logits_to_keep_cold,
    project_origin_tensor_to_layout,
)
from omnispeed.core.types import (
    BackendCapabilityError,
    ConfigValidationError,
    LLM_ROPE_COS_SIN,
    PatchConflictError,
    PlanConflictError,
    ReadoutSpec,
)
from omnispeed.recipe import dump_recipe


def _snapshot_rope_owners(unwrapped: nn.Module) -> list[tuple[Any, Any]]:
    owners: list[tuple[Any, Any]] = []
    seen: set[int] = set()
    for cand in (unwrapped, getattr(unwrapped, "model", None), getattr(unwrapped, "thinker", None)):
        if cand is not None and id(cand) not in seen and hasattr(cand, "rope_deltas"):
            seen.add(id(cand))
            val = getattr(cand, "rope_deltas", None)
            owners.append((cand, val.clone() if isinstance(val, torch.Tensor) else val))
    return owners


def _restore_rope_owners(snaps: list[tuple[Any, Any]]) -> None:
    for owner, saved in snaps:
        setattr(owner, "rope_deltas", saved)


_SCOPE_RESET: tuple[tuple[str, Any, str], ...] = (
    ("_active_req", None, "assign"),
    ("_trace_suspended", True, "assign"),
    ("_explicit_phase", None, "assign"),
    ("_gen_prev_phase", None, "assign"),
    ("_in_generation", False, "assign"),
    ("_gen_step_idx", 0, "assign"),
    ("_in_streaming_session", False, "assign"),
    ("_streaming_cache", None, "assign"),
    ("_last_aux_losses", None, "copy_list"),
    ("_trainable_outputs", None, "copy_dict"),
    ("_last_layout_graph", None, "preserve"),
    ("_last_output_sliced", False, "assign"),
    ("_next_sample_key", None, "assign"),
)


@contextmanager
def auxiliary_scope_impl(rt: Any, *, hooks: Literal["suspend", "read_only"] = "suspend") -> Iterator[None]:
    """Re-entrant scope isolating nested auxiliary forward passes from outer generation/request state."""
    if hooks not in ("suspend", "read_only"):
        raise ConfigValidationError(f"auxiliary_scope hooks must be 'suspend' or 'read_only', got {hooks!r}.")
    saved: list[tuple[str, Any]] = []
    for attr_name, reset_val, mode in _SCOPE_RESET:
        cur_val = getattr(rt, attr_name)
        if mode == "copy_list":
            saved.append((attr_name, list(cur_val)))
        elif mode == "copy_dict":
            saved.append((attr_name, dict(cur_val)))
        else:
            saved.append((attr_name, cur_val))
        if mode == "assign":
            setattr(rt, attr_name, reset_val)

    prev_stream_cache = next(val for name, val in saved if name == "_streaming_cache")
    prev_stream_cache_req = prev_stream_cache.request_state if prev_stream_cache is not None else None
    prev_out_stack = list(rt._output_scope_stack)
    prev_scratch = dict(rt._prepared_state.backbone_scratch)
    rope_snaps = _snapshot_rope_owners(rt._unwrapped)

    if prev_stream_cache is not None:
        prev_stream_cache.request_state = None
    rt._output_scope_stack.clear()
    if hooks == "suspend":
        rt._hooks_suspended_depth += 1
    else:
        rt._aux_read_only_depth += 1
    try:
        yield
    finally:
        if hooks == "suspend":
            rt._hooks_suspended_depth -= 1
        else:
            rt._aux_read_only_depth -= 1
        for attr_name, prev_val in saved:
            setattr(rt, attr_name, prev_val)
        if prev_stream_cache is not None:
            prev_stream_cache.request_state = prev_stream_cache_req
        rt._output_scope_stack.clear()
        rt._output_scope_stack.extend(prev_out_stack)
        rt._prepared_state.backbone_scratch.clear()
        rt._prepared_state.backbone_scratch.update(prev_scratch)
        _restore_rope_owners(rope_snaps)


def can_use_teacher_scope_impl(rt: Any) -> bool:
    """Return `True` iff `rt.teacher_scope()` can restore 100% dense GPU weights in-place."""
    p_state = rt._prepared_state
    if not p_state.has_weight_inequivalent_mutations():
        return True
    if rt._stage40_offloaded or "1x_replaced" in p_state.residency.values():
        return False
    orig_mp_mods = p_state.artifacts.get("_stage40_orig_mp_mod", {})
    for k in p_state.artifacts:
        if isinstance(k, tuple) and len(k) == 2 and k[0] == "_canon_w4":
            p_key = k[1]
            mp = p_state.projections.get(p_key)
            raw_m = orig_mp_mods.get(p_key) if p_key in orig_mp_mods else getattr(mp, "raw_module", None)
            w = getattr(raw_m, "weight", None)
            if not isinstance(w, torch.Tensor) or w.numel() == 0 or w.device.type == "cpu":
                return False
    return True


@contextmanager
def teacher_scope_impl(rt: Any) -> Iterator[None]:
    """Run exact dense teacher forward on the SAME model (`2x_resident` LowRankFFN swapped back, `MWOP` full-channel)."""
    p_state = rt._prepared_state
    if not can_use_teacher_scope_impl(rt):
        raise PatchConflictError(
            "Runtime.teacher_scope() requires original dense weights on GPU (`orig_weight_policy='keep_gpu'`, "
            "and no offloaded/dropped dense weights)."
        )

    swapped_ops: list[tuple[nn.Module, str, nn.Module]] = []
    for op_reg in p_state.operators.values():
        cur_sub = getattr(op_reg.owner, op_reg.attr_name, None)
        if op_reg.is_full_replace and cur_sub is op_reg.op_module and op_reg.orig_module is not None:
            setattr(op_reg.owner, op_reg.attr_name, op_reg.orig_module)
            swapped_ops.append((op_reg.owner, op_reg.attr_name, op_reg.op_module))

    rt._teacher_depth += 1
    try:
        with auxiliary_scope_impl(rt, hooks="suspend"):
            yield
    finally:
        rt._teacher_depth -= 1
        for owner, attr_name, op_mod in reversed(swapped_ops):
            setattr(owner, attr_name, op_mod)


@contextmanager
def output_scope_impl(
    rt: Any,
    labels: torch.Tensor | None = None,
    *,
    logits_to_keep: int | torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    require_intact: bool = True,
) -> Iterator[None]:
    """Protect target positions and enable origin-coordinate `gather_origin_columns` when `labels=None`."""
    frame = {
        "labels": labels,
        "logits_to_keep": logits_to_keep,
        "positions": positions,
        "require_intact": bool(require_intact),
    }
    rt._output_scope_stack.append(frame)
    try:
        yield
    finally:
        rt._output_scope_stack.pop()


def run_speculative_layers_impl(
    rt: Any,
    site_ctx: Any,
    hidden: torch.Tensor,
    *,
    layer_indices: Sequence[int] | None = None,
    start_layer: int | None = None,
    end_layer: int | None = None,
    attention_mask: torch.Tensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Execute native decoder layers under `auxiliary_scope(hooks='suspend')` (`TwigVLM`)."""
    num_layers = rt.plan.spec.components["llm"].num_layers if "llm" in rt.plan.spec.components else 0
    if layer_indices is not None:
        seq_idx = [int(i) for i in layer_indices]
    elif start_layer is not None and end_layer is not None:
        if start_layer < 0 or end_layer < start_layer or end_layer > num_layers:
            raise ConfigValidationError(
                f"Invalid speculative layer range [{start_layer}, {end_layer}) for num_layers={num_layers}."
            )
        seq_idx = list(range(int(start_layer), int(end_layer)))
    else:
        raise ConfigValidationError("SiteContext.run_layers requires either `layer_indices` or `(start_layer, end_layer)`.")
    for idx_check in seq_idx:
        if idx_check < 0 or idx_check >= num_layers:
            raise ConfigValidationError(f"Speculative layer index {idx_check} out of range [0, {num_layers}).")
    if not seq_idx:
        return hidden

    req_state = site_ctx._request_state
    pos_emb = position_embeddings
    if pos_emb is None:
        sig_val = req_state.signals.get((site_ctx.call_key, site_ctx.site, LLM_ROPE_COS_SIN))
        rope_dim = rt.plan.spec.components["llm"].rope_seq_dim
        if (
            isinstance(sig_val, tuple)
            and len(sig_val) == 2
            and int(sig_val[0].shape[rope_dim]) == int(hidden.shape[1])
        ):
            pos_emb = (sig_val[0].to(hidden.device), sig_val[1].to(hidden.device))
        else:
            rot_mod = _resolve_llm_rotary_emb(rt._unwrapped)
            if rot_mod is None:
                raise BackendCapabilityError("Cannot auto-resolve rotary_emb for SiteContext.run_layers; pass position_embeddings.")
            mmap = site_ctx.modality_map
            bsz = int(hidden.shape[0])
            q_len = int(hidden.shape[1])
            pos_dims = rt.plan.spec.components["llm"].position_id_dims
            coords = (
                mmap.native_coords.to(hidden.device).view(3, bsz, q_len)
                if pos_dims == 3
                else mmap.native_coords[0].to(hidden.device).view(bsz, q_len)
            )
            pos_emb = rot_mod(hidden, coords)

    is_tiny = rt.plan.spec.model_type == "tiny_llm"
    eff_mask = attention_mask
    q_val_m: torch.Tensor | None = None
    q_len_m = int(hidden.shape[1]) if hidden.ndim == 3 else 0
    if eff_mask is None and not is_tiny and hidden.ndim == 3:
        bsz_m = int(hidden.shape[0])
        mmap_m = site_ctx.modality_map
        q_val_m = (
            mmap_m.valid_mask.to(hidden.device).view(bsz_m, q_len_m)
            if (mmap_m.has_padding and mmap_m.num_tokens == bsz_m * q_len_m)
            else None
        )
        attn_impl_m = str(getattr(getattr(rt._unwrapped, "config", None), "_attn_implementation", None) or "eager")
        eff_mask = build_causal_mask(
            past_key_values=None,
            layer_idx=seq_idx[0],
            q_len=q_len_m,
            batch_size=bsz_m,
            dtype=hidden.dtype,
            device=hidden.device,
            attn_impl=attn_impl_m,
            q_valid_mask=q_val_m,
        )
    cur_h = hidden
    with auxiliary_scope_impl(rt, hooks="suspend"):
        for l_idx in seq_idx:
            blk = rt.locate_site_module(f"llm.layer.{l_idx}.block", role="block")
            if is_tiny:
                out = blk(cur_h, position_embeddings=pos_emb, attention_mask=eff_mask, use_cache=False)
            else:
                is_rec_l = (
                    rt.plan.effective_state_for_layer(l_idx, site_ctx.phase) == "recurrent_conv_state"
                    if hasattr(rt.plan, "effective_state_for_layer")
                    else (getattr(blk, "self_attn", None) is None and getattr(blk, "linear_attn", None) is not None)
                )
                l_mask = (
                    attention_mask
                    if attention_mask is not None
                    else ((q_val_m if (q_val_m is not None and q_len_m > 1) else None) if is_rec_l else eff_mask)
                )
                out = blk(
                    cur_h,
                    attention_mask=l_mask,
                    position_ids=None,
                    past_key_values=None,
                    use_cache=False,
                    cache_position=None,
                    position_embeddings=pos_emb,
                )
            cur_h = out[0] if isinstance(out, tuple) else out
    return cur_h


def _resolve_llm_rotary_emb(unwrapped: nn.Module) -> Any:
    for cand in (
        getattr(unwrapped, "rotary_emb", None),
        getattr(getattr(unwrapped, "model", None), "rotary_emb", None),
        getattr(getattr(getattr(unwrapped, "model", None), "language_model", None), "rotary_emb", None),
        getattr(getattr(getattr(unwrapped, "thinker", None), "model", None), "rotary_emb", None),
    ):
        if cand is not None:
            return cand
    return None


def _select_readout_hidden(hidden: torch.Tensor, positions: torch.Tensor | None) -> torch.Tensor:
    if positions is None:
        return hidden
    pos = positions.to(device=hidden.device, dtype=torch.int64)
    if hidden.ndim == 2:
        return hidden.index_select(0, pos.reshape(-1))
    if pos.ndim == 1:
        return hidden.index_select(1, pos)
    return hidden.gather(1, pos.unsqueeze(-1).expand(hidden.shape[0], pos.shape[1], hidden.shape[2]))


def compute_readout_logprobs_impl(
    rt: Any,
    hidden: torch.Tensor,
    positions: torch.Tensor | None = None,
    *,
    token_ids: torch.Tensor | None = None,
    temperature: float = 1.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute normalized readout `log_softmax` using native backbone `ReadoutSpec` (pre-gathering `positions`)."""
    readout: ReadoutSpec = rt.get_backbone_readout()
    inv_t = 1.0 / max(1e-6, float(temperature))
    with auxiliary_scope_impl(rt, hooks="suspend"):
        h_sel = _select_readout_hidden(hidden, positions)
        normed = readout.norm(h_sel) if readout.norm is not None else h_sel
        flat_n = normed.reshape(-1, normed.shape[-1])
        chunks: list[torch.Tensor] = []
        for st in range(0, int(flat_n.shape[0]), max(1, chunk_size)):
            logits_c = readout.lm_head(flat_n[st : st + chunk_size]).to(torch.float32) * inv_t
            chunks.append(F.log_softmax(logits_c, dim=-1))
        out_flat = torch.cat(chunks, dim=0) if chunks else flat_n.new_empty((0, readout.vocab_size), dtype=torch.float32)
        vocab_lp = out_flat.view(*normed.shape[:-1], readout.vocab_size)
        if token_ids is None:
            return vocab_lp
        tid = token_ids.to(device=vocab_lp.device, dtype=torch.int64)
        if tid.ndim == vocab_lp.ndim - 1:
            return vocab_lp.gather(-1, tid.unsqueeze(-1)).squeeze(-1)
        return vocab_lp.gather(-1, tid)


def compute_readout_topk_impl(
    rt: Any,
    hidden: torch.Tensor,
    k: int = 10,
    positions: torch.Tensor | None = None,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-`k` readout `(logprobs, token_ids)` without materializing full `[B, L, V]` logits."""
    readout: ReadoutSpec = rt.get_backbone_readout()
    eff_k = min(max(1, int(k)), readout.vocab_size)
    with auxiliary_scope_impl(rt, hooks="suspend"):
        h_sel = _select_readout_hidden(hidden, positions)
        normed = readout.norm(h_sel) if readout.norm is not None else h_sel
        flat_n = normed.reshape(-1, normed.shape[-1])
        val_chunks: list[torch.Tensor] = []
        idx_chunks: list[torch.Tensor] = []
        for st in range(0, int(flat_n.shape[0]), max(1, chunk_size)):
            lp_c = F.log_softmax(readout.lm_head(flat_n[st : st + chunk_size]).to(torch.float32), dim=-1)
            tv, ti = torch.topk(lp_c, k=eff_k, dim=-1)
            val_chunks.append(tv)
            idx_chunks.append(ti)
        if not val_chunks:
            return (
                flat_n.new_empty((*normed.shape[:-1], eff_k), dtype=torch.float32),
                flat_n.new_empty((*normed.shape[:-1], eff_k), dtype=torch.int64),
            )
        return (
            torch.cat(val_chunks, dim=0).view(*normed.shape[:-1], eff_k),
            torch.cat(idx_chunks, dim=0).view(*normed.shape[:-1], eff_k),
        )


def resolve_aux_model_impl(rt: Any, name: str) -> Any:
    """Lazily load and cache declared `AuxModelSpec` in eval/frozen mode."""
    if name in rt._loaded_aux_models:
        return rt._loaded_aux_models[name]
    spec_a = rt._aux_model_specs.get(name)
    if spec_a is None:
        raise ConfigValidationError(
            f"AuxModelSpec {name!r} was not declared in Compressor.aux_models(); registered: {sorted(rt._aux_model_specs)}."
        )
    if spec_a.custom_loader is not None:
        obj = spec_a.custom_loader()
    else:
        import transformers  # check_public: allow-lazy-hf

        ref_p = next(rt._unwrapped.parameters(), None) if isinstance(getattr(rt, "_unwrapped", None), nn.Module) else None
        dt_map = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32}
        eff_dt = (ref_p.dtype if ref_p is not None else None) if spec_a.dtype == "auto" else dt_map.get(spec_a.dtype)
        load_kw: dict[str, Any] = {"trust_remote_code": spec_a.trust_remote_code, "low_cpu_mem_usage": True}
        if eff_dt is not None:
            load_kw["torch_dtype"] = eff_dt

        if spec_a.loader_kind == "auto_causal_lm":
            obj = transformers.AutoModelForCausalLM.from_pretrained(spec_a.model_id_or_path, **load_kw)
        elif spec_a.loader_kind == "auto_processor":
            obj = transformers.AutoProcessor.from_pretrained(
                spec_a.model_id_or_path, trust_remote_code=spec_a.trust_remote_code
            )
        else:
            obj = transformers.AutoModel.from_pretrained(spec_a.model_id_or_path, **load_kw)
    if isinstance(obj, nn.Module):
        ref_p2 = next(rt._unwrapped.parameters(), None) if isinstance(getattr(rt, "_unwrapped", None), nn.Module) else None
        target_dev = (ref_p2.device if ref_p2 is not None else None) if spec_a.device == "model" else torch.device(spec_a.device)
        if target_dev is not None and target_dev.type != "meta":
            obj = obj.to(target_dev)
        obj.eval()
        for p in obj.parameters():
            p.requires_grad_(False)
    rt._loaded_aux_models[name] = obj
    return obj


def align_to_output_impl(
    rt: Any,
    tensor: torch.Tensor,
    *,
    origin_positions: torch.Tensor | int | None = None,
    src_domain: str | None = None,
    dst_domain: str = "llm",
    require_intact: bool = True,
) -> OutputAlignment:
    """Gather `[B, K, ...]` origin columns from compact `[B, L_cur, ...]` layout."""
    lg = rt._active_req.layout_graph if rt._active_req is not None else rt._last_layout_graph
    if lg is None:
        raise ConfigValidationError("Runtime.align_to_output requires an active or completed forward pass.")
    eff_src = src_domain or ("input_ids" if ("input_ids", 0) in lg._maps else "llm")
    src_map = lg.get_map(eff_src, 0)
    bsz = int(tensor.shape[0])
    orig_len = src_map.seq_len if src_map.seq_len is not None else max(1, src_map.num_tokens // max(1, bsz))
    dev = tensor.device
    if origin_positions is None:
        pos_2d = torch.arange(orig_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)
        val_2d = src_map.valid_mask.to(dev).view(bsz, orig_len) if src_map.has_padding else None
    else:
        norm = normalize_logits_to_keep_cold(origin_positions, bsz=bsz, orig_seq_len=orig_len, device=dev)
        assert norm is not None
        pos_2d, val_2d = norm
    return gather_origin_columns(
        tensor, lg, src_domain=eff_src, dst_domain=dst_domain,
        origin_positions=pos_2d, request_valid_mask=val_2d,
        require_intact=require_intact, pending_checks=rt._pending_cuda_checks,
    )


def project_to_layout_impl(
    rt: Any,
    origin_tensor: torch.Tensor,
    *,
    src_domain: str | None = None,
    dst_domain: str = "llm",
    dst_version: int | None = None,
    pad_value: int | float = -100,
    reduce: Literal["intact_only", "weighted_mean", "sum", "first"] = "weighted_mean",
) -> torch.Tensor:
    """Project `[B, L0, ...]` origin tensor into compact `[B, L_cur, ...]` layout."""
    lg = rt._active_req.layout_graph if rt._active_req is not None else rt._last_layout_graph
    if lg is None:
        raise ConfigValidationError("Runtime.project_to_layout requires an active or completed forward pass.")
    eff_src = src_domain or ("input_ids" if ("input_ids", 0) in lg._maps else "llm")
    return project_origin_tensor_to_layout(
        origin_tensor, lg, src_domain=eff_src, dst_domain=dst_domain,
        dst_version=dst_version, pad_value=pad_value, reduce=reduce,
    )


def update_knobs_impl(rt: Any, updates: Mapping[Any, Any], *, compressor_idx: int | None = None) -> None:
    """Atomically update live compressor knobs without remounting (`bindings(spec)` topology invariant)."""
    if not updates:
        return
    per_comp: list[tuple[int, dict[str, Any]]] = []
    if compressor_idx is not None:
        if not (0 <= compressor_idx < len(rt._compressors)):
            raise ConfigValidationError(f"compressor_idx={compressor_idx} out of range [0, {len(rt._compressors)}).")
        per_comp.append((compressor_idx, dict(updates)))
    elif all(isinstance(k, int) for k in updates):
        for idx_k, sub_u in updates.items():
            if not (0 <= int(idx_k) < len(rt._compressors)) or not isinstance(sub_u, Mapping):
                raise ConfigValidationError(f"Invalid compressor index knob update {idx_k!r}: {sub_u!r}.")
            per_comp.append((int(idx_k), dict(sub_u)))
    elif all(isinstance(v, Mapping) for v in updates.values()) and any(
        k in {type(c).__name__ for c in rt._compressors} or k in {getattr(c, "name", "") for c in rt._compressors}
        for k in updates
    ):
        for name_k, sub_u in updates.items():
            matched = [
                i for i, c in enumerate(rt._compressors)
                if type(c).__name__ == name_k or getattr(c, "name", None) == name_k
            ]
            if not matched:
                raise ConfigValidationError(f"No mounted Compressor matches {name_k!r}.")
            for idx_m in matched:
                per_comp.append((idx_m, dict(sub_u)))
    elif len(rt._compressors) == 1:
        per_comp.append((0, dict(updates)))
    else:
        raise ConfigValidationError(
            "Ambiguous knob update across multiple mounted Compressors; pass compressor_idx=... or {idx_or_name: {...}}."
        )

    _STRUCTURAL_KNOB_KEYS = frozenset(
        {
            "rank",
            "rank_ratio",
            "factor_mode",
            "init_mode",
            "scheme",
            "bits",
            "group_size",
            "residual_length",
            "projections",
            "orig_weight_policy",
            "layers",
            "site",
            "prune_layer",
            "layer",
            "auto_snap_full_attn",
            "experts",
        }
    )
    for _, kw in per_comp:
        bad_struct = sorted(_STRUCTURAL_KNOB_KEYS.intersection(kw.keys()))
        if bad_struct:
            raise PlanConflictError(
                f"Runtime.update_knobs() cannot mutate prepare-time structural field(s) {bad_struct}; remount with omnispeed.apply()."
            )

    def _binding_sig(b: Any) -> tuple[Any, ...]:
        return (
            b.site, b.timing, b.phases, b.mode, b.rounds, b.autograd,
            b.signals, b.declared_effects, tuple(type(a) for a in b.static_actions),
        )

    spec = rt._plan.spec
    old_knobs = {idx_c: dict(rt._compressors[idx_c].knobs()) for idx_c, _ in per_comp}
    old_topo = [[_binding_sig(b) for b in c.bindings(spec)] for c in rt._compressors]
    try:
        for idx_c, kw in per_comp:
            rt._compressors[idx_c].set_knobs(**kw)
        new_topo = [[_binding_sig(b) for b in c.bindings(spec)] for c in rt._compressors]
        if new_topo != old_topo:
            raise PlanConflictError(
                "Runtime.update_knobs() cannot change bound sites, timings, phases, modes, signals, effects, or rounds; remount with omnispeed.apply()."
            )
        new_plan = bind(spec, rt._compressors, workload=rt._plan.workload)
    except Exception:
        for idx_c, saved_k in old_knobs.items():
            if saved_k:
                rt._compressors[idx_c].set_knobs(**saved_k)
        raise

    rt._plan = new_plan
    rt._knob_epoch += 1
    for k in list(rt._prepared_state.artifacts.keys()):
        if isinstance(k, tuple) and k and k[0] in ("_attn_grp", "_ffn_ch", "_ffn_ch_map", "_ffn_ch_permuted", "_gdn_sg_clusters"):
            rt._prepared_state.artifacts.pop(k, None)
    if rt._decode_graph_runner is not None:
        rt._decode_graph_runner.reset()
        rt._decode_graph_runner = None
        if rt._decode_graph:
            bmod = rt._ensure_backbone_mod()
            if hasattr(bmod, "install_decode_graph"):
                bmod.install_decode_graph(rt._unwrapped, rt._plan, rt)


def export_recipe_impl(rt: Any) -> list[dict[str, Any]]:
    """Export current mounted recipe reflecting any live RSI `update_knobs()` or learned gate hardening."""
    from omnispeed.recipe import _to_serializable

    dumped = [dict(item) for item in dump_recipe(rt._compressors)]
    for item, comp in zip(dumped, rt._compressors):
        cur_k = comp.knobs()
        if cur_k:
            ser_k = {k_n: _to_serializable(k_v) for k_n, k_v in cur_k.items()}
            for k_n, k_v in ser_k.items():
                item[k_n] = k_v
            params = dict(item.get("params") or {})
            params.update(ser_k)
            item["params"] = params
    return dumped


@contextmanager
def streaming_session_impl(rt: Any, *, cache: Any | None = None, max_cache_len: int | None = None) -> Iterator[Any]:
    """Multi-chunk streaming session preserving `compressor_states`, accumulating stats, and advancing global chunk/media IDs."""
    if cache is None:
        eff_max = max_cache_len if max_cache_len is not None else rt.max_cache_len
        if rt.cache_mode == "static" and eff_max is None:
            raise ConfigValidationError(
                "streaming_session(cache=None) with cache_mode='static' requires explicit `max_cache_len` "
                "(or use `cache_mode='dynamic'` / pass a pre-sized `LayeredCache`)."
            )
        eff_cache = rt.create_cache(raw_q_len=0, max_cache_len=eff_max, hf_compatible=True)
    else:
        eff_cache = cache
    prev_in = getattr(rt, "_in_streaming_session", False)
    prev_cache = getattr(rt, "_streaming_cache", None)
    rt._in_streaming_session = True
    rt._streaming_cache = eff_cache
    exc_raised = False
    try:
        yield eff_cache
    except BaseException:
        exc_raised = True
        raise
    finally:
        rt._in_streaming_session = prev_in
        rt._streaming_cache = prev_cache
        if not prev_in and eff_cache is not None:
            try:
                rt._stats["logical_clock"] = eff_cache.logical_clock
                rt._stats["layer_kv_lengths"] = eff_cache.layer_lengths_snapshot()
                rt._stats["stream_chunks_processed"] = int(getattr(eff_cache, "_stream_chunk_idx", 0))
                if not exc_raised and eff_cache.request_state is not None and not eff_cache.corrupted:
                    rt._finalize_request_hooks(eff_cache.request_state)
                    if rt._pending_cuda_checks:
                        rt.flush_pending_cuda_checks()
            finally:
                if (
                    getattr(rt, "_trace_recorder", None) is not None
                    and not getattr(rt, "_trace_in_scope", False)
                ):
                    rt._last_trace = rt._trace_recorder.finalize(eff_cache.request_state)
                    rt._trace_recorder = None
                eff_cache.request_state = None


__all__ = [
    "align_to_output_impl",
    "auxiliary_scope_impl",
    "compute_readout_logprobs_impl",
    "compute_readout_topk_impl",
    "export_recipe_impl",
    "output_scope_impl",
    "project_to_layout_impl",
    "resolve_aux_model_impl",
    "run_speculative_layers_impl",
    "streaming_session_impl",
    "teacher_scope_impl",
    "update_knobs_impl",
]
