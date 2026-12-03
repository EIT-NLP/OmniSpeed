# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Single-GPU zero-OOM sequential layer-by-layer calibration (`omnispeed.calibrate`).

Layer L4 (`omnispeed._runtime.calibrate`): companion to `omnispeed.runtime`.
Workflow:
1. Runs frontend (`ViT -> Projector` + any upstream `Bifocal / ToMe` compressors) under `source_phase='prefill'`
   and intercepts `llm.layer.0` entry, offloading bounded post-frontend compressed activations & RoPE embeddings
   to CPU memory (pinned when CUDA is active).
2. Streams through `llm.layer.0 .. L-1` one layer at a time:
   - Pass 1: accumulates exact valid-token RMS for `attn_in`, `ffn_in`, and `down_in = SiLU(gate) * up`.
   - Transforms current layer (`LowRankFFN` `act_svd` / `AWQ-lite` / `W4G128` + any mid-layer `TokenPrune`).
   - Pass 2: advances the CPU activation frontier to `l_idx + 1` through the transformed layer (propagating
     low-rank / quantization error and recomputing RoPE on mid-layer `TokenPrune`), then frees temporary layer state.
3. Mounts and returns the calibrated `Runtime` via `omnispeed.apply()`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import inspect
import itertools
from os import PathLike
from typing import Any, Iterable, Literal, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones import get_model_spec, load_backbone_module, unwrap_model
from omnispeed.backbones.spec import build_causal_mask, parse_padded_attention_mask
from omnispeed.compressors.ops_quant import W4G128LinearBackend
from omnispeed.core._prepare import PrepareContext
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import ModalityMap
from omnispeed.core.quant_format import quantize_symmetric_int4_g128
from omnispeed.core.types import ConfigValidationError, PatchSpec
from omnispeed.recipe import parse_recipe


class _Layer0Captured(Exception):
    """Internal control-flow signal aborting forward right after capturing `llm.layer.0` entry."""


def _accepts_kwarg(fn: Any, kw_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kw_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _to_cpu_pinned(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        det = val.detach()
        if det.device.type == "cpu":
            return det.clone()
        out = det.to("cpu")  # check_public: allow-cold-sync
        return out.pin_memory() if torch.cuda.is_available() else out
    if isinstance(val, tuple):
        return tuple(_to_cpu_pinned(v) for v in val)
    if isinstance(val, list):
        return [_to_cpu_pinned(v) for v in val]
    if isinstance(val, ModalityMap):
        return val.to_device(torch.device("cpu"))
    return val


def _to_dev_nested(val: Any, dev: torch.device) -> Any:
    if isinstance(val, torch.Tensor):
        return val.to(device=dev, non_blocking=True)
    if isinstance(val, tuple):
        return tuple(_to_dev_nested(v, dev) for v in val)
    if isinstance(val, list):
        return [_to_dev_nested(v, dev) for v in val]
    if isinstance(val, ModalityMap):
        return val.to_device(dev)
    return val


def _resolve_calibration_target(unwrapped: nn.Module) -> nn.Module:
    cfg = getattr(unwrapped, "config", None)
    mt = getattr(cfg, "model_type", None)
    if isinstance(mt, str) and mt:
        raw_archs = getattr(cfg, "architectures", None)
        archs = tuple(str(a) for a in raw_archs if a) if isinstance(raw_archs, (list, tuple)) else ()
        mod = load_backbone_module(mt, archs + (type(unwrapped).__name__,))
        fn = getattr(mod, "unwrap_calibration_target", None)
        if callable(fn):
            return fn(unwrapped)
    return unwrapped


def _get_llm_layers_and_rotary(target: nn.Module) -> tuple[nn.ModuleList, Any]:
    if hasattr(target, "layers"):
        return target.layers, getattr(target, "rotary_emb", None)
    if hasattr(target, "model") and hasattr(target.model, "language_model"):
        lm = target.model.language_model
        return lm.layers, getattr(lm, "rotary_emb", None)
    if hasattr(target, "model") and hasattr(target.model, "layers"):
        return target.model.layers, getattr(target.model, "rotary_emb", None)
    raise ConfigValidationError(f"Cannot locate LLM decoder layers on {type(target).__name__} for calibration.")


def _matches_proj(sel_p: tuple[str, ...], l_idx: int, short_name: str, group: str) -> bool:
    return (
        "all" in sel_p
        or short_name in sel_p
        or f"{group}.{short_name}" in sel_p
        or f"llm.layer.{l_idx}.{group}.{short_name}" in sel_p
    )


def _infer_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        if p.numel() > 0:
            return p.device
    return torch.device("cpu")


@torch.inference_mode(False)
@torch.no_grad()
def calibrate(
    model: nn.Module,
    recipe: str | PathLike[str] | Compressor | Mapping[str, Any] | Sequence[Compressor | Mapping[str, Any]] | None,
    calibration_inputs: Iterable[Mapping[str, Any] | torch.Tensor],
    *,
    max_samples: int = 32,
    workload: Literal["infer", "train"] = "infer",
    cache_mode: Literal["dynamic", "static"] = "dynamic",
    max_cache_len: int | None = None,
    decode_graph: bool | Literal["auto"] = False,
    fuse_projections: bool = False,
    llm_layout: Literal["padded_3d", "packed_1d"] = "padded_3d",
    debug_checks: bool = False,
    prefer_ref: bool = False,
) -> Any:
    """Run 1-GPU streaming layer-by-layer calibration and return the mounted `Runtime`."""
    from omnispeed.compressors.quant.weight_quant import WeightQuantCompressor, _search_awq_col_scale
    from omnispeed.compressors.replace.low_rank_ffn import LowRankFFNReplace, LowRankSwiGLUBranch
    from omnispeed.runtime import apply

    if max_samples <= 0:
        raise ConfigValidationError(f"max_samples must be >= 1, got {max_samples}.")
    buffered_inputs = list(itertools.islice(calibration_inputs, max_samples))
    if not buffered_inputs:
        raise ConfigValidationError("calibration_inputs yielded 0 valid samples.")

    unwrapped = unwrap_model(model)
    spec = get_model_spec(unwrapped)
    compressors = parse_recipe(recipe)
    if not compressors:
        return apply(
            model, compressors, workload=workload, cache_mode=cache_mode, max_cache_len=max_cache_len,
            decode_graph=decode_graph, fuse_projections=fuse_projections, llm_layout=llm_layout,
            debug_checks=debug_checks, prefer_ref=prefer_ref,
        )

    dev = _infer_model_device(unwrapped)
    lr_comps = [c for c in compressors if isinstance(c, LowRankFFNReplace)]
    wq_comps = [c for c in compressors if isinstance(c, WeightQuantCompressor)]
    phase_a_comps = [
        c
        for c in compressors
        if getattr(c, "prepare_stage", 50) > 30 and not isinstance(c, (LowRankFFNReplace, WeightQuantCompressor))
    ]
    needs_stage_a = any(
        (
            type(c).on_calibrate_start is not Compressor.on_calibrate_start
            or type(c).on_calibrate_end is not Compressor.on_calibrate_end
            or any("calibrate" in b.phases for b in c.bindings(spec))
        )
        for c in phase_a_comps
    )

    saved_training: list[tuple[nn.Module, bool]] = [(m, m.training) for m in model.modules()]
    model.eval()
    cal_artifacts: dict[Any, Any] = {}
    calibrated_count = 0
    rotary_emb: Any = None

    try:
        # Stage A: Run real Runtime in `phase_scope("calibrate")` for non-weight-mutating compressors
        # (including frontend pruners and score-calibrated pruners like FitPrunePruner).
        if needs_stage_a:
            cal_rt = apply(model, phase_a_comps, workload="infer", debug_checks=debug_checks, prefer_ref=prefer_ref)
            try:
                for idx_c, comp in enumerate(phase_a_comps):
                    p_ctx = PrepareContext(
                        spec=cal_rt.plan.spec,
                        prepared_state=cal_rt._prepared_state,
                        compressor_idx=idx_c,
                        _runtime=cal_rt,
                    )
                    comp.on_calibrate_start(p_ctx)
                with cal_rt.phase_scope("calibrate"):
                    for raw_item in buffered_inputs:
                        if isinstance(raw_item, torch.Tensor):
                            model(raw_item.to(dev), use_cache=False)
                        elif isinstance(raw_item, Mapping):
                            batch_dev = {
                                k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                                for k, v in raw_item.items()
                                if k != "labels"
                            }
                            batch_dev["use_cache"] = False
                            model(**batch_dev)
                        else:
                            raise ConfigValidationError(
                                f"Unsupported calibration sample type {type(raw_item).__name__}."
                            )
                for idx_c, comp in enumerate(phase_a_comps):
                    p_ctx = PrepareContext(
                        spec=cal_rt.plan.spec,
                        prepared_state=cal_rt._prepared_state,
                        compressor_idx=idx_c,
                        _runtime=cal_rt,
                    )
                    comp.on_calibrate_end(p_ctx)
                calibrated_count = len(buffered_inputs)
            finally:
                cal_rt.remove()

        # Stage B: Streaming layer-by-layer RMS & error-propagated calibration ONLY when weight-mutating
        # LowRankFFN / WeightQuant compressors are present.
        if lr_comps or wq_comps:
            cal_target = _resolve_calibration_target(unwrapped)
            layers, rotary_emb = _get_llm_layers_and_rotary(cal_target)
            num_layers = len(layers)
            cfg_t = getattr(cal_target.config, "text_config", cal_target.config)
            attn_impl = str(getattr(cfg_t, "_attn_implementation", None) or "eager")
            frontier: list[dict[str, Any]] = []

            # 1. Capture post-frontend (`ViT / Audio -> Projector`) compressed Layer-0 frontier on CPU:
            frontend_comps = [
                c
                for c in compressors
                if any(
                    spec.sites[s].component != "llm"
                    for b in c.bindings(spec)
                    for s in spec.expand_sites(b.site)
                )
            ]

            class _CalibAnchorProbe(Compressor):
                def bindings(self, sp: Any) -> Sequence[SiteBinding]:
                    del sp
                    return (SiteBinding(site="llm.layer.0.block", timing="pre", mode="read_only", phases=("prefill",)),)

            need_front_mount = bool(frontend_comps) or bool(spec.side_paths) or len(spec.components) > 1
            front_rt = (
                apply(model, frontend_comps if frontend_comps else [_CalibAnchorProbe()], workload="infer")
                if need_front_mount and "llm.layer.0.block" in spec.sites
                else (apply(model, frontend_comps, workload="infer") if frontend_comps else None)
            )
            cal_entry_model = model if front_rt is not None else (cal_target if cal_target is not unwrapped else model)
            layer0 = layers[0]
            had_l0_in_dict = "forward" in layer0.__dict__
            prev_l0_dict_val = layer0.__dict__.get("forward")
            captured_box: dict[str, Any] = {}

            def _catch_l0(*args: Any, **kwargs: Any) -> Any:
                h0 = args[0] if args else kwargs["hidden_states"]
                req = kwargs.get("_omni_req") or (front_rt.active_request if front_rt is not None else None)
                ds_streams: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                if req is not None:
                    for (dom_k, nm_k), st_v in req.coindexed_streams.items():
                        if dom_k == "llm" and not st_v.consumed and st_v.slot_positions is not None:
                            ds_streams[nm_k] = (_to_cpu_pinned(st_v.slot_positions), _to_cpu_pinned(st_v.materialize()))
                if req is not None and "llm" in req.layout_graph._latest_version:
                    mmap = req.current_map("llm")
                else:
                    bsz, s_len, _ = h0.shape
                    raw_m2d = captured_box.get("raw_attn_mask_2d")
                    if isinstance(raw_m2d, torch.Tensor) and raw_m2d.ndim == 2 and tuple(raw_m2d.shape) == (bsz, s_len):
                        q_val_2d, pad_side, sc_tup, has_pad = parse_padded_attention_mask(
                            raw_m2d, batch_size=bsz, raw_q_len=s_len, device=h0.device, phase="prefill"
                        )
                        mmap = (
                            ModalityMap.for_text_only(
                                domain="llm",
                                version=0,
                                batch_size=bsz,
                                seq_len=s_len,
                                device=h0.device,
                                valid_mask=q_val_2d,
                                pad_side=pad_side,
                                host_sample_valid_counts=sc_tup,
                            )
                            if (has_pad and q_val_2d is not None)
                            else ModalityMap.for_text_only(domain="llm", version=0, batch_size=bsz, seq_len=s_len, device=h0.device)
                        )
                    else:
                        mmap = ModalityMap.for_text_only(domain="llm", version=0, batch_size=bsz, seq_len=s_len, device=h0.device)
                captured_box["record"] = {
                    "hidden": _to_cpu_pinned(h0),
                    "position_embeddings": _to_cpu_pinned(kwargs.get("position_embeddings")),
                    "attention_mask": _to_cpu_pinned(kwargs.get("attention_mask")),
                    "position_ids": _to_cpu_pinned(kwargs.get("position_ids")),
                    "mmap": _to_cpu_pinned(mmap),
                    "deepstack": ds_streams,
                }
                raise _Layer0Captured()

            try:
                layer0.__dict__["forward"] = _catch_l0
                for raw_item in buffered_inputs:
                    captured_box.clear()
                    try:
                        if front_rt is not None:
                            front_rt.begin_prefill()
                        if isinstance(raw_item, torch.Tensor):
                            cal_entry_model(raw_item.to(dev), use_cache=False)
                        elif isinstance(raw_item, Mapping):
                            captured_box["raw_attn_mask_2d"] = raw_item.get("attention_mask")
                            batch_dev = {
                                k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                                for k, v in raw_item.items()
                                if k != "labels"
                            }
                            batch_dev["use_cache"] = False
                            cal_entry_model(**batch_dev)
                        else:
                            raise ConfigValidationError(f"Unsupported calibration sample type {type(raw_item).__name__}.")
                    except _Layer0Captured:
                        if "record" in captured_box:
                            frontier.append(captured_box["record"])
            finally:
                if had_l0_in_dict:
                    layer0.__dict__["forward"] = prev_l0_dict_val
                else:
                    layer0.__dict__.pop("forward", None)
                if front_rt is not None:
                    front_rt.remove()

            if not frontier:
                raise ConfigValidationError("calibration_inputs yielded 0 valid samples.")
            calibrated_count = len(frontier)

            def _resolve_cal_mask(
                attn_m: Any, mmap: ModalityMap, l_i: int, bsz: int, s_len: int, dt: torch.dtype, is_recurrent: bool = False
            ) -> Any:
                if is_recurrent:
                    return mmap.valid_mask.view(bsz, s_len).to(device=dev) if mmap.has_padding else None
                if attn_m is not None or not mmap.has_padding:
                    return attn_m
                v2 = mmap.valid_mask.view(bsz, s_len).to(device=dev)
                if attn_impl == "flash_attention_2":
                    return v2
                return build_causal_mask(
                    past_key_values=None, layer_idx=l_i, q_len=s_len, batch_size=bsz, dtype=dt, device=dev,
                    attn_impl="eager", q_valid_mask=v2,
                )

            # 2. Sequential 2-pass layer-by-layer calibration & error propagation:
            for l_idx in range(num_layers):
                dec = layers[l_idx]
                a_site = f"llm.layer.{l_idx}.attn"
                f_site = f"llm.layer.{l_idx}.ffn"
                gate_p = getattr(dec.mlp, "gate_proj", None)
                up_p = getattr(dec.mlp, "up_proj", getattr(dec.mlp, "fc1", getattr(dec.mlp, "linear_fc1", None)))
                down_p = getattr(dec.mlp, "down_proj", getattr(dec.mlp, "fc2", getattr(dec.mlp, "linear_fc2", None)))
                d_model = int(up_p.in_features) if up_p is not None else int(getattr(dec.input_layernorm, "weight").shape[0])
                inter_sz = int(up_p.out_features) if up_p is not None else 0
                act_fn = getattr(dec.mlp, "act_fn", F.silu)
                sa_mod = getattr(dec, "self_attn", None)
                la_mod = getattr(dec, "linear_attn", None)
                is_rec = sa_mod is None and la_mod is not None
                sa_takes_pos = _accepts_kwarg(sa_mod.forward, "position_ids") if sa_mod is not None else False
                dec_takes_pos = _accepts_kwarg(dec.forward, "position_ids")

                sum_sq_attn = torch.zeros(d_model, dtype=torch.float64, device=dev)
                sum_sq_ffn = torch.zeros(d_model, dtype=torch.float64, device=dev)
                sum_sq_down = torch.zeros(inter_sz, dtype=torch.float64, device=dev) if up_p is not None else None
                total_valid_toks = 0

                # Pass 1: Read-only exact activation RMS collection on layer `l_idx`:
                for sample in frontier:
                    h = sample["hidden"].to(device=dev, non_blocking=True)
                    pos_emb = _to_dev_nested(sample["position_embeddings"], dev)
                    mmap = sample["mmap"].to_device(dev)
                    bsz, s_len, _ = h.shape
                    attn_mask = _resolve_cal_mask(
                        _to_dev_nested(sample["attention_mask"], dev), mmap, l_idx, bsz, s_len, h.dtype, is_recurrent=is_rec
                    )
                    pos_ids = _to_dev_nested(sample["position_ids"], dev)
                    v_w = mmap.valid_mask.view(bsz, s_len, 1).to(dtype=torch.float32)

                    h_ln1 = dec.input_layernorm(h)
                    sum_sq_attn.add_((h_ln1.to(torch.float32) * v_w).pow(2).sum(dim=(0, 1)).to(torch.float64))

                    if sa_mod is not None:
                        attn_kw: dict[str, Any] = {"position_embeddings": pos_emb, "attention_mask": attn_mask, "use_cache": False}
                        if pos_ids is not None and sa_takes_pos:
                            attn_kw["position_ids"] = pos_ids
                        attn_res = sa_mod(h_ln1, **attn_kw)
                    elif la_mod is not None:
                        attn_res = la_mod(h_ln1, attention_mask=attn_mask)
                    else:
                        raise ConfigValidationError(f"Decoder layer {l_idx} has neither self_attn nor linear_attn.")
                    h_mid = h + (attn_res[0] if isinstance(attn_res, tuple) else attn_res)

                    h_ln2 = dec.post_attention_layernorm(h_mid)
                    sum_sq_ffn.add_((h_ln2.to(torch.float32) * v_w).pow(2).sum(dim=(0, 1)).to(torch.float64))

                    if up_p is not None and sum_sq_down is not None:
                        mid_ffn = (act_fn(gate_p(h_ln2)) * up_p(h_ln2)) if gate_p is not None else act_fn(up_p(h_ln2))
                        sum_sq_down.add_((mid_ffn.to(torch.float32) * v_w).pow(2).sum(dim=(0, 1)).to(torch.float64))
                    total_valid_toks += max(1, mmap.host_valid_count)

                denom = float(max(1, total_valid_toks))
                rms_attn = (sum_sq_attn / denom).sqrt().to(torch.float32)
                rms_ffn = (sum_sq_ffn / denom).sqrt().to(torch.float32)
                rms_down = (sum_sq_down / denom).sqrt().to(torch.float32) if sum_sq_down is not None else None
                cal_artifacts[("_cal_rms", a_site, "attn_in")] = rms_attn.to("cpu")  # check_public: allow-cold-sync
                cal_artifacts[("_cal_rms", f_site, "ffn_in")] = rms_ffn.to("cpu")  # check_public: allow-cold-sync
                if rms_down is not None:
                    cal_artifacts[("_cal_rms", f_site, "down_in")] = rms_down.to("cpu")  # check_public: allow-cold-sync
                del sum_sq_attn, sum_sq_ffn, sum_sq_down

                if l_idx == num_layers - 1:
                    break

                # Pass 2: Advance frontier through transformed layer `l_idx` so `l_idx + 1` sees real quantized/low-rank outputs!
                temp_patches: list[tuple[Any, str, Any]] = []
                try:
                    tmp_br: LowRankSwiGLUBranch | None = None
                    active_lr = next(
                        (
                            c
                            for c in lr_comps
                            if f_site in c._resolve_sites(spec)
                            and c.token_scope == "all"
                            and ("prefill" in c.phases or (workload in ("train", "rl") and "train" in c.phases))
                        ),
                        None,
                    )
                    if active_lr is not None and gate_p is not None:
                        r_val = active_lr._resolve_rank(d_model, inter_sz)
                        tmp_br = LowRankSwiGLUBranch(
                            in_features=d_model, inter_size=inter_sz, rank=r_val, act_fn=act_fn,
                            factor_mode=active_lr.factor_mode,
                            gate_bias=(gate_p.bias is not None),
                            up_bias=(up_p.bias is not None),
                            down_bias=(down_p.bias is not None),
                            device=dev, dtype=gate_p.weight.dtype,
                        )
                        tmp_br.init_from_dense(
                            gate_p, up_p, down_p,
                            scale_ffn_in=(rms_ffn if active_lr.init_mode == "act_svd" else None),
                            scale_down_in=(rms_down if active_lr.init_mode == "act_svd" else None),
                        )
                        temp_patches.append((dec.mlp, "forward", dec.mlp.__dict__.get("forward")))
                        dec.mlp.__dict__["forward"] = tmp_br.forward

                    active_wq = next((c for c in wq_comps if l_idx in c._target_layer_indices(spec)), None)
                    if active_wq is not None:
                        sel_p = ("all",) if active_wq.projections == "all" else tuple(active_wq.projections)
                        is_awq = active_wq.scheme == "awq_lite"
                        cands: list[tuple[Any, torch.Tensor | None]] = []
                        if sa_mod is not None:
                            qkv_mods = [
                                getattr(sa_mod, n)
                                for n in ("q_proj", "k_proj", "v_proj")
                                if getattr(sa_mod, n, None) is not None and _matches_proj(sel_p, l_idx, n, "attn")
                            ]
                            qkv_sc = (
                                _search_awq_col_scale([m.weight for m in qkv_mods], rms_attn, group_size=active_wq.group_size)
                                if (is_awq and qkv_mods and d_model % active_wq.group_size == 0)
                                else None
                            )
                            cands.extend((m, qkv_sc) for m in qkv_mods)
                            if getattr(sa_mod, "o_proj", None) is not None and _matches_proj(sel_p, l_idx, "o_proj", "attn"):
                                cands.append((sa_mod.o_proj, None))
                        elif la_mod is not None:
                            la_in_mods = [
                                getattr(la_mod, n)
                                for n in ("in_proj_qkv", "in_proj_z", "in_proj_qkvz")
                                if getattr(la_mod, n, None) is not None and _matches_proj(sel_p, l_idx, n, "attn")
                            ]
                            la_sc = (
                                _search_awq_col_scale([m.weight for m in la_in_mods], rms_attn, group_size=active_wq.group_size)
                                if (is_awq and la_in_mods and d_model % active_wq.group_size == 0)
                                else None
                            )
                            cands.extend((m, la_sc) for m in la_in_mods)
                            if getattr(la_mod, "out_proj", None) is not None and _matches_proj(sel_p, l_idx, "out_proj", "attn"):
                                cands.append((la_mod.out_proj, None))

                        if tmp_br is None:
                            gu_mods = [
                                m_p
                                for (n, m_p) in (("gate_proj", gate_p), ("up_proj", up_p))
                                if m_p is not None and _matches_proj(sel_p, l_idx, n, "ffn")
                            ]
                            gu_sc = (
                                _search_awq_col_scale([m.weight for m in gu_mods], rms_ffn, group_size=active_wq.group_size)
                                if (is_awq and gu_mods and d_model % active_wq.group_size == 0)
                                else None
                            )
                            cands.extend((m, gu_sc) for m in gu_mods)
                            if down_p is not None and _matches_proj(sel_p, l_idx, "down_proj", "ffn"):
                                dn_sc = (
                                    _search_awq_col_scale([down_p.weight], rms_down, group_size=active_wq.group_size)
                                    if (is_awq and inter_sz % active_wq.group_size == 0)
                                    else None
                                )
                                cands.append((down_p, dn_sc))
                        else:
                            for sub_n, sub_m in tmp_br.named_modules():
                                if not isinstance(sub_m, nn.Linear):
                                    continue
                                if (
                                    ((sub_n.startswith("gate_") or sub_n == "u_gate") and _matches_proj(sel_p, l_idx, "gate_proj", "ffn"))
                                    or ((sub_n.startswith("up_") or sub_n == "u_up") and _matches_proj(sel_p, l_idx, "up_proj", "ffn"))
                                    or (sub_n in ("v_shared", "shared_in") and _matches_proj(sel_p, l_idx, "gate_proj", "ffn") and _matches_proj(sel_p, l_idx, "up_proj", "ffn"))
                                    or (sub_n.startswith("down_") and _matches_proj(sel_p, l_idx, "down_proj", "ffn"))
                                ):
                                    cands.append((sub_m, None))

                        for m_obj, sc_opt in cands:
                            if int(m_obj.weight.shape[1]) % active_wq.group_size != 0:
                                continue
                            c_w = quantize_symmetric_int4_g128(
                                m_obj.weight, getattr(m_obj, "bias", None), group_size=active_wq.group_size, col_scale=sc_opt
                            )
                            inv_s = (1.0 / sc_opt).to(dtype=m_obj.weight.dtype, device=dev) if sc_opt is not None else None
                            bk = W4G128LinearBackend(c_w, scheme=active_wq.scheme, input_scale_inv=inv_s, emulate_fp8=active_wq.emulate_fp8)
                            temp_patches.append((m_obj, "forward", m_obj.__dict__.get("forward")))
                            m_obj.__dict__["forward"] = bk

                    for sample in frontier:
                        h = sample["hidden"].to(device=dev, non_blocking=True)
                        pos_emb = _to_dev_nested(sample["position_embeddings"], dev)
                        mmap = sample["mmap"].to_device(dev)
                        bsz, s_len, _ = h.shape
                        attn_mask = _resolve_cal_mask(
                            _to_dev_nested(sample["attention_mask"], dev), mmap, l_idx, bsz, s_len, h.dtype, is_recurrent=is_rec
                        )
                        pos_ids = _to_dev_nested(sample["position_ids"], dev)
                        dec_kw: dict[str, Any] = {
                            "position_embeddings": pos_emb,
                            "attention_mask": attn_mask,
                            "use_cache": False,
                        }
                        if pos_ids is not None and dec_takes_pos:
                            dec_kw["position_ids"] = pos_ids
                        out_dec = dec(h, **dec_kw)
                        h_next = out_dec[0] if isinstance(out_dec, tuple) else out_dec
                        ds_map = sample.get("deepstack")
                        if ds_map:
                            from omnispeed.backbones._qwen_mm_common import inject_coindexed_slots

                            for pfx in ("deepstack_img", "deepstack_vid"):
                                ds_ent = ds_map.get(f"{pfx}_{l_idx}")
                                if ds_ent is not None:
                                    slots_cpu, ds_cpu = ds_ent
                                    h_next = inject_coindexed_slots(
                                        h_next, slots_cpu.to(dev), ds_cpu.to(device=dev, dtype=h_next.dtype)
                                    )
                        sample["hidden"] = _to_cpu_pinned(h_next)
                finally:
                    while temp_patches:
                        owner_m, attr_n, prev_fn = temp_patches.pop()
                        if prev_fn is None:
                            owner_m.__dict__.pop(attr_n, None)
                        else:
                            owner_m.__dict__[attr_n] = prev_fn
    finally:
        del rotary_emb
        for mod_m, was_t in saved_training:
            mod_m.train(was_t)

    rt = apply(
        model,
        compressors,
        workload=workload,
        cache_mode=cache_mode,
        max_cache_len=max_cache_len,
        decode_graph=decode_graph,
        fuse_projections=fuse_projections,
        llm_layout=llm_layout,
        debug_checks=debug_checks,
        prefer_ref=prefer_ref,
        _calibration_artifacts=cal_artifacts,
    )
    rt._stats["calibrated_samples"] = calibrated_count or len(buffered_inputs)
    return rt


__all__ = ["PatchSpec", "calibrate"]
