# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`ms-swift` & PyTorch `KD / Self-KD / DPO / GRPO / Compressor-RL` alignment helpers.

Layer L5 (`omnispeed.integrations.ms_swift_rl`): imported ONLY on explicit post-training / RL demand.
Enforces origin-coordinate `gather_origin_columns` alignment BEFORE `lm_head` across `B >= 1` right-padded
batches with unequal per-sample token compression, preventing silent tail-slice logprob shifts.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import inspect
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones import unwrap_model
from omnispeed.core._alignment import gather_origin_columns, normalize_logits_to_keep_cold
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError, UnsupportedGenerationModeError
from omnispeed.integrations.ms_swift import OmniSpeedTrainerCallback, patch_ms_swift_template
from omnispeed.runtime import Runtime, can_use_teacher_scope_impl


def selective_log_softmax(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Memory-efficient per-token `log_softmax` gathered at `target_ids` in `torch.float32`."""
    safe_ids = target_ids.clamp(min=0).to(dtype=torch.int64)
    if logits.dtype in (torch.float32, torch.float64):
        lp = F.log_softmax(logits, dim=-1)
        return lp.gather(-1, safe_ids.unsqueeze(-1)).squeeze(-1)
    rows: list[torch.Tensor] = []
    for row_logits, row_ids in zip(logits, safe_ids):
        lp_r = F.log_softmax(row_logits.to(torch.float32), dim=-1)
        rows.append(lp_r.gather(-1, row_ids.unsqueeze(-1)).squeeze(-1))
    return torch.stack(rows, dim=0)


def _entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    f_logits = logits.to(torch.float32)
    probs = F.softmax(f_logits, dim=-1)
    log_probs = F.log_softmax(f_logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1)


def _model_accepts_kwarg(model: nn.Module, key: str) -> bool:
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False
    return key in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def compute_compressed_per_token_logps(
    model: nn.Module,
    rt: Runtime,
    input_ids: torch.Tensor,
    logits_to_keep: int,
    *,
    temperature: float = 1.0,
    compute_entropy: bool = False,
    **model_kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute exact `[B, K]` completion log-probabilities under `B >= 1` unequal multimodal token pruning."""
    k = int(logits_to_keep)
    if k <= 0:
        raise ConfigValidationError(f"logits_to_keep must be > 0, got {k}.")
    orig_len = int(input_ids.shape[1])
    if k >= orig_len:
        raise ConfigValidationError(f"logits_to_keep={k} must be < input_ids length {orig_len}.")

    fwd_kwargs = {key: val for key, val in model_kwargs.items() if key not in ("labels", "logits_to_keep", "input_ids")}
    fwd_kwargs.setdefault("use_cache", False)
    keep_plus_one = k + 1

    with rt.output_scope(logits_to_keep=keep_plus_one, require_intact=True):
        if _model_accepts_kwarg(model, "logits_to_keep"):
            outputs = model(input_ids=input_ids, logits_to_keep=keep_plus_one, **fwd_kwargs)
        else:
            outputs = model(input_ids=input_ids, **fwd_kwargs)

    raw_logits = outputs.logits
    if getattr(rt, "_last_output_sliced", False) and int(raw_logits.shape[1]) == keep_plus_one:
        pred_logits = raw_logits[:, :-1, :]
    else:
        aligned = rt.align_to_output(raw_logits, origin_positions=keep_plus_one, require_intact=True)
        pred_logits = aligned.tensor[:, :-1, :]

    inv_t = 1.0 / max(1e-6, float(temperature))
    scaled_logits = pred_logits * inv_t if inv_t != 1.0 else pred_logits
    target_ids = input_ids[:, -k:]
    logps = selective_log_softmax(scaled_logits, target_ids)
    entropies = _entropy_from_logits(scaled_logits) if compute_entropy else None
    return logps, entropies


def _forward_supervised_logits(
    model: nn.Module,
    rt: Runtime,
    clean_kw: Mapping[str, Any],
    labels: torch.Tensor,
    need_cols_2d: torch.Tensor,
    pos_2d: torch.Tensor,
    k_max: int,
) -> tuple[Any, torch.Tensor]:
    with rt.output_scope(labels=labels, logits_to_keep=need_cols_2d, require_intact=True):
        out = (
            model(logits_to_keep=need_cols_2d, **clean_kw)
            if (k_max > 0 and _model_accepts_kwarg(model, "logits_to_keep"))
            else model(**clean_kw)
        )
        raw_l = out.logits
        if k_max == 0:
            pred_sup = raw_l[:, :0, :]
        elif getattr(rt, "_last_output_sliced", False) and int(raw_l.shape[1]) == k_max:
            pred_sup = raw_l
        else:
            pred_sup = rt.align_to_output(raw_l, origin_positions=pos_2d, require_intact=False).tensor
    return out, pred_sup


def _compute_dpo_logps_and_aux(
    model: nn.Module,
    rt: Runtime,
    batch: Mapping[str, Any],
    *,
    label_pad_token_id: int = -100,
    average_log_prob: bool = False,
    request_router_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if "labels" not in batch or batch["labels"] is None:
        raise ConfigValidationError("compute_compressed_dpo_logps requires `batch['labels']`.")
    labels: torch.Tensor = batch["labels"]
    bsz, orig_len = int(labels.shape[0]), int(labels.shape[1])
    dev = labels.device
    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != label_pad_token_id
    need_cols_2d = F.pad(loss_mask, (0, 1), value=False)
    norm_sup = normalize_logits_to_keep_cold(need_cols_2d, bsz=bsz, orig_seq_len=orig_len, device=dev)
    assert norm_sup is not None
    pos_2d, val_2d = norm_sup
    k_max = int(pos_2d.shape[1])

    fwd_kwargs = {k: v for k, v in batch.items() if k not in ("labels", "logits_to_keep")}
    fwd_kwargs.setdefault("use_cache", False)
    if request_router_logits and _model_accepts_kwarg(model, "output_router_logits"):
        fwd_kwargs["output_router_logits"] = True
    if k_max == 0:
        per_tok_zero = torch.zeros((bsz, max(0, orig_len - 1)), dtype=torch.float32, device=dev)
        return per_tok_zero.sum(dim=-1), per_tok_zero, loss_mask, None

    outputs, pred_sup = _forward_supervised_logits(model, rt, fwd_kwargs, labels, need_cols_2d, pos_2d, k_max)
    m_aux = getattr(outputs, "aux_loss", None)
    rt_aux = rt.aux_loss()
    eff_aux: torch.Tensor | None = m_aux if isinstance(m_aux, torch.Tensor) else None
    if rt_aux is not None:
        eff_aux = rt_aux if eff_aux is None else (eff_aux + rt_aux.to(eff_aux.device))

    per_tok_full = pred_sup.new_zeros((bsz, max(0, orig_len - 1)), dtype=torch.float32)
    safe_tgt_pos = pos_2d.clamp(0, max(0, orig_len - 2))
    sup_targets = shift_labels.gather(1, safe_tgt_pos)
    sup_lp = selective_log_softmax(pred_sup, sup_targets) * val_2d.to(torch.float32)
    per_tok_full.scatter_(1, safe_tgt_pos, torch.where(val_2d, sup_lp, per_tok_full.gather(1, safe_tgt_pos)))

    denom = loss_mask.sum(dim=-1).clamp(min=1).to(torch.float32)
    seq_logps = per_tok_full.sum(dim=-1) / denom if average_log_prob else per_tok_full.sum(dim=-1)
    return seq_logps, per_tok_full, loss_mask, eff_aux


def compute_compressed_dpo_logps(
    model: nn.Module,
    rt: Runtime,
    batch: Mapping[str, Any],
    *,
    label_pad_token_id: int = -100,
    average_log_prob: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(seq_logps, per_token_logps, loss_mask)` for `DPO / CPO / ORPO / SimPO` with `labels` popped."""
    seq_lp, per_tok, l_mask, _ = _compute_dpo_logps_and_aux(
        model, rt, batch, label_pad_token_id=label_pad_token_id, average_log_prob=average_log_prob
    )
    return seq_lp, per_tok, l_mask


def compute_self_kd_loss(
    model: nn.Module,
    rt: Runtime,
    inputs: Mapping[str, Any],
    *,
    temperature: float = 1.0,
    sft_weight: float = 0.0,
    kd_weight: float = 1.0,
) -> torch.Tensor:
    """Single-model zero-extra-VRAM Self-KD (`with rt.teacher_scope():` dense teacher -> compressed student KL)."""
    if "labels" not in inputs or inputs["labels"] is None:
        raise ConfigValidationError("compute_self_kd_loss requires `inputs['labels']` to identify supervised tokens.")
    labels: torch.Tensor = inputs["labels"]
    bsz, orig_len = int(labels.shape[0]), int(labels.shape[1])
    dev = labels.device
    shift_labels = labels[:, 1:]
    sup_mask = shift_labels != -100
    need_cols_2d = F.pad(sup_mask, (0, 1), value=False)
    norm_sup = normalize_logits_to_keep_cold(need_cols_2d, bsz=bsz, orig_seq_len=orig_len, device=dev)
    assert norm_sup is not None
    pos_2d, val_2d = norm_sup
    k_max = int(pos_2d.shape[1])

    student_kwargs = {k: v for k, v in inputs.items() if k != "logits_to_keep"}
    student_kwargs.setdefault("use_cache", False)
    if sft_weight > 0.0:
        s_out = model(**student_kwargs)
        s_raw = s_out.logits
        s_pred = (
            rt.align_to_output(s_raw, origin_positions=pos_2d, require_intact=False).tensor
            if k_max > 0
            else s_raw[:, :0, :]
        )
    else:
        no_lbl_kwargs = {k: v for k, v in student_kwargs.items() if k != "labels"}
        s_out, s_pred = _forward_supervised_logits(model, rt, no_lbl_kwargs, labels, need_cols_2d, pos_2d, k_max)
        s_raw = s_out.logits
    lg_student = rt._last_layout_graph

    teacher_kwargs = {k: v for k, v in inputs.items() if k not in ("labels", "logits_to_keep")}
    teacher_kwargs.setdefault("use_cache", False)
    with torch.no_grad(), rt.teacher_scope():
        if _model_accepts_kwarg(model, "dpo_forward"):
            t_res = model(**teacher_kwargs, labels=labels, dpo_forward=True)
            t_logits_all, exp_lbl = t_res[0], t_res[1]
            t_vocab = int(t_logits_all.shape[-1])
            if k_max == 0:
                t_pred = t_logits_all[:, :0, :]
            elif int(t_logits_all.shape[1]) == orig_len:
                t_pred = t_logits_all.gather(1, pos_2d[:, :, None].expand(bsz, k_max, t_vocab))
            else:
                exp_need = F.pad(exp_lbl[:, 1:] != -100, (0, 1), value=False)
                norm_exp = normalize_logits_to_keep_cold(
                    exp_need, bsz=bsz, orig_seq_len=int(t_logits_all.shape[1]), device=dev
                )
                assert norm_exp is not None
                exp_pos_2d, _ = norm_exp
                if int(exp_pos_2d.shape[1]) < k_max:
                    exp_pos_2d = F.pad(exp_pos_2d, (0, k_max - int(exp_pos_2d.shape[1])), value=0)
                elif int(exp_pos_2d.shape[1]) > k_max:
                    exp_pos_2d = exp_pos_2d[:, :k_max]
                t_pred = t_logits_all.gather(1, exp_pos_2d[:, :, None].expand(bsz, k_max, t_vocab))
        else:
            t_out = model(**teacher_kwargs)
            t_logits_all = t_out.logits
            t_vocab = int(t_logits_all.shape[-1])
            if k_max == 0:
                t_pred = t_logits_all[:, :0, :]
            elif int(t_logits_all.shape[1]) == orig_len:
                t_pred = t_logits_all.gather(1, pos_2d[:, :, None].expand(bsz, k_max, t_vocab))
            elif (
                lg_student is not None
                and ("input_ids", 0) in lg_student._maps
                and ("llm", 0) in lg_student._maps
                and lg_student.get_map("llm", 0).num_tokens == bsz * int(t_logits_all.shape[1])
            ):
                t_pred = gather_origin_columns(
                    t_logits_all,
                    lg_student,
                    src_domain="input_ids",
                    dst_domain="llm",
                    origin_positions=pos_2d,
                    require_intact=False,
                ).tensor
            else:
                raise ConfigValidationError(
                    f"Teacher sequence length {int(t_logits_all.shape[1])} != origin labels length {orig_len} without multimodal layout mapping."
                )

    if k_max > 0:
        inv_t = 1.0 / max(1e-6, float(temperature))
        s_logp = F.log_softmax(s_pred.to(torch.float32) * inv_t, dim=-1)
        t_prob = F.softmax(t_pred.to(torch.float32) * inv_t, dim=-1)
        token_kl = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * (float(temperature) ** 2)
        denom = val_2d.to(torch.float32).sum().clamp(min=1.0)
        kd_loss = (token_kl * val_2d.to(torch.float32)).sum() / denom
    else:
        kd_loss = s_raw.sum() * 0.0

    total = kd_weight * kd_loss
    if sft_weight > 0.0 and getattr(s_out, "loss", None) is not None:
        total = total + sft_weight * s_out.loss
    aux = rt.aux_loss()
    if aux is not None and sft_weight <= 0.0:
        total = total + aux
    return total


def compute_compressor_reinforce_loss(
    rt: Runtime,
    advantages: torch.Tensor,
    *,
    key: str | None = None,
) -> torch.Tensor:
    """Compute policy-gradient loss `-mean(advantage * log_prob)` from `ctx.record_trainable(...)` outputs."""
    t_outs = rt.trainable_outputs
    if not t_outs:
        raise ConfigValidationError("No `trainable_outputs` recorded via `ctx.record_trainable(key, tensor)` in last forward.")
    selected = [t_outs[key]] if key is not None else list(t_outs.values())
    adv = advantages.detach().to(dtype=torch.float32)
    total_terms: list[torch.Tensor] = []
    for lp in selected:
        lp_f = lp.to(torch.float32)
        if lp_f.ndim > 1 and int(lp_f.shape[0]) == int(adv.numel()):
            lp_sample = lp_f.reshape(int(adv.numel()), -1).sum(dim=-1)
            total_terms.append(-(adv.reshape(-1).to(lp_sample.device) * lp_sample).mean())
        elif lp_f.ndim == 1 and int(lp_f.shape[0]) == int(adv.numel()):
            total_terms.append(-(adv.reshape(-1).to(lp_f.device) * lp_f).mean())
        else:
            total_terms.append(-(adv.mean().to(lp_f.device) * lp_f.sum()))
    res = total_terms[0]
    for item in total_terms[1:]:
        res = res + item
    return res


def _aligned_full_logits_for_labels(
    model: nn.Module, rt: Runtime, fwd_inputs: Mapping[str, Any], labels: torch.Tensor
) -> tuple[Any, torch.Tensor]:
    """Run `model` under `output_scope` and scatter supervised predecessor logits back into `[B, orig_len, V]`."""
    bsz, orig_len = int(labels.shape[0]), int(labels.shape[1])
    dev = labels.device
    need_cols_2d = F.pad(labels[:, 1:] != -100, (0, 1), value=False)
    norm_sup = normalize_logits_to_keep_cold(need_cols_2d, bsz=bsz, orig_seq_len=orig_len, device=dev)
    assert norm_sup is not None
    pos_2d, val_2d = norm_sup
    k_max = int(pos_2d.shape[1])
    clean_kw = {k: v for k, v in fwd_inputs.items() if k != "logits_to_keep"}
    clean_kw.setdefault("use_cache", False)
    if "labels" in clean_kw:
        out = model(**clean_kw)
        raw_l = out.logits
        pred_sup = (
            rt.align_to_output(raw_l, origin_positions=pos_2d, require_intact=False).tensor
            if k_max > 0
            else raw_l[:, :0, :]
        )
    else:
        out, pred_sup = _forward_supervised_logits(model, rt, clean_kw, labels, need_cols_2d, pos_2d, k_max)
    vocab = int(pred_sup.shape[-1])
    full_logits = pred_sup.new_zeros((bsz, orig_len, vocab))
    if k_max > 0:
        safe_pos = pos_2d.clamp(0, max(0, orig_len - 1))[:, :, None].expand(bsz, k_max, vocab)
        cur_vals = full_logits.gather(1, safe_pos)
        full_logits.scatter_(1, safe_pos, torch.where(val_2d[:, :, None], pred_sup, cur_vals))
    return out, full_logits


def _teacher_full_logits_for_labels(t_mod: nn.Module, t_fwd: Mapping[str, Any], t_labels: torch.Tensor) -> torch.Tensor:
    """Run dense/auxiliary teacher and project expanded multimodal (`-200`) logits onto `[B, orig_t_len, V]`."""
    if not _model_accepts_kwarg(t_mod, "dpo_forward"):
        return t_mod(**t_fwd, use_cache=False).logits
    t_res = t_mod(**t_fwd, labels=t_labels, dpo_forward=True, use_cache=False)
    t_logits_all, exp_lbl = t_res[0], t_res[1]
    bsz, orig_len = int(t_labels.shape[0]), int(t_labels.shape[1])
    if int(t_logits_all.shape[1]) == orig_len:
        return t_logits_all
    dev = t_labels.device
    vocab = int(t_logits_all.shape[-1])
    orig_need = F.pad(t_labels[:, 1:] != -100, (0, 1), value=False)
    norm_orig = normalize_logits_to_keep_cold(orig_need, bsz=bsz, orig_seq_len=orig_len, device=dev)
    assert norm_orig is not None
    orig_pos_2d, orig_val_2d = norm_orig
    k_max = int(orig_pos_2d.shape[1])
    full_t = t_logits_all.new_zeros((bsz, orig_len, vocab))
    if k_max == 0:
        return full_t
    exp_need = F.pad(exp_lbl[:, 1:] != -100, (0, 1), value=False)
    norm_exp = normalize_logits_to_keep_cold(exp_need, bsz=bsz, orig_seq_len=int(t_logits_all.shape[1]), device=dev)
    assert norm_exp is not None
    exp_pos_2d, _ = norm_exp
    if int(exp_pos_2d.shape[1]) < k_max:
        exp_pos_2d = F.pad(exp_pos_2d, (0, k_max - int(exp_pos_2d.shape[1])), value=0)
    elif int(exp_pos_2d.shape[1]) > k_max:
        exp_pos_2d = exp_pos_2d[:, :k_max]
    t_pred = t_logits_all.gather(1, exp_pos_2d[:, :, None].expand(bsz, k_max, vocab))
    safe_pos = orig_pos_2d.clamp(0, max(0, orig_len - 1))[:, :, None].expand(bsz, k_max, vocab)
    full_t.scatter_(1, safe_pos, torch.where(orig_val_2d[:, :, None], t_pred, full_t.gather(1, safe_pos)))
    return full_t


def _can_use_teacher_scope(rt: Runtime) -> bool:
    return can_use_teacher_scope_impl(rt)


def attach_ms_swift_rl(trainer: Any, rt: Runtime) -> OmniSpeedTrainerCallback:
    """Attach `Runtime` origin-aligned logprob hooks and 4-beat callback onto an `ms-swift` RLHF/GRPO/DPO/GKD trainer."""
    if getattr(getattr(trainer, "template", None), "padding_free", False) or getattr(
        getattr(trainer, "template", None), "packing", False
    ):
        raise UnsupportedGenerationModeError("ms-swift padding_free / packing is incompatible with OmniSpeed RL.")
    if getattr(trainer, "template", None) is not None:
        patch_ms_swift_template(trainer.template)

    hooked_any = False
    if hasattr(trainer, "_get_logps_via_local_forward"):
        orig_local_fwd = trainer._get_logps_via_local_forward

        def _patched_grpo_local_fwd(
            model: nn.Module,
            model_inputs: dict[str, Any],
            logits_to_keep: int,
            input_ids: torch.Tensor,
            compute_entropy: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if unwrap_model(model) is not rt._unwrapped or rt.is_disabled:
                return orig_local_fwd(model, model_inputs, logits_to_keep, input_ids, compute_entropy=compute_entropy)
            extra_in = {
                k: v for k, v in model_inputs.items() if k not in ("input_ids", "logits_to_keep", "labels")
            }
            temp = float(getattr(trainer, "temperature", 1.0) or 1.0)
            return compute_compressed_per_token_logps(
                model,
                rt,
                input_ids=input_ids,
                logits_to_keep=logits_to_keep,
                temperature=temp,
                compute_entropy=compute_entropy,
                **extra_in,
            )

        trainer._get_logps_via_local_forward = _patched_grpo_local_fwd
        hooked_any = True

    if hasattr(trainer, "concatenated_forward"):
        orig_concat = trainer.concatenated_forward
        takes_is_ref = "is_ref_model" in inspect.signature(orig_concat).parameters

        def _patched_concat_fwd(model: nn.Module, batch: dict[str, Any], *c_args: Any, **c_kw: Any) -> Any:
            is_ref = bool(c_kw.get("is_ref_model", c_args[0] if c_args else False))
            if unwrap_model(model) is not rt._unwrapped or rt.is_disabled:
                return orig_concat(model, batch, *c_args, **c_kw)
            if is_ref and _can_use_teacher_scope(rt):
                with rt.teacher_scope():
                    return orig_concat(model, batch, *c_args, **c_kw)
            lbl_pad = int(getattr(trainer, "label_pad_token_id", -100))
            if takes_is_ref:
                want_aux = bool(getattr(trainer, "aux_loss_enabled", False)) and not is_ref
                _, origin_per_tok, loss_mask, dpo_aux = _compute_dpo_logps_and_aux(
                    model,
                    rt,
                    batch,
                    label_pad_token_id=lbl_pad,
                    average_log_prob=False,
                    request_router_logits=want_aux,
                )
                per_tok = origin_per_tok
                l_types = getattr(trainer, "loss_type", ("sigmoid",))
                l_types = l_types if isinstance(l_types, (list, tuple)) else [l_types]
                if "ipo" in l_types:
                    per_tok = per_tok / loss_mask.sum(dim=-1, keepdim=True).clamp(min=1)
                num_ex = int(batch["labels"].shape[0]) // 2
                ld_alpha = getattr(getattr(trainer, "args", None), "ld_alpha", None)
                if ld_alpha is not None and not is_ref:
                    comp_lens = loss_mask.sum(dim=1)
                    pub = torch.min(comp_lens[:num_ex], comp_lens[num_ex:]).repeat(2).unsqueeze(1)
                    c_pos = (loss_mask.cumsum(dim=1) - 1) * loss_mask
                    f_mask = ((c_pos < pub) & loss_mask).float()
                    r_mask = ((~(c_pos < pub)) & loss_mask).float()
                    all_lp = (per_tok * f_mask).sum(dim=1) + float(ld_alpha) * (per_tok * r_mask).sum(dim=1)
                else:
                    all_lp = per_tok.sum(dim=-1)
                c_valid = origin_per_tok[:num_ex][loss_mask[:num_ex]]
                r_valid = origin_per_tok[num_ex:][loss_mask[num_ex:]]
                zero_s = all_lp.sum() * 0.0
                out_d: dict[str, Any] = {
                    "chosen_logps": all_lp[:num_ex],
                    "rejected_logps": all_lp[num_ex:],
                    "mean_chosen_logits": c_valid.mean() if c_valid.numel() > 0 else zero_s,
                    "mean_rejected_logits": r_valid.mean() if r_valid.numel() > 0 else zero_s,
                }
                if not is_ref:
                    out_d["nll_loss"] = (-c_valid.mean()) if c_valid.numel() > 0 else zero_s
                if getattr(trainer, "aux_loss_enabled", False):
                    out_d["aux_loss"] = dpo_aux if dpo_aux is not None else zero_s
                return out_d
            # CPO / ORPO (`RLHFTrainerMixin.concatenated_forward`): wrap `model` forward once to emit full origin-aligned logits
            labels_b = batch.get("labels")
            if labels_b is None:
                return orig_concat(model, batch, *c_args, **c_kw)
            clean_b = {k: v for k, v in batch.items() if k not in ("labels", "logits_to_keep")}
            raw_out, aligned_l = _aligned_full_logits_for_labels(model, rt, clean_b, labels_b)
            raw_out.logits = aligned_l
            orig_call = model.__class__.__call__
            model.__class__.__call__ = lambda *_, **__: raw_out  # type: ignore[method-assign]
            try:
                return orig_concat(model, batch, *c_args, **c_kw)
            finally:
                model.__class__.__call__ = orig_call  # type: ignore[method-assign]

        trainer.concatenated_forward = _patched_concat_fwd
        hooked_any = True

    if hasattr(trainer, "_compute_jsd_loss") and hasattr(trainer, "compute_loss"):
        orig_gkd_loss = trainer.compute_loss

        def _patched_gkd_compute_loss(
            model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None
        ) -> Any:
            if unwrap_model(model) is not rt._unwrapped or rt.is_disabled or "model_inputs" not in inputs:
                return orig_gkd_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            m_in = dict(inputs["model_inputs"])
            t_in = dict(inputs["teacher_model_inputs"])
            gkd_batch = inputs["gkd_batch"]
            s_labels = m_in["labels"]
            t_labels = t_in["labels"]
            s_fwd = {k: v for k, v in m_in.items() if k not in ("labels", "logits_to_keep")}
            if float(getattr(getattr(trainer, "args", None), "sft_alpha", 0.0) or 0.0) > 0.0:
                s_fwd["labels"] = s_labels
            out_s, s_logits_aligned = _aligned_full_logits_for_labels(model, rt, s_fwd, s_labels)
            from swift.rlhf_trainers.gkd_loss import DataSource, TeacherOutput  # type: ignore[import-not-found]

            if getattr(trainer, "use_teacher_api", False):
                t_out = TeacherOutput(
                    topk_logprobs=gkd_batch.teacher_topk_logprobs,
                    topk_indices=gkd_batch.teacher_topk_indices,
                    labels=t_labels,
                )
            else:
                t_fwd = {k: v for k, v in t_in.items() if k not in ("labels", "logits_to_keep")}
                if getattr(trainer, "_is_self_distillation", False):
                    t_ctx = rt.teacher_scope() if _can_use_teacher_scope(rt) else rt.auxiliary_scope(hooks="suspend")
                    adp_ctx = (
                        unwrap_model(model).disable_adapter()  # type: ignore[operator]
                        if getattr(trainer, "_teacher_use_disable_adapter", False) and hasattr(unwrap_model(model), "disable_adapter")
                        else None
                    )
                    with torch.no_grad(), t_ctx:
                        if adp_ctx is not None:
                            with adp_ctx:
                                t_full_l = _teacher_full_logits_for_labels(model, t_fwd, t_labels)
                        else:
                            t_full_l = _teacher_full_logits_for_labels(model, t_fwd, t_labels)
                else:
                    with torch.no_grad():
                        t_full_l = _teacher_full_logits_for_labels(trainer.teacher_model, t_fwd, t_labels)
                t_out = TeacherOutput(full_logits=t_full_l, labels=t_labels)
            loss = trainer._compute_jsd_loss(s_logits_aligned, t_out, s_labels)
            sft_a = float(getattr(getattr(trainer, "args", None), "sft_alpha", 0.0) or 0.0)
            if sft_a > 0.0 and getattr(gkd_batch, "data_source", None) != DataSource.STUDENT and getattr(out_s, "loss", None) is not None:
                loss = loss + sft_a * out_s.loss
            return (loss, out_s) if return_outputs else loss

        trainer.compute_loss = _patched_gkd_compute_loss
        hooked_any = True

    if not hooked_any:
        raise BackendCapabilityError(
            f"Unsupported RLHF trainer {type(trainer).__name__!r}: expected GRPO (`_get_logps_via_local_forward`), "
            "DPO/CPO/ORPO (`concatenated_forward`), or GKD (`_compute_jsd_loss`)."
        )

    import os

    cb = OmniSpeedTrainerCallback(
        rt,
        report_to=os.environ.get("OMNISPEED_REPORT_TO", "none"),
        log_dir=os.environ.get("OMNISPEED_LOG_DIR"),
        project=os.environ.get("OMNISPEED_PROJECT") or "omnispeed",
        run_name=os.environ.get("OMNISPEED_RUN_NAME"),
    )
    if hasattr(trainer, "add_callback"):
        trainer.add_callback(cb)
    return cb


__all__ = [
    "attach_ms_swift_rl",
    "compute_compressed_dpo_logps",
    "compute_compressed_per_token_logps",
    "compute_compressor_reinforce_loss",
    "compute_self_kd_loss",
    "selective_log_softmax",
]
