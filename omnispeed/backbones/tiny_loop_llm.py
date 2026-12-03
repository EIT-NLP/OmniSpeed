# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Standalone native `Loop` recursive-depth backbone (`TinyLoopLLM`).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.spec`,
`omnispeed.backbones.tiny_llm` (primitives), `torch`, and stdlib.
Implements:
- Shared decoder blocks cycled across `R = num_rounds` rounds with dynamic `call_key = ("llm", layer_idx, round_idx)`;
- `h0` input embedding re-injection via `SidePathSpec("loop_h0", "co_indexed_linear")`;
- Optional per-token exit depth `token_exit_depths` (`d_i in [0, R-1]`, e.g. `[14, 12, 10]` active queries per round);
- Strict 4-fact cross-round KV reading (`LoopCacheManager`):
  1. Active Query set (`active_pos_2d`);
  2. Legal visible history (`TokenPrune` permanently removes dropped positions from `_visible_mask`);
  3. Frozen exit source round `min(r, d_j)` for tokens that exited after round `d_j < r`;
  4. Physical source integrity (`KVPrune` deleting a still-referenced frozen source raises `ConfigValidationError`;
     non-final round `Head Skip(kv_mode='drop')` preserves KV heads needed by later rounds).

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones.projection import clear_ephemeral_on_proj
from omnispeed.backbones.spec import (
    ManagedProjection,
    ModelSpec,
    add_decoder_layer_specs,
    bind_layer_projections,
    build_readout_spec,
    locate_backbone_module,
    parse_padded_attention_mask,
    slice_hidden_for_logits,
)
from omnispeed.backbones.tiny_llm import (
    TinyCausalLMOutput,
    TinyMLP,
    TinyRotaryEmbedding,
    _rotate_1d_single,
)
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    BackendCapabilityError,
    ComponentSpec,
    ConfigValidationError,
    LoopSpec,
    PatchSpec,
    ProjectionAxisSpec,
    SidePathSpec,
    SiteSpec,
)


@dataclass
class TinyLoopLLMConfig:
    """Configuration for `TinyLoopLLM` (`R` rounds over `num_hidden_layers` shared blocks)."""

    model_type: str = "tiny_loop_llm"
    vocab_size: int = 128
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 1
    num_rounds: int = 3
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 256
    reinject_h0: bool = True
    use_cache: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TinyLoopAttention(nn.Module):
    """Shared-weight causal attention supporting 2D `(layer_idx, round_idx)` `LoopCacheManager` history assembly."""

    def __init__(self, config: TinyLoopLLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.hidden_size) // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward_round(
        self,
        hidden_states: torch.Tensor,
        *,
        round_idx: int,
        active_pos_2d: torch.Tensor,
        rotary_emb: TinyRotaryEmbedding,
        loop_cache: Any,
        q_proj_fn: Callable[..., torch.Tensor] | None = None,
        k_proj_fn: Callable[..., torch.Tensor] | None = None,
        v_proj_fn: Callable[..., torch.Tensor] | None = None,
        o_proj_fn: Callable[..., torch.Tensor] | None = None,
        active_q_heads: tuple[int, ...] | None = None,
        needed_kv_heads: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        dev = hidden_states.device
        if q_len == 0:
            return hidden_states.clone()

        qp = q_proj_fn or self.q_proj
        kp = k_proj_fn or self.k_proj
        vp = v_proj_fn or self.v_proj
        op = o_proj_fn or self.o_proj

        def _proj_full(p_obj: Any, x_t: torch.Tensor) -> torch.Tensor:
            return p_obj.project(x_t) if hasattr(p_obj, "project") else p_obj(x_t)

        cos_q, sin_q = rotary_emb(hidden_states, active_pos_2d)

        prod_kv_set = frozenset(range(self.num_kv_heads)) if needed_kv_heads is None else frozenset(needed_kv_heads)
        if needed_kv_heads is None or len(needed_kv_heads) == self.num_kv_heads:
            k_new = _proj_full(kp, hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_new = _proj_full(vp, hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        elif len(needed_kv_heads) == 0:
            k_new = hidden_states.new_zeros((bsz, self.num_kv_heads, q_len, self.head_dim))
            v_new = hidden_states.new_zeros((bsz, self.num_kv_heads, q_len, self.head_dim))
        else:
            kv_cols = torch.tensor(
                [g * self.head_dim + d for g in needed_kv_heads for d in range(self.head_dim)],
                dtype=torch.int64,
            ).to(dev)
            kv_h_idx = torch.tensor(list(needed_kv_heads), dtype=torch.int64).to(dev)
            ks = (
                kp.project(hidden_states, out_sel=kv_cols)
                if hasattr(kp, "project")
                else kp(hidden_states).index_select(-1, kv_cols)
            ).view(bsz, q_len, len(needed_kv_heads), self.head_dim).transpose(1, 2)
            vs = (
                vp.project(hidden_states, out_sel=kv_cols)
                if hasattr(vp, "project")
                else vp(hidden_states).index_select(-1, kv_cols)
            ).view(bsz, q_len, len(needed_kv_heads), self.head_dim).transpose(1, 2)
            k_new = hidden_states.new_zeros((bsz, self.num_kv_heads, q_len, self.head_dim)).index_copy(1, kv_h_idx, ks)
            v_new = hidden_states.new_zeros((bsz, self.num_kv_heads, q_len, self.head_dim)).index_copy(1, kv_h_idx, vs)

        k_new = _rotate_1d_single(k_new, cos_q, sin_q)

        act_q = tuple(range(self.num_heads)) if active_q_heads is None else active_q_heads
        req_kv_set = frozenset(h // self.num_kv_groups for h in act_q)
        k_eff, v_eff, vis_pos_2d = loop_cache.store_and_assemble_round_kv(
            layer_idx=self.layer_idx,
            round_idx=round_idx,
            k_new=k_new,
            v_new=v_new,
            active_positions_2d=active_pos_2d,
            produced_kv_heads=prod_kv_set,
            required_kv_heads=req_kv_set,
        )

        if len(act_q) == 0:
            return hidden_states.new_zeros((bsz, q_len, self.num_heads * self.head_dim))

        if len(act_q) == self.num_heads:
            q_act = _proj_full(qp, hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            q_cols = None
        else:
            q_cols = torch.tensor(
                [h * self.head_dim + d for h in act_q for d in range(self.head_dim)],
                dtype=torch.int64,
            ).to(dev)
            q_raw = (
                qp.project(hidden_states, out_sel=q_cols)
                if hasattr(qp, "project")
                else qp(hidden_states).index_select(-1, q_cols)
            )
            q_act = q_raw.view(bsz, q_len, len(act_q), self.head_dim).transpose(1, 2)
        q_act = _rotate_1d_single(q_act, cos_q, sin_q)

        kv_for_q = torch.tensor([h // self.num_kv_groups for h in act_q], dtype=torch.int64).to(dev)
        k_sel = k_eff.index_select(1, kv_for_q)
        v_sel = v_eff.index_select(1, kv_for_q)

        # Strict canonical causal mask `vis_pos <= active_pos` across frozen & active rounds:
        scores = torch.matmul(q_act.to(torch.float32), k_sel.to(torch.float32).transpose(-1, -2)) * self.scaling
        causal_ok = (vis_pos_2d[:, None, :] <= active_pos_2d[:, :, None]).unsqueeze(1)
        neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=dev)
        scores = torch.where(causal_ok, scores, neg_inf)
        has_any = causal_ok.any(dim=-1, keepdim=True)
        probs = torch.where(has_any, torch.softmax(torch.where(has_any, scores, 0.0), dim=-1), 0.0)
        ctx = torch.matmul(probs.to(v_sel.dtype), v_sel).transpose(1, 2).contiguous().view(bsz, q_len, len(act_q) * self.head_dim)
        if q_cols is None:
            return _proj_full(op, ctx)
        if hasattr(op, "project"):
            return op.project(ctx, in_sel=q_cols, x_is_compact=True)
        return F.linear(ctx, op.weight.index_select(1, q_cols), getattr(op, "bias", None))


class TinyLoopBlock(nn.Module):
    def __init__(self, config: TinyLoopLLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.self_attn = TinyLoopAttention(config, layer_idx)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.mlp = TinyMLP(config)  # type: ignore[arg-type]


class TinyLoopLLM(nn.Module):
    """Pure-CPU minimal native `Loop` causal language model (`R` rounds over shared decoder blocks)."""

    def __init__(self, config: TinyLoopLLMConfig | None = None) -> None:
        super().__init__()
        self.config = config or TinyLoopLLMConfig()
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.h0_proj = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
        nn.init.eye_(self.h0_proj.weight)
        self.layers = nn.ModuleList([TinyLoopBlock(self.config, i) for i in range(self.config.num_hidden_layers)])
        self.norm = nn.RMSNorm(self.config.hidden_size, eps=1e-6)
        self.rotary_emb = TinyRotaryEmbedding(self.config.hidden_size // self.config.num_attention_heads)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.last_round_query_lengths: list[int] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_values: LayeredCache | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        token_exit_depths: torch.Tensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
    ) -> TinyCausalLMOutput:
        bsz, raw_q_len = input_ids.shape
        if bsz != 1:
            raise ConfigValidationError("TinyLoopLLM currently targets B=1 canonical Loop contract verification.")
        dev = input_ids.device
        rt = getattr(self, "_omnispeed_runtime", None)
        active_rt = rt if (rt is not None and not rt.is_disabled) else None

        do_cache = self.config.use_cache if use_cache is None else bool(use_cache)
        if past_key_values is None:
            past_key_values = (
                active_rt.create_cache(raw_q_len=raw_q_len)
                if active_rt is not None
                else LayeredCache(layer_state_types=("token_kv_cache",) * self.config.num_hidden_layers)
            )
        loop_cache = past_key_values.enable_loop_cache(self.config.num_rounds)

        q_val_2d, pad_side, sc_tup, has_pad = parse_padded_attention_mask(
            attention_mask, batch_size=bsz, raw_q_len=raw_q_len, device=dev, phase="prefill"
        )
        step_start = loop_cache._total_positions
        step_pos_2d = loop_cache.init_step_positions(bsz, raw_q_len, dev, valid_mask_2d=q_val_2d)

        req_state: RequestState | None = None
        if active_rt is not None:
            phase = active_rt.resolve_forward_phase(training=self.training, cache=past_key_values)
            req_state = active_rt.enter_forward(
                phase=phase,
                cache=past_key_values,
                raw_inputs={"input_ids": input_ids, "attention_mask": attention_mask},
                embed_tokens_fn=self.embed_tokens,
            )

        try:
            h0 = self.embed_tokens(input_ids)
            cur_h = h0
            active_pos_2d = step_pos_2d.clone()

            orig_shift_labels: torch.Tensor | None = None
            init_map: ModalityMap | None = None
            if req_state is not None:
                sup_mask = None
                sup_cnt: int | None = None
                if labels is not None:
                    eff_lbl = labels.masked_fill(~q_val_2d, -100) if q_val_2d is not None else labels
                    orig_shift_labels = F.pad(eff_lbl[:, 1:], (0, 1), value=-100)
                    if q_val_2d is not None:
                        orig_shift_labels = orig_shift_labels.masked_fill(~q_val_2d, -100)
                    sup_mask = orig_shift_labels.to(dev) != -100
                    sup_cnt = int(sup_mask.to(torch.int64).sum().item())  # check_public: allow-cold-sync
                init_map = ModalityMap.for_text_only(
                    domain="llm",
                    version=0,
                    batch_size=bsz,
                    seq_len=raw_q_len,
                    device=dev,
                    protected_mask=sup_mask,
                    host_protected_count=sup_cnt,
                    position_ids=step_pos_2d,
                    valid_mask=q_val_2d if has_pad else None,
                    pad_side=pad_side,
                    host_sample_valid_counts=sc_tup if has_pad else None,
                )
                req_state.register_domain(init_map)
                if self.config.reinject_h0:
                    req_state.register_coindexed("llm", "loop_h0", h0, seq_dim=1, unit_ratio=1)

            saved_exit_h = torch.zeros((bsz, raw_q_len, self.config.hidden_size), dtype=h0.dtype, device=dev)
            has_exited_2d = torch.zeros((bsz, raw_q_len), dtype=torch.bool, device=dev)
            self.last_round_query_lengths = []

            for r_idx in range(self.config.num_rounds):
                if r_idx > 0 and self.config.reinject_h0:
                    h0_cur = req_state.get_coindexed("llm", "loop_h0").tensor if req_state is not None else h0
                    cur_h = cur_h + self.h0_proj(h0_cur)

                self.last_round_query_lengths.append(int(cur_h.shape[1]))
                if int(cur_h.shape[1]) == 0:
                    break

                for l_idx, blk in enumerate(self.layers):
                    ckey = ("llm", l_idx, r_idx)
                    b_site = f"llm.layer.{l_idx}.block"
                    a_site = f"llm.layer.{l_idx}.attn"
                    f_site = f"llm.layer.{l_idx}.ffn"

                    if active_rt is not None and req_state is not None:
                        prev_ver = req_state.current_map("llm").version
                        prev_act_pre = active_pos_2d
                        cur_h = active_rt.execute_stream_site(
                            req_state=req_state, site=b_site, timing="pre", call_key=ckey,
                            hidden=cur_h, domain="llm", seq_dim=1,
                        )
                        cur_map = req_state.current_map("llm")
                        if cur_map.version != prev_ver:
                            active_pos_2d = cur_map.native_coords.to(device=dev, dtype=torch.int64).view(bsz, -1)
                            loop_cache.mark_token_pruned_positions(active_pos_2d, step_start, prev_active_positions_2d=prev_act_pre)

                        cur_h, active_pos_2d = self._run_mounted_loop_block(
                            blk, cur_h, l_idx=l_idx, r_idx=r_idx, ckey=ckey,
                            a_site=a_site, f_site=f_site, active_pos_2d=active_pos_2d,
                            step_start=step_start, loop_cache=loop_cache, active_rt=active_rt, req_state=req_state,
                        )

                        prev_ver_post = req_state.current_map("llm").version
                        prev_act_post = active_pos_2d
                        cur_h = active_rt.execute_stream_site(
                            req_state=req_state, site=b_site, timing="post", call_key=ckey,
                            hidden=cur_h, domain="llm", seq_dim=1,
                        )
                        cur_map_post = req_state.current_map("llm")
                        if cur_map_post.version != prev_ver_post:
                            active_pos_2d = cur_map_post.native_coords.to(device=dev, dtype=torch.int64).view(bsz, -1)
                            loop_cache.mark_token_pruned_positions(active_pos_2d, step_start, prev_active_positions_2d=prev_act_post)
                    else:
                        a_out = blk.self_attn.forward_round(
                            blk.input_layernorm(cur_h),
                            round_idx=r_idx,
                            active_pos_2d=active_pos_2d,
                            rotary_emb=self.rotary_emb,
                            loop_cache=loop_cache,
                        )
                        cur_h = cur_h + a_out
                        cur_h = cur_h + blk.mlp(blk.post_attention_layernorm(cur_h))

                # Optional per-token early exit after round `r_idx` (`r_idx < num_rounds - 1`):
                if token_exit_depths is not None and r_idx < self.config.num_rounds - 1 and int(cur_h.shape[1]) > 0:
                    rel_pos = (active_pos_2d - step_start).clamp(min=0, max=raw_q_len - 1)
                    tok_depths = token_exit_depths.to(device=dev, dtype=torch.int64).gather(1, rel_pos)
                    exiting_now = tok_depths <= r_idx
                    if bool(exiting_now.any()):  # check_public: allow-cold-sync
                        loop_cache.mark_exited_after_round(active_pos_2d, exiting_now, r_idx)
                        ex_cols = torch.nonzero(exiting_now[0], as_tuple=False).squeeze(-1)  # check_public: allow-cold-sync
                        stay_cols = torch.nonzero(~exiting_now[0], as_tuple=False).squeeze(-1)  # check_public: allow-cold-sync
                        ex_rel = rel_pos[:, ex_cols]
                        saved_exit_h.scatter_(1, ex_rel.unsqueeze(-1).expand(-1, -1, cur_h.shape[-1]), cur_h.index_select(1, ex_cols))
                        has_exited_2d.scatter_(1, ex_rel, torch.ones_like(ex_rel, dtype=torch.bool))

                        cur_h = cur_h.index_select(1, stay_cols)
                        active_pos_2d = active_pos_2d.index_select(1, stay_cols)
                        if req_state is not None:
                            prev_m = req_state.current_map("llm").to_device(dev)
                            new_n = int(stay_cols.shape[0])
                            next_m, d_ex = prev_m.apply_select(
                                stay_cols,
                                sample_counts=(new_n,),
                                updated_modality_counts={Modality.TEXT: new_n},
                                updated_sample_modality_counts=({Modality.TEXT: new_n},),
                            )
                            req_state.layout_graph.add_edge(d_ex, next_m)
                            req_state.transform_coindexed_streams(
                                "llm", kind="select", in_map=prev_m, new_map=next_m,
                                delta=d_ex, site=f"llm.round.{r_idx}.exit", keep_indices=stay_cols,
                            )
                        elif self.config.reinject_h0:
                            h0 = h0.index_select(1, stay_cols)

            # Reassemble early-exited surviving tokens with final-round active tokens in canonical position order:
            if bool(has_exited_2d.any()):  # check_public: allow-cold-sync
                full_step = saved_exit_h.clone()
                if int(cur_h.shape[1]) > 0:
                    act_rel = (active_pos_2d - step_start).clamp(min=0, max=raw_q_len - 1)
                    full_step.scatter_(1, act_rel.unsqueeze(-1).expand(-1, -1, cur_h.shape[-1]), cur_h)
                assert loop_cache._visible_mask is not None
                step_vis_1d = loop_cache._visible_mask[0, step_start : step_start + raw_q_len]
                vis_cols = torch.nonzero(step_vis_1d, as_tuple=False).squeeze(-1)  # check_public: allow-cold-sync
                final_h = full_step.index_select(1, vis_cols)
                if req_state is not None and init_map is not None:
                    n_fin = int(vis_cols.shape[0])
                    fin_m, d_fin = init_map.to_device(dev).apply_select(
                        vis_cols,
                        sample_counts=(n_fin,),
                        updated_modality_counts={Modality.TEXT: n_fin},
                        updated_sample_modality_counts=({Modality.TEXT: n_fin},),
                    )
                    req_state.layout_graph.reset_domain("llm")
                    req_state.register_domain(init_map)
                    req_state.layout_graph.add_edge(d_fin, fin_m)
            else:
                final_h = cur_h

            if do_cache:
                past_key_values.advance_logical_clock(raw_q_len)

            normed = self.norm(final_h)
            if req_state is not None:
                sliced_h = slice_hidden_for_logits(normed, logits_to_keep, req_state)
            elif isinstance(logits_to_keep, torch.Tensor):
                sliced_h = normed.index_select(1, logits_to_keep.reshape(-1).to(normed.device))
            elif logits_to_keep > 0:
                sliced_h = normed[:, -logits_to_keep:, :]
            else:
                sliced_h = normed
            logits = self.lm_head(sliced_h)
            loss: torch.Tensor | None = None
            if labels is not None:
                if active_rt is not None and req_state is not None and orig_shift_labels is not None:
                    aligned_shift = active_rt.align_shift_labels(
                        req_state=req_state, src_domain="llm", src_version=0, dst_domain="llm",
                        orig_shift_labels=orig_shift_labels, logits_to_keep=logits_to_keep,
                    )
                    loss = (
                        F.cross_entropy(logits.float().view(-1, self.config.vocab_size), aligned_shift.to(logits.device).view(-1), ignore_index=-100)
                        if aligned_shift.numel() > 0
                        else logits.sum() * 0.0
                    )
                    loss = active_rt.apply_loss_hooks(req_state, loss, {"logits": logits})
                else:
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous().to(logits.device)
                    if shift_labels.shape[1] == shift_logits.shape[1] and shift_logits.shape[1] > 0:
                        loss = F.cross_entropy(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1), ignore_index=-100)
                    else:
                        loss = logits.sum() * 0.0

            if active_rt is not None and req_state is not None:
                active_rt.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
            return TinyCausalLMOutput(loss=loss, logits=logits, past_key_values=past_key_values if do_cache else None)
        except Exception:
            if active_rt is not None and req_state is not None:
                active_rt.abort_forward(req_state)
            raise

    def _run_mounted_loop_block(
        self,
        blk: TinyLoopBlock,
        cur_h: torch.Tensor,
        *,
        l_idx: int,
        r_idx: int,
        ckey: tuple[str, int, int],
        a_site: str,
        f_site: str,
        active_pos_2d: torch.Tensor,
        step_start: int,
        loop_cache: Any,
        active_rt: Any,
        req_state: RequestState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from omnispeed.core.types import KVPrune, Skip

        def _h_set(subunits: Any, width: int) -> set[int]:
            if subunits == "all":
                return set(range(width))
            return {int(x) for x in subunits if 0 <= int(x) < width} if isinstance(subunits, tuple) else set()

        normed_1 = blk.input_layernorm(cur_h)
        a_mod = blk.self_attn
        q_p = active_rt.get_projection_or_module(f"{a_site}.q_proj", a_mod.q_proj)
        k_p = active_rt.get_projection_or_module(f"{a_site}.k_proj", a_mod.k_proj)
        v_p = active_rt.get_projection_or_module(f"{a_site}.v_proj", a_mod.v_proj)
        o_p = active_rt.get_projection_or_module(f"{a_site}.o_proj", a_mod.o_proj)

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
                        isinstance(reg.token_scope, torch.Tensor)
                        or isinstance(reg.query_scope, torch.Tensor)
                        or isinstance(reg.kv_scope, torch.Tensor)
                    ):
                        raise BackendCapabilityError("TinyLoopLLM attention Skip does not support tensor index scopes.")
                    t_sc = "all" if reg.token_scope is None else reg.token_scope
                    q_sc = "all" if reg.query_scope is None else reg.query_scope
                    k_sc = "all" if reg.kv_scope is None else reg.kv_scope
                    if t_sc not in ("all", "text") or q_sc not in ("all", "text") or k_sc not in ("all", "text"):
                        continue
                    dis_q |= _h_set(reg.heads, a_mod.num_heads)
                    if act.kv_mode == "drop":
                        drops_kv = True
        act_q = tuple(h for h in range(a_mod.num_heads) if h not in dis_q)
        if not drops_kv:
            need_kv = tuple(range(a_mod.num_kv_heads))
        else:
            live_q = set(act_q)
            consumer_slots: list[tuple[str, int]] = [(req_state.phase, r_f) for r_f in range(r_idx + 1, self.config.num_rounds)]
            if req_state.phase == "prefill" and req_state.cache is not None:
                consumer_slots.extend(("decode", r_d) for r_d in range(r_idx, self.config.num_rounds))
            for ph_c, r_fut in consumer_slots:
                fut_drop: set[int] = set()
                for e_f in active_rt.plan.bindings_at(a_site, "pre", ph_c, round_idx=r_fut):
                    for a_f in e_f.binding.static_actions:
                        if (
                            isinstance(a_f, Skip)
                            and a_f.region.query_scope is None
                            and (a_f.region.token_scope in (None, "all", "text"))
                            and a_f.kv_mode == "drop"
                        ):
                            fut_drop |= _h_set(a_f.region.heads, a_mod.num_heads)
                live_q |= set(range(a_mod.num_heads)) - fut_drop
            grp = a_mod.num_heads // a_mod.num_kv_heads
            need_kv = tuple(g for g in range(a_mod.num_kv_heads) if any((g * grp + o) in live_q for o in range(grp)))

        try:
            a_out = a_mod.forward_round(
                normed_1,
                round_idx=r_idx,
                active_pos_2d=active_pos_2d,
                rotary_emb=self.rotary_emb,
                loop_cache=loop_cache,
                q_proj_fn=q_p,
                k_proj_fn=k_p,
                v_proj_fn=v_p,
                o_proj_fn=o_p,
                active_q_heads=act_q,
                needed_kv_heads=need_kv,
            )
        finally:
            clear_ephemeral_on_proj(q_p, k_p, v_p, o_p)

        post_a = active_rt.plan.bindings_at(a_site, "post", req_state.phase, round_idx=r_idx)
        if post_a:
            any_post_rep, a_out = active_rt.run_read_only_hooks(
                post_a, site=a_site, timing="post", call_key=ckey, cur_h=a_out, domain="llm", req_state=req_state
            )
            for entry in post_a:
                if entry.binding.mode == "read_only":
                    continue
                acts, is_rep, _ = active_rt.eval_or_replay_actions(
                    entry=entry, site=a_site, timing="post", call_key=ckey, cur_h=a_out, domain="llm", req_state=req_state
                )
                for act in acts:
                    if not isinstance(act, KVPrune):
                        raise ConfigValidationError(f"Only KVPrune is valid at ({a_site!r}, 'post').")
                    if req_state.cache is not None and not is_rep and not any_post_rep:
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
                        req_state.op_counts.append(req_state.cache.apply_kv_prune(l_idx, eff_kv))

        h_mid = cur_h + a_out
        pa_site = f"llm.layer.{l_idx}.post_attn"
        if pa_site in active_rt.plan.spec.sites and active_rt.plan.has_any_binding_at(pa_site):
            prev_ver_pa = req_state.current_map("llm").version
            prev_act_pa = active_pos_2d
            h_mid = active_rt.execute_stream_site(
                req_state=req_state, site=pa_site, timing="post", call_key=ckey,
                hidden=h_mid, domain="llm", seq_dim=1,
            )
            cur_map_pa = req_state.current_map("llm")
            if cur_map_pa.version != prev_ver_pa:
                active_pos_2d = cur_map_pa.native_coords.to(device=h_mid.device, dtype=torch.int64).view(1, -1)
                loop_cache.mark_token_pruned_positions(active_pos_2d, step_start, prev_active_positions_2d=prev_act_pa)
        normed_2 = blk.post_attention_layernorm(h_mid)
        if active_rt.plan.has_any_binding_at(f_site):
            g_p = active_rt.get_projection_or_module(f"{f_site}.gate_proj", blk.mlp.gate_proj)
            u_p = active_rt.get_projection_or_module(f"{f_site}.up_proj", blk.mlp.up_proj)
            d_p = active_rt.get_projection_or_module(f"{f_site}.down_proj", blk.mlp.down_proj)
            ffn_out = active_rt.execute_ffn_site(
                req_state=req_state, site=f_site, call_key=ckey, hidden_states=normed_2, domain="llm",
                run_native_ffn=blk.mlp, gate_proj=g_p, up_proj=u_p, down_proj=d_p,
                act_fn=getattr(blk.mlp, "act_fn", F.silu), inter_size=self.config.intermediate_size, seq_dim=1,
            )
        else:
            ffn_out = blk.mlp(normed_2)
        return h_mid + ffn_out, active_pos_2d


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    num_layers = int(config.get("num_hidden_layers", 1))
    num_rounds = int(config.get("num_rounds", 3))
    num_heads = int(config.get("num_attention_heads", 4))
    num_kv_heads = int(config.get("num_key_value_heads", num_heads))
    hidden_size = int(config.get("hidden_size", 32))
    inter_size = int(config.get("intermediate_size", 64))
    reinject_h0 = bool(config.get("reinject_h0", True))

    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}
    add_decoder_layer_specs(
        sites,
        projections,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=hidden_size // num_heads,
        inter_size=inter_size,
    )
    side_paths = (
        (SidePathSpec(name="loop_h0", kind="co_indexed_linear", export_sites=(), inject_sites=tuple(f"llm.layer.{i}.block" for i in range(num_layers)), active_by_default=True),)
        if reinject_h0
        else ()
    )
    return ModelSpec(
        model_type="tiny_loop_llm",
        components={"llm": ComponentSpec("llm", num_layers, rope_seq_dim=1, max_rounds=num_rounds)},
        sites=sites,
        projections=projections,
        layer_state_types=("token_kv_cache",) * num_layers,
        side_paths=side_paths,
        loop_spec=LoopSpec(
            component="llm",
            body_layers=tuple(range(num_layers)),
            max_rounds=num_rounds,
            inject_h0_residual=reinject_h0,
        ),
    )


_EXTRACTORS: tuple[tuple[str, str], ...] = (
    ("attn.q_proj", "self_attn.q_proj"),
    ("attn.k_proj", "self_attn.k_proj"),
    ("attn.v_proj", "self_attn.v_proj"),
    ("attn.o_proj", "self_attn.o_proj"),
    ("ffn.gate_proj", "mlp.gate_proj"),
    ("ffn.up_proj", "mlp.up_proj"),
    ("ffn.down_proj", "mlp.down_proj"),
)


def register_projections(model: nn.Module, spec: ModelSpec) -> dict[str, ManagedProjection]:
    return bind_layer_projections(spec, "llm", model.layers, _EXTRACTORS)


def locate_module(model: TinyLoopLLM, spec: ModelSpec, site: str, role: str = "site") -> nn.Module:
    return locate_backbone_module(spec, site, role, llm_layers=model.layers)


def get_readout(model: TinyLoopLLM, spec: ModelSpec) -> Any:
    del spec
    return build_readout_spec(model.norm, model.lm_head, model.config.vocab_size)


def install(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    del model, plan, runtime
    return []


__all__ = [
    "TinyLoopAttention",
    "TinyLoopBlock",
    "TinyLoopLLM",
    "TinyLoopLLMConfig",
    "build_spec",
    "get_readout",
    "install",
    "locate_module",
    "register_projections",
]
