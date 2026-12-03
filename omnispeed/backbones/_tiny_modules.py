# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Standalone pure-PyTorch `TinyLLM` modules (`TinyLLMConfig`, `TinyLLM`, `TinyDecoderLayer`).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from omnispeed.core.cache import LayeredCache
from omnispeed.core.types import UnsupportedGenerationModeError


@dataclass
class TinyLLMConfig:
    """Lightweight configuration for `TinyLLM` (supports optional zero-sync `TinyMoEMLP`)."""

    model_type: str = "tiny_llm"
    vocab_size: int = 128
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 256
    use_cache: bool = True
    num_experts: int = 0
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 32
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    router_aux_loss_coef: float = 0.001
    output_router_logits: bool = False
    shared_expert_intermediate_size: int = 0
    norm_topk_prob: bool = True
    moe_fused_3d: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TinyCausalLMOutput:
    """Minimal HF-like output container for `TinyLLM`."""

    loss: torch.Tensor | None
    logits: torch.Tensor
    past_key_values: LayeredCache | list[tuple[torch.Tensor, torch.Tensor] | None] | None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor | None, ...] | None = None
    router_logits: tuple[torch.Tensor, ...] | None = None
    aux_loss: torch.Tensor | None = None


def _rotate_1d_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    c, s = cos.unsqueeze(1).to(x.dtype), sin.unsqueeze(1).to(x.dtype)
    return (x * c) + (rot * s)


def _apply_1d_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rotate_1d_single(q, cos, sin), _rotate_1d_single(k, cos, sin)


class TinyRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, hidden: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.to(dtype=torch.float32, device=hidden.device)
        freqs = pos.unsqueeze(-1) * self.inv_freq.to(hidden.device)[None, None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(hidden.dtype), emb.sin().to(hidden.dtype)


class TinyAttention(nn.Module):
    def __init__(self, config: TinyLLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_1d_rope(q, k, *position_embeddings)

        if use_cache and past_key_values is not None:
            if isinstance(past_key_values, LayeredCache):
                k, v = past_key_values.update(k, v, self.layer_idx)
            else:
                prev = past_key_values[self.layer_idx]
                if prev is not None:
                    k = torch.cat([prev[0], k], dim=2)
                    v = torch.cat([prev[1], v], dim=2)
                past_key_values[self.layer_idx] = (k, v)

        k_rep = k.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else k
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else v

        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scaling
        kv_len = k_rep.shape[2]
        if attention_mask is not None:
            scores = scores + attention_mask
        elif q_len > 1:
            hist = kv_len - q_len
            q_idx = torch.arange(q_len, device=hidden_states.device)[:, None]
            k_idx = torch.arange(kv_len, device=hidden_states.device)[None, :]
            neg_inf = torch.full((), torch.finfo(scores.dtype).min, dtype=scores.dtype, device=scores.device)
            scores = torch.where((k_idx <= (hist + q_idx))[None, None, :, :], scores, neg_inf)

        weights = torch.softmax(scores.to(torch.float32), dim=-1).to(hidden_states.dtype)
        attn_out = torch.matmul(weights, v_rep).transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(attn_out), (weights if output_attentions else None)


class TinyMLP(nn.Module):
    def __init__(self, config: TinyLLMConfig, intermediate_size: int | None = None) -> None:
        super().__init__()
        inter = config.intermediate_size if intermediate_size is None else int(intermediate_size)
        self.gate_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyFused3DExperts(nn.Module):
    """3D parameter-bank experts matching HF `Qwen3VLMoeTextExperts` (`gate_up_proj`, `down_proj`)."""

    def __init__(self, num_experts: int, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(inter_size)
        self.gate_up_proj = nn.Parameter(torch.randn(self.num_experts, self.hidden_size, 2 * self.intermediate_size) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(self.num_experts, self.intermediate_size, self.hidden_size) * 0.02)
        self.act_fn = F.silu


class TinyMoEMLP(nn.Module):
    """Zero-sync pure-PyTorch Sparse MoE block supporting both `ModuleList` & `fused_3d` + optional `shared_expert`."""

    def __init__(self, config: TinyLLMConfig) -> None:
        super().__init__()
        self.num_experts = int(config.num_experts)
        self.top_k = min(int(config.num_experts_per_tok), max(1, self.num_experts))
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", True))
        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        if bool(getattr(config, "moe_fused_3d", False)):
            self.experts: nn.Module = TinyFused3DExperts(self.num_experts, config.hidden_size, config.moe_intermediate_size)
        else:
            self.experts = nn.ModuleList(
                [TinyMLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(self.num_experts)]
            )
        sh_inter = int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
        self.shared_expert: nn.Module | None = TinyMLP(config, intermediate_size=sh_inter) if sh_inter > 0 else None
        self.shared_expert_gate: nn.Module | None = nn.Linear(config.hidden_size, 1, bias=False) if sh_inter > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        flat_x = x.reshape(-1, orig_shape[-1])
        router_logits = self.gate(flat_x)
        if flat_x.shape[0] == 0:
            return flat_x.view(orig_shape), router_logits
        probs = torch.softmax(router_logits.to(torch.float32), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        top_w = top_w.to(x.dtype)
        expert_w = (F.one_hot(top_idx, num_classes=self.num_experts).to(x.dtype) * top_w.unsqueeze(-1)).sum(dim=1)
        if isinstance(self.experts, TinyFused3DExperts):
            x_exp = flat_x.unsqueeze(0).expand(self.num_experts, flat_x.shape[0], flat_x.shape[-1])
            gu = torch.bmm(x_exp, self.experts.gate_up_proj)
            g_p, u_p = gu.chunk(2, dim=-1)
            out = (torch.bmm(u_p * self.experts.act_fn(g_p), self.experts.down_proj) * expert_w.transpose(0, 1).unsqueeze(-1)).sum(dim=0)
        else:
            out = torch.zeros_like(flat_x)
            for e_idx, exp in enumerate(self.experts):
                out = out + exp(flat_x) * expert_w[:, e_idx : e_idx + 1]
        if self.shared_expert is not None:
            sh_o = self.shared_expert(flat_x)
            if self.shared_expert_gate is not None:
                sh_o = torch.sigmoid(self.shared_expert_gate(flat_x)) * sh_o
            out = out + sh_o.to(out.dtype)
        return out.view(orig_shape), router_logits


def compute_tiny_moe_aux_loss(
    router_logits: Sequence[torch.Tensor] | Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    num_experts: int,
    top_k: int,
    valid_mask_2d: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Sync-free concatenated Switch/Qwen3 load-balancing auxiliary loss across active MoE layers."""
    pairs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    for item in router_logits:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], torch.Tensor) and item[0].numel() > 0:
            pairs.append((item[0], item[1]))
        elif isinstance(item, torch.Tensor) and item.numel() > 0:
            pairs.append((item, valid_mask_2d))
    if not pairs or num_experts <= 0:
        return None
    dev = pairs[0][0].device
    eff_k = min(top_k, num_experts)
    sum_f = torch.zeros((eff_k, num_experts), dtype=torch.float32, device=dev)
    sum_p = torch.zeros((num_experts,), dtype=torch.float32, device=dev)
    tot_tok = torch.zeros((), dtype=torch.float32, device=dev)
    for r_l, v_mask in pairs:
        probs = torch.softmax(r_l.to(torch.float32), dim=-1)
        _, sel = torch.topk(probs, k=eff_k, dim=-1)
        mask_k = F.one_hot(sel, num_classes=num_experts).to(torch.float32)
        if v_mask is not None and v_mask.numel() == int(r_l.shape[0]):
            vm = v_mask.reshape(-1, 1).to(device=dev, dtype=torch.float32)
            sum_f = sum_f + (mask_k * vm.unsqueeze(1)).sum(dim=0)
            sum_p = sum_p + (probs * vm).sum(dim=0)
            tot_tok = tot_tok + vm.sum()
        else:
            sum_f = sum_f + mask_k.sum(dim=0)
            sum_p = sum_p + probs.sum(dim=0)
            tot_tok = tot_tok + float(int(r_l.shape[0]))
    denom = tot_tok.clamp(min=1.0)
    bar_f = sum_f / denom
    bar_p = sum_p / denom
    return ((bar_f * bar_p.unsqueeze(0)).sum() * float(num_experts)).to(pairs[0][0].dtype)


class TinyDecoderLayer(nn.Module):
    def __init__(self, config: TinyLLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.self_attn = TinyAttention(config, layer_idx)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        is_moe = (
            config.num_experts > 0
            and layer_idx not in config.mlp_only_layers
            and (layer_idx + 1) % max(1, config.decoder_sparse_step) == 0
        )
        self.mlp: nn.Module = TinyMoEMLP(config) if is_moe else TinyMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        attn_out, attn_weights = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
        hidden_states = hidden_states + attn_out
        mlp_res = self.mlp(self.post_attention_layernorm(hidden_states))
        if isinstance(mlp_res, tuple):
            mlp_out, router_logits = mlp_res
        else:
            mlp_out, router_logits = mlp_res, None
        hidden_states = hidden_states + mlp_out
        out: list[Any] = [hidden_states]
        if output_attentions:
            out.append(attn_weights)
        if output_router_logits and router_logits is not None:
            out.append(router_logits)
        return tuple(out)


class TinyLLM(nn.Module):
    """Minimal self-contained pure-text causal language model (`B >= 1` padded + GC capable)."""

    def __init__(self, config: TinyLLMConfig | None = None) -> None:
        super().__init__()
        self.config = config or TinyLLMConfig()
        self.gradient_checkpointing: bool = False
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.rotary_emb = TinyRotaryEmbedding(self.config.hidden_size // self.config.num_attention_heads)
        self.layers = nn.ModuleList([TinyDecoderLayer(self.config, i) for i in range(self.config.num_hidden_layers)])
        self.norm = nn.RMSNorm(self.config.hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self._gc_use_reentrant = bool((gradient_checkpointing_kwargs or {}).get("use_reentrant", False))
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False
        self._gc_use_reentrant = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        logits_to_keep: int | torch.Tensor = 0,
        output_router_logits: bool | None = None,
    ) -> TinyCausalLMOutput:
        do_cache = False if (self.gradient_checkpointing and self.training) else (
            self.config.use_cache if use_cache is None else use_cache
        )
        want_router = self.config.output_router_logits if output_router_logits is None else bool(output_router_logits)
        bsz, q_len = input_ids.shape
        dev = input_ids.device

        if do_cache and past_key_values is None:
            past_key_values = [None] * self.config.num_hidden_layers

        if isinstance(past_key_values, LayeredCache):
            past_seen = past_key_values.get_seq_length()
        elif isinstance(past_key_values, list) and past_key_values and past_key_values[0] is not None:
            past_seen = int(past_key_values[0][0].shape[2])
        else:
            past_seen = 0

        kv_len = past_seen + q_len
        q_valid: torch.Tensor | None = None
        mask_4d: torch.Tensor | None = None
        if attention_mask is not None and attention_mask.ndim == 2:
            full_val = attention_mask[:, -kv_len:].to(device=dev, dtype=torch.bool)
            if int(full_val.shape[1]) < kv_len:
                full_val = F.pad(full_val, (kv_len - int(full_val.shape[1]), 0), value=True)
            q_valid = full_val[:, -q_len:]
            q_idx = torch.arange(q_len, device=dev, dtype=torch.int64)[None, None, :, None]
            k_idx = torch.arange(kv_len, device=dev, dtype=torch.int64)[None, None, None, :]
            allow = (q_valid[:, None, :, None] & full_val[:, None, None, :] & (k_idx <= (past_seen + q_idx))) | (
                (~q_valid[:, None, :, None]) & (k_idx == (past_seen + q_idx))
            )
            hidden_dt = self.embed_tokens.weight.dtype
            mask_4d = torch.where(allow, torch.zeros((), dtype=hidden_dt, device=dev), torch.full((), torch.finfo(hidden_dt).min, dtype=hidden_dt, device=dev))
            if position_ids is None:
                position_ids = (full_val.to(torch.int64).cumsum(dim=1) - 1).clamp(min=0)[:, -q_len:]

        if position_ids is None:
            position_ids = torch.arange(past_seen, past_seen + q_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)

        hidden = self.embed_tokens(input_ids)
        pos_emb = self.rotary_emb(hidden, position_ids)
        all_hidden: list[torch.Tensor] | None = [] if output_hidden_states else None
        all_attns: list[torch.Tensor | None] | None = [] if output_attentions else None
        all_router: list[torch.Tensor] | None = [] if want_router else None

        for layer in self.layers:
            if all_hidden is not None:
                all_hidden.append(hidden)
            if self.gradient_checkpointing and self.training:
                out = _torch_checkpoint(
                    lambda h, pe=pos_emb, m=mask_4d, lyr=layer: lyr(
                        h, position_embeddings=pe, attention_mask=m, past_key_values=None,
                        use_cache=False, output_attentions=output_attentions, output_router_logits=want_router,
                    ),
                    hidden,
                    use_reentrant=bool(getattr(self, "_gc_use_reentrant", False)),
                )
            else:
                out = layer(
                    hidden, position_embeddings=pos_emb, attention_mask=mask_4d,
                    past_key_values=past_key_values, use_cache=do_cache,
                    output_attentions=output_attentions, output_router_logits=want_router,
                )
            hidden = out[0]
            if all_attns is not None:
                all_attns.append(out[1] if len(out) > 1 else None)
            if all_router is not None and isinstance(layer.mlp, TinyMoEMLP):
                r_idx = 2 if output_attentions else 1
                if len(out) > r_idx and out[r_idx] is not None:
                    all_router.append(out[r_idx])

        hidden = self.norm(hidden)
        if all_hidden is not None:
            all_hidden.append(hidden)
        if isinstance(logits_to_keep, torch.Tensor):
            from omnispeed.core._alignment import normalize_logits_to_keep_cold

            norm_lk = normalize_logits_to_keep_cold(logits_to_keep, bsz=bsz, orig_seq_len=q_len, device=dev)
            assert norm_lk is not None
            pos_2d, _ = norm_lk
            h_sliced = hidden.gather(1, pos_2d.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        elif logits_to_keep > 0:
            h_sliced = hidden[:, -logits_to_keep:, :]
        else:
            h_sliced = hidden
        logits = self.lm_head(h_sliced)

        aux_loss: torch.Tensor | None = None
        if all_router:
            aux_loss = compute_tiny_moe_aux_loss(
                tuple(all_router), num_experts=self.config.num_experts,
                top_k=self.config.num_experts_per_tok, valid_mask_2d=q_valid,
            )

        loss = None
        if labels is not None:
            eff_lbl = labels.masked_fill(~q_valid, -100) if q_valid is not None else labels
            shifted_full = F.pad(eff_lbl[:, 1:], (0, 1), value=-100)
            if q_valid is not None:
                shifted_full = shifted_full.masked_fill(~q_valid, -100)
            if isinstance(logits_to_keep, torch.Tensor):
                pos_2d, val_2d = norm_lk  # type: ignore[misc]
                shift_labels = shifted_full.gather(1, pos_2d).masked_fill(~val_2d, -100)
                shift_logits = logits
            elif logits_to_keep > 0:
                shift_logits = logits[:, :-1, :].contiguous() if logits_to_keep == q_len else logits
                shift_labels = (
                    shifted_full[:, :-1].contiguous()
                    if logits_to_keep == q_len
                    else shifted_full[:, -logits_to_keep:]
                )
            else:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = shifted_full[:, :-1].contiguous()
            loss = F.cross_entropy(shift_logits.reshape(-1, self.config.vocab_size), shift_labels.reshape(-1), ignore_index=-100)
            if aux_loss is not None:
                loss = loss + self.config.router_aux_loss_coef * aux_loss

        return TinyCausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if do_cache else None,
            hidden_states=tuple(all_hidden) if all_hidden is not None else None,
            attentions=tuple(all_attns) if all_attns is not None else None,
            router_logits=tuple(all_router) if all_router is not None else None,
            aux_loss=aux_loss,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 4,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        if not use_cache:
            raise UnsupportedGenerationModeError("TinyLLM.generate requires use_cache=True.")
        generated, cur_input, cache = input_ids, input_ids, past_key_values
        cur_mask = attention_mask
        for step_idx in range(max_new_tokens):
            out = self(cur_input, attention_mask=cur_mask, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            if step_idx == 0 and cur_mask is not None and int(cur_input.shape[1]) > 1:
                q_m = cur_mask[:, -cur_input.shape[1] :].to(torch.bool)
                cols = torch.arange(cur_input.shape[1], device=cur_input.device, dtype=torch.int64)[None, :].expand_as(q_m)
                last_col = torch.where(q_m, cols, torch.zeros_like(cols)).amax(dim=1, keepdim=True)
                last_logits = out.logits.gather(1, last_col[:, :, None].expand(-1, 1, out.logits.shape[-1]))
                cur_input = last_logits.argmax(dim=-1)
            else:
                cur_input = out.logits[:, -1:, :].argmax(dim=-1)
            generated = torch.cat([generated, cur_input], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, torch.ones((input_ids.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)
        return generated


__all__ = [
    "TinyAttention",
    "TinyCausalLMOutput",
    "TinyDecoderLayer",
    "TinyLLM",
    "TinyLLMConfig",
    "TinyMLP",
    "TinyMoEMLP",
    "TinyRotaryEmbedding",
    "_apply_1d_rope",
    "_rotate_1d_single",
    "compute_tiny_moe_aux_loss",
]
