# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Modular `Qwen3.5 / Qwen3.8` (`3:1 GatedDeltaNet` VL) loader for `transformers == 4.57.3`.

Layer L2 (`omnispeed.backbones`): lazy-imported inside `qwen35.py` / tests (zero top-level `transformers` import).
- Automatically yields to upstream native `transformers.models.qwen3_5` when `transformers >= 5.2` is installed.
- On `transformers == 4.57.3`, composes official `Qwen3VLVisionModel`, `Qwen3NextRMSNorm`, `Qwen3NextRMSNormGated`,
  `Qwen3NextAttention`, `Qwen3NextMLP`, and `Qwen3VLTextRotaryEmbedding` (`partial_rotary_factor=0.25`,
  `mrope_section=[11, 11, 10]`) with the 4-matrix `Qwen3_5GatedDeltaNet` (`in_proj_qkv / z / a / b`) so
  official `Qwen3.5-0.8B / 2B / 4B / 9B` and `Qwen3.8-27B` safetensors load directly with zero weight conversion.

Provenance: Original compatibility bridge for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.core._gdn_math import (
    causal_conv1d_prefill_ref,
    causal_conv1d_step_ref,
    chunk_gated_delta_rule_ref,
    compute_gdn_gates,
    recurrent_gated_delta_step_ref,
)
from omnispeed.core._recurrent_cache import RecurrentLayerState
from omnispeed.core.state import LayeredCache

_CACHE_CLS: dict[str, Any] = {}


def get_qwen35_classes() -> dict[str, Any]:
    """Return `{'Config', 'TextConfig', 'ForConditionalGeneration', 'Model', 'TextModel', 'GatedDeltaNet', 'is_native'}`."""
    if _CACHE_CLS:
        return _CACHE_CLS

    try:
        from transformers.models.qwen3_5 import configuration_qwen3_5 as nat_cfg  # type: ignore[import-not-found]
        from transformers.models.qwen3_5 import modeling_qwen3_5 as nat_mod  # type: ignore[import-not-found]

        _CACHE_CLS.update(
            {
                "Config": nat_cfg.Qwen3_5Config,
                "TextConfig": nat_cfg.Qwen3_5TextConfig,
                "ForConditionalGeneration": nat_mod.Qwen3_5ForConditionalGeneration,
                "Model": nat_mod.Qwen3_5Model,
                "TextModel": nat_mod.Qwen3_5TextModel,
                "GatedDeltaNet": nat_mod.Qwen3_5GatedDeltaNet,
                "apply_rotary_pos_emb": nat_mod.apply_rotary_pos_emb,
                "apply_rotary_pos_emb_vision": nat_mod.apply_rotary_pos_emb_vision,
                "ALL_ATTENTION_FUNCTIONS": nat_mod.ALL_ATTENTION_FUNCTIONS,
                "eager_attention_forward": nat_mod.eager_attention_forward,
                "is_native": True,
            }
        )
        return _CACHE_CLS
    except ImportError:
        pass

    from transformers.configuration_utils import PretrainedConfig
    from transformers.generation import GenerationMixin
    from transformers.modeling_flash_attention_utils import is_flash_attn_greater_or_equal_2_10
    from transformers.modeling_layers import GradientCheckpointingLayer
    from transformers.modeling_outputs import BaseModelOutputWithPast
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.qwen3_next import modeling_qwen3_next as q3n
    from transformers.models.qwen3_vl import configuration_qwen3_vl as q3vl_cfg
    from transformers.models.qwen3_vl import modeling_qwen3_vl as q3vl

    class Qwen3_5TextConfig(PretrainedConfig):
        model_type = "qwen3_5_text"

        def __init__(
            self,
            vocab_size: int = 248320,
            hidden_size: int = 1024,
            intermediate_size: int = 3584,
            num_hidden_layers: int = 24,
            num_attention_heads: int = 8,
            num_key_value_heads: int = 2,
            head_dim: int = 256,
            hidden_act: str = "silu",
            max_position_embeddings: int = 262144,
            initializer_range: float = 0.02,
            rms_norm_eps: float = 1e-6,
            use_cache: bool = True,
            tie_word_embeddings: bool = True,
            attention_bias: bool = False,
            attention_dropout: float = 0.0,
            attn_output_gate: bool = True,
            linear_conv_kernel_dim: int = 4,
            linear_key_head_dim: int = 128,
            linear_value_head_dim: int = 128,
            linear_num_key_heads: int = 16,
            linear_num_value_heads: int = 16,
            full_attention_interval: int = 4,
            layer_types: list[str] | None = None,
            rope_parameters: dict[str, Any] | None = None,
            rope_scaling: dict[str, Any] | None = None,
            rope_theta: float | None = None,
            partial_rotary_factor: float | None = None,
            sliding_window: int | None = None,
            mlp_only_layers: list[int] | None = None,
            mtp_num_hidden_layers: int = 0,
            **kwargs: Any,
        ) -> None:
            r_params = dict(rope_parameters or rope_scaling or {})
            self.vocab_size = int(vocab_size)
            self.hidden_size = int(hidden_size)
            self.intermediate_size = int(intermediate_size)
            self.num_hidden_layers = int(num_hidden_layers)
            self.num_attention_heads = int(num_attention_heads)
            self.num_key_value_heads = int(num_key_value_heads)
            self.head_dim = int(head_dim)
            self.hidden_act = hidden_act
            self.max_position_embeddings = int(max_position_embeddings)
            self.initializer_range = float(initializer_range)
            self.rms_norm_eps = float(rms_norm_eps)
            self.use_cache = bool(use_cache)
            self.attention_bias = bool(attention_bias)
            self.attention_dropout = float(attention_dropout)
            self.attn_output_gate = bool(attn_output_gate)
            self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
            self.linear_key_head_dim = int(linear_key_head_dim)
            self.linear_value_head_dim = int(linear_value_head_dim)
            self.linear_num_key_heads = int(linear_num_key_heads)
            self.linear_num_value_heads = int(linear_num_value_heads)
            self.full_attention_interval = int(full_attention_interval)
            self.sliding_window = sliding_window
            self.mlp_only_layers = list(mlp_only_layers or [])
            self.mtp_num_hidden_layers = int(mtp_num_hidden_layers)
            self.rope_theta = float(
                rope_theta if rope_theta is not None else r_params.get("rope_theta", 10_000_000.0)
            )
            self.partial_rotary_factor = float(
                partial_rotary_factor
                if partial_rotary_factor is not None
                else r_params.get("partial_rotary_factor", 0.25)
            )
            self.rope_parameters = r_params
            self.rope_scaling = {
                "rope_type": str(r_params.get("rope_type", "default")),
                "mrope_interleaved": bool(r_params.get("mrope_interleaved", True)),
                "mrope_section": list(r_params.get("mrope_section", [11, 11, 10])),
            }
            if layer_types is None:
                self.layer_types = [
                    "full_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"
                    for i in range(self.num_hidden_layers)
                ]
            else:
                self.layer_types = list(layer_types)
            # Qwen3NextMLP compatibility aliases:
            self.moe_intermediate_size = self.intermediate_size
            super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    class Qwen3_5Config(PretrainedConfig):
        model_type = "qwen3_5"
        sub_configs = {"vision_config": q3vl_cfg.Qwen3VLVisionConfig, "text_config": Qwen3_5TextConfig}

        def __init__(
            self,
            text_config: dict[str, Any] | Qwen3_5TextConfig | None = None,
            vision_config: dict[str, Any] | Any = None,
            image_token_id: int = 248056,
            video_token_id: int = 248057,
            vision_start_token_id: int = 248053,
            vision_end_token_id: int = 248054,
            tie_word_embeddings: bool = True,
            **kwargs: Any,
        ) -> None:
            if isinstance(vision_config, dict):
                v_dict = {k: v for k, v in vision_config.items() if k != "model_type"}
                self.vision_config = q3vl_cfg.Qwen3VLVisionConfig(**v_dict)
            elif vision_config is None:
                self.vision_config = q3vl_cfg.Qwen3VLVisionConfig(deepstack_visual_indexes=[])
            else:
                self.vision_config = vision_config

            if isinstance(text_config, dict):
                t_dict = {k: v for k, v in text_config.items() if k != "model_type"}
                self.text_config = Qwen3_5TextConfig(**t_dict)
            elif text_config is None:
                self.text_config = Qwen3_5TextConfig()
            else:
                self.text_config = text_config

            self.image_token_id = int(image_token_id)
            self.video_token_id = int(video_token_id)
            self.vision_start_token_id = int(vision_start_token_id)
            self.vision_end_token_id = int(vision_end_token_id)
            super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    class Qwen3_5GatedDeltaNet(nn.Module):
        """4-matrix `Qwen3.5 / Qwen3.8` `GatedDeltaNet` (`in_proj_qkv / z / a / b` + `conv1d` + `RMSNormGated`)."""

        def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
            super().__init__()
            self.hidden_size = config.hidden_size
            self.num_v_heads = config.linear_num_value_heads
            self.num_k_heads = config.linear_num_key_heads
            self.head_k_dim = config.linear_key_head_dim
            self.head_v_dim = config.linear_value_head_dim
            self.key_dim = self.head_k_dim * self.num_k_heads
            self.value_dim = self.head_v_dim * self.num_v_heads
            self.conv_kernel_size = config.linear_conv_kernel_dim
            self.layer_idx = int(layer_idx)
            self.conv_dim = self.key_dim * 2 + self.value_dim

            self.conv1d = nn.Conv1d(
                in_channels=self.conv_dim,
                out_channels=self.conv_dim,
                bias=False,
                kernel_size=self.conv_kernel_size,
                groups=self.conv_dim,
                padding=self.conv_kernel_size - 1,
            )
            self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
            self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
            self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
            self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
            self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
            self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
            self.norm = q3n.Qwen3NextRMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
            self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        def forward(
            self,
            hidden_states: torch.Tensor,
            cache_params: Any = None,
            cache_position: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del cache_position
            bsz, seq_len, _ = hidden_states.shape
            dev = hidden_states.device
            dt = hidden_states.dtype

            valid_2d: torch.Tensor | None = None
            sample_lens: torch.Tensor | None = None
            if attention_mask is not None and attention_mask.ndim == 2 and tuple(attention_mask.shape) == (bsz, seq_len):
                valid_2d = attention_mask.to(device=dev, dtype=torch.bool)
                if bool((~valid_2d).any()):  # check_public: allow-cold-sync
                    # Native baseline left/right padding compaction so unmounted model matches exact causal state:
                    sample_lens = valid_2d.to(torch.int64).sum(dim=1)
                    l_max = int(sample_lens.max().item())  # check_public: allow-cold-sync
                    if l_max == 0:
                        return torch.zeros_like(hidden_states)
                    idx_2d = torch.argsort((~valid_2d).to(torch.uint8), dim=1, stable=True)[:, :l_max]
                    h_work = hidden_states.gather(1, idx_2d.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1]))
                    comp_mask = torch.arange(l_max, device=dev, dtype=torch.int64)[None, :] < sample_lens[:, None]
                else:
                    h_work = hidden_states
                    idx_2d = None
                    comp_mask = None
                    sample_lens = None
                    l_max = seq_len
            else:
                h_work = hidden_states
                idx_2d = None
                comp_mask = None
                l_max = seq_len

            init_conv: torch.Tensor | None = None
            init_rec: torch.Tensor | None = None
            if isinstance(cache_params, LayeredCache):
                rec_st = cache_params.get_recurrent_state(self.layer_idx)
                if rec_st is not None and rec_st.initialized:
                    init_conv = rec_st.conv_state
                    init_rec = rec_st.recurrent_state
            elif isinstance(cache_params, dict):
                init_conv = cache_params.get(("conv", self.layer_idx))
                init_rec = cache_params.get(("rec", self.layer_idx))
            elif cache_params is not None:
                ext_rec = getattr(cache_params, "_qwen35_rec", None)
                if isinstance(ext_rec, dict) and self.layer_idx in ext_rec:
                    init_conv, init_rec = ext_rec[self.layer_idx]

            mixed_qkv = self.in_proj_qkv(h_work)
            z = self.in_proj_z(h_work).view(bsz, l_max, self.num_v_heads, self.head_v_dim)
            b = self.in_proj_b(h_work)
            a = self.in_proj_a(h_work)

            qkv_bcl = mixed_qkv.transpose(1, 2)
            if l_max == 1 and comp_mask is None and init_conv is not None:
                qkv_conv, next_conv = causal_conv1d_step_ref(qkv_bcl, init_conv, self.conv1d.weight, self.conv1d.bias, apply_silu=True)
            else:
                qkv_conv, next_conv = causal_conv1d_prefill_ref(
                    qkv_bcl, self.conv1d.weight, self.conv1d.bias,
                    init_conv_state=init_conv, sample_valid_lens=sample_lens, apply_silu=True,
                )

            q_r, k_r, v_r = torch.split(qkv_conv.transpose(1, 2), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q_r.view(bsz, l_max, self.num_k_heads, self.head_k_dim)
            k = k_r.view(bsz, l_max, self.num_k_heads, self.head_k_dim)
            v = v_r.view(bsz, l_max, self.num_v_heads, self.head_v_dim)
            g_ratio = self.num_v_heads // self.num_k_heads
            if g_ratio > 1:
                q = q.repeat_interleave(g_ratio, dim=2)
                k = k.repeat_interleave(g_ratio, dim=2)

            g, beta = compute_gdn_gates(a, b, self.A_log, self.dt_bias)
            need_st = cache_params is not None
            if l_max == 1 and comp_mask is None:
                core_out, next_rec = recurrent_gated_delta_step_ref(
                    q, k, v, g, beta, init_rec, output_final_state=need_st, use_qk_l2norm=True
                )
            else:
                core_out, next_rec = chunk_gated_delta_rule_ref(
                    q, k, v, g, beta, initial_state=init_rec, output_final_state=need_st,
                    use_qk_l2norm=True, active_mask_2d=comp_mask,
                )

            if need_st and next_rec is not None:
                if isinstance(cache_params, LayeredCache):
                    cache_params.set_recurrent_state(self.layer_idx, next_conv, next_rec)
                elif isinstance(cache_params, dict):
                    cache_params[("conv", self.layer_idx)] = next_conv
                    cache_params[("rec", self.layer_idx)] = next_rec
                elif cache_params is not None:
                    ext_rec = getattr(cache_params, "_qwen35_rec", None)
                    if not isinstance(ext_rec, dict):
                        ext_rec = {}
                        setattr(cache_params, "_qwen35_rec", ext_rec)
                    ext_rec[self.layer_idx] = (next_conv, next_rec)

            core_norm = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).view(
                bsz, l_max, self.value_dim
            )
            if comp_mask is not None:
                core_norm = torch.where(comp_mask.unsqueeze(-1), core_norm, torch.zeros_like(core_norm))
            out_work = self.out_proj(core_norm)
            if idx_2d is None:
                return out_work
            return torch.zeros((bsz, seq_len, hidden_states.shape[-1]), dtype=dt, device=dev).scatter_add(
                1, idx_2d.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1]), out_work
            )

    class Qwen3_5TextDecoderLayer(GradientCheckpointingLayer):
        def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
            super().__init__()
            self.hidden_size = config.hidden_size
            self.layer_type = config.layer_types[layer_idx]
            self.attention_type = self.layer_type
            if self.layer_type == "linear_attention":
                self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
            else:
                self.self_attn = q3n.Qwen3NextAttention(config, layer_idx)  # type: ignore[arg-type]
                self.self_attn._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()
            self.mlp = q3n.Qwen3NextMLP(config, intermediate_size=config.intermediate_size)  # type: ignore[arg-type]
            self.input_layernorm = q3n.Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_attention_layernorm = q3n.Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            cache_position: torch.Tensor | None = None,
            use_cache: bool | None = False,
            **kwargs: Any,
        ) -> torch.Tensor:
            del position_ids
            residual = hidden_states
            normed = self.input_layernorm(hidden_states)
            if self.layer_type == "linear_attention":
                attn_out = self.linear_attn(
                    hidden_states=normed,
                    cache_params=past_key_values if use_cache else None,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
                )
            else:
                assert position_embeddings is not None
                attn_out, _ = self.self_attn(
                    hidden_states=normed,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values if use_cache else None,
                    cache_position=cache_position,
                    **kwargs,
                )
            hidden_states = residual + attn_out
            return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))

    class Qwen3_5PreTrainedModel(PreTrainedModel):
        config_class = Qwen3_5Config
        base_model_prefix = "model"
        supports_gradient_checkpointing = True
        _no_split_modules = ["Qwen3_5TextDecoderLayer", "Qwen3VLVisionBlock"]
        _skip_keys_device_placement = "past_key_values"
        _supports_flash_attn = True
        _supports_sdpa = True
        _keys_to_ignore_on_load_unexpected = [r"^mtp\."]

    class Qwen3_5TextModel(Qwen3_5PreTrainedModel):
        config_class = Qwen3_5TextConfig

        def __init__(self, config: Qwen3_5TextConfig) -> None:
            super().__init__(config)
            self.padding_idx = config.pad_token_id
            self.vocab_size = config.vocab_size
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
            self.layers = nn.ModuleList([Qwen3_5TextDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
            self.norm = q3n.Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.rotary_emb = q3vl.Qwen3VLTextRotaryEmbedding(config=config)  # type: ignore[arg-type]
            self.gradient_checkpointing = False
            self.post_init()

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def set_input_embeddings(self, value: nn.Module) -> None:
            self.embed_tokens = value  # type: ignore[assignment]

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            use_cache: bool | None = None,
            cache_position: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> BaseModelOutputWithPast:
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            bsz, q_len, _ = inputs_embeds.shape
            dev = inputs_embeds.device

            do_cache = self.config.use_cache if use_cache is None else bool(use_cache)
            if do_cache and past_key_values is None:
                from omnispeed.backbones._hf_cache import _HFLayeredCache

                st_types = tuple(
                    "recurrent_conv_state" if lt == "linear_attention" else "token_kv_cache"
                    for lt in self.config.layer_types
                )
                rt_act = self.__dict__.get("_omnispeed_runtime")
                kvq_s = rt_act.plan.kv_quant_specs() if (rt_act is not None and hasattr(rt_act.plan, "kv_quant_specs")) else None
                past_key_values = _HFLayeredCache(layer_state_types=st_types, kv_quant_specs=kvq_s)

            full_idx = next((i for i, lt in enumerate(self.config.layer_types) if lt != "linear_attention"), 0)
            if past_key_values is None:
                past_seen = 0
            elif isinstance(past_key_values, LayeredCache):
                past_seen = past_key_values.get_seq_length()
            else:
                past_seen = past_key_values.get_seq_length(full_idx)
            if cache_position is None:
                cache_position = torch.arange(past_seen, past_seen + q_len, device=dev, dtype=torch.int64)
            if position_ids is None:
                position_ids = cache_position.view(1, 1, -1).expand(3, bsz, -1)
            elif position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0).expand(3, bsz, -1)
            elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
                position_ids = position_ids[1:]

            from omnispeed.backbones.spec import build_causal_mask, parse_padded_attention_mask

            q_val_2d, _, sc_tup, has_pad = parse_padded_attention_mask(
                attention_mask, batch_size=bsz, raw_q_len=q_len, device=dev, phase=("decode" if q_len == 1 and past_seen > 0 else "prefill")
            )
            prev_hint = (
                past_key_values.set_step_valid_hint(q_val_2d if has_pad else None, sc_tup if has_pad else None)
                if isinstance(past_key_values, LayeredCache)
                else None
            )
            lin_mask = q_val_2d if has_pad else None
            full_mask = build_causal_mask(
                past_key_values=past_key_values, layer_idx=full_idx, q_len=q_len, batch_size=bsz,
                dtype=inputs_embeds.dtype, device=dev,
                attn_impl=getattr(self.config, "_attn_implementation", "eager"),
                q_valid_mask=q_val_2d,
            )

            pos_emb = self.rotary_emb(inputs_embeds, position_ids)
            h = inputs_embeds
            for dec in self.layers:
                m_l = lin_mask if dec.layer_type == "linear_attention" else full_mask
                if self.gradient_checkpointing and self.training:
                    h = self._gradient_checkpointing_func(
                        dec.__call__, h, pos_emb, m_l, position_ids, past_key_values, cache_position, do_cache
                    )
                else:
                    h = dec(
                        h, position_embeddings=pos_emb, attention_mask=m_l, position_ids=position_ids,
                        past_key_values=past_key_values, cache_position=cache_position, use_cache=do_cache, **kwargs,
                    )
            h = self.norm(h)
            if do_cache and isinstance(past_key_values, LayeredCache):
                past_key_values.restore_step_valid_hint(prev_hint)
                past_key_values.advance_logical_clock(q_len)
            return BaseModelOutputWithPast(last_hidden_state=h, past_key_values=past_key_values if do_cache else None)

    class Qwen3_5Model(Qwen3_5PreTrainedModel):
        config_class = Qwen3_5Config

        def __init__(self, config: Qwen3_5Config) -> None:
            super().__init__(config)
            self.visual = q3vl.Qwen3VLVisionModel._from_config(config.vision_config)
            self.language_model = Qwen3_5TextModel._from_config(config.text_config)
            self.rope_deltas: torch.Tensor | None = None
            self.post_init()

        def get_input_embeddings(self) -> nn.Module:
            return self.language_model.get_input_embeddings()

        def set_input_embeddings(self, value: nn.Module) -> None:
            self.language_model.set_input_embeddings(value)

        get_rope_index: Callable[..., Any] = q3vl.Qwen3VLModel.get_rope_index
        get_image_features: Callable[..., Any] = q3vl.Qwen3VLModel.get_image_features
        get_video_features: Callable[..., Any] = q3vl.Qwen3VLModel.get_video_features
        get_placeholder_mask: Callable[..., Any] = q3vl.Qwen3VLModel.get_placeholder_mask

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            video_grid_thw: torch.Tensor | None = None,
            cache_position: torch.Tensor | None = None,
            use_cache: bool | None = None,
            **kwargs: Any,
        ) -> Any:
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)

            if pixel_values is not None:
                img_embeds, _ = self.get_image_features(pixel_values, image_grid_thw)
                img_cat = torch.cat(img_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
                img_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=img_cat)
                inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_cat)

            if pixel_values_videos is not None:
                vid_embeds, _ = self.get_video_features(pixel_values_videos, video_grid_thw)
                vid_cat = torch.cat(vid_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
                _, vid_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=vid_cat)
                inputs_embeds = inputs_embeds.masked_scatter(vid_mask, vid_cat)

            if position_ids is None:
                full_idx = next((i for i, lt in enumerate(self.config.text_config.layer_types) if lt != "linear_attention"), 0)
                if past_key_values is None:
                    past_seen = 0
                elif isinstance(past_key_values, LayeredCache):
                    past_seen = past_key_values.get_seq_length()
                else:
                    past_seen = past_key_values.get_seq_length(full_idx)
                if past_seen == 0 or self.rope_deltas is None:
                    position_ids, r_deltas = self.get_rope_index(
                        input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, attention_mask=attention_mask
                    )
                    self.rope_deltas = r_deltas
                    if isinstance(past_key_values, LayeredCache):
                        past_key_values.rope_deltas = r_deltas
                else:
                    bsz, q_len = inputs_embeds.shape[:2]
                    dev = inputs_embeds.device
                    r_d = (
                        past_key_values.rope_deltas
                        if (isinstance(past_key_values, LayeredCache) and past_key_values.rope_deltas is not None)
                        else self.rope_deltas
                    )
                    base = torch.arange(q_len, device=dev, dtype=torch.int64).view(1, 1, -1).expand(3, bsz, -1)
                    position_ids = base + (past_seen + r_d.to(dev)).view(1, bsz, 1)

            out = self.language_model(
                input_ids=None, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                use_cache=use_cache, cache_position=cache_position, **kwargs,
            )
            return q3vl.Qwen3VLModelOutputWithPast(
                last_hidden_state=out.last_hidden_state,
                past_key_values=out.past_key_values,
                rope_deltas=self.rope_deltas,
            )

    class Qwen3_5ForConditionalGeneration(Qwen3_5PreTrainedModel, GenerationMixin):
        _tied_weights_keys = ["lm_head.weight"]
        config_class = Qwen3_5Config

        def __init__(self, config: Qwen3_5Config) -> None:
            super().__init__(config)
            self.model = Qwen3_5Model(config)
            self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
            self.post_init()

        def get_input_embeddings(self) -> nn.Module:
            return self.model.get_input_embeddings()

        def set_input_embeddings(self, value: nn.Module) -> None:
            self.model.set_input_embeddings(value)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
            self.lm_head = new_embeddings  # type: ignore[assignment]

        _get_image_nums_and_video_nums: Callable[..., Any] = q3vl.Qwen3VLForConditionalGeneration._get_image_nums_and_video_nums
        _expand_inputs_for_generation: Callable[..., Any] = q3vl.Qwen3VLForConditionalGeneration._expand_inputs_for_generation

        def _prepare_cache_for_generation(
            self,
            generation_config: Any,
            model_kwargs: dict[str, Any],
            *args: Any,
            **kwargs: Any,
        ) -> None:
            del args, kwargs
            if not getattr(generation_config, "use_cache", True) or model_kwargs.get("use_cache") is False:
                return
            if model_kwargs.get("past_key_values") is None:
                from omnispeed.backbones._hf_cache import _HFLayeredCache

                st_types = tuple(
                    "recurrent_conv_state" if lt == "linear_attention" else "token_kv_cache"
                    for lt in self.config.text_config.layer_types
                )
                rt_act = self.__dict__.get("_omnispeed_runtime")
                kvq_s = rt_act.plan.kv_quant_specs() if (rt_act is not None and hasattr(rt_act.plan, "kv_quant_specs")) else None
                model_kwargs["past_key_values"] = _HFLayeredCache(layer_state_types=st_types, kv_quant_specs=kvq_s)

        def prepare_inputs_for_generation(
            self,
            input_ids: torch.Tensor,
            past_key_values: Any = None,
            attention_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            cache_position: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = True,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            video_grid_thw: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            model_inputs = super().prepare_inputs_for_generation(
                input_ids,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                cache_position=cache_position,
                position_ids=position_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                use_cache=use_cache,
                **kwargs,
            )
            model_inputs["position_ids"] = None
            is_decode_step = (
                past_key_values.get_seq_length() > 0
                if isinstance(past_key_values, LayeredCache)
                else (cache_position is not None and int(cache_position[0]) != 0)  # check_public: allow-cold-sync
            )
            if is_decode_step:
                model_inputs["pixel_values"] = None
                model_inputs["pixel_values_videos"] = None
            return model_inputs

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            video_grid_thw: torch.Tensor | None = None,
            cache_position: torch.Tensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs: Any,
        ) -> Any:
            outputs = self.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                cache_position=cache_position, use_cache=use_cache,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states, **kwargs,
            )
            hidden_states = outputs[0]
            slice_idx = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(hidden_states[:, slice_idx, :])
            loss = None
            if labels is not None:
                loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size)
            return q3vl.Qwen3VLCausalLMOutputWithPast(
                loss=loss, logits=logits, past_key_values=outputs.past_key_values, rope_deltas=outputs.rope_deltas
            )

    if "qwen3_5" not in CONFIG_MAPPING:
        CONFIG_MAPPING.register("qwen3_5", Qwen3_5Config)
    if "qwen3_5_text" not in CONFIG_MAPPING:
        CONFIG_MAPPING.register("qwen3_5_text", Qwen3_5TextConfig)

    _CACHE_CLS.update(
        {
            "Config": Qwen3_5Config,
            "TextConfig": Qwen3_5TextConfig,
            "ForConditionalGeneration": Qwen3_5ForConditionalGeneration,
            "Model": Qwen3_5Model,
            "TextModel": Qwen3_5TextModel,
            "GatedDeltaNet": Qwen3_5GatedDeltaNet,
            "apply_rotary_pos_emb": q3n.apply_rotary_pos_emb,
            "apply_rotary_pos_emb_vision": q3vl.apply_rotary_pos_emb_vision,
            "ALL_ATTENTION_FUNCTIONS": ALL_ATTENTION_FUNCTIONS,
            "eager_attention_forward": q3vl.eager_attention_forward,
            "is_native": False,
        }
    )
    return _CACHE_CLS


__all__ = ["get_qwen35_classes"]
