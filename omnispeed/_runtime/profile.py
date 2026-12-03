# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lowering `ExecutionPlan + ModelSpec + ExecutionRecord` to `ProfileSpec` & 3-way speedup attribution.

Layer L4 (`omnispeed._runtime.profile`): serializable workload-to-kernel descriptor builder consumed by
`omnispeed profile --simulate` (`Uni³Sim` subprocess bridge) and `omnispeed profile --compare` attribution.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from omnispeed._runtime.plan import ExecutionPlan
from omnispeed._runtime.records import ExecutionRecord
from omnispeed._runtime.flop_ops import kv_quant_bytes_per_elem, moe_ffn_op
from omnispeed.core.types import IndexSelection, Quant, Replace, Skip


def _cfg_int(cfg: Mapping[str, Any], key: str, default: int) -> int:
    if key in cfg and cfg[key] is not None:
        return int(cfg[key])
    for sub_k in ("text_config", "thinker_config", "llm_config"):
        sub = cfg.get(sub_k)
        if isinstance(sub, Mapping):
            if key in sub and sub[key] is not None:
                return int(sub[key])
            nested = sub.get("text_config")
            if isinstance(nested, Mapping) and key in nested and nested[key] is not None:
                return int(nested[key])
    return int(default)


def to_profile_spec(
    plan: ExecutionPlan,
    config_dict: Mapping[str, Any],
    *,
    seq_len: int = 128,
    max_new_tokens: int = 8,
    batch_size: int = 1,
    records: Sequence[ExecutionRecord | Mapping[str, Any]] | None = None,
    fuse_projections: bool = True,
    decode_graph: bool = False,
    dtype: str = "bf16",
    prefill_tokens_override: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Lower `ExecutionPlan` + `config_dict` (+ optional `ExecutionRecord`s) into a JSON-serializable `ProfileSpec`."""
    spec = plan.spec
    bsz = max(1, int(batch_size))
    p_seq = max(1, int(seq_len))
    dec_steps = max(0, int(max_new_tokens) - 1)
    dtype_bytes = 2 if dtype in ("bf16", "fp16") else 4

    num_layers = int(spec.components["llm"].num_layers) if "llm" in spec.components else len(spec.layer_schemas)
    default_hidden = (
        int(spec.layer_schemas[0].num_heads * spec.layer_schemas[0].head_dim)
        if spec.layer_schemas
        else 0
    )
    hidden_size = _cfg_int(config_dict, "hidden_size", default_hidden)
    if hidden_size <= 0:
        from omnispeed.core.types import ConfigValidationError

        raise ConfigValidationError(
            "to_profile_spec() requires positive 'hidden_size' in config_dict or ModelSpec.layer_schemas."
        )
    inter_default = (
        int(spec.ffn_schemas[0].dense_inter_size)
        if spec.ffn_schemas and spec.ffn_schemas[0].dense_inter_size > 0
        else hidden_size * 4
    )
    inter_size = _cfg_int(config_dict, "intermediate_size", inter_default)
    meta_vocab = int(spec.components["llm"].get_meta("vocab_size", 0)) if "llm" in spec.components else 0
    vocab_size = _cfg_int(config_dict, "vocab_size", meta_vocab)

    # Extract phase-aware (`prefill` vs `decode`) static & declared effects per layer from `ExecutionPlan`:
    block_skip_by_ph: dict[str, set[int]] = {"prefill": set(), "decode": set()}
    attn_skip_by_ph: dict[str, set[int]] = {"prefill": set(), "decode": set()}
    ffn_skip_by_ph: dict[str, set[int]] = {"prefill": set(), "decode": set()}
    quant_projs: set[str] = set()
    kv_quant_by_layer: dict[int, tuple[int, int]] = {}
    moe_drop_experts_by_ph: dict[str, dict[int, set[int]]] = {"prefill": {}, "decode": {}}
    moe_topk_by_ph: dict[str, dict[int, int]] = {"prefill": {}, "decode": {}}
    low_rank_by_ph: dict[str, dict[int, tuple[int, str]]] = {"prefill": {}, "decode": {}}
    mwop_ffn_drop_by_ph: dict[str, dict[int, set[int]]] = {"prefill": {}, "decode": {}}
    window_kv_cap_by_ph: dict[str, dict[int, int]] = {"prefill": {}, "decode": {}}
    snapkv_cap: dict[int, int] = {}
    index_sel_cap_by_ph: dict[str, dict[int, int]] = {"prefill": {}, "decode": {}}
    token_prune_ratios: dict[int, float] = {}
    restore_layers: dict[int, int] = {}

    # Parse recipe_dump for dynamic pruner ratios (`keep_ratio` / `keep_tokens` / `max_capacity_prompt`):
    comp_meta: dict[int, Mapping[str, Any]] = {i: d for i, d in enumerate(plan.recipe_dump)}

    for entry in plan.entries:
        b = entry.binding
        s_sp = spec.sites.get(b.site)
        if s_sp is None or s_sp.component != "llm" or s_sp.layer_idx is None:
            continue
        l_idx = int(s_sp.layer_idx)
        c_dict = comp_meta.get(entry.compressor_idx, {})
        m_name = str(c_dict.get("method", ""))
        act_phs = tuple(ph for ph in ("prefill", "decode") if ph in b.phases)

        for st in b.static_actions:
            if isinstance(st, Skip):
                is_whole = (
                    st.region.token_scope == "all"
                    and st.region.heads == "all"
                    and st.region.channels == "all"
                    and st.region.experts is None
                    and st.region.query_scope is None
                    and st.region.kv_scope == "all"
                )
                if is_whole:
                    for ph in act_phs:
                        if st.region.target == "block":
                            block_skip_by_ph[ph].add(l_idx)
                        elif st.region.target == "attn":
                            attn_skip_by_ph[ph].add(l_idx)
                        elif st.region.target == "ffn":
                            ffn_skip_by_ph[ph].add(l_idx)
                elif st.region.target == "ffn" and isinstance(st.region.experts, tuple):
                    from omnispeed.core.modality import is_non_decode_scope

                    for ph in act_phs:
                        if ph == "decode" and is_non_decode_scope(st.region.token_scope):
                            continue
                        moe_drop_experts_by_ph[ph].setdefault(l_idx, set()).update(int(ex) for ex in st.region.experts)
                elif st.region.target == "ffn" and isinstance(st.region.channels, tuple) and inter_size > 0:
                    from omnispeed.core.modality import is_non_decode_scope

                    for ph in act_phs:
                        if ph == "decode" and is_non_decode_scope(st.region.token_scope):
                            continue
                        mwop_ffn_drop_by_ph[ph].setdefault(l_idx, set()).update(int(ch) for ch in st.region.channels)
                elif isinstance(st.region.kv_scope, IndexSelection):
                    for ph in act_phs:
                        index_sel_cap_by_ph[ph][l_idx] = max(1, int(st.region.kv_scope.capacity))
            elif isinstance(st, Replace):
                p_map = dict(st.params)
                if st.variant == "moe_topk" and s_sp.kind == "ffn":
                    from omnispeed.core.modality import is_non_decode_scope

                    tk_v = int(p_map.get("top_k", 1))
                    for ph in act_phs:
                        if ph == "decode" and is_non_decode_scope(st.region.token_scope):
                            continue
                        prev_tk = moe_topk_by_ph[ph].get(l_idx)
                        moe_topk_by_ph[ph][l_idx] = min(prev_tk, tk_v) if prev_tk is not None else tk_v
                elif st.replace_kind == "operator_replace" and s_sp.kind == "ffn":
                    from omnispeed.core.modality import is_non_decode_scope

                    r_val = int(p_map.get("rank") or max(16, int(round(min(hidden_size, inter_size) * float(p_map.get("rank_ratio") or 0.5)))))
                    f_mode = str(p_map.get("factor_mode", "per_proj"))
                    for ph in act_phs:
                        if ph == "decode" and is_non_decode_scope(st.region.token_scope):
                            continue
                        low_rank_by_ph[ph][l_idx] = (r_val, f_mode)
                elif st.replace_kind == "pattern_replace":
                    w_sz = int(p_map.get("window_size", p_seq)) + int(p_map.get("sink_size", 0))
                    for ph in act_phs:
                        window_kv_cap_by_ph[ph][l_idx] = max(1, w_sz)
            elif isinstance(st, Quant) and st.target_kind == "kv_cache":
                kv_quant_by_layer[l_idx] = (int(st.bits), int(st.group_size or 32))
            elif isinstance(st, Quant) and st.target_kind == "weight":
                st_p = st.projections
                for p_k, p_sp in spec.projections.items():
                    if not (p_k.startswith(f"llm.layer.{l_idx}.") and p_sp.quantizable):
                        continue
                    sfx_s = p_k[len(f"llm.layer.{l_idx}.") :]
                    if st_p == "all" or sfx_s in st_p or sfx_s.split(".")[-1] in st_p:
                        quant_projs.add(p_k)

        for eff in b.declared_effects:
            if eff.action_kind == "token_prune" and "prefill" in b.phases:
                if eff.is_restore and eff.restore_from_site and eff.restore_from_site in spec.sites:
                    src_l = spec.sites[eff.restore_from_site].layer_idx
                    if src_l is not None:
                        restore_layers[l_idx] = int(src_l)
                else:
                    kr = c_dict.get("keep_ratio")
                    kt = c_dict.get("keep_tokens")
                    if kr is not None:
                        token_prune_ratios[l_idx] = min(1.0, max(0.05, float(kr)))
                    elif kt is not None:
                        token_prune_ratios[l_idx] = min(1.0, max(1.0 / p_seq, float(kt) / float(p_seq)))
                    else:
                        token_prune_ratios[l_idx] = 0.5
            elif eff.action_kind == "kv_prune" or m_name == "snapkv":
                cap = c_dict.get("max_capacity_prompt")
                kr_kv = c_dict.get("keep_ratio")
                if cap is not None:
                    snapkv_cap[l_idx] = max(1, int(cap))
                elif kr_kv is not None:
                    snapkv_cap[l_idx] = max(1, int(round(p_seq * float(kr_kv))))
            elif eff.uses_kv_scope and "dycoke" in m_name.lower():
                for ph in act_phs:
                    index_sel_cap_by_ph[ph][l_idx] = max(16, p_seq // 2)

    # Also capture `WeightQuantCompressor` from `recipe_dump` (Stage-30 weight quantizer declares empty runtime bindings):
    for c_d in plan.recipe_dump:
        if c_d.get("method") == "weight_quant":
            raw_layers = c_d.get("layers")
            tgt_layers = (
                range(num_layers)
                if (raw_layers is None or raw_layers == "all")
                else [int(x) for x in raw_layers]
            )
            raw_projs = c_d.get("projections", "all")
            for l_i in tgt_layers:
                if not (0 <= l_i < num_layers):
                    continue
                for p_k, p_sp in spec.projections.items():
                    if not (p_k.startswith(f"llm.layer.{l_i}.") and p_sp.quantizable):
                        continue
                    sfx = p_k[len(f"llm.layer.{l_i}.") :]
                    if raw_projs == "all" or sfx in raw_projs or sfx.split(".")[-1] in raw_projs:
                        quant_projs.add(p_k)

    # Apply observed `ExecutionRecord` overrides if supplied:
    obs_final_ratio: float | None = None
    obs_kv_lens: tuple[int, ...] = ()
    if records:
        last_rec = records[-1]
        r_dict = last_rec.to_dict() if hasattr(last_rec, "to_dict") else dict(last_rec)  # type: ignore[arg-type]
        in_t = int(r_dict.get("raw_input_tokens", 0))
        out_t = int(r_dict.get("final_llm_tokens", 0))
        if in_t > 0 and out_t > 0:
            obs_final_ratio = min(1.0, max(1.0 / p_seq, out_t / float(in_t)))
        raw_kv = r_dict.get("layer_kv_lengths") or ()
        if len(raw_kv) == num_layers:
            obs_kv_lens = tuple(max(1, int(x)) for x in raw_kv)

    # Build per-layer prefill token count & decode KV length curves:
    if prefill_tokens_override is not None and len(prefill_tokens_override) == num_layers:
        prefill_tokens = [max(1, int(x)) for x in prefill_tokens_override]
    else:
        prefill_tokens = []
        saved_before: dict[int, int] = {}
        cur_toks = p_seq
        for l_i in range(num_layers):
            saved_before[l_i] = cur_toks
            prefill_tokens.append(cur_toks)
            if l_i in restore_layers:
                cur_toks = saved_before.get(restore_layers[l_i], p_seq)
            elif l_i in token_prune_ratios:
                cur_toks = max(1, int(round(cur_toks * token_prune_ratios[l_i])))
        if obs_final_ratio is not None and not token_prune_ratios and obs_final_ratio < 0.999:
            mid = max(1, num_layers // 4)
            for l_i in range(mid, num_layers):
                prefill_tokens[l_i] = max(1, int(round(p_seq * obs_final_ratio)))

    decode_kv_lens: list[int] = []
    mid_dec_extra = max(1, dec_steps // 2)
    for l_i in range(num_layers):
        if (
            l_i in block_skip_by_ph["prefill"]
            or l_i in attn_skip_by_ph["prefill"]
            or l_i in block_skip_by_ph["decode"]
            or l_i in attn_skip_by_ph["decode"]
        ):
            decode_kv_lens.append(0)
            continue
        if obs_kv_lens:
            kv_l = obs_kv_lens[l_i]
        else:
            kv_l = prefill_tokens[l_i] + mid_dec_extra
            if l_i in snapkv_cap:
                kv_l = min(kv_l, snapkv_cap[l_i] + mid_dec_extra)
            if l_i in window_kv_cap_by_ph["decode"]:
                kv_l = min(kv_l, window_kv_cap_by_ph["decode"][l_i])
            if l_i in index_sel_cap_by_ph["decode"]:
                kv_l = min(kv_l, index_sel_cap_by_ph["decode"][l_i])
        decode_kv_lens.append(max(1, kv_l))

    ops: list[dict[str, Any]] = []
    weight_bytes_total = 0

    def _add_gemm(
        *,
        op_id: str,
        phase: str,
        layer_idx: int,
        m_rows: int,
        n_out: int,
        k_in: int,
        is_quant: bool,
        calls: int,
        graph_rep: bool,
    ) -> None:
        cat = "w4g128_gemm" if is_quant else "gemm"
        w_bytes = int(n_out * k_in * (0.5625 if is_quant else dtype_bytes))
        act_bytes = int(m_rows * (k_in + n_out) * dtype_bytes)
        ops.append(
            {
                "op_id": op_id,
                "phase": phase,
                "layer_idx": layer_idx,
                "category": cat,
                "dtype": dtype,
                "call_count": calls,
                "shape": {"b": 1, "m": max(1, m_rows), "n": max(1, n_out), "k": max(1, k_in)},
                "flops": 2 * max(1, m_rows) * max(1, n_out) * max(1, k_in),
                "bytes_io": w_bytes + act_bytes,
                "graph_replayed": graph_rep,
            }
        )

    for l_i in range(num_layers):
        if l_i in block_skip_by_ph["prefill"] and l_i in block_skip_by_ph["decode"]:
            continue
        a_sc = spec.layer_schemas[l_i] if l_i < len(spec.layer_schemas) else None
        f_sc = spec.ffn_schemas[l_i] if l_i < len(spec.ffn_schemas) else None
        hq = int(a_sc.num_heads) if a_sc is not None and a_sc.num_heads > 0 else max(1, hidden_size // 128)
        hkv = int(a_sc.num_kv_heads) if a_sc is not None and a_sc.num_kv_heads > 0 else hq
        hdim = int(a_sc.head_dim) if a_sc is not None and a_sc.head_dim > 0 else max(8, hidden_size // hq)
        rdim = int(a_sc.rotary_dim) if (a_sc is not None and a_sc.rotary_dim) else hdim
        st_kind = plan.effective_state_for_layer(l_i, "prefill")
        is_moe = bool(f_sc.is_moe) if f_sc is not None else False
        q_dim = hq * hdim
        q_proj_dim = (2 * q_dim) if (a_sc is not None and getattr(a_sc, "attn_output_gate", "none") != "none") else q_dim
        kv_dim = hkv * hdim

        q_quant = f"llm.layer.{l_i}.attn.q_proj" in quant_projs
        k_quant = f"llm.layer.{l_i}.attn.k_proj" in quant_projs
        v_quant = f"llm.layer.{l_i}.attn.v_proj" in quant_projs
        o_quant = f"llm.layer.{l_i}.attn.o_proj" in quant_projs
        g_quant = f"llm.layer.{l_i}.ffn.gate_proj" in quant_projs
        u_quant = f"llm.layer.{l_i}.ffn.up_proj" in quant_projs
        d_quant = f"llm.layer.{l_i}.ffn.down_proj" in quant_projs
        qkv_uniform = q_quant == k_quant == v_quant

        # Estimate static weight footprint for concurrency capacity calculation:
        if not (l_i in attn_skip_by_ph["prefill"] and l_i in attn_skip_by_ph["decode"]):
            weight_bytes_total += int((q_proj_dim + 2 * kv_dim) * hidden_size * (0.5625 if q_quant else dtype_bytes))
            weight_bytes_total += int(hidden_size * q_dim * (0.5625 if o_quant else dtype_bytes))
        if not (l_i in ffn_skip_by_ph["prefill"] and l_i in ffn_skip_by_ph["decode"]):
            is_full_lr = l_i in low_rank_by_ph["prefill"] and l_i in low_rank_by_ph["decode"] and low_rank_by_ph["prefill"][l_i] == low_rank_by_ph["decode"][l_i]
            if is_moe and f_sc is not None:
                weight_bytes_total += int(max(1, f_sc.num_experts) * 3 * hidden_size * max(32, f_sc.moe_inter_size) * dtype_bytes)
            elif is_full_lr:
                r_v, f_m = low_rank_by_ph["prefill"][l_i]
                gu_v_n = r_v if f_m == "shared_in" else 2 * r_v
                b_gu_v = 0.5625 if (g_quant and u_quant and hidden_size % 128 == 0) else dtype_bytes
                b_gu_u = 0.5625 if (g_quant and u_quant and r_v % 128 == 0) else dtype_bytes
                b_dn_v = 0.5625 if (d_quant and inter_size % 128 == 0) else dtype_bytes
                b_dn_u = 0.5625 if (d_quant and r_v % 128 == 0) else dtype_bytes
                weight_bytes_total += int(gu_v_n * hidden_size * b_gu_v + 2 * inter_size * r_v * b_gu_u + r_v * inter_size * b_dn_v + hidden_size * r_v * b_dn_u)
            else:
                weight_bytes_total += int(3 * hidden_size * inter_size * (0.5625 if g_quant else dtype_bytes))
                for ph_lr in ("prefill", "decode"):
                    if l_i in low_rank_by_ph[ph_lr]:
                        r_v2, f_m2 = low_rank_by_ph[ph_lr][l_i]
                        gu_v_n2 = r_v2 if f_m2 == "shared_in" else 2 * r_v2
                        weight_bytes_total += int((gu_v_n2 * hidden_size + 2 * inter_size * r_v2 + r_v2 * inter_size + hidden_size * r_v2) * dtype_bytes)
                        break

        for phase_name, q_tokens, calls in (("prefill", prefill_tokens[l_i], 1), ("decode", 1, dec_steps)):
            if calls <= 0 or l_i in block_skip_by_ph[phase_name]:
                continue
            m_rows = bsz * q_tokens
            is_dec = phase_name == "decode"
            g_rep = bool(is_dec and decode_graph and not is_moe)
            st_kind_ph = plan.effective_state_for_layer(l_i, phase_name)

            # 1. Attention / Recurrent Mixer:
            if l_i not in attn_skip_by_ph[phase_name]:
                ops.append(
                    {
                        "op_id": f"L{l_i}.{phase_name}.attn_norm",
                        "phase": phase_name,
                        "layer_idx": l_i,
                        "category": "rmsnorm",
                        "dtype": dtype,
                        "call_count": calls,
                        "shape": {"rows": m_rows, "hidden": hidden_size},
                        "flops": 4 * m_rows * hidden_size,
                        "bytes_io": (2 * m_rows * hidden_size + hidden_size) * dtype_bytes,
                        "graph_replayed": g_rep,
                    }
                )
                if st_kind_ph == "recurrent_conv_state":
                    rec_sp = spec.recurrent_state_specs.get(l_i)
                    c_dim = int(rec_sp.conv_dim) if rec_sp is not None else (q_dim + 2 * kv_dim)
                    _add_gemm(
                        op_id=f"L{l_i}.{phase_name}.gdn_in_proj",
                        phase=phase_name,
                        layer_idx=l_i,
                        m_rows=m_rows,
                        n_out=c_dim + q_dim,
                        k_in=hidden_size,
                        is_quant=q_quant,
                        calls=calls,
                        graph_rep=g_rep,
                    )
                    st_elems = (
                        rec_sp.num_state_groups * rec_sp.heads_per_group * rec_sp.k_head_dim * rec_sp.v_head_dim
                        if rec_sp is not None
                        else hq * hdim * hdim
                    )
                    ops.append(
                        {
                            "op_id": f"L{l_i}.{phase_name}.gdn_recurrent",
                            "phase": phase_name,
                            "layer_idx": l_i,
                            "category": "gdn_linear_attn",
                            "dtype": dtype,
                            "call_count": calls,
                            "shape": {"batch": bsz, "seq_len": q_tokens, "num_heads": hq, "head_dim": hdim},
                            "flops": 4 * m_rows * hq * hdim * hdim,
                            "bytes_io": 2 * bsz * st_elems * 4 + 3 * m_rows * q_dim * dtype_bytes,
                            "graph_replayed": g_rep,
                        }
                    )
                    _add_gemm(
                        op_id=f"L{l_i}.{phase_name}.gdn_out_proj",
                        phase=phase_name,
                        layer_idx=l_i,
                        m_rows=m_rows,
                        n_out=hidden_size,
                        k_in=q_dim,
                        is_quant=o_quant,
                        calls=calls,
                        graph_rep=g_rep,
                    )
                else:
                    if fuse_projections and qkv_uniform:
                        _add_gemm(
                            op_id=f"L{l_i}.{phase_name}.qkv_proj",
                            phase=phase_name,
                            layer_idx=l_i,
                            m_rows=m_rows,
                            n_out=q_proj_dim + 2 * kv_dim,
                            k_in=hidden_size,
                            is_quant=q_quant,
                            calls=calls,
                            graph_rep=g_rep,
                        )
                    else:
                        for p_tag, out_d in (("q_proj", q_proj_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)):
                            _add_gemm(
                                op_id=f"L{l_i}.{phase_name}.{p_tag}",
                                phase=phase_name,
                                layer_idx=l_i,
                                m_rows=m_rows,
                                n_out=out_d,
                                k_in=hidden_size,
                                is_quant=(f"llm.layer.{l_i}.attn.{p_tag}" in quant_projs),
                                calls=calls,
                                graph_rep=g_rep,
                            )
                    ops.append(
                        {
                            "op_id": f"L{l_i}.{phase_name}.rope",
                            "phase": phase_name,
                            "layer_idx": l_i,
                            "category": "rope",
                            "dtype": dtype,
                            "call_count": calls,
                            "shape": {
                                "seq_len": m_rows,
                                "num_query_heads": hq,
                                "num_kv_heads": hkv,
                                "head_dim": hdim,
                                "rotary_dim": rdim if (rdim % 2 == 0 and rdim <= hdim) else hdim,
                            },
                            "flops": 6 * m_rows * (hq + hkv) * rdim,
                            "bytes_io": 2 * m_rows * (q_dim + kv_dim) * dtype_bytes,
                            "graph_replayed": g_rep,
                        }
                    )
                    kv_len_eff = (
                        min(q_tokens, window_kv_cap_by_ph["prefill"][l_i])
                        if (not is_dec and l_i in window_kv_cap_by_ph["prefill"])
                        else (decode_kv_lens[l_i] if is_dec else q_tokens)
                    )
                    if is_dec and l_i in index_sel_cap_by_ph["decode"]:
                        ops.append(
                            {
                                "op_id": f"L{l_i}.decode.kv_sparse_gather",
                                "phase": "decode",
                                "layer_idx": l_i,
                                "category": "gather_scatter",
                                "dtype": dtype,
                                "call_count": calls,
                                "shape": {"rows": bsz * kv_len_eff, "cols": 2 * kv_dim},
                                "flops": 0,
                                "bytes_io": 2 * bsz * kv_len_eff * 2 * kv_dim * dtype_bytes,
                                "graph_replayed": g_rep,
                            }
                        )
                    fa_flops = 4 * bsz * hq * q_tokens * kv_len_eff * hdim
                    if not is_dec:
                        fa_flops //= 2
                    kv_bpe = (
                        kv_quant_bytes_per_elem(*kv_quant_by_layer[l_i])
                        if (is_dec and l_i in kv_quant_by_layer)
                        else float(dtype_bytes)
                    )
                    ops.append(
                        {
                            "op_id": f"L{l_i}.{phase_name}.flash_attn",
                            "phase": phase_name,
                            "layer_idx": l_i,
                            "category": "kv4_decode_attn" if (is_dec and l_i in kv_quant_by_layer) else "flash_attn",
                            "dtype": dtype,
                            "call_count": calls,
                            "shape": {
                                "batch": bsz,
                                "q_len": q_tokens,
                                "kv_len": max(1, kv_len_eff),
                                "head_dim": hdim,
                                "num_query_heads": hq,
                                "num_kv_heads": hkv,
                            },
                            "flops": fa_flops,
                            "bytes_io": int(round(bsz * (2 * q_tokens * q_dim * dtype_bytes + 2 * max(1, kv_len_eff) * kv_dim * kv_bpe))),
                            "graph_replayed": g_rep,
                        }
                    )
                    _add_gemm(
                        op_id=f"L{l_i}.{phase_name}.o_proj",
                        phase=phase_name,
                        layer_idx=l_i,
                        m_rows=m_rows,
                        n_out=hidden_size,
                        k_in=q_dim,
                        is_quant=o_quant,
                        calls=calls,
                        graph_rep=g_rep,
                    )

            # Token prune / restore gather-scatter overhead at prefill boundary:
            if not is_dec and (l_i in token_prune_ratios or l_i in restore_layers):
                next_t = prefill_tokens[l_i + 1] if (l_i + 1) < num_layers else cur_toks
                ops.append(
                    {
                        "op_id": f"L{l_i}.prefill.token_layout_op",
                        "phase": "prefill",
                        "layer_idx": l_i,
                        "category": "gather_scatter",
                        "dtype": dtype,
                        "call_count": 1,
                        "shape": {"rows": bsz * max(q_tokens, next_t), "cols": hidden_size},
                        "flops": bsz * q_tokens * hidden_size,
                        "bytes_io": bsz * (q_tokens + next_t) * hidden_size * dtype_bytes,
                        "graph_replayed": False,
                    }
                )

            # 2. FFN / Sparse-MoE / LowRankFFN:
            if l_i not in ffn_skip_by_ph[phase_name]:
                ops.append(
                    {
                        "op_id": f"L{l_i}.{phase_name}.ffn_norm",
                        "phase": phase_name,
                        "layer_idx": l_i,
                        "category": "rmsnorm",
                        "dtype": dtype,
                        "call_count": calls,
                        "shape": {"rows": m_rows, "hidden": hidden_size},
                        "flops": 4 * m_rows * hidden_size,
                        "bytes_io": (2 * m_rows * hidden_size + hidden_size) * dtype_bytes,
                        "graph_replayed": g_rep,
                    }
                )
                if is_moe and f_sc is not None:
                    n_exp_raw = max(1, int(f_sc.num_experts))
                    n_exp = max(1, n_exp_raw - len(moe_drop_experts_by_ph[phase_name].get(l_i, ())))
                    topk = min(n_exp, max(1, int(moe_topk_by_ph[phase_name].get(l_i, f_sc.num_experts_per_tok))))
                    m_inter = max(32, int(f_sc.moe_inter_size))
                    sh_inter = int(getattr(f_sc, "shared_expert_inter_size", 0))
                    m_op = moe_ffn_op(
                        "llm", phase_name, l_i, m_rows, hidden_size, m_inter,
                        num_experts_avail=n_exp, top_k=topk, shared_inter=sh_inter, dtype_bytes=dtype_bytes,
                    )
                    ops.append(
                        {
                            "op_id": f"L{l_i}.{phase_name}.fused_moe",
                            "phase": phase_name,
                            "layer_idx": l_i,
                            "category": "fused_moe",
                            "dtype": dtype,
                            "call_count": calls,
                            "shape": {
                                "tokens": m_rows,
                                "hidden": hidden_size,
                                "moe_inter": m_inter,
                                "num_experts": n_exp,
                                "topk": topk,
                            },
                            "flops": m_op.flops,
                            "bytes_io": m_op.bytes_io,
                            "graph_replayed": False,
                        }
                    )
                elif l_i in low_rank_by_ph[phase_name]:
                    r_v, f_mode = low_rank_by_ph[phase_name][l_i]
                    gu_v_out = r_v if f_mode == "shared_in" else 2 * r_v
                    for tag, n_o, k_i, p_q in (
                        ("lr_gu_v", gu_v_out, hidden_size, g_quant and u_quant),
                        ("lr_gu_u", 2 * inter_size, r_v, g_quant and u_quant),
                        ("lr_dn_v", r_v, inter_size, d_quant),
                        ("lr_dn_u", hidden_size, r_v, d_quant),
                    ):
                        _add_gemm(
                            op_id=f"L{l_i}.{phase_name}.{tag}",
                            phase=phase_name,
                            layer_idx=l_i,
                            m_rows=m_rows,
                            n_out=n_o,
                            k_in=k_i,
                            is_quant=bool(p_q and k_i % 128 == 0),
                            calls=calls,
                            graph_rep=g_rep,
                        )
                    ops.append(
                        {
                            "op_id": f"L{l_i}.{phase_name}.swiglu",
                            "phase": phase_name,
                            "layer_idx": l_i,
                            "category": "swiglu",
                            "dtype": dtype,
                            "call_count": calls,
                            "shape": {"tok": m_rows, "intermediate": inter_size},
                            "flops": 5 * m_rows * inter_size,
                            "bytes_io": 3 * m_rows * inter_size * dtype_bytes,
                            "graph_replayed": g_rep,
                        }
                    )
                else:
                    dropped_ph = len(mwop_ffn_drop_by_ph[phase_name].get(l_i, ()))
                    keep_rat_ph = max(0.05, 1.0 - (dropped_ph / float(inter_size))) if (dropped_ph > 0 and inter_size > 0) else 1.0
                    eff_inter = max(16, int(round(inter_size * keep_rat_ph)))
                    if eff_inter < inter_size and not fuse_projections:
                        ops.append(
                            {
                                "op_id": f"L{l_i}.{phase_name}.mwop_channel_gather",
                                "phase": phase_name,
                                "layer_idx": l_i,
                                "category": "gather_scatter",
                                "dtype": dtype,
                                "call_count": calls,
                                "shape": {"rows": m_rows, "cols": eff_inter},
                                "flops": 0,
                                "bytes_io": 2 * m_rows * eff_inter * dtype_bytes,
                                "graph_replayed": g_rep,
                            }
                        )
                    if fuse_projections and eff_inter == inter_size:
                        _add_gemm(
                            op_id=f"L{l_i}.{phase_name}.gate_up_proj",
                            phase=phase_name,
                            layer_idx=l_i,
                            m_rows=m_rows,
                            n_out=2 * eff_inter,
                            k_in=hidden_size,
                            is_quant=g_quant,
                            calls=calls,
                            graph_rep=g_rep,
                        )
                    else:
                        _add_gemm(
                            op_id=f"L{l_i}.{phase_name}.gate_proj",
                            phase=phase_name,
                            layer_idx=l_i,
                            m_rows=m_rows,
                            n_out=eff_inter,
                            k_in=hidden_size,
                            is_quant=g_quant,
                            calls=calls,
                            graph_rep=g_rep,
                        )
                        _add_gemm(
                            op_id=f"L{l_i}.{phase_name}.up_proj",
                            phase=phase_name,
                            layer_idx=l_i,
                            m_rows=m_rows,
                            n_out=eff_inter,
                            k_in=hidden_size,
                            is_quant=(f"llm.layer.{l_i}.ffn.up_proj" in quant_projs),
                            calls=calls,
                            graph_rep=g_rep,
                        )
                    ops.append(
                        {
                            "op_id": f"L{l_i}.{phase_name}.swiglu",
                            "phase": phase_name,
                            "layer_idx": l_i,
                            "category": "swiglu",
                            "dtype": dtype,
                            "call_count": calls,
                            "shape": {"tok": m_rows, "intermediate": eff_inter},
                            "flops": 5 * m_rows * eff_inter,
                            "bytes_io": 3 * m_rows * eff_inter * dtype_bytes,
                            "graph_replayed": g_rep,
                        }
                    )
                    _add_gemm(
                        op_id=f"L{l_i}.{phase_name}.down_proj",
                        phase=phase_name,
                        layer_idx=l_i,
                        m_rows=m_rows,
                        n_out=hidden_size,
                        k_in=eff_inter,
                        is_quant=d_quant,
                        calls=calls,
                        graph_rep=g_rep,
                    )

    # Final norm + LM head readout (last-token logits_to_keep=1 in prefill & decode):
    for ph_r, c_r in (("prefill", 1), ("decode", dec_steps)):
        if c_r <= 0:
            continue
        ops.append(
            {
                "op_id": f"readout.{ph_r}.final_norm",
                "phase": ph_r,
                "layer_idx": num_layers,
                "category": "rmsnorm",
                "dtype": dtype,
                "call_count": c_r,
                "shape": {"rows": bsz, "hidden": hidden_size},
                "flops": 4 * bsz * hidden_size,
                "bytes_io": (2 * bsz * hidden_size + hidden_size) * dtype_bytes,
                "graph_replayed": False,
            }
        )
        if vocab_size > 0:
            _add_gemm(
                op_id=f"readout.{ph_r}.lm_head",
                phase=ph_r,
                layer_idx=num_layers,
                m_rows=bsz,
                n_out=vocab_size,
                k_in=hidden_size,
                is_quant=False,
                calls=c_r,
                graph_rep=False,
            )
    if vocab_size > 0:
        weight_bytes_total += vocab_size * hidden_size * dtype_bytes

    # KV cache capacity & max concurrency extrapolation:
    kv_bytes_base_req = 0
    kv_bytes_comp_req = 0
    full_req_len = p_seq + max(1, int(max_new_tokens))
    for l_i in range(num_layers):
        if plan.effective_state_for_layer(l_i, "prefill") != "token_kv_cache":
            continue
        a_sc = spec.layer_schemas[l_i] if l_i < len(spec.layer_schemas) else None
        hkv = int(a_sc.num_kv_heads) if a_sc is not None and a_sc.num_kv_heads > 0 else max(1, hidden_size // 128)
        hdim = int(a_sc.head_dim) if a_sc is not None and a_sc.head_dim > 0 else 128
        per_tok = 2 * hkv * hdim * dtype_bytes
        kv_bytes_base_req += full_req_len * per_tok
        comp_len = (
            0
            if (
                l_i in block_skip_by_ph["prefill"]
                or l_i in attn_skip_by_ph["prefill"]
                or l_i in block_skip_by_ph["decode"]
                or l_i in attn_skip_by_ph["decode"]
            )
            else decode_kv_lens[l_i]
        )
        comp_bpe = kv_quant_bytes_per_elem(*kv_quant_by_layer[l_i]) if l_i in kv_quant_by_layer else float(dtype_bytes)
        kv_bytes_comp_req += int(round(comp_len * 2 * hkv * hdim * comp_bpe))

    eff_tok_ret = (sum(prefill_tokens) / float(max(1, num_layers * p_seq))) if num_layers > 0 else 1.0
    eff_kv_ret = (kv_bytes_comp_req / float(max(1, kv_bytes_base_req))) if kv_bytes_base_req > 0 else 1.0

    return {
        "schema_version": 1,
        "model_type": spec.model_type,
        "workload": plan.workload,
        "batch_size": bsz,
        "seq_len": p_seq,
        "max_new_tokens": int(max_new_tokens),
        "dtype": dtype,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "vocab_size": vocab_size,
        "num_layers": num_layers,
        "effective_token_retention": round(eff_tok_ret, 6),
        "effective_kv_retention": round(eff_kv_ret, 6),
        "weight_bytes": int(weight_bytes_total),
        "kv_bytes_per_request_baseline": int(kv_bytes_base_req),
        "kv_bytes_per_request_compressed": int(kv_bytes_comp_req),
        "ops": ops,
    }


def diagnose_no_speedup_attribution(
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Quantitatively attribute `< 1.05x` speedup across the 3 canonical root-cause buckets."""
    base_ms = float(baseline_report.get("total_ms") or baseline_report.get("estimated_total_ms") or 1e-6)
    cand_ms = float(candidate_report.get("total_ms") or candidate_report.get("estimated_total_ms") or 1e-6)
    speedup = base_ms / max(1e-6, cand_ms)
    needs_diagnosis = speedup < 1.05

    online = candidate_report.get("online_stats") or {}
    tok_ret = float(online.get("effective_token_retention", candidate_report.get("effective_token_retention", 1.0)))
    kv_ret = float(online.get("effective_kv_retention", candidate_report.get("effective_kv_retention", 1.0)))
    w_acct = str(candidate_report.get("weight_accounting", "1x_shared"))
    dec_replays = int(candidate_report.get("decode_graph_replays", 0))
    dec_ms = float(candidate_report.get("decode_ms", 0.0))
    tot_ms = max(1e-6, cand_ms)
    dec_share = min(1.0, max(0.0, dec_ms / tot_ms))
    preset = str(candidate_report.get("preset", "full"))

    # 1. Insufficient work reduction score:
    has_quant = ("quant" in w_acct) or bool(candidate_report.get("has_w4g128", False))
    work_kept = min(tok_ret, kv_ret) * (0.65 if has_quant else 1.0)
    s_work = max(0.05, min(1.0, (work_kept - 0.55) / 0.45)) if work_kept > 0.55 else 0.05

    # 2. Small-M / Gather-Scatter Roofline knee score:
    gather_ms = float(candidate_report.get("gather_scatter_ms", 0.0))
    seq_len = int(candidate_report.get("seq_len", 128))
    small_m_penalty = 0.55 if (seq_len * tok_ret < 96 or dec_share > 0.55) else 0.15
    s_roofline = min(1.0, small_m_penalty + min(0.45, gather_ms / max(1e-6, cand_ms) * 3.0))

    # 3. Op fallback (`ref` path) or CUDA Graph invalidation / `2x_resident` score:
    s_fallback = 0.05
    if preset == "ref":
        s_fallback += 0.85
    elif preset == "eager" and dec_share > 0.4:
        s_fallback += 0.45
    if dec_share > 0.5 and dec_replays == 0 and candidate_report.get("mode") == "measured":
        s_fallback += 0.35
    if "2x" in w_acct:
        s_fallback += 0.25

    denom = max(1e-6, s_work + s_roofline + s_fallback)
    w1 = round(s_work / denom, 4)
    w2 = round(s_roofline / denom, 4)
    w3 = round(max(0.0, 1.0 - w1 - w2), 4)

    buckets = {
        "insufficient_work_reduction": w1,
        "roofline_small_m_or_gather_overhead": w2,
        "op_fallback_or_graph_invalidation": w3,
    }
    primary = max(buckets.items(), key=lambda kv: kv[1])[0]
    recommendations = {
        "insufficient_work_reduction": (
            "Lower keep_ratio / prune earlier decoder layers or combine dynamic pruning with W4G128 weight quantization."
        ),
        "roofline_small_m_or_gather_overhead": (
            "Small batch/sequence or gather copies sit in the HBM bandwidth-bound knee; increase batch concurrency or enable W4G128 + fuse_projections."
        ),
        "op_fallback_or_graph_invalidation": (
            "Avoid `--preset ref`, enable static cache + `decode_graph='auto'` (`--preset full`), and eliminate `2x_resident` policies."
        ),
    }
    return {
        "speedup": round(speedup, 4),
        "needs_attribution": bool(needs_diagnosis),
        "primary_bottleneck": primary,
        "attribution_shares": buckets,
        "evidence": {
            "effective_token_retention": round(tok_ret, 4),
            "effective_kv_retention": round(kv_ret, 4),
            "decode_latency_share": round(dec_share, 4),
            "decode_graph_replays": dec_replays,
            "weight_accounting": w_acct,
        },
        "recommendation": recommendations[primary],
    }


__all__ = ["diagnose_no_speedup_attribution", "to_profile_spec"]
