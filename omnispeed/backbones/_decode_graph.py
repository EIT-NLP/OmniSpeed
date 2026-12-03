# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""128-token bucketed Hybrid Decode CUDA Graph runner (`token_kv_cache` + `GatedDeltaNet`).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib (zero third-party or `compressors/` imports!).
Supports:
- Selective KV pool allocation ONLY on `token_kv_cache` layers (saves 75% KV VRAM on `3:1` hybrids);
- Fixed-address `(conv_pool, rec_pool)` binding & warmup/capture snapshot-restore on `recurrent_conv_state` layers;
- Explicit `head_dim`, `q_norm / k_norm`, gated `q_proj`, and 3D `position_id_dims` (`rope_seq_dim=1` or `2`).

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable
import weakref

import torch
from torch import nn

from omnispeed.backbones._decode_graph_plan import (
    _TAG_POST_AUDIO_TEXT,
    _TAG_POST_VIS_AND_MEDIA,
    _TAG_POST_VIS_TEXT,
    _TAG_TEXT,
    compile_decode_plan,
)
from omnispeed.backbones._decode_layer_ops import (
    _proj_apply,
    run_decode_ffn_layer,
    run_decode_gdn_layer,
    run_decode_kv_attn_layer,
)
from omnispeed.backbones.projection import FusedProjection
from omnispeed.core._kv_quant_cache import KV4LayerBuffer, allocate_kv4_buffer, kv4_packed_groups_int
from omnispeed.core._recurrent_cache import RecurrentLayerState
from omnispeed.core._static_cache import adopt_dynamic_prefix_impl
from omnispeed.core.layout import Modality
from omnispeed.core.modality import is_media_modality
from omnispeed.core.regions import register_contiguous_span
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import BackendCapabilityError


def _tuple_to_dev_i64_local(values: tuple[int, ...] | list[int], dev: torch.device) -> torch.Tensor:
    with torch.inference_mode(False):
        if not values:
            return torch.empty(0, dtype=torch.int64, device=dev)
        spans: list[torch.Tensor] = []
        start = prev = int(values[0])
        for raw in values[1:]:
            v = int(raw)
            if v == prev + 1:
                prev = v
            else:
                spans.append(
                    torch.full((1,), start, dtype=torch.int64, device=dev)
                    if start == prev
                    else torch.arange(start, prev + 1, dtype=torch.int64, device=dev)
                )
                start = prev = v
        spans.append(
            torch.full((1,), start, dtype=torch.int64, device=dev)
            if start == prev
            else torch.arange(start, prev + 1, dtype=torch.int64, device=dev)
        )
        out = spans[0] if len(spans) == 1 else torch.cat(spans, dim=0)
        if len(spans) == 1:
            register_contiguous_span(out, start, prev + 1)
        return out


class DecodeGraphRunner:
    """Persistent 128-token bucketed CUDA Graph runner for pure-KV and hybrid `GatedDeltaNet` Decode."""

    def __init__(
        self,
        *,
        language_model: nn.Module,
        plan: Any,
        runtime: Any,
        rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        bucket_step: int = 128,
        component: str = "llm",
    ) -> None:
        ok, reason, compiled_layers = compile_decode_plan(language_model, plan, runtime, component)
        if not ok and runtime.decode_graph is True:
            raise BackendCapabilityError(f"Cannot enable decode_graph=True: {reason}")
        self.enabled = ok
        self.disable_reason = reason
        self._lm = language_model
        self._plan = plan
        self._rt = runtime
        self._rotate_single = rotate_single_fn
        self._bucket_step = int(bucket_step)
        self._component = component
        self._layers_meta = compiled_layers
        self.writes_kv_flags: tuple[bool, ...] = tuple(m.writes_kv for m in compiled_layers)

        cfg = language_model.config
        self.num_layers = len(language_model.layers)
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_heads))
        self.head_dim = int(getattr(cfg, "head_dim", None) or (self.hidden_size // self.num_heads))
        self.inter_size = int(getattr(cfg, "intermediate_size", None) or getattr(cfg, "moe_intermediate_size", None) or 0)
        self._kv_layer_set: frozenset[int] = frozenset(
            m.layer_idx for m in compiled_layers if m.state_kind == "token_kv_cache"
        )
        self._kv4_specs: dict[int, Any] = {
            m.layer_idx: m.kv_quant_spec for m in compiled_layers if m.kv_quant_spec is not None
        }
        self._kv4_layer_set: frozenset[int] = frozenset(self._kv4_specs.keys())
        self._float_kv_layer_set: frozenset[int] = self._kv_layer_set - self._kv4_layer_set
        self._rec_layer_set: frozenset[int] = frozenset(
            m.layer_idx for m in compiled_layers if m.state_kind == "recurrent_conv_state"
        )
        self._tag_layers = plan.layers_needing_kv_tags(component) & self._kv_layer_set
        self._pos_layers = (
            (plan.layers_needing_kv_positions(component) if hasattr(plan, "layers_needing_kv_positions") else frozenset())
            & self._kv_layer_set
        )
        for cm in compiled_layers:
            if cm.state_kind != "token_kv_cache":
                continue
            for cl in cm.clusters:
                if cl.route_cuts or any(
                    k_sc != "all" or (wp.sink_size > 0 and wp.sink_referential == "kv_scope")
                    for _, k_sc, wp in cl.win_rules
                ):
                    self._tag_layers = self._tag_layers | {cm.layer_idx}
                if any(wp.coord_mode == "source" for _, _, wp in cl.win_rules):
                    self._pos_layers = self._pos_layers | {cm.layer_idx}

        self._pool_sig: tuple[int, int, torch.dtype, torch.device] | None = None
        self._bound_cache_ref: weakref.ref[LayeredCache] | None = None
        self.k_pool: list[torch.Tensor | None] = []
        self.v_pool: list[torch.Tensor | None] = []
        self.kv4_pool: dict[int, KV4LayerBuffer] = {}
        self.seqused_k_pool: list[torch.Tensor] = []
        self.conv_pool: dict[int, torch.Tensor] = {}
        self.rec_pool: dict[int, torch.Tensor] = {}
        self.tags_pool: dict[int, torch.Tensor] = {}
        self.pos_pool: dict[int, torch.Tensor] = {}
        self.logical_clock_buf: torch.Tensor | None = None
        self.rope_deltas_buf: torch.Tensor | None = None
        self.static_step_tag: torch.Tensor | None = None
        self.static_step_src_pos: torch.Tensor | None = None
        self.static_embeds_in: torch.Tensor | None = None
        self.static_hidden_out: torch.Tensor | None = None

        self._cu_q: torch.Tensor | None = None
        self._cu_k_by_bcap: dict[int, torch.Tensor] = {}
        self._arange_by_bcap: dict[int, torch.Tensor] = {}
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._mempool: Any = None
        self._capture_stream: torch.cuda.Stream | None = None
        self._dev_idx_cache: dict[tuple[Any, torch.device], torch.Tensor] = {}
        self._captured_fp: tuple[Any, ...] | None = None
        self._sample_params: tuple[nn.Parameter, ...] = ()
        self._sample_peft_mods: tuple[nn.Module, ...] = ()

        self.capture_count: int = 0
        self.replay_count: int = 0

        for p in language_model.parameters():
            if p.numel() > 0 and self._capture_stream is None and p.is_cuda:
                self._capture_stream = torch.cuda.Stream(device=p.device)
                break
        self._sample_peft_mods = tuple(
            m for m in language_model.modules() if hasattr(m, "disable_adapters")
        )

    def _compute_model_fingerprint(self) -> tuple[Any, ...]:
        def _bk_fp(b: Any) -> Any:
            wp = getattr(b, "_w_packed", None)
            cn = getattr(b, "canon", None)
            qw = getattr(cn, "qweight", getattr(b, "qweight", None))
            sc = getattr(cn, "scales", None)
            return (
                type(b).__name__,
                (wp.data_ptr(), wp.device) if isinstance(wp, torch.Tensor) else None,
                (qw.data_ptr(), qw.device) if isinstance(qw, torch.Tensor) else None,
                (sc.data_ptr(), sc.device) if isinstance(sc, torch.Tensor) else None,
            )

        ptr_sig = tuple((id(p), p.data_ptr(), p.device) for p in self._lm.parameters() if p.numel() > 0)
        buf_sig = tuple(
            (k, _bk_fp(mp.backend))
            for k, mp in sorted(self._rt.prepared_state.projections.items())
            if mp.backend is not None
        )
        fused_sig = tuple(
            (id(mod), _bk_fp(mod._backend))
            for mod in self._lm.modules()
            if isinstance(mod, FusedProjection) and mod._backend is not None
        )
        peft_sig = tuple(
            (
                bool(getattr(m, "disable_adapters", False)),
                bool(getattr(m, "merged", False)),
                tuple(getattr(m, "active_adapters", ())) if isinstance(getattr(m, "active_adapters", None), (list, tuple)) else (),
            )
            for m in self._sample_peft_mods
        )
        return (ptr_sig, buf_sig, fused_sig, peft_sig, int(getattr(self._rt, "_knob_epoch", 0)))

    def _clear_all_fused_ephemeral(self) -> None:
        for mod in self._lm.modules():
            if isinstance(mod, FusedProjection):
                mod.clear_ephemeral_cache()

    def _detach_bound_cache(self, target_pkv: LayeredCache | None = None) -> None:
        """Snapshot and detach any still-alive previously bound `LayeredCache` before pool reuse/reset."""
        old = self._bound_cache_ref() if self._bound_cache_ref is not None else None
        if old is None or old is target_pkv:
            return
        any_kv = any(
            i < len(self.k_pool) and self.k_pool[i] is not None and old._k_store[i] is self.k_pool[i]
            for i in range(len(old._k_store))
        )
        any_kv4 = any(
            i in self.kv4_pool and i < len(old._kv4_buffers) and old._kv4_buffers[i] is self.kv4_pool[i]
            for i in self._kv4_layer_set
        )
        any_rec = any(
            i in self.conv_pool and old._recurrent_states[i] is not None and old._recurrent_states[i].conv_state is self.conv_pool[i]
            for i in range(len(old._recurrent_states))
        )
        if not any_kv and not any_kv4 and not any_rec:
            self._bound_cache_ref = None
            return

        for i in range(min(len(old._k_store), self.num_layers)):
            if i in self.kv4_pool and i < len(old._kv4_buffers) and old._kv4_buffers[i] is self.kv4_pool[i]:
                old._kv4_buffers[i] = self.kv4_pool[i].clone_detached(static_allocated=False)
                old._seqused_k_gpu[i] = old._kv4_buffers[i].seqused_k
                old._k_store[i] = None
                old._v_store[i] = None
                old._kv_valid_mask[i] = None
                continue
            kp = self.k_pool[i] if i < len(self.k_pool) else None
            vp = self.v_pool[i] if i < len(self.v_pool) else None
            u = old.layer_length(i)
            if u > 0 and kp is not None and vp is not None and old._k_store[i] is kp and old._v_store[i] is not None:
                old._k_store[i] = kp[:, :u].transpose(1, 2).contiguous().clone()
                old._v_store[i] = vp[:, :u].transpose(1, 2).contiguous().clone()
                sc_i = old._sample_kv_lengths[i]
                if sc_i is not None and any(c < u for c in sc_i):
                    lens_t = _tuple_to_dev_i64_local(sc_i, kp.device)
                    old._kv_valid_mask[i] = torch.arange(u, device=kp.device, dtype=torch.int64)[None, :] < lens_t[:, None]
                else:
                    old._kv_valid_mask[i] = None
            else:
                old._k_store[i] = None
                old._v_store[i] = None
                old._kv_valid_mask[i] = None
            old._seqused_k_gpu[i] = None
            if i in self.tags_pool and old._kv_scope_tags[i] is self.tags_pool[i]:
                old._kv_scope_tags[i] = self.tags_pool[i][:, :u].clone() if u > 0 else None
                old._static_tags_allocated[i] = False
            if i in self.pos_pool and old._kv_src_pos[i] is self.pos_pool[i]:
                old._kv_src_pos[i] = self.pos_pool[i][:, :u].clone() if u > 0 else None
                old._static_pos_allocated[i] = False
            if i in self.conv_pool and old._recurrent_states[i] is not None and old._recurrent_states[i].conv_state is self.conv_pool[i]:
                old_rec = old._recurrent_states[i]
                old._recurrent_states[i] = (
                    RecurrentLayerState(
                        conv_state=old_rec.conv_state.clone(),
                        recurrent_state=old_rec.recurrent_state.clone(),
                        static_allocated=False,
                        initialized=old_rec.initialized,
                    )
                    if old_rec is not None
                    else None
                )
        old._mode = "dynamic"
        old._max_cache_len_val = None
        old._logical_clock_buf = None
        self._bound_cache_ref = None

    def reset(self) -> None:
        self._detach_bound_cache(None)
        self._clear_all_fused_ephemeral()
        self._graphs.clear()
        self._cu_k_by_bcap.clear()
        self._arange_by_bcap.clear()
        self._dev_idx_cache.clear()
        self.k_pool.clear()
        self.v_pool.clear()
        self.kv4_pool.clear()
        self.seqused_k_pool.clear()
        self.conv_pool.clear()
        self.rec_pool.clear()
        self.tags_pool.clear()
        self.pos_pool.clear()
        self._pool_sig = None
        self._mempool = None
        self._captured_fp = None

    def _dev_i64(self, tup: tuple[int, ...], dev: torch.device) -> torch.Tensor:
        key = (tup, dev)
        cached = self._dev_idx_cache.get(key)
        if cached is None:
            cached = _tuple_to_dev_i64_local(tup, dev)
            self._dev_idx_cache[key] = cached
        return cached

    def _ensure_pool(self, bsz: int, req_cap: int, dtype: torch.dtype, dev: torch.device) -> int:
        pool_cap = ((max(128, req_cap) + self._bucket_step - 1) // self._bucket_step) * self._bucket_step
        if self._pool_sig is not None:
            old_b, old_cap, old_dt, old_dev = self._pool_sig
            if old_b == bsz and old_cap >= pool_cap and old_dt == dtype and old_dev == dev:
                return old_cap
            self.reset()

        self._pool_sig = (bsz, pool_cap, dtype, dev)
        # Allocate 16-bit static KV pools ONLY for non-KV4 `token_kv_cache` layers (bypass 16-bit pool for KV4!):
        self.k_pool = [
            torch.zeros((bsz, pool_cap, self.num_kv_heads, self.head_dim), dtype=dtype, device=dev)
            if l_i in self._float_kv_layer_set
            else None
            for l_i in range(self.num_layers)
        ]
        self.v_pool = [
            torch.zeros((bsz, pool_cap, self.num_kv_heads, self.head_dim), dtype=dtype, device=dev)
            if l_i in self._float_kv_layer_set
            else None
            for l_i in range(self.num_layers)
        ]
        self.seqused_k_pool = [torch.zeros((bsz,), dtype=torch.int32, device=dev) for _ in range(self.num_layers)]
        self.kv4_pool = {}
        for l_i, qspec in sorted(self._kv4_specs.items()):
            max_g = max(1, kv4_packed_groups_int(pool_cap, qspec.group_size, qspec.residual_length) + 1)
            self.kv4_pool[l_i] = allocate_kv4_buffer(
                spec=qspec,
                batch_size=bsz,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                max_groups=max_g,
                dtype=dtype,
                device=dev,
                seqused_k=self.seqused_k_pool[l_i],
                static_allocated=True,
            )
        self.conv_pool = {}
        self.rec_pool = {}
        for l_i in sorted(self._rec_layer_set):
            rspec = self._plan.spec.recurrent_state_specs[l_i]
            hv = rspec.num_state_groups * rspec.v_heads_per_group
            self.conv_pool[l_i] = torch.zeros((bsz, rspec.conv_dim, max(1, rspec.conv_kernel - 1)), dtype=dtype, device=dev)
            self.rec_pool[l_i] = torch.zeros((bsz, hv, rspec.k_head_dim, rspec.v_head_dim), dtype=torch.float32, device=dev)

        self.tags_pool = {l_i: torch.zeros((bsz, pool_cap), dtype=torch.int8, device=dev) for l_i in self._tag_layers}
        self.pos_pool = {l_i: torch.zeros((bsz, pool_cap), dtype=torch.int32, device=dev) for l_i in self._pos_layers}
        self.logical_clock_buf = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.rope_deltas_buf = torch.zeros((bsz, 1), dtype=torch.int64, device=dev)
        self.static_step_tag = torch.ones((bsz, 1), dtype=torch.int8, device=dev)
        self.static_step_src_pos = torch.zeros((bsz, 1), dtype=torch.int32, device=dev)
        self.static_embeds_in = torch.zeros((bsz, 1, self.hidden_size), dtype=dtype, device=dev)
        self.static_hidden_out = torch.zeros((bsz, 1, self.hidden_size), dtype=dtype, device=dev)
        self._cu_q = torch.arange(bsz + 1, dtype=torch.int32, device=dev)
        if self._capture_stream is None or self._capture_stream.device != dev:
            self._capture_stream = torch.cuda.Stream(device=dev)
        return pool_cap

    def _bind_recurrent_pools(self, pkv: LayeredCache, dtype: torch.dtype, dev: torch.device) -> None:
        for l_i in self._rec_layer_set:
            c_buf = self.conv_pool[l_i]
            r_buf = self.rec_pool[l_i]
            cur_rec = pkv._recurrent_states[l_i]
            if cur_rec is not None and cur_rec.conv_state is c_buf and cur_rec.recurrent_state is r_buf:
                continue
            c_buf.zero_()
            r_buf.zero_()
            init_flag = False
            if cur_rec is not None and cur_rec.initialized:
                c_buf.copy_(cur_rec.conv_state.to(device=dev, dtype=dtype))
                r_buf.copy_(cur_rec.recurrent_state.to(device=dev, dtype=torch.float32))
                init_flag = True
            pkv._recurrent_states[l_i] = RecurrentLayerState(
                conv_state=c_buf, recurrent_state=r_buf, static_allocated=True, initialized=init_flag
            )

    def _bind_or_adopt_cache(
        self,
        pkv: LayeredCache,
        req_state: RequestState,
        bsz: int,
        dtype: torch.dtype,
        dev: torch.device,
    ) -> int:
        target_cap = max(
            pkv._max_cache_len_val or 0,
            self._rt.max_cache_len or 0,
            max((pkv.layer_length(i) for i in self._kv_layer_set), default=0) + 128,
            512,
        )
        pool_cap = self._ensure_pool(bsz, target_cap, dtype, dev)
        self._detach_bound_cache(pkv)

        has_pad_holes = any(pkv._kv_valid_mask[i] is not None for i in self._kv_layer_set)
        already_bound = (
            pkv.mode == "static"
            and not has_pad_holes
            and pkv._max_cache_len_val == pool_cap
            and len(pkv._k_store) == self.num_layers
            and (self._bound_cache_ref is not None and self._bound_cache_ref() is pkv)
            and all(pkv._k_store[i] is self.k_pool[i] for i in self._float_kv_layer_set)
            and all(pkv._kv4_buffers[i] is self.kv4_pool[i] for i in self._kv4_layer_set)
            and all(
                pkv._recurrent_states[i] is not None and pkv._recurrent_states[i].conv_state is self.conv_pool[i]
                for i in self._rec_layer_set
            )
        )
        if not already_bound:
            if pkv.mode == "static" and not has_pad_holes:
                for i in self._float_kv_layer_set:
                    kp_i, vp_i = self.k_pool[i], self.v_pool[i]
                    assert kp_i is not None and vp_i is not None
                    ks, vs = pkv._k_store[i], pkv._v_store[i]
                    if ks is not kp_i:
                        kp_i.zero_()
                        vp_i.zero_()
                        if ks is not None and vs is not None:
                            c_len = min(pool_cap, int(ks.shape[1]))
                            kp_i[:, :c_len].copy_(ks[:, :c_len].to(device=dev, dtype=dtype))
                            vp_i[:, :c_len].copy_(vs[:, :c_len].to(device=dev, dtype=dtype))
                    sc = pkv.get_sample_kv_lengths(i)
                    if sc is not None and len(sc) == bsz:
                        self.seqused_k_pool[i].copy_(_tuple_to_dev_i64_local(sc, dev).to(torch.int32))
                    else:
                        self.seqused_k_pool[i].fill_(pkv.layer_length(i))
                    pkv._k_store[i] = kp_i
                    pkv._v_store[i] = vp_i
                    pkv._seqused_k_gpu[i] = self.seqused_k_pool[i]
                    if i in self.tags_pool:
                        tb = self.tags_pool[i]
                        cur_t = pkv.get_kv_scope_tags_2d(i)
                        if cur_t is not tb:
                            tb.zero_()
                            if cur_t is not None:
                                u_t = min(pool_cap, int(cur_t.shape[1]))
                                tb[:, :u_t].copy_(cur_t.to(dev).expand(bsz, -1)[:, :u_t])
                        pkv._kv_scope_tags[i] = tb
                        pkv._static_tags_allocated[i] = True
                    if i in self.pos_pool:
                        pb = self.pos_pool[i]
                        cur_p = pkv.get_kv_src_pos_2d(i)
                        if cur_p is not pb:
                            pb.zero_()
                            if cur_p is not None:
                                u_p = min(pool_cap, int(cur_p.shape[1]))
                                pb[:, :u_p].copy_(cur_p.to(device=dev, dtype=torch.int32).expand(bsz, -1)[:, :u_p])
                        pkv._kv_src_pos[i] = pb
                        pkv._static_pos_allocated[i] = True
                for i in self._kv4_layer_set:
                    qb_pool = self.kv4_pool[i]
                    cur_qb = pkv._kv4_buffers[i]
                    if cur_qb is not qb_pool:
                        if cur_qb is not None:
                            qb_pool.copy_from_in_place(cur_qb)
                        else:
                            qb_pool.zero_in_place()
                    pkv._kv4_buffers[i] = qb_pool
                    pkv._seqused_k_gpu[i] = self.seqused_k_pool[i]
                self._bind_recurrent_pools(pkv, dtype, dev)
                pkv._max_cache_len_val = pool_cap
                assert self.logical_clock_buf is not None
                self.logical_clock_buf.fill_(pkv.logical_clock)
                pkv._logical_clock_buf = self.logical_clock_buf
            else:
                snap_mode = pkv.mode
                snap = LayeredCache(
                    layer_state_types=pkv._layer_state_types,
                    mode=snap_mode,
                    max_cache_len=pkv._max_cache_len_val if snap_mode == "static" else None,
                    kv_quant_specs=pkv._kv_quant_specs,
                )
                snap._k_store = [t.clone() if (t is not None and snap_mode == "static") else t for t in pkv._k_store]
                snap._v_store = [t.clone() if (t is not None and snap_mode == "static") else t for t in pkv._v_store]
                snap._kv4_buffers = [
                    qb.clone_detached(static_allocated=False) if qb is not None else None for qb in pkv._kv4_buffers
                ]
                snap._layer_lengths = list(pkv._layer_lengths)
                snap._kv_valid_mask = list(pkv._kv_valid_mask)
                snap._sample_kv_lengths = list(pkv._sample_kv_lengths)
                snap._kv_scope_tags = [t.clone() if (t is not None and snap_mode == "static") else t for t in pkv._kv_scope_tags]
                snap._kv_src_pos = [t.clone() if (t is not None and snap_mode == "static") else t for t in pkv._kv_src_pos]
                snap._recurrent_states = [
                    RecurrentLayerState(
                        conv_state=r.conv_state.clone(),
                        recurrent_state=r.recurrent_state.clone(),
                        static_allocated=False,
                        initialized=r.initialized,
                    )
                    if r is not None
                    else None
                    for r in pkv._recurrent_states
                ]
                snap._logical_clock = pkv._logical_clock
                snap.rope_deltas = pkv.rope_deltas
                snap._had_vis_sample = pkv._had_vis_sample
                snap._had_media_sample = pkv._had_media_sample
                snap._src_clk_samples = pkv._src_clk_samples
                snap.corrupted = pkv.corrupted

                pkv._mode = "static"
                pkv._max_cache_len_val = pool_cap
                for i in range(self.num_layers):
                    self.seqused_k_pool[i].zero_()
                    if i in self._float_kv_layer_set:
                        kp_i, vp_i = self.k_pool[i], self.v_pool[i]
                        assert kp_i is not None and vp_i is not None
                        kp_i.zero_()
                        vp_i.zero_()
                        pkv._k_store[i] = kp_i
                        pkv._v_store[i] = vp_i
                        pkv._seqused_k_gpu[i] = self.seqused_k_pool[i]
                    elif i in self._kv4_layer_set:
                        self.kv4_pool[i].zero_in_place()
                        pkv._k_store[i] = None
                        pkv._v_store[i] = None
                        pkv._kv4_buffers[i] = self.kv4_pool[i]
                        pkv._seqused_k_gpu[i] = self.seqused_k_pool[i]
                    else:
                        pkv._k_store[i] = None
                        pkv._v_store[i] = None
                        pkv._seqused_k_gpu[i] = None
                    if i in self.tags_pool:
                        self.tags_pool[i].zero_()
                        pkv._kv_scope_tags[i] = self.tags_pool[i]
                        pkv._static_tags_allocated[i] = True
                    if i in self.pos_pool:
                        self.pos_pool[i].zero_()
                        pkv._kv_src_pos[i] = self.pos_pool[i]
                        pkv._static_pos_allocated[i] = True
                for l_i in self._rec_layer_set:
                    self.conv_pool[l_i].zero_()
                    self.rec_pool[l_i].zero_()
                    pkv._recurrent_states[l_i] = RecurrentLayerState(
                        conv_state=self.conv_pool[l_i],
                        recurrent_state=self.rec_pool[l_i],
                        static_allocated=True,
                        initialized=False,
                    )
                assert self.logical_clock_buf is not None
                pkv._logical_clock_buf = self.logical_clock_buf
                adopt_dynamic_prefix_impl(pkv, snap)

            self._bound_cache_ref = weakref.ref(pkv)
        else:
            # Ensure Warm-Cache incremental prefill updates on dynamic recurrent objects are synced into static pools:
            self._bind_recurrent_pools(pkv, dtype, dev)

        assert (
            self.logical_clock_buf is not None
            and self.rope_deltas_buf is not None
            and self.static_step_tag is not None
            and self.static_step_src_pos is not None
        )
        need_clock_resync = (not already_bound) or (getattr(pkv, "_last_dg_clock", None) != pkv.logical_clock)
        if need_clock_resync or pkv._logical_clock_buf is not self.logical_clock_buf:
            self.logical_clock_buf.fill_(pkv.logical_clock)
            pkv._logical_clock_buf = self.logical_clock_buf
            src_clk = pkv._src_clk_samples or req_state.metadata.get("_src_clk_samples")
            if isinstance(src_clk, tuple) and len(src_clk) == bsz:
                self.static_step_src_pos.copy_(_tuple_to_dev_i64_local(src_clk, dev).to(torch.int32)[:, None])
            else:
                self.static_step_src_pos.fill_(pkv.logical_clock)

        r_deltas = pkv.rope_deltas
        if r_deltas is not None:
            self.rope_deltas_buf.copy_(r_deltas.to(device=dev, dtype=torch.int64).view(bsz, 1))
        else:
            self.rope_deltas_buf.zero_()

        had_vis = pkv._had_vis_sample
        had_med = pkv._had_media_sample
        has_vis_t = isinstance(had_vis, torch.Tensor) and int(had_vis.shape[0]) == bsz
        has_med_t = isinstance(had_med, torch.Tensor) and int(had_med.shape[0]) == bsz
        if has_vis_t or has_med_t:
            hv = had_vis.to(dev)[:, None] if has_vis_t else torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
            hm = had_med.to(dev)[:, None] if has_med_t else hv
            base_tag = torch.where(
                hm,
                torch.full((bsz, 1), _TAG_POST_AUDIO_TEXT, dtype=torch.int8, device=dev),
                torch.full((bsz, 1), _TAG_TEXT, dtype=torch.int8, device=dev),
            )
            self.static_step_tag.copy_(
                torch.where(hv, torch.full((bsz, 1), _TAG_POST_VIS_AND_MEDIA, dtype=torch.int8, device=dev), base_tag)
            )
        else:
            self.static_step_tag.fill_(_TAG_TEXT)

        return pool_cap

    def can_run_step(
        self,
        *,
        req_state: RequestState,
        inputs_embeds: torch.Tensor,
        past_key_values: Any,
        use_cache: bool,
        output_attentions: bool,
        output_hidden_states: bool,
    ) -> bool:
        if not self.enabled or self._rt.is_disabled:
            return False
        if req_state.phase != "decode" or not use_cache or output_attentions or output_hidden_states:
            return False
        if not inputs_embeds.is_cuda or torch.is_grad_enabled() or self._lm.training:
            return False
        if inputs_embeds.ndim != 3 or int(inputs_embeds.shape[1]) != 1:
            return False
        if inputs_embeds.dtype not in (torch.bfloat16, torch.float16):
            return False
        if not isinstance(past_key_values, LayeredCache) or past_key_values.logical_clock <= 0:
            return False
        if getattr(self._rt, "_in_streaming_session", False) and past_key_values.mode == "dynamic":
            return False
        if past_key_values.corrupted:
            raise BackendCapabilityError(
                "LayeredCache is marked corrupted from a prior aborted forward; call `cache.reset_cache()` before reusing."
            )
        cur_m = req_state.current_map(self._component)
        if cur_m.has_padding:
            return False
        if cur_m.host_modality_counts is not None:
            for m_k, cnt_m in cur_m.host_modality_counts.items():
                if cnt_m > 0 and is_media_modality(m_k):
                    return False
        return True

    def _run_graph_body(self, bsz: int, b_cap: int, dev: torch.device) -> None:
        assert (
            self.static_embeds_in is not None
            and self.static_hidden_out is not None
            and self.logical_clock_buf is not None
            and self.rope_deltas_buf is not None
            and self.static_step_tag is not None
            and self.static_step_src_pos is not None
            and self._cu_q is not None
        )
        cu_k = self._cu_k_by_bcap[b_cap]
        col_arange = self._arange_by_bcap[b_cap]

        pos_1d = self.logical_clock_buf + self.rope_deltas_buf
        comp_spec = self._plan.spec.components[self._component]
        if comp_spec.position_id_dims == 3 or comp_spec.rope_seq_dim == 2:
            pos_in = pos_1d.unsqueeze(0).expand(3, bsz, 1)
        else:
            pos_in = pos_1d
        cos, sin = self._lm.rotary_emb(self.static_embeds_in, pos_in)

        h = self.static_embeds_in
        for meta in self._layers_meta:
            if meta.skip_whole_block:
                continue
            dec_layer = self._lm.layers[meta.layer_idx]
            normed = dec_layer.input_layernorm(h)

            if meta.state_kind == "recurrent_conv_state":
                attn_delta = run_decode_gdn_layer(
                    self, meta=meta, dec_layer=dec_layer, normed=normed, bsz=bsz, dev=dev
                )
                h = h + attn_delta
            elif meta.state_kind == "token_kv_cache":
                attn_delta_opt = run_decode_kv_attn_layer(
                    self, meta=meta, dec_layer=dec_layer, normed=normed, cos=cos, sin=sin,
                    cu_k=cu_k, col_arange=col_arange, bsz=bsz, b_cap=b_cap, dev=dev,
                )
                if attn_delta_opt is not None:
                    h = h + attn_delta_opt

            if not meta.ffn_skip_whole:
                h_ln2 = dec_layer.post_attention_layernorm(h)
                h = h + run_decode_ffn_layer(self, meta=meta, dec_layer=dec_layer, h_ln2=h_ln2, dev=dev)

        self.static_hidden_out.copy_(self._lm.norm(h))
        self.logical_clock_buf.add_(1)
        if self.pos_pool:
            self.static_step_src_pos.add_(1)

    @torch.no_grad()
    def step(
        self,
        *,
        req_state: RequestState,
        inputs_embeds: torch.Tensor,
        past_key_values: LayeredCache,
    ) -> torch.Tensor:
        cur_fp = self._compute_model_fingerprint()
        if self._captured_fp is not None and cur_fp != self._captured_fp:
            self.reset()
        bsz, _, _ = inputs_embeds.shape
        dev, dt = inputs_embeds.device, inputs_embeds.dtype
        pool_cap = self._bind_or_adopt_cache(past_key_values, req_state, bsz, dt, dev)

        max_after = max(
            (
                past_key_values.layer_length(m.layer_idx) + (1 if m.writes_kv else 0)
                for m in self._layers_meta
                if m.state_kind == "token_kv_cache"
            ),
            default=1,
        )
        if max_after > pool_cap:
            pool_cap = self._ensure_pool(bsz, max_after + self._bucket_step, dt, dev)
            self._bind_or_adopt_cache(past_key_values, req_state, bsz, dt, dev)

        b_cap = min(pool_cap, max(self._bucket_step, ((max_after + self._bucket_step - 1) // self._bucket_step) * self._bucket_step))

        assert self.static_embeds_in is not None and self.static_hidden_out is not None
        self.static_embeds_in.copy_(inputs_embeds)

        if b_cap not in self._graphs:
            self._cu_k_by_bcap[b_cap] = torch.arange(bsz + 1, dtype=torch.int32, device=dev) * b_cap
            self._arange_by_bcap[b_cap] = torch.arange(b_cap, dtype=torch.int32, device=dev)
            if self._mempool is None:
                self._mempool = torch.cuda.graph_pool_handle()

            assert self.logical_clock_buf is not None and self.static_step_src_pos is not None and self._capture_stream is not None
            saved_seq = [s.clone() for s in self.seqused_k_pool]
            saved_clk = self.logical_clock_buf.clone()
            saved_spos = self.static_step_src_pos.clone()
            saved_conv = {l_i: c.clone() for l_i, c in self.conv_pool.items()}
            saved_rec = {l_i: r.clone() for l_i, r in self.rec_pool.items()}
            saved_kv4_rings = {
                l_i: (qb.k_res_ring.clone(), qb.v_res_ring.clone()) for l_i, qb in self.kv4_pool.items()
            }

            def _restore_cursors_and_states() -> None:
                for i_s, sq in enumerate(saved_seq):
                    self.seqused_k_pool[i_s].copy_(sq)
                for l_i, c_snap in saved_conv.items():
                    self.conv_pool[l_i].copy_(c_snap)
                for l_i, r_snap in saved_rec.items():
                    self.rec_pool[l_i].copy_(r_snap)
                for l_i, (kr_snap, vr_snap) in saved_kv4_rings.items():
                    self.kv4_pool[l_i].k_res_ring.copy_(kr_snap)
                    self.kv4_pool[l_i].v_res_ring.copy_(vr_snap)
                assert self.logical_clock_buf is not None and self.static_step_src_pos is not None
                self.logical_clock_buf.copy_(saved_clk)
                self.static_step_src_pos.copy_(saved_spos)

            self._clear_all_fused_ephemeral()
            cur_stream = torch.cuda.current_stream(dev)
            self._capture_stream.wait_stream(cur_stream)
            try:
                with torch.cuda.stream(self._capture_stream):
                    for _ in range(2):
                        _restore_cursors_and_states()
                        self._run_graph_body(bsz, b_cap, dev)
                    _restore_cursors_and_states()
                    self._clear_all_fused_ephemeral()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=self._mempool, stream=self._capture_stream):
                        self._run_graph_body(bsz, b_cap, dev)
            finally:
                with torch.cuda.stream(self._capture_stream):
                    _restore_cursors_and_states()
                cur_stream.wait_stream(self._capture_stream)
                self._clear_all_fused_ephemeral()
            self._graphs[b_cap] = graph
            self._captured_fp = cur_fp
            self.capture_count += 1

        self._graphs[b_cap].replay()
        self.replay_count += 1

        for l_i in self._rec_layer_set:
            rec_st = past_key_values._recurrent_states[l_i]
            if rec_st is not None:
                rec_st.initialized = True
        past_key_values.advance_host_decode_step(self.writes_kv_flags, clock_delta=1)
        if past_key_values._src_clk_samples is None:
            past_key_values._src_clk_samples = (past_key_values.logical_clock,) * bsz
        req_state.metadata["_src_clk_samples"] = past_key_values._src_clk_samples
        setattr(past_key_values, "_last_dg_clock", past_key_values.logical_clock)
        req_state.step_cache["_decode_graph_advanced_clock"] = True
        self._rt.record_decode_graph_stats(self.capture_count, self.replay_count)
        return self.static_hidden_out.clone()


__all__ = ["DecodeGraphRunner", "_proj_apply"]
