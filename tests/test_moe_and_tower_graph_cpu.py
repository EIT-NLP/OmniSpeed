# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for MoE `Region.experts`, `TowerSpec.depends_on`, `last_text_token`, & Hybrid `auto_snap`."""

from __future__ import annotations

from typing import Any, Sequence

import pytest
import torch
from torch.nn import functional as F

import omnispeed
from omnispeed.backbones._mm_streams import MediaStream, StreamMeta, prepare_mm_lm_inputs
from omnispeed.backbones._tiny_modules import TinyLLM, TinyLLMConfig
from omnispeed.backbones.qwen25_omni import build_spec as build_qwen25_omni_spec
from omnispeed.backbones.qwen35 import build_spec as build_qwen35_spec
from omnispeed.backbones.spec import ModelSpec, add_decoder_layer_specs
from omnispeed.compressors.prune.attn_pruners import FastVPruner, SnapKVPruner
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import RequestState
from omnispeed.core.types import (
    ActionEffectSpec,
    AttnScoreQuery,
    BackendCapabilityError,
    ComponentSpec,
    ConfigValidationError,
    INFER_ALL,
    LLM_MOE_ROUTER_LOGITS,
    PREFILL_ONLY,
    PlanConflictError,
    Region,
    Replace,
    SiteSpec,
    Skip,
    TowerSpec,
)
from omnispeed.recipe import dump_recipe, parse_recipe


class _StaticComp(Compressor):
    def __init__(self, *bindings: SiteBinding) -> None:
        self._b = bindings

    def bindings(self, spec: Any) -> Sequence[SiteBinding]:
        return self._b


class _DynamicMoEComp(Compressor):
    def __init__(self, site: str, *, static_top_k: int, per_token_k: torch.Tensor) -> None:
        self._site = site
        self._k = static_top_k
        self._pt_k = per_token_k

    def bindings(self, spec: Any) -> Sequence[SiteBinding]:
        return (
            SiteBinding(
                site=self._site,
                phases=INFER_ALL,
                timing="pre",
                mode="composable",
                declared_effects=(
                    ActionEffectSpec(
                        action_kind="replace",
                        target="ffn",
                        replace_kind="operator_replace",
                        replace_variant="moe_topk",
                        uses_experts=True,
                    ),
                ),
            ),
        )

    def on_pre_site(self, ctx: Any) -> Replace:
        return Replace(
            region=Region(target="ffn", token_scope="all", experts=None),
            replace_kind="operator_replace",
            variant="moe_topk",
            params={"top_k": self._k, "per_token_top_k": self._pt_k},
        )


class _InjectModality(Compressor):
    """Test-only read-only helper overriding `llm(v0)` token modalities before layer 0 runs."""

    def __init__(self, mod_tensor: torch.Tensor) -> None:
        self._mod = mod_tensor.reshape(-1).to(torch.int8)

    def bindings(self, spec: Any) -> Sequence[SiteBinding]:
        return (SiteBinding(site="llm.layer.0.block", phases=INFER_ALL, timing="pre", mode="read_only"),)

    def on_pre_site(self, ctx: Any) -> None:
        cur = ctx.modality_map
        if cur.layout == "packed_1d":
            valid_mods = self._mod[self._mod != int(Modality.PAD)]
            cur.modality.copy_(valid_mods.to(cur.modality.device))
        else:
            cur.modality.copy_(self._mod.to(cur.modality.device))


class _RouterProbe(Compressor):
    def __init__(self, site: str) -> None:
        self._site = site
        self.seen: list[torch.Tensor] = []

    def bindings(self, spec: Any) -> Sequence[SiteBinding]:
        return (
            SiteBinding(
                site=self._site,
                phases=INFER_ALL,
                timing="post",
                mode="read_only",
                signals=(LLM_MOE_ROUTER_LOGITS,),
            ),
        )

    def on_post_site(self, ctx: Any) -> None:
        self.seen.append(ctx.get_signal(LLM_MOE_ROUTER_LOGITS).clone())


class _AttnScoreProbe(Compressor):
    def __init__(self, site: str, query: AttnScoreQuery) -> None:
        self._site = site
        self._q = query
        self.scores: list[torch.Tensor] = []

    def bindings(self, spec: Any) -> Sequence[SiteBinding]:
        return (SiteBinding(site=self._site, phases=PREFILL_ONLY, timing="post", mode="read_only", signals=(self._q,)),)

    def on_post_site(self, ctx: Any) -> None:
        self.scores.append(ctx.get_signal(self._q).clone())


@pytest.mark.parametrize("moe_fused_3d", [False, True])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
@pytest.mark.parametrize("shared_inter", [0, 16])
def test_moe_region_experts_dual_layout_parity_and_router_signal(
    moe_fused_3d: bool, norm_topk_prob: bool, shared_inter: int
) -> None:
    torch.manual_seed(7)
    cfg = TinyLLMConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=6,
        num_experts_per_tok=3,
        moe_intermediate_size=12,
        shared_expert_intermediate_size=shared_inter,
        norm_topk_prob=norm_topk_prob,
        moe_fused_3d=moe_fused_3d,
    )
    model = TinyLLM(cfg).eval()
    x_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    mod_override = torch.tensor(
        [int(Modality.TEXT), int(Modality.VISION), int(Modality.VISION), int(Modality.VISION), int(Modality.TEXT), int(Modality.TEXT)],
        dtype=torch.int8,
    )

    # Layer 0: combine Skip(vision, experts=(0, 1)) + Replace(vision, moe_topk=1):
    sk_act = Skip(region=Region(target="ffn", token_scope="vision", experts=(0, 1)))
    rep_act = Replace(
        region=Region(target="ffn", token_scope="vision", experts=None),
        replace_kind="operator_replace",
        variant="moe_topk",
        params={"top_k": 1},
    )
    probe = _RouterProbe("llm.layer.0.ffn")
    mod_inj = _InjectModality(mod_override)
    recipe = [
        mod_inj,
        _StaticComp(
            SiteBinding("llm.layer.0.ffn", phases=INFER_ALL, timing="pre", static_actions=(sk_act, rep_act))
        ),
        probe,
    ]

    # Reference computation on layer 0 MLP input:
    captured_in: list[torch.Tensor] = []

    def _cap_in(_m: Any, args: tuple[Any, ...]) -> None:
        captured_in.append(args[0].detach().clone())

    h_hook = model.layers[0].mlp.register_forward_pre_hook(_cap_in)
    try:
        with omnispeed.apply(model, recipe, prefer_ref=True) as rt:
            with torch.no_grad():
                out = model(x_ids, use_cache=False, output_router_logits=True)
            assert out.router_logits is not None and len(out.router_logits) == 2
            assert len(probe.seen) == 1
            # Router signal MUST be finite (unmasked raw logits):
            assert torch.isfinite(probe.seen[0]).all()
            assert any(op.op_name == "moe_route" for op in rt.stats.get("op_counts", []))
    finally:
        h_hook.remove()

    # Independently verify layer-0 MLP output matches manual mask -> softmax -> topk -> trim -> renorm + shared_expert:
    mlp0 = model.layers[0].mlp
    x0 = captured_in[0].reshape(-1, cfg.hidden_size)
    raw_rl = mlp0.gate(x0)
    assert torch.allclose(raw_rl, probe.seen[0], atol=1e-6)
    allow = torch.ones((6, 6), dtype=torch.bool)
    is_vis = mod_override == int(Modality.VISION)
    allow[is_vis, 0] = False
    allow[is_vis, 1] = False
    masked = raw_rl.float().masked_fill(~allow, float("-inf"))
    probs = torch.softmax(masked, dim=-1)
    tw, ti = torch.topk(probs, k=3, dim=-1)
    eff_k = torch.where(is_vis, torch.ones(6, dtype=torch.long), torch.full((6,), 3, dtype=torch.long))
    sv = torch.arange(3)[None, :] < eff_k[:, None]
    tw = torch.where(sv, tw, 0.0)
    if norm_topk_prob:
        tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    tw = tw.to(x0.dtype)
    ew = torch.zeros((6, 7), dtype=x0.dtype)
    ew.scatter_add_(1, torch.where(sv, ti, 6), tw)
    ew = ew[:, :6]
    if moe_fused_3d:
        gu = torch.bmm(x0.unsqueeze(0).expand(6, 6, cfg.hidden_size), mlp0.experts.gate_up_proj)
        gp, up = gu.chunk(2, dim=-1)
        ref_y = (torch.bmm(up * F.silu(gp), mlp0.experts.down_proj) * ew.transpose(0, 1).unsqueeze(-1)).sum(dim=0)
    else:
        ref_y = sum(mlp0.experts[e](x0) * ew[:, e : e + 1] for e in range(6))
    if mlp0.shared_expert is not None:
        ref_y = ref_y + torch.sigmoid(mlp0.shared_expert_gate(x0)) * mlp0.shared_expert(x0)

    # Re-run layer 0 only through runtime to compare exact layer-0 output against manual reference & accel parity:
    captured_out: list[torch.Tensor] = []

    def _cap_out(_m: Any, _args: tuple[Any, ...], res: Any) -> None:
        captured_out.append((res[0] if isinstance(res, tuple) else res).detach().clone())

    h_out = model.layers[0].mlp.register_forward_hook(_cap_out)
    try:
        with omnispeed.apply(model, recipe, prefer_ref=False):
            with torch.no_grad():
                out_accel = model(x_ids, use_cache=False)
    finally:
        h_out.remove()
    assert torch.allclose(captured_out[0].reshape(-1, cfg.hidden_size), ref_y, atol=1e-5)
    assert torch.allclose(out.logits, out_accel.logits, atol=1e-5)

    # Also test dynamic per_token_top_k clamped to static_top_k against exact reference MLP output:
    pt_k = torch.tensor([1, 2, 5, 1, 2, 1], dtype=torch.int64)
    dyn_cap: list[torch.Tensor] = []

    def _cap_dyn(_m: Any, _args: tuple[Any, ...], res: Any) -> None:
        dyn_cap.append((res[0] if isinstance(res, tuple) else res).detach().clone())

    h_dyn = model.layers[0].mlp.register_forward_hook(_cap_dyn)
    try:
        with omnispeed.apply(model, [mod_inj, _DynamicMoEComp("llm.layer.0.ffn", static_top_k=2, per_token_k=pt_k)]):
            with torch.no_grad():
                out_dyn = model(x_ids, use_cache=False)
    finally:
        h_dyn.remove()
    assert torch.isfinite(out_dyn.logits).all()
    dyn_probs = torch.softmax(raw_rl.float(), dim=-1)
    d_tw, d_ti = torch.topk(dyn_probs, k=2, dim=-1)
    d_sv = torch.arange(2)[None, :] < pt_k.clamp(max=2)[:, None]
    d_tw = torch.where(d_sv, d_tw, 0.0)
    if norm_topk_prob:
        d_tw = d_tw / d_tw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    d_tw = d_tw.to(x0.dtype)
    d_ew = torch.zeros((6, 7), dtype=x0.dtype)
    d_ew.scatter_add_(1, torch.where(d_sv, d_ti, 6), d_tw)
    d_ew = d_ew[:, :6]
    if moe_fused_3d:
        gu = torch.bmm(x0.unsqueeze(0).expand(6, 6, cfg.hidden_size), mlp0.experts.gate_up_proj)
        gp, up = gu.chunk(2, dim=-1)
        ref_dyn = (torch.bmm(up * F.silu(gp), mlp0.experts.down_proj) * d_ew.transpose(0, 1).unsqueeze(-1)).sum(dim=0)
    else:
        ref_dyn = sum(mlp0.experts[e](x0) * d_ew[:, e : e + 1] for e in range(6))
    if mlp0.shared_expert is not None:
        ref_dyn = ref_dyn + torch.sigmoid(mlp0.shared_expert_gate(x0)) * mlp0.shared_expert(x0)
    assert torch.allclose(dyn_cap[0].reshape(-1, cfg.hidden_size), ref_dyn, atol=1e-5)


def test_moe_planner_and_decode_graph_guards() -> None:
    dense_cfg = TinyLLMConfig(num_hidden_layers=2, num_experts=0)
    moe_cfg = TinyLLMConfig(num_hidden_layers=2, num_experts=4, num_experts_per_tok=2)

    # 1. Non-MoE layer rejected:
    with pytest.raises(BackendCapabilityError):
        omnispeed.bind(
            dense_cfg,
            [_StaticComp(SiteBinding("llm.layer.0.ffn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("ffn", experts=(0,))),)))],
        )

    # 2. Train workload rejected in M4.6a:
    with pytest.raises(BackendCapabilityError):
        omnispeed.bind(
            moe_cfg,
            [_StaticComp(SiteBinding("llm.layer.0.ffn", phases=("train",), timing="pre", static_actions=(Skip(Region("ffn", experts=(0,))),)))],
            workload="train",
        )

    # 3. 1D Tensor Region.experts rejected:
    with pytest.raises(ConfigValidationError):
        omnispeed.bind(
            moe_cfg,
            [_StaticComp(SiteBinding("llm.layer.0.ffn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("ffn", experts=torch.tensor([0]))),)))],
        )

    # 4. Atomic-scope union over-masking (media masks 0,1 + vision masks 2 -> vision has 1 < top_k=2!):
    with pytest.raises(PlanConflictError, match="available experts"):
        omnispeed.bind(
            moe_cfg,
            [
                _StaticComp(
                    SiteBinding(
                        "llm.layer.0.ffn",
                        phases=INFER_ALL,
                        timing="pre",
                        static_actions=(
                            Skip(Region("ffn", token_scope="media", experts=(0, 1))),
                            Skip(Region("ffn", token_scope="vision", experts=(2,))),
                        ),
                    )
                )
            ],
        )

    # 5. Same union IS valid when paired with moe_topk=1 on vision!
    plan_ok = omnispeed.bind(
        moe_cfg,
        [
            _StaticComp(
                SiteBinding(
                    "llm.layer.0.ffn",
                    phases=INFER_ALL,
                    timing="pre",
                    static_actions=(
                        Skip(Region("ffn", token_scope="media", experts=(0, 1))),
                        Skip(Region("ffn", token_scope="vision", experts=(2,))),
                        Replace(Region("ffn", token_scope="vision"), replace_kind="operator_replace", variant="moe_topk", params={"top_k": 1}),
                    ),
                )
            )
        ],
    )
    assert not plan_ok.is_noop

    # 6. Overlapping Replace(moe_topk) rejected:
    with pytest.raises(PlanConflictError, match="Overlapping Replace"):
        omnispeed.bind(
            moe_cfg,
            [
                _StaticComp(
                    SiteBinding(
                        "llm.layer.0.ffn",
                        phases=INFER_ALL,
                        timing="pre",
                        static_actions=(
                            Replace(Region("ffn", token_scope="media"), replace_kind="operator_replace", variant="moe_topk", params={"top_k": 1}),
                            Replace(Region("ffn", token_scope="vision"), replace_kind="operator_replace", variant="moe_topk", params={"top_k": 1}),
                        ),
                    )
                )
            ],
        )

    # 7. Whole-FFN Skip + Skip(experts) on overlapping scope rejected:
    with pytest.raises(PlanConflictError, match="Whole-FFN Skip"):
        omnispeed.bind(
            moe_cfg,
            [
                _StaticComp(
                    SiteBinding(
                        "llm.layer.0.ffn",
                        phases=INFER_ALL,
                        timing="pre",
                        static_actions=(
                            Skip(Region("ffn", token_scope="all")),
                            Skip(Region("ffn", token_scope="vision", experts=(0,))),
                        ),
                    )
                )
            ],
        )

    # 8. `_decode_graph_plan` rejects Skip(experts) on token_scope='all' (MUST NOT set ffn_skip_whole=True!):
    from omnispeed.backbones._decode_graph_plan import compile_decode_plan

    moe_model = TinyLLM(moe_cfg).eval()
    with omnispeed.apply(
        moe_model,
        [_StaticComp(SiteBinding("llm.layer.0.ffn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("ffn", token_scope="all", experts=(0,))),)))],
    ) as rt:
        ok_dg, reason_dg, _ = compile_decode_plan(moe_model, rt.plan, rt)
        assert not ok_dg
        assert "Region.experts" in reason_dg or "Sparse-MoE" in reason_dg


def test_tower_depends_on_topological_order_and_bit_identical_media_ids() -> None:
    omni_cfg = {
        "model_type": "qwen2_5_omni_thinker",
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        },
        "vision_config": {"depth": 2, "embed_dim": 32, "num_heads": 4, "spatial_merge_size": 2},
        "audio_config": {"encoder_layers": 2, "d_model": 32, "encoder_attention_heads": 4},
    }
    spec = build_qwen25_omni_spec(omni_cfg)
    plan_default = omnispeed.bind(spec, [])
    assert plan_default.tower_execution_order() == ("vision", "audio")

    # Recipe declares vision depends on audio:
    dep_comp = _StaticComp(
        SiteBinding("vision.layer.0.block", phases=PREFILL_ONLY, timing="post", mode="read_only", depends_on_towers=("audio",))
    )
    plan_rev = omnispeed.bind(spec, [dep_comp])
    assert plan_rev.tower_execution_order() == ("audio", "vision")

    # Cycle rejected:
    cyc_comp = _StaticComp(
        SiteBinding("vision.layer.0.block", phases=PREFILL_ONLY, timing="post", mode="read_only", depends_on_towers=("audio",)),
        SiteBinding("audio.layer.0.block", phases=PREFILL_ONLY, timing="post", mode="read_only", depends_on_towers=("vision",)),
    )
    with pytest.raises(PlanConflictError, match="Cyclic"):
        omnispeed.bind(spec, [cyc_comp])

    # Unknown tower rejected:
    bad_dep = _StaticComp(
        SiteBinding("vision.layer.0.block", phases=PREFILL_ONLY, timing="post", mode="read_only", depends_on_towers=("lidar",))
    )
    with pytest.raises(ConfigValidationError, match="unknown tower"):
        omnispeed.bind(spec, [bad_dep])

    # ModelSpec.__post_init__ rejects duplicate names & static cycle:
    comps = {"llm": ComponentSpec("llm", 1), "v": ComponentSpec("v", 1, is_frontend=True), "a": ComponentSpec("a", 1, is_frontend=True)}
    sites: dict[str, SiteSpec] = {}
    add_decoder_layer_specs(sites, {}, num_layers=1, num_heads=2, num_kv_heads=2, head_dim=8, inter_size=16)
    with pytest.raises(ConfigValidationError, match="Duplicate"):
        ModelSpec("m", comps, sites, towers=(TowerSpec("t", "v"), TowerSpec("t", "a")))
    with pytest.raises(ConfigValidationError, match="Cyclic"):
        ModelSpec("m", comps, sites, towers=(TowerSpec("v", "v", depends_on=("a",)), TowerSpec("a", "a", depends_on=("v",))))

    # Two-phase decoupling test on `prepare_mm_lm_inputs`: Pass-2 order flips to audio -> image -> video,
    # while Pass-1/Pass-3 `media_id` and `host_media_counts` stay bit-identical!
    def _run_streams(order_plan: Any) -> tuple[list[str], ModalityMap]:
        encode_log: list[str] = []
        req = RequestState(phase="prefill", cache=None)
        dummy_rt = type("_RT", (), {"notify_hot_path_enter": lambda self: None, "plan": order_plan})()
        input_ids = torch.tensor([[1, 10, 10, 20, 20, 30, 30, 2]], dtype=torch.long)
        inputs_embeds = torch.zeros((1, 8, 4), dtype=torch.float32)
        mrope_0 = torch.arange(8, dtype=torch.long).view(1, 1, 8).expand(3, 1, 8).clone()
        cpos = torch.arange(8, dtype=torch.long)

        def _make_stream(name: str, mod: Modality, tok_id: int, tower_n: str) -> MediaStream:
            def _prep(cnts: tuple[int, ...], m_off: int, slots: torch.Tensor) -> StreamMeta:
                g = sum(cnts)
                return StreamMeta(
                    merge_unit=1,
                    total_groups=g,
                    media_group_counts=(g,),
                    media_owner_samples=(0,),
                    grp_media_id_local=torch.zeros(g, dtype=torch.long),
                    grp_local_offset=torch.arange(g, dtype=torch.long),
                    group_media_id=torch.full((g,), m_off, dtype=torch.long),
                    group_chunk_id=torch.zeros(g, dtype=torch.long),
                )

            def _enc(sm: StreamMeta, coords: torch.Tensor, g_prot: Any, p_cnt: int, m_prot: Any) -> tuple[torch.Tensor, ModalityMap]:
                encode_log.append(name)
                if name == "audio":
                    req.step_cache["audio_guidance"] = "ready"
                elif tower_n == "vision" and order_plan.tower_execution_order() == ("audio", "vision"):
                    assert req.step_cache.get("audio_guidance") == "ready"
                g = sm.total_groups
                pm = ModalityMap(
                    domain=f"proj_{name}",
                    version=0,
                    layout="packed_1d",
                    batch_size=1,
                    seq_len=None,
                    sample_id=torch.zeros(g, dtype=torch.long),
                    media_id=sm.group_media_id.clone(),
                    chunk_id=sm.group_chunk_id.clone(),
                    modality=torch.full((g,), int(mod), dtype=torch.int8),
                    valid_mask=torch.ones(g, dtype=torch.bool),
                    protected=torch.zeros(g, dtype=torch.bool),
                    native_coords=coords.clone(),
                    mass=torch.ones(g, dtype=torch.float32),
                    host_valid_count=g,
                    host_protected_count=0,
                    host_modality_counts={mod: g},
                    host_media_counts=(g,),
                )
                req.register_domain(pm)
                return torch.ones((g, 4), dtype=torch.float32), pm

            return MediaStream(name, mod, tok_id, f"proj_{name}", f"proj_{name}", _prep, _enc, tower=tower_n)

        streams = [
            _make_stream("image", Modality.VISION, 10, "vision"),
            _make_stream("video", Modality.VIDEO, 20, "vision"),
            _make_stream("audio", Modality.AUDIO, 30, "audio"),
        ]
        prepare_mm_lm_inputs(
            streams=streams,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            mrope_0=mrope_0,
            cache_position=cpos,
            req_state=req,
            runtime=dummy_rt,
            parsed_pad=(None, "right", (8,), False),
        )
        return encode_log, req.current_map("llm")

    log_def, map_def = _run_streams(plan_default)
    log_rev, map_rev = _run_streams(plan_rev)
    assert log_def == ["image", "video", "audio"]
    assert log_rev == ["audio", "image", "video"]
    assert torch.equal(map_def.media_id, map_rev.media_id)
    assert map_def.host_media_counts == map_rev.host_media_counts


def test_last_text_token_three_tier_fallback_and_padded_batch() -> None:
    torch.manual_seed(11)
    cfg = TinyLLMConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model = TinyLLM(cfg).eval()

    # B=3 left-padded batch:
    # row 0: [PAD, TEXT, VISION, VISION, TEXT, VISION] -> last_text_token = idx 4
    # row 1: [PAD, PAD, SYSTEM, VISION, VISION, VISION] -> fallback SYSTEM = idx 2
    # row 2: [PAD, PAD, PAD, VISION, VISION, VISION] -> fallback last_valid = idx 5 (NOT idx 0 PAD!)
    ids = torch.tensor(
        [
            [0, 5, 6, 7, 8, 9],
            [0, 0, 5, 6, 7, 8],
            [0, 0, 0, 6, 7, 8],
        ],
        dtype=torch.long,
    )
    attn_mask = torch.tensor(
        [
            [0, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    mod_ids = torch.tensor(
        [
            [int(Modality.PAD), int(Modality.TEXT), int(Modality.VISION), int(Modality.VISION), int(Modality.TEXT), int(Modality.VISION)],
            [int(Modality.PAD), int(Modality.PAD), int(Modality.SYSTEM), int(Modality.VISION), int(Modality.VISION), int(Modality.VISION)],
            [int(Modality.PAD), int(Modality.PAD), int(Modality.PAD), int(Modality.VISION), int(Modality.VISION), int(Modality.VISION)],
        ],
        dtype=torch.int8,
    )
    probe = _AttnScoreProbe("llm.layer.0.block", AttnScoreQuery(query_mode="last_text_token", reduce_heads="mean"))
    with omnispeed.apply(model, [_InjectModality(mod_ids), probe]):
        with torch.no_grad():
            model(ids, attention_mask=attn_mask, use_cache=False)
    sc = probe.scores[0]  # [3, 6]
    assert sc.shape == (3, 6)
    # Row 0 queried idx 4 -> idx 5 is future so score[0, 5] == 0, sum over [1..4] == 1:
    assert float(sc[0, 5]) == 0.0 and abs(float(sc[0, 1:5].sum()) - 1.0) < 1e-4
    # Row 1 queried idx 2 (SYSTEM) -> only idx 2 is causal+valid -> score[1, 2] == 1.0:
    assert abs(float(sc[1, 2]) - 1.0) < 1e-4 and float(sc[1, 3:].sum()) == 0.0
    # Row 2 queried idx 5 (last_valid, NOT slot 0 PAD!) -> sum over [3..5] == 1.0:
    assert abs(float(sc[2, 3:6].sum()) - 1.0) < 1e-4 and float(sc[2, :3].sum()) == 0.0

    # Also test packed_1d B=2 and unpadded B=1:
    probe_p1d = _AttnScoreProbe("llm.layer.0.block", AttnScoreQuery(query_mode="last_text_token", reduce_heads="mean"))
    with omnispeed.apply(model, [_InjectModality(mod_ids[:2]), probe_p1d], llm_layout="packed_1d"):
        with torch.no_grad():
            model(ids[:2], attention_mask=attn_mask[:2], use_cache=False)
    assert torch.isfinite(probe_p1d.scores[0]).all()


def test_hybrid_auto_snap_strict_explicit_and_collision_guards() -> None:
    q35_cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "num_hidden_layers": 8,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
        },
        "vision_config": {"depth": 2, "hidden_size": 32, "num_heads": 4, "spatial_merge_size": 2},
    }
    spec = build_qwen35_spec(q35_cfg)
    assert spec.first_layer_with_state("token_kv_cache", after=0) == 3
    assert spec.first_layer_with_state("token_kv_cache", after=4) == 7
    assert spec.resolve_layer_site("block", layer_idx=2, require_state="token_kv_cache") == "llm.layer.3.block"

    # 1. FastVPruner(prune_layer=2) auto-snaps 2 -> 3 without mutating pruner.site, records note, and round-trips YAML:
    fv = FastVPruner(layer=2, keep_ratio=0.5, query_mode="last_text_token")
    assert fv.prune_layer == 2 and fv.site == ""
    plan_fv = omnispeed.bind(spec, [fv])
    assert plan_fv.touched_sites("llm") == ("llm.layer.3.block",)
    assert fv.site == ""  # pure: never mutated
    assert any(k == "auto_snap" and "2" in msg and "3" in msg for k, msg in plan_fv.binding_notes)
    dumped = dump_recipe([fv])
    reloaded = parse_recipe(dumped)
    assert len(reloaded) == 1 and reloaded[0].prune_layer == 2

    # 2. auto_snap_full_attn=False strictly fails on linear layer 2:
    with pytest.raises(PlanConflictError, match="AttnScoreQuery"):
        omnispeed.bind(spec, [FastVPruner(prune_layer=2, auto_snap_full_attn=False)])

    # 3. Two FastVs colliding onto layer 3 raise PlanConflictError:
    with pytest.raises(PlanConflictError, match="collide"):
        omnispeed.bind(spec, [FastVPruner(prune_layer=1), FastVPruner(prune_layer=2)])

    # 4. SnapKV wildcard filters to ONLY full_attention layers (3, 7) with zero duplication:
    plan_sk = omnispeed.bind(spec, [SnapKVPruner(keep_ratio=0.5)])
    assert plan_sk.touched_sites("llm") == ("llm.layer.3.attn", "llm.layer.7.attn")

    # 5. Explicit single-layer SnapKV on linear layer 0 STILL raises PlanConflictError:
    with pytest.raises(PlanConflictError):
        omnispeed.bind(spec, [SnapKVPruner(site="llm.layer.0.attn", keep_ratio=0.5)])

    # 6. update_knobs rejects mutating structural `prune_layer`:
    tiny_m = TinyLLM(TinyLLMConfig(num_hidden_layers=4)).eval()
    with omnispeed.apply(tiny_m, [FastVPruner(prune_layer=1, keep_ratio=0.5)]) as rt:
        with pytest.raises(PlanConflictError):
            rt.update_knobs({"prune_layer": 2})


def test_moe_multi_skip_pad_union_per_token_topk_and_logit_underflow_regressions() -> None:
    """Regressions for MoE multi-Skip PAD union, per_token_top_k compaction, and extreme-logit masking."""
    from omnispeed.compressors._moe_math import compute_moe_routing

    # 1. Extreme logit gap (> 100) must NEVER pick masked expert 0 due to softmax 0.0 tie, and all-masked row gives 0 (no NaN):
    logits = torch.tensor([[50.0, 200.0, 1.0, 0.5], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    allow = torch.tensor([[False, True, True, True], [False, False, False, False]], dtype=torch.bool)
    eff_k = torch.tensor([2, 2], dtype=torch.int64)
    w, idx, sv = compute_moe_routing(logits, allow, eff_k, k_full=2, num_experts=4, norm_topk_prob=True)
    assert torch.isfinite(w).all()
    assert 0 not in idx[0].tolist()  # masked expert 0 strictly excluded!
    assert w[1].abs().sum().item() == 0.0 and (idx[1] == 4).all()

    # 2. MoE + multiple overlapping regular FFN Skips + PAD + per_token_top_k compaction (exact GPT-6 counterexample):
    cfg = TinyLLMConfig(num_hidden_layers=2, num_experts=4, num_experts_per_tok=2)
    mdl = TinyLLM(cfg).eval()

    class _TwoWholeSkips(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.0.ffn", timing="pre", phases=PREFILL_ONLY,
                    static_actions=(
                        Skip(Region(target="ffn", token_scope="vision")),
                        Skip(Region(target="ffn", token_scope="audio")),
                    ),
                ),
            ]

    class _PerTokK(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [SiteBinding(site="llm.layer.0.ffn", timing="pre", phases=PREFILL_ONLY)]

        def on_pre_site(self, ctx: Any) -> Any:
            n = ctx.modality_map.num_tokens
            return Replace(
                region=Region(target="ffn", token_scope="text"),
                replace_kind="operator_replace",
                variant="moe_topk",
                params=(("top_k", 1), ("per_token_top_k", torch.ones(n, dtype=torch.long))),
            )

    ids = torch.tensor([[5, 6, 11, 12], [0, 0, 13, 14]], dtype=torch.long)
    amask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.long)
    with omnispeed.apply(mdl, [_TwoWholeSkips(), _PerTokK()]) as rt:
        # Inject exact B=2 multimodal + left-PAD map (VISION + AUDIO + TEXT×2 + PAD×2 + TEXT×2) directly on layer 0 FFN:
        req = rt.enter_forward(phase="prefill", cache=None, raw_inputs={"input_ids": ids, "attention_mask": amask})
        try:
            from dataclasses import replace as dc_replace

            mods_1d = torch.tensor(
                [int(Modality.VISION), int(Modality.AUDIO), int(Modality.TEXT), int(Modality.TEXT),
                 int(Modality.PAD), int(Modality.PAD), int(Modality.TEXT), int(Modality.TEXT)],
                dtype=torch.int8,
            )
            base_mm = ModalityMap.for_text_only(
                domain="llm", version=0, batch_size=2, seq_len=4, device=torch.device("cpu"),
                valid_mask=amask.bool(), pad_side="left", host_sample_valid_counts=(4, 2),
            )
            mm_pad = dc_replace(
                base_mm,
                modality=mods_1d,
                host_modality_counts={int(Modality.VISION): 1, int(Modality.AUDIO): 1, int(Modality.TEXT): 4},
            )
            req.register_domain(mm_pad)
            x_in = torch.randn(2, 4, cfg.hidden_size)
            y_res = mdl.layers[0].mlp(x_in)
            y_out = y_res[0] if isinstance(y_res, tuple) else y_res
            assert y_out.shape == x_in.shape and torch.isfinite(y_out).all()
            assert y_out[0, 0].abs().sum().item() == 0.0  # VISION skipped
            assert y_out[0, 1].abs().sum().item() == 0.0  # AUDIO skipped
            assert y_out[0, 2].abs().sum().item() > 0.0   # TEXT preserved (NOT wiped by PAD double-count!)
            assert y_out[1, 2].abs().sum().item() > 0.0   # Sample 1 TEXT preserved!
        finally:
            rt.finish_forward(req, is_grad_enabled=False)


def test_moe_modulelist_gt16_decode_graph_policy_cpu() -> None:
    """Sparse-MoE ModuleList with num_experts > 16 resolves decode_graph='auto'->False and rejects True."""
    from omnispeed.core.types import BackendCapabilityError

    cfg = TinyLLMConfig(num_hidden_layers=1, hidden_size=16, intermediate_size=16, num_attention_heads=4, num_key_value_heads=2, num_experts=18, num_experts_per_tok=2)
    mdl = TinyLLM(cfg).eval()
    with omnispeed.apply(mdl, [], decode_graph="auto") as rt:
        assert rt.decode_graph is False
    with pytest.raises(BackendCapabilityError, match="ModuleList"):
        omnispeed.apply(mdl, [], decode_graph=True)

