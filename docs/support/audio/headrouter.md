# HeadRouter: Dynamic Head-weight Audio Token Pruning inside the LLM

English | [简体中文](headrouter.zh.md)

> Lifecycle: `target`. The implementation and candidate eval/train configurations are available for explicit validation but have not entered the formal
> active registry; see [six candidate methods](candidate_methods.md) for activation gaps.

Platform plugin: `headrouter_dynamic_audio_pruning`. The paper is
*HeadRouter: Dynamic Head-Weight Routing for Task-Adaptive Audio Token Pruning in Large Audio Language Models*
(arXiv:2604.23717v1); the official implementation is in the sibling project `code/HeadRouter/`.

## Platform Mapping

| Paper/official step | Platform implementation |
| --- | --- |
| Use Q/K from layer `M-1`, default `M=2` | `activation_scope.layers: [1]`: prune after layer 1 output, before entering layer 2 |
| No-RoPE text-to-audio probe using initial `inputs_embeds` and layer `M-1` Q/K | Controller stores initial embeddings only for current Prefill; `HeadRouterLLMStrategy.score_audio_tokens()` explicitly ignores position embeddings |
| Per-head entropy selectivity and standard-deviation routing signal | `compute_selectivity()` and `gaussian_route()` |
| Gaussian soft mixing of semantic / uniform / acoustic profiles | Built-in official Qwen2.5-Omni-3B layer-1 profile, centers `0.030/0.036/0.042`, `sigma=0.006` |
| Head-weighted Token importance | `weighted_token_importance()` |
| `floor(N * (1-r))` Top-K with temporal order restored | `headrouter_output_length()` and `select_indices()` |
| Select once during Prefill only | Reuse Qwen2.5-Omni `llm_token` controller; bypass during Decode |

The controller maintains compressed causal masks, absolute M-RoPE positions, per-layer physical KV layouts, training labels, and gradient-checkpoint replay. The HeadRouter strategy does not copy or replace the entire official Transformers model.

Eval configuration: `configs/eval/lmms_eval/qwen25_omni_aud_headrouter.yaml`. Default retention is 40% of audio tokens, matching official quick-start `pruning_ratio=0.6`.

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
bash scripts/eval/lmms_eval/qwen25_omni_1gpu_aud_headrouter.sh --plan_only
```

## Profile Boundaries

The bundled profile corresponds only to the officially published Qwen2.5-Omni-3B, layer 1, 16 heads. For another head count, probe layer, or independently calibrated profile, supply in stage `config`:

```yaml
config:
  profile_dir: /path/to/profiles       # semantic.json / uniform.json / acoustic.json
  routing_config: /path/to/routing.json
```

A profile/model head-count mismatch fails explicitly rather than falling back to uniform. The evaluation compression report records per-sample `selectivity_spread` and three-way routing coefficients.

## Boundaries Relative to the Paper

Paper ablations mention Frame pre-filtering; public `configure_headrouter()` actually sets `frame=False` and `sss_alpha=0.0`. This plugin follows the public code's no-RoPE QK probe, Gaussian routing, and direct Top-K, without adding Frame pre-filtering or score smoothing.

v2 Algorithm/catalog `eval`/`train` means only that candidate entry points exist; exact SupportUnits remain
`declared`. There is currently no real 3B Prefill/Decode, gradient-checkpoint backward, complete Swift
checkpoint/Manifest, or target-scale MMAU evidence. Configuration existence or a bundled profile therefore does not establish
formal evaluation/training support.
