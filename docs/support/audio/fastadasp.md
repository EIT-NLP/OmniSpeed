# FastAdaSP: Weighted Audio Token Merging inside the LLM

English | [简体中文](fastadasp.zh.md)

> Lifecycle: `target`. The implementation and candidate eval/train configurations are available for explicit validation but have not entered the formal
> active registry. See [six candidate methods](candidate_methods.md) for activation gaps.

Platform plugin: `fastadasp_weighted_token_merging`. Integration follows the EMNLP 2024 Industry Track paper
*FastAdaSP: Multitask-Adapted Efficient Inference for Large Speech Language Model*
and official `code/FastAdaSP/Qwen-Audio/modeling_qwen.py`.

## Paper-to-platform Mapping

| Paper/official step | Platform implementation |
| --- | --- |
| Process audio features after the self-attention residual and before FFN | New target `llm_decoder_layer_post_attention_audio_tokens`; merge after native attention/KV-cache execution, then run native MLP on the shortened sequence |
| Adjacent-Key cosine similarity (Equation 4) | Current-layer decoder Keys after native M-RoPE; adjacent similarity in audio temporal order |
| Accumulated attention over all prompt queries and heads (Equation 5) | `full_prompt_received_attention`; explicitly recompute current-layer causal attention without requiring returned attention matrices |
| Top-k adjacent boundaries form contiguous merging clusters | `weighted_adjacent_token_merge()` stably selects boundaries and forms clusters according to Algorithm 1 |
| Attention-weighted cluster mean (Equation 6) | `attention_weighted_mean`, retaining each cluster's first token absolute position |
| Single-layer merging for sparse tasks | `schedule.task_mode: sparse`; `activation_scope.layers` specifies one zero-based layer |
| Per-layer constant / decay for dense tasks | Merge from the specified layer onward; decay decreases linearly to 0 at the final layer |
| Compress only during Prefill | Decode neither rescores nor merges; reads native `DynamicCache` using each layer's input layout |

This execution path does not copy the entire official Qwen-Audio model. The Qwen2.5-Omni controller continues to maintain
causal masks, native M-RoPE, per-layer physical KV lengths, and multiple audio spans; FastAdaSP owns only its paper algorithm and schedule.

## Run

The default configuration uses 50% merging for sparse tasks at zero-based layer 3:

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
bash scripts/eval/lmms_eval/qwen25_omni_1gpu_aud_fastadasp.sh --plan_only
```

For dense tasks, change configuration to:

```yaml
schedule:
  task_mode: constant  # or decay
  merge_ratio: 0.1
  minimum_keep_tokens: 1
activation_scope:
  layers: [3]          # starting layer for constant/decay, zero-based
  lifecycle: prefill_only
```

As in official code, `merge_ratio` is the fraction of the current audio length merged at each active layer. Constant/decay
applies layer by layer, so final retention is not simply `1 - merge_ratio`.

## Known Validation Boundaries

- The paper uses Transfer Entropy to choose sparse-task layers offline. The official repository does not publish an evaluation pipeline or automatic TE search. The platform requires explicitly writing offline-selected layers into `activation_scope.layers`; it does not invent automatic layer-selection results.
- v2 Algorithm/catalog exposes candidate `eval` and `train` interfaces; exact SupportUnits remain
  `declared`, not a formal training claim. The paper and official code use training-free inference;
  train configurations are candidate experiments training Qwen Thinker under fixed FastAdaSP merging rules. A real 3B
  representative scenario records compression, finite non-zero input gradients, and generation without repeated selection; see
  [candidate status](candidate_methods.md#validated-representative-fastadasp-scenario). Other configurations'
  gradient-checkpoint backward, full training save/restore, and convergence still require separate validation.
- Configurations can be used directly for real-checkpoint smoke tests, but quality, throughput, and memory conclusions require target-task/target-hardware measurement. Code integration alone does not reproduce paper table values.
