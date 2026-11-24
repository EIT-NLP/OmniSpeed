# MWOP Masks: LLaVA-OneVision / Qwen2.5-VL

English | [简体中文](mwop_fixed_mask.zh.md)

MWOP is original research by the project author and collaborators, not an external algorithm reimplementation.
This page describes its OmniSpeed integration. Differences from the public version reflect versions and integration choices;
they do not by themselves establish implementation errors or provenance problems. Public-version experiment results do not directly transfer to this integration.

This page describes **MWOP in mask form**: fixed masks disable selected heads, attention paths, and FFN intermediate activations.
The framework algorithm ID is `fixed_mask`, with modality variant `fixed_mask.image_text`. These are the code and configuration names
used by MWOP masks, not a separate research method.
It uses existing model loading, analysis, ms-swift recovery training, and lmms-eval evaluation entry points, preserving parameter names, shapes, and native checkpoint weight formats.
This implementation does not include learnable gates, physical pruning, dedicated acceleration kernels, or dedicated speed tests, and does not port ShortV, RedundancyLens, YOPO, or DOP_V.

## Mask Semantics

All layer/component indices are zero-based. Listed indices indicate components to **disable**, not retain.

| Configuration key | Disabled computation |
| --- | --- |
| `heads` | Entire output of specified query heads before O projection, over valid prefill tokens |
| `v2v` | Attention edges from image queries to image keys |
| `t2v` | Attention edges from text queries after the image region to image keys |
| `t2t` | Attention edges from text queries after the image region to text keys in that same region |
| `ffn_all` | Specified FFN intermediate activations for all valid tokens |
| `ffn_vision` | Specified FFN intermediate activations for image tokens |
| `ffn_text` | Specified FFN intermediate activations for all valid non-image tokens, including text before images |

Path direction is query → key; path-text and FFN-text scopes differ. GQA uses query-head indices without modifying KV heads.
Path masks apply before softmax while preserving causality; if every key for a query/head is masked, its attention output is zero.
Head masks apply at `o_proj` input and FFN masks at `down_proj` input, covering LoRA branches on these projections during recovery training as well.

Current `mask_scope: prefill_only` masks only generation prefill; later decode steps with KV cache receive no new mask.
During teacher-forced training, masks apply to the full forward sequence without an existing KV cache, including answer tokens;
this is training forward, not generation prefill.
Validated scope is single-sample image input with eager/SDPA; video, packing, padding-free, FlashAttention, and kernels fusing/replacing these projections are unsupported.
LLaVA uses image positions after native multimodal expansion, including AnyRes tiles and image-newline tokens.

This is functional masking on dense computation. Disabled fractions do not represent reductions in parameter size, GPU memory, or latency; path masks may increase memory overhead.

## Generate a Manifest from Existing Taylor Analysis

Input is an existing `hierarchical_taylor.task_scores.json`, supporting flattened head/path scores and compact FFN vectors.

```bash
python -m omnispeed.fixed_mask.generate --scores runs/analysis/hierarchical_taylor.task_scores.json --ratios v2v=0.4,t2v=0.6,ffn_vision=0.4 --allocation layer --selection taylor --output masks/taylor.json
python -m omnispeed.fixed_mask.generate --scores runs/analysis/hierarchical_taylor.task_scores.json --ratios v2v=0.4,t2v=0.6,ffn_vision=0.4 --allocation layer --selection random --seed 42 --output masks/random.json
```

`layer` uses `floor(candidate count × ratio)` independently per layer; `global` allocates budgets across layers for the same component type.
Within each budget pool, Taylor computes average-tie percentile ranks per task, then selects components with the lowest cross-task mean.
Component types rank separately. The default is `normalized_taylor`; explicitly select `--family direct_removal_taylor` if needed.
Use `--head-group all|vision|text` for whole heads and `--tasks task_a task_b` to restrict tasks.
Random controls sample from identical candidate sets and budget pools, reproducibly for the same seed.
Candidate sets include only measured components; missing candidates across tasks or non-finite values cause errors.

## Evaluation and Recovery Training

Starting configurations:

- [Qwen2.5-VL](../../../configs/fixed_mask/qwen25_vl.yaml)
- [LLaVA-OneVision](../../../configs/fixed_mask/llava_onevision.yaml)

The few example indices illustrate configuration only; they are not recommended masks. Replace the stage's entire `config` with generated JSON, for example:

```python
import json
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path("configs/fixed_mask/qwen25_vl.yaml").read_text(encoding="utf-8"))
cfg["pipeline"]["stages"][0]["config"] = json.loads(Path("masks/taylor.json").read_text(encoding="utf-8"))
Path("mask_experiment.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
```

Set the appropriate model path and `OMNISPEED_RUN_DIR`; training also requires `OMNISPEED_TRAIN_DATASET`.
Inspect `omnispeed eval --config mask_experiment.yaml --plan_only` and
`omnispeed train --config mask_experiment.yaml --plan_only`, then remove `--plan_only` to execute.
Training examples use LoRA; for full-parameter recovery, set `tuner_type: full` and remove LoRA-only fields.
Masks add no parameters; gradients continue through unmasked native computation paths.

You can append an existing `zoo_prune.image` or `pyramid_drop.image` stage. Use `execution_phase: forward` for training and a generate configuration supported by the corresponding binding for generation.
Choose one of these two token methods, retaining existing binding mutual-exclusion constraints.
The mask stage always uses `prepare`, installing before token compression.
Image positions retained by ZOO-Prune and positions after each PyramidDrop token removal are synchronized to the mask while preserving original text-region identities.
The current PyramidDrop combination supports inter-layer boundaries; its token scoring still uses the framework's existing independent implementation.
Other methods and modality-branch replacements are not yet integrated as mask combinations.

## Saving, Reloading, and Validation Boundaries

Full-model `save_pretrained` saves `fixed_mask.json` and records masks in model config.
Native ms-swift save hooks also save this file in LoRA checkpoints.
When evaluating or resuming from a checkpoint, the framework checks configured masks against saved manifests; missing stages or different masks cause errors.
LoRA evaluation loads the adapter's specified original backbone, merges the adapter, then installs the same mask.

When using native Transformers / PEFT APIs directly, install masks explicitly:

```python
from omnispeed.fixed_mask.runtime import install_fixed_mask, save_fixed_mask, load_fixed_mask

session = install_fixed_mask(model, mask_spec, backbone="qwen25_vl")
# After PEFT wrapping, save_pretrained alone saves only the adapter; also call:
save_fixed_mask(peft_model, "adapter_checkpoint")
# Restore Mask on a freshly loaded native model, then wrap or load the adapter:
session = load_fixed_mask(reloaded_model, "adapter_checkpoint")
```

Masks are not built-in Transformers configuration behavior; `from_pretrained` alone does not install execution hooks.

Historical CPU tests cover native-small-model empty-mask equivalence, full-head/FFN masking, path causality, fully masked rows,
both gradient-checkpoint recomputation modes, ZOO/PyramidDrop combinations, native generation, AnyRes, LoRA updates, full/adapter weight reload, and Swift model-save boundaries.
Full ms-swift CLI training or quality benchmarks have not run on real large-model GPUs. Registry evidence remains declared and does not establish compression quality or speed gains.

The historical record is 129 passed with Python 3.10.18, PyTorch 2.8.0 CPU, Transformers 4.57.3, and PEFT 0.19.1.
This record was imported with `0f08f20` on 2026-11-14. Original test date and source commit were not recorded; it is not a retest of the current version.
Current installation requires Python 3.11; see the [installation guide](../../guides/installation.md).
