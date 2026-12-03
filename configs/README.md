English | [简体中文](README.zh.md)

# Compression Recipe Configs

Ready-to-use YAML recipes grouped by modality and acceleration scenario. Every recipe can be passed directly to `omnispeed {train, eval, profile, analyze} --recipe <path>` or loaded in Python via `omnispeed.parse_recipe("<path>")`.

## Recipe Index

| Category | File | Methods Composed | Compression Stages | Target Backbones |
| --- | --- | --- | --- | --- |
| Image | [image/visionzip_fastv.yaml](image/visionzip_fastv.yaml) | `visionzip` + `fastv` | Projector + LLM | Qwen2.5-VL, Qwen3-VL, LLaVA-OneVision |
| Image | [image/bifocal_mwop.yaml](image/bifocal_mwop.yaml) | `bifocal` + `mwop` | Cross-stage (ViT→Projector→LLM) + LLM | Qwen2.5-VL, Qwen3-VL |
| Video (Offline) | [video/fastvid.yaml](video/fastvid.yaml) | `fastvid` | Projector | Qwen2.5-VL, Qwen3-VL, LLaVA-OneVision |
| Video (Streaming) | [video/streamingtom.yaml](video/streamingtom.yaml) | `streamingtom` | Projector (streaming) | Qwen2.5-VL, Qwen3-VL (with `rt.streaming_session()`) |
| Audio | [audio/a_tome.yaml](audio/a_tome.yaml) | `a_tome` | Audio Encoder | Qwen2.5-Omni, Qwen3-Omni-MoE |
| Omni | [omni/omnizip.yaml](omni/omnizip.yaml) | `omnizip` | Cross-tower (Audio→Vision Projector) | Qwen2.5-Omni, Qwen3-Omni-MoE |
| Omni | [omni/seats.yaml](omni/seats.yaml) | `seats` | Cross-stage (Projector + LLM mid/late) | Qwen2.5-Omni, Qwen3-Omni-MoE |
| Hybrid & Quant | [hybrid_and_quant/qwen35_kv4_w4.yaml](hybrid_and_quant/qwen35_kv4_w4.yaml) | `kv_quant` + `weight_quant` | LLM (KV-Cache + Weights) | Qwen3.5 / Qwen3.8, Qwen2.5-VL, Qwen3-VL |

## YAML Structure, Stage Resolution & `site` Overrides

Recipes use a flat `recipe:` list rather than rigid `encoder: / projector: / llm:` nesting:

```yaml
recipe:
  # Stage: Projector (auto-resolved by VisionZipPruner.bindings(spec))
  - method: visionzip
    keep_ratio: 0.5
  # Stage: LLM (auto-resolved to llm.layer.2.block; override with optional `site`)
  - method: fastv
    prune_layer: 2
    keep_ratio: 0.5
```

- **Why flat instead of nested by stage?** Many methods span multiple stages or towers (e.g., `bifocal` reads ViT attention, prunes at Projector, and refines in LLM; `seats` spans Projector + LLM mid/late layers; `omnizip` bridges Audio and Vision towers). Each compressor declares its target sites declaratively in `bindings(spec: ModelSpec)` so one portable YAML works across different model families without hardcoding model-specific path names.
- **Explicit site overrides**: Most single-site and operator methods accept an optional `site` parameter (for example `site: llm.layer.2.block` on `fastv` or `site: llm.layer[*].block` on `weight_quant`) to pin an exact stage/site.
- **Inspecting exact resolved stages & sites**: Run `--dry_run` (or `omnispeed.bind(cfg, recipe).to_dict()`) to print the resolved `"plan"` before loading model weights.

Runtime execution options (such as `decode_graph=True`, `fuse_projections=True`, or `cache_mode="static"`) are orthogonal to the compression recipe and controlled via `omnispeed.apply(model, recipe, ...)` or CLI `--preset {eager, static, full}`:

```bash
# Instant <0.05s preflight & resolved stage/site plan inspection without loading weights:
omnispeed profile --model /path/to/Qwen2.5-VL-3B-Instruct --recipe configs/image/visionzip_fastv.yaml --dry_run

# Fair 3-tier benchmark comparison (baseline vs full):
omnispeed profile --model /path/to/Qwen2.5-VL-3B-Instruct --recipe configs/image/bifocal_mwop.yaml --num_images 1 --compare baseline,full
```
