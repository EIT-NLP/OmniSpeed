[English](README.md) | 简体中文

# 压缩配方配置（`configs/`）

本目录按模态与加速场景提供开箱即用的 YAML 压缩配方。所有配方均可直接传给 `omnispeed {train, eval, profile, analyze} --recipe <path>`，或在 Python 中通过 `omnispeed.parse_recipe("<path>")` 加载。

## 配方索引

| 分类 | 文件 | 组合方法 | 作用阶段 | 适用基座 |
| --- | --- | --- | --- | --- |
| 图像 | [image/visionzip_fastv.yaml](image/visionzip_fastv.yaml) | `visionzip` + `fastv` | Projector + LLM | Qwen2.5-VL、Qwen3-VL、LLaVA-OneVision |
| 图像 | [image/bifocal_mwop.yaml](image/bifocal_mwop.yaml) | `bifocal` + `mwop` | 跨阶段（ViT→Projector→LLM）+ LLM | Qwen2.5-VL、Qwen3-VL |
| 离线视频 | [video/fastvid.yaml](video/fastvid.yaml) | `fastvid` | Projector | Qwen2.5-VL、Qwen3-VL、LLaVA-OneVision |
| 流式视频 | [video/streamingtom.yaml](video/streamingtom.yaml) | `streamingtom` | Projector（流式） | Qwen2.5-VL、Qwen3-VL（配合 `rt.streaming_session()`） |
| 音频 | [audio/a_tome.yaml](audio/a_tome.yaml) | `a_tome` | Audio Encoder | Qwen2.5-Omni、Qwen3-Omni-MoE |
| Omni | [omni/omnizip.yaml](omni/omnizip.yaml) | `omnizip` | 跨塔前端（Audio→Vision Projector） | Qwen2.5-Omni、Qwen3-Omni-MoE |
| Omni | [omni/seats.yaml](omni/seats.yaml) | `seats` | 跨阶段（Projector + LLM 中/晚层） | Qwen2.5-Omni、Qwen3-Omni-MoE |
| 混合架构与量化 | [hybrid_and_quant/qwen35_kv4_w4.yaml](hybrid_and_quant/qwen35_kv4_w4.yaml) | `kv_quant` + `weight_quant` | LLM（KV 缓存 + 权重） | Qwen3.5 / Qwen3.8、Qwen2.5-VL、Qwen3-VL |

## YAML 结构、阶段解析与 `site` 覆写

配方采用扁平的 `recipe:` 列表，而非在外层硬套 `encoder: / projector: / llm:` 分组：

```yaml
recipe:
  # 阶段：Projector（由 VisionZipPruner.bindings(spec) 自动解析视觉投影器切点）
  - method: visionzip
    keep_ratio: 0.5
  # 阶段：LLM（自动解析至 llm.layer.2.block，亦可用可选 `site` 参数显式覆写）
  - method: fastv
    prune_layer: 2
    keep_ratio: 0.5
```

- **为何不按阶段嵌套分组？** 许多方法天然横跨多个阶段或模态塔（如 `bifocal` 横跨 ViT→Projector→LLM、`seats` 横跨前端 Projector 与 LLM 中/晚层、`omnizip` 跨音频与视觉双塔）。各方法在 `bindings(spec: ModelSpec)` 中声明式解析目标切点，使同一份 YAML 可跨不同模型家族直接复用（无需手写各基座内部路径名）。
- **显式覆写切点**：大部分单切点与算子压缩方法支持可选 `site` 参数（例如 `fastv` 的 `site: llm.layer.2.block`、`weight_quant` 的 `site: llm.layer[*].block`），可按需锁定精确阶段与层级。
- **查看精确解析结果**：运行 `--dry_run`（或 `omnispeed.bind(cfg, recipe).to_dict()`）即可在不加载权重的前提下输出 `"plan"`，查看每个方法实际绑定的阶段与切点。

运行时执行选项（如 `decode_graph=True`、`fuse_projections=True`、`cache_mode="static"`）与压缩配方正交，通过 `omnispeed.apply(model, recipe, ...)` 或 CLI `--preset {eager, static, full}` 控制：

```bash
# 毫秒级静态预检与阶段/切点绑定计划导出（不加载权重）：
omnispeed profile --model /path/to/Qwen2.5-VL-3B-Instruct --recipe configs/image/visionzip_fastv.yaml --dry_run

# 公平对比基准（baseline vs full）：
omnispeed profile --model /path/to/Qwen2.5-VL-3B-Instruct --recipe configs/image/bifocal_mwop.yaml --num_images 1 --compare baseline,full
```
