[English](README.md) | 简体中文

# OmniSpeed 运行示例（`examples/`）

本目录提供 7 个自包含可运行脚本，覆盖图像、离线/流式视频、Omni 音视频、混合架构量化与 CUDA Graph，以及纯 CPU 自定义压缩器、只读探针、算子后端、新模态与新基座开发。

| 脚本 | 场景 | 单行命令 |
| --- | --- | --- |
| [01_quickstart_image.py](01_quickstart_image.py) | 图像 VLM（`VisionZip + FastV`）+ `rt.explain()` | `python examples/01_quickstart_image.py --model Qwen/Qwen2.5-VL-3B-Instruct --dry_run` |
| [02_video_and_streaming.py](02_video_and_streaming.py) | 离线 `FastVID` + 流式 `StreamingTOM`（`rt.streaming_session()`） | `python examples/02_video_and_streaming.py --model Qwen/Qwen2.5-VL-3B-Instruct --mode streaming --dry_run` |
| [03_omni_av_compression.py](03_omni_av_compression.py) | Omni 音视频（`OmniZip` / `SEATS` / `A-ToMe`）+ `ForwardTrace.assert_healthy()` | `python examples/03_omni_av_compression.py --model Qwen/Qwen2.5-Omni-3B --dry_run` |
| [04_hybrid_kv4_and_graph.py](04_hybrid_kv4_and_graph.py) | Hybrid（`Qwen3.5/3.8`）+ `kv_quant` + `weight_quant` + `decode_graph=True` | `python examples/04_hybrid_kv4_and_graph.py --model Qwen/Qwen3.5-4B --dry_run` |
| [05_custom_compressor.py](05_custom_compressor.py) | 纯 CPU `TinyLLM` 自定义 `@omnispeed.register` 压缩器（3 秒跑通） | `python examples/05_custom_compressor.py` |
| [06_custom_probe_and_operator.py](06_custom_probe_and_operator.py) | 只读探针 + `OpImpl` 对账 + `PrepareContext` 替换还原 + `LinearBackend`（纯 CPU） | `python examples/06_custom_probe_and_operator.py` |
| [07_custom_modality_and_backbone.py](07_custom_modality_and_backbone.py) | `register_modality` + 声明式 `ModelSpec`/`TowerSpec` + `register_backbone`（纯 CPU） | `python examples/07_custom_modality_and_backbone.py` |

脚本 `01–04` 均支持 `--dry_run`（免加载权重、免 GPU，`<0.1s` 完成 `bind()` 静态规划预检）；脚本 `05–07` 均在纯 CPU 上数秒跑通端到端闭环。
