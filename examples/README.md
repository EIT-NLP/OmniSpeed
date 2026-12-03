English | [简体中文](README.zh.md)

# OmniSpeed Examples

Self-contained, runnable Python scripts demonstrating OmniSpeed v1.0 across image, video, streaming, omni, hybrid/quantization, and extensibility development (compressors, read-only probes, operators, modalities, and backbones).

| Script | Scenario | Quick Command |
| --- | --- | --- |
| [01_quickstart_image.py](01_quickstart_image.py) | Image VLM (`VisionZip + FastV`) + `rt.explain()` | `python examples/01_quickstart_image.py --model Qwen/Qwen2.5-VL-3B-Instruct --dry_run` |
| [02_video_and_streaming.py](02_video_and_streaming.py) | Offline `FastVID` & streaming `StreamingTOM` (`rt.streaming_session()`) | `python examples/02_video_and_streaming.py --model Qwen/Qwen2.5-VL-3B-Instruct --mode streaming --dry_run` |
| [03_omni_av_compression.py](03_omni_av_compression.py) | Omni AV (`OmniZip` / `SEATS` / `A-ToMe`) + `ForwardTrace.assert_healthy()` | `python examples/03_omni_av_compression.py --model Qwen/Qwen2.5-Omni-3B --dry_run` |
| [04_hybrid_kv4_and_graph.py](04_hybrid_kv4_and_graph.py) | Hybrid (`Qwen3.5/3.8`) + `kv_quant` + `weight_quant` + `decode_graph=True` | `python examples/04_hybrid_kv4_and_graph.py --model Qwen/Qwen3.5-4B --dry_run` |
| [05_custom_compressor.py](05_custom_compressor.py) | Custom `@omnispeed.register` compressor on CPU `TinyLLM` (<3s) | `python examples/05_custom_compressor.py` |
| [06_custom_probe_and_operator.py](06_custom_probe_and_operator.py) | Read-only probe + `OpImpl` parity + `PrepareContext` replace/restore + `LinearBackend` (CPU) | `python examples/06_custom_probe_and_operator.py` |
| [07_custom_modality_and_backbone.py](07_custom_modality_and_backbone.py) | `register_modality` + declarative `ModelSpec`/`TowerSpec` + `register_backbone` (CPU) | `python examples/07_custom_modality_and_backbone.py` |

Scripts `01–04` accept `--dry_run` to validate recipes against `config.json` in `<0.1s` without loading model weights or needing a GPU; scripts `05–07` run end-to-end on CPU in seconds.
