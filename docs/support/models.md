English | [简体中文](models.zh.md)

# Supported Models

OmniSpeed v1.0 supports **7 production multimodal model families** plus **2 lightweight CPU test backbones**, all discovered declaratively from `config.json` without loading weights.

## Production Multimodal Backbones

| Family | Adapter Module | Architecture & Modalities | `transformers` Range | Key Capabilities |
| --- | --- | --- | --- | --- |
| **Qwen2.5-VL** | `omnispeed/backbones/qwen25_vl.py` | Dense VLM (Image, Video, Text); 3D M-RoPE; 2×2 ViT merger | `>=4.57,<4.58` | Full 5-action, `B>=1` padded & `packed_1d`, KV-4bit, Decode CUDA Graph, Tier-2 GPU Loop |
| **Qwen3-VL** | `omnispeed/backbones/qwen3_vl.py` | Dense VLM (Image, Video, Text) with `DeepStack` multi-scale vision | `>=4.57,<4.58` | Full 5-action, `DeepStack` alignment, KV-4bit, Decode CUDA Graph |
| **Qwen3-VL-MoE** | `omnispeed/backbones/qwen3_vl_moe.py` | Sparse-MoE VLM (Image, Video, Text) + `DeepStack` | `>=4.57,<4.58` | Full 5-action + `Region.experts` MoE routing/skipping |
| **Qwen3.5 / Qwen3.8** | `omnispeed/backbones/qwen35.py` | Hybrid `3:1 GatedDeltaNet` linear-attention + full-attention VLM / LLM (`qwen3_5`, `qwen3_next`) | `>=4.57` *(native on `>=5.2`; built-in compat on `4.57.3`)* | `RecurrentLayerState`, `state_groups` modal-bucketed skipping, Hybrid Decode CUDA Graph, KV-4bit on full-attn layers, `mtp.*` bypass |
| **Qwen2.5-Omni** | `omnispeed/backbones/qwen25_omni.py` | Omni Thinker (Image, Video, Audio, Text); `2s`-chunk TMRoPE | `>=4.57,<4.58` | Multi-tower vision+audio compression (`A-ToMe`, `OmniZip`, `SEATS`), zero-sync Decode Graph *(Talker speech synthesis deferred)* |
| **Qwen3-Omni-MoE** | `omnispeed/backbones/qwen3_omni_moe.py` | Sparse-MoE Omni Thinker (Image, Video, Audio, Text) | `>=4.57,<4.58` | N-tower vision+audio + Sparse-MoE `Region.experts` *(Talker deferred)* |
| **LLaVA-OneVision** | `omnispeed/backbones/llava_ov.py` | Dense VLM (Image, Multi-Image, Video, Text) | `>=4.57,<4.58` | Full 5-action; native `llava` checkpoints supported via opt-in `LLaVA-NeXT` submodule |

## CPU Reference & Testing Backbones

| Family | Adapter Module | Purpose |
| --- | --- | --- |
| **TinyLLM** | `omnispeed/backbones/tiny_llm.py` | Fast pure-CPU GQA / MoE decoder for unit tests and custom compressor development (`examples/05_custom_compressor.py`) |
| **TinyLoopLLM** | `omnispeed/backbones/tiny_loop_llm.py` | Pure-CPU recursive depth-loop reference backbone verifying frozen multi-round KV reads & loop invariants |

Inspect any checkpoint's declarative schema in Python:

```python
import json, omnispeed
spec = omnispeed.get_model_spec(json.loads(open("/path/to/model/config.json").read()))
print(spec.to_dict()["family"], spec.to_dict()["supported_transformers"])
```
