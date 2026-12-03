[English](models.md) | 简体中文

# 支持模型矩阵

OmniSpeed v1.0 原生支持 **7 大真实多模态基座家族** 与 **2 个轻量纯 CPU 测试基座**，全部支持从 `config.json` 毫秒级声明式探测（免加载权重）。

## 生产级多模态基座

| 模型家族 | 适配器模块 | 架构与模态 | `transformers` 区间 | 核心支持特性 |
| --- | --- | --- | --- | --- |
| **Qwen2.5-VL** | `omnispeed/backbones/qwen25_vl.py` | 稠密 VLM（图像/视频/文本）；3D M-RoPE；2×2 ViT 合并 | `>=4.57,<4.58` | 全五动作、`B>=1` Padding 与 `packed_1d`、KV-4bit、Decode CUDA Graph、Tier-2 GPU Loop |
| **Qwen3-VL** | `omnispeed/backbones/qwen3_vl.py` | 稠密 VLM（图像/视频/文本）+ `DeepStack` 多尺度视觉注入 | `>=4.57,<4.58` | 全五动作、`DeepStack` 索引对齐、KV-4bit、Decode CUDA Graph |
| **Qwen3-VL-MoE** | `omnispeed/backbones/qwen3_vl_moe.py` | Sparse-MoE VLM（图像/视频/文本）+ `DeepStack` | `>=4.57,<4.58` | 全五动作 + `Region.experts` MoE 专家屏蔽与路由 |
| **Qwen3.5 / Qwen3.8** | `omnispeed/backbones/qwen35.py` | 混合 `3:1 GatedDeltaNet` 线性注意力 + 全注意力 VLM / LLM（`qwen3_5`、`qwen3_next`） | `>=4.57` *（`>=5.2` 走原生；`4.57.3` 走内置兼容层）* | `RecurrentLayerState`、`state_groups` 模态分桶跳算、混合 Decode CUDA Graph、全注意力层 KV-4bit、`mtp.*` 旁路 |
| **Qwen2.5-Omni** | `omnispeed/backbones/qwen25_omni.py` | 全模态 Thinker（图像/视频/音频/文本）；2s 分块 TMRoPE | `>=4.57,<4.58` | 视听多塔联合压缩（`A-ToMe`、`OmniZip`、`SEATS`）、零同步 Decode Graph *（语音生成 Talker 暂缓）* |
| **Qwen3-Omni-MoE** | `omnispeed/backbones/qwen3_omni_moe.py` | Sparse-MoE 全模态 Thinker（图像/视频/音频/文本） | `>=4.57,<4.58` | N-塔视听融合 + Sparse-MoE `Region.experts` *（Talker 暂缓）* |
| **LLaVA-OneVision** | `omnispeed/backbones/llava_ov.py` | 稠密 VLM（单图/多图/视频/文本） | `>=4.57,<4.58` | 全五动作；原生 `llava` 权重可通过按需子模块 `LLaVA-NeXT` 加载 |

## 纯 CPU 参考与测试基座

| 基座 | 适配器模块 | 用途 |
| --- | --- | --- |
| **TinyLLM** | `omnispeed/backbones/tiny_llm.py` | 极速纯 CPU GQA / MoE 解码器，用于单测与自定义压缩器开发（见 `examples/05_custom_compressor.py`） |
| **TinyLoopLLM** | `omnispeed/backbones/tiny_loop_llm.py` | 纯 CPU 递归深度循环参考基座，验证多轮冻结 KV 读取与循环不变量 |

可通过 Python 一行导出任意权重的声明式规格：

```python
import json, omnispeed
spec = omnispeed.get_model_spec(json.loads(open("/path/to/model/config.json").read()))
print(spec.to_dict()["family"], spec.to_dict()["supported_transformers"])
```
