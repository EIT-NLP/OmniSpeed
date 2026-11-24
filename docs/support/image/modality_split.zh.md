# 稠密 Qwen 的分模态模块替换

[English](modality_split.md) | 简体中文

本模块在选定的 decoder Attention 和 FFN 模块上安装可微分的物理 gather/operator/scatter 包装器。
支持 Transformers 4.57.3 的稠密 Qwen2.5-VL 和 Qwen3-VL 模型，
包括其 text-model 类。

## 平台 pipeline 入口

现有 `qwen3_vl_attention_replacement` 和 `qwen3_vl_ffn_replacement`
算法现已在两个 Qwen 系列上提供 `.image_llm` variant。平台将它们的
`prepare` binding 联合编译为一个分模态 session。
在所选 stage 中使用 `modalities: [image]`；`.shared_llm`
variant 仍是独立的整模块替换路径，仅适用于 Qwen3-VL。

现有训练配方包括 [Qwen2.5-VL 全参数 SFT](../../../configs/modality_split/qwen25_vl_sft.yaml)、
[Qwen3-VL 全参数 SFT](../../../configs/modality_split/qwen3_vl_sft.yaml) 和
[Qwen3-VL LoRA](../../../configs/modality_split/qwen3_vl_lora_sft.yaml)。
它们使用公共 `omnispeed train --config ...` 入口及原生 ms-swift；
可选的 [shell wrapper](../../../scripts/train/modality_split_sft.sh) 将参数转发到
同一入口。先填写各配方要求的模型、数据集和输出变量。

精确 `.image_llm` SupportUnit 仍为 `declared`。配方存在及下述
CPU 训练桥测试不能证明完整 GPU Swift CLI 训练／恢复
已经通过。直接使用 Python 时，应在创建 optimizer 前
安装下面的包装器。

## 直接 Python 入口

```python
from omnispeed.modality_split import (
    install_modality_split, native_state_dict,
    save_modality_split, load_modality_split,
)

spec = {
    "schema_version": 1,
    "backbone": "qwen3_vl",  # or qwen25_vl
    "attention": {"layers": [0], "image_operator": "window", "config": {}},
    "ffn": {"layers": [0], "image_operator": "two_layer_mlp",
            "config": {"bottleneck_dim": 1024}},
}
session = install_modality_split(model, spec)  # BEFORE creating optimizer
```

两个分支均可选，但至少要选择一层。图像 Attention 支持
`full`、`skip`、`window`、`cnn`、`linear`、`lolcats`、`nha`；图像 FFN 支持
`native`、`skip`、`low_rank`、`two_layer_mlp`。非原生算子的配置键
沿用现有 Qwen3 replacement 构造器。Window 仅接受
`local_left`（默认 127）和 `debug`：不能更改因果约束、当前 Token 可见性，
也不能增加 prefix/stride/global 等额外 key。

文本 Attention 使用原 checkpoint 的投影、Qwen3 Q/K norm
（Qwen2.5 没有）、旋转位置坐标、缩放、因果规则和 dropout，
由 PyTorch SDPA 执行。图像 full 在图像子序列上使用相同计算。
其他图像 mixer 调用未改动的现有 Qwen3 数值 kernel。
调用这些 kernel 前，会将 Qwen2.5 的多模态旋转通道分段显式组装为
标准 cosine/sine 张量。
原始序列位置不会被紧凑索引替代。

各样本、各模态分别 gather；padding 不参与投影。
Skip 返回零分支增量，不执行图像投影，也不占用图像缓存槽位。
残差加法由 decoder 负责。跨模态边仅在**所选 Attention 模块**中排除；
原生／未选层仍可混合模态。同一样本中更早的图像
属于因果图像子序列。

## 输入与训练

普通 conditional-generation 调用通过 `input_ids ==
model.config.image_token_id` 推断图像位置。使用 `inputs_embeds` 调用
conditional-generation 模型时，必须提供形状为 `[batch, current_length]` 的 `modality_image_mask`，
即使输入全为文本。仅 embedding 的调用仍须提供
底层模型要求的 position IDs／padding 元数据。直接调用没有 image-token 配置的 text-model 时，
默认视为全文本，也可传入同样的
显式图像 mask。可选参数使用关键字传递。

仅支持未 packing 的样本，padding mask 可省略或为二维二值矩阵。
视频 Token／pixels／grids、packing 元数据、重置的文本位置及四维／自定义
Attention mask 均会明确拒绝。不要拼接 packed 序列后隐藏
其边界：无法从任意 embedding 推断这些边界。

每次 forward 克隆布局，并通过 decoder kwargs 传递。每个 decoder
forward 绑定自己的 `ContextVar`，梯度检查点
重算也如此。不维护可变的“上次 mask”状态。注册后的新增图像权重
对 optimizer 可见。全参数 SFT 使用 `use_cache=False`；不支持带缓存的循环
训练。train/eval 模式继承原模型。

## 生成与缓存

动态生成缓存维护全局原始序列时钟，以及按层／样本／模态分别压缩的
紧凑缓存。原生层保留正常 KV 存储。
CNN/linear/LoLCATs/NHA 在各紧凑分支中复用原 kernel 的缓存／循环状态归属。
已有 greedy 和 beam 生成测试。必须从无缓存或空 `DynamicCache` 开始；
非空的不相关缓存或静态缓存会被拒绝。
不支持 speculative/cropped 生成及缓存建立后的 batch 扩展。
`cache.reset()` 清除紧凑／循环状态，重建空原生存储，
并重置全局时钟；之后复用等同于新缓存。原生
sliding-attention 配置会在安装时被拒绝，因为此协议不支持被截断的
原生缓存偏移。

支持使用普通 `input_ids` 生成。显式
`modality_image_mask` 仅适用于直接 forward／训练：HF generation
目前会在参数校验时拒绝该关键字，因此不支持带显式 mask 的
纯 embedding 生成。

## Checkpoint

```python
model.save_pretrained(directory, state_dict=native_state_dict(model))
processor.save_pretrained(directory)
save_modality_split(model, directory)

restored = NativeQwenClass.from_pretrained(directory)
session = load_modality_split(restored, directory)
```

`native_state_dict` 按原始 HF 名称导出**训练后的**原生权重，
不含新注册的图像算子。`modality_split.json` 保存精确的
纯 spec；`modality_split.pt` 保存每个所选包装器的完整状态，
包括训练后的原生权重和图像替换权重。单独 sidecar 不
包含未选模块或视觉编码器；完整模型恢复必须按上例同时保存
原生 checkpoint。加载时先安装，再严格
恢复所选状态。`session.uninstall()` 恢复训练后的原模块
及原 forward，并移除仅图像分支的参数。

## 验证边界

`tests/integration/test_modality_split_cpu.py` 使用原生 tiny 模型覆盖两个 Qwen 系列：
全文本 identity、window Attention 与 low-rank 图像 FFN、
像素输入 backward、梯度检查点重放一致性、训练后原生／sidecar
保存与重载、混合输入增量解码、缓存 reset、greedy/beam
生成，以及四阶段示例 pipeline 的训练桥和恢复。
直接增量 forward 必须提供原生 `cache_position`；`generate`
会自动管理它。

此 CPU 测试集不证明所有算子组合、CUDA/BF16 数值
一致性、完整预训练模型 benchmark 或完整原生 Swift CLI 训练／恢复已通过。
量化、tensor parallel、编译和分布式执行均未验证。
