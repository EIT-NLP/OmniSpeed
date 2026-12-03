[English](custom_backbone.md) | 简体中文

# 接入新多模态基座与新模态

OmniSpeed 通过 `omnispeed/backbones/`（L2 层）的声明式 `ModelSpec` 适配器与 `omnispeed/core/modality.py`（L1 层）的开放模态注册表，将压缩算法（L3）与具体模型家族彻底解耦。核心 `bind()` 与 `Runtime` 中**零模型名硬编码分支**。

## 注册开放新模态（`register_modality`）

内置模态编码（`PAD=0`、`TEXT=1`、`VISION=2`、`VIDEO=3`、`AUDIO=4`、`SYSTEM=5`）与 KV 作用域标签（`0..15`）已永久冻结以保障 Checkpoint 兼容。新增媒体模态（如 `"pointcloud"`、`"depth"`、`"timeseries"`）通过 `register_modality()` 动态分配至 `[16, 127]` 的 `int8` 空间，其编码本身即兼作无冲突的 KV 作用域标签：

```python
import omnispeed
from omnispeed import get_modality, list_modalities, register_modality

PC_MOD = register_modality("pointcloud")  # 返回 [16, 127] 内不可变 ModalityId
assert get_modality("pointcloud") == PC_MOD
assert "pointcloud" in list_modalities()
```

- **命名规则**：必须匹配正则 `^[a-z][a-z0-9_]*$`，且不得与保留作用域词冲突（`all`、`media`、`multimodal`、`other`、`pad`、`text`、`system`、`post_vision_text`、`post_media_text`、`pre_vis_text`、`post_vis_text`）。
- **确定性注册**：务必在模块顶层调用 `register_modality(...)`（不要在 `forward` 中按条件延迟注册），确保跨进程、`pickle`/`deepcopy` 以及 `SingleSitePruner(target_modality="pointcloud")` 的编码一致。

## 基座适配器契约（`build_spec` 与 `install`）

每个基座适配器模块必须导出 `build_spec` 与 `install` 两个函数，按需导出 `register_projections`、`locate_module`、`get_readout`、`install_decode_graph` 以及 `SUPPORTED_TRANSFORMERS` 版本声明：

1. **`build_spec(config: Mapping[str, Any]) -> ModelSpec`**：
   - 纯元数据构造器，直接从普通 `Mapping`（来自 `config.json` 或 `model.config.to_dict()`）在 `< 1 ms` 内构建完成，**模块顶层严禁导入 `transformers`**。
   - 声明内容包括：
     - **`components`**：`dict[str, ComponentSpec]`（如 `"llm"`、`"vision"`、`"audio"`、`"pointcloud"`）。
     - **`sites`**：`dict[str, SiteSpec]`，定义规范切点名（如 `llm.layer.0.block`、`pointcloud.after_proj`）所属域与布局。
     - **`layer_state_types`**：`tuple[LayerStateKind, ...]`，其中 **`LayerStateKind`** 的合法枚举严格为 `"token_kv_cache" | "recurrent_conv_state" | "stateless"`（Qwen3.5/3.8 等混合架构按层混排 `"token_kv_cache"` 与 `"recurrent_conv_state"`）。
     - **`ffn_schemas`**：`tuple[LayerFFNSchema, ...]`，Sparse-MoE 层使用 **`num_experts`** 与 **`num_experts_per_tok`** 描述路由拓扑。
     - **`projections` 与 `fusion_groups`**：`ProjectionAxisSpec` 与 `FusionGroupSpec`，供 QKV / gate-up 融合、`W4G128` 量化与低秩 FFN 替换使用。
     - **`towers`**：`tuple[TowerSpec, ...]`，声明 N-Tower 前端编码器关系（`encoder_component`、`projector_component`、`modalities`、`align_group` 与无环 `depends_on` 拓扑依赖）。
2. **`install(model, plan, runtime) -> list[PatchSpec]`**：
   - 入口先调用 `unwrap_model(model)` 剥离 PEFT / DDP / FSDP / `torch.compile` 外壳。
   - 返回事务性 `PatchSpec` 列表（实例级补丁，保留原函数签名）。退出 `rt.remove()` 时逆序回放补丁，模型 100% 还原并恢复 `deepcopy`/`pickle` 能力。
3. **`register_backbone(model_type, module_path, *, architecture=None)`**：
   - 以懒加载模块路径字符串登记到 `omnispeed/backbones/__init__.py`（或用户脚本启动时调用）：

```python
from omnispeed.backbones import register_backbone

register_backbone(
    "my_pointcloud_vlm",
    "my_pkg.pointcloud_adapter",
    architecture="MyPointCloudVLMForConditionalGeneration",  # 可选架构消歧项
)
```

### 含自定义 `TowerSpec` 的极简纯元数据 `build_spec`

```python
from typing import Any, Mapping
from omnispeed import ModelSpec, TowerSpec, register_modality
from omnispeed.backbones.spec import add_decoder_layer_specs
from omnispeed.core.types import ComponentSpec, LayerFFNSchema, ProjectionAxisSpec, SiteSpec

register_modality("pointcloud")

def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    num_layers = int(config["num_hidden_layers"])
    num_heads = int(config["num_attention_heads"])
    num_kv_heads = int(config.get("num_key_value_heads", num_heads))
    head_dim = int(config["hidden_size"]) // num_heads
    inter_size = int(config["intermediate_size"])

    sites: dict[str, SiteSpec] = {
        "pointcloud.after_proj": SiteSpec(
            name="pointcloud.after_proj",
            component="pointcloud",
            layer_idx=None,
            kind="projector",
        )
    }
    projections: dict[str, ProjectionAxisSpec] = {}
    add_decoder_layer_specs(
        sites,
        projections,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        inter_size=inter_size,
    )
    return ModelSpec(
        model_type=str(config["model_type"]),
        components={
            "pointcloud": ComponentSpec(name="pointcloud", num_layers=1, is_frontend=True),
            "llm": ComponentSpec(name="llm", num_layers=num_layers, rope_seq_dim=1),
        },
        sites=sites,
        projections=projections,
        layer_state_types=("token_kv_cache",) * num_layers,
        ffn_schemas=tuple(
            LayerFFNSchema(layer_idx=i, is_moe=False, dense_inter_size=inter_size)
            for i in range(num_layers)
        ),
        towers=(
            TowerSpec(
                name="pointcloud",
                encoder_component="pointcloud",
                modalities=("pointcloud",),
                depends_on=(),
            ),
        ),
    )
```

可直接运行的纯 CPU 自定义模态 + 基座示例见 [examples/07_custom_modality_and_backbone.py](../../examples/07_custom_modality_and_backbone.py)。

## 复用 L2 共享基础设施

优先复用 `omnispeed/backbones/` 下的共享骨架，避免跨基座重复胶水（单文件保持 `< 950` 行）：
- `omnispeed/backbones/spec.py` 与 `projection.py`：`add_decoder_layer_specs`、`add_swiglu_ffn_specs`、`add_2layer_mlp_specs`、`bind_layer_projections`、`ManagedProjection`、`locate_backbone_module`、`build_readout_spec`。
- `omnispeed/backbones/_hf_decoder_mount.py` 与 `_hf_text_model.py`：标准解码器子层挂载及 `generate` / `forward` 生命周期包装。
- `omnispeed/backbones/_mm_streams.py`：N-Tower 多模态占位符对齐、`ModalityMap` 构造及训练期 `after_mm` 标签位移。
- `omnispeed/backbones/_decode_graph.py` 与 `_decode_graph_plan.py`：通用分桶 Decode CUDA Graph 捕获与回放（`install_decode_graph`）。

## 分层隔离与验收清单

1. **严格 L2 导入边界**：`omnispeed/backbones/` 内**严禁**导入 `omnispeed.compressors`、`omnispeed.runtime` 或 `llava`；**严禁**在模块顶层导入 `transformers`（仅允许在 `install()` 内按需懒加载）。
2. **极速静态 `bind()`**：验证纯 CPU 下无需加载权重即可在 `< 50 ms` 内完成 `omnispeed.bind(config_dict, recipe)`，且 `spec.to_dict()` 可正常序列化。
3. **事务挂载与无痕还原**：验证 `with omnispeed.apply(model, recipe, trace=True) as rt:` 前向/生成正常、`rt.last_trace().assert_healthy()` 通过，退出上下文后 `copy.deepcopy(model)` 成功且所有被补丁方法完全复原。
4. **测试门禁**：补充精干纯 CPU `build_spec` + 挂载还原单测；向上游贡献真实生产基座时额外配 1 个 `@pytest.mark.gpu` 端到端契约回归文件，并跑通 `python scripts/check_public.py` 与 `pytest -m "not gpu" -q`。
