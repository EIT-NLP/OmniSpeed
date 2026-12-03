English | [简体中文](custom_backbone.zh.md)

# Adding Custom Backbones & Modalities

OmniSpeed decouples compression algorithms (L3) from concrete model families (L2) via declarative `ModelSpec` adapters under `omnispeed/backbones/` and an open modality registry under `omnispeed/core/modality.py`. Central `bind()` and `Runtime` contain **zero model-name branches**.

## Registering Open Modalities (`register_modality`)

Built-in modality codes (`PAD=0`, `TEXT=1`, `VISION=2`, `VIDEO=3`, `AUDIO=4`, `SYSTEM=5`) and KV scope tags (`0..15`) are frozen for checkpoint compatibility. You can register new media modalities (e.g. `"pointcloud"`, `"depth"`, `"timeseries"`) into `int8` codes `[16, 127]` where each custom code doubles as its KV scope tag:

```python
import omnispeed
from omnispeed import get_modality, list_modalities, register_modality

PC_MOD = register_modality("pointcloud")  # returns immutable ModalityId in [16, 127]
assert get_modality("pointcloud") == PC_MOD
assert "pointcloud" in list_modalities()
```

- **Naming Rules**: Must match `^[a-z][a-z0-9_]*$` and must not collide with reserved scope names (`all`, `media`, `multimodal`, `other`, `pad`, `text`, `system`, `post_vision_text`, `post_media_text`, `pre_vis_text`, `post_vis_text`).
- **Deterministic Registration**: Call `register_modality(...)` at module top level (not conditionally inside a forward pass) so `ModalityId` codes stay deterministic across processes, `pickle`/`deepcopy`, and `SingleSitePruner(target_modality="pointcloud")`.

## Backbone Adapter Contract (`build_spec` & `install`)

A backbone adapter module exports two required functions (`build_spec` and `install`), optional hooks (`register_projections`, `locate_module`, `get_readout`, `install_decode_graph`), and an optional `SUPPORTED_TRANSFORMERS` version string:

1. **`build_spec(config: Mapping[str, Any]) -> ModelSpec`**:
   - Pure-metadata constructor running in `< 1 ms` from a plain `Mapping` (loaded from `config.json` or `model.config.to_dict()`), with **zero top-level `transformers` imports**.
   - Declares:
     - **`components`**: `dict[str, ComponentSpec]` (e.g. `"llm"`, `"vision"`, `"audio"`, `"pointcloud"`).
     - **`sites`**: `dict[str, SiteSpec]` mapping canonical site names (e.g. `llm.layer.0.block`, `pointcloud.after_proj`) to domains and layouts.
     - **`layer_state_types`**: `tuple[LayerStateKind, ...]` where **`LayerStateKind`** is strictly `"token_kv_cache" | "recurrent_conv_state" | "stateless"` (hybrid models like Qwen3.5/3.8 mix `"token_kv_cache"` and `"recurrent_conv_state"`).
     - **`ffn_schemas`**: `tuple[LayerFFNSchema, ...]` using **`num_experts`** and **`num_experts_per_tok`** for Sparse-MoE layers.
     - **`projections` & `fusion_groups`**: `ProjectionAxisSpec` and `FusionGroupSpec` for QKV / gate-up fusion, `W4G128`, and low-rank FFN replacement.
     - **`towers`**: `tuple[TowerSpec, ...]` declaring N-tower frontend encoders (`encoder_component`, `projector_component`, `modalities`, `align_group`, acyclic `depends_on` topological order).
2. **`install(model, plan, runtime) -> list[PatchSpec]`**:
   - Always call `unwrap_model(model)` first to handle PEFT / DDP / FSDP / `torch.compile` wrappers cleanly.
   - Return transactional `PatchSpec` entries (instance-level patches preserving original signatures). `rt.remove()` replays the inverse patches so the model is 100% restored and `deepcopy`/`pickle`-safe again.
3. **`register_backbone(model_type, module_path, *, architecture=None)`**:
   - Register lazily by module path string in `omnispeed/backbones/__init__.py` (or from user code at startup):

```python
from omnispeed.backbones import register_backbone

register_backbone(
    "my_pointcloud_vlm",
    "my_pkg.pointcloud_adapter",
    architecture="MyPointCloudVLMForConditionalGeneration",  # optional disambiguator
)
```

### Minimal Pure-Metadata `build_spec` with a Custom `TowerSpec`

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

See the runnable pure-CPU custom modality + backbone example in [examples/07_custom_modality_and_backbone.py](../../examples/07_custom_modality_and_backbone.py).

## Reusing Shared L2 Infrastructure

Prefer reusing existing shared helpers under `omnispeed/backbones/` instead of duplicating boilerplate (keep every adapter `< 950` lines):
- `omnispeed/backbones/spec.py` & `projection.py`: `add_decoder_layer_specs`, `add_swiglu_ffn_specs`, `add_2layer_mlp_specs`, `bind_layer_projections`, `ManagedProjection`, `locate_backbone_module`, `build_readout_spec`.
- `omnispeed/backbones/_hf_decoder_mount.py` & `_hf_text_model.py`: Standard decoder sublayer mounting and `generate` / `forward` lifecycle wrappers.
- `omnispeed/backbones/_mm_streams.py`: N-tower placeholder alignment, `ModalityMap` construction, and `after_mm` label shifting for training.
- `omnispeed/backbones/_decode_graph.py` & `_decode_graph_plan.py`: Generic bucketed Decode CUDA Graph capture and replay (`install_decode_graph`).

## Layer Isolation & Acceptance Checklist

1. **Strict L2 Imports**: **Never** import `omnispeed.compressors`, `omnispeed.runtime`, or `llava` inside `omnispeed/backbones/`. **Never** import `transformers` at module top level (import lazily inside `install()` only).
2. **Fast Static `bind()`**: Verify `omnispeed.bind(config_dict, recipe)` succeeds in `< 50 ms` on CPU with zero weights loaded, and `spec.to_dict()` serializes cleanly.
3. **Transactional Mount & Restore**: Verify `with omnispeed.apply(model, recipe, trace=True) as rt:` runs forward/generate cleanly, `rt.last_trace().assert_healthy()` passes, and after exiting the block `copy.deepcopy(model)` succeeds with all patched methods restored.
4. **Tests**: Add a fast pure-CPU `build_spec` + mount/restore test and (for upstream production backbones) one focused `@pytest.mark.gpu` contract test, then run `python scripts/check_public.py` and `pytest -m "not gpu" -q`.
