English | [简体中文](quickstart.zh.md)

# Quickstart & Python API

OmniSpeed exposes a single runtime entry point—`omnispeed.apply(model, recipe) -> Runtime`—alongside static preflight `omnispeed.bind(model_or_spec, recipe) -> ExecutionPlan`.

## 1. Weight-Free Capability Introspection

Discover all 88 built-in methods and inspect any model's declarative site schema from `config.json` without loading weights:

```python
import json, omnispeed

print("Built-in methods:", len(omnispeed.list_methods()))

cfg = json.loads(open("/path/to/Qwen2.5-VL-3B-Instruct/config.json").read())
spec = omnispeed.get_model_spec(cfg)
print(spec.to_dict().keys())  # family, sites, projections, towers, supported_transformers, ...
```

## 2. Static Validation (`bind`), Stage Resolution & Composable Execution (`apply`)

Recipes use a flat list of methods because compressors declare their own stage/site bindings in `bindings(spec)` (supporting both single-stage methods and cross-stage methods like `bifocal` / `seats` / `omnizip`). Most single-site methods also accept an optional `site` argument to override the target site, and `plan.to_dict()` (or CLI `--dry_run`) prints every resolved stage and site before loading weights:

```python
import torch, omnispeed

recipe = omnispeed.parse_recipe("configs/image/bifocal_mwop.yaml")
plan = omnispeed.bind(model, recipe)  # Validates cross-site compatibility & resolves stages in milliseconds

# Context-manager lifecycle (restores the model cleanly on exit):
with omnispeed.apply(model, recipe, cache_mode="static", decode_graph=True, trace=True) as rt:
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=64)
    print(rt.explain())
    trace = rt.last_trace()
    if trace is not None:
        trace.assert_healthy()

# Persistent lifecycle:
rt = omnispeed.apply(model, recipe)
# ... run multiple requests ...
rt.remove()  # Restores all instance patches transactionally
```

## 3. Streaming Sessions (`Runtime.streaming_session`)

Pair streaming token compressors (`streamingtom`, `timechat_dtd`, `streamprune`, `bgstream`, `vicostream`) with `rt.streaming_session()` to maintain bounded cross-chunk history and monotonic `logical_clock`:

```python
recipe = omnispeed.parse_recipe("configs/video/streamingtom.yaml")
with omnispeed.apply(model, recipe) as rt:
    with rt.streaming_session() as stream_cache:
        for chunk_inputs in stream_chunks:
            model(**chunk_inputs, past_key_values=stream_cache, use_cache=True)
```

## 4. Two-Stage Calibration (`calibrate`)

For data-dependent low-rank (`low_rank_ffn`), quantization (`weight_quant`), or calibration-driven pruners (`fitprune`), run `omnispeed.calibrate`:

```python
omnispeed.calibrate(model, recipe, calib_dataloader, num_samples=32)
```

See runnable scripts in [examples/](../../examples/README.md).
