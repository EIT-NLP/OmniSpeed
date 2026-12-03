English | [简体中文](custom_compressor.zh.md)

# Writing Custom Compressors & Read-Only Probes

Every compression algorithm and read-only diagnostic probe in OmniSpeed subclasses `Compressor` (Layer L3) — or the thin 1-level convenience subclass `SingleSitePruner` — and returns frozen pure-data `Action` payloads (`TokenPrune | KVPrune | Skip | Replace | Quant`) or `None`.

> **Guide Scope**: This guide covers L3 compression algorithms, read-only probes, streaming state, training hooks, and Stage-A calibration. For physical operators (`OpImpl`), `PrepareContext` static replacement, quantization backends (`LinearBackend`), and Stage-B calibration, see [Writing Custom Operators & Quantization Backends](custom_operator.md). For new modalities and backbones, see [Adding Custom Backbones & Modalities](custom_backbone.md).

## Choosing `SingleSitePruner` vs `Compressor`

| Need | Recommended Base | Why |
| --- | --- | --- |
| Single-site score-based `TokenPrune.select()` (arbitrary modality, `B >= 1`, `merge_unit > 1`) | `SingleSitePruner` | Implement only `score(ctx) -> Tensor[N]`; host-known proportional quotas, `PAD`/`protected` masking, `merge_unit` pooling, and ascending `keep_indices` are handled automatically with zero GPU→CPU sync. |
| Multi-site, `TokenPrune.merge()`, `KVPrune`, `Skip`, `Replace`, `Quant`, streaming state, read-only probes, or training/calibration hooks | `Compressor` | Full control over `bindings(spec)`, `on_pre_site`, `on_post_site`, `on_request_start/end`, `on_prepare/teardown`, `on_calibrate_*`, and 4-beat training hooks. |

### Minimal `SingleSitePruner`

```python
from dataclasses import dataclass
import torch
import omnispeed
from omnispeed import PREFILL_ONLY, SingleSitePruner, SiteContext

@omnispeed.register("demo_l2_single_site")
@dataclass
class DemoL2SingleSitePruner(SingleSitePruner):
    site: str = "llm.layer.2.block"
    keep_ratio: float = 0.5
    target_modality: str = "vision"
    phases: tuple[str, ...] = PREFILL_ONLY

    def score(self, ctx: SiteContext) -> torch.Tensor:
        return ctx.hidden.reshape(-1, ctx.hidden.shape[-1]).norm(dim=-1)
```

### Full `Compressor` Template

```python
from dataclasses import dataclass
import omnispeed
from omnispeed import (
    AttnScoreQuery,
    Compressor,
    ModelSpec,
    PREFILL_ONLY,
    SiteBinding,
    SiteContext,
    TokenPrune,
)

@omnispeed.register("demo_attn_pruner")
@dataclass
class DemoAttnPruner(Compressor):
    prune_layer: int = 2
    keep_ratio: float = 0.5
    target_modality: str = "all"

    def bindings(self, spec: ModelSpec) -> tuple[SiteBinding, ...]:
        q = AttnScoreQuery(query_mode="last_token", reduce_heads="mean")
        return (
            SiteBinding(
                site=f"llm.layer.{self.prune_layer}.block",
                timing="post",
                phases=PREFILL_ONLY,
                mode="composable",
                signals=(q,),
            ),
        )

    def on_post_site(self, ctx: SiteContext) -> TokenPrune | None:
        q = AttnScoreQuery(query_mode="last_token", reduce_heads="mean")
        scores = ctx.get_signal(q).reshape(-1)
        n = int(scores.shape[0])
        k = max(1, int(round(n * self.keep_ratio)))
        if k >= n:
            return None
        keep_idx = scores.topk(k).indices.sort().values
        return TokenPrune.select(keep_idx)
```

See the runnable CPU template in [examples/05_custom_compressor.py](../../examples/05_custom_compressor.py).

## Site Bindings, Signals, `ModalityMap`, and Streaming State

### 1. Idempotent `bindings(spec)` & Site Expansion
- `bindings(spec)` may be called multiple times (`bind()`, `apply()`, `explain()`). Always return deterministic `SiteBinding` tuples without mutating runtime state.
- Use `spec.expand_sites("llm.layer[*].block")` or `spec.expand_sites("llm.layer[2:8:2].attn")` instead of hard-coding layer counts.
- Declare `phases` explicitly (`PREFILL_ONLY`, `DECODE_ONLY`, `PREFILL_AND_TRAIN`, `INFER_ALL`, `TRAIN_ONLY`, `ALL_ACTIVE`). Note that `model.training == True` runs in `phase="train"`, so inference-only scripts must call `model.eval()`.

### 2. Zero-Overhead Signal Subscriptions
- Never materialize full `[B, H, L, L]` attention matrices. Subscribe to FA2/SDPA-friendly `AttnScoreQuery(query_mode="last_token" | "last_text_token" | "last_k" | "text_only" | "all" | "weighted", reduce_heads="mean" | "max" | "none")` or typed `SignalKey` constants (`ENC_ATTN_MASS`, `LLM_ATTN_QK`, `LLM_FFN_IN`, `LLM_MOE_ROUTER_LOGITS`, etc.) inside `SiteBinding.signals`.
- Read them with `ctx.get_signal(key)` (or `ctx.signal(key)`).
- Reuse `omnispeed.compressors.functional/` primitives (scoring, top-k, diversity, bipartite merge, budget allocation) rather than duplicating tensor math.

### 3. `ModalityMap` & Streaming Chunk State
- `ctx.modality_map` gives host-known counts (`host_valid_count`, `host_protected_count`, `count(modalities, unprotected=True)`) and device masks (`is_modality(...)`, `is_protected`) so you can compute integer budgets `k` on CPU without calling `.item()` or `.nonzero()`.
- For per-request cross-layer memory, store tensors in `ctx.state` (a per-compressor `dict` isolated per request) or `ctx.set_step_artifact(key, value)` / `ctx.get_step_artifact(key)`.
- For multi-chunk streaming (`rt.streaming_session()`), inspect `ctx.stream_chunk_idx` (monotonically incremented across chunks) and persist rolling centroids/caches in `ctx.state`.

## Writing Read-Only Analysis Probes (`mode="read_only"`)

Diagnostic probes are regular `Compressor` subclasses with **`mode="read_only"`** in `SiteBinding` and **`return None`** from `on_pre_site` / `on_post_site`. The `Runtime` enforces that read-only bindings cannot declare mutating `static_actions` or `declared_effects`.

```python
from dataclasses import dataclass
import torch
import omnispeed
from omnispeed import Compressor, ModelSpec, PREFILL_ONLY, SiteBinding, SiteContext

@omnispeed.register("demo_norm_probe")
@dataclass
class DemoNormProbe(Compressor):
    site: str = "llm.layer[*].block"
    key_prefix: str = "demo_norm"

    def bindings(self, spec: ModelSpec) -> tuple[SiteBinding, ...]:
        return tuple(
            SiteBinding(site=s, timing="post", phases=PREFILL_ONLY, mode="read_only")
            for s in spec.expand_sites(self.site)
        )

    def on_post_site(self, ctx: SiteContext) -> None:
        h = ctx.hidden.detach().to(torch.float32).reshape(-1, ctx.hidden.shape[-1])
        norms = torch.linalg.vector_norm(h, ord=2, dim=-1)
        # Keep 0-D device tensors on hot path; Runtime offloads to CPU on rt.pop_results()
        ctx.publish_result(
            f"{self.key_prefix}/{ctx.site}",
            {"num_tokens": ctx.modality_map.num_tokens, "mean_l2": norms.mean()},
        )
        return None
```

- **Zero-Sync Publishing**: Pass **0-D device tensors** (e.g. `norms.mean()`) to `ctx.publish_result(key, value)` (alias `ctx.record_result`). Never call `.item()` inside `on_post_site`; `rt.results` and `rt.pop_results()` automatically detach and offload to CPU on the cold path.
- **Process Discovery for `omnispeed analyze`**:
  - **Out-of-tree usage**: A fresh `omnispeed analyze` CLI process only knows methods in `omnispeed/compressors/_catalog.py` and classes registered in that same Python process. Use Python `omnispeed.apply(model, [{"method": "demo_norm_probe"}])` + `rt.pop_results()`, or write a small launcher that imports your module (triggering `@omnispeed.register`) and then calls `omnispeed.cli.main.main(argv)`.
  - **In-tree contribution**: Place the probe under `omnispeed/compressors/probes/`, add a `MethodProvenance` entry in `omnispeed/compressors/_catalog.py`, and run `python scripts/generate_support_docs.py --write`.

See the runnable probe + operator example in [examples/06_custom_probe_and_operator.py](../../examples/06_custom_probe_and_operator.py).

## Training Callbacks & Stage-A Calibration

### 1. Four-Beat Training Lifecycle
OmniSpeed drives trainable compressors (e.g. soft routers, straight-through gates, distillation losses) via 4 minimal outer-loop hooks plus `SiteBinding.autograd`:
- `on_train_step_start(self, ctx: TrainContext)` — `TrainContext` exposes **`ctx.step: int`** only.
- `on_loss(self, ctx: LossContext, loss: torch.Tensor) -> torch.Tensor | None` — `LossContext` exposes **`ctx.step: int`** and **`ctx.outputs: Mapping[str, Any]`** only. Return a modified loss tensor (or `None` to keep `loss` unchanged).
- `on_before_optimizer_step(self, ctx: TrainContext)` / `on_after_optimizer_step(self, ctx: TrainContext)`.
- **Auxiliary losses inside site hooks**: Call `ctx.add_aux_loss(aux_tensor)` inside `on_pre_site` / `on_post_site` (collected by `rt.aux_loss()` and summed automatically in `ms-swift` integration — see [Training, Evaluation & Checkpoints](training_and_eval.md)).
- **Gradient flow control**:
  - `autograd="none"` *(default)*: Site inputs are detached for pure inference/scoring.
  - `autograd="retain"`: Preserves the autograd graph through `ctx.hidden` for trainable predictors/routers.
  - `autograd="observe"`: Invokes `on_site_grad(self, ctx: SiteContext, grad: torch.Tensor)` once per backward pass without modifying the forward tensor.
- Use `ctx.set_step_artifact(key, val)` / `ctx.get_step_artifact(key)` on `SiteContext` for transient per-step tensors shared across sites in the same forward pass.

### 2. Stage-A Calibration (`omnispeed.calibrate()`)
`omnispeed.calibrate(model, recipe, dataloader)` executes in two stages and returns an **already-mounted `Runtime`** (do **not** call `omnispeed.apply()` again on the returned model):
- **Stage A (General compressors)**: Runs for any compressor with `prepare_stage > 30` (the default is `50`, excluding `LowRankFFNReplace` and `WeightQuantCompressor`) that overrides `on_calibrate_start(ctx: PrepareContext)` / `on_calibrate_end(ctx: PrepareContext)` or declares `phases=("calibrate",)` in `SiteBinding`. Use `ctx.set_artifact(...)` in `on_calibrate_end` to persist statistics for inference.
- **Stage B (Layer-wise streaming calibration)**: Reserved for `LowRankFFNReplace` and `WeightQuantCompressor`; see [Writing Custom Operators & Quantization Backends](custom_operator.md#two-stage-calibration-stage-a-vs-stage-b).

## Silent Pitfalls & Engineering Checklist

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Missing `model.eval()` in inference scripts | `PREFILL_ONLY` bindings never fire (`phase="train"`) | Always call `model.eval()` before inference `apply()`. |
| Passing 2D `keep_indices` to `TokenPrune.select()` | Shape error or misaligned gather | Flatten to 1D sorted `int64` indices over canonical tokens (`scores.reshape(-1)`). |
| Omitting `target_modality = "all"` when pruning text tokens | `trace.assert_healthy()` raises `UNEXPECTED_TEXT_DROP` | Declare `target_modality: str = "all"` (or `"vision"` when keeping text intact) and assert `rt.last_trace().assert_healthy()` in tests. |
| Calling `.item()`, `.tolist()`, `.cpu()`, `.nonzero()`, `.unique()`, `.bincount()` in site hooks | GPU→CPU stall, CUDA Graph capture failure, `check_public.py` rejection | Compute sizes from host ints (`hidden.shape[-2]`, `modality_map.host_valid_count`), use masked `topk`/`where`, and verify with `torch.cuda.set_sync_debug_mode("error")`. |
| Storing internal scratch fields without leading `_` on a `@dataclass` compressor | Exposed as runtime-tunable in `comp.knobs()` / `set_knobs()` | Prefix non-tunable internal state with `_` (e.g. `_cached_proj: Any = field(default=None, init=False, repr=False)`). |
| Calling `copy.deepcopy(model)` or `pickle.dumps(model)` while `Runtime` is active | Blocked by active-patch protection | Exit the `with omnispeed.apply(...)` block or call `rt.remove()` first. |
| Returning `rt.last_trace` as a property | `AttributeError` or bound method object | Call it as a method: `trace = rt.last_trace()`. |
| Calling `omnispeed.apply()` after `omnispeed.calibrate()` | Double-mount error | `calibrate()` already returns an active `Runtime`; use it directly and call `rt.remove()` when finished. |

## Contributing a Built-In Method

To upstream a compressor or probe into `omnispeed/compressors/` (see [CONTRIBUTING.md](../../CONTRIBUTING.md) for SPDX/license rules):
1. Keep L3 isolation clean: **never** import `omnispeed.backbones`, `omnispeed.runtime`, `transformers`, `swift`, `lmms_eval`, or `llava`.
2. Register `(module_path, class_name)` and `MethodProvenance` (`original` / `clean_room` / `adapted`) in `omnispeed/compressors/_catalog.py`.
3. Run `python scripts/generate_support_docs.py --write` to refresh `docs/support/methods.{md,zh.md}`.
4. Run `python scripts/check_public.py` and `pytest -m "not gpu" -q`.
