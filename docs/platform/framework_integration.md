# Native CLI Integration with lmms-eval and ms-swift

English | [简体中文](framework_integration.zh.md)

> Type: Architecture
> Scope: responsibilities, parameters, and data boundaries for external evaluation/training frameworks
> Current status: Active

## 1. Architectural Decision

The project follows **Native CLI First, Platform Orchestration Only**.

The platform owns experiment configuration, a few cross-backend parameters, backbone/compression capabilities, native-command construction,
environment/version records, and Manifest generation after native processes exit. lmms-eval and
ms-swift retain argument parsing, tasks/data, main loops, logging, progress, caching,
distributed execution, and standard artifacts.

Do not duplicate upstream evaluation loops, Trainers, logging, progress bars, result tables, or caches in the platform.

## 2. lmms-eval Dataflow

```text
omnispeed eval
  -> resolve platform configuration and generate plugin spec
  -> launch python -m lmms_eval in one process
     or launch accelerate/torchrun from the same parent -> N lmms-eval workers
     (stdout/stderr inherit the terminal directly)
  -> lmms-eval public entry points discover chat/simple implementations
  -> Qwen defaults to chat; LLaVA-OneVision uses simple with --force_simple
  -> plugin calls load_backbone_runtime()
  -> lmms task builds requests
  -> LMMSEvalRequestBridge
  -> ProcessorAdapter.prepare_inputs()
  -> StateBuilder.build()
  -> Runner.generate()
  -> lmms-eval aggregates metrics, saves standard results/samples, prints make_table()
  -> platform reads native results and generates Manifest
```

### 2.1 Production Model Plugins

`pyproject.toml` uses the `lmms_eval.models` entry point. Plugin classes live in
`omnispeed/integrations/lmms_eval/plugin.py` without modifying third_party.

Plugins cover four platform model IDs, registering chat/simple classes for each:

| Platform backbone | lmms-eval `--model` | Chat support | Simple support |
|---|---|---|---|
| `qwen25_omni` | `qwen2_5_omni` | `OmniSpeedChatLMM` | `OmniSpeedLMM` |
| `qwen25_vl` | `omnispeed_qwen25_vl` | `OmniSpeedChatLMM` | `OmniSpeedLMM` |
| `qwen3_vl` | `omnispeed_qwen3_vl` | `OmniSpeedChatLMM` | `OmniSpeedLMM` |
| `llava_onevision` | `omnispeed_llava_onevision` | Unsupported | `OmniSpeedLMM` |

Registering a chat class does not establish backbone chat support. LLaVA-OneVision currently supports only simple image-only
requests and requires `eval.args.force_simple: true`; launchers do not insert it automatically.

Qwen omits `--force_simple` by default, following native lmms-eval routing. Chat classes consume
`doc_to_messages` and preserve lmms-eval image/video kwargs. Only
`eval.args.force_simple: true` adds `--force_simple`, selecting
`context + doc_to_visual`. TaskManager sees registered platform model IDs above. Task YAML with
model-specific `lmms_eval_specific_kwargs` must explicitly include that ID or a
`default`; upstream built-in model-ID branches do not match automatically. New backbones need only
model-ID mappings and task-specific kwargs checks, not copied evaluation loops.

### 2.2 Parameter Boundaries

The platform owns model/checkpoint, tasks, batch size, limit, device, output_path,
compression mode, and baseline/compressed target. These cannot be overridden through `eval.args`.

Seeds default to `experiment.seed`; `eval.args.seed` can override using native lmms-eval format,
for example `[0, 1234, 1234, 1234]` for its four seeds.

Keep other native arguments under their original names in `eval.args`, for example:

```yaml
eval:
  args:
    log_samples: true
    verbosity: INFO
    include_path: /path/to/custom/tasks
    use_cache: /path/to/cache
    cache_requests: "true"
```

Boolean `true` becomes a flag; `false` is omitted. Scalars pass directly; scalar lists become comma-separated values.
Native `cache_requests` values are `"true"`, `"refresh"`, or `"delete"`; retain the quotes around `"true"` above.
Rare arguments that YAML mappings cannot express may be appended verbatim through `native_argv`.

The pinned lmms-eval fork exposes `bootstrap_iters` in `simple_evaluate()` but not its CLI;
the platform explicitly rejects the field. See [third-party provenance](../../third_party/README.md) for versions.

### 2.3 Single-node Multi-GPU Boundaries

`eval.num_processes` defaults to 1. Above 1, the platform wraps the same lmms-eval subcommand as:

```bash
python -m accelerate.commands.launch --multi_gpu --num_processes 2 -m lmms_eval ...
# or
python -m torch.distributed.run --nproc_per_node 2 -m lmms_eval ...
```

`eval.distributed_launcher` accepts `accelerate` (default) or `torchrun`;
`eval.main_process_port` chooses a local rendezvous port on shared machines. CLI overrides are
`--num_processes`, `--distributed_launcher`, and `--main_process_port`.

There is always one platform parent: it writes one plugin spec, launches one native launcher, and
collects results/writes the Manifest once after all workers finish. lmms-eval still owns sharding, padding, gathering, metric aggregation,
and rank-0 saving. Plugins read Accelerate process index/world size,
select devices by local rank, and validate actual world size against the launch plan.

This is data parallelism with one model copy per GPU, not tensor parallelism splitting one model across GPUs.
`runtime_batch_size` is per worker. Multi-GPU execution forbids `--device cuda:0`, which would
force workers onto one GPU; use the scheduler or `CUDA_VISIBLE_DEVICES` for visibility.
Explicit visible-device counts below `num_processes` fail before launch. Example scripts
preserve caller GPU visibility. Distributed diagnostic traces use separate per-rank files.

### 2.4 Outputs and Manifests

The platform always sets native `--output_path`. lmms-eval itself saves:

- `<output>/<model>/<timestamp>_results.json`
- `<output>/<model>/<timestamp>_samples_<task>.jsonl` when `log_samples` is enabled

The platform does not take over saving; it finds files newly created/updated by this run after native success.
Manifest `eval_backend.args` records full launcher argv, inner lmms-eval argv, process count,
launcher, rendezvous port, actual `CUDA_VISIBLE_DEVICES` if set, cwd, actual versions, output_path, result path,
sample paths, plugin spec, and checkpoint.

## 3. ms-swift Dataflow

```text
omnispeed train
  -> convert public platform fields and train.args into complete swift sft argv
  -> launch swift sft (stdout/stderr inherit the terminal directly)
  -> Swift owns ModelLoader, template, dataset, Trainer, DDP/DeepSpeed, and resume
  -> Swift saves checkpoint, logging.jsonl, and trainer_state.json
  -> platform collects latest native artifacts and generates Manifest after success
```

The platform no longer imports `swift.pipelines.train.sft.sft_main`.

The platform owns `model`, `model_type`, `template`, `dataset`, `output_dir`,
`max_steps`, and `resume_from_checkpoint`. Other Swift parameters pass through `train.args` under original
names; lists remain one flag followed by multiple values, and `native_argv` appends verbatim arguments.

Qwen2.5-Omni uses model/template `qwen2_5_omni` with
`ENABLE_AUDIO_OUTPUT=0`, restricting training to Thinker. Qwen2.5-VL, Qwen3-VL,
and LLaVA-OneVision use `qwen2_5_vl`, `qwen3_vl`, and `llava_onevision_qwen`
model/templates respectively, with language-model training boundaries and no audio-output controls.
Original LLaVA-OneVision checkpoints also require repository
`third_party/backbones/LLaVA-NeXT` as `train.args.local_repo_path`; the generator writes this automatically,
disabling vision-tower checkpointing while retaining language-model gradient checkpointing to prevent replay of ToMe
pinned callbacks in the visual encoder.

Qwen2.5-Omni native model/processor modality controls retain their names in `backbone.config`:
`max_pixels`, `use_audio_in_video`, `sampling_rate`, `video_min_pixels`,
`video_max_pixels`, `fps`, `fps_min_frames`, `fps_max_frames`, `frame_factor`.
The adapter handles only these explicitly listed fields and only explicitly configured values; omitted fields use
upstream defaults. Each maps to its corresponding native Qwen environment variable.
Training batch, optimizer, freezing, and LoRA parameters remain in `train.args`.

Qwen2.5-Omni compression training uses the same `RuntimeCompressionDispatcher` session.
After model loading, `PREPARE` Operations execute before `FORWARD`
Token stages install against rewritten structure, in dependency order. Existing audio encoder/projector/LLM combination rules still apply;
forward reuses Omni multi-stage plans/requests, while Swift templates still write native features.
Each stage separately records installation, training forward, and corresponding loss-backward evidence.

Swift retains optimizer, scheduler, RNG, and checkpoint save/restore ownership. Full `train.resume`
first rebuilds the same pipeline from the original model source, then Swift restores weights and training state;
do not also set that checkpoint as `train.checkpoint_in`, which can prune structure twice.
`resume_only_model=true` replaces model sources early and is not used for full compressed-training restoration.
After Swift saves models and exits training, the platform closes sessions/removes hooks; structural rewriting itself is irreversible.
`checkpoint_in` denotes initial training weights and must use a format loadable by that Swift loader;
a separately exported Thinker cannot be assumed to be a complete composite Swift checkpoint.

Omni retains native packing/padding-free paths for static layer-removal Operations alone; dynamic Token stages
still forbid both. This does not generalize to all Operations: new image comparison, MWOP, and
modality-specific replacement have their own layout restrictions enforced by actual bindings.

ImageLLM dynamic token compression loads original pretrained checkpoints directly, installing exact bindings after loading
but before optimizer creation. Swift training forward, backward, and saving remain native.
The platform does not represent unreloadable in-memory structural edits as Swift checkpoints.

New image comparison Operations use `prepare`; Tokens use training `forward` / evaluation
`generate`. Training bridges distinguish token reduction from actual Operation execution. CPU tests cover native full-checkpoint
sidecars for new learnable parameters, not validated Swift/PEFT adapter-only restoration.
See [integration notes](../support/image/comparison_methods.md) for configurations and exact restrictions.

## 4. Native-command Examples

Platform entry points:

```bash
bash examples/eval/eval_qwen25_omni_3b_mme.sh --plan_only
bash examples/eval/eval_qwen25_omni_3b_mme.sh
bash examples/train/train_qwen25_omni_sft.sh --plan_only
bash examples/train/train_qwen25_omni_sft.sh
```

Qwen3-VL entry points are `examples/eval/eval_qwen3_vl_mme.sh` and
`examples/train/train_qwen3_vl_sft.sh`. Runnable YAML lives in `examples/eval/`,
`examples/train/`; full project configurations live in `configs/eval/` and `configs/train/`.
`scripts.train.render_imagellm_config` generates ImageLLM configurations for Qwen2.5-VL, Qwen3-VL, and LLaVA-OneVision,
requiring `active` SupportUnits for corresponding image Bindings. Training additionally requires
`train_step_verified` records and `forward` Bindings. Each backbone currently supports generated eval configurations for 24 methods
and Swift train configurations for 23. SGL is eval-only; D2Pruner is outside the generator's
validated recipes. See [training arguments](top_level_commands.md#62-argument-groups) for scope.
Successful generation establishes constructible configuration, not validated model execution, compression effectiveness, or training quality.

Equivalent core lmms-eval form, with platform-generated spec:

```bash
python -m lmms_eval \
  --model qwen2_5_omni \
  --model_args pretrained=/path/to/model,omnispeed_spec=/path/to/plugin.json \
  --tasks mme \
  --batch_size 1 \
  --output_path /path/to/output
```

Two-GPU data-parallel entry point:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  bash examples/eval/eval_qwen25_omni_3b_mme.sh \
  --num_processes 2 \
  --main_process_port 29601
```

Core Swift form:

```bash
ENABLE_AUDIO_OUTPUT=0 swift sft \
  --model /path/to/model \
  --model_type qwen2_5_omni \
  --template qwen2_5_omni \
  --dataset /path/to/data.jsonl \
  --output_dir /path/to/output
```

## 5. Explicit Current Boundaries

- lmms-eval plugins support only `generate_until` text metrics, not loglikelihood,
  multi-round, or Talker audio outputs. Single-round simple/chat requests are supported.
- Distributed evaluation currently supports single-node data parallelism, without multinode/tensor-parallel claims.
- Qwen3-VL rejects audio/audio-in-video.
- Image/audio compression integrates through exact Bindings. Dynamic Tokens execute during forward/generate,
  structural Operations during prepare before runner/optimizer use. Query actual methods and evidence with
  `omnispeed discover`.
- Single-step training, cached generate, structural export, and restoration each need separate evidence.
  D2Pruner requires user-provided calibrated priors matching model/scoring layer; loading/validation exist,
  but calibration is not supplied. Missing historical SupportUnits alone do not block contract-valid research methods.
- ms-swift Talker training is not implemented.
- The pinned lmms-eval fork CLI does not expose `bootstrap_iters`.

Do not silently downgrade these limitations to uncompressed models or different upstream paths.

## 6. Validation Records

- Current Qwen2.5-Omni training/evaluation conclusions: [audio status](../support/audio/status.md)
- Regressions maintain resolved routing, processor, generation, and output-parsing issues; per-run difference reports are no longer maintained here.
