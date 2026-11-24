# Develop Evaluation Tasks

English | [简体中文](2_dev_evaluation_task.zh.md)

This guide explains how to add a task to the pinned lmms-eval version and integrate it into OmniSpeed evaluation.

lmms-eval owns evaluation-task semantics. Platform YAML selects tasks, backbones, compression, and
run parameters; it does not duplicate dataset paths, splits, prompts, generation kwargs, or metrics. First read
`third_party/frameworks/lmms-eval/docs/guides/task_guide.md` in the pinned submodule. This guide
only defines OmniSpeed integration and reproducibility boundaries.

## 1. Define the Extension and Prepare

Check the pinned version for reusable tasks or templates first. A new task must specify:

- Benchmark name, version, and license;
- Dataset path/config, split, and local-data conventions;
- image/video/audio/text input mappings;
- Prompt/chat message structure;
- Output type and generation kwargs;
- Target, post-processing, metric, and aggregation;
- Sample identity and failure handling;
- Differences from published papers or official evaluation protocols.

Develop tasks in the `third_party/frameworks/lmms-eval` submodule. Run Git operations inside that directory;
commit lmms-eval changes before updating the parent repository's submodule pointer. Do not copy task implementations into platform
integration.

## 2. Minimal Task

Typical file structure:

```text
third_party/frameworks/lmms-eval/lmms_eval/tasks/<task>/
├── <task>.yaml
├── utils.py
└── README.md                 # when data preparation or protocol is complex
```

YAML must precisely declare at least dataset, split, output type, input conversion, target, generation, and
metric. Put complex processing in `utils.py`, keeping sample conversion and scoring independently testable.

During development, use native lmms-eval commands to check discovery and a few samples first:

```bash
cd third_party/frameworks/lmms-eval
python -m lmms_eval --tasks list
python -m lmms_eval --model <model> --tasks <task> --limit 1 \
  --output_path /new/output/path
```

Then return to the parent repository and add a platform eval configuration containing only:

```yaml
eval:
  backend: lmms_eval
  tasks: [<task>]
```

Do not redeclare task-owned datasets and prompts in platform configuration.

## 3. Full Integration Workflow

### Data and Sample Semantics

Fix dataset config, split, media fields, and sample IDs. Supply local paths through environment variables supported by the task
or machine-local configuration; keep portable variable references in shared task YAML. Long-lived documentation describes data preparation rules,
not personal absolute paths from a particular run. For audio-specific variables, see lmms-eval's [data preparation guide](../../third_party/frameworks/lmms-eval/docs/omnispeed_audio_data.zh.md).

### Prompts, Outputs, and Metrics

Test separately:

- `doc_to_text` or chat messages;
- image/video/audio input;
- `doc_to_target`/choice;
- generation kwargs;
- response normalization;
- sample metric;
- group/task aggregation.

When a task's prompt or scoring protocol changes materially, update its task version or name. Do not assign the same identity
to old results and the new protocol.

### Platform Invocation

Use an active platform-registered model and run `omnispeed eval` with `--sample_limit 1`. Confirm:

1. lmms-eval actually discovers the task;
2. Requests pass through the platform model plugin, not an upstream wrapper with the same name;
3. Media and chat/simple semantics are correct;
4. Native results contain finite metrics;
5. The platform Manifest records task, integration, checkpoint, and sample count;
6. Compressed mode still uses the same task protocol.

### Commit and Update the Parent Repository

Commit the task, tests, and documentation within lmms-eval first, then commit the new gitlink in the parent repository to pin the task version.
The Manifest's `source_commit` records the parent source commit. Backend records include version information but do not independently guarantee
recording the lmms-eval commit; reproduction must also check the submodule version pinned by that parent commit.

## 4. Acceptance and Boundaries

Minimum evidence includes:

- Discoverable task YAML;
- Deterministic conversion and metric tests;
- Native lmms-eval results for a real sample;
- Platform plugin routing evidence;
- baseline Manifest;
- A compressed Manifest using the same protocol, if used for compression experiments;
- Differences from the official protocol and currently uncovered splits.

Successful `--tasks list` or YAML loading does not establish data, prompt, or metric correctness; a single sample does not establish
full benchmark reproducibility. For formal execution, see [Run Evaluation](1_run_evaluation.md); compression comparisons
must also follow [Run Compression Experiments](1_run_compression_experiment.md).
