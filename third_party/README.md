English | [简体中文](README.zh.md)

# Third-Party Components

This directory holds external source snapshots and optional Git submodules only—never OmniSpeed compression algorithms.
Core Python inference (`omnispeed.apply`), static planning (`omnispeed.bind`), profiling (`omnispeed profile`), and read-only probe analysis (`omnispeed analyze`) have **zero submodule dependencies**.

`.gitmodules` defines fork URLs and tracking branches; exact pinned versions are locked by the main repository's gitlink commits.

## Pinned Submodules

| Component / Upstream | Upstream Base | Fork & Pinned Commit | License | Role & Fetch Policy |
| --- | --- | --- | --- | --- |
| [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) | [`v0.7.2` / `cb45ac4d4`](https://github.com/EvolvingLMMs-Lab/lmms-eval/commit/cb45ac4d4a667ea5ef89c7a148bff69b3489b981) | [HarrisonWu42/lmms-eval](https://github.com/HarrisonWu42/lmms-eval) (`wh/omnispeed` @ [`486e02db`](https://github.com/HarrisonWu42/lmms-eval/commit/486e02dbec8870e6570a3556588ceae9222253bf)) | [MIT / Apache-2.0](https://github.com/HarrisonWu42/lmms-eval/blob/486e02dbec8870e6570a3556588ceae9222253bf/LICENSE) | Optional evaluation runner for `omnispeed eval` (image, video, audio, and omni benchmarks). |
| [ms-swift](https://github.com/modelscope/ms-swift) | [`v4.4.0` / `0bf4560c3`](https://github.com/modelscope/ms-swift/commit/0bf4560c321fea823c147461085d8a20a9cd762b) | [HarrisonWu42/ms-swift](https://github.com/HarrisonWu42/ms-swift) (`wh/omnispeed` @ [`510b4d35`](https://github.com/HarrisonWu42/ms-swift/commit/510b4d3540320085a06de52186fba9b5cf8ef1f9)) | [Apache-2.0](https://github.com/HarrisonWu42/ms-swift/blob/510b4d3540320085a06de52186fba9b5cf8ef1f9/LICENSE) | Optional training runner for `omnispeed train` (SFT, KD, DPO, GRPO, RSI). |
| [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) | [`bce12e479`](https://github.com/LLaVA-VL/LLaVA-NeXT/commit/bce12e479bc4dfee2b9c50c88137b01ff51bd483) (`1.7.0.dev0`) | [HarrisonWu42/LLaVA-NeXT](https://github.com/HarrisonWu42/LLaVA-NeXT) (`main` @ [`dba0fb6c`](https://github.com/HarrisonWu42/LLaVA-NeXT/commit/dba0fb6ccae2725b275d71cce819fa0b132d5a9b)) | [Apache-2.0](https://github.com/HarrisonWu42/LLaVA-NeXT/blob/dba0fb6ccae2725b275d71cce819fa0b132d5a9b/LICENSE) | **Opt-in (`update = none`)**. Needed only when loading native LLaVA-OneVision checkpoints via `llava`. |
| [Uni³Sim](https://github.com/thu-nics/uni3sim) | [thu-nics/uni3sim](https://github.com/thu-nics/uni3sim) | [HarrisonWu42/uni3sim](https://github.com/HarrisonWu42/uni3sim) @ [`ec4c797f`](https://github.com/HarrisonWu42/uni3sim/commit/ec4c797f3009f918b21df66555118e39430b8e46) | [Apache-2.0](https://github.com/HarrisonWu42/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/LICENSE) | **Opt-in (`update = none`)**. GPU-free performance simulator for `omnispeed profile --simulate`; uses Git LFS and Linux x86_64 `.so` kernels; supports `OMNISPEED_UNI3SIM_ROOT`. |

## On-Demand Initialization

- **Training & evaluation ecosystem** (`lmms-eval`, `ms-swift`; skips `update = none` components):
  ```bash
  git submodule update --init --recursive
  ```
- **Native LLaVA-OneVision (`update = none`)**:
  ```bash
  git submodule update --init third_party/backbones/LLaVA-NeXT
  pip install --no-deps -e third_party/backbones/LLaVA-NeXT
  ```
- **Uni³Sim GPU-free simulator (`update = none`, requires `git-lfs` on Linux x86_64)**:
  ```bash
  git submodule update --init third_party/simulators/uni3sim
  # Or point to an existing checkout:
  export OMNISPEED_UNI3SIM_ROOT=/path/to/uni3sim
  ```

## Maintenance Boundaries

- Each external component retains its own `LICENSE` / `NOTICE` and file headers.
- Datasets, model weights, and optional third-party libraries remain governed by their own terms.
- Built-in OmniSpeed compression methods (`original` / `clean_room` / `adapted`) live in the main repository and are tracked in [NOTICE](../NOTICE) and [omnispeed/compressors/_catalog.py](../omnispeed/compressors/_catalog.py).
