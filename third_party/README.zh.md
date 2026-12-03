[English](README.md) | 简体中文

# 第三方代码

本目录仅用于存放外部源码快照或可选 Git submodule，不放置 OmniSpeed 平台压缩算法。
核心 Python 推理（`omnispeed.apply`）、静态规划（`omnispeed.bind`）、性能剖析（`omnispeed profile`）与只读探针分析（`omnispeed analyze`）**零子模块依赖**。

`.gitmodules` 指定 fork 与跟踪分支；实际锁定版本以主仓 gitlink 提交为准。

## 当前固定组件

| 组件 / 上游仓库 | 所基于的上游版本 | Fork 分支与固定提交 | 许可证 | 改动用途与拉取策略 |
| --- | --- | --- | --- | --- |
| [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) | [`v0.7.2` / `cb45ac4d4`](https://github.com/EvolvingLMMs-Lab/lmms-eval/commit/cb45ac4d4a667ea5ef89c7a148bff69b3489b981) | [HarrisonWu42/lmms-eval](https://github.com/HarrisonWu42/lmms-eval)（`wh/omnispeed` @ [`486e02db`](https://github.com/HarrisonWu42/lmms-eval/commit/486e02dbec8870e6570a3556588ceae9222253bf)） | [MIT / Apache-2.0](https://github.com/HarrisonWu42/lmms-eval/blob/486e02dbec8870e6570a3556588ceae9222253bf/LICENSE) | 可选评测后端，承接 `omnispeed eval` 图像/视频/音频/全模态基准评测。 |
| [ms-swift](https://github.com/modelscope/ms-swift) | [`v4.4.0` / `0bf4560c3`](https://github.com/modelscope/ms-swift/commit/0bf4560c321fea823c147461085d8a20a9cd762b) | [HarrisonWu42/ms-swift](https://github.com/HarrisonWu42/ms-swift)（`wh/omnispeed` @ [`510b4d35`](https://github.com/HarrisonWu42/ms-swift/commit/510b4d3540320085a06de52186fba9b5cf8ef1f9)） | [Apache-2.0](https://github.com/HarrisonWu42/ms-swift/blob/510b4d3540320085a06de52186fba9b5cf8ef1f9/LICENSE) | 可选训练后端，承接 `omnispeed train` 训练生命周期（SFT/KD/DPO/GRPO/RSI）。 |
| [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) | [`bce12e479`](https://github.com/LLaVA-VL/LLaVA-NeXT/commit/bce12e479bc4dfee2b9c50c88137b01ff51bd483)（`1.7.0.dev0`） | [HarrisonWu42/LLaVA-NeXT](https://github.com/HarrisonWu42/LLaVA-NeXT)（`main` @ [`dba0fb6c`](https://github.com/HarrisonWu42/LLaVA-NeXT/commit/dba0fb6ccae2725b275d71cce819fa0b132d5a9b)） | [Apache-2.0](https://github.com/HarrisonWu42/LLaVA-NeXT/blob/dba0fb6ccae2725b275d71cce819fa0b132d5a9b/LICENSE) | **按需拉取（`update = none`）**。仅在使用原生 `llava` 源码加载 LLaVA-OneVision 权重时需要。 |
| [Uni³Sim](https://github.com/thu-nics/uni3sim) | [thu-nics/uni3sim](https://github.com/thu-nics/uni3sim) | [HarrisonWu42/uni3sim](https://github.com/HarrisonWu42/uni3sim) @ [`ec4c797f`](https://github.com/HarrisonWu42/uni3sim/commit/ec4c797f3009f918b21df66555118e39430b8e46) | [Apache-2.0](https://github.com/HarrisonWu42/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/LICENSE) | **按需拉取（`update = none`）**。面向 `omnispeed profile --simulate` 的免卡硬件仿真后端；含 Git LFS 与 Linux x86_64 `.so` 核，支持 `OMNISPEED_UNI3SIM_ROOT` 覆盖。 |

## 按需初始化命令

- **训练与评测子模块**（`lmms-eval`、`ms-swift`；自动跳过 `update = none` 组件）：
  ```bash
  git submodule update --init --recursive
  ```
- **原生 LLaVA-OneVision（`update = none`）**：
  ```bash
  git submodule update --init third_party/backbones/LLaVA-NeXT
  pip install --no-deps -e third_party/backbones/LLaVA-NeXT
  ```
- **Uni³Sim 免卡仿真器（`update = none`，Linux x86_64 需提前安装 `git-lfs`）**：
  ```bash
  git submodule update --init third_party/simulators/uni3sim
  # 或直接指向已有本机目录：
  export OMNISPEED_UNI3SIM_ROOT=/path/to/uni3sim
  ```

## 维护边界

- 各外部组件保留其自身 `LICENSE` / `NOTICE` 与文件头声明。
- 数据集、模型权重与可选第三方依赖各自适用独立条款。
- 主仓 87 项内置压缩方法的三类溯源（`original` / `clean_room` / `adapted`）统一维护于根目录 [NOTICE](../NOTICE) 与方法登记表 [omnispeed/compressors/_catalog.py](../omnispeed/compressors/_catalog.py)。
