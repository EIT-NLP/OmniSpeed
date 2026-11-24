# Licensing and External Resources

English | [简体中文](licensing.zh.md)

OmniSpeed's own code is declared Apache-2.0 in the root [LICENSE](../../LICENSE).
[NOTICE](../../NOTICE) and the [comparison provenance notice](../../omnispeed/compressors/comparison/NOTICE.md)
describe provenance and external-asset boundaries; these notices do not grant permission on behalf of third parties.

## Original Work and Paper Reimplementations

MWOP is original research by the project author and collaborators. Differences between its public version and OmniSpeed integration
are recorded as version and integration choices. Other paper algorithms are recorded as team reimplementations. Paper citations, matching algorithm names,
reference repositories, and code similarity alone do not establish copying or justify applying a reference repository's license directly to the local implementation.
Where evidence establishes direct adoption of code, retain the applicable copyright, license, and modification notices separately.

## YOPO Analysis Workflow and Masks

The project author confirmed that the team generated masks for OV and Qwen2.5-VL through its own reimplementation of the
[YOPO heuristic analysis workflow](https://arxiv.org/abs/2410.06169), rather than downloading official masks. The YOPO method and paper remain attributed to their authors; the masks are team-generated calibration results,
no longer classified as external assets awaiting authorization. This provenance statement does not replace effectiveness validation for a specific checkpoint.

This release does not bundle precomputed masks; whether to provide them will be decided after the complete artifacts are located and organized.
This is a change in release scope, not an unresolved external-asset authorization issue. The existing file has been removed from the current source tree and
[package-data configuration](../../pyproject.toml); historical commits have not been rewritten.
Users should follow the [YOPO calibration workflow](../support/image/comparison_methods.md#yopo-user-provided-calibration-masks)
to generate a file for their checkpoint and load it with `head_mask_source: file` and `head_mask_path`;
`none` is only for ablations that disable head pruning. A shared LLM architecture does not imply that calibration results can be reused across models.

## External Models and Data

Local paths, example links, and support statements do not imply that the project owns redistribution rights for the corresponding weights or data.
Users should check terms against their actual model version, data source, and use. The following public reference versions have been checked;
this does not establish that a user's local checkpoint matches them:

| Resource | License declared by the reference version | Usage boundary |
| --- | --- | --- |
| [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE) | Qwen RESEARCH LICENSE AGREEMENT | Research/evaluation use; commercial use requires a separate license application; redistribution has additional agreement, attribution, and other requirements |
| [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/f75b40e3da2003cdd6e1829b1f420ca70797c34e/LICENSE) | Qwen RESEARCH LICENSE AGREEMENT | As above; the Qwen family name does not imply that every model size is Apache-2.0 |
| [NV-Embed-v2](https://huggingface.co/nvidia/NV-Embed-v2/blob/3fa59658547db50a1e8e3346cf057fd0c77ed6ef/README.md) | CC-BY-NC-4.0 | The model card explicitly excludes commercial use; the main repository's MMAU-Pro environment example references this model |

These models are not packaged with the main-repository code. Their research-use restrictions do not make OmniSpeed's own code research-only.
Assess MMMU and other data, and checkpoints produced by compression or training, according to their actual sources and applicable terms.
Do not infer permission from `--plan_only`, successful model loading, or passing tests.

## Dependencies and Binaries

`pyproject.toml`, `requirements/`, and `constraints/` declare dependencies; this does not mean their code
is all included in the OmniSpeed wheel. Inspect actual files when distributing environments, containers, or installers that include dependencies.

- [zhconv 1.4.3](https://github.com/gumblex/zhconv/blob/0f066eb3df92f73714eedf36f287839e993fa922/README.md)
  has MIT-licensed code, while its conversion tables are GPLv2+; do not label the entire component simply MIT.
- [FFmpeg](https://ffmpeg.org/legal.html) terms depend on the actual build and enabled components; a version number alone does not establish binary licensing terms.
- Check CUDA runtime redistribution against the [NVIDIA terms](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html)
  for the corresponding version. Availability through pip does not imply unrestricted repackaging.
- License fields in PyPI metadata are review clues, not substitutes for license files in release archives, nested components, or actual build evidence.

## Release Boundaries

Main-repository source, an OmniSpeed wheel, a complete runtime environment, and model/data packages are different distributions.
Handle applicable permissions and notices for the actual contents before release. The project owner confirmed that current documentation media have the necessary usage permissions;
this is recorded as an owner confirmation and is no longer pending. Actual wheel/sdist validation is deferred at the owner's request,
remains unverified, and is not a completion criterion for this round.

At the project owner's request, this licensing review excludes the three submodules and their contents. It therefore cannot establish
that a full distribution containing those submodules has passed review. See [TODO](../TODO.md) for unresolved provenance and asset items.
