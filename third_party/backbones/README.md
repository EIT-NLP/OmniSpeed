# 第三方 Backbone

本目录通过 Git submodule 固定 LLaVA-NeXT fork，为 LLaVA-OneVision 提供原生模型源码。
当前加载器使用仓库内的 `third_party/backbones/LLaVA-NeXT`，不是通过外部源码路径选择实现。
在仓库根目录执行 `git submodule update --init --recursive` 获取父仓库固定的版本。

上游、fork、固定提交、许可证与改动用途见[第三方组件表](../README.md)。
平台的 source bridge、输入输出、图像/视频压缩及验证边界见
[LLaVA-OneVision 适配说明](../../omnispeed/backbones/llava_onevision/README.md)。
模型权重另外通过运行配置指定，不放入此源码目录。
