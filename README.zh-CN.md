# RoboMOPD

RoboMOPD 用多教师在线策略蒸馏，将面向不同机器人任务训练的 flow-based VLA
专家融合到一个策略中。它按任务组分配 rollout 和蒸馏查询，并复用同一轮获得的环境观测。

[English README](README.md) · [论文](https://arxiv.org/abs/2612.09185) · [项目主页](https://zh-xinyu.github.io/robomopd-page/)

## 快速上手

按 [LIBERO + GR00T N1.5 指南](docs/reproduction/libero.md) 安装运行环境、下载
checkpoint，并填写机器配置。加上 `--smoke --r 2 --run` 可执行一轮真实仿真
rollout、完成两次更新并保存 checkpoint。完整实验默认使用均匀分配、`R=1` 和
seed 0。

如果你准备替换 student 或 teacher，参见[自定义训练指南](docs/reproduction/custom-libero.md)。

代码基于 [RLinf](https://github.com/RLinf/RLinf)，沿用
[Apache License 2.0](LICENSE)。上游版本和组件来源见 [NOTICE](NOTICE)。
