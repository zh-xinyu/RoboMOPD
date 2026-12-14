<h1 align="center">RoboMOPD</h1>

<p align="center">
  <strong>面向 Flow-Based VLA 的多教师在线策略蒸馏</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09185"><img src="docs/assets/paper-zh.svg" width="64" height="26" alt="论文"></a> &nbsp;
  <a href="https://zh-xinyu.github.io/robomopd-page/"><img src="docs/assets/project-zh.svg" width="91" height="26" alt="项目主页"></a>
  &nbsp;
  <a href="docs/reproduction/libero.md"><img src="docs/assets/guide-zh.svg" width="151" height="26" alt="LIBERO 快速上手"></a> &nbsp;
  <a href="README.md"><img src="docs/assets/language-zh.svg" width="88" height="26" alt="English"></a>
</p>

**基于 [RLinf（`e7609d4c`）](https://github.com/RLinf/RLinf/tree/e7609d4c9e2f33c5ffc10b67c61c8e4b73208b45)。**
代码来源见 [NOTICE](NOTICE)。

RoboMOPD 用多教师在线策略蒸馏，将面向不同机器人任务训练的 flow-based VLA
专家融合到一个策略中。它按任务组分配 rollout 和蒸馏查询，并复用同一轮获得的环境观测。

## 快速上手

公开配方使用 GR00T N1.5 在四个 LIBERO 任务集上训练。一轮训练测试已在 Linux 和四张
48 GB RTX A6000 上通过。

### 1. 配置 LIBERO 并下载 checkpoints

```bash
git clone https://github.com/zh-xinyu/RoboMOPD.git
cd RoboMOPD
```

按 [LIBERO 安装指南](docs/reproduction/libero.md#runtime-and-resources) 配置环境，下载
student 和四个 teacher checkpoints。把[机器配置模板](toolkits/libero_gr00t/configs/machine.example.json)
复制为 `/data/libero.json`，填入[本地路径和 GPU 编号](docs/reproduction/libero.md#run-a-short-training-check)。

### 2. 运行一轮 rollout

```bash
python -m toolkits.libero_gr00t.run_offline50 \
  --machine /data/libero.json --smoke --r 2 --run
```

这一轮收集 16 条轨迹，更新 student 两次，并将 checkpoint 保存到
`<results>/offline50_smoke/` 下。启动脚本会打印 checkpoint 路径。省略 `--run`
可以先查看解析后的配置和运行计划。

### 3. 运行论文配方

```bash
python -m toolkits.libero_gr00t.run_offline50 \
  --machine /data/libero.json --method adaptive --r 2 --run
```

该命令启用自适应 rollout 和蒸馏查询分配，每轮 rollout 更新 student 两次。
省略 `--method` 和 `--r` 可运行均匀分配基线，每轮更新一次。
完整实验矩阵、评测命令和结果文件见 [LIBERO 指南](docs/reproduction/libero.md#reproduce-the-libero-experiments)。

## 使用自己的 checkpoints

[自定义 LIBERO 指南](docs/reproduction/custom-libero.md)说明如何替换兼容的 GR00T N1.5 checkpoints、
设置 rollout 和训练预算，以及为自适应分配提供 teacher 的评测结果。仓库也包含
RoboTwin 2.0 和 π0.5 的适配代码。

## 代码索引

| 功能 | 实现 |
| --- | --- |
| Rollout 和蒸馏查询分配 | [Rollout 分配](rlinf/utils/rollout_allocation.py)、[蒸馏查询配额](rlinf/algorithms/suite_distillation.py) |
| Teacher 路由与 flow 刷新 | [FSDP actor](rlinf/workers/actor/fsdp_actor_worker.py) |
| 解析 KL 蒸馏损失 | [损失函数](rlinf/algorithms/losses.py) |

LIBERO 实验采用的代码版本见[实验溯源](docs/reproduction/provenance.md)，本地检查命令见[贡献指南](CONTRIBUTING.md)。

本项目采用 [Apache License 2.0](LICENSE)。
