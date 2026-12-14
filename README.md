<h1 align="center">RoboMOPD</h1>

<p align="center">
  <strong>Interaction-Efficient Multi-Teacher On-Policy Distillation for<br>
  Flow-Based Vision-Language-Action Models</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09185"><img src="docs/assets/paper-en.svg" width="80" height="26" alt="Paper"></a> &nbsp;
  <a href="https://zh-xinyu.github.io/robomopd-page/"><img src="docs/assets/project-en.svg" width="126" height="26" alt="Project Page"></a>
  &nbsp;
  <a href="docs/reproduction/libero.md"><img src="docs/assets/guide-en.svg" width="174" height="26" alt="LIBERO Quick Start"></a> &nbsp;
  <a href="README.zh-CN.md"><img src="docs/assets/language-en.svg" width="89" height="26" alt="简体中文"></a>
</p>

**Built on [RLinf (`e7609d4c`)](https://github.com/RLinf/RLinf/tree/e7609d4c9e2f33c5ffc10b67c61c8e4b73208b45).**
See [NOTICE](NOTICE) for code provenance.

RoboMOPD distills task-specialized robot policies into a single flow-based VLA.
It routes analytic KL supervision by task, allocates rollout and query
budgets across task groups, and refreshes flow states between student
updates while reusing collected observations.

## Quick start

The public recipe trains GR00T N1.5 on four LIBERO suites. The smoke test was
validated on Linux with four 48 GB RTX A6000 GPUs.

### 1. Set up LIBERO and download the checkpoints

```bash
git clone https://github.com/zh-xinyu/RoboMOPD.git
cd RoboMOPD
```

Follow the [LIBERO setup guide](docs/reproduction/libero.md#runtime-and-resources)
to install the runtime and download the student and four specialists. Copy the
[machine template](toolkits/libero_gr00t/configs/machine.example.json) to
`/data/libero.json` and fill in your [local paths and GPU IDs](docs/reproduction/libero.md#run-a-short-training-check).

### 2. Run one rollout round

```bash
python -m toolkits.libero_gr00t.run_offline50 \
  --machine /data/libero.json --smoke --r 2 --run
```

This collects 16 trajectories, runs two student updates, and saves a checkpoint
under `<results>/offline50_smoke/`. The launcher prints the checkpoint path.
Omit `--run` to preview the resolved configuration and launch plan.

### 3. Run the paper recipe

```bash
python -m toolkits.libero_gr00t.run_offline50 \
  --machine /data/libero.json --method adaptive --r 2 --run
```

This enables adaptive rollout and query allocation with two student updates per
rollout round. Omit the `--method` and `--r` options to run the uniform baseline
with one update per round. See the [LIBERO guide](docs/reproduction/libero.md#reproduce-the-libero-experiments)
for the full run matrix, evaluation commands, and result files.

## Train with your own checkpoints

The [custom LIBERO guide](docs/reproduction/custom-libero.md) shows how to
substitute compatible GR00T N1.5 checkpoints, set the rollout and training
budgets, and supply specialist evaluation results for adaptive allocation.
The repository also includes RoboTwin 2.0 and π0.5 adapters.

## Code map

| Component | Implementation |
| --- | --- |
| Rollout and query allocation | [Rollout allocator](rlinf/utils/rollout_allocation.py), [query quotas](rlinf/algorithms/suite_distillation.py) |
| Teacher routing and flow refresh | [FSDP actor](rlinf/workers/actor/fsdp_actor_worker.py) |
| Analytic KL distillation loss | [Loss functions](rlinf/algorithms/losses.py) |

See [experiment provenance](docs/reproduction/provenance.md) for the LIBERO
source revisions and [contributing](CONTRIBUTING.md) for local checks.

## Citation

```bibtex
@misc{zhou2026robomopd,
  title = {{RoboMOPD}: Interaction-Efficient Multi-Teacher On-Policy Distillation for Flow-Based Vision-Language-Action Models},
  author = {Zhou, Xinyu and Peng, Jie and Li, Yifan and Yan, Bo and Wang, Song and Kong, Yu and Tan, Xiaobo and Chen, Tianlong},
  year = {2026},
  eprint = {2612.09185},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.09185}
}
```

## License and acknowledgements

RoboMOPD is released under the [Apache License 2.0](LICENSE). We thank the
RLinf contributors for the training and simulation infrastructure. Checkpoints,
simulator assets, and separately licensed components retain their respective
upstream terms.
