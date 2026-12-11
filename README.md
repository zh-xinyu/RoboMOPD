# RoboMOPD

**Interaction-Efficient Multi-Teacher On-Policy Distillation for Flow-Based Vision-Language-Action Models**

[Paper](https://arxiv.org/abs/2612.09185) · [Project page](https://zh-xinyu.github.io/robomopd-page/) · [LIBERO quick start](docs/reproduction/libero.md) · [中文简介](README.zh-CN.md)

> **Built on [RLinf at `e7609d4c`](https://github.com/RLinf/RLinf/tree/e7609d4c9e2f33c5ffc10b67c61c8e4b73208b45).**
> RoboMOPD uses RLinf's distributed training and simulation infrastructure to
> distill task specialists into a shared policy. It adds multi-teacher routing,
> analytic KL supervision for flow-based policies, rollout and query allocation,
> and flow refresh across student updates. See [NOTICE](NOTICE) for code
> provenance.

## Quick start

The [LIBERO + GR00T N1.5 guide](docs/reproduction/libero.md) covers environment
setup, the student initialization and four specialist checkpoints, training,
and independent evaluation. Copy the machine template once to set local
paths and GPU IDs. Use `--smoke --r 2 --run` to try one real rollout round
and save a checkpoint. For the full experiment, the default is Uniform R1
with seed 0. Use `--method adaptive --r 2` to enable both RoboMOPD mechanisms.

The launcher saves a complete `resolved_config.yaml` for each run. See the
[LIBERO experiment provenance](docs/reproduction/provenance.md) for the
source revisions and evaluation protocol.

## Extending RoboMOPD

The [custom LIBERO guide](docs/reproduction/custom-libero.md) shows how to
train with your own student and teachers, adjust the rollout budget, and
enable adaptive allocation.

The [rollout allocator](rlinf/utils/rollout_allocation.py) schedules task
groups, and the [FSDP actor](rlinf/workers/actor/fsdp_actor_worker.py) routes
teacher supervision and refreshes flow states between updates. The
[analytic KL loss](rlinf/algorithms/losses.py) is shared across the two model
families studied in the paper. The repository also includes the RoboTwin 2.0
and π0.5 adapters for use with your own checkpoints.

See the [contribution guide](CONTRIBUTING.md) for local checks and the
[RLinf documentation](https://rlinf.readthedocs.io/) for the upstream
training infrastructure.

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
