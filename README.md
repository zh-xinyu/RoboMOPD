# RoboMOPD

RoboMOPD consolidates task-specialized flow-based vision-language-action policies
with multi-teacher on-policy distillation. It allocates trajectories and teacher
queries across task groups and reuses rollout observations across student updates.

[Project page](https://zh-xinyu.github.io/robomopd-page/)

Built on [RLinf at `e7609d4c`](https://github.com/RLinf/RLinf/tree/e7609d4c9e2f33c5ffc10b67c61c8e4b73208b45).

| Paper experiment | Initialization | Reproduction guide |
| --- | --- | --- |
| RoboTwin 2.0 + π0.5 | Joint SFT, 400 updates | [RoboTwin setup, training and evaluation](docs/reproduction/robotwin.md) |
| LIBERO + GR00T N1.5 | Offline distillation, 50 updates | [LIBERO setup, training and evaluation](docs/reproduction/libero.md) |

The main experiments cross uniform or adaptive allocation with one or two
updates per rollout round, using seeds 0 and 1. The adaptive four-update
configuration supports the supplementary reuse sensitivity analysis.

Both recipes use the shared training code with separate pinned runtimes. Copy
the machine templates outside the checkout to set GPU allocation, runtime,
model, and output paths. W&B is optional. See the [experiment
provenance](docs/reproduction/provenance.md) for source revisions and validation.

Source code is licensed under [Apache 2.0](LICENSE). Checkpoints and simulator
assets retain their respective upstream terms.
