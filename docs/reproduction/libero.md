# LIBERO with GR00T N1.5

Four RLinf PPO specialists supervise Spatial, Object, Goal, and Long (LIBERO-10).
The shared student starts from Offline-Distilled-50. Each round collects 64
trajectories, and each student update uses 512 samples. The [recipe
module](../../toolkits/libero_gr00t/offline50_recipe.py) selects the
tracked YAML for each 80-round run.

## Runtime and resources

Use Linux, four GPUs, and `uv==0.10.4`. Select the Ampere/Ada profile below or
`gr00t-n15-libero-blackwell-cu128` for Blackwell. The profile locks the sources,
packages, and GPU wheels. Replace the example paths with local absolute paths.

```bash
export ROBOMOPD_LIBERO_PROFILE=gr00t-n15-libero-20261105-r2
python requirements/opd_profile.py install --profile "$ROBOMOPD_LIBERO_PROFILE" --runtime /data/libero-runtime
python -m toolkits.libero_gr00t.prepare_runtime --profile "$ROBOMOPD_LIBERO_PROFILE" --runtime /data/libero-runtime
python requirements/opd_profile.py verify --profile "$ROBOMOPD_LIBERO_PROFILE" --runtime /data/libero-runtime --gpu
```

Download the entire student directory, including metadata and both shards.

```bash
hf download theo-zhou/vla-mopd-checkpoints \
  --revision 6cfe84dee38d843fff2340873da8cb1272eef474 \
  --include 'libero/groot-n15/offline-velocity-distillation/checkpoint-50/*' \
  --local-dir /data/libero-models/student
```

Download the full teacher directories from the following sources. The
[calibration manifest](../../toolkits/libero_gr00t/configs/teacher_reference_release.json)
checks the exact teacher weight and metadata digests before adaptive training.

| Suite | Checkpoint | Subdirectory in model store |
| --- | --- | --- |
| Spatial | [RLinf Spatial Step400](https://huggingface.co/RLinf/RLinf-Gr00t-RL-Spatial-Step400/tree/a0a9a6bf72dd2bb9484913813234909acce0cb8d) | `spatial` |
| Object | [RLinf Object Step400](https://huggingface.co/RLinf/RLinf-Gr00t-RL-Object-Step400/tree/5eb03ebbc74d9f6594475288ca46cec1b29beaca) | `object` |
| Goal | [RLinf Goal Step500](https://huggingface.co/RLinf/RLinf-Gr00t-RL-Goal-Step500/tree/f91ad61d5ff4b9f906af3849f2b097868d93e6de) | `goal` |
| Long | [RLinf Long Step300](https://huggingface.co/RLinf/RLinf-Gr00t-RL-Long-Step300/tree/2c3d290c05741051a2ff12c750de460503c077f1) | `long` |

For example, download the Spatial specialist with the following command. Use
the model and revision from the corresponding link for each of the other suites.

```bash
hf download RLinf/RLinf-Gr00t-RL-Spatial-Step400 \
  --revision a0a9a6bf72dd2bb9484913813234909acce0cb8d \
  --include config.json model.safetensors 'experiment_cfg/*' \
  --local-dir /data/libero-models/spatial
```

## Train and evaluate

Copy the [machine template](../../toolkits/libero_gr00t/configs/machine.example.json)
outside the checkout. Point `python` to `/data/libero-runtime/bin/python`.
Fill `models`, `spatial_teacher`, and `student` with the complete model
paths. Set the allocated physical GPU IDs in `gpus`, choose persistent
`results` and `csv_dir` paths, and create `csv_dir`.

```bash
python -m toolkits.libero_gr00t.run_offline50 --machine /data/libero.json --r 1 --verify-only
python -m toolkits.libero_gr00t.run_offline50 --machine /data/libero.json --method uniform --r 1 --seed 0
python -m toolkits.libero_gr00t.run_offline50 --machine /data/libero.json --method uniform --r 1 --seed 0 --run
```

Repeat with both methods, both main reuse settings (`--r 1` or `--r 2`), and
`--seed 0` or `--seed 1`. Use `--method adaptive --r 4` for the supplementary
sensitivity experiment. For an existing completed run, supply its original
method, R, and seed with `--evaluate-all --run`.

The launcher collects independent learning-curve measurements at rounds
0/10/20/30/40/60/80 using 20 fixed initial states per task. The initial and final
checkpoints also have 50-state measurements. Their first 20 trials provide the
corresponding curve points. Find the separate 20-state curve and 50-state
checkpoint CSVs under `<csv_dir>/offline50_80r/`.

Adaptive R4 writes to `<csv_dir>/offline50_80r_r4/` and evaluates the same
initializer again, as in the supplementary study. Its two seeds share that
measurement.
