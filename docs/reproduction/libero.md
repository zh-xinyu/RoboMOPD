# Quick start with LIBERO and GR00T N1.5

Four RLinf PPO specialists supervise Spatial, Object, Goal, and Long (LIBERO-10).
The shared student starts from Offline-Distilled-50. Each round collects 64
trajectories, and each student update uses 512 samples. The [recipe
module](../../toolkits/libero_gr00t/offline50_recipe.py) selects the
tracked YAML for each 80-round run.

## Runtime and resources

Use Linux and `uv==0.10.4`. The public smoke test was validated on four RTX
A6000 GPUs with 48 GB of memory each. Select the Ampere/Ada profile below or
`gr00t-n15-libero-blackwell-cu128` for Blackwell. The profiles lock the sources,
packages, and GPU wheels. Replace the example paths with local absolute paths.

```bash
export ROBOMOPD_LIBERO_PROFILE=gr00t-n15-libero-20261105-r2
python requirements/opd_profile.py install --profile "$ROBOMOPD_LIBERO_PROFILE" --runtime /data/libero-runtime
python -m toolkits.libero_gr00t.prepare_runtime --profile "$ROBOMOPD_LIBERO_PROFILE" --runtime /data/libero-runtime
/data/libero-runtime/bin/python requirements/opd_profile.py verify --profile "$ROBOMOPD_LIBERO_PROFILE" --runtime /data/libero-runtime --gpu
```

Download the entire student directory, including metadata and both shards.

```bash
/data/libero-runtime/venv/bin/hf download theo-zhou/vla-mopd-checkpoints \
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

Download all four specialists into the same model store.

```bash
download_teacher() {
  /data/libero-runtime/venv/bin/hf download "$1" --revision "$2" \
    --include config.json model.safetensors 'experiment_cfg/*' \
    --local-dir "/data/libero-models/$3"
}
download_teacher RLinf/RLinf-Gr00t-RL-Spatial-Step400 a0a9a6bf72dd2bb9484913813234909acce0cb8d spatial
download_teacher RLinf/RLinf-Gr00t-RL-Object-Step400 5eb03ebbc74d9f6594475288ca46cec1b29beaca object
download_teacher RLinf/RLinf-Gr00t-RL-Goal-Step500 f91ad61d5ff4b9f906af3849f2b097868d93e6de goal
download_teacher RLinf/RLinf-Gr00t-RL-Long-Step300 2c3d290c05741051a2ff12c750de460503c077f1 long
```

## Run a short training check

Copy the [machine template](../../toolkits/libero_gr00t/configs/machine.example.json)
outside the checkout. Point `python` to `/data/libero-runtime/bin/python`.
Set `models` to `/data/libero-models` and `spatial_teacher` to
`/data/libero-models/spatial`. Set `student` to the full path
`/data/libero-models/student/libero/groot-n15/offline-velocity-distillation/checkpoint-50`.
Set the allocated physical GPU IDs in `gpus`, choose persistent
`results` and `csv_dir` paths, and create `csv_dir`. The template disables W&B.

```bash
python -m toolkits.libero_gr00t.run_offline50 --machine /data/libero.json --smoke --r 2 --run
```

This run collects 16 trajectories over the four suites, runs two updates with
128 samples each, and saves a checkpoint. It uses real simulator rollouts and
refreshes flow states before the second update. Outputs go under
`<results>/offline50_smoke/`. The launcher prints the checkpoint path on
completion. Omit `--run` to write the configuration and preview the job.

## Reproduce the LIBERO experiments

```bash
python -m toolkits.libero_gr00t.run_offline50 --machine /data/libero.json
python -m toolkits.libero_gr00t.run_offline50 --machine /data/libero.json --run
```

The default run uses uniform rollout allocation, one update per rollout, and
seed 0. The command without `--run` resolves the configuration and writes a plan.
The launcher saves `resolved_config.yaml` with each plan and run.
To check the student weights by themselves, use `--verify-only`.

To run with adaptive rollout and query allocation and two updates per rollout,
use the same machine configuration.

```bash
python -m toolkits.libero_gr00t.run_offline50 --machine /data/libero.json --method adaptive --r 2 --run
```

For the full LIBERO comparison, vary `--method uniform` or `--method adaptive`,
`--r 1` or `--r 2`, and `--seed 0` or `--seed 1`. Use
`--method adaptive --r 4` for the supplementary sensitivity experiment. To
evaluate an existing run, supply its original method, R, and seed with
`--evaluate-all --run`.

The launcher collects independent learning-curve measurements at rounds
0/10/20/30/40/60/80 using 20 fixed initial states per task. The initial and final
checkpoints also have 50-state measurements. Their first 20 trials provide the
corresponding curve points. Find the separate 20-state curve and 50-state
checkpoint CSVs under `<csv_dir>/offline50_80r/`.

Adaptive R4 writes to `<csv_dir>/offline50_80r_r4/` and evaluates the same
initializer again, as in the supplementary study. Its two seeds share that
measurement.

See [training with your own checkpoints](custom-libero.md) to use the same
training code with a different student or specialist policies.
