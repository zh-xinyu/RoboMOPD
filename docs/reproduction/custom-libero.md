# Train with your own LIBERO checkpoints

Use the [LIBERO runtime](libero.md#runtime-and-resources) and the same model
architecture, observation inputs, and action space as the supplied GR00T N1.5
recipe. Keep each checkpoint's complete weights, `config.json`, and
`experiment_cfg/metadata.json`.

## Start with uniform allocation

From the repository root, run the lower-level launcher with your own checkpoint
directories. Put the Object, Goal, and Long teachers in `object`, `goal`, and
`long` subdirectories under `--models`. Point `--spatial-teacher` directly to
the Spatial teacher. The launcher writes the resulting Hydra configuration
and job plan into a new output directory.

```bash
runtime=/data/libero-runtime/bin/python
WANDB_MODE=disabled "$runtime" -m toolkits.libero_gr00t.launch_production \
  --python "$runtime" \
  --config-name libero_mopd_uniform_offline50_r1 \
  --execution-protocol official-mixed --rollout-steps 480 \
  --student /data/my-student --models /data/my-teachers \
  --spatial-teacher /data/my-teachers/spatial \
  --gpus 0 1 2 3 --cpus 32 --seed 0 \
  --updates 1 --save-every-updates 1 \
  --trajectories-per-round 16 --global-batch-size 128 \
  --native-microbatch-size 4 --skip-finished-rollout \
  --output /data/my-run-plan
```

Inspect `resolved_config.yaml` and `launch.json`. To start training, add
`--run` and choose a fresh `--output` directory. Use
`--trajectories-per-round` to change the interaction budget, and
`--global-batch-size` to set the number of queries per update. For reuse,
select `libero_mopd_uniform_offline50_r2` and use even values for
`--updates` and `--save-every-updates`. Those two flags count student
updates, so two updates at R2 use one environment rollout round.

## Add adaptive allocation

Evaluate each routed teacher on its own tasks using the rollout protocol of
your experiment. Record the number of successes, episodes, and simulation
steps for each task. The [reference loader](../../rlinf/utils/rollout_allocation.py)
expects a JSON file with `schema_version: 1`, `status: "COMPLETE"`,
`training_signature`, `teacher_checkpoints`, `wall_seconds`, and `tasks`.
Each task row contains `task`, `suite`, `horizon`, `episodes`, `successes`,
and `simulation_steps`. Compute the signature with `training_signature(cfg)`
on the resolved training YAML. The checked-in
[LIBERO reference bundle](../../toolkits/libero_gr00t/configs/teacher_reference_release.json)
contains the corresponding fields for the paper's teacher set.

Set `OPD_LIBERO_TEACHER_REFERENCE` to the absolute path of your complete
reference JSON and use `--config-name libero_mopd_adaptive_release_offline50_rho1_r2`
in the command above. Begin with `--updates 2 --save-every-updates 2` to
check the new configuration. The recipe starts with uniform quotas and
switches to adaptive allocation after its warmup and coverage requirements
are met.

For a different task roster or environment, start with a Hydra configuration
and use [the embodied training entry point](../../examples/embodiment/train_embodied_agent.py).
Keep the task groups in `env.train` consistent with the teacher keys in
`rollout.expert_models`. The four-suite launcher above handles the predefined
LIBERO roster.
