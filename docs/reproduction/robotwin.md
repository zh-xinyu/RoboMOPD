# RoboTwin 2.0 with π0.5

The shared student starts from Joint-SFT400. Each of the four SFT specialists
supervises its own task: `open_laptop`, `handover_mic`, `dump_bin_bigbin`, or
`stack_bowls_two`. The [paper recipe](../../toolkits/robotwin_mopd/new4/recipe.json)
fixes 32 trajectories per round and 256 samples per update. Save and evaluate
every five rounds through round 50. The main result uses round 40 and 100
independent episodes per task on the shared held-out scene set.

## Runtime and resources

Use Linux, four RTX PRO 6000 Blackwell GPUs, and 32 CPU cores with the bundled
CUDA 12.8 profile. Use persistent absolute paths in place of the examples. The
verified input bundle is about 75 GB, and each new run checks for at least
300 GiB of free disk space.

```bash
bash toolkits/robotwin_mopd/formal/install.sh /data/robotwin-runtime blackwell-cu128-candidate
source /data/robotwin-runtime/env.sh
python -m toolkits.robotwin_mopd.formal.blackwell install --runtime /data/robotwin-runtime
source /data/robotwin-runtime/env.sh
python toolkits/robotwin_mopd/setup/download_assets.py
(cd "$ROBOTWIN_PATH" && python script/update_embodiment_config_path.py)

git clone https://github.com/niejunnan25/PACE.git /data/PACE
git -C /data/PACE checkout fd2e624cc19325cc9b20a620c82d51c0d8e25cc1
python -m toolkits.robotwin_mopd.new4.download_resources --resource-root /data/robotwin-models
```

The downloader checks the complete student, teachers, tokenizer, and per-task
normalizers against the [resource manifest](../../toolkits/robotwin_mopd/new4/resources.json)
and [pinned model revision](https://huggingface.co/theo-zhou/vla-mopd-checkpoints/tree/c8b4f7559ad189921598c0a33ba82d8ff3dda5a6/robotwin2/pi05).
Keep its Hugging Face cache until the runs finish.

## Train and evaluate

Copy the [machine template](../../toolkits/robotwin_mopd/new4/machine.example.json)
outside the checkout. Fill `runtime_root`, `resource_root`, `output_root`, and
`pace_reference_root`. Set `CUDA_VISIBLE_DEVICES` to the four devices allocated
to the job. The default microbatch is 16 per GPU.

```bash
python -m toolkits.robotwin_mopd.new4.experiment --machine /data/robotwin.json plan
python -m toolkits.robotwin_mopd.new4.experiment --machine /data/robotwin.json validate
python -m toolkits.robotwin_mopd.new4.experiment --machine /data/robotwin.json evaluate-initial
python -m toolkits.robotwin_mopd.new4.experiment --machine /data/robotwin.json run --job uniform_r1_s0
```

The validation step checks runtime and resources, then runs a teacher rollout
and a student train/save/resume/evaluate check. The plan lists all supported job
IDs, including adaptive R4. Omit `--job` for the full queue. Use separate
output roots and Ray ports for concurrent queues on different allocations.

The launcher evaluates saved checkpoints after each training job. Use
`evaluate --job ID` to evaluate an existing run and `summarize` to rebuild
the exports. Under `deliverables/`, `checkpoint_results.csv` contains
per-task and macro success by round, and `experiment_results.csv` reports
the paper endpoint at round 40. The starting policy result is stored under
`eval/uniform_r1_s0/round0/`.
