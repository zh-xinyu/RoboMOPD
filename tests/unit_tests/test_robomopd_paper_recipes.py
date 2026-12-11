# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Check the public LIBERO recipe and RoboTwin environment setup."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.config import (
    validate_flow_refresh_cfg,
    validate_rollout_allocation_cfg,
    validate_suite_distillation_cfg,
)
from rlinf.utils.rollout_allocation import training_signature
from toolkits.libero_gr00t import launch_production, run_offline50
from toolkits.libero_gr00t.offline50_recipe import CONFIG_NAMES


def test_robotwin_generated_runtime_activation(tmp_path, monkeypatch):
    """Exercise the same environment writer and activation used by a new install."""
    monkeypatch.setenv("ROBOTWIN_RUNTIME_ROOT", str(tmp_path))
    repo = Path(__file__).resolve().parents[2]
    script = repo / "toolkits/robotwin_mopd/setup/write_environment.sh"
    subprocess.run(["bash", str(script)], check=True)
    subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" && test "$VIRTUAL_ENV" = "$2"',
            "activate",
            str(tmp_path / "env.sh"),
            str(tmp_path / "venv"),
        ],
        check=True,
    )


def test_robotwin_calibration_signature_keeps_protocol_fields():
    """Keep task and action normalization metadata in RoboTwin calibration."""
    tasks = ["open_laptop"]
    normalizers = {"open_laptop": "norm_stats.json"}
    cfg = OmegaConf.create(
        {
            "env": {"train": {"env_type": "robotwin", "task_names": tasks}},
            "actor": {"model": {"opd_task_norm_stats": normalizers}},
            "rollout": {"model": {}, "expert_models": {}},
        }
    )
    signature = training_signature(cfg)
    assert signature["env"]["task_names"] == tasks
    assert signature["model"]["opd_task_norm_stats"] == normalizers


def test_libero_paper_configs():
    """Compose every paper YAML and check the round/update and budget contracts."""
    directory = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    assert len(CONFIG_NAMES) == 5
    with initialize_config_dir(version_base=None, config_dir=str(directory)):
        for name in CONFIG_NAMES:
            cfg = compose(config_name=name)
            adaptive = "_adaptive_" in name
            reuse = int(name[-1])
            assert cfg.env.train.total_num_envs == 64
            assert cfg.actor.global_batch_size == 512
            assert cfg.algorithm.flow_refresh_updates == reuse
            assert cfg.runner.rollout_allocation.mode == (
                "adaptive" if adaptive else "uniform"
            )
            assert cfg.runner.max_steps == 80 * reuse
            assert cfg.runner.save_interval == 10 * reuse
            assert (
                OmegaConf.select(
                    cfg, "algorithm.sync_suite_query_weights", default=False
                )
                == adaptive
            )
            if adaptive:
                assert cfg.runner.rollout_allocation.rho == 1.0


def test_libero_cli_defaults(tmp_path, monkeypatch):
    """The no-options plan uses the Uniform R1 recipe and never launches training."""
    machine = tmp_path / "libero.json"
    paths = ("python", "models", "spatial_teacher", "student", "results", "csv_dir")
    machine.write_text(json.dumps({key: str(tmp_path / key) for key in paths}))
    monkeypatch.setattr(run_offline50, "verify_initializer", lambda path: "verified")

    def compose_only(command, **kwargs):
        assert "--run" not in command
        assert "libero_mopd_uniform_offline50_r1" in command
        output = Path(command[command.index("--output") + 1])
        output.mkdir(parents=True)
        (output / "resolved_config.yaml").write_text("{}")

    monkeypatch.setattr(run_offline50.subprocess, "run", compose_only)
    run_offline50.main(["--machine", str(machine)])
    report = next((tmp_path / "results").rglob("offline50_experiment.json"))
    result = json.loads(report.read_text())
    assert (result["method"], result["r"], result["seed"]) == ("uniform", 1, 0)


def test_libero_cli_smoke_only_runs_one_rollout(tmp_path, monkeypatch, capsys):
    """Keep the short run separate from paper training and evaluation."""
    machine = tmp_path / "libero.json"
    paths = ("python", "models", "spatial_teacher", "student", "results", "csv_dir")
    machine.write_text(json.dumps({key: str(tmp_path / key) for key in paths}))
    monkeypatch.setattr(run_offline50, "verify_initializer", lambda path: "verified")

    def launch_smoke(command, **kwargs):
        def option(name):
            return command[command.index(name) + 1]

        assert "--run" in command
        assert option("--run-purpose") == "pilot"
        assert option("--config-name") == "libero_mopd_uniform_offline50_r2"
        assert option("--updates") == option("--save-every-updates") == "2"
        assert option("--trajectories-per-round") == "16"
        assert option("--global-batch-size") == "128"
        output = Path(option("--output"))
        assert output.parent.name == "offline50_smoke"
        checkpoint = output / "libero_production_smoke/checkpoints/global_step_2"
        weights = checkpoint / "actor/model_state_dict/full_weights.pt"
        weights.parent.mkdir(parents=True)
        weights.touch()
        (checkpoint / "runner_state.json").write_text("{}")

    monkeypatch.setattr(run_offline50.subprocess, "run", launch_smoke)
    run_offline50.main(["--machine", str(machine), "--smoke", "--r", "2", "--run"])
    assert "Smoke checkpoint:" in capsys.readouterr().out
    assert not (tmp_path / "csv_dir").exists()


def test_libero_reuse_sensitivity_has_its_own_initializer_measurement(tmp_path):
    """Keep the independently evaluated R4 initializer shared by its two seeds."""
    template = Path(run_offline50.__file__).parent / "configs/machine.example.json"
    settings = json.loads(template.read_text())
    for key in ("python", "models", "spatial_teacher", "student", "results", "csv_dir"):
        settings[key] = str(tmp_path / key)
    machine = tmp_path / "libero.json"
    machine.write_text(json.dumps(settings))
    main = run_offline50.effective_settings(SimpleNamespace(machine=machine, r=2))
    sensitivity = run_offline50.effective_settings(
        SimpleNamespace(machine=machine, r=4)
    )
    assert main["results"] == sensitivity["results"]
    assert Path(main["csv_dir"]).name == "offline50_80r"
    assert Path(sensitivity["csv_dir"]).name == "offline50_80r_r4"


def test_libero_production_configs(tmp_path, monkeypatch):
    """Use the normal launcher and verify resolved paper settings and quota routing."""
    python = tmp_path / "runtime/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    paths = {}
    for name in (
        "student",
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10",
    ):
        path = tmp_path / name
        (path / "experiment_cfg").mkdir(parents=True)
        (path / "config.json").write_text("{}")
        (path / "experiment_cfg/metadata.json").write_text("{}")
        paths[name] = path
    monkeypatch.setenv("OPD_LIBERO_TEACHER_REFERENCE", str(tmp_path / "reference.json"))
    for name in CONFIG_NAMES:
        reuse = int(name[-1])
        cfg = launch_production.build_config(
            SimpleNamespace(
                python=python,
                output=tmp_path / "out",
                gpus=[0, 1, 2, 3],
                seed=0,
                config_name=name,
                updates=80 * reuse,
                save_every_updates=10 * reuse,
                rollout_steps=480,
                execution_protocol="official-mixed",
                run_purpose="formal",
                native_microbatch_size=4,
            ),
            paths,
        )
        validate_flow_refresh_cfg(cfg)
        validate_rollout_allocation_cfg(cfg)
        validate_suite_distillation_cfg(cfg)
        assert not cfg.rollout.get("seed_before_model_init", False)
        assert cfg.env.train.total_num_envs == 64
        assert cfg.actor.global_batch_size == 512
        assert cfg.actor.micro_batch_size == 4
        assert cfg.algorithm.flow_refresh_updates == reuse
        assert cfg.runner.max_steps == 80 * reuse
        assert cfg.runner.save_interval == 10 * reuse
        assert dict(cfg.env.train.task_suite_execution_lengths) == {
            "libero_spatial": 5,
            "libero_object": 5,
            "libero_goal": 5,
            "libero_10": 10,
        }
        assert set(cfg.rollout.expert_models) == set(paths) - {"student"}
