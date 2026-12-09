# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Validate the two public recipes without loading simulators or model weights."""

import json
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.config import (
    validate_flow_refresh_cfg,
    validate_rollout_allocation_cfg,
    validate_suite_distillation_cfg,
)
from toolkits.libero_gr00t import launch_production, run_offline50
from toolkits.libero_gr00t.offline50_recipe import CONFIG_NAMES
from toolkits.robotwin_mopd.author_pool import load_pool
from toolkits.robotwin_mopd.new4 import contracts
from toolkits.robotwin_mopd.new4.experiment import planned_budget
from toolkits.robotwin_mopd.new4.validate import compose_config


def test_robotwin_roster_and_training_configs(tmp_path, monkeypatch):
    """The public queue reproduces the paper's seed and component comparisons."""
    template = contracts.HERE / "machine.example.json"
    machine = json.loads(template.read_text())
    for key in ("runtime_root", "resource_root", "output_root", "pace_reference_root"):
        machine[key] = str(tmp_path / key)
    path = tmp_path / "robotwin.json"
    path.write_text(json.dumps(machine))
    machine = contracts.read_machine(path)
    monkeypatch.setenv("OPD_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("ROBOTWIN_PATH", str(tmp_path / "sim"))
    monkeypatch.setenv("ASSETS_PATH", str(tmp_path / "assets"))
    monkeypatch.setenv("EMBODIED_PATH", str(contracts.REPO / "examples/embodiment"))
    jobs = contracts.jobs()
    assert {job["seed"] for job in jobs} == {0, 1}
    assert len(jobs) == 10
    assert contracts.RECIPE["reported_round"] == 40
    assert planned_budget(jobs)["optimizer_updates"] == 1000
    for job in jobs:
        cfg = compose_config(machine, job)
        validate_flow_refresh_cfg(cfg)
        validate_rollout_allocation_cfg(cfg)
        validate_suite_distillation_cfg(cfg)
        method = contracts.RECIPE["methods"][job["method"]]
        assert cfg.env.train.total_num_envs == 32
        assert cfg.actor.global_batch_size == 256
        assert cfg.actor.seed == job["seed"]
        assert cfg.rollout.seed_before_model_init
        assert cfg.algorithm.sync_suite_query_weights == method["adaptive"]
        assert cfg.algorithm.flow_refresh_updates == method["reuse"]
        assert cfg.runner.max_steps == 50 * method["reuse"]
        assert set(cfg.rollout.expert_models) == set(contracts.TASKS)


def test_robotwin_fixed_evaluation_pools():
    """The relocated manifests retain valid hashes and frozen episode counts."""
    for name, episodes in (("formal100.json", 100), ("dev2.json", 2)):
        pool = load_pool(contracts.HERE / name, task_names=contracts.TASKS)
        assert set(pool["tasks"]) == set(contracts.TASKS)
        assert all(len(rows) == episodes for rows in pool["tasks"].values())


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
