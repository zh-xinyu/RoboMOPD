# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Relocatable runtime configuration for the RoboTwin paper recipe."""

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path: Path) -> str:
    """Hash large weights without materializing them in RAM."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_machine(path: Path) -> dict:
    """Require explicit machine-local paths and an isolated output directory."""
    cfg = json.loads(path.read_text())
    for key in ("runtime_root", "resource_root", "output_root", "pace_reference_root"):
        value = Path(cfg[key]).expanduser()
        if not value.is_absolute() or "absolute/path" in str(value):
            raise ValueError(f"Fill an absolute {key} in {path}")
        cfg[key] = str(value.resolve())
    if cfg["wandb_mode"] not in ("disabled", "offline", "online"):
        raise ValueError("Invalid wandb_mode")
    return cfg


def environment(machine: dict) -> dict:
    """Activate runtime without inheriting its recorded repository location."""
    runtime = Path(machine["runtime_root"])
    result = subprocess.check_output(
        [
            "bash",
            "-c",
            'set -e; source "$1"; env -0',
            "activate",
            str(runtime / "env.sh"),
        ]
    )
    env = dict(
        item.split("=", 1) for item in result.decode().split("\0") if "=" in item
    )
    env.update(
        REPO_PATH=str(REPO),
        EMBODIED_PATH=str(REPO / "examples/embodiment"),
        PYTHONPATH=str(REPO) + ":" + env.get("PYTHONPATH", ""),
        ROBOTWIN_RUNTIME_ROOT=str(runtime),
        PACE_REFERENCE_ROOT=machine["pace_reference_root"],
        OPENPI_DATA_HOME=str(Path(machine["output_root"]) / "prepared/openpi-data"),
        WANDB_MODE=machine["wandb_mode"],
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        USE_TF="0",
        JAX_PLATFORMS="cpu",
    )
    if machine.get("vulkan_icd"):
        env["VK_ICD_FILENAMES"] = machine["vulkan_icd"]
        env["VK_DRIVER_FILES"] = machine["vulkan_icd"]
    if machine.get("wandb_entity"):
        env["WANDB_ENTITY"] = machine["wandb_entity"]
    else:
        env.pop("WANDB_ENTITY", None)
    return env
