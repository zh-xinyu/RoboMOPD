# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Read local paths and bind the published LIBERO teacher calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REQUIRED = {"python", "models", "spatial_teacher", "student", "results", "csv_dir"}
OPTIONAL = {
    "gpus",
    "cpus",
    "microbatch_size",
    "wandb_mode",
    "timeout_seconds",
    "actor_cache_retention_gib",
    "actor_cache_preallocate_gib",
    "teacher_reference_bundle",
}


def machine_config(path: Path) -> dict:
    """Read a path-only/resource configuration without importing ML packages."""
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Machine JSON must be an object")
    if REQUIRED - config.keys() or config.keys() - REQUIRED - OPTIONAL:
        raise ValueError(
            f"Missing machine keys: {sorted(REQUIRED - config.keys())}; "
            f"unknown keys: {sorted(config.keys() - REQUIRED - OPTIONAL)}"
        )
    for key in REQUIRED:
        if not isinstance(config[key], str) or not Path(config[key]).is_absolute():
            raise ValueError(f"Machine {key} must be an absolute path")
    config = {
        "gpus": [0, 1, 2, 3],
        "cpus": 32,
        "microbatch_size": 4,
        "wandb_mode": "offline",
        "timeout_seconds": 604800,
        "actor_cache_retention_gib": 20,
        "actor_cache_preallocate_gib": 12,
        **config,
    }
    bundle = config.get("teacher_reference_bundle")
    if bundle is not None and (
        not isinstance(bundle, str) or not Path(bundle).is_absolute()
    ):
        raise ValueError("teacher_reference_bundle must be null or an absolute path")
    gpus = config["gpus"]
    if (
        not isinstance(gpus, list)
        or len(gpus) != 4
        or any(type(g) is not int or g < 0 for g in gpus)
        or len(set(gpus)) != 4
    ):
        raise ValueError("gpus must be four distinct nonnegative visible GPU IDs")
    for key in ("cpus", "timeout_seconds"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["microbatch_size"]) is not int or config["microbatch_size"] not in (
        2,
        4,
        8,
    ):
        raise ValueError("microbatch_size must be 2, 4 or 8")
    if config["wandb_mode"] not in ("offline", "online", "disabled"):
        raise ValueError("wandb_mode must be offline, online or disabled")
    for key in ("actor_cache_retention_gib", "actor_cache_preallocate_gib"):
        if type(config[key]) not in (int, float) or not 0 <= config[key] < 1000:
            raise ValueError(f"{key} must be a finite nonnegative GiB amount")
    if config["actor_cache_preallocate_gib"] > config["actor_cache_retention_gib"]:
        raise ValueError("Cache preallocation must not exceed retention")
    return config


def prepare_adaptive_reference(args: argparse.Namespace, config: dict) -> Path:
    """Verify and relocate the published calibration before a training launch."""
    configured = config.get("teacher_reference_bundle")
    bundle = (
        Path(configured)
        if configured
        else REPO / "toolkits/libero_gr00t/configs/teacher_reference_release.json"
    )
    if not bundle.is_file():
        raise FileNotFoundError(
            f"Adaptive calibration bundle has not been published: {bundle}. "
            "Set teacher_reference_bundle to the local copy."
        )
    fingerprint = hashlib.sha256(
        bundle.read_bytes() + args.machine.read_bytes() + os.fsencode(config["student"])
    ).hexdigest()[:20]
    output = (
        Path(config["results"]) / "teacher_reference_cache" / (fingerprint + ".json")
    )
    command = [
        config["python"],
        "-m",
        "toolkits.libero_gr00t.reference_bundle",
        "bind",
        "--bundle",
        str(bundle),
        "--machine",
        str(args.machine.absolute()),
        "--student",
        config["student"],
        "--r",
        str(args.r),
        "--output",
        str(output),
    ]
    print(shlex.join(command), flush=True)
    subprocess.run(command, env=dict(os.environ), cwd=REPO, check=True)
    return output


def check_csv_directory(path: Path) -> None:
    """Check the writable results destination before any GPU job starts."""
    if not path.is_dir():
        raise FileNotFoundError(f"Create the configured CSV directory first: {path}")
    with tempfile.NamedTemporaryFile(prefix=".libero-csv-check-", dir=path) as stream:
        stream.write(b"write-check\n")
        stream.flush()
        os.fsync(stream.fileno())
