# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Shared, dependency-free contract for the Offline-Distilled-50 paper experiments."""

from __future__ import annotations

ROUNDS = 80
CURVE_EPISODES = 20
CURVE_ROUNDS = (0, 10, 20, 30, 40, 60, 80)
RHO_VALUES = (1.0,)
ADAPTIVE_INTERVAL = 5
UNIFORM_REUSE = (1, 2)
ADAPTIVE_REUSE = (1, 2, 4)


def rho_tag(rho: float) -> str:
    """Use stable filesystem/CSV labels for the fixed allocation strength."""
    if rho not in RHO_VALUES:
        raise ValueError("Paper allocation uses rho=1")
    return "1"


def config_name(
    method: str, repeats: int, interval: int | None = None, *, rho: float | None = None
) -> str:
    """Select a distinct tracked YAML without mutating shared configuration."""
    if (
        method == "uniform"
        and repeats in UNIFORM_REUSE
        and interval is None
        and rho is None
    ):
        return f"libero_mopd_uniform_offline50_r{repeats}"
    if (
        method == "adaptive"
        and repeats in ADAPTIVE_REUSE
        and rho in RHO_VALUES
        and interval in (None, ADAPTIVE_INTERVAL)
    ):
        return f"libero_mopd_adaptive_release_offline50_rho{rho_tag(rho)}_r{repeats}"
    raise ValueError("Choose uniform R1/R2 or adaptive R1/R2/R4 with rho=1")


CONFIG_NAMES = tuple(config_name("uniform", r) for r in UNIFORM_REUSE) + tuple(
    config_name("adaptive", r, rho=1.0) for r in ADAPTIVE_REUSE
)
