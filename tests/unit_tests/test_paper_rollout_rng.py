# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Check rollout RNG timing without launching Ray or loading a VLA."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("before_model_init", [True, False], ids=["robotwin", "libero"])
def test_paper_seeds_once_at_original_stage(before_model_init):
    """Model initialization can draw RNG values between the two worker hooks."""
    path = REPO / "rlinf/workers/rollout/hf/huggingface_worker.py"
    worker = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "MultiStepRolloutWorker"
    )
    methods = {
        node.name: node for node in worker.body if isinstance(node, ast.FunctionDef)
    }
    stream = torch.Generator()
    reference = torch.Generator().manual_seed(125)
    seed_calls = []

    def seed_everything(seed):
        seed_calls.append(seed)
        stream.manual_seed(seed)
        return seed

    env = {"seed_everything": seed_everything}
    method = methods["_seed_rollout_rng"]
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), env)
    rollout = {"seed": 123}
    if before_model_init:
        rollout["seed_before_model_init"] = True
    instance = SimpleNamespace(
        cfg=SimpleNamespace(rollout=rollout),
        _rank=2,
        log_info=lambda _: None,
        rollout_rng_seed=None,
    )
    for entry, stage in (("__init__", True), ("init_worker", False)):
        calls = [
            node
            for node in ast.walk(methods[entry])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == method.name
        ]
        assert len(calls) == 1
        assert calls[0].keywords[0].arg == "before_model_init"
        assert ast.literal_eval(calls[0].keywords[0].value) is stage
        env[method.name](instance, before_model_init=stage)
        if stage:
            torch.rand(5, generator=stream)
            if before_model_init:
                torch.rand(5, generator=reference)
    assert seed_calls == [125]
    assert instance.rollout_rng_seed == 125
    torch.testing.assert_close(
        torch.rand(8, generator=stream), torch.rand(8, generator=reference)
    )
