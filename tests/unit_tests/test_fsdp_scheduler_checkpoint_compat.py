# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Load real DCP state without relaxing numerical checkpoint completeness."""

import pytest
import torch
from torch.distributed import checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.state_dict import StateDictOptions

from rlinf.hybrid_engines.fsdp.strategy import checkpoint as checkpoint_module
from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint
from rlinf.hybrid_engines.fsdp.utils import FSDPVersion


def make_state(monkeypatch):
    monkeypatch.setattr(checkpoint_module, "get_rng_state", lambda: {})
    monkeypatch.setattr(checkpoint_module, "set_rng_state", lambda state: None)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    state = Checkpoint(
        model, optimizer, scheduler, StateDictOptions(cpu_offload=True), FSDPVersion.FSDP
    )
    return model, optimizer, scheduler, state


def step(model, optimizer, scheduler):
    optimizer.zero_grad()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()


def test_missing_verbose_loads_model_optimizer_and_scheduler(tmp_path, monkeypatch):
    source = make_state(monkeypatch)
    for _ in range(3):
        step(*source[:3])
    saved = source[3].state_dict()
    saved["lr_schedulers"][0].pop("verbose", None)
    dcp.save({"fsdp_checkpoint": saved}, checkpoint_id=tmp_path)
    target = make_state(monkeypatch)
    target[2].verbose = "deprecated"
    reader = dcp.FileSystemReader(tmp_path)
    target[3].prepare_dcp_load(reader.read_metadata())
    assert "verbose" not in target[3].state_dict()["lr_schedulers"][0]
    dcp.load({"fsdp_checkpoint": target[3]}, storage_reader=reader)
    assert target[2].last_epoch == source[2].last_epoch == 3
    assert target[2].get_last_lr() == source[2].get_last_lr()
    # One further update checks restored Adam moments and scheduler continuity.
    step(*source[:3])
    step(*target[:3])
    for expected, actual in zip(source[0].parameters(), target[0].parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fault", ["weight", "last_epoch"])
def test_missing_numerical_state_still_fails(tmp_path, monkeypatch, fault):
    source = make_state(monkeypatch)
    step(*source[:3])
    saved = source[3].state_dict()
    if fault == "weight":
        del saved["model"]["weight"]
    else:
        del saved["lr_schedulers"][0]["last_epoch"]
    dcp.save({"fsdp_checkpoint": saved}, checkpoint_id=tmp_path)
    target = make_state(monkeypatch)
    reader = dcp.FileSystemReader(tmp_path)
    target[3].prepare_dcp_load(reader.read_metadata())
    with pytest.raises(CheckpointException, match="Missing key"):
        dcp.load({"fsdp_checkpoint": target[3]}, storage_reader=reader)
