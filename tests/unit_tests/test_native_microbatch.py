# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Check exact sample coverage and masked loss/gradient across native buckets."""

import pytest
import torch

from rlinf.algorithms.native_microbatch import (
    native_microbatch_plan,
    select_native_microbatch,
)


def test_buckets_cover_draws_and_keep_native_lengths():
    lengths = torch.tensor([5, 8, 5, 5, 10, 8, 5, 8, 8, 5])
    plans = [
        native_microbatch_plan(lengths, 4),
        native_microbatch_plan(torch.arange(1, 11), 4),
    ]
    slots = max(map(len, plans))
    plan = native_microbatch_plan(lengths, 4, slots)
    genuine = []
    for slot in plan:
        assert len(slot.indices) == 4
        assert lengths[slot.indices].unique().numel() == 1
        genuine.extend(slot.indices[: slot.valid_rows].tolist())
    assert sorted(genuine) == list(range(10))
    assert len(plan) == slots
    assert any(slot.valid_rows == 0 for slot in plan)


@pytest.mark.parametrize("weighted", [False, True])
def test_masked_bucket_loss_and_gradient_equal_full_objective(weighted):
    from rlinf.algorithms.losses import compute_analytic_local_kl_loss

    torch.manual_seed(13)
    rows = 10
    x = torch.randn(rows, 2, 3)
    target = torch.randn_like(x)
    tau_weights = torch.linspace(0.1, 3, rows)
    coefficients = torch.linspace(0.5, 1.5, rows) if weighted else None
    w = torch.tensor(0.3, requires_grad=True)
    direct, _ = compute_analytic_local_kl_loss(
        w * x, target, tau_weights, sample_weights=coefficients
    )
    direct.backward()
    gradient = w.grad.clone()
    w.grad = None
    plan = native_microbatch_plan(torch.tensor([5, 8, 5, 5, 10, 8, 5, 8, 8, 5]), 4, 10)
    total = 0.0
    data = {"x": x, "target": target, "tau": tau_weights, "id": torch.arange(rows)}
    for slot in plan:
        batch = select_native_microbatch(data, slot)
        mask = torch.zeros(4, 2, dtype=torch.bool)
        mask[: slot.valid_rows] = True
        loss, _ = compute_analytic_local_kl_loss(
            w * batch["x"],
            batch["target"],
            batch["tau"],
            loss_mask=mask,
            sample_weights=coefficients[slot.indices] if weighted else None,
        )
        scaled = loss * slot.valid_rows / rows
        scaled.backward()
        total += scaled.detach().item()
    assert total == pytest.approx(direct.item(), rel=2e-6)
    torch.testing.assert_close(w.grad, gradient)
