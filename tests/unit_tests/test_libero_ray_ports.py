# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Service-port allocation must survive concurrent private Ray startups."""

import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from toolkits.libero_gr00t import launch_production as production


def test_concurrent_launchers_do_not_share_or_use_ephemeral_ports(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(production.tempfile, "gettempdir", lambda: str(tmp_path))
    with ThreadPoolExecutor(max_workers=8) as pool:
        selections = list(pool.map(lambda _: production.choose_ports(), range(16)))
    ports = [port for selection in selections for port in selection.values()]
    assert len(ports) == len(set(ports)) == 16 * len(production.PORT_NAMES)
    lower, upper = map(
        int, Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()
    )
    assert all(not lower <= port <= upper for port in ports)


def test_occupied_wildcard_port_is_not_selected(tmp_path, monkeypatch):
    monkeypatch.setattr(production.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(
        production.random.SystemRandom, "shuffle", lambda _, values: values.sort()
    )
    with socket.socket() as occupied:
        # Ask the selector for a currently bindable non-ephemeral port first.
        port = min(production.choose_ports().values())
        occupied.bind(("0.0.0.0", port))
        # Reset the lease list so that only the actual socket prevents reuse.
        (tmp_path / f"opd-ray-ports-{os.getuid()}" / "leases.json").write_text("[]")
        assert port not in production.choose_ports().values()


def test_dead_process_leases_are_reclaimed(tmp_path, monkeypatch):
    monkeypatch.setattr(production.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(
        production.random.SystemRandom, "shuffle", lambda _, values: values.sort()
    )
    first = production.choose_ports()
    path = tmp_path / f"opd-ray-ports-{os.getuid()}" / "leases.json"
    leases = json.loads(path.read_text())
    leases[0]["start_time"] = "previous-process-start-time"
    path.write_text(json.dumps(leases))
    assert production.choose_ports() == first
