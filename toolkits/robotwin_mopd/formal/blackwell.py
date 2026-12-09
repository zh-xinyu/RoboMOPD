# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Install the pinned Blackwell runtime overlays."""

import argparse
import ctypes
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

from toolkits.robotwin_mopd.formal.runtime import digest

OIDN_URL = "https://github.com/RenderKit/oidn/releases/download/v2.3.3/oidn-2.3.3.x86_64.linux.tar.gz"
OIDN_SHA = "3c385230d9e6f63527ba72f2229594dbac5051674219d72e0044b5d0b841796f"
NCCL_SHA = "dba12e429fe11268b895d0531ba96a7f679f35227d5b1ec77c5febbcd02281bd"
OIDN_FILES = {
    "libOpenImageDenoise.so.2.3.3": "9ac9dcd18318cae879efb01c14cff72c2c4275428a15e5ab6e94c8ff8a43c4dc",
    "libOpenImageDenoise_core.so.2.3.3": "eadb2437d6ac4a88e5746980495ba1091f7d14745e3000b82a9382093d22f351",
    "libOpenImageDenoise_device_cuda.so.2.3.3": "12b3ff87cfa4b6a90481b757f5a56ee69380a45e3dcaeadf8dd22cb73d4f714a",
}


def install(runtime: Path) -> None:
    """Patch an idle dedicated runtime; preserve the original venv packages."""
    runtime = runtime.resolve()
    env = runtime / "env.sh"
    if not env.is_file():
        raise ValueError("Install the dedicated runtime first")
    archive = runtime / "oidn-2.3.3.x86_64.linux.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(OIDN_URL, archive)
    if digest(archive) != OIDN_SHA:
        raise ValueError("OIDN archive hash mismatch")
    source = runtime / "vendor/oidn-2.3.3.x86_64.linux"
    if not source.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(runtime / "vendor", filter="data")
    vendor = runtime / "vendor/sapien-3.0.0b1-utf8-oidn233"
    if not vendor.exists():
        site = runtime / "venv/lib/python3.11/site-packages"
        for name in ("sapien", "sapien.libs"):
            shutil.copytree(site / name, vendor / name)
        loader = vendor / "sapien/_oidn_tricks.py"
        original = loader.read_text()
        if "2.0.1" not in original:
            raise ValueError("Unexpected original OIDN loader")
        loader.write_text(original.replace("2.0.1", "2.3.3"))
        for name in OIDN_FILES:
            shutil.copy2(source / "lib" / name, vendor / "sapien/oidn_library" / name)
        (vendor / "opd_sapien_manifest.json").write_text(
            json.dumps(
                {
                    "sapien": "3.0.0b1",
                    "oidn": "2.3.3",
                    "source_url": OIDN_URL,
                    "source_sha256": OIDN_SHA,
                    "files": OIDN_FILES,
                },
                indent=2,
            )
            + "\n"
        )
    for name, expected in OIDN_FILES.items():
        if digest(vendor / "sapien/oidn_library" / name) != expected:
            raise ValueError(f"OIDN library hash mismatch: {name}")
    nccl = runtime / "vendor/nccl-2.31.2"
    library = nccl / "nvidia/nccl/lib/libnccl.so.2"
    if not nccl.exists():
        subprocess.run(
            [
                "uv",
                "--no-config",
                "pip",
                "install",
                "--python",
                str(runtime / "venv/bin/python"),
                "--target",
                str(nccl),
                "--no-deps",
                "nvidia-nccl-cu12==2.31.2",
            ],
            check=True,
        )
    if digest(library) != NCCL_SHA:
        raise ValueError("NCCL library hash mismatch")
    overlay = runtime / "blackwell.env"
    text = (
        f"export OPD_ROBOTWIN_SAPIEN_VENDOR={shlex.quote(str(vendor))}\n"
        'export PYTHONPATH="$OPD_ROBOTWIN_SAPIEN_VENDOR:${PYTHONPATH:-}"\n'
        f"export OPD_ROBOTWIN_NCCL_LIBRARY={shlex.quote(str(library))}\n"
        'case ":${LD_PRELOAD:-}:" in\n'
        '  *":$OPD_ROBOTWIN_NCCL_LIBRARY:"*) ;;\n'
        '  *) export LD_PRELOAD="$OPD_ROBOTWIN_NCCL_LIBRARY${LD_PRELOAD:+:$LD_PRELOAD}" ;;\n'
        "esac\n"
    )
    if overlay.exists() and overlay.read_text() != text:
        raise ValueError("Existing Blackwell activation differs; refuse overwrite")
    overlay.write_text(text)
    activation = f"source {shlex.quote(str(overlay))}"
    if activation not in env.read_text():
        backup = runtime / "env.before_formal_blackwell.sh"
        if backup.exists():
            raise FileExistsError(backup)
        shutil.copy2(env, backup)
        env.write_text(env.read_text() + "\n" + activation + "\n")
    print(
        f"Installed pinned overlays. Source {env} in a new shell before validation."
    )


def main() -> None:
    """Install the pinned cu128 overlays for the RoboTwin runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install"])
    parser.add_argument("--runtime", type=Path, required=True)
    install(parser.parse_args().runtime)


if __name__ == "__main__":
    main()
