"""Load one of openpi's scripts/*.py (not part of the installed package) as a module."""

from __future__ import annotations

import importlib
import os
import pathlib
import sys
import types


def load(name: str) -> types.ModuleType:
    # The training image keeps openpi's checkout (with scripts/) at /opt/openpi.
    root = pathlib.Path(os.environ.get("OPENPI_DIR", "/opt/openpi"))
    scripts = root / "scripts"
    if not (scripts / f"{name}.py").is_file():
        raise SystemExit(f"{scripts / name}.py not found; set OPENPI_DIR to an openpi checkout")
    # Import it by its real name from a sys.path entry, not from a file spec under a made-up
    # name: openpi's DataLoader starts workers with "spawn", and each worker must re-import the
    # module that defines classes it unpickles (e.g. compute_norm_stats.RemoveStrings). Spawned
    # processes inherit sys.path, so this name resolves there too. Appended, so it can't shadow
    # an installed package.
    if str(scripts) not in sys.path:
        sys.path.append(str(scripts))
    return importlib.import_module(name)
