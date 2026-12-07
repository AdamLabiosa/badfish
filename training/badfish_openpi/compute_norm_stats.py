"""openpi's scripts/compute_norm_stats.py, with the badfish configs registered.

    python -m badfish_openpi.compute_norm_stats --config-name pi05_badfish

Writes <assets_base_dir>/<config>/<repo id>/norm_stats.json (state and the delta
actions, incl. the q01/q99 quantiles pi0.5 normalises with).
"""

from __future__ import annotations

import tyro

from badfish_openpi import _openpi_scripts, configs


def main() -> None:
    configs.register()
    tyro.cli(_openpi_scripts.load("compute_norm_stats").main)


if __name__ == "__main__":
    main()
