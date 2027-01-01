#!/usr/bin/env python3
"""Standalone verification showcase for `exact-numerics` (`import exact_numerics as en`).

Runs cleanly under `python -I -P -B -O` using `numpy` + `verification-kernel` ONLY (`0` torch, `0` sympy, `0` lightgbm).
"""
from __future__ import annotations

import json
import exact_numerics as en
from exact_numerics.cli import run_self_check


def main() -> int:
    rep = run_self_check()
    if rep["status"] != "PASS":
        raise RuntimeError(f"exact-numerics self-check failed: {rep}")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
