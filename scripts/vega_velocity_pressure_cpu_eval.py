#!/usr/bin/env python3
"""Validate, display, or execute one root-admitted CPU evaluation release."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


PACKAGE = (Path(__file__).resolve().parents[1] / ".superpowers" / "sdd"
           / "2026-10-16-z1-curriculum-campaign" / "cpu-eval-package-001")
MODULE = PACKAGE / "cpu_eval.py"
spec = importlib.util.spec_from_file_location("z1_velocity_pressure_cpu_eval", MODULE)
if spec is None or spec.loader is None:
    raise RuntimeError("CPU evaluation contract module is unavailable")
cpu_eval = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cpu_eval
spec.loader.exec_module(cpu_eval)


if __name__ == "__main__":
    raise SystemExit(cpu_eval.main())
