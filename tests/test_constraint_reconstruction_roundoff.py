"""Independent arithmetic examples for offline failure-packet interpretation."""
import importlib.util
from pathlib import Path

import numpy as np


def _analyze():
    path = Path(__file__).resolve().parents[1] / '.superpowers/sdd/2026-11-17-z1-safety-synthesis/load-observer/numerical_reconstruction.py'
    spec = importlib.util.spec_from_file_location('numerical_reconstruction', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.analyze_arrays


def test_grouped_cancellation_failure_is_explained_by_sequential_float32_arithmetic():
    analyze = _analyze()
    result = analyze(np.ones((1, 3, 1), np.float32),
                     np.array([[100., 1e-5, -100.]], np.float32),
                     np.array([[7, 1, 7]], np.int32), np.array([3]),
                     np.array([[7.62939453125e-6]], np.float32), np.array([[True, False, True]]))
    assert result['original_tolerance_failures'] == 1
    assert result['native_matches_sequential_float32_all']
    assert result['native_within_roundoff_bound_all']
    assert result['flagged'][0]['row_sum_abs_float64'] > 200.
    assert abs(result['flagged'][0]['reference_float64'] - 1e-5) < 1e-12


def test_a_material_missing_contribution_is_not_explained_by_roundoff():
    analyze = _analyze()
    result = analyze(np.ones((1, 3, 1), np.float32),
                     np.array([[100., 1e-5, -100.]], np.float32),
                     np.array([[7, 1, 7]], np.int32), np.array([3]),
                     np.array([[1.]], np.float32), np.array([[True, False, True]]))
    assert not result['native_matches_sequential_float32_all']
    assert not result['native_within_roundoff_bound_all']
