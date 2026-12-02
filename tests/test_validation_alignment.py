"""Tests for M4 unity alignment validation scripts (self-contained synthetic mode)."""
import importlib.util
from pathlib import Path


def _load_script(rel_path: str):
    root = Path(__file__).resolve().parents[1]
    path = root / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_maqu_plate_alignment_synthetic_passes():
    mod = _load_script('scripts/validation/validate_maqu_plate.py')
    result = mod.run_maqu_alignment(synthetic=True)
    assert result['passed'] is True
    assert abs(result['sfcw_vs_ideal_diff_db']) < 0.05
    assert abs(result['dynamic_vs_ideal_diff_db']) < 0.05


def test_apr3_mountain_alignment_synthetic_passes():
    mod = _load_script('scripts/validation/validate_apr3_mountain.py')
    result = mod.run_apr3_alignment(synthetic=True)
    assert result['passed'] is True
    assert result['extended_vs_synthetic_truth']['mae_m'] < 35.0
    assert result['extended_vs_synthetic_truth']['pearson_r'] > 0.99
