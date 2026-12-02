"""Tests for M5 cross-terrain and multi-land-cover transfer evaluation script."""
import importlib.util
from pathlib import Path


def test_cross_terrain_transfer_evaluation_outputs_dual_metrics():
    root = Path(__file__).resolve().parents[1]
    path = root / 'scripts/validation/evaluate_terrain_transfer.py'
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    result = module.evaluate_cross_terrain_transfer()
    assert result['protocol'] == 'fixed_config_cross_terrain_transfer'
    assert set(result['terrains']) == {'terrain_a_gentle', 'terrain_b_undulating'}
    for metrics in result['terrains'].values():
        assert metrics['uniform_vs_multiclass_rd_tv'] > 0.0
        assert metrics['uniform_angle_aggregated_mae_db'] > 0.0
        assert metrics['uniform_per_cell_mae_db'] > 0.0
        assert metrics['uniform_per_cell_mae_db'] != metrics['uniform_angle_aggregated_mae_db']
    delta = result['cross_terrain_delta']
    assert abs(delta['multiclass_mean_range_shift_m']) > 0.0
