import numpy as np
import pytest
from pydantic import ValidationError

from radar_platform.parametric_scattering import ulaby_original_l_hh_law
from radar_platform.unified.diagnostics import (
    grid_shift_sensitivity_report,
    monte_carlo_speckle_report,
    power_weighted_mean_range,
    theoretical_incoherent_rd_power,
    total_variation_distance,
)
from radar_platform.unified.scene import compile_scene
from radar_platform.unified.schema import Simulation


def _base_request(scattering='diffuse', spacing_m=20.0, coherent_ref=None):
    terrain = {
        'kind': 'flat',
        'north_bounds_m': [-20.0, 20.0],
        'east_bounds_m': [-20.0, 20.0],
        'spacing_m': spacing_m,
        'relative_reflectivity': 1.0,
        'scattering': scattering,
    }
    if coherent_ref is not None:
        terrain['coherent_reference_spacing_m'] = coherent_ref
        terrain['land_scattering'] = {
            'polarization': 'hh',
            'land_cover': 'terrain',
            'parametric_laws': [ulaby_original_l_hh_law().model_dump(mode='json')],
        }
    return Simulation.model_validate(
        {
            'waveform': {
                'kind': 'pulsed_lfm',
                'carrier_hz': 1.0e9,
                'bandwidth_hz': 5e6,
                'sample_rate_hz': 10e6,
                'pulse_width_s': 2e-6,
                'slot_period_s': 100e-6,
                'adc_start_s': 5e-6,
                'samples': 128,
                'loops': 16,
            },
            'platform': {
                'position_ned_m': [0.0, 0.0, -1000.0],
                'velocity_ned_mps': [100.0, 0.0, 0.0],
                'boresight_ned': [0.0, 0.0, 1.0],
                'right_hint_ned': [0.0, 1.0, 0.0],
                'beam_half_angle_deg': 20.0,
                'beam_model': 'gaussian',
            },
            'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
            'scene': {'seed': 42, 'amplitude_reference_range_m': 1000.0, 'terrain': terrain},
            'processing': {'range_limits_m': [900.0, 1200.0], 'azimuth_deg': [0.0], 'elevation_deg': [0.0]},
        }
    )


def test_coherent_reference_spacing_preserves_total_amplitude_under_refinement():
    coarse = compile_scene(_base_request(scattering='coherent', spacing_m=20.0, coherent_ref=50.0).scene)
    fine = compile_scene(_base_request(scattering='coherent', spacing_m=10.0, coherent_ref=50.0).scene)
    # Total horizontal area is 40x40 = 1600 m^2, flat sec(slope)=1 -> sum(amp) = 1600 / 50 = 32.0
    assert float(coarse.amplitudes.sum()) == pytest.approx(1600.0 / 50.0, rel=1e-12)
    assert float(fine.amplitudes.sum()) == pytest.approx(1600.0 / 50.0, rel=1e-12)
    assert coarse.objects[0]['coherent_reference_spacing_m'] == pytest.approx(50.0)


def test_coherent_reference_spacing_rejected_for_diffuse_terrain():
    with pytest.raises(ValidationError, match='coherent_reference_spacing_m requires coherent'):
        _base_request(scattering='diffuse', spacing_m=20.0, coherent_ref=50.0)


def test_monte_carlo_ensemble_converges_to_theoretical_incoherent_rd():
    req = _base_request(scattering='diffuse', spacing_m=20.0)
    theo_rd, range_m = theoretical_incoherent_rd_power(req)
    assert theo_rd.sum() > 0
    assert 980.0 < power_weighted_mean_range(theo_rd, range_m) < 1030.0
    report = monte_carlo_speckle_report(req, seeds=list(range(48)), include_theoretical=True)
    assert report['num_realizations'] == 48
    assert report['ensemble_vs_theoretical_tv'] < 0.12
    assert report['mean_range_p95_minus_p05_m'] >= 0.0
    assert total_variation_distance(theo_rd, theo_rd) == pytest.approx(0.0)


def test_grid_shift_sensitivity_report_outputs_finite_metrics():
    req = _base_request(scattering='coherent', spacing_m=20.0, coherent_ref=50.0)
    report = grid_shift_sensitivity_report(req, [(0.0, 0.0), (5.0, 0.0), (0.0, 5.0), (5.0, 5.0)])
    assert len(report['total_power_db']) == 4
    assert np.isfinite(report['max_total_power_span_db'])
    assert 0.0 <= report['max_rd_tv'] <= 1.0
    assert report['max_mean_range_span_m'] >= 0.0
