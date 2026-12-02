import numpy as np
import pytest
from pydantic import ValidationError

from radar_platform.parametric_scattering import (
    ParametricBackscatterSet,
    ParametricLandLaw,
    maqu_grassland_l_hh_law,
    uavsar_rosamond_l_hh_laws,
    ulaby_original_l_hh_law,
)
from radar_platform.unified.antenna import two_way_voltage_gain
from radar_platform.unified.engine import simulate_frame
from radar_platform.unified.schema import Simulation


def test_gaussian_beam_matches_legacy_echo_power_formula():
    half_angle_deg = 25.0
    angles_deg = np.array([0.0, 5.0, 12.5, 24.9, 25.0, 26.0])
    cos_angles = np.cos(np.deg2rad(angles_deg))
    voltage = two_way_voltage_gain(cos_angles, half_angle_deg, model='gaussian')
    half_rad = np.deg2rad(half_angle_deg)
    expected_power = np.where(
        angles_deg <= half_angle_deg,
        np.exp(-(np.deg2rad(angles_deg) ** 2) / (half_rad / 2.0) ** 2),
        0.0,
    )
    np.testing.assert_allclose(voltage ** 2, expected_power, rtol=1e-13, atol=1e-14)
    assert voltage[0] == pytest.approx(1.0)
    assert voltage[-1] == 0.0


def test_ulaby_parametric_law_matches_legacy_echo_line95():
    law = ulaby_original_l_hh_law()
    angles_deg = np.array([0.0, 10.0, 40.0, 60.0])
    theta = np.deg2rad(angles_deg)
    expected = -85.984 + 99.0 * np.exp(-0.628 * theta) + 8.189 * np.cos(3.414 * theta - 3.142)
    np.testing.assert_allclose(law.evaluate_db(angles_deg), expected, atol=1e-12)
    assert law.evaluate_db(40.0) == pytest.approx(-16.178, abs=0.05)


def test_background_specular_peak_dual_component_and_bounds():
    single = ParametricLandLaw(
        land_cover='grassland',
        polarization='hh',
        family='background_specular_peak',
        frequency_min_hz=0.9e9,
        frequency_max_hz=1.8e9,
        incidence_min_deg=0.0,
        incidence_max_deg=60.0,
        background_linear=0.05,
        peak_linear=1.0,
        mss=0.002,
        evidence='analytic',
        source='Near-nadir sensitivity baseline',
    )
    dual = single.model_copy(update={'peak_linear': 0.5, 'secondary_peak_linear': 0.75, 'secondary_mss': 0.0005})
    assert dual.evaluate_db(0.0) > single.evaluate_db(0.0)
    model = ParametricBackscatterSet([single])
    with pytest.raises(ValueError, match='incidence extrapolation'):
        model.predict_db(1.0e9, 75.0, 'hh', 'grassland')
    with pytest.raises(ValueError, match='frequency extrapolation'):
        model.predict_db(5.0e9, 10.0, 'hh', 'grassland')


def test_uavsar_multi_class_mixed_terrain_simulation_and_nadir_rejection():
    laws = [law.model_dump(mode='json') for law in uavsar_rosamond_l_hh_laws('dry')]
    base = {
        'waveform': {
            'kind': 'pulsed_lfm',
            'carrier_hz': 1.258e9,
            'bandwidth_hz': 10e6,
            'sample_rate_hz': 20e6,
            'pulse_width_s': 2e-6,
            'slot_period_s': 100e-6,
            'adc_start_s': 0.0,
            'samples': 128,
            'loops': 8,
        },
        'platform': {
            'position_ned_m': [0.0, 0.0, -50.0],
            'velocity_ned_mps': [10.0, 0.0, 0.0],
            'boresight_ned': [1.0, 0.0, 1.0],
            'right_hint_ned': [0.0, 1.0, 0.0],
            'beam_half_angle_deg': 15.0,
            'beam_model': 'gaussian',
        },
        'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
        'scene': {
            'seed': 7,
            'amplitude_reference_range_m': 50.0,
            'terrain': {
                'kind': 'flat',
                'north_bounds_m': [40.0, 60.0],
                'east_bounds_m': [-10.0, 10.0],
                'spacing_m': 10.0,
                'relative_reflectivity': 1.0,
                'land_scattering': {
                    'polarization': 'hh',
                    'land_cover': 'grassland',
                    'parametric_laws': laws,
                },
                'land_cover_map': [
                    ['grassland', 'built_up'],
                    ['bare_sparse', 'shrubland'],
                ],
            },
        },
        'processing': {'range_limits_m': [30.0, 120.0], 'azimuth_deg': [0.0], 'elevation_deg': [0.0]},
    }
    req = Simulation.model_validate(base)
    frame = simulate_frame(req)
    assert frame.metadata['beam_response']['model'] == 'gaussian'
    assert frame.metadata['scene']['objects'][0]['scattering_model'] == 'parametric_sigma0_diffuse'
    assert set(frame.metadata['scene']['objects'][0]['land_cover_counts']) == {
        'grassland',
        'built_up',
        'bare_sparse',
        'shrubland',
    }
    assert np.any(np.abs(frame.adc) > 0)

    # Near-nadir (< 27 deg) must be rejected at runtime, never silently extrapolated
    nadir = Simulation.model_validate(
        {
            **base,
            'platform': {**base['platform'], 'boresight_ned': [0.0, 0.0, 1.0]},
            'scene': {
                **base['scene'],
                'terrain': {
                    **base['scene']['terrain'],
                    'north_bounds_m': [-5.0, 5.0],
                    'east_bounds_m': [-5.0, 5.0],
                    'spacing_m': 5.0,
                    'land_cover_map': [['grassland', 'grassland'], ['grassland', 'grassland']],
                },
            },
        }
    )
    with pytest.raises(ValueError, match='outside measured coefficient coverage'):
        simulate_frame(nadir)


def test_maqu_preset_and_invalid_combinations_rejected():
    maqu = maqu_grassland_l_hh_law('cosine_power')
    assert maqu.evaluate_db(55.0) == pytest.approx(
        -2.5075013233493615 + 9.36443721000561 * 10.0 * np.log10(np.cos(np.deg2rad(55.0)))
    )
    with pytest.raises(ValidationError):
        ParametricLandLaw(
            land_cover='grassland',
            polarization='hh',
            family='cosine_power',
            frequency_min_hz=1.5e9,
            frequency_max_hz=1.75e9,
            incidence_min_deg=35.0,
            incidence_max_deg=70.0,
            evidence='assumed',
            source='missing intercept and exponent',
        )
