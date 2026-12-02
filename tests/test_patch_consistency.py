"""Consistency and closed-form physics regression tests.

Covers:
1. Sub-patch coherent decomposition vs whole-patch direct simulation (Claim 2.1 / report §8.1)
2. Hilly DEM + building BVH occlusion vs brute-force exact equivalence
3. Closed-form 1/R^4 two-way power decay at Maqu calibration distances (27.7 m -> 36.3 m)
4. Doppler closing-velocity sign consistency across pulsed LFM and FMCW
"""
import numpy as np
import pytest

from radar_platform.parametric_scattering import ulaby_original_l_hh_law
from radar_platform.unified.engine import simulate_frame
from radar_platform.unified.schema import Simulation


def _dem_request(north, east, elev, *, occlusion=False, accelerator='brute_force', buildings=None):
    objects = buildings or []
    return Simulation.model_validate(
        {
            'waveform': {
                'kind': 'pulsed_lfm',
                'carrier_hz': 1.0e9,
                'bandwidth_hz': 5e6,
                'sample_rate_hz': 10e6,
                'pulse_width_s': 2e-6,
                'slot_period_s': 80e-6,
                'adc_start_s': 5e-6,
                'samples': 128,
                'loops': 16,
            },
            'platform': {
                'position_ned_m': [0.0, 0.0, -1000.0],
                'velocity_ned_mps': [120.0, 0.0, 200.0],
                'boresight_ned': [0.2, 0.0, 0.98],
                'right_hint_ned': [0.0, 1.0, 0.0],
                'beam_half_angle_deg': 35.0,
                'beam_model': 'gaussian',
            },
            'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
            'scene': {
                'seed': 11,
                'amplitude_reference_range_m': 1000.0,
                'objects': objects,
                'terrain': {
                    'kind': 'dem',
                    'north_m': north.tolist(),
                    'east_m': east.tolist(),
                    'elevation_up_m': elev.tolist(),
                    'relative_reflectivity': 1.0,
                    'scattering': 'coherent',
                    'coherent_reference_spacing_m': 50.0,
                    'land_scattering': {
                        'polarization': 'hh',
                        'land_cover': 'terrain',
                        'parametric_laws': [ulaby_original_l_hh_law().model_dump(mode='json')],
                    },
                },
            },
            'visibility': {
                'occlusion_enabled': occlusion,
                'accelerator': accelerator,
            },
            'processing': {'range_limits_m': [850.0, 1300.0], 'azimuth_deg': [0.0], 'elevation_deg': [0.0]},
        }
    )


def test_quadrant_subpatch_sum_matches_whole_nonplanar_terrain():
    north = np.linspace(100.0, 200.0, 5)
    east = np.linspace(-50.0, 50.0, 5)
    nn, ee = np.meshgrid(north, east)
    elev = 0.08 * (nn - 150.0) - 0.05 * ee + 4.0 * np.sin((nn - 100.0) / 30.0)

    whole_adc = simulate_frame(_dem_request(north, east, elev)).adc.astype(np.complex128)
    quadrants = [
        (slice(0, 3), slice(0, 3)),
        (slice(0, 3), slice(2, 5)),
        (slice(2, 5), slice(0, 3)),
        (slice(2, 5), slice(2, 5)),
    ]
    summed = np.zeros_like(whole_adc)
    for es, ns in quadrants:
        sub_req = _dem_request(north[ns], east[es], elev[es, ns])
        summed += simulate_frame(sub_req).adc.astype(np.complex128)

    rel_err = float(np.linalg.norm(summed - whole_adc) / np.linalg.norm(whole_adc))
    assert rel_err < 1e-5, f'sub-patch coherent sum mismatch: rel_err={rel_err:.2e}'


def test_building_occlusion_bvh_matches_brute_force_on_dem():
    north = np.linspace(100.0, 220.0, 5)
    east = np.linspace(-60.0, 60.0, 5)
    nn, ee = np.meshgrid(north, east)
    elev = 12.0 * np.exp(-((nn - 160.0) ** 2 + ee ** 2) / (40.0 ** 2))
    building = {
        'kind': 'box',
        'id': 'bldg_1',
        'position_ned_m': [150.0, 0.0, -25.0],
        'size_m': [30.0, 30.0, 50.0],
        'divisions': 2,
        'relative_reflectivity': 0.5,
        'scattering': 'coherent',
    }
    bf = simulate_frame(_dem_request(north, east, elev, occlusion=True, accelerator='brute_force', buildings=[building]))
    bvh = simulate_frame(_dem_request(north, east, elev, occlusion=True, accelerator='bvh', buildings=[building]))
    assert bf.metadata['visibility']['occluded_scatterer_channel_slots'] > 0
    np.testing.assert_allclose(bvh.adc, bf.adc, rtol=1e-6, atol=1e-7)


def test_closed_form_two_way_r4_power_decay_at_maqu_distances():
    def _peak_power_at(range_m: float) -> float:
        req = Simulation.model_validate(
            {
                'waveform': {
                    'kind': 'pulsed_lfm',
                    'carrier_hz': 1.625e9,
                    'bandwidth_hz': 50e6,
                    'sample_rate_hz': 100e6,
                    'pulse_width_s': 0.4e-6,
                    'slot_period_s': 5e-6,
                    'adc_start_s': 0.0,
                    'samples': 256,
                    'loops': 8,
                },
                'platform': {
                    'position_ned_m': [0.0, 0.0, 0.0],
                    'velocity_ned_mps': [0.0, 0.0, 0.0],
                    'boresight_ned': [1.0, 0.0, 0.0],
                    'right_hint_ned': [0.0, 1.0, 0.0],
                    'beam_half_angle_deg': 20.0,
                },
                'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
                'scene': {
                    'seed': 1,
                    'amplitude_reference_range_m': 27.7,
                    'objects': [{'kind': 'point', 'id': 'plate', 'position_ned_m': [range_m, 0.0, 0.0], 'amplitude': 1.0}],
                },
                'processing': {
                    'range_limits_m': [10.0, 60.0],
                    'range_window': 'rectangular',
                    'doppler_window': 'rectangular',
                    'azimuth_deg': [0.0],
                    'elevation_deg': [0.0],
                },
            }
        )
        frame = simulate_frame(req)
        return float(frame.products.rd_power.sum())

    p_near = _peak_power_at(27.7)
    p_far = _peak_power_at(36.3)
    measured_drop_db = 10.0 * np.log10(p_far / p_near)
    expected_drop_db = -40.0 * np.log10(36.3 / 27.7)
    assert measured_drop_db == pytest.approx(expected_drop_db, abs=0.05)


@pytest.mark.parametrize('kind', ['pulsed_lfm', 'fmcw'])
def test_positive_closing_velocity_maps_to_positive_doppler_bin(kind):
    waveform = (
        {
            'kind': 'pulsed_lfm',
            'carrier_hz': 10e9,
            'bandwidth_hz': 20e6,
            'sample_rate_hz': 40e6,
            'pulse_width_s': 2e-6,
            'slot_period_s': 200e-6,
            'adc_start_s': 0.0,
            'samples': 256,
            'loops': 32,
        }
        if kind == 'pulsed_lfm'
        else {
            'kind': 'fmcw',
            'start_hz': 9.99e9,
            'slope_hz_s': 2e11,
            'ramp_s': 100e-6,
            'slot_period_s': 200e-6,
            'adc_start_s': 10e-6,
            'sample_rate_hz': 4e6,
            'samples': 256,
            'loops': 32,
        }
    )
    req = Simulation.model_validate(
        {
            'waveform': waveform,
            'platform': {
                'position_ned_m': [0.0, 0.0, 0.0],
                'velocity_ned_mps': [15.0, 0.0, 0.0],
                'boresight_ned': [1.0, 0.0, 0.0],
                'right_hint_ned': [0.0, 1.0, 0.0],
                'beam_half_angle_deg': 20.0,
            },
            'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
            'scene': {
                'seed': 1,
                'amplitude_reference_range_m': 100.0,
                'objects': [{'kind': 'point', 'id': 'pt', 'position_ned_m': [100.0, 0.0, 0.0], 'amplitude': 1.0}],
            },
            'processing': {'range_limits_m': [50.0, 200.0], 'azimuth_deg': [0.0], 'elevation_deg': [0.0]},
        }
    )
    frame = simulate_frame(req)
    _, peak_d = np.unravel_index(np.argmax(frame.products.rd_power), frame.products.rd_power.shape)
    assert frame.products.velocity_mps[peak_d] == pytest.approx(15.0, abs=2.5)
