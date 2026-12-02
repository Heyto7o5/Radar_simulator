"""Regression tests for false zero-Doppler peak elimination on non-planar DEM patches.

Directly guards the numerical finding in advisor Claim 2.3 (zero-Doppler attribution):
nearest-bin range quantization in legacy echo.py caused 3/4 local 50x50 m non-planar
patches to collapse onto the zero-Doppler bin, whereas continuous/fractional delay
recovers the geometric closing-velocity Doppler bin on 4/4 patches.
"""
import numpy as np
import pytest

from radar_platform.parametric_scattering import ulaby_original_l_hh_law
from radar_platform.unified.engine import simulate_frame
from radar_platform.unified.schema import Simulation


def _nonplanar_patch_dem(n0: float, e0: float, slope_n: float, slope_e: float, curv: float):
    north = np.linspace(n0 - 25.0, n0 + 25.0, 6)
    east = np.linspace(e0 - 25.0, e0 + 25.0, 6)
    nn, ee = np.meshgrid(north, east)  # [east, north]
    elev = slope_n * (nn - n0) + slope_e * (ee - e0) + curv * ((nn - n0) ** 2 - (ee - e0) ** 2)
    return north.tolist(), east.tolist(), elev.tolist()


@pytest.mark.parametrize(
    'patch_id,n0,e0,slope_n,slope_e,curv',
    [
        ('us_p0_nadir_like', 200.0, 0.0, 0.04, -0.02, 1.5e-3),
        ('us_p1_off_nadir', 500.0, 150.0, -0.05, 0.03, -1.2e-3),
        ('fr_p0_sloped', 300.0, -120.0, 0.08, 0.04, 2.0e-3),
        ('fr_p1_steep', 650.0, 220.0, -0.09, -0.05, -1.8e-3),
    ],
)
def test_continuous_delay_eliminates_false_zero_doppler_peak(patch_id, n0, e0, slope_n, slope_e, curv):
    north, east, elev = _nonplanar_patch_dem(n0, e0, slope_n, slope_e, curv)
    pitch_rad = np.deg2rad(82.0)
    speed = 1400.0
    vel_ned = (float(speed * np.cos(pitch_rad)), 0.0, float(speed * np.sin(pitch_rad)))
    pos_ned = (0.0, 0.0, -1600.0)
    boresight = (float(np.cos(pitch_rad)), 0.0, float(np.sin(pitch_rad)))

    req = Simulation.model_validate(
        {
            'name': f'zero_doppler_regression_{patch_id}',
            'waveform': {
                'kind': 'pulsed_lfm',
                'carrier_hz': 1.0e9,
                'bandwidth_hz': 2.5e6,
                'sample_rate_hz': 6.25e6,
                'pulse_width_s': 4.0e-6,
                'slot_period_s': 40.0e-6,
                'adc_start_s': 0.0,
                'samples': 250,
                'loops': 101,
            },
            'platform': {
                'position_ned_m': pos_ned,
                'velocity_ned_mps': vel_ned,
                'boresight_ned': boresight,
                'right_hint_ned': (0.0, 1.0, 0.0),
                'beam_half_angle_deg': 45.0,
                'beam_model': 'gaussian',
            },
            'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
            'scene': {
                'seed': 42,
                'amplitude_reference_range_m': 1600.0,
                'terrain': {
                    'kind': 'dem',
                    'north_m': north,
                    'east_m': east,
                    'elevation_up_m': elev,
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
            'processing': {
                'range_limits_m': [1200.0, 2600.0],
                'range_window': 'rectangular',
                'doppler_window': 'hann',
                'azimuth_deg': [0.0],
                'elevation_deg': [0.0],
            },
        }
    )

    frame = simulate_frame(req)
    rd = frame.products.rd_power.astype(np.float64)
    vel_axis = frame.products.velocity_mps
    zero_idx = int(np.argmin(np.abs(vel_axis)))
    zero_share = float(rd[:, zero_idx].sum() / rd.sum())

    # 1. Zero-Doppler false peak must be eliminated (< 1% power share)
    assert zero_share < 0.01, f'{patch_id}: unexpected zero-Doppler power share {zero_share:.4f}'

    # 2. Peak Doppler velocity must align with geometric closing velocity at patch center
    mid_t = 0.5 * (req.waveform.loops - 1) * req.waveform.slot_period_s
    p_mid = np.array(pos_ned) + np.array(vel_ned) * mid_t
    target_center = np.array([n0, e0, 0.0])
    los_unit = (target_center - p_mid) / np.linalg.norm(target_center - p_mid)
    expected_v = float(np.dot(np.array(vel_ned), los_unit))

    _, peak_d = np.unravel_index(np.argmax(rd), rd.shape)
    measured_v = float(vel_axis[peak_d])
    dv = float(frame.products.metadata['native_velocity_cell_mps'])
    assert abs(measured_v - expected_v) <= 1.5 * dv, (
        f'{patch_id}: peak velocity {measured_v:.1f} m/s deviates from geometric {expected_v:.1f} m/s (dv={dv:.1f})'
    )
