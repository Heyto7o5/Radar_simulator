#!/usr/bin/env python3
"""Three-way unity alignment: Extended Radar_simulator vs Legacy echo.py vs Maqu metal plate.

Evaluates the Maqu cross-range holdout protocol (27.7 m calibration -> 36.3 m cross-day holdout,
1.50-1.75 GHz HH, 84 primary-band frequency points) using Radar_simulator's static SFCW
physical-optics solver and dynamic pulsed-LFM propagation kernel.

Usage:
  # Against real offline Maqu holdout archive:
  python scripts/validation/validate_maqu_plate.py \
      --maqu-dir "/path/to/金属板跨距离留出" \
      --output outputs/validation/maqu_plate_alignment.json

  # Self-contained synthetic check (no external dataset required):
  python scripts/validation/validate_maqu_plate.py --synthetic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from radar_platform.unified.engine import simulate_frame
from radar_platform.unified.schema import Simulation
from radar_platform.unified.sfcw import SFCWSession, SurfaceSimulationRequest


def _extended_sfcw_plate_spectrum(frequencies_hz: np.ndarray, range_m: float, plate_size_m: float = 1.0) -> np.ndarray:
    """Compute static SFCW physical-optics response of a normal-incidence metal plate at range_m."""
    half = plate_size_m / 2.0
    req = SurfaceSimulationRequest(
        name=f'maqu_plate_{range_m:.1f}m',
        waveform='sfcw',
        method='physical_optics',
        quadrature_order=12,
        frequencies_hz=[float(f) for f in frequencies_hz],
        tx_ned_m=[(0.0, 0.0, 0.0)],
        rx_ned_m=[(0.0, 0.0, 0.0)],
        vertices_ned_m=[
            (range_m, -half, -half),
            (range_m, half, -half),
            (range_m, half, half),
            (range_m, -half, half),
        ],
        faces=[(0, 1, 2), (0, 2, 3)],
        max_bounces=1,
    )
    session = SFCWSession(req)
    frame = session.frame(0)
    return frame.signal[0, 0, :].astype(np.complex128)


def _extended_dynamic_power_drop_db(near_m: float = 27.7, far_m: float = 36.3) -> float:
    """Verify dynamic pulsed-LFM engine two-way integrated power drop between near_m and far_m."""
    def _power(r: float) -> float:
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
                    'amplitude_reference_range_m': near_m,
                    'objects': [{'kind': 'point', 'id': 'plate', 'position_ned_m': [r, 0.0, 0.0], 'amplitude': 1.0}],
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
        return float(simulate_frame(req).products.rd_power.sum())

    return float(10.0 * np.log10(_power(far_m) / _power(near_m)))


def run_maqu_alignment(maqu_dir: Path | None = None, *, synthetic: bool = False) -> dict:
    near_m, far_m = 27.7, 36.3
    ideal_drop_db = float(-40.0 * np.log10(far_m / near_m))

    if synthetic or maqu_dir is None:
        freqs = np.linspace(1.5e9, 1.75e9, 84)
        s_near = _extended_sfcw_plate_spectrum(freqs, near_m)
        s_far = _extended_sfcw_plate_spectrum(freqs, far_m)
        sfcw_drop_db = float(10.0 * np.log10(np.mean(np.abs(s_far) ** 2) / np.mean(np.abs(s_near) ** 2)))
        dyn_drop_db = _extended_dynamic_power_drop_db(near_m, far_m)
        return {
            'mode': 'synthetic_self_check',
            'band_hz': [float(freqs[0]), float(freqs[-1])],
            'num_frequencies': int(len(freqs)),
            'near_range_m': near_m,
            'far_range_m': far_m,
            'ideal_r4_drop_db': ideal_drop_db,
            'extended_sfcw_po_drop_db': sfcw_drop_db,
            'extended_dynamic_lfm_drop_db': dyn_drop_db,
            'sfcw_vs_ideal_diff_db': float(sfcw_drop_db - ideal_drop_db),
            'dynamic_vs_ideal_diff_db': float(dyn_drop_db - ideal_drop_db),
            'passed': abs(sfcw_drop_db - ideal_drop_db) < 0.05 and abs(dyn_drop_db - ideal_drop_db) < 0.05,
        }

    cal = np.load(maqu_dir / 'calibration.npz')
    hold = np.load(maqu_dir / 'holdout_arrays.npz')
    legacy_results = json.loads((maqu_dir / 'results.json').read_text(encoding='utf-8'))

    f_all = cal['f'].astype(np.float64)
    if f_all.max() < 1e6:  # GHz -> Hz if needed
        f_all = f_all * 1e9
    # Primary L-band evaluation mask: 1.50-1.75 GHz (84 frequency points, matching results.json)
    mask = (f_all >= 1.5e9 - 1.0) & (f_all <= 1.75e9 + 1.0)
    f_band = f_all[mask]

    # Run extended Radar_simulator SFCW PO solver on the exact 84 primary-band frequencies
    s_near_ext = _extended_sfcw_plate_spectrum(f_band, near_m)
    s_far_ext = _extended_sfcw_plate_spectrum(f_band, far_m)

    # Freeze complex frontend transfer H_ext(f) = cal_gated(f) / s_near_ext(f) using near plate ONLY
    cal_obs_band = cal['cal_gated'][mask]
    h_ext = cal_obs_band / s_near_ext
    ext_near_pred = h_ext * s_near_ext
    ext_far_pred = h_ext * s_far_ext

    cal_power = float(np.mean(np.abs(cal_obs_band) ** 2))
    sfcw_drop_db = float(10.0 * np.log10(np.mean(np.abs(s_far_ext) ** 2) / np.mean(np.abs(s_near_ext) ** 2)))
    dyn_drop_db = _extended_dynamic_power_drop_db(near_m, far_m)

    legacy_by_record = {row['record']: row for row in legacy_results['rows']}
    comparisons = []
    for record, range_m, pred_ext in [
        ('near_vertical', near_m, ext_near_pred),
        ('far_horizontal', far_m, ext_far_pred),
        ('far_vertical', far_m, ext_far_pred),
    ]:
        obs_band = hold[f'{record}_obs'][mask]
        obs_power = float(np.mean(np.abs(obs_band) ** 2))
        ext_power = float(np.mean(np.abs(pred_ext) ** 2))
        ext_err_db = float(10.0 * np.log10(ext_power / obs_power))
        obs_change_db = float(10.0 * np.log10(obs_power / cal_power))
        ext_change_db = float(10.0 * np.log10(ext_power / cal_power))
        leg = legacy_by_record[record]
        comparisons.append(
            {
                'record': record,
                'role': leg['role'],
                'range_m': range_m,
                'observed_change_from_cal_db': obs_change_db,
                'legacy_echo_change_db': float(leg['predicted_L_change_from_cal_dB']),
                'extended_sfcw_change_db': ext_change_db,
                'legacy_power_error_db': float(leg['primary_L_power_error_pred_minus_obs_dB']),
                'extended_power_error_db': ext_err_db,
                'extended_minus_legacy_db': float(ext_err_db - leg['primary_L_power_error_pred_minus_obs_dB']),
                'delay_only_baseline_error_db': float(leg['delay_only_power_error_dB']),
            }
        )

    max_ext_vs_legacy = max(abs(c['extended_minus_legacy_db']) for c in comparisons)
    return {
        'mode': 'offline_real_data_alignment',
        'maqu_dir': str(maqu_dir),
        'band_hz': [float(f_band[0]), float(f_band[-1])],
        'num_frequencies': int(len(f_band)),
        'ideal_r4_drop_db': ideal_drop_db,
        'extended_sfcw_po_drop_db': sfcw_drop_db,
        'extended_dynamic_lfm_drop_db': dyn_drop_db,
        'max_extended_vs_legacy_diff_db': float(max_ext_vs_legacy),
        'comparisons': comparisons,
        'limitations': [
            'Static normal-incidence plate propagation check (1.5-1.75 GHz); cross-day phase bias (~0.458 m) remains unbounded.',
            'Does not validate cross-target dihedral transfer or kilometer-scale natural terrain scattering.',
        ],
        'passed': max_ext_vs_legacy < 0.05 and abs(dyn_drop_db - ideal_drop_db) < 0.05,
    }


def main():
    parser = argparse.ArgumentParser(description='Maqu metal plate three-way unity alignment')
    parser.add_argument('--maqu-dir', type=Path, default=None, help='Path to 金属板跨距离留出 directory')
    parser.add_argument('--synthetic', action='store_true', help='Run self-contained synthetic check')
    parser.add_argument('--output', type=Path, default=None, help='Optional JSON output path')
    args = parser.parse_args()

    result = run_maqu_alignment(args.maqu_dir, synthetic=args.synthetic)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
