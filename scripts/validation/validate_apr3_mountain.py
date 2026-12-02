#!/usr/bin/env python3
"""Three-way unity alignment: Extended Radar_simulator vs Legacy echo.py vs NASA OLYMPEX APR-3.

Re-runs the 66-scan APR-3 mountain transect (forward: cal 0-29 / gap 30-35 / test 36-65;
reverse: cal 36-65 / gap 30-35 / test 0-29) through Radar_simulator's unified pulsed-LFM
engine with the gaussian beam model and legacy Ulaby scattering law, applying the exact
frozen geometric offsets (+106.355 m forward, +79.102 m reverse) without refitting.

Usage:
  python scripts/validation/validate_apr3_mountain.py \
      --apr3-legacy-dir "/path/to/原版回波实测检验" \
      --apr3-geom "/path/to/independent_geometry.npz" \
      --output outputs/validation/apr3_mountain_alignment.json

  # Self-contained synthetic check:
  python scripts/validation/validate_apr3_mountain.py --synthetic
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from radar_platform.parametric_scattering import ulaby_original_l_hh_law
from radar_platform.unified.engine import simulate_frame
from radar_platform.unified.schema import Simulation


def _simulate_apr3_scan_peak_m(slant_range_m: float, slope_n: float = 0.0) -> float:
    """Simulate one APR-3 Ku-band central-beam scan via Radar_simulator and return peak range (m)."""
    half_extent = 400.0
    north = np.linspace(-half_extent, half_extent, 9)
    east = np.linspace(-half_extent, half_extent, 9)
    nn, _ = np.meshgrid(north, east)
    elev = slope_n * nn

    c0 = 299792458.0
    fs = 5.0e6
    bin_m = c0 / (2.0 * fs)
    r_min = max(1500.0, np.floor((slant_range_m - 1200.0) / bin_m) * bin_m)
    adc_start_s = 2.0 * r_min / c0

    req = Simulation.model_validate(
        {
            'name': 'apr3_scan_alignment',
            'waveform': {
                'kind': 'pulsed_lfm',
                'carrier_hz': 13.4e9,
                'bandwidth_hz': 2.5e6,
                'sample_rate_hz': fs,
                'pulse_width_s': 10.0e-6,
                'slot_period_s': 200.0e-6,
                'adc_start_s': adc_start_s,
                'samples': 160,
                'loops': 8,
            },
            'platform': {
                'position_ned_m': [0.0, 0.0, -float(slant_range_m)],
                'velocity_ned_mps': [0.0, 0.0, 0.0],
                'boresight_ned': [0.0, 0.0, 1.0],
                'right_hint_ned': [0.0, 1.0, 0.0],
                'beam_half_angle_deg': 4.56426515338851,
                'beam_model': 'gaussian',
            },
            'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
            'scene': {
                'seed': 42,
                'amplitude_reference_range_m': 8000.0,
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
                        'parametric_laws': [
                            ulaby_original_l_hh_law(
                                frequency_min_hz=1.0e9,
                                frequency_max_hz=14.0e9,
                            ).model_dump(mode='json')
                        ],
                    },
                },
            },
            'processing': {
                'range_limits_m': [r_min, r_min + 159 * bin_m],
                'range_window': 'rectangular',
                'doppler_window': 'rectangular',
                'azimuth_deg': [0.0],
                'elevation_deg': [0.0],
            },
        }
    )
    frame = simulate_frame(req)
    range_profile = frame.products.rd_power.sum(axis=1)
    peak_idx = int(np.argmax(range_profile))
    return float(frame.products.range_m[peak_idx])


def _metrics(pred: np.ndarray, obs: np.ndarray) -> dict:
    err = pred - obs
    if len(pred) > 1 and np.std(pred) > 0 and np.std(obs) > 0:
        corr: float | None = float(np.corrcoef(pred, obs)[0, 1])
    else:
        corr = None
    return {
        'mae_m': float(np.mean(np.abs(err))),
        'rmse_m': float(np.sqrt(np.mean(err ** 2))),
        'bias_m': float(np.mean(err)),
        'pearson_r': corr,
    }


def run_apr3_alignment(
    apr3_legacy_dir: Path | None = None,
    apr3_geom_path: Path | None = None,
    *,
    synthetic: bool = False,
) -> dict:
    if synthetic or apr3_legacy_dir is None or apr3_geom_path is None:
        true_ranges = np.linspace(9800.0, 11100.0, 12) + 180.0 * np.sin(np.linspace(0.0, 3.0, 12))
        ext_peaks = np.array([_simulate_apr3_scan_peak_m(float(r)) for r in true_ranges])
        m = _metrics(ext_peaks, true_ranges)
        return {
            'mode': 'synthetic_self_check',
            'num_scans': int(len(true_ranges)),
            'extended_vs_synthetic_truth': m,
            'passed': m['mae_m'] < 35.0 and m['pearson_r'] is not None and m['pearson_r'] > 0.99,
        }

    protocol = json.loads((apr3_legacy_dir / 'frozen_protocol.json').read_text(encoding='utf-8'))
    geom = np.load(apr3_geom_path)
    geom_ranges = geom['range_predictions'][:, 6].astype(np.float64)

    def _load_csv(name: str):
        with (apr3_legacy_dir / name).open(encoding='utf-8') as fh:
            return list(csv.DictReader(fh))

    fwd_rows = _load_csv('forward_predictions.csv')
    obs_ranges = np.array([float(r['observed_m']) for r in fwd_rows], dtype=np.float64)
    legacy_raw_peaks = np.array([float(r['raw_simulated_peak_m']) for r in fwd_rows], dtype=np.float64)

    ext_raw_peaks = np.array([_simulate_apr3_scan_peak_m(float(r)) for r in geom_ranges], dtype=np.float64)

    fwd_cal_idx = np.array(protocol['primary_calibration'], dtype=int)
    fwd_test_idx = np.array(protocol['primary_test'], dtype=int)
    fwd_offset = float(protocol['forward_fixed_offset_m'])
    rev_offset = float(protocol['reverse_fixed_offset_m'])

    def _eval_split(test_idx: np.ndarray, cal_idx: np.ndarray, offset_m: float):
        obs = obs_ranges[test_idx]
        const_pred = np.full_like(obs, float(np.median(obs_ranges[cal_idx])))
        leg_pred = legacy_raw_peaks[test_idx] + offset_m
        ext_pred = ext_raw_peaks[test_idx] + offset_m
        geom_pred = geom_ranges[test_idx] + offset_m
        return {
            'fixed_offset_m': offset_m,
            'constant_baseline': _metrics(const_pred, obs),
            'geometric_ray_intersection': _metrics(geom_pred, obs),
            'legacy_echo_py': _metrics(leg_pred, obs),
            'extended_radar_simulator': _metrics(ext_pred, obs),
            'extended_vs_legacy_peak_mae_m': float(np.mean(np.abs(ext_pred - leg_pred))),
            'extended_vs_legacy_corr': float(np.corrcoef(ext_pred, leg_pred)[0, 1]),
        }

    forward = _eval_split(fwd_test_idx, fwd_cal_idx, fwd_offset)
    reverse = _eval_split(fwd_cal_idx, fwd_test_idx, rev_offset)
    ext_fwd_r = forward['extended_radar_simulator']['pearson_r'] or 0.0
    passed = (
        forward['extended_radar_simulator']['mae_m'] < 120.0
        and reverse['extended_radar_simulator']['mae_m'] < 130.0
        and forward['extended_radar_simulator']['mae_m'] < forward['constant_baseline']['mae_m'] * 0.5
        and reverse['extended_radar_simulator']['mae_m'] < reverse['constant_baseline']['mae_m'] * 0.5
        and ext_fwd_r > 0.95
    )
    return {
        'mode': 'offline_real_data_alignment',
        'num_scans': int(len(obs_ranges)),
        'forward_holdout': forward,
        'reverse_holdout': reverse,
        'limitations': [
            'Uses legacy L-band Ulaby formula as Ku-band proxy and 2.5 MHz project chirp bandwidth (matching frozen_protocol.json).',
            'Evaluates large-scale mountain range tracking; does not claim Ku-band scattering accuracy over steep slopes.',
        ],
        'passed': bool(passed),
    }


def main():
    parser = argparse.ArgumentParser(description='APR-3 mountain three-way unity alignment')
    parser.add_argument('--apr3-legacy-dir', type=Path, default=None, help='Path to 原版回波实测检验 directory')
    parser.add_argument('--apr3-geom', type=Path, default=None, help='Path to independent_geometry.npz')
    parser.add_argument('--synthetic', action='store_true', help='Run self-contained synthetic check')
    parser.add_argument('--output', type=Path, default=None, help='Optional JSON output path')
    args = parser.parse_args()

    result = run_apr3_alignment(args.apr3_legacy_dir, args.apr3_geom, synthetic=args.synthetic)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
