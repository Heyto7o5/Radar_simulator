#!/usr/bin/env python3
"""Fixed-configuration cross-terrain and multi-land-cover transfer evaluation.

Addresses the "transferability" (迁移性) gap identified in the validation review:
under an identical radar, waveform, incidence-window (27-63 deg, 1.258 GHz HH),
and frozen scattering configuration, compares:
  1. Legacy uniform Ulaby L-HH baseline (single curve across all land classes)
  2. Multi-class UAVSAR Rosamond cosine_power preset (per-class curves)
across two distinct terrain geometries (e.g., gentle terrain vs sloped/hilly terrain),
reporting both angle-aggregated MAE and per-cell MAE as well as the cross-terrain
transfer delta.

Usage:
  python scripts/validation/evaluate_terrain_transfer.py --output outputs/validation/terrain_transfer.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from radar_platform.parametric_scattering import (
    ParametricBackscatterSet,
    uavsar_rosamond_l_hh_laws,
    ulaby_original_l_hh_law,
)
from radar_platform.unified.diagnostics import power_weighted_mean_range, total_variation_distance
from radar_platform.unified.engine import simulate_frame
from radar_platform.unified.schema import Simulation


def _build_terrain_request(
    *,
    terrain_name: str,
    elev: np.ndarray,
    north: np.ndarray,
    east: np.ndarray,
    land_cover_map: list[list[str]],
    laws: list[dict],
    default_cover: str,
) -> Simulation:
    return Simulation.model_validate(
        {
            'name': f'terrain_transfer_{terrain_name}',
            'waveform': {
                'kind': 'pulsed_lfm',
                'carrier_hz': 1.258e9,
                'bandwidth_hz': 10e6,
                'sample_rate_hz': 20e6,
                'pulse_width_s': 2e-6,
                'slot_period_s': 100e-6,
                'adc_start_s': 0.0,
                'samples': 192,
                'loops': 16,
            },
            'platform': {
                'position_ned_m': [0.0, 0.0, -80.0],
                'velocity_ned_mps': [15.0, 0.0, 0.0],
                'boresight_ned': [1.0, 0.0, 1.0],
                'right_hint_ned': [0.0, 1.0, 0.0],
                'beam_half_angle_deg': 14.0,
                'beam_model': 'gaussian',
            },
            'array': {'layout': 'siso', 'num_tx': 1, 'num_rx': 1},
            'scene': {
                'seed': 42,
                'amplitude_reference_range_m': 100.0,
                'terrain': {
                    'kind': 'dem',
                    'north_m': north.tolist(),
                    'east_m': east.tolist(),
                    'elevation_up_m': elev.tolist(),
                    'relative_reflectivity': 1.0,
                    'scattering': 'diffuse',
                    'land_scattering': {
                        'polarization': 'hh',
                        'land_cover': default_cover,
                        'parametric_laws': laws,
                    },
                    'land_cover_map': land_cover_map,
                },
            },
            'processing': {
                'range_limits_m': [70.0, 220.0],
                'azimuth_deg': [0.0],
                'elevation_deg': [0.0],
            },
        }
    )


def evaluate_cross_terrain_transfer() -> dict:
    north = np.linspace(60.0, 110.0, 6)
    east = np.linspace(-25.0, 25.0, 6)
    nn, ee = np.meshgrid(north, east)

    # Terrain A: gentle plane; Terrain B: undulating slope (within 27-63 deg coverage)
    elev_a = np.zeros_like(nn)
    elev_b = 0.08 * (nn - 85.0) + 2.5 * np.sin((ee + 25.0) / 15.0)

    classes = ['grassland', 'shrubland', 'cropland', 'built_up', 'bare_sparse']
    ne_cells, nn_cells = len(east) - 1, len(north) - 1
    land_cover_map = [
        [classes[(i + j) % len(classes)] for j in range(nn_cells)]
        for i in range(ne_cells)
    ]

    multiclass_laws = uavsar_rosamond_l_hh_laws('dry')
    multiclass_set = ParametricBackscatterSet(multiclass_laws)

    # Synthetic reference ground truth: UAVSAR multi-class dry laws (evaluated per cell)
    # Compare uniform legacy Ulaby baseline vs multi-class model under identical radar config
    uniform_laws = [
        ulaby_original_l_hh_law(
            land_cover=c,
            frequency_min_hz=1.2175e9,
            frequency_max_hz=1.2975e9,
            incidence_min_deg=27.0,
            incidence_max_deg=63.0,
        )
        for c in classes
    ]
    uniform_set = ParametricBackscatterSet(uniform_laws)

    terrain_results = {}
    for name, elev in [('terrain_a_gentle', elev_a), ('terrain_b_undulating', elev_b)]:
        req_multi = _build_terrain_request(
            terrain_name=name,
            elev=elev,
            north=north,
            east=east,
            land_cover_map=land_cover_map,
            laws=[law.model_dump(mode='json') for law in multiclass_laws],
            default_cover='grassland',
        )
        req_unif = _build_terrain_request(
            terrain_name=name,
            elev=elev,
            north=north,
            east=east,
            land_cover_map=land_cover_map,
            laws=[law.model_dump(mode='json') for law in uniform_laws],
            default_cover='grassland',
        )
        frame_multi = simulate_frame(req_multi)
        frame_unif = simulate_frame(req_unif)

        rd_multi = frame_multi.products.rd_power.astype(np.float64)
        rd_unif = frame_unif.products.rd_power.astype(np.float64)
        range_m = frame_multi.products.range_m

        # Dual-metric sigma0 evaluation (angle-aggregated vs per-cell) across 30-60 deg
        inc_grid = np.array([30.0, 40.0, 50.0, 60.0])
        per_cell_errs = []
        angle_agg_errs = []
        for ang in inc_grid:
            pred_lin = []
            ref_lin = []
            for row in land_cover_map:
                for c in row:
                    p_db = float(uniform_set.predict_db(1.258e9, ang, 'hh', c))
                    r_db = float(multiclass_set.predict_db(1.258e9, ang, 'hh', c))
                    per_cell_errs.append(abs(p_db - r_db))
                    pred_lin.append(10.0 ** (p_db / 10.0))
                    ref_lin.append(10.0 ** (r_db / 10.0))
            angle_agg_errs.append(
                abs(10.0 * np.log10(np.mean(pred_lin)) - 10.0 * np.log10(np.mean(ref_lin)))
            )

        terrain_results[name] = {
            'multiclass_total_power_db': float(10.0 * np.log10(max(float(rd_multi.sum()), 1e-30))),
            'uniform_total_power_db': float(10.0 * np.log10(max(float(rd_unif.sum()), 1e-30))),
            'multiclass_mean_range_m': power_weighted_mean_range(rd_multi, range_m),
            'uniform_mean_range_m': power_weighted_mean_range(rd_unif, range_m),
            'uniform_vs_multiclass_rd_tv': total_variation_distance(rd_unif, rd_multi),
            'uniform_angle_aggregated_mae_db': float(np.mean(angle_agg_errs)),
            'uniform_per_cell_mae_db': float(np.mean(per_cell_errs)),
        }

    a = terrain_results['terrain_a_gentle']
    b = terrain_results['terrain_b_undulating']
    return {
        'protocol': 'fixed_config_cross_terrain_transfer',
        'carrier_hz': 1.258e9,
        'polarization': 'hh',
        'incidence_window_deg': [27.0, 63.0],
        'terrains': terrain_results,
        'cross_terrain_delta': {
            'multiclass_power_shift_db': float(b['multiclass_total_power_db'] - a['multiclass_total_power_db']),
            'multiclass_mean_range_shift_m': float(b['multiclass_mean_range_m'] - a['multiclass_mean_range_m']),
            'uniform_vs_multiclass_tv_shift': float(b['uniform_vs_multiclass_rd_tv'] - a['uniform_vs_multiclass_rd_tv']),
        },
        'limitations': [
            'Evaluates mid-incidence (27-63 deg) L-band HH multi-class transfer; near-nadir (0-10 deg) remains uncalibrated.',
            'Reference per-class sigma0 uses UAVSAR Rosamond dry-season empirical fits rather than external field truth.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate fixed-config cross-terrain transfer')
    parser.add_argument('--output', type=Path, default=None, help='Optional JSON output path')
    args = parser.parse_args()

    result = evaluate_cross_terrain_transfer()
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
