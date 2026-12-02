"""Numerical verification and uncertainty diagnostics for unified radar simulations.

Provides:
- Normalized 2D distribution Total Variation (TV) distance
- Power-weighted mean range metric
- Exact theoretical incoherent mean RD power map (independent random-phase limit)
- Monte Carlo speckle ensemble convergence & single-frame range spread report
- Sub-cell terrain grid-shift sensitivity report
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from .engine import simulate_frame, synthesize_adc
from .geometry import build_layout
from .processing import doppler_channels, range_compress
from .scene import CompiledScene, compile_scene
from .schema import Simulation


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Return 0.5 * L1 distance between two nonnegative normalized power distributions."""
    a = np.asarray(p, dtype=np.float64)
    b = np.asarray(q, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    sa, sb = float(a.sum()), float(b.sum())
    if sa <= 0 or sb <= 0:
        raise ValueError('both distributions must have positive total power')
    return float(0.5 * np.sum(np.abs(a / sa - b / sb)))


def power_weighted_mean_range(rd_power: np.ndarray, range_m: np.ndarray) -> float:
    """Compute power-weighted mean range (m) from a 2D [range, doppler] power map."""
    profile = np.asarray(rd_power, dtype=np.float64).sum(axis=1)
    total = float(profile.sum())
    if total <= 0:
        raise ValueError('RD power map has zero total power')
    return float(np.dot(profile, np.asarray(range_m, dtype=np.float64)) / total)


def _single_scatterer_scene(scene: CompiledScene, index: int) -> CompiledScene:
    sl = slice(index, index + 1)
    return replace(
        scene,
        positions_ned_m=scene.positions_ned_m[sl],
        velocities_ned_mps=scene.velocities_ned_mps[sl],
        amplitudes=scene.amplitudes[sl],
        phases_rad=np.zeros(1, dtype=scene.phases_rad.dtype),
        normals_ned=scene.normals_ned[sl],
        two_sided=scene.two_sided[sl],
        object_index=scene.object_index[sl],
        scalar_po=scene.scalar_po[sl],
        land_cover_labels=None if scene.land_cover_labels is None else scene.land_cover_labels[sl],
    )


def theoretical_incoherent_rd_power(request: Simulation, frame_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Compute theoretical incoherent mean RD power assuming independent scatterer phases.

    Returns (rd_power [range, doppler], range_m [range]).
    Note: evaluates linear RD response per scatterer and sums power |RD_k|^2;
    intended for numerical convergence checks on modest scenes.
    """
    scene = compile_scene(request.scene)
    layout = build_layout(request.array, request.waveform, request.platform)
    time_s = request.sequence.start_time_s + frame_index * request.sequence.frame_interval_s
    accum = None
    for idx in range(len(scene.amplitudes)):
        sub = _single_scatterer_scene(scene, idx)
        adc, _ = synthesize_adc(request, sub, layout, time_s)
        rd_ch, _, _ = doppler_channels(range_compress(adc, request), request, layout)
        power = np.mean(np.abs(rd_ch.astype(np.complex128)) ** 2, axis=(2, 3))
        accum = power if accum is None else (accum + power)
    from .processing import range_axis, selected_range_indices

    range_m = range_axis(request)[selected_range_indices(request)]
    if accum is None:
        nd = request.processing.doppler_fft_size or request.waveform.loops
        accum = np.zeros((len(range_m), nd), dtype=np.float64)
    return accum, range_m


def monte_carlo_speckle_report(
    request: Simulation,
    seeds: list[int] | tuple[int, ...],
    frame_index: int = 0,
    *,
    include_theoretical: bool = True,
) -> dict:
    """Evaluate Monte Carlo speckle ensemble convergence and single-frame range spread."""
    if len(seeds) < 2:
        raise ValueError('at least 2 seeds required for Monte Carlo speckle report')
    rd_sum = None
    mean_ranges = []
    total_powers = []
    range_m = None
    for seed in seeds:
        seeded = request.model_copy(deep=True)
        seeded.scene.seed = int(seed)
        frame = simulate_frame(seeded, frame_index=frame_index)
        rd = frame.products.rd_power.astype(np.float64)
        range_m = frame.products.range_m
        rd_sum = rd if rd_sum is None else (rd_sum + rd)
        mean_ranges.append(power_weighted_mean_range(rd, range_m))
        total_powers.append(float(rd.sum()))
    ensemble_rd = rd_sum / len(seeds)
    arr = np.asarray(mean_ranges, dtype=np.float64)
    p05, p95 = np.percentile(arr, [5.0, 95.0])
    report = {
        'num_realizations': len(seeds),
        'mean_range_mean_m': float(arr.mean()),
        'mean_range_std_m': float(arr.std()),
        'mean_range_p05_m': float(p05),
        'mean_range_p95_m': float(p95),
        'mean_range_p95_minus_p05_m': float(p95 - p05),
        'total_power_db_span': float(10.0 * np.log10(max(total_powers) / max(min(total_powers), 1e-30))),
    }
    if include_theoretical:
        theo_rd, _ = theoretical_incoherent_rd_power(request, frame_index=frame_index)
        report['ensemble_vs_theoretical_tv'] = total_variation_distance(ensemble_rd, theo_rd)
        report['theoretical_mean_range_m'] = power_weighted_mean_range(theo_rd, range_m)
    return report


def grid_shift_sensitivity_report(
    request: Simulation,
    offsets_ne_m: list[tuple[float, float]],
    frame_index: int = 0,
) -> dict:
    """Measure total power, RD TV, and mean-range sensitivity to sub-cell terrain grid shifts."""
    if request.scene.terrain is None:
        raise ValueError('grid_shift_sensitivity_report requires a terrain in the scene')
    if len(offsets_ne_m) < 2:
        raise ValueError('at least 2 (north_offset_m, east_offset_m) offsets required')
    rd_maps = []
    totals_db = []
    mean_ranges = []
    for dn, de in offsets_ne_m:
        shifted = request.model_copy(deep=True)
        t = shifted.scene.terrain
        if t.kind == 'dem':
            t.north_m = [float(x + dn) for x in t.north_m]
            t.east_m = [float(x + de) for x in t.east_m]
        else:
            t.north_bounds_m = (float(t.north_bounds_m[0] + dn), float(t.north_bounds_m[1] + dn))
            t.east_bounds_m = (float(t.east_bounds_m[0] + de), float(t.east_bounds_m[1] + de))
        frame = simulate_frame(shifted, frame_index=frame_index)
        rd = frame.products.rd_power.astype(np.float64)
        rd_maps.append(rd)
        totals_db.append(float(10.0 * np.log10(max(float(rd.sum()), 1e-30))))
        mean_ranges.append(power_weighted_mean_range(rd, frame.products.range_m))
    max_tv = 0.0
    for i in range(len(rd_maps)):
        for j in range(i + 1, len(rd_maps)):
            max_tv = max(max_tv, total_variation_distance(rd_maps[i], rd_maps[j]))
    return {
        'offsets_ne_m': [list(o) for o in offsets_ne_m],
        'total_power_db': totals_db,
        'max_total_power_span_db': float(max(totals_db) - min(totals_db)),
        'max_rd_tv': float(max_tv),
        'mean_ranges_m': mean_ranges,
        'max_mean_range_span_m': float(max(mean_ranges) - min(mean_ranges)),
    }
