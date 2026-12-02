"""Bounded parametric land backscatter laws and verified multi-class presets.

Supports:
- 'cosine_power': sigma0_db(theta) = intercept_db + exponent * 10 * log10(cos(theta))
- 'ulaby_l_hh': legacy echo.py L-band HH empirical law with optional level offset
- 'background_specular_peak': wide background + single/dual near-nadir specular peak

All laws enforce declared frequency, incidence-angle, polarization, and land-cover
coverage bounds without silent extrapolation.
"""
from __future__ import annotations

from typing import Literal
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ParametricLandLaw(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

    land_cover: str = Field(min_length=1, max_length=100)
    polarization: Literal['vv', 'hh', 'hv', 'vh']
    family: Literal['cosine_power', 'ulaby_l_hh', 'background_specular_peak']
    frequency_min_hz: float = Field(gt=0)
    frequency_max_hz: float = Field(gt=0)
    incidence_min_deg: float = Field(ge=0, lt=90)
    incidence_max_deg: float = Field(gt=0, le=90)
    evidence: Literal['measured', 'calibrated_empirical', 'analytic', 'assumed']
    source: str = Field(min_length=1, max_length=2000)

    # cosine_power parameters
    intercept_db: float | None = None
    exponent: float | None = Field(default=None, ge=0, le=30)

    # ulaby_l_hh / shared level offset
    level_offset_db: float = Field(default=0.0, ge=-60.0, le=60.0)

    # background_specular_peak parameters
    background_linear: float | None = Field(default=None, gt=0)
    peak_linear: float | None = Field(default=None, ge=0)
    mss: float | None = Field(default=None, gt=0, le=2.0)
    secondary_peak_linear: float = Field(default=0.0, ge=0)
    secondary_mss: float | None = Field(default=None, gt=0, le=2.0)

    @model_validator(mode='after')
    def check_bounds_and_params(self):
        if self.frequency_min_hz >= self.frequency_max_hz:
            raise ValueError('frequency_min_hz must be strictly less than frequency_max_hz')
        if self.incidence_min_deg >= self.incidence_max_deg:
            raise ValueError('incidence_min_deg must be strictly less than incidence_max_deg')
        if self.family == 'cosine_power':
            if self.intercept_db is None or self.exponent is None:
                raise ValueError('cosine_power requires intercept_db and exponent')
            if abs(self.intercept_db) > 120:
                raise ValueError('intercept_db magnitude must not exceed 120 dB')
            if self.incidence_max_deg >= 90:
                raise ValueError('cosine_power requires incidence_max_deg < 90 deg')
        elif self.family == 'background_specular_peak':
            if self.background_linear is None or self.peak_linear is None or self.mss is None:
                raise ValueError('background_specular_peak requires background_linear, peak_linear, and mss')
            if self.secondary_peak_linear > 0 and self.secondary_mss is None:
                raise ValueError('secondary_peak_linear > 0 requires secondary_mss')
            if self.incidence_max_deg >= 89.5:
                raise ValueError('background_specular_peak requires incidence_max_deg < 89.5 deg')
        return self

    def evaluate_db(self, incidence_deg) -> np.ndarray:
        angles = np.asarray(incidence_deg, dtype=float)
        theta = np.deg2rad(angles)
        if self.family == 'cosine_power':
            return self.intercept_db + self.exponent * 10.0 * np.log10(np.cos(theta)) + self.level_offset_db
        if self.family == 'ulaby_l_hh':
            # Exact match to legacy radar_simulator_original/echo.py L95
            base_db = -85.984 + 99.0 * np.exp(-0.628 * theta) + 8.189 * np.cos(3.414 * theta - 3.142)
            return base_db + self.level_offset_db
        # background_specular_peak
        cos_t = np.cos(theta)
        tan2 = np.tan(theta) ** 2
        linear = self.background_linear * (cos_t ** 2)
        if self.peak_linear > 0:
            linear = linear + (self.peak_linear / (cos_t ** 4)) * np.exp(-tan2 / (2.0 * self.mss))
        if self.secondary_peak_linear > 0 and self.secondary_mss is not None:
            linear = linear + (self.secondary_peak_linear / (cos_t ** 4)) * np.exp(-tan2 / (2.0 * self.secondary_mss))
        return 10.0 * np.log10(np.maximum(linear, 1e-30)) + self.level_offset_db


class ParametricBackscatterSet:
    """Multi-class bounded parametric NRCS model collection."""

    def __init__(self, laws: list[ParametricLandLaw]):
        self.laws = {(law.land_cover, law.polarization): law for law in laws}
        if not self.laws or len(self.laws) != len(laws):
            raise ValueError('unique nonempty land-cover/polarization parametric laws required')

    def predict_db(self, carrier_hz, incidence_deg, polarization, land_cover):
        key = (land_cover, polarization)
        if key not in self.laws:
            raise ValueError(f'missing parametric law for ({land_cover}, {polarization}); no class substitution')
        law = self.laws[key]
        angles = np.asarray(incidence_deg, dtype=float)
        if not np.isfinite(carrier_hz) or not np.isfinite(angles).all():
            raise ValueError('finite frequency and incidence required')
        if not law.frequency_min_hz <= carrier_hz <= law.frequency_max_hz:
            raise ValueError('frequency extrapolation forbidden')
        if np.any(angles < law.incidence_min_deg) or np.any(angles > law.incidence_max_deg):
            raise ValueError('incidence extrapolation forbidden')
        return law.evaluate_db(angles)

    def metadata(self):
        return {
            'model': 'bounded_parametric_land_laws',
            'area_reference': 'local_surface_area',
            'laws': [law.model_dump(mode='json') for law in self.laws.values()],
            'contains_assumed_parameters': any(law.evidence != 'measured' for law in self.laws.values()),
            'absolute_radar_power_calibrated': False,
            'extrapolation_allowed': False,
        }


# Verified UAVSAR Rosamond 1.258 GHz HH five-class cosine-power parameters
# Source: 逐级验证/多地表干湿/multiland_results.json (2022-11-10 wet / 2023-06-06 dry, 27-63 deg)
_UAVSAR_ROSAMOND_PARAMS = {
    'dry': {
        'shrubland': (-12.015524829410362, 1.9058876705390055),
        'grassland': (-13.154623504333903, 2.7538183511639702),
        'cropland': (-12.309776494225135, 2.3743260569314852),
        'built_up': (0.47350632457416586, 2.905310476009174),
        'bare_sparse': (-8.816029322108523, 2.9528030076284955),
    },
    'wet': {
        'shrubland': (-9.682780861307307, 2.36354994904779),
        'grassland': (-9.856328041758072, 3.754490322792106),
        'cropland': (-13.325642627902674, 2.1452014233121806),
        'built_up': (-0.6788128350146994, 1.534170368124519),
        'bare_sparse': (-6.613352334092375, 3.2866690629461357),
    },
}


def uavsar_rosamond_l_hh_laws(state: Literal['dry', 'wet'] = 'dry') -> list[ParametricLandLaw]:
    """Return bounded five-class L-band HH cosine-power laws calibrated on NASA UAVSAR Rosamond (27-63 deg)."""
    if state not in _UAVSAR_ROSAMOND_PARAMS:
        raise ValueError("state must be 'dry' or 'wet'")
    date_label = '2023-06-06 (dry)' if state == 'dry' else '2022-11-10 (wet)'
    return [
        ParametricLandLaw(
            land_cover=land_cover,
            polarization='hh',
            family='cosine_power',
            frequency_min_hz=1.2175e9,
            frequency_max_hz=1.2975e9,
            incidence_min_deg=27.0,
            incidence_max_deg=63.0,
            intercept_db=intercept_db,
            exponent=exponent,
            evidence='calibrated_empirical',
            source=(
                f'NASA UAVSAR Rosamond L-band HH {date_label} WorldCover multi-class cosine_power fit '
                '(valid 27-63 deg mid-incidence only; near-nadir extrapolation forbidden)'
            ),
        )
        for land_cover, (intercept_db, exponent) in _UAVSAR_ROSAMOND_PARAMS[state].items()
    ]


def maqu_grassland_l_hh_law(model: Literal['cosine_power', 'ulaby_l_hh'] = 'cosine_power') -> ParametricLandLaw:
    """Return bounded 1.5-1.75 GHz HH alpine meadow law calibrated on Maqu 2017 scatterometer (35-70 deg)."""
    if model == 'cosine_power':
        return ParametricLandLaw(
            land_cover='grassland',
            polarization='hh',
            family='cosine_power',
            frequency_min_hz=1.5e9,
            frequency_max_hz=1.75e9,
            incidence_min_deg=35.0,
            incidence_max_deg=70.0,
            intercept_db=-2.5075013233493615,
            exponent=9.36443721000561,
            evidence='calibrated_empirical',
            source='Maqu 2017-08-25 1.5-1.75 GHz HH grassland cosine_power fit (valid 35-70 deg only)',
        )
    if model == 'ulaby_l_hh':
        return ParametricLandLaw(
            land_cover='grassland',
            polarization='hh',
            family='ulaby_l_hh',
            frequency_min_hz=1.5e9,
            frequency_max_hz=1.75e9,
            incidence_min_deg=35.0,
            incidence_max_deg=70.0,
            level_offset_db=2.9487933724997495,
            evidence='calibrated_empirical',
            source='Legacy Ulaby L-HH curve with Maqu 2017 level calibration (+2.949 dB; valid 35-70 deg)',
        )
    raise ValueError("model must be 'cosine_power' or 'ulaby_l_hh'")


def ulaby_original_l_hh_law(
    land_cover: str = 'terrain',
    *,
    frequency_min_hz: float = 0.9e9,
    frequency_max_hz: float = 1.8e9,
    incidence_min_deg: float = 0.0,
    incidence_max_deg: float = 90.0,
    level_offset_db: float = 0.0,
) -> ParametricLandLaw:
    """Return the legacy echo.py L95 Ulaby L-band HH empirical law for cross-simulator alignment."""
    return ParametricLandLaw(
        land_cover=land_cover,
        polarization='hh',
        family='ulaby_l_hh',
        frequency_min_hz=frequency_min_hz,
        frequency_max_hz=frequency_max_hz,
        incidence_min_deg=incidence_min_deg,
        incidence_max_deg=incidence_max_deg,
        level_offset_db=level_offset_db,
        evidence='analytic',
        source='Legacy radar_simulator_original/echo.py L95 Ulaby L-band HH empirical formula (uncalibrated baseline)',
    )
