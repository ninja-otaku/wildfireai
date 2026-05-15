from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class FireDanger(Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"
    EXTREME = "EXTREME"


class VegetationType(Enum):
    CONIFER = "CONIFER"
    MIXED_FOREST = "MIXED_FOREST"
    DECIDUOUS = "DECIDUOUS"
    SHRUBLAND = "SHRUBLAND"
    GRASSLAND = "GRASSLAND"
    SLASH = "SLASH"


@dataclass
class WeatherObservation:
    """Noon weather observation used as FWI system input."""

    temperature_c: float
    relative_humidity_pct: float
    wind_speed_kmh: float
    precipitation_mm: float
    month: int  # 1-12


@dataclass
class FWIResult:
    """Outputs of one FWI system update step."""

    ffmc: float
    dmc: float
    dc: float
    isi: float
    bui: float
    fwi: float
    danger: FireDanger


@dataclass
class RiskZone:
    """A named geographic zone with physical attributes for fire risk modeling."""

    zone_id: str
    name: str
    lat: float
    lon: float
    vegetation: VegetationType
    slope_pct: float
    aspect_degrees: float  # 0=N, 90=E, 180=S, 270=W
    elevation_m: float


class FireDangerClassifier:
    """Classifies FWI values into the standard five-level danger rating."""

    def classify(self, fwi: float) -> FireDanger:
        if fwi < 5.0:
            return FireDanger.LOW
        elif fwi < 12.0:
            return FireDanger.MODERATE
        elif fwi < 20.0:
            return FireDanger.HIGH
        elif fwi < 30.0:
            return FireDanger.VERY_HIGH
        else:
            return FireDanger.EXTREME


class FWISystem:
    """
    Canadian Forest Fire Weather Index System.

    Carry state day-to-day: FFMC, DMC, DC start at NRCan default values.
    Call update() each day with the noon weather observation.
    """

    # NRCan recommended starting values (spring startup)
    def __init__(self, ffmc: float = 85.0, dmc: float = 6.0, dc: float = 15.0) -> None:
        self.ffmc = ffmc
        self.dmc = dmc
        self.dc = dc
        self._classifier = FireDangerClassifier()

    # ------------------------------------------------------------------
    # FFMC
    # ------------------------------------------------------------------
    def _calc_ffmc(self, obs: WeatherObservation) -> tuple[float, float]:
        """Return (new_ffmc, m_final) where m_final is the moisture content used for ISI."""
        ffmc = self.ffmc

        # Previous moisture content
        mo = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)

        # Rain effect on surface fuel moisture
        if obs.precipitation_mm > 0.5:
            rf = obs.precipitation_mm - 0.5
            mo = mo + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
            if mo > 250.0:
                mo = 250.0

        rh = obs.relative_humidity_pct
        temp = obs.temperature_c
        wind = obs.wind_speed_kmh

        Ed = (
            0.942 * (rh**0.679)
            + 11.0 * math.exp((rh - 100.0) / 10.0)
            + 0.18 * (21.1 - temp) * (1.0 - math.exp(-0.115 * rh))
        )
        Ew = (
            0.618 * (rh**0.753)
            + 10.0 * math.exp((rh - 100.0) / 10.0)
            + 0.18 * (21.1 - temp) * (1.0 - math.exp(-0.115 * rh))
        )

        if mo > Ed:
            kd = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * (wind**0.5) * (1.0 - (rh / 100.0) ** 8)
            kd = kd * 0.581 * math.exp(0.0365 * temp)
            m = Ed + (mo - Ed) * (10.0 ** (-kd))
        elif mo < Ew:
            kw = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * (wind**0.5) * (
                1.0 - ((100.0 - rh) / 100.0) ** 8
            )
            kw = kw * 0.581 * math.exp(0.0365 * temp)
            m = Ew - (Ew - mo) * (10.0 ** (-kw))
        else:
            m = mo

        new_ffmc = 59.5 * (250.0 - m) / (147.2 + m)
        new_ffmc = max(0.0, min(101.0, new_ffmc))
        return new_ffmc, m

    # ------------------------------------------------------------------
    # DMC
    # ------------------------------------------------------------------
    def _calc_dmc(self, obs: WeatherObservation) -> float:
        dmc = self.dmc

        # Rain effect
        if obs.precipitation_mm > 1.5:
            re = 0.92 * obs.precipitation_mm - 1.27
            mo = 20.0 + math.exp(5.6348 - dmc / 43.43)
            if dmc <= 33.0:
                b = 100.0 / (0.5 + 0.3 * dmc)
            elif dmc <= 65.0:
                b = 14.0 - 1.3 * math.log(dmc)
            else:
                b = 6.2 * math.log(dmc) - 17.2
            mr = mo + 1000.0 * re / (48.77 + b * re)
            pr = 244.72 - 43.43 * math.log(mr - 20.0) if mr > 20.0 else 0.0
            pr = max(0.0, pr)
        else:
            pr = dmc

        # Day-length adjustment table (NRCan, northern hemisphere)
        Le_table = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0]
        Le = Le_table[obs.month - 1]

        K = max(0.0, 1.894 * (obs.temperature_c + 1.1) * (100.0 - obs.relative_humidity_pct) * Le * 0.0001)
        new_dmc = pr + K
        return max(0.0, new_dmc)

    # ------------------------------------------------------------------
    # DC
    # ------------------------------------------------------------------
    def _calc_dc(self, obs: WeatherObservation) -> float:
        dc = self.dc

        # Seasonal drying factor
        Lf_table = [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6]
        Lf = Lf_table[obs.month - 1]
        pe = max(0.0, 0.36 * (obs.temperature_c + 2.8) + Lf)

        if obs.precipitation_mm > 2.8:
            ra = obs.precipitation_mm - 2.8
            mr = dc - 400.0 * math.log(1.0 + 3.937 * ra / 800.0)
            mr = max(0.0, mr)
            new_dc = mr + pe
        else:
            new_dc = dc + pe

        return max(0.0, new_dc)

    # ------------------------------------------------------------------
    # ISI
    # ------------------------------------------------------------------
    @staticmethod
    def _calc_isi(wind: float, m: float) -> float:
        f_wind = math.exp(0.05039 * wind)
        f_ffmc = 91.9 * math.exp(-0.1386 * m) * (1.0 + m**5.31 / 4.93e7)
        return 0.208 * f_wind * f_ffmc

    # ------------------------------------------------------------------
    # BUI
    # ------------------------------------------------------------------
    @staticmethod
    def _calc_bui(dmc: float, dc: float) -> float:
        if dmc == 0.0:
            return 0.0
        if dmc <= 0.4 * dc:
            bui = 0.8 * dmc * dc / (dmc + 0.4 * dc)
        else:
            bui = dmc - (1.0 - 0.8 * dc / (dmc + 0.4 * dc)) * (0.92 + (0.0114 * dmc) ** 1.7)
        return max(0.0, bui)

    # ------------------------------------------------------------------
    # FWI
    # ------------------------------------------------------------------
    @staticmethod
    def _calc_fwi(isi: float, bui: float) -> float:
        if bui > 80.0:
            fd = 1000.0 / (25.0 + 108.64 * math.exp(-0.023 * bui))
        else:
            fd = 0.626 * bui**0.809 + 2.0
        B = 0.1 * isi * fd
        if B > 1.0:
            fwi = math.exp(2.72 * (0.434 * math.log(B)) ** 0.647)
        else:
            fwi = B
        return fwi

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update(self, obs: WeatherObservation) -> FWIResult:
        """Advance the FWI system by one day and return all indices."""
        new_ffmc, m = self._calc_ffmc(obs)
        new_dmc = self._calc_dmc(obs)
        new_dc = self._calc_dc(obs)

        isi = self._calc_isi(obs.wind_speed_kmh, m)
        bui = self._calc_bui(new_dmc, new_dc)
        fwi = self._calc_fwi(isi, bui)

        # Persist state
        self.ffmc = new_ffmc
        self.dmc = new_dmc
        self.dc = new_dc

        danger = self._classifier.classify(fwi)

        return FWIResult(
            ffmc=new_ffmc,
            dmc=new_dmc,
            dc=new_dc,
            isi=isi,
            bui=bui,
            fwi=fwi,
            danger=danger,
        )


class SpreadRateModel:
    """
    Estimates rate of fire spread (m/min) using FWI indices and terrain attributes.

    Base rates are for each vegetation type at ISI=10 (m/min).
    """

    _BASE_RATES: dict[VegetationType, float] = {
        VegetationType.CONIFER: 3.0,
        VegetationType.MIXED_FOREST: 2.0,
        VegetationType.DECIDUOUS: 1.0,
        VegetationType.SHRUBLAND: 4.0,
        VegetationType.GRASSLAND: 6.0,
        VegetationType.SLASH: 5.0,
    }

    def calculate(self, fwi_result: FWIResult, zone: RiskZone) -> float:
        """Return estimated spread rate in m/min."""
        base_rate = self._BASE_RATES[zone.vegetation] * (fwi_result.isi / 10.0)
        slope_factor = 1.0 + 0.02 * zone.slope_pct
        # South-facing (180°) slopes are drier in N hemisphere → faster spread
        aspect_factor = 1.0 + 0.1 * math.cos(math.radians(zone.aspect_degrees - 180.0))
        return max(0.0, base_rate * slope_factor * aspect_factor)


class BurnAreaEstimator:
    """Estimates burned area using an elliptical fire growth model."""

    def estimate_ha(
        self,
        spread_rate_m_per_min: float,
        duration_hours: float,
        shape_factor: float = 0.4,
    ) -> float:
        """
        Estimate total burned area in hectares.

        Parameters
        ----------
        spread_rate_m_per_min : float
            Head fire spread rate in metres per minute.
        duration_hours : float
            Fire duration in hours.
        shape_factor : float
            Ellipse eccentricity correction (default 0.4 for typical wildfires).
        """
        total_spread_m = spread_rate_m_per_min * 60.0 * duration_hours
        area_m2 = math.pi * (total_spread_m / 2.0) ** 2 * shape_factor
        return area_m2 / 10_000.0
