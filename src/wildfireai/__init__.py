"""wildfireai — Wildfire risk assessment using the Canadian FWI System."""

from wildfireai.core import (
    BurnAreaEstimator,
    FireDanger,
    FireDangerClassifier,
    FWIResult,
    FWISystem,
    RiskZone,
    SpreadRateModel,
    VegetationType,
    WeatherObservation,
)

__all__ = [
    "BurnAreaEstimator",
    "FireDanger",
    "FireDangerClassifier",
    "FWIResult",
    "FWISystem",
    "RiskZone",
    "SpreadRateModel",
    "VegetationType",
    "WeatherObservation",
]

__version__ = "0.1.0"
