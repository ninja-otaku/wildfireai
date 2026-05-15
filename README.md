# wildfireai

Wildfire risk assessment using the Canadian Forest Fire Weather Index (FWI) System.

## Overview

`wildfireai` implements the Canadian Forest Fire Weather Index System — the internationally adopted standard for quantifying fire weather conditions — plus additional terrain-aware risk modeling components for estimating fire spread rate and potential burn area.

## Features

- **Full FWI System**: FFMC, DMC, DC, ISI, BUI, and FWI calculations following official NRCan methodology
- **Fire Danger Classification**: Five-level danger rating (LOW to EXTREME)
- **Terrain-Aware Spread Rate Modeling**: Accounts for vegetation type, slope, and aspect
- **Burn Area Estimation**: Elliptical fire growth model
- **Risk Zone Management**: Named geographic zones with full physical attributes

## Installation

```bash
pip install wildfireai
```

For visualization support:

```bash
pip install "wildfireai[full]"
```

## Quick Start

```python
from wildfireai import FWISystem, WeatherObservation, SpreadRateModel, BurnAreaEstimator, RiskZone, VegetationType

# Initialize FWI system with NRCan default starting values
fwi = FWISystem()

# Feed noon weather observation
obs = WeatherObservation(
    temperature_c=32.0,
    relative_humidity_pct=25.0,
    wind_speed_kmh=40.0,
    precipitation_mm=0.0,
    month=7,
)

result = fwi.update(obs)
print(f"FWI: {result.fwi:.1f}  Danger: {result.danger.name}")

# Estimate fire spread for a zone
zone = RiskZone(
    zone_id="Z001",
    name="Whistler Slopes",
    lat=50.12,
    lon=-122.95,
    vegetation=VegetationType.CONIFER,
    slope_pct=20.0,
    aspect_degrees=180.0,
    elevation_m=900.0,
)

spread = SpreadRateModel().calculate(result, zone)
area = BurnAreaEstimator().estimate_ha(spread, duration_hours=4.0)
print(f"Spread: {spread:.2f} m/min  |  4-hr area: {area:.1f} ha")
```

## FWI System Background

The Canadian Forest Fire Weather Index System uses four noon weather inputs — temperature, relative humidity, wind speed, and 24-hour precipitation — to produce six outputs:

| Code | Name | Description |
|------|------|-------------|
| FFMC | Fine Fuel Moisture Code | Moisture of surface litter; drives ignition probability |
| DMC | Duff Moisture Code | Moisture of loosely-compacted organic layers |
| DC | Drought Code | Moisture of deep, compacted organic layers |
| ISI | Initial Spread Index | Fire spread potential from wind + FFMC |
| BUI | Buildup Index | Fuel availability from DMC + DC |
| FWI | Fire Weather Index | Overall fire intensity from ISI + BUI |

Reference: [Natural Resources Canada — FWI System](https://cwfis.cfs.nrcan.gc.ca/background/summary/fwi)

## License

Apache-2.0
