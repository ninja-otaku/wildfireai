"""Phase 1 test suite for wildfireai — FWI system and risk modeling."""

from __future__ import annotations

import math
import pytest

from wildfireai import (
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hot_dry_obs(month: int = 7) -> WeatherObservation:
    """Typical severe fire weather: hot, dry, windy."""
    return WeatherObservation(
        temperature_c=35.0,
        relative_humidity_pct=15.0,
        wind_speed_kmh=50.0,
        precipitation_mm=0.0,
        month=month,
    )


def _wet_obs(month: int = 7) -> WeatherObservation:
    """Heavy rain observation."""
    return WeatherObservation(
        temperature_c=15.0,
        relative_humidity_pct=90.0,
        wind_speed_kmh=5.0,
        precipitation_mm=20.0,
        month=month,
    )


def _mild_obs(month: int = 6) -> WeatherObservation:
    """Mild, calm day."""
    return WeatherObservation(
        temperature_c=20.0,
        relative_humidity_pct=55.0,
        wind_speed_kmh=10.0,
        precipitation_mm=0.0,
        month=month,
    )


def _default_zone(veg: VegetationType = VegetationType.CONIFER) -> RiskZone:
    return RiskZone(
        zone_id="Z001",
        name="Test Zone",
        lat=50.0,
        lon=-120.0,
        vegetation=veg,
        slope_pct=10.0,
        aspect_degrees=180.0,
        elevation_m=500.0,
    )


# ===========================================================================
# TestFireDanger
# ===========================================================================

class TestFireDanger:
    def test_low_value(self):
        assert FireDanger.LOW.value == "LOW"

    def test_moderate_value(self):
        assert FireDanger.MODERATE.value == "MODERATE"

    def test_high_value(self):
        assert FireDanger.HIGH.value == "HIGH"

    def test_very_high_value(self):
        assert FireDanger.VERY_HIGH.value == "VERY_HIGH"

    def test_extreme_value(self):
        assert FireDanger.EXTREME.value == "EXTREME"

    def test_all_five_levels_exist(self):
        levels = list(FireDanger)
        assert len(levels) == 5

    def test_enum_members_are_fire_danger(self):
        for member in FireDanger:
            assert isinstance(member, FireDanger)

    def test_low_is_not_extreme(self):
        assert FireDanger.LOW != FireDanger.EXTREME


# ===========================================================================
# TestWeatherObservation
# ===========================================================================

class TestWeatherObservation:
    def test_field_assignment(self):
        obs = WeatherObservation(
            temperature_c=25.0,
            relative_humidity_pct=40.0,
            wind_speed_kmh=20.0,
            precipitation_mm=0.0,
            month=6,
        )
        assert obs.temperature_c == 25.0
        assert obs.relative_humidity_pct == 40.0
        assert obs.wind_speed_kmh == 20.0
        assert obs.precipitation_mm == 0.0
        assert obs.month == 6

    def test_negative_temperature_allowed(self):
        obs = WeatherObservation(-5.0, 80.0, 10.0, 0.0, 1)
        assert obs.temperature_c == -5.0

    def test_zero_precipitation(self):
        obs = WeatherObservation(20.0, 50.0, 15.0, 0.0, 5)
        assert obs.precipitation_mm == 0.0

    def test_month_december(self):
        obs = WeatherObservation(0.0, 70.0, 5.0, 2.0, 12)
        assert obs.month == 12


# ===========================================================================
# TestFWISystem
# ===========================================================================

class TestFWISystem:
    def test_default_initialization(self):
        fwi = FWISystem()
        assert fwi.ffmc == 85.0
        assert fwi.dmc == 6.0
        assert fwi.dc == 15.0

    def test_custom_initialization(self):
        fwi = FWISystem(ffmc=90.0, dmc=20.0, dc=50.0)
        assert fwi.ffmc == 90.0
        assert fwi.dmc == 20.0
        assert fwi.dc == 50.0

    def test_update_returns_fwi_result(self):
        fwi = FWISystem()
        result = fwi.update(_hot_dry_obs())
        assert isinstance(result, FWIResult)

    def test_hot_dry_conditions_produce_high_fwi(self):
        fwi = FWISystem(ffmc=90.0, dmc=30.0, dc=200.0)
        result = fwi.update(_hot_dry_obs())
        assert result.fwi > 10.0

    def test_rain_reduces_ffmc(self):
        fwi = FWISystem(ffmc=90.0)
        result = fwi.update(_wet_obs())
        assert result.ffmc < 90.0

    def test_rain_reduces_fwi(self):
        fwi_dry = FWISystem(ffmc=90.0, dmc=50.0, dc=300.0)
        fwi_wet = FWISystem(ffmc=90.0, dmc=50.0, dc=300.0)
        dry_result = fwi_dry.update(_hot_dry_obs())
        wet_result = fwi_wet.update(_wet_obs())
        assert dry_result.fwi > wet_result.fwi

    def test_ffmc_stays_in_valid_range(self):
        fwi = FWISystem()
        for _ in range(10):
            result = fwi.update(_hot_dry_obs())
            assert 0.0 <= result.ffmc <= 101.0

    def test_ffmc_stays_in_range_with_rain(self):
        fwi = FWISystem()
        for _ in range(5):
            result = fwi.update(_wet_obs())
            assert 0.0 <= result.ffmc <= 101.0

    def test_state_persists_across_days(self):
        fwi = FWISystem()
        r1 = fwi.update(_hot_dry_obs())
        assert fwi.ffmc == r1.ffmc
        assert fwi.dmc == r1.dmc
        assert fwi.dc == r1.dc

    def test_multiple_hot_days_increase_dc(self):
        fwi = FWISystem()
        dc_values = []
        for _ in range(7):
            result = fwi.update(_hot_dry_obs())
            dc_values.append(result.dc)
        # DC should generally rise over dry days
        assert dc_values[-1] > dc_values[0]

    def test_multiple_days_dmc_increases_dry(self):
        fwi = FWISystem()
        results = [fwi.update(_hot_dry_obs()) for _ in range(5)]
        assert results[-1].dmc >= results[0].dmc

    def test_isi_positive(self):
        fwi = FWISystem()
        result = fwi.update(_hot_dry_obs())
        assert result.isi > 0.0

    def test_bui_nonnegative(self):
        fwi = FWISystem()
        result = fwi.update(_mild_obs())
        assert result.bui >= 0.0

    def test_dmc_nonnegative(self):
        fwi = FWISystem()
        result = fwi.update(_wet_obs())
        assert result.dmc >= 0.0

    def test_dc_nonnegative(self):
        fwi = FWISystem()
        result = fwi.update(_wet_obs())
        assert result.dc >= 0.0

    def test_fwi_nonnegative(self):
        fwi = FWISystem()
        result = fwi.update(_mild_obs())
        assert result.fwi >= 0.0

    def test_danger_level_assigned(self):
        fwi = FWISystem()
        result = fwi.update(_mild_obs())
        assert isinstance(result.danger, FireDanger)

    def test_wind_increases_isi(self):
        fwi_calm = FWISystem()
        fwi_windy = FWISystem()
        calm = WeatherObservation(25.0, 30.0, 5.0, 0.0, 7)
        windy = WeatherObservation(25.0, 30.0, 60.0, 0.0, 7)
        r_calm = fwi_calm.update(calm)
        r_windy = fwi_windy.update(windy)
        assert r_windy.isi > r_calm.isi

    def test_season_january_vs_july(self):
        # January has shorter days (less drying); DMC growth should be lower
        fwi_jan = FWISystem()
        fwi_jul = FWISystem()
        obs_jan = WeatherObservation(20.0, 30.0, 20.0, 0.0, 1)
        obs_jul = WeatherObservation(20.0, 30.0, 20.0, 0.0, 7)
        r_jan = fwi_jan.update(obs_jan)
        r_jul = fwi_jul.update(obs_jul)
        assert r_jul.dmc >= r_jan.dmc


# ===========================================================================
# TestFWIResult
# ===========================================================================

class TestFWIResult:
    def test_field_assignment(self):
        result = FWIResult(
            ffmc=88.5,
            dmc=20.0,
            dc=100.0,
            isi=15.0,
            bui=40.0,
            fwi=25.0,
            danger=FireDanger.VERY_HIGH,
        )
        assert result.ffmc == 88.5
        assert result.dmc == 20.0
        assert result.dc == 100.0
        assert result.isi == 15.0
        assert result.bui == 40.0
        assert result.fwi == 25.0
        assert result.danger == FireDanger.VERY_HIGH

    def test_danger_level_is_fire_danger(self):
        result = FWIResult(85.0, 10.0, 50.0, 5.0, 20.0, 8.0, FireDanger.MODERATE)
        assert isinstance(result.danger, FireDanger)

    def test_can_create_extreme_result(self):
        result = FWIResult(95.0, 80.0, 400.0, 30.0, 120.0, 50.0, FireDanger.EXTREME)
        assert result.danger == FireDanger.EXTREME


# ===========================================================================
# TestFireDangerClassifier
# ===========================================================================

class TestFireDangerClassifier:
    def setup_method(self):
        self.clf = FireDangerClassifier()

    def test_zero_is_low(self):
        assert self.clf.classify(0.0) == FireDanger.LOW

    def test_below_5_is_low(self):
        assert self.clf.classify(4.9) == FireDanger.LOW

    def test_exactly_5_is_moderate(self):
        assert self.clf.classify(5.0) == FireDanger.MODERATE

    def test_midpoint_moderate(self):
        assert self.clf.classify(8.0) == FireDanger.MODERATE

    def test_below_12_is_moderate(self):
        assert self.clf.classify(11.9) == FireDanger.MODERATE

    def test_exactly_12_is_high(self):
        assert self.clf.classify(12.0) == FireDanger.HIGH

    def test_midpoint_high(self):
        assert self.clf.classify(16.0) == FireDanger.HIGH

    def test_below_20_is_high(self):
        assert self.clf.classify(19.9) == FireDanger.HIGH

    def test_exactly_20_is_very_high(self):
        assert self.clf.classify(20.0) == FireDanger.VERY_HIGH

    def test_midpoint_very_high(self):
        assert self.clf.classify(25.0) == FireDanger.VERY_HIGH

    def test_below_30_is_very_high(self):
        assert self.clf.classify(29.9) == FireDanger.VERY_HIGH

    def test_exactly_30_is_extreme(self):
        assert self.clf.classify(30.0) == FireDanger.EXTREME

    def test_high_value_is_extreme(self):
        assert self.clf.classify(100.0) == FireDanger.EXTREME

    def test_large_fwi_is_extreme(self):
        assert self.clf.classify(999.9) == FireDanger.EXTREME


# ===========================================================================
# TestRiskZone
# ===========================================================================

class TestRiskZone:
    def test_field_assignment(self):
        zone = RiskZone(
            zone_id="Z999",
            name="Northern Forest",
            lat=55.0,
            lon=-115.0,
            vegetation=VegetationType.CONIFER,
            slope_pct=15.0,
            aspect_degrees=90.0,
            elevation_m=1200.0,
        )
        assert zone.zone_id == "Z999"
        assert zone.name == "Northern Forest"
        assert zone.lat == 55.0
        assert zone.lon == -115.0
        assert zone.vegetation == VegetationType.CONIFER
        assert zone.slope_pct == 15.0
        assert zone.aspect_degrees == 90.0
        assert zone.elevation_m == 1200.0

    def test_vegetation_conifer(self):
        z = _default_zone(VegetationType.CONIFER)
        assert z.vegetation == VegetationType.CONIFER

    def test_vegetation_mixed_forest(self):
        z = _default_zone(VegetationType.MIXED_FOREST)
        assert z.vegetation == VegetationType.MIXED_FOREST

    def test_vegetation_deciduous(self):
        z = _default_zone(VegetationType.DECIDUOUS)
        assert z.vegetation == VegetationType.DECIDUOUS

    def test_vegetation_shrubland(self):
        z = _default_zone(VegetationType.SHRUBLAND)
        assert z.vegetation == VegetationType.SHRUBLAND

    def test_vegetation_grassland(self):
        z = _default_zone(VegetationType.GRASSLAND)
        assert z.vegetation == VegetationType.GRASSLAND

    def test_vegetation_slash(self):
        z = _default_zone(VegetationType.SLASH)
        assert z.vegetation == VegetationType.SLASH

    def test_all_vegetation_types_constructable(self):
        for veg in VegetationType:
            z = _default_zone(veg)
            assert z.vegetation == veg


# ===========================================================================
# TestSpreadRateModel
# ===========================================================================

class TestSpreadRateModel:
    def setup_method(self):
        self.model = SpreadRateModel()
        self.fwi_sys = FWISystem(ffmc=90.0, dmc=40.0, dc=250.0)
        self.result = self.fwi_sys.update(_hot_dry_obs())

    def test_returns_nonnegative(self):
        zone = _default_zone(VegetationType.CONIFER)
        assert self.model.calculate(self.result, zone) >= 0.0

    def test_grassland_faster_than_conifer(self):
        conifer_zone = _default_zone(VegetationType.CONIFER)
        grass_zone = _default_zone(VegetationType.GRASSLAND)
        r_conifer = self.model.calculate(self.result, conifer_zone)
        r_grass = self.model.calculate(self.result, grass_zone)
        assert r_grass > r_conifer

    def test_grassland_faster_than_deciduous(self):
        grass = _default_zone(VegetationType.GRASSLAND)
        deciduous = _default_zone(VegetationType.DECIDUOUS)
        assert self.model.calculate(self.result, grass) > self.model.calculate(self.result, deciduous)

    def test_slash_faster_than_mixed_forest(self):
        slash = _default_zone(VegetationType.SLASH)
        mixed = _default_zone(VegetationType.MIXED_FOREST)
        assert self.model.calculate(self.result, slash) > self.model.calculate(self.result, mixed)

    def test_high_isi_faster_than_low_isi(self):
        # Craft a low-ISI result manually
        low_isi_result = FWIResult(ffmc=60.0, dmc=10.0, dc=50.0, isi=2.0, bui=15.0, fwi=3.0, danger=FireDanger.LOW)
        high_isi_result = FWIResult(ffmc=95.0, dmc=60.0, dc=300.0, isi=30.0, bui=100.0, fwi=60.0, danger=FireDanger.EXTREME)
        zone = _default_zone(VegetationType.CONIFER)
        assert self.model.calculate(high_isi_result, zone) > self.model.calculate(low_isi_result, zone)

    def test_steep_slope_faster_than_flat(self):
        flat = RiskZone("A", "Flat", 50.0, -120.0, VegetationType.CONIFER, 0.0, 180.0, 500.0)
        steep = RiskZone("B", "Steep", 50.0, -120.0, VegetationType.CONIFER, 40.0, 180.0, 500.0)
        assert self.model.calculate(self.result, steep) > self.model.calculate(self.result, flat)

    def test_south_facing_faster_than_north_facing(self):
        south = RiskZone("S", "South", 50.0, -120.0, VegetationType.CONIFER, 10.0, 180.0, 500.0)
        north = RiskZone("N", "North", 50.0, -120.0, VegetationType.CONIFER, 10.0, 0.0, 500.0)
        assert self.model.calculate(self.result, south) > self.model.calculate(self.result, north)

    def test_zero_isi_gives_zero_spread(self):
        zero_isi = FWIResult(ffmc=0.0, dmc=0.0, dc=0.0, isi=0.0, bui=0.0, fwi=0.0, danger=FireDanger.LOW)
        zone = _default_zone(VegetationType.GRASSLAND)
        assert self.model.calculate(zero_isi, zone) == pytest.approx(0.0)

    def test_spread_scales_with_isi(self):
        r1 = FWIResult(0.0, 0.0, 0.0, 10.0, 0.0, 0.0, FireDanger.LOW)
        r2 = FWIResult(0.0, 0.0, 0.0, 20.0, 0.0, 0.0, FireDanger.LOW)
        zone = _default_zone(VegetationType.CONIFER)
        assert self.model.calculate(r2, zone) == pytest.approx(
            self.model.calculate(r1, zone) * 2.0, rel=1e-6
        )


# ===========================================================================
# TestBurnAreaEstimator
# ===========================================================================

class TestBurnAreaEstimator:
    def setup_method(self):
        self.estimator = BurnAreaEstimator()

    def test_zero_spread_gives_zero_area(self):
        area = self.estimator.estimate_ha(0.0, 4.0)
        assert area == pytest.approx(0.0)

    def test_zero_duration_gives_zero_area(self):
        area = self.estimator.estimate_ha(5.0, 0.0)
        assert area == pytest.approx(0.0)

    def test_positive_values_give_positive_area(self):
        area = self.estimator.estimate_ha(3.0, 2.0)
        assert area > 0.0

    def test_longer_duration_gives_larger_area(self):
        area_2h = self.estimator.estimate_ha(3.0, 2.0)
        area_8h = self.estimator.estimate_ha(3.0, 8.0)
        assert area_8h > area_2h

    def test_faster_spread_gives_larger_area(self):
        area_slow = self.estimator.estimate_ha(1.0, 4.0)
        area_fast = self.estimator.estimate_ha(10.0, 4.0)
        assert area_fast > area_slow

    def test_area_in_hectares_reasonable(self):
        # 5 m/min, 4 hours → 1200 m head spread
        # area = pi * (600)^2 * 0.4 / 10000 ≈ 45 ha
        area = self.estimator.estimate_ha(5.0, 4.0)
        assert area > 10.0  # tens of hectares for a 4-hour head-fire run

    def test_shape_factor_affects_area(self):
        area_default = self.estimator.estimate_ha(5.0, 4.0)
        area_round = self.estimator.estimate_ha(5.0, 4.0, shape_factor=1.0)
        assert area_round > area_default

    def test_manual_calculation(self):
        # spread_rate=2.0 m/min, duration=1.0 h, shape_factor=0.4
        # total_spread_m = 2.0 * 60 * 1.0 = 120 m
        # area_m2 = pi * (60)^2 * 0.4 = pi * 3600 * 0.4
        # area_ha = area_m2 / 10000
        expected = math.pi * (60.0**2) * 0.4 / 10_000.0
        result = self.estimator.estimate_ha(2.0, 1.0, shape_factor=0.4)
        assert result == pytest.approx(expected, rel=1e-9)

    def test_area_quadruples_with_double_duration(self):
        # area scales as duration^2 (through total_spread_m squared)
        area_1h = self.estimator.estimate_ha(5.0, 1.0)
        area_2h = self.estimator.estimate_ha(5.0, 2.0)
        assert area_2h == pytest.approx(4.0 * area_1h, rel=1e-9)
