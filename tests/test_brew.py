"""Tests for the brewing thermodynamics module."""

import math
import pytest

from tealine.brew import (
    temp_at_time, extraction_rate, simulate_brew, recommend_brew_params,
    BrewSimulation, DEFAULT_AMBIENT_C, R,
)


class TestNewtonCooling:
    def test_initial_temp(self):
        """At t=0, temperature should equal initial temperature."""
        assert temp_at_time(0, 95, 22, 0.0035) == pytest.approx(95)

    def test_approaches_ambient(self):
        """At large t, temperature should approach ambient."""
        temp = temp_at_time(100000, 95, 22, 0.0035)
        assert temp == pytest.approx(22, abs=0.1)

    def temp_decreases_monotonically(self):
        """Temperature should only decrease over time."""
        temps = [temp_at_time(t, 95, 22, 0.0035) for t in range(0, 600, 30)]
        for i in range(1, len(temps)):
            assert temps[i] <= temps[i-1]

    def test_higher_k_cools_faster(self):
        """A larger cooling constant should result in lower temperature at the same time."""
        temp_slow = temp_at_time(300, 95, 22, 0.001)
        temp_fast = temp_at_time(300, 95, 22, 0.01)
        assert temp_fast < temp_slow


class TestExtractionRate:
    def test_higher_temp_higher_rate(self):
        """Extraction rate should increase with temperature."""
        rate_cold = extraction_rate(40)
        rate_hot = extraction_rate(95)
        assert rate_hot > rate_cold

    def test_zero_kelvin_zero_rate(self):
        """At 0K (-273.15°C), rate should be essentially zero."""
        rate = extraction_rate(-273.15)
        assert rate < 1e-10

    def test_rate_is_positive(self):
        """Extraction rate should always be positive at reasonable temperatures."""
        for temp in [20, 40, 60, 80, 100]:
            assert extraction_rate(temp) > 0


class TestSimulateBrew:
    def test_returns_simulation(self):
        sim = simulate_brew(95, steep_seconds=300)
        assert isinstance(sim, BrewSimulation)

    def test_temp_curve_length(self):
        sim = simulate_brew(95, steep_seconds=300, time_step=5)
        # 0, 5, 10, ..., 300 = 61 points
        assert len(sim.temp_curve) == 61

    def temp_curve_starts_at_initial(self):
        sim = simulate_brew(95, steep_seconds=300)
        assert sim.temp_curve[0][1] == pytest.approx(95)

    def test_final_temp_below_initial(self):
        sim = simulate_brew(95, steep_seconds=600)
        assert sim.final_temp < sim.initial_temp_c

    def test_extraction_is_normalised(self):
        """Final extraction should be 1.0 (100% of total)."""
        sim = simulate_brew(95, steep_seconds=300)
        assert sim.final_extraction == pytest.approx(1.0)

    def test_optimal_window_within_range(self):
        sim = simulate_brew(95, steep_seconds=300)
        start, end = sim.optimal_window
        assert 0 <= start <= end <= 300

    def test_peak_time_within_range(self):
        sim = simulate_brew(95, steep_seconds=300)
        assert 0 <= sim.peak_extraction_time <= 300

    def test_larger_volume_cools_slower(self):
        """Larger volume should have slower cooling (lower effective k)."""
        sim_small = simulate_brew(95, steep_seconds=300, volume_ml=100)
        sim_large = simulate_brew(95, steep_seconds=300, volume_ml=500)
        assert sim_large.cooling_k < sim_small.cooling_k
        # And the large cup should be hotter at the end
        assert sim_large.final_temp > sim_small.final_temp

    def test_summary_is_string(self):
        sim = simulate_brew(95, steep_seconds=300)
        assert isinstance(sim.summary(), str)
        assert "°C" in sim.summary()


class TestRecommendBrew:
    def test_green_tea_lower_temp(self):
        result = recommend_brew_params("green")
        assert result["recommended_temp_c"] == 75

    def test_black_tea_high_temp(self):
        result = recommend_brew_params("black")
        assert result["recommended_temp_c"] == 95

    def test_rooibos_highest_temp(self):
        result = recommend_brew_params("rooibos")
        assert result["recommended_temp_c"] == 98

    def test_achieves_target_extraction(self):
        result = recommend_brew_params("black", target_extraction=0.85)
        # Should be reasonably close to target (the search finds the nearest)
        assert abs(result["achieved_extraction"] - 0.85) < 0.2

    def test_returns_simulation_string(self):
        result = recommend_brew_params("green")
        assert isinstance(result["simulation"], str)
        assert len(result["simulation"]) > 0
