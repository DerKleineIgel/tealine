"""Brewing thermodynamics simulation.

Models the physical processes involved in steeping tea:
  - Newton's law of cooling for water temperature decay
  - Arrhenius-kinetics flavour extraction (simplified)
  - Optimal steeping window detection

This is not a joke module. The physics is real, simplified for
practical use but grounded in actual heat-transfer and
extraction-kinetics principles. The goal is to answer:
"if I pour water at X degrees into this cup, what is the temperature
trajectory, and when is the flavour at its best?"

References (conceptual, not code-level):
  - Newton's Law of Cooling: T(t) = T_env + (T0 - T_env) * e^(-kt)
  - Arrhenius equation: k = A * exp(-Ea / (R * T))
  - Tea extraction is diffusion-limited; rate ∝ temperature
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Physical constants
R = 8.314  # J/(mol·K) — universal gas constant

# Sensible defaults for a ceramic teacup in ambient air
DEFAULT_AMBIENT_C = 22.0       # room temperature
DEFAULT_COOLING_K = 0.0035     # cooling constant per second (empirical for ceramic cup)
DEFAULT_VOLUME_ML = 200         # standard cup
DEFAULT_ACTIVATION_ENERGY = 30000  # J/mol — typical for flavour compound extraction
DEFAULT_PRE_EXPONENTIAL = 0.5   # pre-exponential factor (fit to "tastes right" at 90°C)


@dataclass
class BrewSimulation:
    """Result of a brewing simulation.

    Contains the full temperature and extraction curves, plus
    analysis of the optimal steeping window.
    """
    initial_temp_c: float
    ambient_temp_c: float
    steep_seconds: int
    cooling_k: float
    volume_ml: float
    temp_curve: list[tuple[float, float]]   # [(time_s, temp_c), ...]
    extraction_curve: list[tuple[float, float]]  # [(time_s, extraction_fraction), ...]
    optimal_window: tuple[float, float]      # (start_s, end_s) of best extraction
    peak_extraction_time: float              # time of maximum extraction rate
    final_temp: float
    final_extraction: float                  # 0-1, fraction of total extractable flavour

    def summary(self) -> str:
        """Human-readable summary of the simulation."""
        return (
            f"Start: {self.initial_temp_c:.0f}°C → End: {self.final_temp:.0f}°C "
            f"over {self.steep_seconds}s\n"
            f"Extraction: {self.final_extraction*100:.1f}% of total\n"
            f"Peak extraction rate at {self.peak_extraction_time:.0f}s\n"
            f"Optimal window: {self.optimal_window[0]:.0f}s–{self.optimal_window[1]:.0f}s"
        )


def temp_at_time(t: float, t0: float, t_env: float, k: float) -> float:
    """Newton's Law of Cooling: temperature at time t (seconds).

    T(t) = T_env + (T0 - T_env) * e^(-k*t)
    """
    return t_env + (t0 - t_env) * math.exp(-k * t)


def extraction_rate(temp_c: float, ea: float = DEFAULT_ACTIVATION_ENERGY,
                    a: float = DEFAULT_PRE_EXPONENTIAL) -> float:
    """Arrhenius-based extraction rate at a given temperature.

    k = A * exp(-Ea / (R * T))

    Temperature is converted to Kelvin. Higher temp → faster extraction.
    """
    temp_k = temp_c + 273.15
    if temp_k <= 0:
        return 0.0
    return a * math.exp(-ea / (R * temp_k))


def simulate_brew(
    initial_temp_c: float,
    steep_seconds: int = 300,
    ambient_temp_c: float = DEFAULT_AMBIENT_C,
    cooling_k: float = DEFAULT_COOLING_K,
    volume_ml: float = DEFAULT_VOLUME_ML,
    time_step: float = 5.0,
    activation_energy: float = DEFAULT_ACTIVATION_ENERGY,
    pre_exponential: float = DEFAULT_PRE_EXPONENTIAL,
) -> BrewSimulation:
    """Simulate the full brewing process.

    Computes:
      1. Temperature decay curve via Newton's Law of Cooling
      2. Cumulative extraction via numerical integration of Arrhenius rates
      3. Optimal steeping window — the time range where extraction rate
         is within 80% of its peak
      4. Peak extraction time — when the rate of flavour extraction is highest

    The cooling constant k is volume-adjusted: larger volumes cool slower.
    """
    # Adjust cooling constant for volume (larger volume = slower cooling)
    vol_factor = (volume_ml / DEFAULT_VOLUME_ML) ** 0.5
    k_adjusted = cooling_k / vol_factor

    temp_curve: list[tuple[float, float]] = []
    extraction_curve: list[tuple[float, float]] = []
    rates: list[float] = []

    cumulative_extraction = 0.0
    t = 0.0

    while t <= steep_seconds:
        temp = temp_at_time(t, initial_temp_c, ambient_temp_c, k_adjusted)
        rate = extraction_rate(temp, activation_energy, pre_exponential)
        rates.append(rate)

        # Numerical integration (trapezoidal-ish, simplified to forward Euler)
        if t > 0:
            dt = time_step
            cumulative_extraction += rate * dt

        temp_curve.append((t, temp))
        extraction_curve.append((t, cumulative_extraction))
        t += time_step

    # Normalise extraction to [0, 1] — fraction of total extractable flavour
    if cumulative_extraction > 0:
        extraction_curve = [(time, ext / cumulative_extraction) for time, ext in extraction_curve]
    else:
        extraction_curve = [(time, 0.0) for time, _ in extraction_curve]

    # Find peak extraction rate time
    peak_idx = max(range(len(rates)), key=lambda i: rates[i])
    peak_time = peak_idx * time_step

    # Optimal window: where rate is within 80% of peak
    peak_rate = rates[peak_idx]
    threshold = 0.8 * peak_rate
    window_start = 0.0
    window_end = steep_seconds

    for i, rate in enumerate(rates):
        if rate >= threshold:
            window_start = i * time_step
            break
    for i in range(len(rates) - 1, -1, -1):
        if rates[i] >= threshold:
            window_end = i * time_step
            break

    final_temp = temp_curve[-1][1] if temp_curve else initial_temp_c
    final_extraction = extraction_curve[-1][1] if extraction_curve else 0.0

    return BrewSimulation(
        initial_temp_c=initial_temp_c,
        ambient_temp_c=ambient_temp_c,
        steep_seconds=steep_seconds,
        cooling_k=k_adjusted,
        volume_ml=volume_ml,
        temp_curve=temp_curve,
        extraction_curve=extraction_curve,
        optimal_window=(window_start, window_end),
        peak_extraction_time=peak_time,
        final_temp=final_temp,
        final_extraction=final_extraction,
    )


def recommend_brew_params(
    tea_type: str,
    target_extraction: float = 0.85,
    initial_temp_c: float = 95.0,
    ambient_temp_c: float = DEFAULT_AMBIENT_C,
) -> dict[str, Any]:
    """Recommend brewing parameters for a tea type to hit a target extraction.

    Runs simulations at different steeping times and finds the one that
    achieves the target extraction fraction most efficiently.

    Returns a dict with recommended temperature, steep time, and the
    simulation result for verification.
    """
    # Type-based temperature guidance
    type_temps = {
        "green": 75.0,
        "black": 95.0,
        "oolong": 88.0,
        "herbal": 95.0,
        "rooibos": 98.0,
        "white": 80.0,
        "puerh": 95.0,
    }
    recommended_temp = type_temps.get(tea_type.lower(), initial_temp_c)

    # Simulate at the recommended temperature, varying steep time
    best_steep = 0
    best_error = float("inf")
    best_sim: BrewSimulation | None = None

    for steep in range(60, 481, 15):  # 1 min to 8 min, 15s steps
        sim = simulate_brew(
            initial_temp_c=recommended_temp,
            steep_seconds=steep,
            ambient_temp_c=ambient_temp_c,
        )
        error = abs(sim.final_extraction - target_extraction)
        if error < best_error:
            best_error = error
            best_steep = steep
            best_sim = sim

    return {
        "tea_type": tea_type,
        "recommended_temp_c": recommended_temp,
        "recommended_steep_s": best_steep,
        "target_extraction": target_extraction,
        "achieved_extraction": best_sim.final_extraction if best_sim else 0.0,
        "simulation": best_sim.summary() if best_sim else "",
    }
