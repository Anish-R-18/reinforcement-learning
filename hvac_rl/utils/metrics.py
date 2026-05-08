"""
utils/metrics.py
----------------
Performance metrics computation for HVAC-RL evaluation.
Provides functions to compute energy cost, thermal comfort, and
demand-response compliance from episode trajectory data.
"""

from typing import Dict, List

import numpy as np


def compute_energy_cost(
    power_kw_sequence: List[float],
    price_per_kwh_sequence: List[float],
    timestep_hours: float,
) -> float:
    """
    Compute the total electricity cost over an episode.

    Parameters
    ----------
    power_kw_sequence : List[float]
        Power consumption (kW) at each timestep.
    price_per_kwh_sequence : List[float]
        Electricity price ($/kWh) at each timestep.
    timestep_hours : float
        Duration of each timestep in hours.

    Returns
    -------
    float
        Total energy cost in dollars.
    """
    power_arr = np.asarray(power_kw_sequence, dtype=np.float64)
    price_arr = np.asarray(price_per_kwh_sequence, dtype=np.float64)
    energy_kwh = power_arr * timestep_hours
    return float(np.sum(energy_kwh * price_arr))


def compute_comfort_violation(
    room_temps: np.ndarray,
    target_temp: float,
    tolerance: float = 1.5,
) -> float:
    """
    Compute the mean absolute temperature deviation beyond the comfort tolerance.

    Parameters
    ----------
    room_temps : np.ndarray
        Array of shape (T, N) — temperature readings per timestep per room.
    target_temp : float
        Desired setpoint temperature in Celsius.
    tolerance : float
        Acceptable deviation from setpoint (degrees Celsius).

    Returns
    -------
    float
        Mean comfort violation (degrees) across all rooms and timesteps.
    """
    deviation = np.abs(room_temps - target_temp)
    violation = np.maximum(0.0, deviation - tolerance)
    return float(np.mean(violation))


def compute_peak_demand(power_kw_sequence: List[float]) -> float:
    """
    Return the maximum instantaneous power draw over an episode.

    Parameters
    ----------
    power_kw_sequence : List[float]
        Power consumption (kW) at each timestep.

    Returns
    -------
    float
        Peak power demand in kW.
    """
    return float(np.max(power_kw_sequence)) if power_kw_sequence else 0.0


def compute_solar_self_consumption(
    solar_generation_kw: List[float],
    hvac_demand_kw: List[float],
    timestep_hours: float,
) -> float:
    """
    Compute the fraction of solar generation consumed directly by the HVAC system.

    Parameters
    ----------
    solar_generation_kw : List[float]
        Solar power generated at each timestep (kW).
    hvac_demand_kw : List[float]
        HVAC power consumed at each timestep (kW).
    timestep_hours : float
        Duration of each timestep in hours.

    Returns
    -------
    float
        Self-consumption ratio in [0, 1].  Returns 0.0 if no solar is generated.
    """
    solar_arr = np.asarray(solar_generation_kw, dtype=np.float64)
    demand_arr = np.asarray(hvac_demand_kw, dtype=np.float64)

    total_solar = float(np.sum(solar_arr * timestep_hours))
    if total_solar <= 0.0:
        return 0.0

    self_consumed = float(np.sum(np.minimum(solar_arr, demand_arr) * timestep_hours))
    return min(self_consumed / total_solar, 1.0)


def aggregate_episode_metrics(
    rewards: List[float],
    energy_costs: List[float],
    comfort_violations: List[float],
    peak_demands: List[float],
) -> Dict[str, float]:
    """
    Aggregate per-step scalar metrics into a summary dict for an episode.

    Parameters
    ----------
    rewards : List[float]
        Per-step rewards.
    energy_costs : List[float]
        Per-step energy costs (dollars).
    comfort_violations : List[float]
        Per-step comfort violation values (degrees).
    peak_demands : List[float]
        Per-step HVAC power demands (kW).

    Returns
    -------
    Dict[str, float]
        Summary statistics dictionary.
    """
    return {
        "total_reward": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)),
        "total_energy_cost": float(np.sum(energy_costs)),
        "mean_comfort_violation": float(np.mean(comfort_violations)),
        "peak_demand_kw": float(np.max(peak_demands)) if peak_demands else 0.0,
    }
