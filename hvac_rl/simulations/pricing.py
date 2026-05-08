"""
simulations/pricing.py
----------------------
Stateful electricity pricing simulator implementing a three-tier
Time-of-Use (TOU) tariff with stochastic demand-response (DR) events.

Tier structure
~~~~~~~~~~~~~~
- Off-peak  : ``base_price``      outside mid-peak and peak windows.
- Mid-peak  : ``mid_peak_price``  during mid_peak_hours.
- On-peak   : ``peak_price``      during peak_hours (overrides mid-peak).

DR events are triggered stochastically during on-peak hours.
The full price schedule and DR flags are pre-computed on ``reset()``
so that ``get_price()`` and ``get_price_forecast()`` are pure functions.
"""

from typing import Dict

import numpy as np


class ElectricityPricing:
    """
    Time-of-Use electricity pricing with demand-response events.

    Parameters
    ----------
    config : dict
        Must contain a ``grid`` sub-dict with keys:
        ``base_price``, ``mid_peak_price``, ``peak_price``,
        ``peak_hours`` ({start, end}), ``mid_peak_hours`` ({start, end}),
        ``demand_response_probability``.
    episode_length : int
        Number of timesteps per episode.
    timestep_minutes : int
        Duration of each timestep in minutes.
    seed : int
        Base RNG seed.
    """

    def __init__(
        self,
        config: Dict,
        episode_length: int,
        timestep_minutes: int,
        seed: int = 42,
    ) -> None:
        grid = config["grid"]
        self.base_price: float = float(grid["base_price"])
        self.mid_peak_price: float = float(grid["mid_peak_price"])
        self.peak_price: float = float(grid["peak_price"])
        self.peak_start: int = int(grid["peak_hours"]["start"])
        self.peak_end: int = int(grid["peak_hours"]["end"])
        self.mid_peak_start: int = int(grid["mid_peak_hours"]["start"])
        self.mid_peak_end: int = int(grid["mid_peak_hours"]["end"])
        self.dr_probability: float = float(grid["demand_response_probability"])

        self.episode_length = episode_length
        self.timestep_minutes = timestep_minutes
        self._base_seed = seed
        self._episode_count: int = 0

        self._price_trace: np.ndarray = np.full(
            episode_length, self.base_price, dtype=np.float64
        )
        self._dr_trace: np.ndarray = np.zeros(episode_length, dtype=bool)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Pre-compute the full episode price schedule and DR event flags."""
        rng = np.random.default_rng(self._base_seed + self._episode_count)
        self._episode_count += 1

        for t in range(self.episode_length):
            total_minutes = t * self.timestep_minutes
            hour = int((total_minutes // 60) % 24)

            if self.peak_start <= hour < self.peak_end:
                self._price_trace[t] = self.peak_price
                self._dr_trace[t] = rng.random() < self.dr_probability
            elif self.mid_peak_start <= hour < self.mid_peak_end:
                self._price_trace[t] = self.mid_peak_price
                self._dr_trace[t] = False
            else:
                self._price_trace[t] = self.base_price
                self._dr_trace[t] = False

    def get_price(self, timestep: int) -> float:
        """
        Return the electricity price at a specific timestep.

        Parameters
        ----------
        timestep : int
            Episode timestep index.

        Returns
        -------
        float
            Price in $/kWh.
        """
        return float(self._price_trace[timestep])

    def is_demand_response(self, timestep: int) -> bool:
        """
        Return whether a demand-response event is active at ``timestep``.

        Parameters
        ----------
        timestep : int
            Episode timestep index.

        Returns
        -------
        bool
        """
        return bool(self._dr_trace[timestep])

    def get_price_forecast(self, timestep: int, horizon: int) -> np.ndarray:
        """
        Return electricity price forecasts for the next ``horizon`` steps.

        Parameters
        ----------
        timestep : int
            Current episode timestep.
        horizon : int
            Number of future timesteps to forecast.

        Returns
        -------
        np.ndarray
            Shape ``(horizon,)``, dtype ``float32``.
        """
        end = timestep + 1 + horizon
        if end <= self.episode_length:
            forecast = self._price_trace[timestep + 1 : end]
        else:
            available = self._price_trace[timestep + 1 :]
            padding = np.full(
                horizon - len(available),
                self._price_trace[-1],
                dtype=np.float64,
            )
            forecast = np.concatenate([available, padding])
        return forecast.astype(np.float32)
