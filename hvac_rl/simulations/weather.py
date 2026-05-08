"""
simulations/weather.py
----------------------
Stateful outdoor temperature simulator for a single episode.

Model
~~~~~
T(t) = T_base_seasonal + A_daily * cos(2π(t_hours - 14) / 24) + ε

- ``T_base_seasonal``: configurable base temperature (°C).
- ``A_daily``: daily swing amplitude (°C), generated fresh each episode.
- Peak at 14:00, trough at 02:00.
- ``ε ~ N(0, σ²)`` per-step Gaussian noise.

On ``reset()`` the full episode temperature trace is pre-computed so that
``get_temperature()`` and ``get_forecast()`` are pure functions.
"""

from typing import Optional

import numpy as np


class WeatherSimulator:
    """
    Generates and serves outdoor temperature profiles for one episode.

    Parameters
    ----------
    episode_length : int
        Number of timesteps per episode.
    timestep_minutes : int
        Duration of each timestep in minutes.
    seed : int
        Base RNG seed; increments each episode for variety.
    base_temp : float
        Seasonal mean temperature (°C).
    daily_amplitude : float
        Half-swing of the daily temperature cycle (°C).
    noise_std : float
        Standard deviation of per-step Gaussian noise (°C).
    """

    def __init__(
        self,
        episode_length: int,
        timestep_minutes: int,
        seed: int = 42,
        base_temp: float = 18.0,
        daily_amplitude: float = 7.0,
        noise_std: float = 0.8,
    ) -> None:
        self.episode_length = episode_length
        self.timestep_minutes = timestep_minutes
        self._base_seed = seed
        self._episode_count: int = 0

        self.base_temp = base_temp
        self.daily_amplitude = daily_amplitude
        self.noise_std = noise_std

        # Pre-allocated temperature trace (float64 internally)
        self._trace: np.ndarray = np.zeros(episode_length, dtype=np.float64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, day_of_year: int = 90) -> None:
        """
        Generate a fresh temperature trace for a new episode.

        Parameters
        ----------
        day_of_year : int
            Day of year (1–365) for seasonal adjustment.
        """
        rng = np.random.default_rng(self._base_seed + self._episode_count)
        self._episode_count += 1

        # Seasonal base shift: warmest ~July 1 (day 182)
        seasonal_shift = 8.0 * np.sin(
            2.0 * np.pi * (day_of_year - 80) / 365.0
        )
        effective_base = self.base_temp + seasonal_shift

        # Per-episode amplitude variation ±1 °C
        amplitude = self.daily_amplitude + rng.uniform(-1.0, 1.0)

        noise = rng.normal(0.0, self.noise_std, size=self.episode_length)

        for t in range(self.episode_length):
            total_minutes = t * self.timestep_minutes
            hour_frac = (total_minutes / 60.0) % 24.0
            # Cosine: peak at 14:00, trough at 02:00
            self._trace[t] = (
                effective_base
                - amplitude * np.cos(2.0 * np.pi * (hour_frac - 14.0) / 24.0)
                + noise[t]
            )

    def get_temperature(self, timestep: int) -> float:
        """
        Return the outdoor temperature at a specific timestep.

        Parameters
        ----------
        timestep : int
            Episode timestep index.

        Returns
        -------
        float
            Outdoor temperature in °C.
        """
        return float(self._trace[timestep])

    def get_forecast(self, timestep: int, horizon: int) -> np.ndarray:
        """
        Return a temperature forecast for the next ``horizon`` timesteps.

        If the horizon extends beyond the episode, the final value is repeated.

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
            forecast = self._trace[timestep + 1 : end]
        else:
            available = self._trace[timestep + 1 :]
            padding = np.full(
                horizon - len(available),
                self._trace[-1],
                dtype=np.float64,
            )
            forecast = np.concatenate([available, padding])
        return forecast.astype(np.float32)
