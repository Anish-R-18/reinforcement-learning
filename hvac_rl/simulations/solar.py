"""
simulations/solar.py
--------------------
Stateful rooftop PV generation simulator.

Model
~~~~~
1. Clear-sky irradiance: half-sine between sunrise (~06:00) and sunset (~19:00),
   peaking at solar noon (~12:30).
2. Cloud-cover factor: sampled per timestep from N(μ=0.75, σ=cloud_std),
   clipped to [0.05, 1.0].  Derived from the same seed as the weather
   simulator so cloud cover is correlated with temperature variation.
3. DC power = irradiance × panel_area × efficiency.
4. AC power = DC × inverter_efficiency, clamped to nameplate capacity.
5. Generation = 0 during night hours (outside [sunrise, sunset]).

The full generation trace is pre-computed on ``reset()`` so that
``get_generation()`` is a pure function of ``timestep``.
"""

from typing import Dict

import numpy as np


class SolarGenerator:
    """
    Simulates rooftop PV generation for one episode.

    Parameters
    ----------
    config : dict
        Must contain a ``solar`` sub-dict with keys:
        ``panel_capacity_kw``, ``efficiency``, ``cloud_cover_noise_std``.
    weather : WeatherSimulator
        A *reset* WeatherSimulator instance; used only to draw cloud-cover
        noise that is correlated with temperature noise.
    episode_length : int
        Number of timesteps per episode.
    timestep_minutes : int
        Duration of each timestep in minutes.
    seed : int
        Base RNG seed.
    """

    _INVERTER_EFFICIENCY: float = 0.96
    _STC_IRRADIANCE: float = 1000.0        # W/m²
    _STC_TEMP: float = 25.0                # °C
    _TEMP_COEFFICIENT: float = -0.0045     # fraction/°C (crystalline Si)

    _SUNRISE_HOUR: float = 6.0
    _SUNSET_HOUR: float = 19.0

    def __init__(
        self,
        config: Dict,
        weather,  # WeatherSimulator — avoid circular import with string hint
        episode_length: int,
        timestep_minutes: int,
        seed: int = 42,
    ) -> None:
        solar_cfg = config["solar"]
        self.panel_capacity_kw: float = float(solar_cfg["panel_capacity_kw"])
        self.efficiency: float = float(solar_cfg["efficiency"])
        self.cloud_std: float = float(solar_cfg.get("cloud_cover_noise_std", 0.15))

        self._weather = weather
        self.episode_length = episode_length
        self.timestep_minutes = timestep_minutes
        self._base_seed = seed
        self._episode_count: int = 0

        # Panel area derived from STC nameplate capacity
        self._panel_area_m2: float = (
            self.panel_capacity_kw * 1000.0
        ) / (self.efficiency * self._STC_IRRADIANCE)

        self._generation_trace: np.ndarray = np.zeros(
            episode_length, dtype=np.float64
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Pre-compute the full episode solar generation trace."""
        rng = np.random.default_rng(self._base_seed + self._episode_count)
        self._episode_count += 1

        # Cloud cover factor per timestep
        cloud_factors = np.clip(
            rng.normal(0.75, self.cloud_std, size=self.episode_length),
            0.05,
            1.0,
        )

        for t in range(self.episode_length):
            total_minutes = t * self.timestep_minutes
            hour_frac = (total_minutes / 60.0) % 24.0

            if hour_frac < self._SUNRISE_HOUR or hour_frac > self._SUNSET_HOUR:
                self._generation_trace[t] = 0.0
                continue

            # Clear-sky irradiance: half-sine, peak at solar noon
            day_frac = (hour_frac - self._SUNRISE_HOUR) / (
                self._SUNSET_HOUR - self._SUNRISE_HOUR
            )
            clear_sky = self._STC_IRRADIANCE * np.sin(np.pi * day_frac)

            # Apply cloud cover
            irradiance = clear_sky * cloud_factors[t]

            # Temperature derating (NOCT approximation)
            outdoor_temp = self._weather.get_temperature(t)
            cell_temp = outdoor_temp + (irradiance / 800.0) * (48.0 - 20.0)
            temp_derate = 1.0 + self._TEMP_COEFFICIENT * (
                cell_temp - self._STC_TEMP
            )
            eff = self.efficiency * max(float(temp_derate), 0.5)

            dc_kw = irradiance * self._panel_area_m2 * eff / 1000.0
            ac_kw = dc_kw * self._INVERTER_EFFICIENCY

            max_ac_kw = self.panel_capacity_kw * self._INVERTER_EFFICIENCY
            self._generation_trace[t] = min(max(ac_kw, 0.0), max_ac_kw)

    def get_generation(self, timestep: int) -> float:
        """
        Return solar AC generation in kW at the given timestep.

        Parameters
        ----------
        timestep : int
            Episode timestep index.

        Returns
        -------
        float
            Solar generation in kW (non-negative).
        """
        return float(self._generation_trace[timestep])
