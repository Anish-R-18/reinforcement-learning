"""
env/hvac_env.py
---------------
Gymnasium environment: Smart Grid-Aware Multi-Room HVAC Optimization.

Observation space  (float32, length = num_rooms*2 + 10)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 Index range          Feature                           Normalization
 [0 : N]              Room temperatures (°C)            (T - temp_center) / temp_scale
 [N : 2N]             Room occupancy   {0, 1}           raw
 [2N]                 Outdoor temperature (°C)          (T - outdoor_center) / outdoor_scale
 [2N+1]               Time of day [0, 1)                step % steps_per_day / steps_per_day
 [2N+2]               Day of week [0, 1]                day_of_week / 6
 [2N+3]               Current electricity price         price / max_price
 [2N+4 : 2N+8]        Price forecast — next 4 steps     price / max_price
 [2N+8]               Solar generation                  solar_kw / panel_capacity_kw
 [2N+9]               Demand-response flag {0, 1}       raw

Action space
~~~~~~~~~~~~
 Discrete(3 ** num_rooms)
 Integer encodes per-room actions in base-3 (room 0 = least significant digit):
   0 = off, 1 = cooling, 2 = heating

Thermal dynamics  (per room, float64 internally)
~~~~~~~~~~~~~~~~
 dT = (Δt_h / C_kWh) × [(T_out - T_room) / R_kW  +  P_hvac_eff_kW]
 τ = R × C  [hours]

Reward function
~~~~~~~~~~~~~~~
 r = r_comfort + r_cost + r_dr + r_solar + r_vacancy
 clipped to [clip_min, clip_max]
"""

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Tuple

import numpy as np
import gymnasium
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulations.occupancy import OccupancySimulator
from simulations.weather import WeatherSimulator
from simulations.pricing import ElectricityPricing
from simulations.solar import SolarGenerator
from utils.helpers import default_config_path, load_config

_PRICE_FORECAST_HORIZON: int = 4


class HVACEnv(gymnasium.Env):
    """
    Multi-room HVAC control environment with smart-grid awareness.

    Parameters
    ----------
    config_path : str, optional
        Path to ``config/config.yaml``.  Uses project default when omitted.
    render_mode : str, optional
        Reserved; pass ``None``.
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    # ------------------------------------------------------------------ #
    #  Construction                                                        #
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        config_path: Optional[str] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode

        # ── Config ──────────────────────────────────────────────────────
        resolved = config_path or str(default_config_path())
        self._cfg: Dict[str, Any] = load_config(resolved)
        self._config_path = resolved

        env_cfg     = self._cfg["environment"]
        hvac_cfg    = self._cfg["hvac"]
        thermal_cfg = self._cfg["thermal"]
        grid_cfg    = self._cfg["grid"]
        reward_cfg  = self._cfg.get("reward", {})
        obs_cfg     = self._cfg.get("observation", {})

        # Environment parameters
        self._num_rooms: int        = int(env_cfg["num_rooms"])
        self._episode_length: int   = int(env_cfg["episode_length"])
        self._timestep_minutes: int = int(env_cfg["timestep_minutes"])
        self._timestep_hours: float = self._timestep_minutes / 60.0
        self._steps_per_day: int    = int(env_cfg.get("steps_per_day", 288))
        self._target_temp: float    = float(env_cfg["target_temp"])
        self._temp_min: float       = float(env_cfg["temp_bounds"]["min"])
        self._temp_max: float       = float(env_cfg["temp_bounds"]["max"])
        self._comfort_band: float   = float(env_cfg.get("comfort_band", 1.5))

        # HVAC parameters
        self._max_power_kw: float = float(hvac_cfg["max_power_per_room"])
        self._cop_cooling: float  = float(hvac_cfg["cop_cooling"])
        self._cop_heating: float  = float(hvac_cfg["cop_heating"])

        # Thermal RC model (kW-scale)
        self._R: float = float(thermal_cfg["R"])  # °C / kW
        self._C: float = float(thermal_cfg["C"])  # kWh / °C

        # Grid parameters
        self._dr_threshold_kw: float = float(grid_cfg["dr_load_threshold_kw"])
        self._max_price: float       = float(grid_cfg["peak_price"])

        # Reward weights (all from config — no magic numbers in code)
        self._cost_weight: float        = float(reward_cfg.get("cost_weight", 0.5))
        self._dr_penalty: float         = float(reward_cfg.get("dr_penalty", 2.0))
        self._solar_bonus_weight: float = float(reward_cfg.get("solar_bonus_weight", 0.1))
        self._vacancy_bonus: float      = float(reward_cfg.get("vacancy_bonus", 0.1))
        self._clip_min: float           = float(reward_cfg.get("clip_min", -10.0))
        self._clip_max: float           = float(reward_cfg.get("clip_max", 10.0))

        # Observation normalization constants (all from config)
        self._temp_center: float         = float(obs_cfg.get("temp_center", 20.0))
        self._temp_scale: float          = float(obs_cfg.get("temp_scale", 10.0))
        self._outdoor_temp_center: float = float(obs_cfg.get("outdoor_temp_center", 20.0))
        self._outdoor_temp_scale: float  = float(obs_cfg.get("outdoor_temp_scale", 20.0))
        self._panel_capacity_kw: float   = float(self._cfg["solar"]["panel_capacity_kw"])

        self._seed: int = int(self._cfg["training"]["seed"])

        # ── Sub-simulators ───────────────────────────────────────────────
        self._weather = WeatherSimulator(
            episode_length=self._episode_length,
            timestep_minutes=self._timestep_minutes,
            seed=self._seed,
        )
        self._occupancy = OccupancySimulator(
            num_rooms=self._num_rooms,
            episode_length=self._episode_length,
            timestep_minutes=self._timestep_minutes,
            seed=self._seed + 1,
        )
        self._pricing = ElectricityPricing(
            config=self._cfg,
            episode_length=self._episode_length,
            timestep_minutes=self._timestep_minutes,
            seed=self._seed + 2,
        )
        self._solar = SolarGenerator(
            config=self._cfg,
            weather=self._weather,
            episode_length=self._episode_length,
            timestep_minutes=self._timestep_minutes,
            seed=self._seed + 3,
        )

        # ── Spaces ───────────────────────────────────────────────────────
        N = self._num_rooms
        obs_dim = N * 2 + 10
        # Normalized obs: most features in roughly [-3, 3] or [0, 1]
        obs_low  = np.full(obs_dim, -np.inf, dtype=np.float32)
        obs_high = np.full(obs_dim, np.inf,  dtype=np.float32)
        # Occupancy, time, day-of-week, flags: bounded [0, 1]
        obs_low[N : 2*N] = 0.0;  obs_high[N : 2*N] = 1.0
        obs_low[2*N+1]   = 0.0;  obs_high[2*N+1]   = 1.0
        obs_low[2*N+2]   = 0.0;  obs_high[2*N+2]   = 1.0
        obs_low[2*N+3 : 2*N+8] = 0.0   # normalized prices >= 0
        obs_low[2*N+8]   = 0.0;  obs_high[2*N+8]   = 1.0   # normalized solar
        obs_low[2*N+9]   = 0.0;  obs_high[2*N+9]   = 1.0   # DR flag

        self.observation_space = spaces.Box(
            low=obs_low, high=obs_high, dtype=np.float32
        )
        self.action_space = spaces.Discrete(3 ** self._num_rooms)

        # ── Episode state ────────────────────────────────────────────────
        self.current_step: int       = 0
        self._day_of_week: int       = 0
        self.room_temps: np.ndarray  = np.full(
            self._num_rooms, self._target_temp, dtype=np.float64
        )
        self.episode_stats: DefaultDict[str, float] = defaultdict(float)

    # ------------------------------------------------------------------ #
    #  Gymnasium API                                                       #
    # ------------------------------------------------------------------ #

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to a fresh episode.

        Parameters
        ----------
        seed : int, optional
            Seeds the base class RNG and all sub-simulators.
        options : dict, optional
            ``day_of_week`` (int 0–6) and ``day_of_year`` (int 1–365).

        Returns
        -------
        obs : np.ndarray  shape (obs_dim,)  float32
        info : dict
        """
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed

        options = options or {}
        self._day_of_week = int(options.get("day_of_week", 0))
        day_of_year       = int(options.get("day_of_year", 90))

        # Reset episode counter and stats
        self.current_step = 0
        self.episode_stats = defaultdict(float)

        # When an explicit seed is provided, reset simulator episode counters
        # so that the same seed always produces the identical trajectory.
        if seed is not None:
            self._weather._episode_count   = 0
            self._occupancy._episode_count = 0
            self._pricing._episode_count   = 0
            self._solar._episode_count     = 0
        # Initialise room temperatures at setpoint with small perturbation
        rng = np.random.default_rng(self._seed)
        self.room_temps = (
            np.full(self._num_rooms, self._target_temp, dtype=np.float64)
            + rng.uniform(-1.0, 1.0, size=self._num_rooms)
        )

        # Reset simulators (weather first — solar depends on its trace)
        self._weather.reset(day_of_year=day_of_year)
        self._occupancy.reset(day_of_week=self._day_of_week)
        self._pricing.reset()
        self._solar.reset()

        obs = self._build_observation()
        return obs, {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one environment timestep.

        Parameters
        ----------
        action : int
            Joint action integer in ``[0, 3**num_rooms)``.

        Returns
        -------
        obs, reward, terminated, truncated, info
        """
        t = self.current_step

        # 1. Decode joint action → per-room action list
        per_room_actions: List[int] = self.decode_action(int(action))

        # 2. Get current simulator readings at step t
        occupancy: np.ndarray = self._occupancy.get_occupancy(t)
        outdoor_temp: float   = self._weather.get_temperature(t)
        price: float          = self._pricing.get_price(t)
        solar_kw: float       = self._solar.get_generation(t)
        dr_active: bool       = self._pricing.is_demand_response(t)

        # 3. Compute HVAC signed thermal effects (kW per room)
        hvac_effects_kw: np.ndarray = self.compute_hvac_effect(per_room_actions)

        # 4. Update room temperatures via thermal model
        self._update_temperatures(hvac_effects_kw, outdoor_temp)

        # 5. Compute energy & grid metrics
        energy_info: Dict[str, Any] = self.compute_energy_consumption(
            per_room_actions, solar_kw, price, dr_active
        )

        # 6. Compute reward (pure — uses current room_temps after update)
        reward: float = self.compute_reward(
            temps=self.room_temps,
            occupancy=occupancy,
            energy_info=energy_info,
        )

        # 7. Build next observation
        self.current_step += 1          # advance before obs so time features update
        obs = self._build_observation()

        # 8. Update episode statistics
        self._update_episode_stats(energy_info, reward)

        # 9. Termination check
        terminated: bool = self.current_step >= self._episode_length
        truncated:  bool = False

        info: Dict[str, Any] = {
            "current_step":  self.current_step,
            "room_temps":    self.room_temps.tolist(),
            "outdoor_temp":  outdoor_temp,
            "occupancy":     occupancy.tolist(),
            "per_room_actions": per_room_actions,
            **energy_info,
            "episode_stats": dict(self.episode_stats),
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> None:
        """No visual rendering implemented."""
        pass

    def close(self) -> None:
        """Release resources."""
        pass

    # ------------------------------------------------------------------ #
    #  Action helpers                                                      #
    # ------------------------------------------------------------------ #

    def decode_action(self, action_int: int) -> List[int]:
        """
        Convert a flat joint-action integer into per-room action codes.

        Uses base-3 encoding: room 0 is the least-significant digit.

        Parameters
        ----------
        action_int : int
            Integer in ``[0, 3**num_rooms)``.

        Returns
        -------
        List[int]
            Per-room actions, length ``num_rooms``, values in ``{0, 1, 2}``.
        """
        per_room: List[int] = []
        remaining = int(action_int)
        for _ in range(self._num_rooms):
            per_room.append(remaining % 3)
            remaining //= 3
        return per_room

    # ------------------------------------------------------------------ #
    #  HVAC physics                                                        #
    # ------------------------------------------------------------------ #

    def compute_hvac_effect(self, actions_per_room: List[int]) -> np.ndarray:
        """
        Compute the signed effective thermal power (kW) for each room.

        - action 0 (off)    → 0 kW
        - action 1 (cool)   → −P_electric_kW × COP_cooling  (removes heat)
        - action 2 (heat)   → +P_electric_kW × COP_heating  (adds heat)

        Returns
        -------
        np.ndarray  shape (num_rooms,)  float64
        """
        effects = np.zeros(self._num_rooms, dtype=np.float64)
        for i, act in enumerate(actions_per_room):
            if act == 1:
                effects[i] = -self._max_power_kw * self._cop_cooling
            elif act == 2:
                effects[i] = +self._max_power_kw * self._cop_heating
        return effects

    # ------------------------------------------------------------------ #
    #  Energy & grid model                                                 #
    # ------------------------------------------------------------------ #

    def compute_energy_consumption(
        self,
        actions_per_room: List[int],
        solar_kw: float,
        price: float,
        dr_active: bool,
    ) -> Dict[str, Any]:
        """
        Compute all energy and grid metrics for one timestep.

        Parameters
        ----------
        actions_per_room : List[int]
            Per-room action codes {0, 1, 2}.
        solar_kw : float
            Solar generation available this timestep (kW).
        price : float
            Current electricity price ($/kWh).
        dr_active : bool
            Whether a demand-response event is active.

        Returns
        -------
        dict with keys:
            hvac_power_kw            np.ndarray (num_rooms,)
            total_hvac_kw            float
            solar_kw                 float
            net_grid_kw              float
            solar_curtailed_kw       float
            energy_cost              float  ($)
            demand_response_violation bool
            price                    float
            dr_active                bool
        """
        hvac_power_kw = np.array(
            [self._max_power_kw if a != 0 else 0.0 for a in actions_per_room],
            dtype=np.float64,
        )
        total_hvac_kw: float      = float(hvac_power_kw.sum())
        net_grid_kw: float        = max(0.0, total_hvac_kw - solar_kw)
        solar_curtailed_kw: float = max(0.0, solar_kw - total_hvac_kw)

        energy_kwh: float  = net_grid_kw * self._timestep_hours
        energy_cost: float = energy_kwh * price

        dr_violation: bool = dr_active and (total_hvac_kw > self._dr_threshold_kw)

        return {
            "hvac_power_kw":             hvac_power_kw,
            "total_hvac_kw":             total_hvac_kw,
            "solar_kw":                  solar_kw,
            "net_grid_kw":               net_grid_kw,
            "solar_curtailed_kw":        solar_curtailed_kw,
            "energy_cost":               energy_cost,
            "demand_response_violation": dr_violation,
            "price":                     price,
            "dr_active":                 dr_active,
        }

    # ------------------------------------------------------------------ #
    #  Reward function (public, pure — no side effects)                   #
    # ------------------------------------------------------------------ #

    def compute_reward(
        self,
        temps: np.ndarray,
        occupancy: np.ndarray,
        energy_info: Dict[str, Any],
    ) -> float:
        """
        Compute the scalar reward for one timestep.

        Five components, all weights from config — no magic numbers:

        1. **Comfort** (occupied rooms only):
           ``r_comfort = −|T_room − T_target|`` per occupied room,
           summed and normalized by ``num_rooms``.

        2. **Energy cost penalty**:
           ``r_cost = −cost_weight × energy_info["energy_cost"]``

        3. **Demand-response penalty**:
           ``r_dr = −dr_penalty``  if DR violation active, else 0.

        4. **Solar utilization bonus**:
           ``r_solar = solar_bonus_weight × solar_kWh_consumed``
           (kWh of solar directly used by HVAC, not curtailed).

        5. **Vacancy efficiency bonus**:
           ``r_vacancy = +vacancy_bonus`` if all rooms unoccupied
           and total HVAC load = 0 kW.

        Total is clipped to ``[clip_min, clip_max]``.

        Parameters
        ----------
        temps : np.ndarray
            Room temperatures (float64), shape ``(num_rooms,)``.
        occupancy : np.ndarray
            Binary per-room occupancy (float32), shape ``(num_rooms,)``.
        energy_info : dict
            Output of ``compute_energy_consumption()``.

        Returns
        -------
        float
            Clipped scalar reward.
        """
        # 1. Comfort reward — only penalise occupied rooms
        r_comfort: float = 0.0
        for i in range(self._num_rooms):
            if occupancy[i] > 0.5:   # occupied
                r_comfort += -abs(float(temps[i]) - self._target_temp)
        r_comfort /= self._num_rooms  # normalize by room count

        # 2. Energy cost penalty
        r_cost: float = -self._cost_weight * float(energy_info["energy_cost"])

        # 3. Demand-response penalty
        r_dr: float = (
            -self._dr_penalty if energy_info["demand_response_violation"] else 0.0
        )

        # 4. Solar utilization bonus — reward kWh actually consumed (not curtailed)
        solar_used_kw: float = float(energy_info["solar_kw"]) - float(
            energy_info["solar_curtailed_kw"]
        )
        solar_used_kwh: float = max(0.0, solar_used_kw) * self._timestep_hours
        r_solar: float = self._solar_bonus_weight * solar_used_kwh

        # 5. Vacancy efficiency bonus
        all_unoccupied: bool = bool(np.all(occupancy < 0.5))
        hvac_off: bool       = float(energy_info["total_hvac_kw"]) == 0.0
        r_vacancy: float     = self._vacancy_bonus if (all_unoccupied and hvac_off) else 0.0

        total = r_comfort + r_cost + r_dr + r_solar + r_vacancy
        return float(np.clip(total, self._clip_min, self._clip_max))

    # ------------------------------------------------------------------ #
    #  Observation builder                                                 #
    # ------------------------------------------------------------------ #

    def _build_observation(self) -> np.ndarray:
        """
        Assemble the normalized flat observation vector.

        All normalization factors come from ``config/config.yaml`` under
        the ``observation`` section — no hardcoded constants.

        Returns
        -------
        np.ndarray  shape ``(num_rooms*2 + 10,)``  dtype float32
        """
        t = min(self.current_step, self._episode_length - 1)
        N = self._num_rooms

        # Simulator readings
        occupancy:    np.ndarray = self._occupancy.get_occupancy(t)
        outdoor_temp: float      = self._weather.get_temperature(t)
        price:        float      = self._pricing.get_price(t)
        price_forecast: np.ndarray = self._pricing.get_price_forecast(
            t, _PRICE_FORECAST_HORIZON
        )
        solar_kw: float = self._solar.get_generation(t)
        dr_flag:  float = float(self._pricing.is_demand_response(t))

        # Normalized features
        norm_temps = (self.room_temps.astype(np.float32) - self._temp_center) / self._temp_scale
        norm_outdoor = float(
            (outdoor_temp - self._outdoor_temp_center) / self._outdoor_temp_scale
        )
        # Time of day: fraction of day elapsed [0, 1)
        time_of_day:  float = float(self.current_step % self._steps_per_day) / self._steps_per_day
        day_of_week:  float = float(self._day_of_week) / 6.0
        norm_price:   float = float(price / self._max_price)
        norm_forecast: np.ndarray = (price_forecast / self._max_price).astype(np.float32)
        norm_solar:   float = float(solar_kw / self._panel_capacity_kw)

        # Assemble in the documented fixed order
        obs = np.empty(N * 2 + 10, dtype=np.float32)
        obs[:N]              = norm_temps                    # normalized room temps
        obs[N : 2*N]         = occupancy                     # binary occupancy
        obs[2*N]             = np.float32(norm_outdoor)      # normalized outdoor temp
        obs[2*N + 1]         = np.float32(time_of_day)       # time of day [0, 1)
        obs[2*N + 2]         = np.float32(day_of_week)       # day of week [0, 1]
        obs[2*N + 3]         = np.float32(norm_price)        # normalized current price
        obs[2*N + 4 : 2*N+8] = norm_forecast                 # normalized 4-step forecast
        obs[2*N + 8]         = np.float32(norm_solar)        # normalized solar
        obs[2*N + 9]         = np.float32(dr_flag)           # DR flag

        # Defensive shape assertion
        assert obs.shape == self.observation_space.shape, (
            f"Observation shape mismatch: got {obs.shape}, "
            f"expected {self.observation_space.shape}"
        )
        return obs

    # ------------------------------------------------------------------ #
    #  Thermal dynamics                                                    #
    # ------------------------------------------------------------------ #

    def _update_temperatures(
        self, hvac_effects_kw: np.ndarray, outdoor_temp: float
    ) -> None:
        """
        Apply Newton's Law of Cooling with HVAC forcing (kW-scale Euler).

        dT = (Δt_h / C) × [(T_out - T_room) / R  +  P_hvac_eff_kW]

        Clips each room to ``[temp_min, temp_max]`` after update.
        All arithmetic is float64.
        """
        for i in range(self._num_rooms):
            passive_flux_kw: float = (outdoor_temp - float(self.room_temps[i])) / self._R
            net_flux_kw: float     = passive_flux_kw + float(hvac_effects_kw[i])
            delta_t: float         = (self._timestep_hours / self._C) * net_flux_kw
            self.room_temps[i] = float(
                np.clip(self.room_temps[i] + delta_t, self._temp_min, self._temp_max)
            )

    # ------------------------------------------------------------------ #
    #  Episode statistics                                                  #
    # ------------------------------------------------------------------ #

    def _update_episode_stats(
        self, energy_info: Dict[str, Any], reward: float
    ) -> None:
        """Accumulate running episode statistics into ``self.episode_stats``."""
        self.episode_stats["cumulative_energy_kwh"] += (
            float(energy_info["net_grid_kw"]) * self._timestep_hours
        )
        self.episode_stats["cumulative_cost"]   += float(energy_info["energy_cost"])
        self.episode_stats["cumulative_reward"] += reward
        self.episode_stats["dr_violations"]     += float(
            energy_info["demand_response_violation"]
        )
        self.episode_stats["solar_kwh"]         += (
            float(energy_info["solar_kw"]) * self._timestep_hours
        )
        self.episode_stats["steps"]             += 1.0

        # Running mean comfort violation (|T - T_target| averaged over rooms)
        mean_dev = float(np.mean(np.abs(self.room_temps - self._target_temp)))
        n = self.episode_stats["steps"]
        prev = self.episode_stats["mean_comfort_deviation"]
        self.episode_stats["mean_comfort_deviation"] += (mean_dev - prev) / n

    # ------------------------------------------------------------------ #
    #  Properties                                                          #
    # ------------------------------------------------------------------ #

    @property
    def num_rooms(self) -> int:
        """Number of rooms."""
        return self._num_rooms

    @property
    def config(self) -> Dict[str, Any]:
        """Full configuration dictionary."""
        return self._cfg
