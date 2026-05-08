"""
baselines/rule_based.py
-----------------------
Rule-based HVAC control baselines for benchmarking against RL agents.

All controllers use the same observation layout as ``HVACEnv``:
  obs[:N]          — room temperatures
  obs[N:2N]        — room occupancy
  obs[2N]          — outdoor temperature
  obs[2N+1]        — time-of-day (normalized 0–1)
  obs[2N+2]        — day-of-week (normalized 0–1)
  obs[2N+3]        — current electricity price
  obs[2N+4:2N+8]   — price forecast (4 steps)
  obs[2N+8]        — solar generation (kW)
  obs[2N+9]        — DR flag

All ``predict()`` methods return a flat joint action integer (matching
``gymnasium.spaces.Discrete(3**num_rooms)``).
"""

from typing import Any, Dict, List, Optional

import numpy as np

from utils.helpers import load_config, default_config_path
from utils.logger import get_logger

logger = get_logger(__name__)


def _encode_action(per_room: List[int]) -> int:
    """Encode per-room actions as a base-3 integer (room 0 = LSB)."""
    result = 0
    for i, a in enumerate(reversed(per_room)):
        result = result * 3 + a
    # Reverse: room 0 is LSB, so build from room N-1 down to 0
    # Re-encode correctly: room 0 is digit 3^0
    result = 0
    for i, a in enumerate(per_room):
        result += a * (3 ** i)
    return result


class ThermostatController:
    """
    Bang-bang thermostat: cool when too hot, heat when too cold, off otherwise.

    Parameters
    ----------
    target_temp : float
        Desired room temperature setpoint (°C).
    deadband : float
        Temperature deadband around setpoint (°C).
    num_rooms : int
        Number of rooms to control.
    """

    def __init__(
        self,
        target_temp: float,
        deadband: float = 1.0,
        num_rooms: int = 4,
    ) -> None:
        self.target_temp = target_temp
        self.deadband = deadband
        self.num_rooms = num_rooms

    @classmethod
    def from_config(cls, config_path: Optional[str] = None) -> "ThermostatController":
        """Construct from project config."""
        cfg = load_config(config_path or str(default_config_path()))
        return cls(
            target_temp=float(cfg["environment"]["target_temp"]),
            num_rooms=int(cfg["environment"]["num_rooms"]),
        )

    def predict(self, obs: np.ndarray) -> int:
        """Return joint action integer from observation."""
        room_temps = obs[: self.num_rooms]
        per_room: List[int] = []
        for temp in room_temps:
            if temp > self.target_temp + self.deadband:
                per_room.append(1)  # cool
            elif temp < self.target_temp - self.deadband:
                per_room.append(2)  # heat
            else:
                per_room.append(0)  # off
        return _encode_action(per_room)


class ScheduleController:
    """
    Pre-programmed setback schedule controller.

    Parameters
    ----------
    target_temp : float
        Daytime comfort setpoint (°C).
    setback_offset : float
        Temperature offset during setback (unoccupied) hours.
    occupied_hours : tuple
        (start_hour, end_hour) defining occupied window.
    num_rooms : int
        Number of rooms.
    """

    def __init__(
        self,
        target_temp: float,
        setback_offset: float = 3.0,
        occupied_hours: tuple = (7, 22),
        num_rooms: int = 4,
    ) -> None:
        self.target_temp = target_temp
        self.setback_offset = setback_offset
        self.occupied_hours = occupied_hours
        self.num_rooms = num_rooms

    @classmethod
    def from_config(cls, config_path: Optional[str] = None) -> "ScheduleController":
        """Construct from project config."""
        cfg = load_config(config_path or str(default_config_path()))
        return cls(
            target_temp=float(cfg["environment"]["target_temp"]),
            num_rooms=int(cfg["environment"]["num_rooms"]),
        )

    def predict(self, obs: np.ndarray) -> int:
        """Return joint action integer from observation."""
        N = self.num_rooms
        time_of_day_norm = float(obs[2 * N + 1])
        hour = time_of_day_norm * 24.0
        in_occupied = self.occupied_hours[0] <= hour < self.occupied_hours[1]
        effective_target = (
            self.target_temp if in_occupied
            else self.target_temp + self.setback_offset
        )
        deadband = 1.0
        room_temps = obs[:N]
        per_room: List[int] = []
        for temp in room_temps:
            if temp > effective_target + deadband:
                per_room.append(1)
            elif temp < effective_target - deadband:
                per_room.append(2)
            else:
                per_room.append(0)
        return _encode_action(per_room)


class PriceResponsiveController:
    """
    Price-aware load-shifting controller.

    Curtails HVAC load during high-price / DR periods; pre-conditions
    rooms in the timestep before peak hours.

    Parameters
    ----------
    target_temp : float
        Comfort setpoint (°C).
    precool_offset : float
        Additional cooling applied before peak (°C).
    num_rooms : int
        Number of rooms.
    peak_price_threshold : float
        Price above which load curtailment engages.
    """

    def __init__(
        self,
        target_temp: float,
        precool_offset: float = 2.0,
        num_rooms: int = 4,
        peak_price_threshold: float = 0.20,
    ) -> None:
        self.target_temp = target_temp
        self.precool_offset = precool_offset
        self.num_rooms = num_rooms
        self.peak_price_threshold = peak_price_threshold

    @classmethod
    def from_config(cls, config_path: Optional[str] = None) -> "PriceResponsiveController":
        """Construct from project config."""
        cfg = load_config(config_path or str(default_config_path()))
        return cls(
            target_temp=float(cfg["environment"]["target_temp"]),
            num_rooms=int(cfg["environment"]["num_rooms"]),
            peak_price_threshold=float(cfg["grid"]["peak_price"]) * 0.8,
        )

    def predict(self, obs: np.ndarray) -> int:
        """Return joint action integer from observation."""
        N = self.num_rooms
        room_temps = obs[:N]
        current_price = float(obs[2 * N + 3])
        dr_flag = float(obs[2 * N + 9]) > 0.5

        high_price = current_price >= self.peak_price_threshold or dr_flag
        deadband = 2.0 if high_price else 1.0
        effective_target = (
            self.target_temp - self.precool_offset if high_price
            else self.target_temp
        )

        per_room: List[int] = []
        for temp in room_temps:
            if not high_price:
                if temp > effective_target + deadband:
                    per_room.append(1)
                elif temp < effective_target - deadband:
                    per_room.append(2)
                else:
                    per_room.append(0)
            else:
                # Curtailment: only heat if critically cold
                per_room.append(2 if temp < self.target_temp - 3.0 else 0)
        return _encode_action(per_room)
