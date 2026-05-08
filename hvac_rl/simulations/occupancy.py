"""
simulations/occupancy.py
------------------------
Stateful, reset-safe occupancy simulator for a multi-room building.

Design
~~~~~~
On ``reset()``, a full-episode deterministic schedule is pre-generated using
the seeded RNG.  All ``get_*`` methods are therefore pure: given the same
timestep after the same ``reset()`` they always return the same value.

Occupancy model
~~~~~~~~~~~~~~~
- Base probability: office-hours pattern (higher 08:00–18:00, lower on weekends).
- Modulated by a room-specific sine wave to add smooth variation.
- Binary signal thresholded from the continuous [0,1] probability.
"""

from typing import Any, Dict

import numpy as np


class OccupancySimulator:
    """
    Simulates per-room binary occupancy over a full episode.

    Parameters
    ----------
    num_rooms : int
        Number of independently modelled rooms.
    episode_length : int
        Number of timesteps in one episode.
    timestep_minutes : int
        Duration of each timestep in minutes.
    seed : int
        Base RNG seed; each ``reset()`` call advances the seed by 1 so
        that successive episodes are different but reproducible.
    """

    # Hourly base-occupancy probabilities (0–23)
    _HOURLY_P: np.ndarray = np.array(
        [
            0.05, 0.04, 0.04, 0.04, 0.05, 0.10,  # 00–05
            0.30, 0.65, 0.80, 0.85, 0.85, 0.82,  # 06–11
            0.78, 0.80, 0.82, 0.80, 0.75, 0.70,  # 12–17
            0.60, 0.50, 0.40, 0.30, 0.18, 0.08,  # 18–23
        ],
        dtype=np.float64,
    )
    _WEEKEND_SCALE: float = 0.35  # scale-down factor for Sat/Sun

    def __init__(
        self,
        num_rooms: int,
        episode_length: int,
        timestep_minutes: int,
        seed: int = 42,
    ) -> None:
        self.num_rooms = num_rooms
        self.episode_length = episode_length
        self.timestep_minutes = timestep_minutes
        self._base_seed = seed
        self._episode_count: int = 0

        # Pre-allocated schedule: shape (episode_length, num_rooms)
        self._schedule: np.ndarray = np.zeros(
            (episode_length, num_rooms), dtype=np.float32
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, day_of_week: int = 0) -> None:
        """
        Generate a fresh occupancy schedule for a new episode.

        Parameters
        ----------
        day_of_week : int
            Starting day (0=Monday … 6=Sunday).  Determines weekend scaling.
        """
        rng = np.random.default_rng(self._base_seed + self._episode_count)
        self._episode_count += 1
        is_weekend = day_of_week >= 5

        # Room-specific phase offsets for sine modulation
        phase_offsets = rng.uniform(0.0, 2.0 * np.pi, size=self.num_rooms)
        # Room-specific amplitude (0.05–0.15 additive noise)
        amplitudes = rng.uniform(0.05, 0.15, size=self.num_rooms)

        for t in range(self.episode_length):
            total_minutes = t * self.timestep_minutes
            hour_frac = (total_minutes / 60.0) % 24.0
            hour_idx = int(hour_frac)

            base_p = self._HOURLY_P[hour_idx]
            if is_weekend:
                base_p *= self._WEEKEND_SCALE

            for room in range(self.num_rooms):
                # Smooth sinusoidal modulation (24-hour period)
                sine_mod = amplitudes[room] * np.sin(
                    2.0 * np.pi * hour_frac / 24.0 + phase_offsets[room]
                )
                p = float(np.clip(base_p + sine_mod, 0.0, 1.0))
                self._schedule[t, room] = float(rng.random() < p)

    def get_occupancy(self, timestep: int) -> np.ndarray:
        """
        Return per-room occupancy at the given timestep.

        Parameters
        ----------
        timestep : int
            Episode timestep index.

        Returns
        -------
        np.ndarray
            Shape ``(num_rooms,)``, dtype ``float32``, values in ``{0.0, 1.0}``.
        """
        return self._schedule[timestep].copy()

    def get_schedule(self) -> Dict[str, Any]:
        """
        Return a summary of the current episode schedule.

        Returns
        -------
        dict
            Keys: ``schedule`` (full array), ``mean_occupancy`` per room.
        """
        return {
            "schedule": self._schedule.copy(),
            "mean_occupancy": self._schedule.mean(axis=0).tolist(),
            "episode": self._episode_count,
        }
