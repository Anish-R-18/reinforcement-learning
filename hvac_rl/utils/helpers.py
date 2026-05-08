"""
utils/helpers.py
----------------
General-purpose utility functions shared across the project.
Includes configuration loading, path resolution, and reproducibility helpers.
"""

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def load_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file and return its contents as a nested dict.

    Parameters
    ----------
    path : str
        Absolute or relative path to the YAML config file.

    Returns
    -------
    Dict[str, Any]
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    yaml.YAMLError
        If the file cannot be parsed as valid YAML.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path.resolve()}")

    with open(config_path, "r", encoding="utf-8") as fh:
        config: Dict[str, Any] = yaml.safe_load(fh)

    return config


def get_project_root() -> Path:
    """
    Return the absolute path to the project root (hvac_rl/ directory).

    Returns
    -------
    Path
        Resolved project root directory.
    """
    return Path(__file__).resolve().parent.parent


def default_config_path() -> Path:
    """
    Return the canonical path to config/config.yaml relative to the project root.

    Returns
    -------
    Path
        Absolute path to the default configuration file.
    """
    return get_project_root() / "config" / "config.yaml"


def set_global_seed(seed: int) -> None:
    """
    Set random seeds for Python, NumPy, and PyTorch for reproducibility.

    Parameters
    ----------
    seed : int
        Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # noqa: PLC0415
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str | Path) -> Path:
    """
    Create a directory (and any missing parents) if it does not already exist.

    Parameters
    ----------
    path : str | Path
        Directory path to create.

    Returns
    -------
    Path
        The resolved directory path.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def clip_to_bounds(value: float, low: float, high: float) -> float:
    """
    Clip a scalar value to the closed interval [low, high].

    Parameters
    ----------
    value : float
        The value to clip.
    low : float
        Lower bound (inclusive).
    high : float
        Upper bound (inclusive).

    Returns
    -------
    float
        Clipped value.
    """
    return float(np.clip(value, low, high))


# ---------------------------------------------------------------------------
# Debugging utilities
# ---------------------------------------------------------------------------

def check_observation_bounds(
    obs: np.ndarray,
    obs_space: "gymnasium.spaces.Box",  # type: ignore[name-defined]
    step: int = -1,
) -> None:
    """
    Assert that every element of ``obs`` lies within the ``obs_space`` bounds.

    Parameters
    ----------
    obs : np.ndarray
        Observation array to validate.
    obs_space : gymnasium.spaces.Box
        The environment's observation space.
    step : int, optional
        Episode step number — included in the error message for traceability.

    Raises
    ------
    AssertionError
        If any element is outside bounds, contains NaN, or contains Inf.
    """
    assert obs.dtype == np.float32, (
        f"[step={step}] Observation dtype must be float32, got {obs.dtype}"
    )
    assert obs.shape == obs_space.shape, (
        f"[step={step}] Observation shape {obs.shape} != space shape {obs_space.shape}"
    )
    nan_mask = np.isnan(obs)
    if nan_mask.any():
        bad_idx = np.where(nan_mask)[0].tolist()
        raise AssertionError(
            f"[step={step}] NaN in observation at indices {bad_idx}"
        )
    inf_mask = np.isinf(obs)
    if inf_mask.any():
        bad_idx = np.where(inf_mask)[0].tolist()
        raise AssertionError(
            f"[step={step}] Inf in observation at indices {bad_idx}"
        )
    low  = obs_space.low
    high = obs_space.high
    below = obs < low
    above = obs > high
    if below.any():
        bad = [(i, float(obs[i]), float(low[i])) for i in np.where(below)[0]]
        raise AssertionError(
            f"[step={step}] Observation below lower bound: "
            + ", ".join(f"idx={i} val={v:.4f} low={lo:.4f}" for i, v, lo in bad)
        )
    if above.any():
        bad = [(i, float(obs[i]), float(high[i])) for i in np.where(above)[0]]
        raise AssertionError(
            f"[step={step}] Observation above upper bound: "
            + ", ".join(f"idx={i} val={v:.4f} high={hi:.4f}" for i, v, hi in bad)
        )


def print_step_debug(
    step: int,
    obs: np.ndarray,
    reward: float,
    info: "Dict[str, Any]",  # type: ignore[name-defined]
    num_rooms: int = 4,
) -> None:
    """
    Print a formatted per-step debug summary to stdout.

    Parameters
    ----------
    step : int
        Current episode timestep.
    obs : np.ndarray
        Observation array from the environment.
    reward : float
        Scalar reward received.
    info : dict
        Info dict from ``env.step()``.
    num_rooms : int
        Number of rooms (used to parse ``obs`` indices).
    """
    N = num_rooms
    room_temps_norm = obs[:N]
    occupancy       = obs[N : 2*N]
    outdoor_norm    = float(obs[2*N])
    tod             = float(obs[2*N + 1])
    price_norm      = float(obs[2*N + 3])
    solar_norm      = float(obs[2*N + 8])
    dr_flag         = float(obs[2*N + 9])

    sep = "─" * 60
    print(sep)
    print(f"  Step {step:>4d}  |  Reward: {reward:+.4f}")
    print(sep)
    print(f"  Time of day : {tod * 24:.1f}h  DR: {'YES' if dr_flag > 0.5 else 'no'}")
    print(f"  Outdoor T   : {outdoor_norm:+.3f} (normalized)")
    print(f"  Price       : {price_norm:.3f} (normalized)  Solar: {solar_norm:.3f}")
    print(f"  Room temps  : {[f'{v:+.3f}' for v in room_temps_norm]}  (normalized)")
    print(f"  Occupancy   : {[int(v) for v in occupancy]}")
    if "energy_cost" in info:
        print(f"  Energy cost : ${info['energy_cost']:.5f}  "
              f"HVAC: {info.get('total_hvac_kw', 0):.2f} kW  "
              f"Net grid: {info.get('net_grid_kw', 0):.2f} kW")
    if "demand_response_violation" in info:
        print(f"  DR violation: {info['demand_response_violation']}")
    print(sep)


def validate_env(env: "gymnasium.Env", n_episodes: int = 3) -> None:  # type: ignore[name-defined]
    """
    Run ``n_episodes`` of random-action rollouts and validate every step.

    Checks performed at each step:
    - Observation has no NaN or Inf values.
    - Observation lies within ``env.observation_space`` bounds.
    - Reward is a finite scalar (no NaN / Inf).
    - ``info`` dict contains the expected energy keys.

    Parameters
    ----------
    env : gymnasium.Env
        The environment to validate.
    n_episodes : int
        Number of full episodes to run (default: 3).

    Raises
    ------
    AssertionError
        On the first anomaly detected, with a descriptive message.
    """
    import logging  # local import to avoid circular issues at module load
    logger = logging.getLogger(__name__)

    required_info_keys = {
        "energy_cost", "total_hvac_kw", "solar_kw",
        "net_grid_kw", "demand_response_violation",
    }

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep * 137)

        assert obs.dtype == np.float32, (
            f"Episode {ep}: reset() obs dtype must be float32, got {obs.dtype}"
        )
        assert not np.any(np.isnan(obs)), f"Episode {ep}: NaN in reset() observation"
        assert not np.any(np.isinf(obs)), f"Episode {ep}: Inf in reset() observation"

        done = False
        step = 0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # --- Observation checks ---
            check_observation_bounds(obs, env.observation_space, step=step)

            # --- Reward checks ---
            assert np.isfinite(reward), (
                f"Episode {ep} step {step}: reward is not finite: {reward}"
            )

            # --- Info dict checks ---
            missing = required_info_keys - set(info.keys())
            assert not missing, (
                f"Episode {ep} step {step}: info dict missing keys: {missing}"
            )

            step += 1

        logger.info(
            "validate_env: episode %d/%d passed (%d steps, total_reward=%.3f)",
            ep + 1, n_episodes, step,
            info.get("episode_stats", {}).get("cumulative_reward", float("nan")),
        )

    logger.info("validate_env: all %d episodes passed — environment is valid.", n_episodes)
