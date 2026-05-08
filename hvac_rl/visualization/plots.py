"""
visualization/plots.py
----------------------
Plotting utilities for HVAC-RL training and evaluation results.

Provides functions to visualise:
- Episode reward curves with rolling statistics.
- Per-room temperature profiles vs. comfort setpoint.
- Energy cost breakdown (HVAC vs. solar offset).
- Action distribution heatmaps.
- Comparative metric bar charts for baseline vs. RL agents.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── Style defaults ───────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
_FIGURE_DPI = 150
_DEFAULT_FIGSIZE = (12, 5)


def plot_reward_curve(
    rewards: Sequence[float],
    window: int = 50,
    title: str = "Episode Reward Curve",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot episode rewards with a rolling mean overlay.

    Parameters
    ----------
    rewards : Sequence[float]
        Per-episode total reward values.
    window : int
        Rolling average window size.
    title : str
        Figure title.
    save_path : str, optional
        If provided, save the figure to this path.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE, dpi=_FIGURE_DPI)
    episodes = np.arange(1, len(rewards) + 1)
    rewards_arr = np.asarray(rewards, dtype=np.float64)

    ax.plot(episodes, rewards_arr, alpha=0.3, linewidth=0.8, label="Episode reward", color="steelblue")

    if len(rewards_arr) >= window:
        rolling = pd.Series(rewards_arr).rolling(window, min_periods=1).mean()
        ax.plot(episodes, rolling, linewidth=2.0, label=f"Rolling mean (w={window})", color="darkorange")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=_FIGURE_DPI)

    return fig


def plot_temperature_profile(
    room_temps: np.ndarray,
    target_temp: float,
    temp_bounds: Dict[str, float],
    timestep_minutes: int = 5,
    title: str = "Room Temperature Profiles",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot per-room temperature trajectories for one episode.

    Parameters
    ----------
    room_temps : np.ndarray
        Array of shape (T, N) — temperature per timestep per room.
    target_temp : float
        Comfort setpoint (°C).
    temp_bounds : dict
        Dict with keys 'min' and 'max'.
    timestep_minutes : int
        Duration of each timestep in minutes.
    title : str
        Figure title.
    save_path : str, optional
        Save path for the figure.

    Returns
    -------
    plt.Figure
    """
    n_steps, n_rooms = room_temps.shape
    hours = np.arange(n_steps) * timestep_minutes / 60.0

    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE, dpi=_FIGURE_DPI)
    palette = sns.color_palette("tab10", n_rooms)

    for room_idx in range(n_rooms):
        ax.plot(hours, room_temps[:, room_idx], label=f"Room {room_idx + 1}", color=palette[room_idx])

    ax.axhline(target_temp, color="green", linestyle="--", linewidth=1.5, label="Setpoint")
    ax.axhline(target_temp + 1.5, color="red", linestyle=":", linewidth=1.0, label="±1.5°C band")
    ax.axhline(target_temp - 1.5, color="red", linestyle=":", linewidth=1.0)
    ax.fill_between(
        hours,
        target_temp - 1.5,
        target_temp + 1.5,
        alpha=0.08,
        color="green",
    )
    ax.set_ylim(temp_bounds["min"] - 1, temp_bounds["max"] + 1)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=_FIGURE_DPI)

    return fig


def plot_energy_breakdown(
    hvac_kw: Sequence[float],
    solar_kw: Sequence[float],
    prices: Sequence[float],
    timestep_minutes: int = 5,
    title: str = "Energy & Cost Breakdown",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Stacked area chart of HVAC demand vs. solar generation with price overlay.

    Parameters
    ----------
    hvac_kw : Sequence[float]
        Per-timestep HVAC power demand (kW).
    solar_kw : Sequence[float]
        Per-timestep solar generation (kW).
    prices : Sequence[float]
        Per-timestep electricity price ($/kWh).
    timestep_minutes : int
        Duration of each timestep in minutes.
    title : str
        Figure title.
    save_path : str, optional
        Save path.

    Returns
    -------
    plt.Figure
    """
    hours = np.arange(len(hvac_kw)) * timestep_minutes / 60.0
    hvac_arr = np.asarray(hvac_kw, dtype=np.float64)
    solar_arr = np.asarray(solar_kw, dtype=np.float64)
    price_arr = np.asarray(prices, dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), dpi=_FIGURE_DPI, sharex=True)

    ax1.fill_between(hours, hvac_arr, alpha=0.7, label="HVAC Demand", color="tomato")
    ax1.fill_between(hours, solar_arr, alpha=0.7, label="Solar Generation", color="gold")
    ax1.set_ylabel("Power (kW)")
    ax1.set_title(title)
    ax1.legend(loc="upper right")

    ax2.step(hours, price_arr, where="post", color="purple", linewidth=1.5)
    ax2.set_xlabel("Hour of Day")
    ax2.set_ylabel("Price ($/kWh)")
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.3f"))

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=_FIGURE_DPI)

    return fig


def plot_action_heatmap(
    actions: np.ndarray,
    timestep_minutes: int = 5,
    title: str = "HVAC Action Heatmap",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Heatmap of per-room HVAC actions over an episode.

    Parameters
    ----------
    actions : np.ndarray
        Integer array of shape (T, N).  Values: 0=off, 1=cool, 2=heat.
    timestep_minutes : int
        Duration of each timestep in minutes.
    title : str
        Figure title.
    save_path : str, optional
        Save path.

    Returns
    -------
    plt.Figure
    """
    n_steps, n_rooms = actions.shape
    hour_labels = [
        f"{int(t * timestep_minutes // 60):02d}:{int(t * timestep_minutes % 60):02d}"
        for t in range(0, n_steps, max(1, n_steps // 24))
    ]
    tick_positions = list(range(0, n_steps, max(1, n_steps // 24)))

    cmap = plt.cm.get_cmap("RdYlGn_r", 3)

    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE, dpi=_FIGURE_DPI)
    img = ax.imshow(
        actions.T,
        aspect="auto",
        cmap=cmap,
        vmin=-0.5,
        vmax=2.5,
        interpolation="nearest",
    )
    cbar = fig.colorbar(img, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Off", "Cool", "Heat"])
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(hour_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_rooms))
    ax.set_yticklabels([f"Room {i + 1}" for i in range(n_rooms)])
    ax.set_title(title)
    ax.set_xlabel("Time")
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=_FIGURE_DPI)

    return fig


def plot_comparative_metrics(
    agent_metrics: Dict[str, Dict[str, float]],
    metric_keys: Optional[List[str]] = None,
    title: str = "Agent Comparison",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side bar chart comparing summary metrics across agents.

    Parameters
    ----------
    agent_metrics : Dict[str, Dict[str, float]]
        Mapping of agent_name → {metric_name: value}.
    metric_keys : list of str, optional
        Metrics to plot.  Defaults to all keys found in the first agent dict.
    title : str
        Figure title.
    save_path : str, optional
        Save path.

    Returns
    -------
    plt.Figure
    """
    if not agent_metrics:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig

    first_agent = next(iter(agent_metrics.values()))
    keys = metric_keys or list(first_agent.keys())

    agent_names = list(agent_metrics.keys())
    x = np.arange(len(keys))
    bar_width = 0.8 / len(agent_names)
    palette = sns.color_palette("muted", len(agent_names))

    fig, ax = plt.subplots(figsize=(max(10, len(keys) * 2), 5), dpi=_FIGURE_DPI)
    for i, (name, metrics) in enumerate(agent_metrics.items()):
        values = [metrics.get(k, 0.0) for k in keys]
        offset = (i - len(agent_names) / 2 + 0.5) * bar_width
        ax.bar(x + offset, values, width=bar_width, label=name, color=palette[i], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=25, ha="right")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=_FIGURE_DPI)

    return fig
