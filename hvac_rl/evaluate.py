"""
evaluate.py
-----------
Evaluation script comparing trained RL agents against rule-based baselines.

Runs N episodes for each agent/baseline, collects summary metrics, generates
comparative visualisations, and prints a formatted results table.

Usage
-----
    python evaluate.py [--config CONFIG] [--dqn-model PATH] [--ppo-model PATH]
                       [--n-episodes N] [--output-dir DIR]
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env.hvac_env import HVACEnv
from baselines.rule_based import (
    PriceResponsiveController,
    ScheduleController,
    ThermostatController,
)
from utils.helpers import default_config_path, load_config, set_global_seed, ensure_dir
from utils.logger import get_logger
from utils.metrics import aggregate_episode_metrics
from visualization.plots import plot_comparative_metrics

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate and compare HVAC-RL agents."
    )
    parser.add_argument("--config", type=str, default=str(default_config_path()))
    parser.add_argument("--dqn-model", type=str, default=None,
                        help="Path to saved DQN model (without .zip).")
    parser.add_argument("--ppo-model", type=str, default=None,
                        help="Path to saved PPO model (without .zip).")
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--deterministic", action="store_true", default=True)
    return parser.parse_args()


def _run_one_episode(
    env: HVACEnv,
    predict_fn: Callable[[np.ndarray], int],
) -> Dict[str, float]:
    """
    Run one episode using ``predict_fn`` and return summary metrics.

    Parameters
    ----------
    env : HVACEnv
    predict_fn : callable
        Maps observation → integer action.

    Returns
    -------
    Dict[str, float]
    """
    obs, _ = env.reset()
    rewards: List[float] = []
    energy_costs: List[float] = []
    comfort_viols: List[float] = []
    power_demands: List[float] = []

    done = False
    while not done:
        action = predict_fn(obs)
        obs, reward, term, trunc, info = env.step(int(action))
        done = term or trunc
        rewards.append(reward)
        energy_costs.append(float(info.get("energy_cost", 0.0)))
        power_demands.append(float(info.get("total_hvac_kw", 0.0)))
        room_temps = np.array(info.get("room_temps", [22.0]))
        cfg_target = env._target_temp
        comfort_viols.append(float(np.mean(np.abs(room_temps - cfg_target))))

    return aggregate_episode_metrics(rewards, energy_costs, comfort_viols, power_demands)


def evaluate_agent(
    config_path: str,
    n_episodes: int,
    predict_fn: Callable[[np.ndarray], int],
    agent_name: str,
) -> Dict[str, float]:
    """Run ``n_episodes`` and return averaged metrics for one agent."""
    env = HVACEnv(config_path=config_path)
    all_metrics: List[Dict[str, float]] = []
    for ep in range(n_episodes):
        m = _run_one_episode(env, predict_fn)
        all_metrics.append(m)
        logger.debug("  %s ep=%d reward=%.3f", agent_name, ep, m["total_reward"])
    env.close()
    averaged = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
    logger.info("%s → mean_reward=%.4f  mean_cost=%.4f",
                agent_name, averaged["mean_reward"], averaged["total_energy_cost"])
    return averaged


def main() -> None:
    """Run evaluation pipeline."""
    args = parse_args()

    cfg = load_config(args.config)
    n_episodes: int = args.n_episodes or int(cfg["evaluation"]["n_eval_episodes"])
    set_global_seed(int(cfg["training"]["seed"]))

    output_dir = ensure_dir(args.output_dir)
    all_results: Dict[str, Dict[str, float]] = {}

    # ── Rule-based baselines ─────────────────────────────────────────────
    baselines = {
        "Thermostat":       ThermostatController.from_config(args.config),
        "Schedule":         ScheduleController.from_config(args.config),
        "PriceResponsive":  PriceResponsiveController.from_config(args.config),
    }
    for name, ctrl in baselines.items():
        logger.info("Evaluating baseline: %s …", name)
        all_results[name] = evaluate_agent(
            args.config, n_episodes,
            predict_fn=ctrl.predict,
            agent_name=name,
        )

    # ── DQN ─────────────────────────────────────────────────────────────
    if args.dqn_model:
        try:
            from stable_baselines3 import DQN
            env_tmp = HVACEnv(config_path=args.config)
            dqn = DQN.load(args.dqn_model, env=env_tmp)
            env_tmp.close()
            all_results["DQN"] = evaluate_agent(
                args.config, n_episodes,
                predict_fn=lambda obs: int(dqn.predict(obs, deterministic=args.deterministic)[0]),
                agent_name="DQN",
            )
        except Exception as exc:
            logger.warning("Could not evaluate DQN: %s", exc)

    # ── PPO ─────────────────────────────────────────────────────────────
    if args.ppo_model:
        try:
            from stable_baselines3 import PPO
            env_tmp = HVACEnv(config_path=args.config)
            ppo = PPO.load(args.ppo_model, env=env_tmp)
            env_tmp.close()
            all_results["PPO"] = evaluate_agent(
                args.config, n_episodes,
                predict_fn=lambda obs: int(ppo.predict(obs, deterministic=args.deterministic)[0]),
                agent_name="PPO",
            )
        except Exception as exc:
            logger.warning("Could not evaluate PPO: %s", exc)

    # ── Comparative plot ─────────────────────────────────────────────────
    fig = plot_comparative_metrics(
        all_results,
        metric_keys=["mean_reward", "total_energy_cost", "mean_comfort_violation"],
        title="Agent Comparison — HVAC RL Evaluation",
        save_path=str(output_dir / "comparison.png"),
    )
    logger.info("Comparison plot saved → %s/comparison.png", output_dir)

    # ── Print results table ──────────────────────────────────────────────
    print("\n" + "=" * 66)
    print("  EVALUATION RESULTS")
    print("=" * 66)
    print(f"{'Agent':<22} {'MeanReward':>12} {'EnergyCost':>12} {'ComfortViol':>12}")
    print("-" * 66)
    for agent, m in all_results.items():
        print(
            f"{agent:<22}"
            f"{m['mean_reward']:>12.4f}"
            f"{m['total_energy_cost']:>12.4f}"
            f"{m['mean_comfort_violation']:>12.4f}"
        )
    print("=" * 66 + "\n")


if __name__ == "__main__":
    main()
