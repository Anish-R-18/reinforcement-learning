"""
train_ppo.py
------------
Entry point for training a PPO agent on HVACEnv.

Features
~~~~~~~~
- ``SubprocVecEnv`` for parallel rollout collection (num_envs configurable).
- EvalCallback: evaluates and saves the best model periodically.
- CheckpointCallback: saves checkpoints at regular intervals.
- All hyperparameters from config/config.yaml.

Usage
-----
    python train_ppo.py [--config CONFIG] [--timesteps N] [--num-envs K]
                        [--log-dir DIR] [--save-path PATH]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from env.hvac_env import HVACEnv
from agents.ppo_agent import PPOAgent
from utils.helpers import default_config_path, load_config, set_global_seed, ensure_dir
from utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a PPO agent on the Smart Grid HVAC environment."
    )
    parser.add_argument(
        "--config", type=str, default=str(default_config_path()),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--timesteps", type=int, default=None,
        help="Override total training timesteps from config.",
    )
    parser.add_argument(
        "--num-envs", type=int, default=4,
        help="Number of parallel environments for rollout collection.",
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs/ppo",
        help="Directory for TensorBoard logs.",
    )
    parser.add_argument(
        "--save-path", type=str, default="models/ppo_hvac",
        help="Path (without .zip) to save the final model.",
    )
    parser.add_argument(
        "--eval-freq", type=int, default=10000,
        help="Evaluate policy every N environment steps (per env).",
    )
    parser.add_argument(
        "--n-eval-episodes", type=int, default=5,
        help="Number of episodes per evaluation.",
    )
    parser.add_argument(
        "--checkpoint-freq", type=int, default=50000,
        help="Save a checkpoint every N steps.",
    )
    return parser.parse_args()


def make_env(config_path: str, rank: int, seed: int = 0):
    """Factory for vectorised env creation."""
    def _init():
        env = HVACEnv(config_path=config_path)
        env.reset(seed=seed + rank)
        return env
    return _init


def main() -> None:
    """Run PPO training with vectorised envs, eval, and checkpoint callbacks."""
    args = parse_args()

    cfg = load_config(args.config)
    seed: int = int(cfg["training"]["seed"])
    set_global_seed(seed)

    log_dir = ensure_dir(args.log_dir)
    best_model_dir = ensure_dir(log_dir / "best_model")
    checkpoint_dir = ensure_dir(log_dir / "checkpoints")
    config_path = args.config

    logger.info("Creating %d parallel training environments …", args.num_envs)
    vec_train_env = SubprocVecEnv(
        [make_env(config_path, i, seed) for i in range(args.num_envs)]
    )

    logger.info("Creating evaluation environment …")
    eval_env = HVACEnv(config_path=config_path)

    logger.info("Building PPO agent …")
    agent = PPOAgent(env=vec_train_env, config_path=config_path, log_dir=args.log_dir)

    # ── Callbacks ────────────────────────────────────────────────────────
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(log_dir / "eval_logs"),
        eval_freq=max(args.eval_freq // args.num_envs, 1),
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // args.num_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix="ppo_hvac",
        verbose=1,
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    # ── Training ─────────────────────────────────────────────────────────
    total_timesteps: int = args.timesteps or int(cfg["training"]["total_timesteps"])
    logger.info("Starting PPO training for %d timesteps (%d envs) …",
                total_timesteps, args.num_envs)

    agent.model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=True,
    )

    # ── Save final model ─────────────────────────────────────────────────
    save_path = args.save_path
    ensure_dir(Path(save_path).parent)
    agent.save(save_path)

    vec_train_env.close()
    eval_env.close()
    logger.info("PPO training complete.  Final model: %s.zip", save_path)
    logger.info("Best model: %s/best_model.zip", best_model_dir)
    logger.info("TensorBoard: tensorboard --logdir %s", log_dir)


if __name__ == "__main__":
    main()
