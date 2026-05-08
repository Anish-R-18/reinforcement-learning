"""
train_dqn.py
------------
Entry point for training a DQN agent on HVACEnv.

Features
~~~~~~~~
- EvalCallback: evaluates the policy every N steps and saves the best model.
- CheckpointCallback: saves checkpoints at regular intervals.
- All hyperparameters from config/config.yaml — no hardcoded values.

Usage
-----
    python train_dqn.py [--config CONFIG] [--timesteps N] [--log-dir DIR]
                        [--save-path PATH] [--eval-freq N]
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

from env.hvac_env import HVACEnv
from agents.dqn_agent import DQNAgent
from utils.helpers import default_config_path, load_config, set_global_seed, ensure_dir
from utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a DQN agent on the Smart Grid HVAC environment."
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
        "--log-dir", type=str, default="logs/dqn",
        help="Directory for TensorBoard logs.",
    )
    parser.add_argument(
        "--save-path", type=str, default="models/dqn_hvac",
        help="Path (without .zip) to save the final model.",
    )
    parser.add_argument(
        "--eval-freq", type=int, default=10000,
        help="Evaluate policy every N environment steps.",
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


def main() -> None:
    """Run DQN training with eval and checkpoint callbacks."""
    args = parse_args()

    cfg = load_config(args.config)
    seed: int = int(cfg["training"]["seed"])
    set_global_seed(seed)

    log_dir = ensure_dir(args.log_dir)
    best_model_dir = ensure_dir(log_dir / "best_model")
    checkpoint_dir = ensure_dir(log_dir / "checkpoints")

    logger.info("Initialising training environment …")
    train_env = HVACEnv(config_path=args.config)

    logger.info("Initialising evaluation environment …")
    eval_env = HVACEnv(config_path=args.config)

    logger.info("Building DQN agent …")
    agent = DQNAgent(env=train_env, config_path=args.config, log_dir=args.log_dir)

    # ── Callbacks ────────────────────────────────────────────────────────
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(log_dir / "eval_logs"),
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(checkpoint_dir),
        name_prefix="dqn_hvac",
        verbose=1,
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    # ── Training ─────────────────────────────────────────────────────────
    total_timesteps: int = args.timesteps or int(cfg["training"]["total_timesteps"])
    logger.info("Starting DQN training for %d timesteps …", total_timesteps)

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

    train_env.close()
    eval_env.close()
    logger.info("DQN training complete.  Final model: %s.zip", save_path)
    logger.info("Best model: %s/best_model.zip", best_model_dir)
    logger.info("TensorBoard: tensorboard --logdir %s", log_dir)


if __name__ == "__main__":
    main()
