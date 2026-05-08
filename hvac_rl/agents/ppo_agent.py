"""
agents/ppo_agent.py
-------------------
Proximal Policy Optimization (PPO) agent wrapper for the HVAC-RL project.

The environment exposes ``Discrete(3**num_rooms)`` so PPO is used here
with its standard ``MlpPolicy``.  SB3 PPO handles ``Discrete`` natively.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from utils.helpers import load_config, default_config_path
from utils.logger import get_logger

logger = get_logger(__name__)


class PPOAgent:
    """
    Project-level PPO agent for ``HVACEnv``.

    Parameters
    ----------
    env : gymnasium.Env
        Training environment with a ``Discrete`` action space.
    config_path : str, optional
        Path to the YAML configuration file.
    log_dir : str, optional
        Directory for TensorBoard logs and model checkpoints.
    """

    def __init__(
        self,
        env: gymnasium.Env,
        config_path: Optional[str] = None,
        log_dir: str = "logs/ppo",
    ) -> None:
        cfg = load_config(config_path or str(default_config_path()))
        train_cfg = cfg["training"]

        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._config_path = config_path or str(default_config_path())

        monitored_env = Monitor(env)

        self._model = PPO(
            policy="MlpPolicy",
            env=monitored_env,
            learning_rate=float(train_cfg["learning_rate"]),
            n_steps=int(train_cfg["n_steps"]),
            batch_size=int(train_cfg["batch_size"]),
            gamma=float(train_cfg["gamma"]),
            ent_coef=float(train_cfg["ent_coef"]),
            clip_range=float(train_cfg["clip_range"]),
            n_epochs=int(train_cfg["n_epochs"]),
            seed=int(train_cfg["seed"]),
            device="cpu",  # MlpPolicy is faster on CPU per SB3 recommendation
            tensorboard_log=str(self._log_dir / "tensorboard"),
            verbose=1,
        )
        logger.info(
            "PPOAgent initialised — action space: Discrete(%d).",
            self._model.action_space.n,
        )

    def train(self, total_timesteps: Optional[int] = None) -> None:
        """
        Train the PPO agent.

        Parameters
        ----------
        total_timesteps : int, optional
            Overrides the config value when provided.
        """
        cfg = load_config(self._config_path)
        steps = total_timesteps or int(cfg["training"]["total_timesteps"])
        logger.info("Starting PPO training for %d timesteps.", steps)
        self._model.learn(total_timesteps=steps, progress_bar=True)

    def save(self, path: str) -> None:
        """Save the trained model to disk."""
        self._model.save(path)
        logger.info("PPO model saved to %s", path)

    def load(self, path: str) -> None:
        """Load a previously saved model from disk."""
        self._model = PPO.load(path, env=self._model.get_env())
        logger.info("PPO model loaded from %s", path)

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> np.ndarray:
        """
        Return the action for a given observation.

        Parameters
        ----------
        obs : np.ndarray
            Environment observation.
        deterministic : bool
            Use greedy action when ``True``.

        Returns
        -------
        np.ndarray
            Action scalar or array, compatible with ``HVACEnv.step()``.
        """
        action, _ = self._model.predict(obs, deterministic=deterministic)
        return action

    @property
    def model(self) -> PPO:
        """Underlying SB3 PPO model."""
        return self._model
