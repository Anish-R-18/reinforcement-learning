"""
agents/dqn_agent.py
-------------------
Deep Q-Network (DQN) agent wrapper for the HVAC-RL project.

The environment now exposes a ``Discrete(3**num_rooms)`` action space,
so no action-space wrapping is required — SB3's DQN works directly.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import gymnasium
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from utils.helpers import load_config, default_config_path
from utils.logger import get_logger

logger = get_logger(__name__)


class DQNAgent:
    """
    Project-level DQN agent for ``HVACEnv``.

    Parameters
    ----------
    env : gymnasium.Env
        Training environment with a ``Discrete`` action space.
    config_path : str, optional
        Path to the YAML config file.
    log_dir : str, optional
        Directory for TensorBoard logs and saved models.
    """

    def __init__(
        self,
        env: gymnasium.Env,
        config_path: Optional[str] = None,
        log_dir: str = "logs/dqn",
    ) -> None:
        cfg = load_config(config_path or str(default_config_path()))
        train_cfg = cfg["training"]

        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._config_path = config_path or str(default_config_path())

        monitored_env = Monitor(env)

        self._model = DQN(
            policy="MlpPolicy",
            env=monitored_env,
            learning_rate=float(train_cfg["learning_rate"]),
            buffer_size=int(train_cfg["buffer_size"]),
            batch_size=int(train_cfg["batch_size"]),
            gamma=float(train_cfg["gamma"]),
            learning_starts=int(train_cfg["learning_starts"]),
            target_update_interval=int(train_cfg["target_update_interval"]),
            exploration_fraction=float(train_cfg["exploration_fraction"]),
            exploration_final_eps=float(train_cfg["exploration_final_eps"]),
            seed=int(train_cfg["seed"]),
            tensorboard_log=str(self._log_dir / "tensorboard"),
            verbose=1,
        )
        logger.info(
            "DQNAgent initialised — action space: Discrete(%d).",
            self._model.action_space.n,
        )

    def train(self, total_timesteps: Optional[int] = None) -> None:
        """
        Train the DQN agent.

        Parameters
        ----------
        total_timesteps : int, optional
            Overrides the config value when provided.
        """
        cfg = load_config(self._config_path)
        steps = total_timesteps or int(cfg["training"]["total_timesteps"])
        logger.info("Starting DQN training for %d timesteps.", steps)
        self._model.learn(total_timesteps=steps, progress_bar=True)

    def save(self, path: str) -> None:
        """Save the trained model to disk."""
        self._model.save(path)
        logger.info("DQN model saved to %s", path)

    def load(self, path: str) -> None:
        """Load a previously saved model from disk."""
        self._model = DQN.load(path, env=self._model.get_env())
        logger.info("DQN model loaded from %s", path)

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> np.ndarray:
        """
        Return the greedy (or stochastic) action for an observation.

        Parameters
        ----------
        obs : np.ndarray
            Environment observation.
        deterministic : bool
            Use greedy action when ``True``.

        Returns
        -------
        np.ndarray
            Action array, shape ``(1,)`` or scalar.
        """
        action, _ = self._model.predict(obs, deterministic=deterministic)
        return action

    @property
    def model(self) -> DQN:
        """Underlying SB3 DQN model."""
        return self._model
