"""
env/__init__.py
---------------
Environment sub-package for the HVAC-RL project.

Registers ``HVACEnv`` with Gymnasium so it can be created with:
    gymnasium.make("HVACEnv-v0")
"""

import gymnasium

from env.hvac_env import HVACEnv  # noqa: F401

# Register the environment once when the package is imported.
# Guard against double-registration if the module is imported multiple times.
if "HVACEnv-v0" not in gymnasium.envs.registry:
    gymnasium.register(
        id="HVACEnv-v0",
        entry_point="env.hvac_env:HVACEnv",
        max_episode_steps=288,  # 24 h at 5-min timesteps
    )
