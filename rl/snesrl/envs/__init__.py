from gymnasium.envs.registration import register

from .iss_env import ISSEnv, RewardConfig, action_to_mask

register(id="snesrl/ISS-BraArg-v0", entry_point="snesrl.envs.iss_env:ISSEnv")

__all__ = ["ISSEnv", "RewardConfig", "action_to_mask"]
