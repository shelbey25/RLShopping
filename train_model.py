import json

import numpy as np
from shopping_env import ShoppingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

class TrainingCallback(BaseCallback):
    def __init__(self, check_freq=1000, verbose=0):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.rewards = []

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                # Extract reward values ("r") from dicts and compute mean
                mean_reward = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])
            else:
                mean_reward = 0.0

            print(f"Step: {self.n_calls}, Avg Reward (last {len(self.model.ep_info_buffer)} episodes): {mean_reward:.2f}")
            self.rewards.append(mean_reward)
        return True


# Load test cases
with open("test_cases.json") as f:
    test_cases = json.load(f)

# Pick one case for training (or iterate randomly)
case = test_cases[0]

for case in test_cases:
    case["store_coords"] = {int(k): v for k, v in case["store_coords"].items()}
    for item in case["item_prices"]:
        case["item_prices"][item] = {int(k): v for k, v in case["item_prices"][item].items()}

def make_env(case):
    def _init():
        env = ShoppingEnv(case["store_coords"], case["item_prices"], 
                          case["shopping_list"], case["quantity_count"],
                          max_stores=10, max_items=10)
        return env
    return _init

envs = [make_env(case) for case in test_cases]  # all 10 cases
vec_env = DummyVecEnv(envs)


callback = TrainingCallback(check_freq=1000)

model = PPO("MlpPolicy", vec_env, verbose=0, learning_rate=3e-4)
model.learn(total_timesteps=100_000, callback=callback)

# Save model
model.save("shopping_model")
