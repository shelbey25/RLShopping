import json

import numpy as np
from shopping_env import ShoppingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

class TrainingCallback(BaseCallback):
    def __init__(self, check_freq=1000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.rewards = []

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # ep_info_buffer may be empty if no episodes finished
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])
                num_eps = len(self.model.ep_info_buffer)
            else:
                mean_reward = 0.0
                num_eps = 0

            print(f"Step: {self.n_calls:,}, Avg Reward (last {num_eps} episodes): {mean_reward:.2f}")
            self.rewards.append(mean_reward)
        return True

# 🧠 Load the 10 generated training cases
with open("test_cases.json") as f:
    training_cases = json.load(f)

# Ensure all numeric keys are converted to ints (JSON saves dict keys as strings)
for case in training_cases:
    case["store_coords"] = {int(k): v for k, v in case["store_coords"].items()}
    for item in case["item_prices"]:
        case["item_prices"][item] = {int(k): v for k, v in case["item_prices"][item].items()}


# 🧩 Environment factory for each case
def make_env(case):
    def _init():
        env = ShoppingEnv(
            store_coords=case["store_coords"],
            item_prices=case["item_prices"],
            shopping_list=case["shopping_list"],
            quantity_count=case["quantity_count"],
        )
        return env
    return _init


# 🧠 Create vectorized environment using all 10 cases
envs = [make_env(case) for case in training_cases]
vec_env = DummyVecEnv(envs)

callback = TrainingCallback(check_freq=1000)

try:
    model = PPO.load("shopping_model", env=vec_env, device="auto")
    print("✅ Loaded existing model as checkpoint.")
except FileNotFoundError:
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=2e-4,
        n_steps=2048,
        batch_size=64,
        ent_coef=0.01,
        clip_range=0.2
    )
    print("⚠️ No existing model found. Created a new model.")

model.learn(total_timesteps=5_000_000, callback=callback)

# Save model
model.save("shopping_model")
