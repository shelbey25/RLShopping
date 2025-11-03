import json
from shopping_env import ShoppingEnv
from stable_baselines3 import PPO

# Load test cases
with open("test_cases.json") as f:
    test_cases = json.load(f)

# Load trained model
model = PPO.load("shopping_model")

# Evaluate on all test cases
for idx, case in enumerate(test_cases,1):
    case["store_coords"] = {int(k): v for k, v in case["store_coords"].items()}
    for item in case["item_prices"]:
        case["item_prices"][item] = {int(k): v for k, v in case["item_prices"][item].items()}

    env = ShoppingEnv(case["store_coords"], case["item_prices"], case["shopping_list"], case["quantity_count"])
    obs,_ = env.reset()
    done = False
    total_reward = 0
    print(f"\n--- Test Case {idx} ---")
    while not done:
        action,_ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)
        total_reward += reward
        print(f"Visited store {action}, reward={reward:.2f}, remaining={env.remaining_items}")
    print(f"Total reward: {total_reward:.2f}, Total cost: {env.total_cost:.2f}, Route: {env.route}")
