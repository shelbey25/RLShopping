import gymnasium as gym
from gymnasium import spaces
import numpy as np

class ShoppingEnv(gym.Env):
    def __init__(self, store_coords, item_prices, shopping_list, quantity_count):
        super().__init__()
        self.store_coords = store_coords
        self.item_prices = item_prices
        self.shopping_list = shopping_list
        self.route = []
        self.quantity_count = quantity_count

        self.num_stores = len(store_coords)
        self.num_items = len(shopping_list)

        self.normalizer = 1

        self.time_per_mile = 0.02 #hr/mile
        self.time_value = 20 #$/hr
        self.diving_cost = 0.7 #$/mile
        self.distance_to_cost = self.time_value*self.time_per_mile + self.diving_cost #$/mile

        self.store_sway = 5 #how many dollars to go to a new store

        # Action: choose which store to visit next
        self.action_space = spaces.MultiDiscrete([self.num_stores] + [2] * len(self.shopping_list))

        obs_size = 2 + self.num_items + self.num_stores + (self.num_items * self.num_stores)
        # Observation: one-hot for current store + binary vector for remaining items
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(obs_size,), dtype=np.float32
        )

        self.reset(seed=42)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.route = [0]
        self.current_store = 0  # Start at "home" (store 0)
        self.remaining_items = set(self.shopping_list)
        self.total_cost = 0
        self.visited_stores = set()

        return self._get_obs(), {}

    def _get_obs(self):
        # Current store coordinates
        current_x, current_y = self.store_coords[self.current_store]
        current_pos = np.array([current_x, current_y])

        # Remaining items (binary)
        remaining_vec = np.array([
            1 if item in self.remaining_items else 0
            for item in self.shopping_list
        ])

        # Distances to each store
        distances = np.array([
            self._distance(self.current_store, s) for s in range(self.num_stores)
        ])
        distances = distances*self.distance_to_cost 

        # Prices of needed items at each store (0 if item already bought or not available)
        price_matrix = []
        for item in self.shopping_list:
            for s in range(self.num_stores):
                if item in self.remaining_items and item in self.item_prices and s in self.item_prices[item]:
                    price_matrix.append(self.item_prices[item][s]*self.quantity_count[item])
                else:
                    price_matrix.append(0.0)

        price_matrix = np.array(price_matrix)

        price_scalar = sum(
            max(self.item_prices[item].values()) 
            for item in self.shopping_list
            if item in self.item_prices
        )/self.num_stores

        combined_scale = price_scalar + np.max(distances)
        if combined_scale == 0:
            combined_scale = 1.0 

        price_matrix = price_matrix/combined_scale
        distances = distances/combined_scale
        self.normalizer = combined_scale

        obs = np.concatenate([current_pos, remaining_vec, distances, price_matrix]).astype(np.float32)
        return obs

    def _distance(self, s1, s2):
        (x1, y1), (x2, y2) = self.store_coords[s1], self.store_coords[s2]
        return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)*1.35  #miles with some detours

    def step(self, action):
        done = False

        reward = 0

        store_action = int(action[0])
        buy_vector = action[1:]  

        if len(self.remaining_items) == 0 and (store_action != 0 or buy_vector.any()):
            store_action = 0   # override — go home automatically
            buy_vector = np.zeros_like(buy_vector)
            reward -= 20

        # Compute travel distance
        travel_cost = self._distance(self.current_store, store_action)*self.distance_to_cost

        reward -= self.store_sway

        # Compute cost of items we can buy here
        bought_items = []
        item_cost = 0
        for i, item in enumerate(self.shopping_list):
            if buy_vector[i] == 1:
                if item in self.remaining_items:
                    if item in self.item_prices and store_action in self.item_prices[item] and self.item_prices[item][store_action] != -1:
                        item_cost += self.item_prices[item][store_action]*self.quantity_count[item]
                        bought_items.append(item)
                        reward += self.store_sway/2
                    else:
                        reward -= 5
                else:
                    reward -= 5
            

        # Update state
        for item in bought_items:
            self.remaining_items.remove(item)

        if store_action in self.visited_stores: #dont go to a previously visited store
            reward -= 20  

        self.total_cost += (item_cost + travel_cost)
        self.visited_stores.add(store_action)
        self.current_store = store_action

        # Reward = negative of total cost spent this step
        reward = reward-(item_cost + travel_cost)/self.normalizer*100

        # Done when all items bought or too many steps
        if len(self.route) > self.num_stores * 2:
            reward -= 1000
            done = True
        elif (len(self.remaining_items) == 0  and self.current_store == 0): 
            reward += 100
            done = True

        if self.current_store == 0 and len(self.remaining_items) != 0:
            reward -= 20
        

        self.route.append(store_action)

        return self._get_obs(), reward, done, False, {}
        




from stable_baselines3 import PPO


# Define stores and prices
store_coords = {
    0: (0, 0),  # home
    1: (2, 3),
    2: (5, 5),
    3: (5, 4),
}

item_prices = {
    "milk": {1: 3.5, 2: 300.0, 3: 15.2},
    "bread": {1: 200.0, 2: 2.2, 3: -1},
    "eggs": {1: 200.5, 2: 200.0, 3: 2.5},
}

shopping_list = ["milk", "bread", "eggs"]

quantity_count = {"milk": 20, "bread": 1, "eggs": 1}

env = ShoppingEnv(store_coords, item_prices, shopping_list, quantity_count)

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

callback = TrainingCallback(check_freq=1000)
model = PPO("MlpPolicy", env, verbose=0, learning_rate=2e-4, n_steps=2048,
    batch_size=64,
    ent_coef=0.01,
    clip_range=0.2)
model.learn(total_timesteps=100_000, callback=callback)






obs, _ = env.reset()
done = False
total_reward = 0

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, _ = env.step(action)
    total_reward += reward
    print(f"Visited store {action}, reward={reward:.2f}, remaining={env.remaining_items}")

print(f"\nTotal accumulated reward: {total_reward:.2f}")
print(f"Total cost (approx): {env.total_cost:.2f}")
print(f"Route taken: {env.route}")
