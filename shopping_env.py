import gymnasium as gym
from gymnasium import spaces
import numpy as np

class ShoppingEnv(gym.Env):
    def __init__(self, store_coords, item_prices, shopping_list, quantity_count,
                 max_stores=10, max_items=10):
        super().__init__()
        self.store_coords = store_coords
        self.item_prices = item_prices
        self.shopping_list = shopping_list
        self.quantity_count = quantity_count

        self.num_stores = len(store_coords)
        self.num_items = len(shopping_list)
        self.max_stores = max_stores
        self.max_items = max_items

        self.route = []
        self.normalizer = 1
        self.time_per_mile = 0.02
        self.time_value = 20
        self.diving_cost = 0.7
        self.distance_to_cost = self.time_value*self.time_per_mile + self.diving_cost
        self.store_sway = 5

        # MultiDiscrete: store choice + items to buy
        self.action_space = spaces.MultiDiscrete([self.max_stores] + [2] * self.max_items)

        obs_size = 2 + self.max_items + self.max_stores + (self.max_items * self.max_stores)
        self.observation_space = spaces.Box(low=0, high=1, shape=(obs_size,), dtype=np.float32)

        self.reset(seed=42)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.route = [0]
        self.current_store = 0
        self.remaining_items = set(self.shopping_list)
        self.visited_stores = set()
        self.total_cost = 0
        return self._get_obs(), {}

    def _get_obs(self):
        # Current store coordinates
        current_pos = np.array([0, 0], dtype=np.float32)
        if self.current_store < self.num_stores:
            current_pos = np.array(self.store_coords[self.current_store], dtype=np.float32)

        # Remaining items padded
        remaining_vec = np.zeros(self.max_items, dtype=np.float32)
        for i, item in enumerate(self.shopping_list):
            if i < self.max_items:
                remaining_vec[i] = 1 if item in self.remaining_items else 0

        # Distances padded
        distances = np.zeros(self.max_stores, dtype=np.float32)
        for s in range(self.num_stores):
            distances[s] = self._distance(self.current_store, s) * self.distance_to_cost

        # Price matrix padded
        price_matrix = np.zeros(self.max_items * self.max_stores, dtype=np.float32)
        for i, item in enumerate(self.shopping_list):
            if i >= self.max_items:
                continue
            for s in range(self.num_stores):
                if item in self.remaining_items and item in self.item_prices and s in self.item_prices[item]:
                    price_matrix[i * self.max_stores + s] = self.item_prices[item][s] * self.quantity_count[item]

        # Normalize
        price_scalar = sum(
            max(self.item_prices[item].values())
            for item in self.shopping_list if item in self.item_prices
        ) / max(self.num_stores, 1)
        combined_scale = price_scalar + max(distances.max(), 1)
        self.normalizer = combined_scale

        distances /= combined_scale
        price_matrix /= combined_scale

        obs = np.concatenate([current_pos, remaining_vec, distances, price_matrix]).astype(np.float32)
        return obs

    def _distance(self, s1, s2):
        if s1 >= self.num_stores or s2 >= self.num_stores:
            return 0.0
        (x1, y1), (x2, y2) = self.store_coords[s1], self.store_coords[s2]
        return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

    def step(self, action):
        done = False
        reward = 0.0

        store_action = int(action[0])
        buy_vector = action[1:]

        if store_action >= self.num_stores:
            store_action = 0  # go home if padded store chosen

        if len(self.remaining_items) == 0:
            store_action = 0
            buy_vector = np.zeros_like(buy_vector)

        # Travel cost
        travel_cost = self._distance(self.current_store, store_action) * self.distance_to_cost
        reward -= self.store_sway

        # Buy items
        bought_items = []
        item_cost = 0.0
        for i, item in enumerate(self.shopping_list):
            if i >= self.max_items:
                continue
            if buy_vector[i] == 1:
                if item in self.remaining_items and store_action in self.item_prices.get(item, {}):
                    item_cost += self.item_prices[item][store_action] * self.quantity_count[item]
                    bought_items.append(item)
                    reward += self.store_sway / 2
                else:
                    reward -= 5

        for item in bought_items:
            self.remaining_items.remove(item)

        if store_action in self.visited_stores:
            reward -= 20

        if store_action >= self.num_stores:
            reward -= 20  # penalty for choosing a non-existent store
            store_action = 0  # reset to home

        # Penalize invalid buy actions
        for i, item in enumerate(self.shopping_list):
            if i >= self.max_items:
                continue
            if buy_vector[i] == 1:
                if item not in self.remaining_items or store_action not in self.item_prices.get(item, {}):
                    reward -= 5  # penalty for buying unavailable item
                    buy_vector[i] = 0

        self.total_cost += travel_cost + item_cost
        self.visited_stores.add(store_action)
        self.current_store = store_action

        # Reward = negative cost
        reward = reward - (travel_cost + item_cost) / max(self.normalizer, 1) * 100

        # Termination
        if len(self.route) > self.num_stores * 2:
            reward -= 5000
            done = True
        elif len(self.remaining_items) == 0 and self.current_store == 0:
            reward += 100
            done = True

        if self.current_store == 0 and len(self.remaining_items) != 0:
            reward -= 20

        self.route.append(store_action)
        return self._get_obs(), reward, done, False, {}
