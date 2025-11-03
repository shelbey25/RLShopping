import json
import random

# Load your JSON data (replace this with your actual file or string)
with open("demodb.json") as f:
    data = json.load(f)

def generate_test_case():
    # Create store coordinates
    store_coords = {0: (0, 0), # ridgecrest
                    1: (1.39, -1.19), #aldi
                    2: (-1.38, 1.54), #walmart
                    3: (-0.22, -0.35), #publix
                    4: (1.8, -1.67), #target
                    5: (-0.72, -1.41) #piggly wiggly
                    }  


    # Build item_prices structure
    item_prices = {}

    all_items = []
    for store_id, store in enumerate(data["stores"], start=1):
        for item in store["items"]:
            all_items.append((store_id, item))


    item_prices = {}

    # Step 1: Build full dictionary of all items across stores
    for store_id, store in enumerate(data["stores"], start=1):
        for item in store["items"]:
            name = item["name"].lower().strip()
            price = item["price_usd"]

            if name not in item_prices:
                item_prices[name] = {}

            item_prices[name][store_id] = price

    # Step 2: Randomly pick 10 unique item names (keys)
    sampled_keys = random.sample(list(item_prices.keys()), min(10, len(item_prices)))

    # Step 3: Ensure every store has a value, fill missing with -1
    num_stores = len(data["stores"])
    final_item_prices = {}

    for key in sampled_keys:
        prices = {}
        for store_id in range(1, num_stores + 1):
            prices[store_id] = item_prices[key].get(store_id, -1)
        final_item_prices[key] = prices

    # Step 4: Replace item_prices with the completed version
    item_prices = final_item_prices

    # Create a sample shopping list (pick a few items from dataset)
    shopping_list = list(item_prices.keys())

    # Assign quantities (can be random or constant)
    split_index = random.randint(0, 9)

    quantity_count = {
        item: (
            random.choices(
                [1, 2, 3, 4, 5],
                weights=[40, 30, 15, 10, 5],
                k=1
            )[0]
            if index < split_index else 0
        )
        for index, item in enumerate(shopping_list)
        }

    # ✅ Now you have:
    return {"store_coords": store_coords,
            "item_prices": item_prices,
            "shopping_list": shopping_list,
            "quantity_count": quantity_count
            }

test_cases = [generate_test_case() for _ in range(10)]

with open("test_cases.json", "w") as f:
    json.dump(test_cases, f, indent=4)

print("✅ Generated 10 test cases and saved to training_data.json")