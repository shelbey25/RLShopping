import json
import random

all_items = ["milk", "bread", "eggs", "cheese", "butter", "apple", "banana", "cereal", "yogurt", "juice"]

def generate_test_case(max_stores=10, max_items=10):
    # Randomly select how many "real" stores/items to generate
    num_real_stores = random.randint(3, 6)
    num_real_items = random.randint(2, 4)

    # Pick real shopping list
    shopping_list = random.sample(all_items, k=num_real_items)

    # Store coordinates
    store_coords = {}
    for i in range(num_real_stores):
        store_coords[i] = (round(random.uniform(0, 10), 1), round(random.uniform(0, 10), 1))
    # Pad remaining stores with far away locations
    for i in range(num_real_stores, max_stores):
        store_coords[i] = (10000.0, 10000.0)

    # Item prices and quantities
    item_prices = {}
    quantity_count = {}
    for item in shopping_list:
        item_prices[item] = {}
        # Assign prices to real stores
        for s in range(1, num_real_stores):
            base_price = round(random.uniform(1, 5), 2)
            if random.random() < 0.2:
                base_price *= round(random.uniform(2, 4), 2)
            item_prices[item][s] = round(base_price, 2)
        # Pad remaining stores with very high price
        for s in range(num_real_stores, max_stores):
            item_prices[item][s] = 1000.0

        # Quantity
        if item in ["milk", "eggs"]:
            quantity_count[item] = random.randint(1, 20)
        else:
            quantity_count[item] = random.randint(1, 5)

    # Add padding for unused items in the price dict (not in shopping list)
    for i in range(max_items - num_real_items):
        dummy_item = f"dummy_item_{i}"
        item_prices[dummy_item] = {s: 1000.0 for s in range(max_stores)}
        quantity_count[dummy_item] = 1
        # Do NOT add to shopping_list

    return {
        "store_coords": store_coords,
        "shopping_list": shopping_list,
        "item_prices": item_prices,
        "quantity_count": quantity_count
    }

def main():
    test_cases = [generate_test_case() for _ in range(10)]
    with open("test_cases.json", "w") as f:
        json.dump(test_cases, f, indent=2)

if __name__ == "__main__":
    main()
