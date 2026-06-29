"""
create_database.py
──────────────────
Generates data/sample_sales.csv (300+ realistic rows, 24-month range)
then loads it into the SQLite database at data/sales.db.

Run once before starting the app:
    python create_database.py
"""

import os
import random
import sqlite3
from datetime import datetime, timedelta

import pandas as pd

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CSV_PATH  = os.path.join(BASE_DIR, "data", "sample_sales.csv")
DB_PATH   = os.path.join(BASE_DIR, "data", "sales.db")

os.makedirs(os.path.join(BASE_DIR, "data"),    exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "models"),  exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "outputs"), exist_ok=True)

# ── catalogue ─────────────────────────────────────────────────────────────────
PRODUCTS = {
    "Electronics": [
        ("Laptop Pro 15",       999.99),
        ("Wireless Earbuds",     79.99),
        ("Smart Watch Series 5", 299.99),
        ("4K Monitor 27\"",      449.99),
        ("Mechanical Keyboard",   89.99),
        ("USB-C Hub 7-in-1",      39.99),
        ("Portable SSD 1TB",      99.99),
        ("Noise-Cancel Headphones", 199.99),
    ],
    "Clothing": [
        ("Men's Slim Chinos",     49.99),
        ("Women's Summer Dress",  59.99),
        ("Hooded Sweatshirt",     39.99),
        ("Running Shorts",        24.99),
        ("Leather Jacket",       149.99),
        ("Yoga Pants",            34.99),
        ("Formal Shirt",          44.99),
        ("Winter Coat",          129.99),
    ],
    "Food": [
        ("Organic Granola 1kg",   12.99),
        ("Premium Coffee Beans",  18.99),
        ("Protein Bar 12-Pack",   24.99),
        ("Green Tea Matcha",      14.99),
        ("Almond Butter Jar",     11.99),
        ("Dark Chocolate Box",    16.99),
        ("Herbal Supplement Kit", 34.99),
        ("Whey Protein 2kg",      49.99),
    ],
    "Home": [
        ("Bamboo Cutting Board",  22.99),
        ("Scented Candle Set",    29.99),
        ("Smart LED Bulb 4-Pack", 34.99),
        ("Stainless Steel Pan",   54.99),
        ("Memory Foam Pillow",    39.99),
        ("Robot Vacuum Lite",    199.99),
        ("Air Purifier Compact", 129.99),
        ("Ceramic Mug Set",       24.99),
    ],
    "Sports": [
        ("Yoga Mat Pro",          35.99),
        ("Dumbbell Set 20kg",    119.99),
        ("Resistance Bands Kit",  19.99),
        ("Foam Roller",           24.99),
        ("Running Shoes Air",     89.99),
        ("Cycling Gloves",        22.99),
        ("Jump Rope Speed",       14.99),
        ("Gym Bag Large",         44.99),
    ],
    "Beauty": [
        ("Vitamin C Serum 30ml",  28.99),
        ("Hydrating Face Mask",   19.99),
        ("Electric Face Cleanser",64.99),
        ("Sunscreen SPF50",       17.99),
        ("Hair Growth Serum",     34.99),
        ("Makeup Brush Set",      29.99),
        ("Lip Balm Bundle",        9.99),
        ("Eye Cream Anti-Age",    39.99),
    ],
}

COUNTRIES = ["India", "USA", "UK", "Canada", "Australia", "Germany", "France", "Brazil"]

# seasonal weights per month (1 = base, higher = more orders)
SEASONAL_WEIGHT = {
    1: 0.85, 2: 0.80, 3: 0.90, 4: 0.95,
    5: 1.00, 6: 1.05, 7: 1.10, 8: 1.05,
    9: 1.00, 10: 1.10, 11: 1.30, 12: 1.50,
}

# country demand multipliers
COUNTRY_WEIGHT = {
    "USA": 1.40, "India": 1.25, "UK": 1.10, "Germany": 1.05,
    "Canada": 0.95, "Australia": 0.90, "France": 0.88, "Brazil": 0.80,
}


def generate_sales(n_rows: int = 420, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    rows = []

    # date range: 24 months ending today
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=24 * 30)

    order_id = 10001

    while len(rows) < n_rows:
        # random date within range
        delta = (end_date - start_date).days
        rand_days = random.randint(0, delta)
        sale_date = (start_date + timedelta(days=rand_days)).date()

        month = sale_date.month
        country = random.choices(
            COUNTRIES,
            weights=[COUNTRY_WEIGHT[c] for c in COUNTRIES]
        )[0]

        category = random.choice(list(PRODUCTS.keys()))
        product, base_price = random.choice(PRODUCTS[category])

        # quantity influenced by season & small random variation
        base_qty = random.randint(1, 8)
        qty = max(1, round(base_qty * SEASONAL_WEIGHT[month] * random.uniform(0.8, 1.2)))

        # slight price variance (±5 %)
        unit_price = round(base_price * random.uniform(0.95, 1.05), 2)
        revenue    = round(qty * unit_price, 2)

        rows.append({
            "order_id":   order_id,
            "date":       str(sale_date),
            "product":    product,
            "category":   category,
            "country":    country,
            "quantity":   qty,
            "unit_price": unit_price,
            "revenue":    revenue,
        })
        order_id += 1

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df


def save_csv(df: pd.DataFrame) -> None:
    df.to_csv(CSV_PATH, index=False)
    print(f"✅  CSV saved  → {CSV_PATH}  ({len(df)} rows)")


def create_database(df: pd.DataFrame) -> None:
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("sales", conn, if_exists="replace", index=False)
    conn.close()
    print(f"✅  Database   → {DB_PATH}")
    print(f"    Table 'sales' — {len(df)} rows loaded.")


if __name__ == "__main__":
    print("\n🚀  InsightPilot AI — Database Setup\n" + "─" * 40)
    df = generate_sales(n_rows=420)
    save_csv(df)
    create_database(df)
    print("\n✅  Setup complete.  Run:  streamlit run app.py\n")
