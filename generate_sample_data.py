

import numpy as np
import pandas as pd
import random

random.seed(42)
np.random.seed(42)

N = 600

products = ["Nike", "Adidas", "Puma", "Reebok", "New Balance"]
product_variants = {
    "Nike": ["Nike", "NIKE", " Nike ", "nike"],
    "Adidas": ["Adidas", "ADIDAS", "adidas ", " Adidas"],
    "Puma": ["Puma", "PUMA", "puma"],
    "Reebok": ["Reebok", "REEBOK", " reebok"],
    "New Balance": ["New Balance", "NEW BALANCE", "new balance "],
}

categories = ["Footwear", "Apparel", "Accessories"]
category_variants = {
    "Footwear": ["Footwear", "footwear", "FOOTWEAR", "Foot Wear"],
    "Apparel": ["Apparel", "apparel", "APPAREL", "Appar."],
    "Accessories": ["Accessories", "accessories", "Access.", "ACCESSORIES"],
}

regions = ["North", "South", "East", "West"]
region_variants = {
    "North": ["North", "north", "NORTH", "N."],
    "South": ["South", "south", "S."],
    "East": ["East", "east", "E."],
    "West": ["West", "west", "W."],
}

missing_tokens = [np.nan, "N/A", "NA", "n/a", "", "unknown", "Unknown", "-"]

date_formats = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d-%b-%Y"]

rows = []
order_id_counter = 1000

for i in range(N):
    order_id = order_id_counter
    order_id_counter += 1

    prod = random.choice(products)
    prod_display = random.choice(product_variants[prod])

    cat = random.choice(categories)
    cat_display = random.choice(category_variants[cat])

    reg = random.choice(regions)
    reg_display = random.choice(region_variants[reg])

    # quantity: occasionally negative (entry error) or missing
    qty = random.randint(1, 10)
    if random.random() < 0.03:
        qty = -qty
    if random.random() < 0.05:
        qty = random.choice(missing_tokens)

    # unit price: sometimes formatted like "$45.00" or "1,200"
    price = round(random.uniform(20, 250), 2)
    if random.random() < 0.15:
        price_display = f"${price:,.2f}"
    else:
        price_display = price
    if random.random() < 0.06:
        price_display = random.choice(missing_tokens)

    # customer name with inconsistent casing/whitespace
    first = random.choice(["John", "Maria", "Ahmed", "Wei", "Sara", "Diego", "Priya", "Tom"])
    last = random.choice(["Smith", "Garcia", "Khan", "Chen", "Lopez", "Patel", "Brown"])
    name_variant = random.choice([f"{first} {last}", f"{first.upper()} {last.upper()}",
                                   f" {first} {last} ", f"{first.lower()} {last.lower()}"])
    if random.random() < 0.02:
        name_variant = random.choice(missing_tokens)

    # order date, random format
    d = pd.Timestamp("2024-01-01") + pd.Timedelta(days=random.randint(0, 500))
    fmt = random.choice(date_formats)
    date_display = d.strftime(fmt)
    if random.random() < 0.03:
        date_display = random.choice(missing_tokens)

    email = f"{first.lower()}.{last.lower()}@example.com"
    if random.random() < 0.04:
        email = random.choice(missing_tokens)

    rows.append({
        "OrderID": order_id,
        "CustomerName": name_variant,
        "Email": email,
        "Product": prod_display,
        "Category": cat_display,
        "Region": reg_display,
        "Quantity": qty,
        "UnitPrice": price_display,
        "OrderDate": date_display,
    })

df = pd.DataFrame(rows)

# inject exact duplicate rows (~4%)
dup_rows = df.sample(frac=0.04, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

# inject duplicate OrderIDs with different row content (near-duplicate / conflicting records)
conflict_rows = df.sample(n=8, random_state=2).copy()
conflict_rows["Quantity"] = conflict_rows["Quantity"].apply(
    lambda x: (x if isinstance(x, (int, float)) and not pd.isna(x) else 3)
)
conflict_rows["OrderID"] = conflict_rows["OrderID"]  # same IDs -> duplicate key conflict
df = pd.concat([df, conflict_rows], ignore_index=True)

# shuffle
df = df.sample(frac=1, random_state=3).reset_index(drop=True)
df.to_csv("raw_sales_data.csv", index=False)
print(f"Generated {len(df)} rows -> raw_sales_data.csv")
print(df.head(10).to_string())
