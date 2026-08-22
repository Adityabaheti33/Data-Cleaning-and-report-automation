import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from data_cleaning_pipeline import DataCleaningPipeline

# ------------------------------------------------------------------ #
# Run the pipeline
# ------------------------------------------------------------------ #
pipeline = DataCleaningPipeline("raw_sales_data.csv")

pipeline.run(
    date_columns=["OrderDate"],
    numeric_columns={"Quantity": 0, "UnitPrice": 0},   # min_value = 0 (no negative qty/price)
    title_case_columns=["CustomerName"],
    categorical_columns=["Product", "Category", "Region"],
    categorical_alias_map={
        "Region": {"N.": "North", "S.": "South", "E.": "East", "W.": "West"},
        "Category": {"Access.": "Accessories", "Appar.": "Apparel", "Elec.": "Electronics"},
    },
    key_column="OrderID",
    fill_strategy={
        "Quantity": "median",
        "UnitPrice": "median",
        "Product": "mode",
        "Category": "mode",
        "Region": "mode",
        "OrderDate": "flag",
        "CustomerName": "flag",
        "Email": "flag",
    },
)

stats = pipeline.summary_stats()
print("SUMMARY STATS:", stats)
print("\nCHANGE LOG:")
for line in pipeline.log:
    print(" -", line)

pipeline.df.to_csv("cleaned_sales_data.csv", index=False)
pipeline.before_profile.to_csv("before_profile.csv")
pipeline.after_profile.to_csv("after_profile.csv")
with open("change_log.txt", "w") as f:
    f.write("\n".join(pipeline.log))

# ------------------------------------------------------------------ #
# Visual summary (matplotlib) -- 2x2 dashboard
# ------------------------------------------------------------------ #
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Data Cleaning & Reporting Automation — Summary Dashboard", fontsize=15, fontweight="bold")

COLOR_BEFORE = "#E76F51"
COLOR_AFTER = "#2A9D8F"

# 1. Missing values before vs after (top offenders)
bp = pipeline.before_profile["total_missing"].sort_values(ascending=False).head(8)
ap = pipeline.after_profile["total_missing"].reindex(bp.index).fillna(0)
x = np.arange(len(bp))
w = 0.35
ax = axes[0, 0]
ax.bar(x - w/2, bp.values, width=w, label="Before Cleaning", color=COLOR_BEFORE)
ax.bar(x + w/2, ap.values, width=w, label="After Cleaning", color=COLOR_AFTER)
ax.set_xticks(x)
ax.set_xticklabels(bp.index, rotation=40, ha="right")
ax.set_title("Missing Values by Column")
ax.set_ylabel("Missing cell count")
ax.legend()

# 2. Row count before vs after (duplicates removed)
ax = axes[0, 1]
labels = ["Raw Rows", "Clean Rows"]
values = [stats["raw_rows"], stats["clean_rows"]]
bars = ax.bar(labels, values, color=[COLOR_BEFORE, COLOR_AFTER])
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width()/2, v + 3, str(v), ha="center", fontweight="bold")
ax.set_title(f"Row Count: Duplicates/Conflicts Removed (-{stats['rows_removed']})")
ax.set_ylabel("Number of rows")

# 3. Category standardization: unique label count before vs after
cat_cols = ["Product", "Category", "Region"]
before_unique = [pipeline.raw_df[c].astype(str).str.strip().nunique() for c in cat_cols]
after_unique = [pipeline.df[c].nunique() for c in cat_cols]
x = np.arange(len(cat_cols))
ax = axes[1, 0]
ax.bar(x - w/2, before_unique, width=w, label="Before (raw spellings)", color=COLOR_BEFORE)
ax.bar(x + w/2, after_unique, width=w, label="After (canonical)", color=COLOR_AFTER)
ax.set_xticks(x)
ax.set_xticklabels(cat_cols)
ax.set_title("Category Label Standardization")
ax.set_ylabel("Distinct label count")
ax.legend()

# 4. Sales by category (clean data) -- an example "reporting" output
ax = axes[1, 1]
rev = (pipeline.df["Quantity"] * pipeline.df["UnitPrice"]).groupby(pipeline.df["Category"]).sum().sort_values(ascending=False)
ax.pie(rev.values, labels=rev.index, autopct="%1.0f%%", startangle=90,
       colors=["#2A9D8F", "#E9C46A", "#F4A261", "#264653"])
ax.set_title("Revenue Share by Category (Clean Data)")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("summary_dashboard.png", dpi=150)
print("\nSaved summary_dashboard.png")

# individual larger chart: missing-data heatmap-style before/after (bonus)
fig2, ax2 = plt.subplots(figsize=(10, 4))
cols = pipeline.before_profile.index
before_pct = pipeline.before_profile["pct_missing"]
ax2.bar(cols, before_pct, color=COLOR_BEFORE)
ax2.set_title("Missing Data % by Column — Raw Dataset")
ax2.set_ylabel("% missing")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig("missing_before.png", dpi=150)
print("Saved missing_before.png")
