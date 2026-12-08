"""Explore crewing_tree_data-v2.csv and summarize ease-of-finding tiers."""

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.float_format", lambda x: f"{x:.6f}")

csv_path = Path(__file__).resolve().parent / "crewing_tree_data-v2.csv"
df = pd.read_csv(csv_path)

# Source file stores this measure as Find_Ease.
if "Ease_Of_Finding" not in df.columns and "Find_Ease" in df.columns:
    df = df.rename(columns={"Find_Ease": "Ease_Of_Finding"})

print("shape:", df.shape)
print("columns:", df.columns.tolist())
print(df.describe(include="all"))

ease = df["Ease_Of_Finding"]
df["tier"] = np.select(
    [
        ease >= 7,
        (ease >= 4) & (ease <= 6),
        ease <= 3,
    ],
    ["Tier 1", "Tier 2", "Tier 3"],
    default=pd.NA,
)

tier_order = ["Tier 1", "Tier 2", "Tier 3"]
counts = df["tier"].value_counts().reindex(tier_order, fill_value=0)
share = counts / counts.sum() * 100
tier_summary = pd.DataFrame({"count": counts, "percent": share})
print("\ntier counts and share:")
print(tier_summary)

print("\nmean Ease_Of_Finding by Role_Hired:")
print(df.groupby("Role_Hired", dropna=False)["Ease_Of_Finding"].mean())
