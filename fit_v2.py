"""Fit depth-3 decision trees on upfront crewing features."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

LABELS = ["Tier 1", "Tier 2", "Tier 3"]


def report(name, model, X, y):
    """Print accuracy, macro precision, macro recall, and a labeled confusion matrix."""
    pred = model.predict(X)
    accuracy = accuracy_score(y, pred)
    precision = precision_score(
        y, pred, average="macro", labels=LABELS, zero_division=0
    )
    recall = recall_score(y, pred, average="macro", labels=LABELS, zero_division=0)
    matrix = confusion_matrix(y, pred, labels=LABELS)
    matrix_df = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    matrix_df.index.name = "true"
    matrix_df.columns.name = "predicted"

    print(name)
    print(f"accuracy: {accuracy:.3f}")
    print(f"macro precision: {precision:.3f}")
    print(f"macro recall: {recall:.3f}")
    print("confusion_matrix:")
    print(matrix_df.astype(float).to_string(float_format=lambda value: f"{value:.3f}"))


csv_path = Path(__file__).resolve().parent / "crewing_tree_data-v2.csv"
df = pd.read_csv(csv_path)

# Source file stores this measure as Find_Ease.
if "Ease_Of_Finding" not in df.columns and "Find_Ease" in df.columns:
    df = df.rename(columns={"Find_Ease": "Ease_Of_Finding"})

ease = df["Ease_Of_Finding"]
y = pd.Series(
    np.select(
        [
            ease >= 7,
            (ease >= 4) & (ease <= 6),
            ease <= 3,
        ],
        LABELS,
        default=pd.NA,
    ),
    index=df.index,
    name="tier",
)

X_a = pd.get_dummies(df[["Role_Hired", "Days"]], drop_first=True)
feature_names = X_a.columns.astype(str).tolist()

tree_a = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_a.fit(X_a, y)

print(export_text(tree_a, feature_names=feature_names))

fig, ax = plt.subplots(figsize=(14, 7))
plot_tree(
    tree_a,
    filled=True,
    feature_names=feature_names,
    class_names=LABELS,
    fontsize=9,
    ax=ax,
)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "tree_a.png")
plt.close(fig)

report("Tree A (2 features, depth 3)", tree_a, X_a, y)

upfront_features = [
    "Role_Hired",
    "Project_Type",
    "Days",
    "Daily_Hours",
    "Total_Hours",
    "Crew_Size",
    "Grad_Year",
    "Your_Role",
]
X_all = pd.get_dummies(df[upfront_features], drop_first=True)
all_feature_names = X_all.columns.astype(str).tolist()

tree_b = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_b.fit(X_all, y)

print(export_text(tree_b, feature_names=all_feature_names))

fig, ax = plt.subplots(figsize=(14, 7))
plot_tree(
    tree_b,
    filled=True,
    feature_names=all_feature_names,
    class_names=LABELS,
    fontsize=9,
    ax=ax,
)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "tree_b.png")
plt.close(fig)

report("Tree B (all upfront features, depth 3)", tree_b, X_all, y)

tree_c = DecisionTreeClassifier(random_state=42)
tree_c.fit(X_all, y)
report("Tree C (no limit, all rows)", tree_c, X_all, y)
print("tree_c.get_depth():", tree_c.get_depth())
print("tree_c.get_n_leaves():", tree_c.get_n_leaves())

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y, test_size=0.3, random_state=42, stratify=y
)
X_a_train, X_a_test = train_test_split(
    X_a, test_size=0.3, random_state=42, stratify=y
)

tree_a = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_a.fit(X_a_train, y_train)
report("Tree A (2 features, depth 3) Train", tree_a, X_a_train, y_train)
report("Tree A (2 features, depth 3) Test", tree_a, X_a_test, y_test)

tree_b = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_b.fit(X_train, y_train)
report("Tree B (all upfront features, depth 3) Train", tree_b, X_train, y_train)
report("Tree B (all upfront features, depth 3) Test", tree_b, X_test, y_test)

tree_c = DecisionTreeClassifier(random_state=42)
tree_c.fit(X_train, y_train)
report("Tree C (no limit) Train", tree_c, X_train, y_train)
report("Tree C (no limit) Test", tree_c, X_test, y_test)

majority_class = y_train.mode().iloc[0]
baseline_pred = np.full(len(y_test), majority_class)
baseline_accuracy = accuracy_score(y_test, baseline_pred)
print(
    f"test-set majority-class baseline accuracy ({majority_class}): "
    f"{baseline_accuracy:.3f}"
)

print(export_text(tree_b, feature_names=X_train.columns.astype(str).tolist()))

ROLE_SKILL_LEVEL = {
    role: 1 for role in ["AD", "Camera_AC", "Post_Color"]
}
ROLE_SKILL_LEVEL.update(
    {role: 2 for role in ["Art_Dept", "BTS_Photo", "Grip_Electric", "Post_Audio_Music", "Production_Sound"]}
)
ROLE_SKILL_LEVEL.update(
    {role: 3 for role in ["DP", "Driver", "Hair_Makeup", "UPM"]}
)
df["Role_Skill_Level"] = df["Role_Hired"].map(ROLE_SKILL_LEVEL)

skill_features = [
    "Role_Skill_Level",
    "Project_Type",
    "Days",
    "Daily_Hours",
    "Total_Hours",
    "Crew_Size",
    "Grad_Year",
]
X_all = pd.get_dummies(df[skill_features], drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y, test_size=0.3, random_state=42, stratify=y
)

tree_b = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_b.fit(X_train, y_train)
report("Tree B (skill level + posting features, depth 3) Train", tree_b, X_train, y_train)
report("Tree B (skill level + posting features, depth 3) Test", tree_b, X_test, y_test)
print(export_text(tree_b, feature_names=X_train.columns.astype(str).tolist()))

# actual_search_hours = 10 - Ease_Of_Finding.
# Baseline generic Tier 2 search saves 35% of that time.
# tree_b saves 60% on an accurate Tier 1 or Tier 2 route, 80% when it catches
# Tier 3, and 10% when it sends a Tier 2/3 role to the Tier 1 filter.
BASELINE_SAVINGS_RATE = 0.35
ACCURATE_ROUTE_SAVINGS_RATE = 0.60
TIER3_CAUGHT_SAVINGS_RATE = 0.80
MISROUTE_TIER23_AS_TIER1_SAVINGS_RATE = 0.10


def tree_savings_rate(true_tier, predicted_tier):
    """Fraction of manual search time saved by each tree_b route."""
    true_tier = np.asarray(true_tier)
    predicted_tier = np.asarray(predicted_tier)
    rate = np.zeros(len(true_tier), dtype=float)
    accurate_tier1_or_tier2 = (
        (true_tier == "Tier 1") & (predicted_tier == "Tier 1")
    ) | ((true_tier == "Tier 2") & (predicted_tier == "Tier 2"))
    caught_tier3 = (true_tier == "Tier 3") & (predicted_tier == "Tier 3")
    misrouted_as_tier1 = np.isin(true_tier, ["Tier 2", "Tier 3"]) & (
        predicted_tier == "Tier 1"
    )
    rate[accurate_tier1_or_tier2] = ACCURATE_ROUTE_SAVINGS_RATE
    rate[caught_tier3] = TIER3_CAUGHT_SAVINGS_RATE
    rate[misrouted_as_tier1] = MISROUTE_TIER23_AS_TIER1_SAVINGS_RATE
    return rate


def print_hours_saved(name, saved):
    print(name)
    print(f"total hours saved: {saved.sum():.3f}")
    print(f"average hours saved per role: {saved.mean():.3f}")


actual_search_hours = 10 - df.loc[y_test.index, "Ease_Of_Finding"].astype(float)
baseline_saved = BASELINE_SAVINGS_RATE * actual_search_hours
tree_b_saved = tree_savings_rate(y_test, tree_b.predict(X_test)) * actual_search_hours
print_hours_saved("Baseline (always routing to Tier 2)", baseline_saved)
print_hours_saved("tree_b", tree_b_saved)


def route_role(role_dict):
    """Score one posted role with the skill-level tree and choose a route."""
    role = dict(role_dict)
    role["Role_Skill_Level"] = ROLE_SKILL_LEVEL[role["Role_Hired"]]
    encoded = pd.get_dummies(pd.DataFrame([role])).reindex(
        columns=X_train.columns, fill_value=0
    )
    predicted_tier = tree_b.predict(encoded)[0]
    probabilities = tree_b.predict_proba(encoded)[0]
    tier_probabilities = {
        tier: float(probability)
        for tier, probability in zip(tree_b.classes_, probabilities)
    }
    if predicted_tier == "Tier 1":
        action = "filter_database_by_availability"
    else:
        action = "send_to_partner_regression_ranker"
    return {
        "predicted_tier": predicted_tier,
        "tier_probabilities": tier_probabilities,
        "action": action,
    }


sample_roles = [
    (
        "AD on a 1-day Sophomore_SightSound shoot",
        {
            "Role_Hired": "AD",
            "Project_Type": "Sophomore_SightSound",
            "Days": 1,
            "Daily_Hours": 8,
            "Total_Hours": 8,
            "Crew_Size": 6,
            "Grad_Year": 2029,
        },
    ),
    (
        "Art_Dept on a 3-day Junior_Intermediate shoot",
        {
            "Role_Hired": "Art_Dept",
            "Project_Type": "Junior_Intermediate",
            "Days": 3,
            "Daily_Hours": 10,
            "Total_Hours": 30,
            "Crew_Size": 10,
            "Grad_Year": 2027,
        },
    ),
    (
        "DP on a 4-day Independent shoot",
        {
            "Role_Hired": "DP",
            "Project_Type": "Independent",
            "Days": 4,
            "Daily_Hours": 10,
            "Total_Hours": 40,
            "Crew_Size": 11,
            "Grad_Year": 2026,
        },
    ),
]
for label, role in sample_roles:
    print(label)
    print(route_role(role))
