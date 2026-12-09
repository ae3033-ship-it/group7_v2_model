"""Model 2 (v2): regression that predicts how well a crew member will perform.

Follows the class regression lab (Austin home prices):
  Stage 1  best guess with no model (the average rating) and its typical error
  Stage 2  statsmodels OLS on all candidate x's, full summary()
  Stage 3  refit without x's that are not significant at alpha = 0.05, compare adjusted R^2
           (final choice: Model A, see the note at FINAL)
  Decide   predict_rating() for one person; rank_crew() = top 10 for Tier 2-3 roles;
           shortlist_tier1() = everyone eligible, randomly shuffled, for Tier 1 roles

y  = performance_rating: "How well did the person perform in this position?" (1-10)
x's (0/1 dummies, tagged from the survey's free-text answers, facts only):
  portfolio_seen        the producer had seen their work / portfolio / reel before hiring
  prior_set_experience  the text says they had prior set or production experience
Class year is not an x: the survey never asks the hire's year.

Run:  python fit_regression.py [path/to/ugftv_crew_railway.csv]
The directory CSV is optional and is NOT stored in this repo (personal data).
"""
import sys
from pathlib import Path

import random

import pandas as pd
import statsmodels.formula.api as smf

pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
ALPHA = 0.05
HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "data" / "survey_hires_regression.csv")
print("df.shape:", df.shape)
print(df[["performance_rating", "portfolio_seen", "prior_set_experience"]].describe())

# ---------------- Stage 1: best guess with no model ----------------
mean_y, sd_y = df.performance_rating.mean(), df.performance_rating.std()
print(f"\nStage 1 baseline: guess {mean_y:.2f} for everyone; typical error (std dev) {sd_y:.2f}")


# ---------------- Stage 2: multiple regression ----------------
def report(model, label):
    print(f"\n===== {label} =====")
    print(model.summary())
    for term in model.params.index:
        print(f"{term:22s} coef {model.params[term]:7.3f}   p-value {model.pvalues[term]:.4f}")
    print(f"R-squared {model.rsquared:.3f}   adjusted R-squared {model.rsquared_adj:.3f}   "
          f"typical error (resid. std err) {model.mse_resid ** 0.5:.2f}")


full = smf.ols("performance_rating ~ portfolio_seen + prior_set_experience", data=df).fit()
report(full, "Model A: portfolio_seen + prior_set_experience")

# ---------------- Stage 3: refit without non-significant x's ----------------
keep = [x for x in ["portfolio_seen", "prior_set_experience"] if full.pvalues[x] < ALPHA]
if not keep:  # nothing significant: keep the single strongest x so the app can still rank
    keep = [full.pvalues.drop("Intercept").idxmin()]
reduced = smf.ols("performance_rating ~ " + " + ".join(keep), data=df).fit()
report(reduced, f"Model B: {' + '.join(keep)}")
# Team decision: keep Model A. Experience is not significant (p = 0.38) with only 29 hires,
# but it is one of the professor's suggested x's, points the expected way, and lets the
# ranker separate people with both a portfolio and experience. More ratings would confirm it.
FINAL = full
FINAL_XS = [x for x in FINAL.params.index if x != "Intercept"]
print(f"\nChosen model: {' + '.join(FINAL_XS)} (kept experience by team judgment; "
      f"Model B adj R^2 {reduced.rsquared_adj:.3f} vs Model A {full.rsquared_adj:.3f})")

# ---------------- Held-out check (same 9 hires as the decision tree) ----------------
train, test = df[df.split == "train"], df[df.split == "test"]
ho = smf.ols("performance_rating ~ " + " + ".join(FINAL_XS), data=train).fit()
err_model = (ho.predict(test) - test.performance_rating).abs().mean()
err_base = (train.performance_rating.mean() - test.performance_rating).abs().mean()
print(f"Held-out 9 hires, avg error: model {err_model:.2f} vs baseline {err_base:.2f}")


# ---------------- Decide: predict and rank ----------------
def predict_rating(portfolio_seen, prior_set_experience=0):
    """Predicted performance rating (1-10 scale) for one person."""
    row = pd.DataFrame([{"portfolio_seen": portfolio_seen, "prior_set_experience": prior_set_experience}])
    return float(FINAL.predict(row)[0])


# Tisch rule (UGFTV crew form): on curricular projects, students cannot serve in these KEY
# department-head positions until they complete FMTV-UT 101 Production Safety & Set Protocol.
SAFETY_REQUIRED = {"pos_producer", "pos_assistant_director", "pos_director_of_photography",
                   "pos_gaffer", "pos_key_grip"}
YEAR_ORDER = {"Senior": 4, "Junior": 3, "Sophomore": 2, "Freshman": 1}


def rank_crew(directory, position_col=None, curricular=True, top_n=10):
    """Score everyone in the directory and return the top_n, best first.
    1. Keep people interested in the posted role (position_col, e.g. 'pos_gaffer').
    2. Eligibility: on curricular projects, key roles require safety_status == 'Completed'.
    3. Rank by the model's predicted rating; break ties by set experience, then year in school."""
    pool = eligible_crew(directory, position_col, curricular)
    pool = pool.assign(predicted_rating=FINAL.predict(pool[FINAL_XS]),
                       _year=pool["year_in_school"].map(YEAR_ORDER))
    pool = pool.sort_values(["predicted_rating", "prior_set_experience", "_year", "crew_id"],
                            ascending=[False, False, False, True])
    return pool.drop(columns="_year").head(top_n)


def eligible_crew(directory, position_col=None, curricular=True):
    """People interested in the role who are allowed to serve in it (Tisch safety rule)."""
    pool = directory if position_col is None else directory[directory[position_col] == 1]
    if curricular and position_col in SAFETY_REQUIRED:
        pool = pool[pool["safety_status"] == "Completed"]
    return pool


def shortlist_tier1(directory, position_col=None, curricular=True, seed=None):
    """Tier 1 roles need no special skill, so there is nothing to rank on: return everyone
    who qualifies in a fresh random order each request, so exposure is spread fairly
    (alphabetical order would always favor the same people)."""
    pool = eligible_crew(directory, position_col, curricular)
    return pool.sample(frac=1, random_state=seed if seed is not None else random.randrange(2**32))


print("\nFitted coefficients for the app (copy into crew_routing_rules.py):")
print({k: round(v, 4) for k, v in FINAL.params.items()})
print("predict_rating(portfolio_seen=1, prior_set_experience=1):", round(predict_rating(1, 1), 2))
print("predict_rating(portfolio_seen=0, prior_set_experience=0):", round(predict_rating(0, 0), 2))

if len(sys.argv) > 1:
    crew = pd.read_csv(sys.argv[1])
    top = rank_crew(crew, "pos_gaffer")
    print("\nExample: top 10 for a Gaffer posting")
    print(top[["crew_id", "safety_status", "year_in_school", "portfolio_seen", "prior_set_experience", "predicted_rating"]]
          .to_string(index=False))
    print("\nExample: Tier 1 Production Assistant posting (eligible, shuffled) - first 5 of",
          len(eligible_crew(crew, "pos_production_assistant")))
    print(shortlist_tier1(crew, "pos_production_assistant")[["crew_id", "year_in_school"]].head().to_string(index=False))
