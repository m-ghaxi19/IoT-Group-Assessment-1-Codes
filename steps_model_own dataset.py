"""
Daily step-count analysis + simple ML model for 4 students (Apple Health data).

Install (once):
  python -m pip install pandas scikit-learn matplotlib joblib

Run:
  python steps_model.py

What it does (same pipeline steps as the HAR script):
  1. Builds the dataset from the step counts read off the screenshots
  2. Cleans it (drops hidden values and today's incomplete day)
  3. Prints summary statistics per student and saves a trend chart
  4. Trains a Random Forest that tries to tell WHICH student a day belongs to
     (a simple "habit profiling" demo) and compares it with a baseline
  5. Saves: steps_raw.csv, steps_clean.csv, steps_trend.png,
            steps_confusion_matrix.png, steps_model.joblib
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score)

BASE_DIR = Path(__file__).resolve().parent

# ------------------------------------------------------------------
# 1. DATA  (newest day first: 9 Dec 2026 down to 27 Nov 2026)
#    None = value was hidden behind the tab bar in the screenshot.
#    Check these against your screenshots before submitting!
# ------------------------------------------------------------------
DATES = list(pd.date_range("2026-11-27", "2026-12-09")[::-1])
STEPS = {
    "farhan": [3465, 7829, 8509, 3363, 12785, 7256, 4295, 4094, 4338,
               7551, 4796, None, 7074],
    "ghazi":  [4185, 11143, 4839, 7378, 6369, 9236, 10983, 10563, 2989,
               9251, 10403, 13223, 7985],
    "ateef":  [4622, 1534, 6325, 6387, 1037, 3630, 1318, 2512, 3941,
               4064, 6026, 3255, None],
    "hasan":  [3027, 6956, 8334, 5234, 12921, 5341, 4923, 9951, 4682,
               5159, 3306, 5556, 4229],
}
PARTIAL_DAY = pd.Timestamp("2026-12-09")  # screenshots taken mid-afternoon


def build_dataset():
    rows = []
    for student, values in STEPS.items():
        for date, steps in zip(DATES, values):
            rows.append({"student": student, "date": date, "steps": steps,
                         "partial_day": date == PARTIAL_DAY})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# 2. CLEANING + FEATURES
# ------------------------------------------------------------------
def clean(df):
    print(f"Raw rows: {len(df)}   Missing step values: {int(df['steps'].isna().sum())}")
    df = df.dropna(subset=["steps"])
    df = df[~df["partial_day"]].copy()  # today's total is still growing
    df["steps"] = df["steps"].astype(int)
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Personal-habit features, computed per student in date order
    df = df.sort_values(["student", "date"])
    g = df.groupby("student")["steps"]
    df["prev_day_steps"] = g.shift(1).fillna(df["steps"])
    df["rolling_3day_mean"] = g.transform(lambda s: s.rolling(3, min_periods=1).mean())
    print(f"Clean rows: {len(df)}  (students: {df['student'].nunique()})")
    return df


# ------------------------------------------------------------------
# 3. SUMMARY + CHART
# ------------------------------------------------------------------
def summarise(df):
    stats = df.groupby("student")["steps"].agg(["count", "mean", "median", "min", "max", "std"])
    print("\nSteps per day by student:\n", stats.round(0).astype(int).to_string())
    print("\nAverage steps: weekday vs weekend")
    print(df.pivot_table(index="student", columns="is_weekend", values="steps",
                         aggfunc="mean").round(0).rename(columns={0: "weekday", 1: "weekend"}))

    plt.figure(figsize=(9, 5))
    for student, part in df.groupby("student"):
        plt.plot(part["date"], part["steps"], marker="o", label=student)
    plt.title("Daily steps (27 Nov - 8 Dec 2026)")
    plt.ylabel("Steps")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "steps_trend.png", dpi=200)
    plt.close()


# ------------------------------------------------------------------
# 4. MODEL: which student does a given day belong to?
# ------------------------------------------------------------------
def train_and_evaluate(df):
    features = ["steps", "prev_day_steps", "rolling_3day_mean"]
    X, y = df[features], df["student"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42)

    baseline = cross_val_score(DummyClassifier(strategy="most_frequent"), X, y, cv=cv).mean()
    pred = cross_val_predict(model, X, y, cv=cv)
    acc = accuracy_score(y, pred)

    print(f"\nBaseline (always guess most common student): {baseline:.2%}")
    print(f"Random Forest, 5-fold cross-validation:       {acc:.2%}")
    print(classification_report(y, pred, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(y, pred, cmap="Blues")
    plt.title("Which student? Random Forest (cross-validated)")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "steps_confusion_matrix.png", dpi=200)
    plt.close()

    model.fit(X, y)  # final model on all data
    joblib.dump(model, BASE_DIR / "steps_model.joblib")


def main():
    raw = build_dataset()
    raw.to_csv(BASE_DIR / "steps_raw.csv", index=False)

    df = clean(raw)
    df.to_csv(BASE_DIR / "steps_clean.csv", index=False)

    summarise(df)
    train_and_evaluate(df)
    print("\nSaved in", BASE_DIR)
    print("steps_raw.csv, steps_clean.csv, steps_trend.png, "
          "steps_confusion_matrix.png, steps_model.joblib")


if __name__ == "__main__":
    main()
