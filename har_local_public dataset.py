"""
Human Activity Recognition - Random Forest on a LOCAL copy of the UCI HAR dataset.

Install (once):
  python -m pip install pandas scikit-learn matplotlib joblib

Run:
  python har_local.py
  (or give the dataset folder explicitly:
   python har_local.py "C:\\Users\\safi_\\Downloads\\unzippped\\UCI HAR Dataset\\UCI HAR Dataset")

The dataset folder is the one that contains the 'train' and 'test' folders.
Outputs are saved next to this script: confusion_matrix.png, har_random_forest.joblib
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to file, no window needed
import matplotlib.pyplot as plt
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)

BASE_DIR = Path(__file__).resolve().parent
HOME = Path.home()

# Most likely location based on your screenshot (edit if yours differs):
DEFAULT_PATH = (HOME / "Downloads" / "unzippped" / "UCI HAR Dataset"
                / "UCI HAR Dataset")


def find_dataset():
    """Find the folder that contains train/X_train.txt."""
    if len(sys.argv) > 1:
        candidates = [Path(sys.argv[1])]
    else:
        candidates = [DEFAULT_PATH]
    for c in candidates:
        if (c / "train" / "X_train.txt").exists():
            return c

    # Otherwise search the usual Downloads folders (incl. OneDrive-synced ones)
    for folder in (HOME / "Downloads", HOME / "OneDrive" / "Downloads",
                   HOME / "Desktop", HOME / "OneDrive" / "Desktop",
                   HOME / "Documents", HOME / "OneDrive" / "Documents"):
        if folder.exists():
            for f in folder.rglob("X_train.txt"):
                return f.parent.parent

    sys.exit(
        "Could not find the dataset.\n"
        "Run again with the folder path that contains 'train' and 'test':\n"
        '  python har_local.py "C:\\path\\to\\UCI HAR Dataset"'
    )


def read_txt(path):
    return pd.read_csv(path, sep=r"\s+", header=None)


def main():
    root = find_dataset()
    print("Dataset folder:", root)

    # Activity names from activity_labels.txt (e.g. "1 WALKING")
    labels = read_txt(root / "activity_labels.txt").set_index(0)[1]

    X_train = read_txt(root / "train" / "X_train.txt")
    y_train = read_txt(root / "train" / "y_train.txt")[0].map(labels)
    X_test = read_txt(root / "test" / "X_test.txt")
    y_test = read_txt(root / "test" / "y_test.txt")[0].map(labels)
    X_train.columns = X_train.columns.astype(str)
    X_test.columns = X_test.columns.astype(str)

    print(f"Train: {X_train.shape}   Test: {X_test.shape}")
    print("Missing values:", int(X_train.isnull().sum().sum()))
    print("\nTraining class counts:\n", y_train.value_counts())

    print("\nTraining Random Forest (takes a few seconds)...")
    model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")
    print(classification_report(y_test, y_pred))

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, xticks_rotation=45, cmap="Blues")
    disp.ax_.set_title("HAR - Random Forest")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    joblib.dump(model, BASE_DIR / "har_random_forest.joblib")
    print("Saved: confusion_matrix.png and har_random_forest.joblib in", BASE_DIR)


if __name__ == "__main__":
    main()
