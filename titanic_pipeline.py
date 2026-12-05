"""
Capstone: end-to-end prediction pipeline (Titanic survival).

Usage:
    python titanic_pipeline.py train                    # raw data -> model + error analysis
    python titanic_pipeline.py predict --input new.csv  # raw rows -> predictions

Install: pip install pandas numpy scikit-learn joblib
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
RAW_PATH = Path("data/raw/titanic.csv")
MODEL_PATH = Path("outputs/model.joblib")
OUT_DIR = Path("outputs")
TARGET = "survived"

# 'boat' and 'body' are only known AFTER the outcome (data leakage) -> dropped.
LEAKY = ["boat", "body"]
NUM = ["age", "fare", "sibsp", "parch", "family_size", "pclass"]
CAT = ["sex", "embarked", "title", "deck"]


# ---------- 1. Data ----------
DATA_URL = ("https://raw.githubusercontent.com/datasciencedojo/datasets/"
            "master/titanic.csv")


def load_raw() -> pd.DataFrame:
    """Load raw data; download the CSV once and cache it locally."""
    if not RAW_PATH.exists():
        print("Downloading Titanic dataset (first run only)...")
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            pd.read_csv(DATA_URL).to_csv(RAW_PATH, index=False)
        except Exception as e:
            raise SystemExit(
                f"Download failed ({e}).\nDownload a Titanic CSV manually "
                f"(e.g. Kaggle train.csv) and save it as {RAW_PATH}")
    df = pd.read_csv(RAW_PATH)
    df.columns = df.columns.str.lower()
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw columns into model features. Works for train and new data."""
    df = df.copy()
    df["title"] = df["name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    common = {"Mr", "Mrs", "Miss", "Master"}
    df["title"] = df["title"].where(df["title"].isin(common), "Other")
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["deck"] = df["cabin"].astype(str).str[0].replace("n", "U")
    for c in CAT:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


# ---------- 2. Model ----------
def build_pipeline(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    return Pipeline([("pre", pre), ("model", model)])


# ---------- 3. Error analysis ----------
def error_analysis(X_test, y_test, pred, proba) -> None:
    res = X_test.copy()
    res["actual"], res["predicted"], res["p_survive"] = y_test.values, pred, proba
    res["wrong"] = res["actual"] != res["predicted"]
    res["age_group"] = pd.cut(res["age"], [0, 12, 18, 40, 60, 100],
                              labels=["child", "teen", "adult", "mid", "senior"])
    res["age_group"] = res["age_group"].astype(object).fillna("missing")

    tn, fp, fn, tp = confusion_matrix(res["actual"], res["predicted"]).ravel()
    print(f"\nConfusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    print("\nError rate by segment (where is the model weakest?):")
    for col in ["sex", "pclass", "age_group", "title", "embarked"]:
        t = res.groupby(col, dropna=False)["wrong"].agg(["mean", "count"])
        print(f"\n  by {col}\n" + t.round(3).to_string())

    errors = res[res["wrong"]].copy()
    errors["confidence"] = np.where(errors["predicted"] == 1,
                                    errors["p_survive"], 1 - errors["p_survive"])
    errors = errors.sort_values("confidence", ascending=False)
    OUT_DIR.mkdir(exist_ok=True)
    errors.to_csv(OUT_DIR / "errors.csv", index=False)
    print(f"\nSaved {len(errors)} misclassified rows to outputs/errors.csv")
    print("Most confident mistakes:")
    print(errors[["name", "sex", "age", "pclass", "actual", "p_survive"]]
          .head(5).to_string(index=False))


# ---------- Commands ----------
def train() -> None:
    df = load_raw().drop(columns=LEAKY, errors="ignore")
    df[TARGET] = df[TARGET].astype(int)
    df = add_features(df)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = {}
    for name, m in candidates.items():
        s = cross_val_score(build_pipeline(m), X_tr, y_tr, cv=cv, scoring="roc_auc")
        scores[name] = s.mean()
        print(f"CV ROC-AUC {name}: {s.mean():.3f} (+/- {s.std():.3f})")

    best = max(scores, key=scores.get)
    print(f"\nChosen model: {best}")
    pipe = build_pipeline(candidates[best]).fit(X_tr, y_tr)

    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {"model": best,
               "accuracy": accuracy_score(y_te, pred),
               "f1": f1_score(y_te, pred),
               "roc_auc": roc_auc_score(y_te, proba),
               "baseline_accuracy": float(max(y_te.mean(), 1 - y_te.mean()))}
    print("\nTest metrics:", json.dumps(metrics, indent=2))

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(pipe, MODEL_PATH)
    error_analysis(X_te, y_te, pred, proba)


def predict(input_csv: str) -> None:
    pipe = joblib.load(MODEL_PATH)
    df = pd.read_csv(input_csv)
    df.columns = df.columns.str.lower()
    feats = add_features(df.drop(columns=LEAKY + [TARGET], errors="ignore"))
    df["p_survive"] = pipe.predict_proba(feats)[:, 1].round(3)
    df["prediction"] = (df["p_survive"] >= 0.5).astype(int)
    out = OUT_DIR / "predictions.csv"
    df.to_csv(out, index=False)
    print(f"Saved predictions to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="train", choices=["train", "predict"])
    ap.add_argument("--input", help="CSV with raw rows (for predict)")
    args = ap.parse_args()
    if args.command == "train":
        train()
    else:
        if not args.input:
            ap.error("predict needs --input")
        predict(args.input)
