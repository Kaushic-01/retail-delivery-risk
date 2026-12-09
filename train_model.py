"""Fit candidate pipelines, select a policy on validation data and export results."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
 precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from schema import CATEGORICAL, FEATURES, NUMERIC, TARGET
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
MISSED_LATE_COST = 4
UNNECESSARY_REVIEW_COST = 1
def load_and_split():
 data = pd.read_csv(ROOT / "data" / "historical_orders.csv").drop_duplicates()
 if data.order_id.duplicated().any():
    raise ValueError("Each historical order must have exactly one record.")
 train, remaining = train_test_split(data, test_size=.4, stratify=data[TARGET], random_state=42)
 validation, test = train_test_split(
 remaining, test_size=.5, stratify=remaining[TARGET], random_state=42
 )
 return train, validation, test

def fit_candidates(train, validation):
    candidates = {
        "Prior baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=500),
        "Random forest": RandomForestClassifier(
            n_estimators=120, min_samples_leaf=12, random_state=42, n_jobs=2
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=110, max_leaf_nodes=12, learning_rate=0.07, random_state=42
        ),
    }
    results, models = [], {}

    for name, estimator in candidates.items():
        preprocessor = ColumnTransformer([
            ("numbers", make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
            ), list(NUMERIC)),
            ("categories", make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), list(CATEGORICAL)),
        ])
        pipeline = make_pipeline(preprocessor, estimator)
        pipeline.fit(train[FEATURES], train[TARGET])
        scores = pipeline.predict_proba(validation[FEATURES])[:, 1]
        results.append({
            "model": name,
            "average_precision": average_precision_score(validation[TARGET], scores),
            "roc_auc": roc_auc_score(validation[TARGET], scores),
        })
        models[name] = pipeline

    return pd.DataFrame(results).sort_values("average_precision", ascending=False), models

def evaluate_policy(actual, scores, threshold):
  flagged = scores >= threshold
  tn, fp, fn, tp = confusion_matrix(actual, flagged, labels=[0, 1]).ravel().tolist()
  precision, recall, f1, _ = precision_recall_fscore_support(
     actual, flagged, average="binary", zero_division=0
       )
  return {
     "threshold": float(threshold), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
       "precision": float(precision), "recall": float(recall), "f1": float(f1),
         "flagged": fp + tp, "cost": MISSED_LATE_COST * fn + UNNECESSARY_REVIEW_COST * fp,
           }

def threshold_table(actual, scores):
   rows = [evaluate_policy(actual, scores, t) for t in np.linspace(0, 1, 101)]
   return pd.DataFrame(rows).sort_values(["cost", "flagged", "threshold"])

def main():
  train, validation, test = load_and_split()
  comparison, models = fit_candidates(train, validation)
  winner = comparison.iloc[0]["model"]
  pipeline = models[winner]
  validation_scores = pipeline.predict_proba(validation[FEATURES])[:, 1]
  thresholds = threshold_table(validation[TARGET], validation_scores)
  threshold = float(thresholds.iloc[0]["threshold"])
  test_scores = pipeline.predict_proba(test[FEATURES])[:, 1]
  metrics = {
     "selected_model": winner, "threshold": threshold,
       "split_sizes": dict(train=len(train), validation=len(validation), test=len(test)),
         "test_late_rate": float(test[TARGET].mean()),
           "test_average_precision": average_precision_score(test[TARGET], test_scores),
             "test_roc_auc": roc_auc_score(test[TARGET], test_scores),
               "test_brier_score": brier_score_loss(test[TARGET], test_scores),
                 "chosen_policy": evaluate_policy(test[TARGET], test_scores, threshold),
                   "default_policy": evaluate_policy(test[TARGET], test_scores, .5),
                     }
  OUT.mkdir(exist_ok=True)
  joblib.dump(pipeline, OUT / "delivery_model.joblib", compress=3)
  (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
  comparison.to_csv(OUT / "validation_models.csv", index=False)
  thresholds.to_csv(OUT / "validation_thresholds.csv", index=False)
  pd.DataFrame({"order_id": test.order_id, TARGET: test[TARGET], "late_score": test_scores}).to_csv(
     OUT / "test_scores.csv", index=False
       )
  print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
   main()