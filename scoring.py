"""Validate dispatch records and apply the trained ranking model."""
import numpy as np
import pandas as pd
from schema import CATEGORICAL, FEATURES, NUMERIC
def score_orders(pipeline, orders, threshold):
  required = ["order_id", *FEATURES]
  missing = [column for column in required if column not in orders]
  if missing:
    raise ValueError("Missing columns: " + ", ".join(missing))
  if orders.empty:
    raise ValueError("Provide at least one order.")
    orders = orders[required].copy()
  ids = orders["order_id"].astype("string").str.strip()
  if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
    raise ValueError("Order IDs must be present and unique.")
    orders["order_id"] = ids
  for name, (_, low, high, _) in NUMERIC.items():
    raw = orders[name]
    values = pd.to_numeric(raw, errors="coerce")
    invalid = raw.notna() & (values.isna() | ~values.between(low, high))
    if invalid.any():
      raise ValueError(f"{name} must be numeric and between {low} and {high}.")
    orders[name] = values
  for name, (_, choices) in CATEGORICAL.items():
    values = orders[name].astype("string").str.strip()
    if (values.notna() & ~values.isin(choices)).any():
      raise ValueError(f"{name} must be one of {', '.join(choices)}.")
    orders[name] = values.astype(object).where(values.notna(), np.nan)
  required_values = ["distance_km", "backlog", "promise_hours", "zone", "weekend"]
  if orders[required_values].isna().any().any():
    raise ValueError("Only parcel_kg and weather may be blank.")
  orders["late_score"] = pipeline.predict_proba(orders[FEATURES])[:, 1]
  orders["review_recommended"] = orders["late_score"] >= threshold
  return orders.sort_values(["late_score", "order_id"], ascending=[False, True]).reset_index(drop=True)