"""Generate reproducible fictional dispatch records with noisy outcomes."""
from pathlib import Path
import numpy as np
import pandas as pd
from schema import FEATURES, TARGET
ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
n = 5500
frame = pd.DataFrame({
    "order_id": [f"ORD-{i:05d}" for i in range(1, n + 1)],
    "distance_km": rng.gamma(2.5, 11, n).clip(1, 120).round(1),
    "parcel_kg": rng.lognormal(1, 0.85, n).clip(0.1, 25).round(1),
    "backlog": rng.normal(65, 32, n).clip(0, 180).astype(int),
    "promise_hours": rng.choice([4, 8, 12, 24, 36, 48], n, p=[.1,.2,.25,.25,.15,.05]),
    "weather": rng.choice(["Clear", "Rain", "Storm"], n, p=[.68,.25,.07]),
    "zone": rng.choice(["Urban", "Suburban", "Rural"], n, p=[.48,.33,.19]),
    "weekend": rng.choice(["No", "Yes"], n, p=[.71,.29]),
})
f = frame
log_odds = (
    -2.65 + .035 * f.distance_km + .018 * f.backlog - .073 * f.promise_hours
    + .055 * f.parcel_kg + .40 * (f.weather == "Rain") + 1.15 * (f.weather == "Storm")
    + .45 * (f.zone == "Rural") + .24 * (f.weekend == "Yes")
    + 1.55 * ((f.backlog > 95) & (f.promise_hours <= 12))
    + 1.25 * ((f.distance_km > 35) & (f.weather == "Storm"))
    + rng.normal(0, .45, n)
)
frame[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
for column in ["parcel_kg", "weather"]:
    frame.loc[rng.random(n) < .04, column] = np.nan
(ROOT / "data").mkdir(exist_ok=True)
frame.iloc[:5000].to_csv(ROOT / "data" / "historical_orders.csv", index=False)
frame.iloc[5000:][["order_id", *FEATURES]].to_csv(ROOT / "data" / "orders_to_score.csv", index=False)