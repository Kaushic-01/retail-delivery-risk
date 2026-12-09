import json
from pathlib import Path
import pandas as pd
artifacts = Path("artifacts")
metrics = json.loads((artifacts / "metrics.json").read_text())
orders = pd.read_csv(artifacts / "test_scores.csv")
eligible = orders[orders.late_score >= metrics["threshold"]]
queue = eligible.sort_values(["late_score", "order_id"], ascending=[False, True]).head(50)
caught = queue.late.sum()
print(f"Reviewed {len(queue)}, caught {caught} late orders.")
print(f"Queue precision: {caught / len(queue):.1%}")
print(f"Share of all test late orders caught: {caught / orders.late.sum():.1%}")