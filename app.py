"""Streamlit interface for reviewing orders before dispatch."""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from schema import CATEGORICAL, NUMERIC
from scoring import score_orders
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
@st.cache_resource
def load_model():
  return joblib.load(OUT / "delivery_model.joblib")
st.set_page_config(page_title="Delivery Risk Monitor", layout="wide")
st.title("Delivery Risk Monitor")
st.write("Score orders before dispatch and prioritize them for review.")
st.caption("Portfolio demonstration using fictional orders.")
try:
   model = load_model()
   metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
except FileNotFoundError:
   st.error("Model files are missing. Run python train_model.py from the project folder.")
   st.stop()

threshold = metrics["threshold"]
single, batch, evaluation = st.tabs(["Single order", "Batch review", "Model evaluation"])

with single:
   with st.form("order"):
     groups = st.columns(2)
     inputs = {"order_id": "DEMO-001"}
     with groups[0]:
        for name, (label, low, high, default) in NUMERIC.items():
           inputs[name] = st.number_input(label, min_value=low, max_value=high, value=default)
     with groups[1]:
      for name, (label, choices) in CATEGORICAL.items():
         inputs[name] = st.selectbox(label, choices)
     submitted = st.form_submit_button("Score order", type="primary")
   if submitted:
     row = score_orders(model, pd.DataFrame([inputs]), threshold).iloc[0]
     st.metric("Estimated late-delivery risk", f"{row.late_score:.1%}")
     if row.review_recommended:
        st.warning("Review recommended")
     else:
        st.success("Standard dispatch")
        st.caption(f"Review threshold {threshold:.0%}")

with batch:
   sample = ROOT / "data" / "orders_to_score.csv"
   st.download_button("Download sample CSV", sample.read_bytes(), sample.name, "text/csv")
   uploaded = st.file_uploader("Upload an orders CSV", type="csv")
   use_sample = st.checkbox("Use the included 500-order batch", value=True) 
   capacity = st.number_input("Maximum orders to review", min_value=1, max_value=10000, value=50)
   source = uploaded if uploaded is not None else (sample if use_sample else None)
   if source is not None:
      try:
        orders = pd.read_csv(
           source, dtype={"order_id": "string"}, keep_default_na=False, na_values=[""]
                                      )
        ranked = score_orders(model, orders, threshold)
      except (ValueError, UnicodeError) as exc:
         st.error(f"Check the CSV. {exc}")
      else:
         flagged = ranked[ranked.review_recommended]
         queue = flagged.head(capacity)
         a, b, c = st.columns(3)
         a.metric("Scored orders", len(ranked))
         b.metric("Above review threshold", len(flagged))
         c.metric("Orders in review queue", len(queue))
         st.dataframe(queue, hide_index=True)
         st.download_button("Download review queue", queue.to_csv(index=False), "review_queue.csv", "text/csv")
         st.download_button("Download all scores", ranked.to_csv(index=False), "scored_orders.csv", "text/csv")

with evaluation:
   st.subheader(metrics["selected_model"])
   st.caption(f"Held-out test set of {metrics['split_sizes']['test']:,} fictional orders.")
   a, b, c = st.columns(3)
   a.metric("ROC AUC", f"{metrics['test_roc_auc']:.3f}")
   b.metric("Average precision", f"{metrics['test_average_precision']:.3f}")
   c.metric("Late orders caught", f"{metrics['chosen_policy']['recall']:.1%}")
   policies = pd.DataFrame([metrics["default_policy"], metrics["chosen_policy"]])
   st.dataframe(policies[["threshold", "precision", "recall", "flagged", "fp", "fn", "cost"]], hide_index=True)
   st.caption(
       "Illustrative cost = 4 x missed late orders + 1 x unnecessary reviews. "
         "The table assumes review capacity is unlimited."
           )