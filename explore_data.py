"""Explore training orders and save a chart locally."""
from pathlib import Path
import matplotlib.pyplot as plt
from train_model import load_and_split
from schema import TARGET
train, validation, test = load_and_split()
print("Split sizes:", len(train), len(validation), len(test))
print(train.head().to_string(index=False))
print("Blank values by column:\n", train.isna().sum().to_string())
print("Late share:", round(train[TARGET].mean(), 3))
print(train.groupby("weather")[TARGET].agg(orders="size", late_share="mean"))
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
counts = train[TARGET].map({0: "On time", 1: "Late"}).value_counts()
counts.plot.bar(ax=axes[0], title="Training outcomes", rot=0)
by_weather = train.groupby("weather")[TARGET].mean()
by_weather.plot.bar(ax=axes[1], title="Training late share by forecast", rot=0)
axes[0].set_ylabel("Orders")
axes[1].set_ylabel("Share late")
fig.tight_layout()
Path("reports").mkdir(exist_ok=True)
fig.savefig("reports/training_exploration.png", dpi=150)