"""Shared feature contract for data generation, training and inference."""
NUMERIC = {
    "distance_km": ("Route distance (km)", 1.0, 120.0, 25.0),
    "parcel_kg": ("Parcel weight (kg)", 0.1, 25.0, 3.0),
    "backlog": ("Depot backlog (orders)", 0, 180, 55),
    "promise_hours": ("Hours until promised delivery", 2, 48, 12),
}
CATEGORICAL = {
    "weather": ("Weather forecast", ["Clear", "Rain", "Storm"]),
    "zone": ("Delivery zone", ["Urban", "Suburban", "Rural"]),
    "weekend": ("Weekend dispatch", ["No", "Yes"]),
}
FEATURES = list(NUMERIC) + list(CATEGORICAL)
TARGET = "late"