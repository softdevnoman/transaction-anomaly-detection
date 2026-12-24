import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

from pathlib import Path

project_dir = Path(__file__).resolve().parent
csv_path = project_dir / "data" / "transactions.csv"

df = pd.read_csv(csv_path)

print("First five rows:")
print(df.head())

X = df[["amount", "time_of_day", "location_id", "merchant_type"]].values

# feature scaling 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

db = DBSCAN(eps=0.9, min_samples=4)
db_labels = db.fit_predict(X_scaled)
df["dbscan_cluster"] = db_labels
df["dbscan_anomaly"] = db_labels == -1

print("DBSCAN anomalies found:", df["dbscan_anomaly"].sum())
print(df[df["dbscan_anomaly"]][["amount","time_of_day","location_id","merchant_type"]])

iso = IsolationForest(contamination=0.1, random_state=42)
iso_labels = iso.fit_predict(X_scaled)          # -1 = anomaly, 1 = normal
iso_scores = iso.decision_function(X_scaled)    # lower = more anomalous
df["iso_anomaly"] = iso_labels == -1

print("\nIsolation Forest anomalies found:", df["iso_anomaly"].sum())
print(df[df["iso_anomaly"]][["amount","time_of_day","location_id","merchant_type"]])
plt.figure(figsize=(8,6))
normal = df[~df["dbscan_anomaly"]]
anomaly = df[df["dbscan_anomaly"]]
plt.scatter(normal["amount"], normal["time_of_day"], c="blue", label="Normal", alpha=0.7)
plt.scatter(anomaly["amount"], anomaly["time_of_day"], c="red", marker="X", s=120, label="Noise/Anomaly")
plt.xlabel("amount"); plt.ylabel("time_of_day")
plt.title("DBSCAN Detected Anomalies")
plt.legend()
output_dir = project_dir / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "transaction_anomalies.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Plot saved to {output_path}")