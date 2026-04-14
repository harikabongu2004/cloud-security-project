# train_model.py
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from joblib import dump

# 1. Synthetic dataset (normal vs ransomware-like)
np.random.seed(42)

normal = np.random.normal(
    loc=[200, 50, 40, 30],
    scale=[50, 10, 10, 10],
    size=(1000, 4)
)

anomalous = np.random.normal(
    loc=[1000, 400, 350, 200],
    scale=[100, 60, 50, 40],
    size=(50, 4)
)

data = np.vstack([normal, anomalous])
df = pd.DataFrame(data, columns=["api_calls", "file_ops", "reg_ops", "net_ops"])

# 2. IsolationForest model
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42
)

model.fit(df)

# 3. Save model
dump(model, "model_iforest.pkl")
print("✅ Model trained and saved as model_iforest.pkl")
