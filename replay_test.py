import sys
import pandas as pd
from sklearn.metrics import mean_absolute_error
from predictor import Predictor

file, step, horizon = sys.argv[1], sys.argv[2], int(sys.argv[3])
df = pd.read_csv(file)
df["t"] = pd.to_datetime(df["time"], unit="s")
df = df.set_index("t")[["pm", "temp", "hum"]]
df = df[(df["pm"] >= 0) & (df["pm"] < 1000)]
df = df.resample(step).mean().interpolate(limit=5).dropna()

p = Predictor("model.json")
hist, preds, actual = [], [], []
start = int(len(df) * 0.8)
for i in range(len(df) - horizon):
    hist.append(df["pm"].iloc[i])
    hist = hist[-p.lags:]
    if i >= start:
        r = p.predict(hist, df["temp"].iloc[i], df["hum"].iloc[i])
        if r is not None:
            preds.append(r)
            actual.append(df["pm"].iloc[i + horizon])
print("Replay MAE:", round(mean_absolute_error(actual, preds), 3))