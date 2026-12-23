import argparse, json, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="log.csv")
ap.add_argument("--step", default="1min")
ap.add_argument("--lags", type=int, default=10)
ap.add_argument("--horizon", type=int, default=5)
a = ap.parse_args()

# 1. LOAD
df = pd.read_csv(a.file)
df["t"] = pd.to_datetime(df["time"], unit="s")
df = df.set_index("t")[["pm", "temp", "hum"]]
print("Rows loaded:", len(df))
print(df.describe().round(2))

# 2. CLEAN
df = df[(df["pm"] >= 0) & (df["pm"] < 1000)]
df = df.resample(a.step).mean()
df = df.interpolate(limit=5).dropna()
print("Rows after cleaning:", len(df))

# 3. FEATURES: last N values + temp + hum -> PM in the future
X = pd.concat({"pm_lag%d" % i: df["pm"].shift(i) for i in range(a.lags)}, axis=1)
X["temp"] = df["temp"]
X["hum"] = df["hum"]
y = df["pm"].shift(-a.horizon)
data = pd.concat([X, y.rename("y")], axis=1).dropna()
if len(data) < 200:
    sys.exit("Only %d usable rows. Collect more data first." % len(data))
X, y = data.drop(columns="y"), data["y"]

# 4. SPLIT BY TIME (first 80% train, last 20% test)
split = int(len(data) * 0.8)
Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
print("Train rows:", len(Xtr), " Test rows:", len(Xte))

# 5. TRAIN AND COMPARE
def score(name, pred):
    mae = mean_absolute_error(yte, pred)
    rmse = mean_squared_error(yte, pred) ** 0.5
    r2 = r2_score(yte, pred)
    print("%-9s MAE=%7.3f  RMSE=%7.3f  R2=%6.3f" % (name, mae, rmse, r2))
    return mae

mae_base = score("Baseline", Xte["pm_lag0"])      # "future = now"
lin = LinearRegression().fit(Xtr, ytr)
mae_lin = score("Linear", lin.predict(Xte))
rdg = Ridge(alpha=1.0).fit(Xtr, ytr)
mae_rdg = score("Ridge", rdg.predict(Xte))

best, name = (lin, "Linear") if mae_lin <= mae_rdg else (rdg, "Ridge")
print("Chosen model:", name)
if min(mae_lin, mae_rdg) >= mae_base:
    print("WARNING: model is not better than the baseline. Need more/varied data.")

# 6. SAVE FOR THE PI
json.dump({"features": list(X.columns), "coef": best.coef_.tolist(),
           "intercept": float(best.intercept_),
           "lags": a.lags, "horizon": a.horizon},
          open("model.json", "w"), indent=2)
print("Saved model.json")

# 7. PLOT
pred = best.predict(Xte)
n = min(300, len(yte))
plt.figure(figsize=(11, 4))
plt.plot(yte.values[:n], label="Actual")
plt.plot(pred[:n], label="Predicted")
plt.xlabel("Time steps"); plt.ylabel("PM2.5"); plt.legend()
plt.title("Predicted vs Actual PM2.5 (test set)")
plt.tight_layout(); plt.savefig("pred_vs_actual.png", dpi=150)
print("Saved pred_vs_actual.png")