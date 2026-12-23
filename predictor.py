import json, os

class Predictor:
    def __init__(self, path="model.json"):
        self.ok = os.path.exists(path)
        if self.ok:
            m = json.load(open(path))
            self.w = m["coef"]
            self.b = m["intercept"]
            self.lags = m["lags"]

    def predict(self, pm_hist, temp, hum):
        if not self.ok or len(pm_hist) < self.lags or temp is None or hum is None:
            return None
        lags = list(pm_hist)[::-1][:self.lags]      # newest first
        x = lags + [temp, hum]                      # same order as training
        return max(0.0, sum(w * v for w, v in zip(self.w, x)) + self.b)
