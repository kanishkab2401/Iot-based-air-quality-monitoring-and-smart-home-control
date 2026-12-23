import pandas as pd
d = pd.read_csv(r"beijing+pm2+5+data\PRSA_data_2010.1.1-2014.12.31.csv")
d = d.dropna(subset=["pm2.5"])
d["t"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
out = pd.DataFrame({
    "time": (d["t"] - pd.Timestamp("1970-01-01")).dt.total_seconds(),
    "pm": d["pm2.5"], "temp": d["TEMP"], "hum": d["DEWP"],   # dew point stands in for humidity
})
out.to_csv("beijing_log.csv", index=False)
print("Saved", len(out), "rows")