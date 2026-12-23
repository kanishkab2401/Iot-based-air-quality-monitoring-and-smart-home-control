# IoT Based Air Quality Monitoring and Smart Home Control

An end-to-end IoT system that measures indoor air quality, **predicts PM2.5 three hours ahead with machine learning**, and automatically switches home devices (exhaust fan, air purifier, light, curtains, buzzer) when air quality gets dangerous. It also sends instant WhatsApp alerts on gas leaks.

Built as a Major Project (B.Tech CSE, Jaypee Institute of Information Technology, Noida) by a team of three.

> **This repository currently contains the machine learning module** (data preparation, model training, prediction and evaluation). See [Team and Contributions](#team-and-contributions) for who built what.

---

## How the Whole System Works

```
 Sensors (MQ-6 LPG, MQ-7 CO, DHT11)
              |
          Arduino          reads every 2 s, averages readings
              | USB serial
        Raspberry Pi 3B+   uploads to the cloud every 15 s
              |            + runs the PM2.5 predictor locally
        ThingSpeak cloud   stores and visualises time series
              |
          Node-RED         evaluates threshold rules
              | MQTT (Mosquitto)
   Simulated smart home devices + live dashboard
              |
     Twilio WhatsApp alert (on gas hazard)
```

**Automation rules**

- LPG above threshold: exhaust fan and buzzer ON, light OFF, WhatsApp alert sent
- PM2.5 above limit (measured **or predicted**): air purifier ON

## Machine Learning Module (this repository)

The model predicts **PM2.5 three hours ahead** from the last ten hourly PM2.5 values plus temperature and humidity. It is deliberately lightweight: the trained model is saved as a small `model.json` file, so the Raspberry Pi can predict with a simple weighted sum, with no cloud dependency.

| Item | Detail |
|---|---|
| Dataset | [Beijing PM2.5 Data](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) (UCI), 2010 to 2014 |
| Samples | 41,757 hourly records |
| Features | 12 (ten PM2.5 lags, temperature, humidity) |
| Forecast horizon | 3 hours |
| Split | 80 / 20, time-ordered (no future data leaks into training) |
| Models compared | Persistence baseline, Linear Regression, Ridge |
| Libraries | pandas, scikit-learn, matplotlib |

### Results (held-out test set, 8,454 samples)

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---|---|
| Persistence baseline (future = now) | 25.14 | 42.14 | 0.800 |
| **Linear Regression (selected)** | 25.70 | **40.88** | **0.812** |

The linear model explains about 81% of the variance and improves RMSE over the baseline. Ridge regression gave identical scores. As expected for a linear model, it follows slow trends well but lags behind sudden spikes, so the automation layer also checks real-time readings instead of relying on the prediction alone.

![Predicted vs actual PM2.5](pred_vs_actual.png)

## Repository Contents

| File | Purpose |
|---|---|
| `convert_beijing.py` | Cleans the raw Beijing dataset and writes `beijing_log.csv` |
| `train_model.py` | Trains and compares the models, saves the best one to `model.json` |
| `predictor.py` | Lightweight predictor that loads `model.json` (runs on the Raspberry Pi) |
| `replay_test.py` | Replays the test portion of the data through the predictor and reports MAE |
| `beijing_log.csv` | Prepared dataset (time, PM2.5, temperature, humidity) |
| `model.json` | Trained model: coefficients, intercept, lags and horizon |
| `pred_vs_actual.png` | Actual vs predicted PM2.5 on the test set |
| `requirements.txt` | Python dependencies |

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/kanishkab2401/Iot-based-air-quality-monitoring-and-smart-home-control.git
cd Iot-based-air-quality-monitoring-and-smart-home-control
```

**2. Create a virtual environment and install dependencies**

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**3. Train the model**

```bash
python train_model.py --file beijing_log.csv --step 1h --lags 10 --horizon 3
```

This prints MAE, RMSE and R² for the baseline, Linear Regression and Ridge, then saves the best model to `model.json`.

**4. Verify with a replay test**

```bash
python replay_test.py beijing_log.csv 1h 3
```

The replay MAE should match the test MAE from training (25.70 µg/m³).

## Tech Stack

**Hardware:** Arduino, Raspberry Pi 3B+, MQ-6 (LPG) sensor, MQ-7 (CO) sensor, DHT11 (temperature and humidity)
**Software and services:** Python, scikit-learn, pandas, matplotlib, ThingSpeak (REST API), Node-RED, MQTT (Mosquitto), Twilio WhatsApp API

## Limitations and Future Work

- The prototype has no dust sensor, so PM2.5 values come from the public Beijing dataset.
- The dataset has no relative humidity, so dew point was used for training while the DHT11 reports relative humidity. The effect is small, but the model should be retrained on logged ThingSpeak data.
- A linear model cannot capture sudden non-linear events. LSTM and GRU models are the planned next step.

## Team and Contributions

| Name | Contribution |
|---|---|
| **Kanishka Bhatia** | Node-RED automation and threshold rules, Mosquitto MQTT broker and device dashboards, Twilio WhatsApp alerts, ThingSpeak channel setup, testing and latency measurement |
| **Riya Sagar** | Beijing data preparation, model training and evaluation, `model.json` export and `predictor.py`, Raspberry Pi upload script |
| **Saniya Agarwal** | Hardware design and wiring, Arduino sketch, sensor calibration and threshold setting |

Supervised by Dr. Vikash, Department of CSE and IT, Jaypee Institute of Information Technology, Noida.

## Dataset Citation

Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H., and Chen, S. X. (2015). *Assessing Beijing's PM2.5 pollution: Severity, weather impact, APEC and winter heating.* Proceedings of the Royal Society A, 471(2182).
