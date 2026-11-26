# Edge-AI ECG Monitoring over IoT

An end-to-end IoT pipeline that sends a **heavily down-sampled ECG signal** from a (simulated) wearable sensor over MQTT, **reconstructs the full waveform at the edge** with a deep-learning model, detects cardiac anomalies, and streams everything to a **real-time web dashboard**.

The goal: cut sensor bandwidth and power by transmitting only a few points per heartbeat, and recover a clinically readable signal close to the patient instead of in the cloud.

## Results

| | |
|---|---|
| Bandwidth reduction | **96%** — 20 of 500 points per cardiac cycle are transmitted |
| Reconstruction quality | 85–95% (correlation with the original signal, synthetic test data) |
| Alert latency | under 5 s from sample to dashboard alert |

![Edge reconstruction](ecg_edge_lstm_reconstruction.png)

## Architecture

```mermaid
flowchart LR
    S[ECG sensor<br/>simulated, 20 pts/cycle] -->|MQTT ecg/data| B[(Mosquitto broker)]
    B --> E[Edge receiver<br/>BiLSTM + Gaussian Process fusion]
    E -->|ecg/reconstructed<br/>ecg/metrics<br/>ecg/alerts| B
    B --> BR[MQTT → WebSocket bridge]
    BR -->|ws://:8765| D[Browser dashboard]
```

## How it works

1. **Sensor (`ECG Sender.py`)** — generates a realistic ECG cycle (P, QRS, T waves) with sensor noise, keeps 20 of 500 samples per cycle and publishes them as JSON over MQTT.
2. **Edge model (`LSTM model improved.py`)** — a bidirectional LSTM trained on 300 augmented cycles (amplitude variation, variable noise, baseline wander) to predict the next 25 samples from a 50-sample window (multi-step forecasting), with early stopping and learning-rate scheduling.
3. **Edge receiver (`ECG Receiver Dashboard.py`)** — interpolates the sparse stream, reconstructs it with the LSTM *and* a Gaussian Process regressor (RBF + white-noise kernel), fuses the two adaptively and keeps whichever reconstruction has the lowest error. It computes heart rate and RR-interval variability and publishes metrics and alerts.
4. **Alerting** — bradycardia, tachycardia and possible arrhythmia (high RR variability) are raised as MQTT events.
5. **Bridge + dashboard** — an asyncio WebSocket server rebroadcasts MQTT topics to the browser, which plots the live signal, reconstruction quality (LSTM vs GP vs fusion), BPM and alerts.

## Engineering decisions

- **Edge, not cloud.** Reconstruction runs next to the sensor gateway, so only compressed data leaves the device and alerts do not depend on a round trip to the cloud.
- **Model fusion with a fallback.** The LSTM captures waveform morphology; the Gaussian Process is robust on short, noisy windows. Comparing MSE and correlation online avoids trusting a single model.
- **Pub/sub everywhere.** Sensor, edge node and UI are decoupled through MQTT topics; the dashboard is just another subscriber via the WebSocket bridge.
- **Graceful model loading.** The receiver prefers the improved multi-step model and falls back to the original single-step model if it is missing.

## Run it

```bash
pip install tensorflow paho-mqtt matplotlib numpy scipy scikit-learn websockets
mosquitto -c mosquitto_websocket.conf -v
```

**Dashboard mode** (separate terminals):

```bash
python "ECG Bridge.py"
python "ECG Receiver Dashboard.py"
python "ECG Sender.py"
python -m http.server 8888   # then open http://localhost:8888/ECG_Dashboard_Complete.html
```

**Terminal mode:** run `python "ECG Receiver LSTM.py"` then `python "ECG Sender.py"`; stop with `Ctrl+C` to get the full analysis plots.

To retrain the model: `python "LSTM model improved.py"` (produces `ecg_lstm_model_improved.keras`).

## Files

| File | Role |
|---|---|
| `ECG Sender.py` | Simulated IoT sensor |
| `LSTM model.py` / `LSTM model improved.py` | Model training (single-step / multi-step BiLSTM) |
| `ECG Receiver LSTM.py` | Edge receiver, terminal mode |
| `ECG Receiver Dashboard.py` | Edge receiver with fusion, metrics and alerts |
| `ECG Bridge.py` | MQTT → WebSocket bridge |
| `ECG_Dashboard_Complete.html` | Real-time web dashboard |

## Limitations

Signals are synthetic, so the reported reconstruction quality is on simulated data, not on clinical recordings (e.g. MIT-BIH). Alert thresholds are illustrative and the system is not a medical device.

## Stack

Python · TensorFlow/Keras (BiLSTM) · scikit-learn (Gaussian Process) · MQTT (Mosquitto, paho-mqtt) · WebSocket (asyncio) · HTML/JS
