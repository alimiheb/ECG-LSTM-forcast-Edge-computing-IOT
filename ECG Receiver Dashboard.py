import paho.mqtt.client as mqtt
import json
import numpy as np
from tensorflow.keras.models import load_model
from scipy.signal import find_peaks
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
import time

print("🖥️  Edge Computing - Récepteur ECG AVANCÉ avec Dashboard")
print("=" * 60)

# Chargement du modèle LSTM
print("\n📂 Chargement du modèle LSTM...")
MODEL_IMPROVED = 'ecg_lstm_model_improved.keras'
MODEL_ORIGINAL = 'ecg_lstm_model.h5'

model = None
model_type = None
PREDICTION_HORIZON = 25

try:
    model = load_model(MODEL_IMPROVED, compile=False)
    model_type = "AMÉLIORÉ (Multi-step)"
    print(f"✅ Modèle LSTM AMÉLIORÉ chargé!")
except Exception as e:
    try:
        model = load_model(MODEL_ORIGINAL, compile=False)
        model_type = "ORIGINAL (Single-step)"
        PREDICTION_HORIZON = 1
        print(f"✅ Modèle LSTM ORIGINAL chargé!")
    except Exception as e2:
        print(f"❌ Erreur: {e2}")
        exit(1)

# Stockage des données
donnees_recues = []
SEQUENCE_LENGTH = 50
cycle_count = 0
total_points = 0

# Configuration MQTT
BROKER = "localhost"
PORT = 1883
TOPIC_IN = "ecg/data"
TOPIC_METRICS = "ecg/metrics"
TOPIC_ALERTS = "ecg/alerts"
TOPIC_RECONSTRUCTED = "ecg/reconstructed"

def publish_metrics(client, metrics):
    """Publie les métriques LSTM sur MQTT"""
    try:
        client.publish(TOPIC_METRICS, json.dumps(metrics))
    except Exception as e:
        print(f"⚠️  Erreur publication métriques: {e}")

def publish_alert(client, alert):
    """Publie une alerte médicale sur MQTT"""
    try:
        client.publish(TOPIC_ALERTS, json.dumps(alert))
        print(f"🚨 ALERTE: {alert['message']}")
    except Exception as e:
        print(f"⚠️  Erreur publication alerte: {e}")

def publish_reconstructed_point(client, timestamp, amplitude):
    """Publie un point reconstruit"""
    try:
        data = {"timestamp": timestamp, "amplitude": amplitude, "type": "reconstructed"}
        client.publish(TOPIC_RECONSTRUCTED, json.dumps(data))
    except Exception as e:
        pass

def detect_anomalies(signal, timestamps):
    """Détecte les anomalies cardiaques"""
    alerts = []
    
    # Détection des pics R
    peaks, properties = find_peaks(signal, height=np.max(signal)*0.5, distance=20)
    
    if len(peaks) > 1:
        # Calcul fréquence cardiaque
        rr_intervals = np.diff(timestamps[peaks])
        avg_rr = np.mean(rr_intervals)
        bpm = 60 / avg_rr if avg_rr > 0 else 0
        
        # Alerte bradycardie
        if bpm < 60:
            alerts.append({
                "type": "BRADYCARDIE",
                "severity": "warning",
                "message": f"Fréquence cardiaque basse: {bpm:.0f} BPM (< 60)",
                "value": bpm,
                "timestamp": time.time()
            })
        
        # Alerte tachycardie
        elif bpm > 100:
            alerts.append({
                "type": "TACHYCARDIE",
                "severity": "warning" if bpm < 120 else "critical",
                "message": f"Fréquence cardiaque élevée: {bpm:.0f} BPM (> 100)",
                "value": bpm,
                "timestamp": time.time()
            })
        
        # Variabilité RR (arythmie)
        if len(rr_intervals) > 2:
            rr_std = np.std(rr_intervals)
            if rr_std > 0.15:  # Variabilité élevée
                alerts.append({
                    "type": "ARYTHMIE_POSSIBLE",
                    "severity": "info",
                    "message": f"Variabilité RR élevée: {rr_std:.3f}s (possible arythmie)",
                    "value": rr_std,
                    "timestamp": time.time()
                })
    
    # Détection amplitude anormale
    if np.max(signal) > 1.5:
        alerts.append({
            "type": "AMPLITUDE_ELEVEE",
            "severity": "info",
            "message": f"Amplitude anormalement élevée: {np.max(signal):.2f} mV",
            "value": float(np.max(signal)),
            "timestamp": time.time()
        })
    
    return alerts

def reconstruct_and_analyze(client):
    """Reconstruction LSTM et analyse en temps réel"""
    global cycle_count, total_points
    
    if len(donnees_recues) < SEQUENCE_LENGTH:
        return
    
    # Extraction des données
    timestamps = np.array([d['timestamp'] for d in donnees_recues])
    amplitudes = np.array([d['amplitude'] for d in donnees_recues])
    
    # Interpolation linéaire
    t_dense = np.linspace(timestamps[0], timestamps[-1], len(timestamps)*25)
    signal_interp = np.interp(t_dense, timestamps, amplitudes)
    
    # Reconstruction LSTM avec GP Fusion
    sequence_data = signal_interp[:SEQUENCE_LENGTH].reshape(-1, 1)
    predictions = []
    
    # Reconstruction
    for i in range(SEQUENCE_LENGTH, len(signal_interp), PREDICTION_HORIZON):
        sequence = sequence_data[-SEQUENCE_LENGTH:].reshape(1, SEQUENCE_LENGTH, 1)
        
        if model_type == "AMÉLIORÉ (Multi-step)":
            pred = model.predict(sequence, verbose=0)[0]
            pred = pred[:min(PREDICTION_HORIZON, len(signal_interp) - i)]
        else:
            pred = np.array([model.predict(sequence, verbose=0)[0, 0]])
        
        predictions.extend(pred)
        sequence_data = np.vstack([sequence_data, pred.reshape(-1, 1)])
        
        if i >= len(signal_interp) - PREDICTION_HORIZON:
            break
    
    predictions_lstm = np.array(predictions)
    
    # Gaussian Process pour comparaison
    X = timestamps.reshape(-1, 1)
    y = amplitudes
    kernel = RBF(length_scale=0.5) + WhiteKernel(noise_level=0.01)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=0.01)
    gp.fit(X, y)
    
    X_dense = t_dense[SEQUENCE_LENGTH:len(predictions_lstm)+SEQUENCE_LENGTH].reshape(-1, 1)
    predictions_gp, sigma = gp.predict(X_dense, return_std=True)
    
    # Fusion adaptative
    weights_gp = 1 / (1 + sigma)
    weights_lstm = 1 - weights_gp
    predictions_fusion = weights_lstm * predictions_lstm + weights_gp * predictions_gp
    
    # Calcul des métriques
    ground_truth = signal_interp[SEQUENCE_LENGTH:len(predictions_fusion)+SEQUENCE_LENGTH]
    
    mse_lstm = np.mean((ground_truth - predictions_lstm)**2)
    mse_gp = np.mean((ground_truth - predictions_gp)**2)
    mse_fusion = np.mean((ground_truth - predictions_fusion)**2)
    
    corr_lstm = np.corrcoef(ground_truth, predictions_lstm)[0,1]
    corr_gp = np.corrcoef(ground_truth, predictions_gp)[0,1]
    corr_fusion = np.corrcoef(ground_truth, predictions_fusion)[0,1]
    
    # Sélection meilleure méthode
    best_method = "fusion"
    best_signal = predictions_fusion
    best_corr = corr_fusion
    best_mse = mse_fusion
    
    if mse_lstm < mse_fusion:
        best_method = "lstm"
        best_signal = predictions_lstm
        best_corr = corr_lstm
        best_mse = mse_lstm
    
    # Détection anomalies
    alerts = detect_anomalies(best_signal, t_dense[SEQUENCE_LENGTH:len(best_signal)+SEQUENCE_LENGTH])
    
    # Publication des alertes
    for alert in alerts:
        publish_alert(client, alert)
    
    # Calcul BPM
    peaks, _ = find_peaks(best_signal, height=np.max(best_signal)*0.5, distance=20)
    bpm = 0
    if len(peaks) > 1:
        rr_intervals = np.diff(t_dense[SEQUENCE_LENGTH + peaks])
        avg_rr = np.mean(rr_intervals)
        bpm = 60 / avg_rr if avg_rr > 0 else 0
    
    # Qualité reconstruction
    quality = "EXCELLENT" if best_corr > 0.95 else "TRÈS BON" if best_corr > 0.90 else "BON" if best_corr > 0.80 else "MOYEN"
    
    # Publication métriques
    metrics = {
        "lstm_quality": float(corr_lstm * 100),
        "gp_quality": float(corr_gp * 100),
        "fusion_quality": float(corr_fusion * 100),
        "best_method": best_method,
        "best_quality": float(best_corr * 100),
        "mse_lstm": float(mse_lstm),
        "mse_gp": float(mse_gp),
        "mse_fusion": float(mse_fusion),
        "correlation": float(best_corr),
        "quality_label": quality,
        "bpm": float(bpm),
        "r_peaks_detected": len(peaks),
        "points_received": len(donnees_recues),
        "points_reconstructed": len(best_signal),
        "compression_rate": 96.0,
        "model_type": model_type,
        "alert_count": len(alerts),
        "timestamp": time.time()
    }
    
    publish_metrics(client, metrics)
    
    # Publication points reconstruits (échantillonnés)
    for i in range(0, len(best_signal), 5):  # 1 point sur 5 pour ne pas surcharger
        publish_reconstructed_point(
            client,
            float(t_dense[SEQUENCE_LENGTH + i]),
            float(best_signal[i])
        )
    
    cycle_count += 1
    total_points = len(donnees_recues)
    
    print(f"\r✅ Cycle #{cycle_count} | Points: {total_points} | Qualité: {best_corr*100:.1f}% | BPM: {bpm:.0f} | Méthode: {best_method.upper()}", end='', flush=True)

def on_connect(client, userdata, flags, rc):
    """Callback de connexion"""
    print(f"✅ Connecté au broker")
    client.subscribe(TOPIC_IN)
    print(f"📥 Abonné au topic: {TOPIC_IN}")
    print(f"📤 Publication sur: {TOPIC_METRICS}, {TOPIC_ALERTS}, {TOPIC_RECONSTRUCTED}\n")

def on_message(client, userdata, msg):
    """Callback de réception"""
    try:
        data = json.loads(msg.payload.decode())
        donnees_recues.append(data)
        
        # Analyse toutes les 20 nouvelles données (1 cycle complet)
        if len(donnees_recues) % 20 == 0 and len(donnees_recues) >= SEQUENCE_LENGTH:
            reconstruct_and_analyze(client)
            
    except Exception as e:
        print(f"❌ Erreur: {e}")

# Création du client MQTT
client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

# Connexion
client.connect(BROKER, PORT)

print("\n⏳ Système de monitoring actif...")
print("📊 Analyse en temps réel: Métriques LSTM + Alertes médicales")
print("⚠️  Appuyez sur Ctrl+C pour arrêter\n")

try:
    client.loop_forever()
except KeyboardInterrupt:
    print("\n\n⚠️  Arrêt du système")
    client.disconnect()
    print(f"✅ {cycle_count} cycles analysés | {total_points} points traités")
