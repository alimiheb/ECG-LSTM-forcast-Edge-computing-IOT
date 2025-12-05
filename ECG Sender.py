import numpy as np
import paho.mqtt.client as mqtt
import time
import json

# Fonction pour générer une onde ECG simulée
def ecg_synthetique(t):
    """Génère un cycle ECG idéal"""
    return (
        0.1 * np.sin(2 * np.pi * t * 1) +  # Onde P
        -0.15 * np.exp(-((t - 0.25) ** 2) / 0.001) +  # Onde Q
        1.0 * np.exp(-((t - 0.3) ** 2) / 0.0005) +  # Pic R
        -0.2 * np.exp(-((t - 0.35) ** 2) / 0.001) +  # Onde S
        0.3 * np.exp(-((t - 0.5) ** 2) / 0.01)  # Onde T
    )

# Configuration MQTT
BROKER = "localhost"
PORT = 1883
TOPIC = "ecg/data"

# Connexion au broker MQTT
client = mqtt.Client()
client.connect(BROKER, PORT)

print("🔌 Capteur ECG connecté au broker MQTT")
print(f"📡 Envoi des données sur le topic: {TOPIC}\n")

# Paramètres du signal
FREQUENCE_ORIGINALE = 500  # 500 points par cycle ECG
TAUX_ECHANTILLONNAGE = 20  # Nombre de points à envoyer par cycle (changez à 5 ou 20 pour tester)
NOMBRE_CYCLES = 5

# Génération du signal complet (haute résolution)
t_cycle = np.linspace(0, 1, FREQUENCE_ORIGINALE)
cycle_parfait = ecg_synthetique(t_cycle)

# Ajout de bruit pour simuler l'imprécision du capteur
bruit = 0.03 * np.random.normal(size=cycle_parfait.shape)
cycle_bruite = cycle_parfait + bruit

# Signal complet (plusieurs cycles)
signal_complet = np.tile(cycle_bruite, NOMBRE_CYCLES)
t_total = np.linspace(0, NOMBRE_CYCLES, len(signal_complet))

# Échantillonnage : on prend seulement certains points
indices_echantillons = np.linspace(0, len(signal_complet)-1, 
                                   TAUX_ECHANTILLONNAGE * NOMBRE_CYCLES, 
                                   dtype=int)

print(f"📊 Signal original: {len(signal_complet)} points")
print(f"📉 Signal échantillonné: {len(indices_echantillons)} points")
print(f"🔻 Réduction: {100 - (len(indices_echantillons)/len(signal_complet)*100):.1f}%\n")

# Envoi des échantillons via MQTT en continu
print("🚀 Début de la transmission continue...")
print("⚠️  Appuyez sur Ctrl+C pour arrêter\n")

cycle_count = 0

try:
    while True:
        cycle_count += 1
        print(f"\n📡 Cycle #{cycle_count}")
        
        for idx in indices_echantillons:
            message = {
                "timestamp": float(t_total[idx]) + (cycle_count - 1) * NOMBRE_CYCLES,
                "amplitude": float(signal_complet[idx]),
                "sample_index": int(idx),
                "cycle": cycle_count
            }
            
            client.publish(TOPIC, json.dumps(message))
            print(f"✉️  Envoyé: t={message['timestamp']:.3f}s, amplitude={message['amplitude']:.4f}")
            
            # Simulation du délai de transmission (variable)
            time.sleep(0.05 + np.random.uniform(0, 0.02))
            
except KeyboardInterrupt:
    print("\n\n⚠️  Arrêt demandé par l'utilisateur")
    print(f"✅ {cycle_count} cycles transmis")
    client.disconnect()