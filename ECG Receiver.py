import paho.mqtt.client as mqtt
import json
import matplotlib.pyplot as plt
import numpy as np

# Stockage des données reçues
donnees_recues = []

# Configuration MQTT
BROKER = "localhost"
PORT = 1883
TOPIC = "ecg/data"

def on_connect(client, userdata, flags, rc):
    """Callback de connexion"""
    print(f"✅ Connecté au broker avec code: {rc}")
    client.subscribe(TOPIC)
    print(f"📥 Abonné au topic: {TOPIC}\n")

def on_message(client, userdata, msg):
    """Callback de réception de message"""
    try:
        data = json.loads(msg.payload.decode())
        donnees_recues.append(data)
        print(f"📨 Reçu: t={data['timestamp']:.3f}s, amplitude={data['amplitude']:.4f}")
    except Exception as e:
        print(f"❌ Erreur: {e}")

# Création du client MQTT
client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

print("🖥️  Edge Computing - Récepteur ECG")
print("=" * 50)

# Connexion au broker
client.connect(BROKER, PORT)

# Démarrage de la boucle
try:
    print("\n⏳ En attente des données... (Ctrl+C pour arrêter)\n")
    client.loop_start()
    
    # Attendre que toutes les données soient reçues
    import time
    time.sleep(10)  # Ajustez selon la durée de transmission
    
except KeyboardInterrupt:
    print("\n⚠️  Arrêt demandé par l'utilisateur")
finally:
    client.loop_stop()
    client.disconnect()

# Analyse et visualisation
if len(donnees_recues) > 0:
    print(f"\n📊 Analyse des données:")
    print(f"   - Points reçus: {len(donnees_recues)}")
    
    # Extraction des données
    timestamps = [d['timestamp'] for d in donnees_recues]
    amplitudes = [d['amplitude'] for d in donnees_recues]
    
    # Visualisation
    plt.figure(figsize=(14, 6))
    
    # Signal reçu (échantillonné)
    plt.subplot(1, 2, 1)
    plt.plot(timestamps, amplitudes, 'ro-', linewidth=2, markersize=6)
    plt.title(f"Signal ECG reçu sur Edge\n({len(donnees_recues)} points échantillonnés)", 
              fontsize=12, fontweight='bold')
    plt.xlabel("Temps (s)")
    plt.ylabel("Amplitude (mV)")
    plt.grid(True, alpha=0.3)
    
    # Signal interpolé (tentative de reconstruction)
    plt.subplot(1, 2, 2)
    t_interp = np.linspace(min(timestamps), max(timestamps), 500)
    amplitude_interp = np.interp(t_interp, timestamps, amplitudes)
    plt.plot(t_interp, amplitude_interp, 'b-', linewidth=1.5, alpha=0.7, label='Interpolation linéaire')
    plt.plot(timestamps, amplitudes, 'ro', markersize=6, label='Points reçus')
    plt.title("Tentative de reconstruction (interpolation)", 
              fontsize=12, fontweight='bold')
    plt.xlabel("Temps (s)")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ecg_edge_reception.png', dpi=150)
    print("   - Graphique sauvegardé: ecg_edge_reception.png")
    plt.show()
    
    # Analyse de qualité
    print(f"\n⚠️  Problèmes observés:")
    print(f"   - Perte d'information sur les pics R")
    print(f"   - Ondes P et T mal définies")
    print(f"   - Impossibilité d'analyse médicale précise")
else:
    print("❌ Aucune donnée reçue")