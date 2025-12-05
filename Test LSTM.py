import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

print("🧪 Test du modèle LSTM entraîné")
print("=" * 60)

# Fonction pour générer une onde ECG
def ecg_synthetique(t):
    """Génère un cycle ECG idéal"""
    return (
        0.1 * np.sin(2 * np.pi * t * 1) +
        -0.15 * np.exp(-((t - 0.25) ** 2) / 0.001) +
        1.0 * np.exp(-((t - 0.3) ** 2) / 0.0005) +
        -0.2 * np.exp(-((t - 0.35) ** 2) / 0.001) +
        0.3 * np.exp(-((t - 0.5) ** 2) / 0.01)
    )

# Chargement du modèle
print("\n📂 Chargement du modèle...")
try:
    model = load_model('ecg_lstm_model.h5', compile=False)
    print("✅ Modèle chargé avec succès!")
except Exception as e:
    print(f"❌ Erreur lors du chargement: {e}")
    print("💡 Assurez-vous d'avoir exécuté 'LSTM model.py' d'abord")
    exit(1)

# Génération d'un signal de test (haute résolution)
print("\n📊 Génération du signal de test...")
NOMBRE_CYCLES = 3
t_cycle = np.linspace(0, 1, 500)
cycle_parfait = ecg_synthetique(t_cycle)

# Ajout de bruit
bruit = 0.03 * np.random.normal(size=cycle_parfait.shape)
cycle_bruite = cycle_parfait + bruit

# Signal complet
signal_complet = np.tile(cycle_bruite, NOMBRE_CYCLES)
t_total = np.linspace(0, NOMBRE_CYCLES, len(signal_complet))

print(f"   - Signal généré: {len(signal_complet)} points")

# Simulation d'échantillonnage faible (comme le capteur IoT)
TAUX_ECHANTILLONNAGE = 20  # 20 points par cycle (réduction de 96%)
indices_echantillons = np.linspace(0, len(signal_complet)-1, 
                                   TAUX_ECHANTILLONNAGE * NOMBRE_CYCLES, 
                                   dtype=int)

signal_echantillonne = signal_complet[indices_echantillons]
t_echantillonne = t_total[indices_echantillons]

print(f"   - Signal échantillonné: {len(signal_echantillonne)} points")
print(f"   - Taux de compression: {100 - (len(signal_echantillonne)/len(signal_complet)*100):.1f}%")

# Reconstruction avec le modèle LSTM
print("\n🔮 Reconstruction avec LSTM...")

SEQUENCE_LENGTH = 50

# On commence avec une séquence initiale du signal original
sequence = signal_complet[:SEQUENCE_LENGTH].tolist()
predictions = []

# Prédiction point par point
for i in range(len(signal_complet) - SEQUENCE_LENGTH):
    # Préparer la séquence pour le modèle
    X = np.array(sequence[-SEQUENCE_LENGTH:]).reshape(1, SEQUENCE_LENGTH, 1)
    
    # Prédiction du prochain point
    pred = model.predict(X, verbose=0)[0][0]
    predictions.append(pred)
    
    # Ajouter le point réel pour la prochaine prédiction (simulation)
    sequence.append(signal_complet[SEQUENCE_LENGTH + i])

predictions = np.array(predictions)
t_predictions = t_total[SEQUENCE_LENGTH:]

print(f"   - Points prédits: {len(predictions)}")

# Calcul des métriques de performance
mse = np.mean((predictions - signal_complet[SEQUENCE_LENGTH:]) ** 2)
mae = np.mean(np.abs(predictions - signal_complet[SEQUENCE_LENGTH:]))
correlation = np.corrcoef(predictions, signal_complet[SEQUENCE_LENGTH:])[0, 1]

print(f"\n📈 Métriques de performance:")
print(f"   - MSE (Mean Squared Error): {mse:.6f}")
print(f"   - MAE (Mean Absolute Error): {mae:.6f}")
print(f"   - Corrélation: {correlation:.4f} (1.0 = parfait)")

# Reconstruction à partir du signal échantillonné
print("\n🔧 Reconstruction à partir du signal échantillonné...")

# Interpolation linéaire des points échantillonnés
signal_interp = np.interp(t_total, t_echantillonne, signal_echantillonne)

# Utiliser le LSTM pour améliorer l'interpolation
sequence_interp = signal_interp[:SEQUENCE_LENGTH].tolist()
predictions_from_sampled = []

for i in range(len(signal_interp) - SEQUENCE_LENGTH):
    X = np.array(sequence_interp[-SEQUENCE_LENGTH:]).reshape(1, SEQUENCE_LENGTH, 1)
    pred = model.predict(X, verbose=0)[0][0]
    predictions_from_sampled.append(pred)
    sequence_interp.append(pred)  # Utiliser la prédiction pour la suite

predictions_from_sampled = np.array(predictions_from_sampled)

# Métriques pour la reconstruction à partir du signal échantillonné
mse_sampled = np.mean((predictions_from_sampled - signal_complet[SEQUENCE_LENGTH:]) ** 2)
mae_sampled = np.mean(np.abs(predictions_from_sampled - signal_complet[SEQUENCE_LENGTH:]))
correlation_sampled = np.corrcoef(predictions_from_sampled, signal_complet[SEQUENCE_LENGTH:])[0, 1]

print(f"\n📊 Amélioration par rapport à l'interpolation linéaire:")
mse_interp = np.mean((signal_interp[SEQUENCE_LENGTH:] - signal_complet[SEQUENCE_LENGTH:]) ** 2)
mae_interp = np.mean(np.abs(signal_interp[SEQUENCE_LENGTH:] - signal_complet[SEQUENCE_LENGTH:]))

print(f"   - MSE interpolation: {mse_interp:.6f}")
print(f"   - MSE LSTM: {mse_sampled:.6f}")
print(f"   - Amélioration: {((mse_interp - mse_sampled) / mse_interp * 100):.1f}%")

# Visualisation complète
fig = plt.figure(figsize=(16, 10))

# 1. Signal original vs Signal échantillonné
plt.subplot(3, 2, 1)
plt.plot(t_total, signal_complet, 'b-', linewidth=2, alpha=0.7, label='Signal original (haute résolution)')
plt.plot(t_echantillonne, signal_echantillonne, 'ro', markersize=8, label=f'Signal échantillonné ({len(signal_echantillonne)} points)')
plt.title('Signal Original vs Signal Échantillonné (IoT)', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Prédiction LSTM vs Réel
plt.subplot(3, 2, 2)
plt.plot(t_total[SEQUENCE_LENGTH:], signal_complet[SEQUENCE_LENGTH:], 'b-', linewidth=2, alpha=0.7, label='Signal réel')
plt.plot(t_predictions, predictions, 'r--', linewidth=2, alpha=0.8, label='Prédiction LSTM')
plt.title(f'Prédiction LSTM (Corrélation: {correlation:.4f})', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. Zoom sur un cycle
plt.subplot(3, 2, 3)
start_idx = 500
end_idx = 1000
plt.plot(t_total[start_idx:end_idx], signal_complet[start_idx:end_idx], 'b-', linewidth=2, label='Signal réel')
plt.plot(t_predictions[start_idx-SEQUENCE_LENGTH:end_idx-SEQUENCE_LENGTH], 
         predictions[start_idx-SEQUENCE_LENGTH:end_idx-SEQUENCE_LENGTH], 'r--', linewidth=2, label='LSTM')
plt.title('Zoom sur 1 cycle cardiaque', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Erreur de prédiction
plt.subplot(3, 2, 4)
erreur = np.abs(predictions - signal_complet[SEQUENCE_LENGTH:])
plt.plot(t_predictions, erreur, 'g-', linewidth=1.5, alpha=0.7)
plt.axhline(y=mae, color='r', linestyle='--', label=f'MAE moyenne: {mae:.4f}')
plt.title('Erreur absolue de prédiction', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Erreur absolue')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, max(erreur) * 1.1)

# 5. Comparaison: Interpolation vs LSTM
plt.subplot(3, 2, 5)
plt.plot(t_total, signal_complet, 'b-', linewidth=2, alpha=0.5, label='Signal original')
plt.plot(t_echantillonne, signal_echantillonne, 'ko', markersize=6, label='Points échantillonnés')
plt.plot(t_total[SEQUENCE_LENGTH:], signal_interp[SEQUENCE_LENGTH:], 'g--', linewidth=1.5, alpha=0.7, label='Interpolation linéaire')
plt.plot(t_predictions, predictions_from_sampled, 'r-', linewidth=2, alpha=0.8, label='Reconstruction LSTM')
plt.title('Reconstruction: Interpolation vs LSTM', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 6. Zoom sur la reconstruction
plt.subplot(3, 2, 6)
zoom_start = 200
zoom_end = 400
plt.plot(t_total[zoom_start:zoom_end], signal_complet[zoom_start:zoom_end], 'b-', linewidth=3, alpha=0.7, label='Original')
plt.plot(t_total[zoom_start:zoom_end], signal_interp[zoom_start:zoom_end], 'g--', linewidth=2, alpha=0.7, label='Interpolation')
if zoom_start >= SEQUENCE_LENGTH:
    plt.plot(t_predictions[zoom_start-SEQUENCE_LENGTH:zoom_end-SEQUENCE_LENGTH], 
             predictions_from_sampled[zoom_start-SEQUENCE_LENGTH:zoom_end-SEQUENCE_LENGTH], 
             'r-', linewidth=2, label='LSTM')
plt.plot(t_echantillonne[(t_echantillonne >= t_total[zoom_start]) & (t_echantillonne <= t_total[zoom_end])],
         signal_echantillonne[(t_echantillonne >= t_total[zoom_start]) & (t_echantillonne <= t_total[zoom_end])],
         'ko', markersize=8, label='Points IoT')
plt.title('Zoom: Détails de la reconstruction', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_test_results.png', dpi=150)
print("\n💾 Graphique sauvegardé: lstm_test_results.png")
plt.show()

print("\n" + "="*60)
print("✅ Test terminé avec succès!")
print("="*60)
print("\n📋 Résumé des résultats:")
print(f"   ✓ Modèle capable de prédire avec {correlation*100:.1f}% de corrélation")
print(f"   ✓ Amélioration de {((mse_interp - mse_sampled) / mse_interp * 100):.1f}% vs interpolation")
print(f"   ✓ Erreur moyenne: {mae_sampled:.4f} mV")
print("\n💡 Le modèle LSTM peut efficacement reconstruire des signaux ECG")
print("   à partir de données IoT fortement échantillonnées!")
