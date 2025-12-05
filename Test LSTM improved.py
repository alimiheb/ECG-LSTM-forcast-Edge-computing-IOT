import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

print("🧪 Test du modèle LSTM AMÉLIORÉ")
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

# Chargement du modèle amélioré
print("\n📂 Chargement du modèle amélioré...")
try:
    model = load_model('ecg_lstm_model_improved.keras', compile=False)
    print("✅ Modèle amélioré chargé avec succès!")
    print(f"   Architecture: Multi-step (prédiction de 25 points)")
except Exception as e:
    print(f"❌ Erreur lors du chargement: {e}")
    print("💡 Assurez-vous d'avoir exécuté 'LSTM model improved.py' d'abord")
    exit(1)

# Génération d'un signal de test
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

# Simulation d'échantillonnage faible
TAUX_ECHANTILLONNAGE = 20
indices_echantillons = np.linspace(0, len(signal_complet)-1, 
                                   TAUX_ECHANTILLONNAGE * NOMBRE_CYCLES, 
                                   dtype=int)

signal_echantillonne = signal_complet[indices_echantillons]
t_echantillonne = t_total[indices_echantillons]

print(f"   - Signal échantillonné: {len(signal_echantillonne)} points")
print(f"   - Taux de compression: {100 - (len(signal_echantillonne)/len(signal_complet)*100):.1f}%")

# Interpolation de base
print("\n🔄 Interpolation linéaire...")
t_dense = np.linspace(t_total.min(), t_total.max(), len(signal_complet))
signal_interp = np.interp(t_dense, t_echantillonne, signal_echantillonne)

# Reconstruction avec modèle AMÉLIORÉ (Multi-step)
print("\n🔮 Reconstruction avec LSTM amélioré (Multi-step)...")

SEQUENCE_LENGTH = 50
PREDICTION_HORIZON = 25

predictions_improved = []
reconstruction_points = []

# Méthode multi-step avec chevauchement
i = 0
while i < len(signal_interp) - SEQUENCE_LENGTH:
    # Séquence d'entrée
    sequence = signal_interp[i:i + SEQUENCE_LENGTH]
    X = sequence.reshape(1, SEQUENCE_LENGTH, 1)
    
    # Prédiction multi-step (25 points d'un coup)
    pred_multi = model.predict(X, verbose=0)[0]
    
    # Ajouter les prédictions
    predictions_improved.extend(pred_multi)
    reconstruction_points.extend([i + SEQUENCE_LENGTH + j for j in range(len(pred_multi))])
    
    # Avancer de PREDICTION_HORIZON/2 pour avoir du chevauchement
    i += PREDICTION_HORIZON // 2

predictions_improved = np.array(predictions_improved)

# Ajuster à la longueur du signal
if len(predictions_improved) > len(signal_complet) - SEQUENCE_LENGTH:
    predictions_improved = predictions_improved[:len(signal_complet) - SEQUENCE_LENGTH]
    reconstruction_points = reconstruction_points[:len(signal_complet) - SEQUENCE_LENGTH]

t_predictions = t_total[SEQUENCE_LENGTH:SEQUENCE_LENGTH + len(predictions_improved)]

print(f"   - Points prédits: {len(predictions_improved)}")

# Calcul des métriques
valid_len = min(len(predictions_improved), len(signal_complet[SEQUENCE_LENGTH:]))
mse = np.mean((predictions_improved[:valid_len] - signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len]) ** 2)
mae = np.mean(np.abs(predictions_improved[:valid_len] - signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len]))
correlation = np.corrcoef(predictions_improved[:valid_len], signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len])[0, 1]

print(f"\n📈 Métriques de performance:")
print(f"   - MSE: {mse:.6f}")
print(f"   - MAE: {mae:.6f}")
print(f"   - Corrélation: {correlation:.4f} ({correlation*100:.1f}%)")

# Comparaison avec interpolation
mse_interp = np.mean((signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len] - 
                      signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len]) ** 2)

improvement = ((mse_interp - mse) / mse_interp * 100) if mse_interp > 0 else 0

print(f"\n🆚 Comparaison avec interpolation:")
print(f"   - MSE interpolation: {mse_interp:.6f}")
print(f"   - MSE LSTM amélioré: {mse:.6f}")
print(f"   - Amélioration: {improvement:.1f}%")

# Visualisation complète
fig = plt.figure(figsize=(18, 12))

# 1. Signal complet avec échantillonnage
plt.subplot(3, 3, 1)
plt.plot(t_total, signal_complet, 'b-', linewidth=2, alpha=0.7, label='Signal original')
plt.plot(t_echantillonne, signal_echantillonne, 'ro', markersize=8, label='Points échantillonnés')
plt.title('Signal Original vs Échantillonné', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Interpolation linéaire
plt.subplot(3, 3, 2)
plt.plot(t_total, signal_complet, 'b-', linewidth=2, alpha=0.5, label='Original')
plt.plot(t_dense, signal_interp, 'g--', linewidth=2, alpha=0.7, label='Interpolation')
plt.plot(t_echantillonne, signal_echantillonne, 'ro', markersize=6, label='Points IoT')
plt.title('Interpolation Linéaire', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. Reconstruction LSTM améliorée
plt.subplot(3, 3, 3)
plt.plot(t_total[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len], 
         signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len], 
         'b-', linewidth=2, alpha=0.7, label='Original')
plt.plot(t_predictions[:valid_len], predictions_improved[:valid_len], 
         'r-', linewidth=2, alpha=0.8, label='LSTM Amélioré')
plt.title(f'Reconstruction LSTM Améliorée\n(Corr: {correlation:.4f})', 
          fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Comparaison côte à côte
plt.subplot(3, 3, 4)
plt.plot(t_total[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len], 
         signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len], 
         'b-', linewidth=2.5, alpha=0.7, label='Original')
plt.plot(t_dense[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len], 
         signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len], 
         'g--', linewidth=2, alpha=0.6, label='Interpolation')
plt.plot(t_predictions[:valid_len], predictions_improved[:valid_len], 
         'r-', linewidth=2, alpha=0.8, label='LSTM Amélioré')
plt.title('Comparaison des 3 méthodes', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. Zoom sur 1 cycle
plt.subplot(3, 3, 5)
zoom_start = 200
zoom_end = 700
plt.plot(t_total[zoom_start:zoom_end], signal_complet[zoom_start:zoom_end], 
         'b-', linewidth=3, label='Original')
if zoom_start >= SEQUENCE_LENGTH:
    plot_start = zoom_start - SEQUENCE_LENGTH
    plot_end = min(zoom_end - SEQUENCE_LENGTH, valid_len)
    plt.plot(t_predictions[plot_start:plot_end], 
             predictions_improved[plot_start:plot_end], 
             'r-', linewidth=2.5, alpha=0.8, label='LSTM Amélioré')
plt.plot(t_dense[zoom_start:zoom_end], signal_interp[zoom_start:zoom_end], 
         'g--', linewidth=2, alpha=0.6, label='Interpolation')
plt.title('Zoom: Détails d\'un cycle', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 6. Erreur LSTM
plt.subplot(3, 3, 6)
error_lstm = np.abs(predictions_improved[:valid_len] - 
                    signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len])
plt.plot(t_predictions[:valid_len], error_lstm, 'r-', linewidth=1.5, alpha=0.7)
plt.axhline(y=mae, color='orange', linestyle='--', linewidth=2, 
           label=f'MAE: {mae:.4f}')
plt.title('Erreur LSTM Amélioré', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Erreur absolue (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 7. Erreur Interpolation
plt.subplot(3, 3, 7)
error_interp = np.abs(signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len] - 
                      signal_complet[SEQUENCE_LENGTH:SEQUENCE_LENGTH+valid_len])
plt.plot(t_predictions[:valid_len], error_interp, 'g-', linewidth=1.5, alpha=0.7)
plt.axhline(y=np.mean(error_interp), color='orange', linestyle='--', linewidth=2, 
           label=f'MAE: {np.mean(error_interp):.4f}')
plt.title('Erreur Interpolation', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Erreur absolue (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 8. Comparaison des erreurs
plt.subplot(3, 3, 8)
plt.plot(t_predictions[:valid_len], error_interp, 'g-', linewidth=2, 
         alpha=0.6, label='Erreur Interpolation')
plt.plot(t_predictions[:valid_len], error_lstm, 'r-', linewidth=2, 
         alpha=0.7, label='Erreur LSTM Amélioré')
plt.title('Comparaison des Erreurs', fontsize=12, fontweight='bold')
plt.xlabel('Temps (s)')
plt.ylabel('Erreur absolue (mV)')
plt.legend()
plt.grid(True, alpha=0.3)

# 9. Histogramme des erreurs
plt.subplot(3, 3, 9)
plt.hist(error_interp, bins=30, alpha=0.6, color='green', label='Interpolation')
plt.hist(error_lstm, bins=30, alpha=0.6, color='red', label='LSTM Amélioré')
plt.axvline(x=np.mean(error_interp), color='green', linestyle='--', linewidth=2)
plt.axvline(x=mae, color='red', linestyle='--', linewidth=2)
plt.title('Distribution des Erreurs', fontsize=12, fontweight='bold')
plt.xlabel('Erreur absolue (mV)')
plt.ylabel('Fréquence')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_improved_test_results.png', dpi=150)
print("\n💾 Graphique sauvegardé: lstm_improved_test_results.png")
plt.show()

print("\n" + "="*60)
print("✅ Test terminé avec succès!")
print("="*60)
print(f"\n📋 Résumé:")
print(f"   ✓ Corrélation: {correlation*100:.1f}%")
print(f"   ✓ Amélioration vs interpolation: {improvement:.1f}%")
print(f"   ✓ Erreur moyenne: {mae:.4f} mV")

if correlation > 0.95:
    print(f"\n🎉 EXCELLENT! Le modèle amélioré fonctionne très bien!")
elif correlation > 0.90:
    print(f"\n✅ TRÈS BON! Le modèle amélioré donne de bons résultats!")
elif correlation > 0.85:
    print(f"\n👍 BON! Le modèle amélioré est utilisable!")
else:
    print(f"\n⚠️  Le modèle peut encore être amélioré")
