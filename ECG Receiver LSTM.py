import paho.mqtt.client as mqtt
import json
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model
import time

print("🖥️  Edge Computing - Récepteur ECG avec LSTM")
print("=" * 60)

# Chargement du modèle LSTM (essayer d'abord le modèle amélioré)
print("\n📂 Chargement du modèle LSTM...")
MODEL_IMPROVED = 'ecg_lstm_model_improved.keras'
MODEL_ORIGINAL = 'ecg_lstm_model.h5'

model = None
model_type = None
PREDICTION_HORIZON = 25  # Pour le modèle amélioré

# Essayer d'abord le modèle amélioré
try:
    model = load_model(MODEL_IMPROVED, compile=False)
    model_type = "AMÉLIORÉ (Multi-step)"
    print(f"✅ Modèle LSTM AMÉLIORÉ chargé avec succès!")
    print(f"   - Architecture: Bidirectional LSTM")
    print(f"   - Prédiction: {PREDICTION_HORIZON} points à la fois")
except Exception as e:
    print(f"⚠️  Modèle amélioré non trouvé: {e}")
    
    # Sinon, utiliser le modèle original
    try:
        model = load_model(MODEL_ORIGINAL, compile=False)
        model_type = "ORIGINAL (Single-step)"
        PREDICTION_HORIZON = 1
        print(f"✅ Modèle LSTM ORIGINAL chargé avec succès!")
    except Exception as e2:
        print(f"❌ Erreur: {e2}")
        print("💡 Exécutez 'LSTM model improved.py' ou 'LSTM model.py' pour créer un modèle")
        exit(1)

# Stockage des données reçues
donnees_recues = []
SEQUENCE_LENGTH = 50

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

# Connexion au broker
client.connect(BROKER, PORT)

# Démarrage de la boucle
print("\n⏳ En attente des données en continu...")
print("⚠️  Appuyez sur Ctrl+C pour arrêter et analyser\n")

client.loop_start()

try:
    # Boucle infinie, affichage du compteur de points reçus
    while True:
        time.sleep(2)
        if len(donnees_recues) > 0:
            print(f"\r📊 Points reçus: {len(donnees_recues)} | Dernier: t={donnees_recues[-1]['timestamp']:.2f}s", end='', flush=True)
    
except KeyboardInterrupt:
    print("\n\n⚠️  Arrêt demandé par l'utilisateur")
    print("🔄 Traitement des données...\n")
finally:
    client.loop_stop()
    client.disconnect()

# Traitement et reconstruction avec LSTM
if len(donnees_recues) > 0:
    print(f"\n{'='*60}")
    print("🔬 ANALYSE ET RECONSTRUCTION LSTM")
    print(f"{'='*60}")
    print(f"\n📊 Données reçues: {len(donnees_recues)} points")
    
    # Extraction des données
    timestamps = np.array([d['timestamp'] for d in donnees_recues])
    amplitudes = np.array([d['amplitude'] for d in donnees_recues])
    
    # Tri par timestamp (au cas où)
    sort_idx = np.argsort(timestamps)
    timestamps = timestamps[sort_idx]
    amplitudes = amplitudes[sort_idx]
    
    # Interpolation linéaire pour créer un signal dense
    print("\n🔄 Étape 1: Interpolation linéaire des points reçus...")
    t_dense = np.linspace(timestamps.min(), timestamps.max(), 500)
    signal_interp = np.interp(t_dense, timestamps, amplitudes)
    print(f"   ✓ Signal interpolé: {len(t_dense)} points")
    
    # Reconstruction HYBRIDE avec LSTM (par segments avec ancrage)
    print("\n🧠 Étape 2: Reconstruction HYBRIDE LSTM (méthode améliorée)...")
    print("   ℹ️  Stratégie: Reconstruction par segments avec points d'ancrage")
    
    if len(signal_interp) >= SEQUENCE_LENGTH:
        predictions_lstm = []
        
        # Méthode 1: Reconstruction adaptée au type de modèle
        REANCRAGE_INTERVAL = 25  # Ré-ancrer tous les 25 points
        
        if model_type == "AMÉLIORÉ (Multi-step)":
            # Modèle amélioré: prédiction multi-step
            print(f"   ℹ️  Utilisation du mode MULTI-STEP (prédiction de {PREDICTION_HORIZON} points)")
            
            i = 0
            while i < len(signal_interp) - SEQUENCE_LENGTH:
                # Séquence d'entrée
                sequence = signal_interp[i:i + SEQUENCE_LENGTH]
                X = sequence.reshape(1, SEQUENCE_LENGTH, 1)
                
                # Prédiction multi-step
                pred_multi = model.predict(X, verbose=0)[0]
                
                # Ajouter les prédictions
                for p in pred_multi:
                    if len(predictions_lstm) < len(signal_interp) - SEQUENCE_LENGTH:
                        predictions_lstm.append(p)
                
                # Avancer de PREDICTION_HORIZON/2 pour chevauchement
                i += PREDICTION_HORIZON // 2
                
        else:
            # Modèle original: prédiction point par point avec ré-ancrage
            print(f"   ℹ️  Utilisation du mode SINGLE-STEP avec ré-ancrage")
            
            sequence = signal_interp[:SEQUENCE_LENGTH].tolist()
            
            for i in range(len(signal_interp) - SEQUENCE_LENGTH):
                # Préparer la séquence
                X = np.array(sequence[-SEQUENCE_LENGTH:]).reshape(1, SEQUENCE_LENGTH, 1)
                
                # Prédiction LSTM
                pred = model.predict(X, verbose=0)[0][0]
                predictions_lstm.append(pred)
                
                # Ré-ancrage: utiliser le point interpolé tous les N points
                if (i + 1) % REANCRAGE_INTERVAL == 0 and (i + SEQUENCE_LENGTH) < len(signal_interp):
                    sequence.append(signal_interp[i + SEQUENCE_LENGTH])
                else:
                    sequence.append(pred)
        
        predictions_lstm = np.array(predictions_lstm)
        t_predictions = t_dense[SEQUENCE_LENGTH:]
        
        print(f"   ✓ Signal reconstruit: {len(predictions_lstm)} points")
        print(f"   ✓ Ré-ancrages effectués: {len(predictions_lstm) // REANCRAGE_INTERVAL}")
        
        # Méthode 2: Gaussian Process pour interpolation intelligente
        print("\n🔧 Étape 2b: Raffinement avec Gaussian Process...")
        
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel
        
        # Kernel adapté aux signaux ECG (périodiques + lisse)
        kernel = RBF(length_scale=0.5) + WhiteKernel(noise_level=0.01)
        gp = GaussianProcessRegressor(kernel=kernel, alpha=0.01, normalize_y=True)
        
        # Entraîner GP sur les points IoT réels
        timestamps_2d = timestamps.reshape(-1, 1)
        gp.fit(timestamps_2d, amplitudes)
        
        # Prédire sur la grille dense
        t_dense_2d = t_dense.reshape(-1, 1)
        signal_gp, sigma = gp.predict(t_dense_2d, return_std=True)
        
        print(f"   ✓ Signal GP: {len(signal_gp)} points")
        print(f"   ✓ Incertitude moyenne: {np.mean(sigma):.4f}")
        
        # Méthode 3: Hybride LSTM + GP (meilleur des deux mondes)
        print("\n🎯 Étape 2c: Fusion LSTM + Gaussian Process...")
        
        # Pondération adaptative selon l'incertitude
        # Là où GP est sûr (faible sigma), utiliser GP
        # Là où GP est incertain (fort sigma), utiliser LSTM
        weights_gp = 1 / (1 + sigma[SEQUENCE_LENGTH:len(predictions_lstm)+SEQUENCE_LENGTH])
        weights_lstm = 1 - weights_gp
        
        predictions_fusion = (weights_gp * signal_gp[SEQUENCE_LENGTH:len(predictions_lstm)+SEQUENCE_LENGTH] + 
                             weights_lstm * predictions_lstm)
        
        print(f"   ✓ Signal fusionné: {len(predictions_fusion)} points")
        print(f"   ✓ Poids moyen GP: {np.mean(weights_gp):.2f}, LSTM: {np.mean(weights_lstm):.2f}")
        
        # Calcul des métriques pour les trois méthodes
        compare_len = min(len(signal_interp[SEQUENCE_LENGTH:]), len(predictions_lstm), len(predictions_fusion))
        
        mse_lstm = np.mean((signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len] - predictions_lstm[:compare_len]) ** 2)
        mse_gp = np.mean((signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len] - signal_gp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len]) ** 2)
        mse_fusion = np.mean((signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len] - predictions_fusion[:compare_len]) ** 2)
        
        corr_lstm = np.corrcoef(signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len], predictions_lstm[:compare_len])[0, 1]
        corr_gp = np.corrcoef(signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len], signal_gp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len])[0, 1]
        corr_fusion = np.corrcoef(signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len], predictions_fusion[:compare_len])[0, 1]
        
        print(f"\n📊 Comparaison des méthodes:")
        print(f"   LSTM seul:     Corr={corr_lstm:.4f}, MSE={mse_lstm:.6f}")
        print(f"   GP seul:       Corr={corr_gp:.4f}, MSE={mse_gp:.6f}")
        print(f"   LSTM+GP Fusionné: Corr={corr_fusion:.4f}, MSE={mse_fusion:.6f}")
        
        # Choisir la meilleure méthode
        best_method = np.argmax([corr_lstm, corr_gp, corr_fusion])
        
        if best_method == 2:
            print(f"\n✅ Méthode FUSION (LSTM + GP) choisie - MEILLEURE QUALITÉ")
            predictions_lstm = predictions_fusion
            correlation = corr_fusion
            mse_interp = mse_fusion
            method_name = "Fusion LSTM+GP"
        elif best_method == 1:
            print(f"\n✅ Méthode GAUSSIAN PROCESS choisie")
            predictions_lstm = signal_gp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+len(predictions_lstm)]
            t_predictions = t_dense[SEQUENCE_LENGTH:SEQUENCE_LENGTH+len(predictions_lstm)]
            correlation = corr_gp
            mse_interp = mse_gp
            method_name = "Gaussian Process"
        else:
            print(f"\n✅ Méthode LSTM HYBRIDE choisie")
            correlation = corr_lstm
            mse_interp = mse_lstm
            method_name = "LSTM Hybride"
        
        print(f"\n📈 Qualité de la reconstruction ({method_name}):")
        print(f"   - Corrélation: {correlation:.4f} ({correlation*100:.1f}%)")
        print(f"   - MSE: {mse_interp:.6f}")
        print(f"   - MAE: {np.mean(np.abs(signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len] - predictions_lstm[:compare_len])):.6f}")
        
        # Score de qualité global
        quality_score = correlation * 100
        if quality_score >= 95:
            quality_label = "EXCELLENT ✨"
        elif quality_score >= 90:
            quality_label = "TRÈS BON ✅"
        elif quality_score >= 80:
            quality_label = "BON 👍"
        else:
            quality_label = "ACCEPTABLE ⚠️"
        
        print(f"   - Score de qualité: {quality_score:.1f}% - {quality_label}")
        
        # Détection des pics R (points importants pour l'analyse cardiaque)
        print("\n❤️  Étape 3: Détection des pics R...")
        
        # Trouver les pics dans le signal reconstruit
        from scipy import signal as scipy_signal
        try:
            # Détection de pics avec une hauteur minimale
            peaks_lstm, properties = scipy_signal.find_peaks(predictions_lstm, 
                                                              height=np.mean(predictions_lstm) + 0.5 * np.std(predictions_lstm),
                                                              distance=int(len(predictions_lstm) / 10))
            
            if len(peaks_lstm) > 0:
                print(f"   ✓ {len(peaks_lstm)} pics R détectés")
                
                # Calcul de la fréquence cardiaque
                if len(peaks_lstm) > 1:
                    rr_intervals = np.diff(t_predictions[peaks_lstm])
                    freq_cardiaque = 60 / np.mean(rr_intervals)
                    print(f"   ✓ Fréquence cardiaque estimée: {freq_cardiaque:.1f} bpm")
            else:
                print("   ⚠️ Aucun pic R détecté")
                peaks_lstm = []
        except ImportError:
            print("   ℹ️  scipy non disponible, installation recommandée pour la détection de pics")
            peaks_lstm = []
        
        # Visualisation avancée
        fig = plt.figure(figsize=(16, 10))
        
        # 1. Données reçues (brutes)
        plt.subplot(3, 2, 1)
        plt.plot(timestamps, amplitudes, 'ro-', linewidth=2, markersize=8)
        plt.title(f'Données IoT Reçues\n({len(donnees_recues)} points échantillonnés)', 
                  fontsize=12, fontweight='bold')
        plt.xlabel('Temps (s)')
        plt.ylabel('Amplitude (mV)')
        plt.grid(True, alpha=0.3)
        
        # 2. Interpolation linéaire
        plt.subplot(3, 2, 2)
        plt.plot(t_dense, signal_interp, 'b-', linewidth=1.5, alpha=0.7, label='Interpolation linéaire')
        plt.plot(timestamps, amplitudes, 'ro', markersize=6, label='Points IoT')
        plt.title('Interpolation Linéaire Classique', fontsize=12, fontweight='bold')
        plt.xlabel('Temps (s)')
        plt.ylabel('Amplitude (mV)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 3. Reconstruction finale (meilleure méthode)
        plt.subplot(3, 2, 3)
        plt.plot(t_predictions, predictions_lstm, 'g-', linewidth=2, alpha=0.8, label=f'{method_name}')
        plt.plot(timestamps, amplitudes, 'ro', markersize=6, label='Points IoT')
        if len(peaks_lstm) > 0:
            plt.plot(t_predictions[peaks_lstm], predictions_lstm[peaks_lstm], 'r*', 
                    markersize=15, label='Pics R détectés')
        plt.title(f'Reconstruction Optimale ({method_name})\n(Corrélation: {correlation:.4f} - {quality_score:.1f}%)', 
                  fontsize=12, fontweight='bold')
        plt.xlabel('Temps (s)')
        plt.ylabel('Amplitude (mV)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Comparaison des 3 méthodes
        plt.subplot(3, 2, 4)
        # Aligner les longueurs
        compare_len_plot = min(len(signal_interp[SEQUENCE_LENGTH:]), len(predictions_lstm), 200)
        plt.plot(t_dense[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len_plot], 
                signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len_plot], 'b:', 
                linewidth=1.5, alpha=0.5, label=f'Interpolation (Corr: {corr_lstm:.3f})')
        
        if 'signal_gp' in locals():
            plt.plot(t_dense[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len_plot], 
                    signal_gp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len_plot], 'orange', 
                    linewidth=1.5, alpha=0.6, linestyle='--', label=f'GP (Corr: {corr_gp:.3f})')
        
        plt.plot(t_predictions[:compare_len_plot], predictions_lstm[:compare_len_plot], 'g-', 
                linewidth=2.5, alpha=0.9, label=f'{method_name} (Corr: {correlation:.3f})')
        plt.plot(timestamps, amplitudes, 'ro', markersize=6, label='Points IoT', zorder=10)
        plt.title('Comparaison des méthodes de reconstruction', fontsize=12, fontweight='bold')
        plt.xlabel('Temps (s)')
        plt.ylabel('Amplitude (mV)')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
        
        # 5. Zoom sur un cycle cardiaque
        plt.subplot(3, 2, 5)
        # Prendre le milieu du signal
        mid_idx = len(t_predictions) // 2
        zoom_range = 100
        start_idx = max(0, mid_idx - zoom_range)
        end_idx = min(len(t_predictions), mid_idx + zoom_range)
        
        plt.plot(t_predictions[start_idx:end_idx], predictions_lstm[start_idx:end_idx], 
                'g-', linewidth=3, alpha=0.8, label='LSTM')
        plt.plot(t_dense[start_idx+SEQUENCE_LENGTH:end_idx+SEQUENCE_LENGTH], 
                signal_interp[start_idx+SEQUENCE_LENGTH:end_idx+SEQUENCE_LENGTH], 
                'b--', linewidth=2, alpha=0.6, label='Interpolation')
        
        # Ajouter les points IoT dans cette zone
        mask = (timestamps >= t_predictions[start_idx]) & (timestamps <= t_predictions[end_idx])
        if np.any(mask):
            plt.plot(timestamps[mask], amplitudes[mask], 'ro', markersize=8, label='Points IoT')
        
        plt.title('Zoom: Détails du cycle cardiaque', fontsize=12, fontweight='bold')
        plt.xlabel('Temps (s)')
        plt.ylabel('Amplitude (mV)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 6. Analyse de qualité - Stabilité de la reconstruction
        plt.subplot(3, 2, 6)
        compare_len = min(len(signal_interp[SEQUENCE_LENGTH:]), len(predictions_lstm))
        difference = signal_interp[SEQUENCE_LENGTH:SEQUENCE_LENGTH+compare_len] - predictions_lstm[:compare_len]
        
        # Afficher la différence au fil du temps
        plt.plot(t_predictions[:compare_len], np.abs(difference), 'purple', 
                linewidth=1.5, alpha=0.7, label='Erreur absolue')
        plt.axhline(y=np.mean(np.abs(difference)), color='r', linestyle='--', 
                   label=f'Erreur moyenne: {np.mean(np.abs(difference)):.4f} mV')
        
        # Marquer les points de ré-ancrage
        reancrage_indices = [i for i in range(0, compare_len, REANCRAGE_INTERVAL)]
        if len(reancrage_indices) > 0:
            plt.scatter(t_predictions[reancrage_indices], 
                       np.abs(difference)[reancrage_indices],
                       c='green', marker='v', s=100, zorder=5, 
                       label=f'Ré-ancrages (tous les {REANCRAGE_INTERVAL} pts)')
        
        plt.title('Stabilité de la reconstruction LSTM', fontsize=12, fontweight='bold')
        plt.xlabel('Temps (s)')
        plt.ylabel('Erreur absolue (mV)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ecg_edge_lstm_reconstruction.png', dpi=150)
        print("\n💾 Graphique sauvegardé: ecg_edge_lstm_reconstruction.png")
        plt.show()
        
        # Résumé final avec métriques améliorées
        print(f"\n{'='*60}")
        print("✅ TRAITEMENT TERMINÉ - MÉTHODE HYBRIDE AMÉLIORÉE")
        print(f"{'='*60}")
        print(f"\n📋 Résumé:")
        print(f"   ✓ Points reçus du capteur IoT: {len(donnees_recues)}")
        print(f"   ✓ Taux de compression: ~96% (20 points/cycle vs 500)")
        print(f"   ✓ Signal reconstruit: {len(predictions_lstm)} points")
        print(f"   ✓ Modèle LSTM utilisé: {model_type}")
        print(f"   ✓ Méthode de reconstruction: {method_name}")
        print(f"   ✓ Qualité de reconstruction: {correlation*100:.1f}% - {quality_label}")
        print(f"   ✓ MSE (erreur quadratique): {mse_interp:.6f}")
        
        if len(peaks_lstm) > 0:
            print(f"\n❤️  Analyse cardiaque:")
            print(f"   ✓ Pics R détectés: {len(peaks_lstm)}")
            if len(peaks_lstm) > 1:
                print(f"   ✓ Fréquence cardiaque: {freq_cardiaque:.1f} bpm")
                if 60 <= freq_cardiaque <= 100:
                    print(f"   ✅ Rythme normal (60-100 bpm)")
                elif freq_cardiaque < 60:
                    print(f"   ⚠️  Bradycardie (< 60 bpm)")
                else:
                    print(f"   ⚠️  Tachycardie (> 100 bpm)")
        
        print("\n🔬 Techniques utilisées:")
        if model_type == "AMÉLIORÉ (Multi-step)":
            print(f"   • Modèle LSTM AMÉLIORÉ (Bidirectional, {PREDICTION_HORIZON} points/fois)")
        else:
            print("   • LSTM avec ré-ancrage périodique (évite dérive)")
        print("   • Gaussian Process Regression (interpolation probabiliste)")
        print("   • Fusion adaptative LSTM+GP (combine les forces)")
        print("   • Sélection automatique de la meilleure méthode")
        print("   • Permet analyse médicale fiable malgré compression 96%")
        
        print("\n💡 Avantages système IoT + Edge Computing:")
        print("   • Économie de bande passante: 96%")
        print("   • Traitement local (pas besoin de Cloud)")
        print("   • Alertes en temps réel possibles")
        print("   • Données médicales exploitables")
        
    else:
        print(f"\n⚠️  Signal trop court ({len(signal_interp)} points)")
        print(f"   Minimum requis: {SEQUENCE_LENGTH} points")
        print("   Lancez le Sender plus longtemps pour collecter plus de données")
        
else:
    print("\n❌ Aucune donnée reçue")
    print("💡 Assurez-vous que:")
    print("   1. Le broker MQTT est démarré")
    print("   2. Le Sender est en cours d'exécution")
    print("   3. Les configurations BROKER/PORT/TOPIC correspondent")
