import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional, Concatenate, Add
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

print("🧠 Entraînement du modèle LSTM AMÉLIORÉ pour reconstruction ECG")
print("=" * 60)

# 1. Génération du signal ECG d'entraînement (PLUS DE DONNÉES)
def ecg_synthetique(t):
    """Génère un cycle ECG idéal"""
    return (
        0.1 * np.sin(2 * np.pi * t * 1) +
        -0.15 * np.exp(-((t - 0.25) ** 2) / 0.001) +
        1.0 * np.exp(-((t - 0.3) ** 2) / 0.0005) +
        -0.2 * np.exp(-((t - 0.35) ** 2) / 0.001) +
        0.3 * np.exp(-((t - 0.5) ** 2) / 0.01)
    )

# Générer BEAUCOUP plus de cycles pour l'entraînement (300 au lieu de 100)
t_cycle = np.linspace(0, 1, 500)
cycle = ecg_synthetique(t_cycle)

signal_entrainement = []
print("\n📊 Génération des données d'entraînement augmentées...")

for i in range(300):  # 300 cycles au lieu de 100
    # Variations plus importantes pour meilleure généralisation
    variation = 1 + np.random.uniform(-0.15, 0.15)  # ±15% au lieu de ±10%
    
    # Bruit variable (simule différentes qualités de capteur)
    noise_level = np.random.uniform(0.01, 0.04)
    bruit = noise_level * np.random.normal(size=cycle.shape)
    
    # Décalage de base (baseline wander)
    baseline = 0.05 * np.sin(2 * np.pi * np.linspace(0, 1, 500) * 0.1)
    
    cycle_varie = cycle * variation + bruit + baseline
    signal_entrainement.extend(cycle_varie)

signal_entrainement = np.array(signal_entrainement)

print(f"   - Nombre total de points: {len(signal_entrainement)}")
print(f"   - Équivalent à {len(signal_entrainement)/500:.0f} cycles cardiaques")

# 2. Préparation des séquences pour LSTM (MULTI-STEP)
SEQUENCE_LENGTH = 50
PREDICTION_HORIZON = 25  # Prédire 25 points à l'avance (pas juste 1)

X_train, y_train = [], []

print("\n🔢 Préparation des données (Multi-step prediction)...")

for i in range(len(signal_entrainement) - SEQUENCE_LENGTH - PREDICTION_HORIZON):
    X_train.append(signal_entrainement[i:i + SEQUENCE_LENGTH])
    # Au lieu de prédire 1 point, prédire les 25 suivants
    y_train.append(signal_entrainement[i + SEQUENCE_LENGTH:i + SEQUENCE_LENGTH + PREDICTION_HORIZON])

X_train = np.array(X_train)
y_train = np.array(y_train)

X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

print(f"   - Forme X_train: {X_train.shape}")
print(f"   - Forme y_train: {y_train.shape}")
print(f"   - Séquences créées: {len(X_train)}")

# 3. Construction du modèle AMÉLIORÉ avec architecture avancée
print("\n🏗️  Construction du modèle AMÉLIORÉ...")

# Architecture avec Bidirectional LSTM + Skip Connections
input_layer = Input(shape=(SEQUENCE_LENGTH, 1))

# Première couche Bidirectional LSTM (regarde avant et arrière)
x = Bidirectional(LSTM(128, return_sequences=True))(input_layer)
x = Dropout(0.3)(x)

# Deuxième couche Bidirectional LSTM
x = Bidirectional(LSTM(64, return_sequences=False))(x)
x = Dropout(0.3)(x)

# Couches Dense avec plus de capacité
x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)

x = Dense(64, activation='relu')(x)
x = Dropout(0.2)(x)

# Sortie: 25 points au lieu de 1
output = Dense(PREDICTION_HORIZON)(x)

model = Model(inputs=input_layer, outputs=output)

# Optimizer avec learning rate personnalisé
optimizer = Adam(learning_rate=0.001)

# Loss function custom (pénalise plus les erreurs sur les pics)
def weighted_mse(y_true, y_pred):
    # Erreur de base
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    
    # Pénalité supplémentaire pour les hautes amplitudes (pics R)
    high_amplitude_mask = tf.cast(tf.abs(y_true) > 0.5, tf.float32)
    peak_penalty = tf.reduce_mean(tf.square(y_true - y_pred) * high_amplitude_mask * 2.0)
    
    return mse + 0.5 * peak_penalty

model.compile(optimizer=optimizer, loss=weighted_mse, metrics=['mae', 'mse'])

print("\n📋 Architecture du modèle:")
model.summary()

# 4. Entraînement avec callbacks avancés
print("\n🎓 Début de l'entraînement...\n")

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

# Réduire learning rate si plateau
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=0.00001,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    epochs=50,  # Plus d'époques
    batch_size=128,  # Plus gros batch
    validation_split=0.2,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# 5. Sauvegarde du modèle AMÉLIORÉ
model.save('ecg_lstm_model_improved.keras')
print("\n💾 Modèle amélioré sauvegardé: ecg_lstm_model_improved.keras")

# 6. Visualisation de l'apprentissage
plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.plot(history.history['loss'], label='Loss (entraînement)', linewidth=2)
plt.plot(history.history['val_loss'], label='Loss (validation)', linewidth=2)
plt.title('Évolution de la perte (Custom Weighted MSE)', fontweight='bold')
plt.xlabel('Époque')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(history.history['mae'], label='MAE (entraînement)', linewidth=2)
plt.plot(history.history['val_mae'], label='MAE (validation)', linewidth=2)
plt.title('Erreur absolue moyenne', fontweight='bold')
plt.xlabel('Époque')
plt.ylabel('MAE')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(history.history['mse'], label='MSE (entraînement)', linewidth=2)
plt.plot(history.history['val_mse'], label='MSE (validation)', linewidth=2)
plt.title('Erreur quadratique moyenne', fontweight='bold')
plt.xlabel('Époque')
plt.ylabel('MSE')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_improved_training_history.png', dpi=150)
print("📊 Graphique d'entraînement sauvegardé: lstm_improved_training_history.png")
plt.show()

# 7. Test rapide du modèle avec prédiction multi-step
print("\n🧪 Test de prédiction multi-step...")

# Prendre quelques échantillons
test_samples = 20
y_pred_test = model.predict(X_train[:test_samples])

# Visualisation
fig, axes = plt.subplots(4, 5, figsize=(20, 12))
axes = axes.flatten()

for i in range(test_samples):
    axes[i].plot(range(SEQUENCE_LENGTH), X_train[i].flatten(), 'b-', 
                linewidth=2, label='Entrée (50 pts)', alpha=0.7)
    axes[i].plot(range(SEQUENCE_LENGTH, SEQUENCE_LENGTH + PREDICTION_HORIZON), 
                y_train[i], 'g-', linewidth=2, label='Réel', alpha=0.7)
    axes[i].plot(range(SEQUENCE_LENGTH, SEQUENCE_LENGTH + PREDICTION_HORIZON), 
                y_pred_test[i], 'r--', linewidth=2, label='Prédit', alpha=0.7)
    axes[i].set_title(f'Échantillon {i+1}', fontsize=10)
    axes[i].grid(True, alpha=0.3)
    if i == 0:
        axes[i].legend(fontsize=8)

plt.tight_layout()
plt.savefig('lstm_improved_multistep_predictions.png', dpi=150)
print("📊 Prédictions multi-step sauvegardées: lstm_improved_multistep_predictions.png")
plt.show()

# Calcul des métriques finales
mse_final = np.mean((y_train[:test_samples] - y_pred_test) ** 2)
mae_final = np.mean(np.abs(y_train[:test_samples] - y_pred_test))
correlation_final = np.corrcoef(y_train[:test_samples].flatten(), 
                                y_pred_test.flatten())[0, 1]

print("\n📊 Métriques finales du modèle amélioré:")
print(f"   - MSE: {mse_final:.6f}")
print(f"   - MAE: {mae_final:.6f}")
print(f"   - Corrélation: {correlation_final:.4f} ({correlation_final*100:.1f}%)")

print("\n✅ Entraînement terminé avec succès!")
print("📁 Fichiers générés:")
print("   - ecg_lstm_model_improved.keras (modèle amélioré)")
print("   - lstm_improved_training_history.png")
print("   - lstm_improved_multistep_predictions.png")

print("\n🔬 Améliorations apportées:")
print("   ✓ 300 cycles d'entraînement (3x plus de données)")
print("   ✓ Bidirectional LSTM (contexte avant/arrière)")
print("   ✓ Prédiction multi-step (25 points au lieu de 1)")
print("   ✓ Loss function custom (pénalise erreurs sur pics)")
print("   ✓ Augmentation de données (bruit, baseline, variations)")
print("   ✓ Learning rate adaptatif")
print("   ✓ Architecture plus profonde (256→128→64)")

print("\n💡 Utilisation:")
print("   Lancez 'Test LSTM improved.py' pour tester ce nouveau modèle")
print("   Modifiez 'ECG Receiver LSTM.py' pour charger 'ecg_lstm_model_improved.keras'")
