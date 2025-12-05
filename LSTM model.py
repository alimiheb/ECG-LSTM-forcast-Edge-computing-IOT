import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

print("🧠 Entraînement du modèle LSTM pour reconstruction ECG")
print("=" * 60)

# 1. Génération du signal ECG d'entraînement
def ecg_synthetique(t):
    """Génère un cycle ECG idéal"""
    return (
        0.1 * np.sin(2 * np.pi * t * 1) +
        -0.15 * np.exp(-((t - 0.25) ** 2) / 0.001) +
        1.0 * np.exp(-((t - 0.3) ** 2) / 0.0005) +
        -0.2 * np.exp(-((t - 0.35) ** 2) / 0.001) +
        0.3 * np.exp(-((t - 0.5) ** 2) / 0.01)
    )

# Générer beaucoup de cycles pour l'entraînement
t_cycle = np.linspace(0, 1, 500)
cycle = ecg_synthetique(t_cycle)

# Créer 100 cycles avec légères variations (simule différents patients)
signal_entrainement = []
for i in range(100):
    # Variation aléatoire légère
    variation = 1 + np.random.uniform(-0.1, 0.1)
    bruit = 0.02 * np.random.normal(size=cycle.shape)
    cycle_varie = cycle * variation + bruit
    signal_entrainement.extend(cycle_varie)

signal_entrainement = np.array(signal_entrainement)

print(f"\n📊 Dataset d'entraînement:")
print(f"   - Nombre total de points: {len(signal_entrainement)}")
print(f"   - Équivalent à {len(signal_entrainement)/500:.0f} cycles cardiaques")

# 2. Préparation des séquences pour LSTM
SEQUENCE_LENGTH = 50  # On regarde 50 points passés pour prédire le suivant

X_train, y_train = [], []

for i in range(len(signal_entrainement) - SEQUENCE_LENGTH):
    X_train.append(signal_entrainement[i:i + SEQUENCE_LENGTH])
    y_train.append(signal_entrainement[i + SEQUENCE_LENGTH])

X_train = np.array(X_train)
y_train = np.array(y_train)

# Reshape pour LSTM: (samples, timesteps, features)
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

print(f"\n🔢 Préparation des données:")
print(f"   - Forme X_train: {X_train.shape}")
print(f"   - Forme y_train: {y_train.shape}")
print(f"   - Séquences créées: {len(X_train)}")

# 3. Construction du modèle LSTM
print("\n🏗️  Construction du modèle...")

model = Sequential([
    LSTM(128, input_shape=(SEQUENCE_LENGTH, 1), return_sequences=True),
    Dropout(0.2),
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("\n📋 Architecture du modèle:")
model.summary()

# 4. Entraînement
print("\n🎓 Début de l'entraînement...\n")

early_stopping = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

# 5. Sauvegarde du modèle
model.save('ecg_lstm_model.h5')
print("\n💾 Modèle sauvegardé: ecg_lstm_model.h5")

# 6. Visualisation de l'apprentissage
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Loss (entraînement)')
plt.plot(history.history['val_loss'], label='Loss (validation)')
plt.title('Évolution de la perte')
plt.xlabel('Époque')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='MAE (entraînement)')
plt.plot(history.history['val_mae'], label='MAE (validation)')
plt.title('Erreur absolue moyenne')
plt.xlabel('Époque')
plt.ylabel('MAE')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_training_history.png', dpi=150)
print("📊 Graphique d'entraînement sauvegardé: lstm_training_history.png")
plt.show()

# 7. Test rapide du modèle
print("\n🧪 Test de prédiction...")
y_pred = model.predict(X_train[:1000])

plt.figure(figsize=(14, 5))
plt.plot(y_train[:1000], label='Signal réel', alpha=0.7)
plt.plot(y_pred[:1000], label='Prédiction LSTM', linestyle='--', alpha=0.7)
plt.title('Prédiction LSTM vs Signal réel')
plt.xlabel('Échantillon')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lstm_prediction_test.png', dpi=150)
print("📊 Résultat de test sauvegardé: lstm_prediction_test.png")
plt.show()

print("\n✅ Entraînement terminé avec succès!")
print("📁 Fichiers générés:")
print("   - ecg_lstm_model.h5 (modèle entraîné)")
print("   - lstm_training_history.png")
print("   - lstm_prediction_test.png")