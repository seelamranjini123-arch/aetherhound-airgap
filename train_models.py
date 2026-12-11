
import os
import numpy as np
import soundfile as sf

from rf_analyzer.rf_detector import (
    generate_rf_signal,
    extract_rf_features
)

from acoustic_analyzer.audio_detector import (
    extract_audio_features
)

from detection.anomaly_detector import (
    SignalAnomalyDetector
)


os.makedirs("models", exist_ok=True)
os.makedirs("datasets/acoustic", exist_ok=True)

print("\n===== AETHERHOUND MODEL TRAINING =====")


# --------------------------------
# 1. TRAIN RF MODEL
# --------------------------------

print("\nTraining RF anomaly detector...")

rf_training_data = []

for i in range(100):
    signal = generate_rf_signal()

    # Small variation in signal amplitude
    signal = signal * np.random.uniform(0.9, 1.1)

    features = extract_rf_features(signal)

    rf_training_data.append(features)

rf_detector = SignalAnomalyDetector()

rf_detector.train(rf_training_data)


# --------------------------------
# 2. TRAIN ACOUSTIC MODEL
# --------------------------------

print("Training acoustic anomaly detector...")

audio_training_data = []

sample_rate = 44100
duration = 2

for i in range(100):

    frequency = np.random.uniform(900, 1100)
    amplitude = np.random.uniform(0.2, 0.4)

    time = np.arange(sample_rate * duration) / sample_rate

    audio = amplitude * np.sin(
        2 * np.pi * frequency * time
    )

    audio += np.random.normal(
        0, 0.005, len(audio)
    )

    file_path = "datasets/acoustic/training.wav"

    sf.write(file_path, audio, sample_rate)

    features = extract_audio_features(file_path)

    audio_training_data.append(features)


audio_detector = SignalAnomalyDetector()

audio_detector.train(audio_training_data)


# --------------------------------
# 3. SAVE TRAINED MODELS
# --------------------------------

import joblib

joblib.dump(
    rf_detector,
    "models/rf_model.pkl"
)

joblib.dump(
    audio_detector,
    "models/acoustic_model.pkl"
)


print("\n===== TRAINING COMPLETED =====")

print("RF model saved successfully.")
print("Acoustic model saved successfully.")
print("Training samples: 100 per model.")
