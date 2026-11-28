import joblib
import numpy as np

from rf_analyzer.rf_detector import (
    generate_rf_signal,
    extract_rf_features
)

from acoustic_analyzer.audio_detector import (
    extract_audio_features
)

rf_model = joblib.load("models/rf_model.pkl")
audio_model = joblib.load("models/acoustic_model.pkl")

print("\n===== AETHERHOUND ANOMALY TEST =====")

# RF normal signal
normal_rf = generate_rf_signal()
normal_rf_result = rf_model.predict(
    extract_rf_features(normal_rf)
)

# RF modified signal
modified_rf = generate_rf_signal() * 5
modified_rf_result = rf_model.predict(
    extract_rf_features(modified_rf)
)

print("\n[RF DETECTION]")
print("Normal RF:", normal_rf_result)
print("Modified RF:", modified_rf_result)

# Acoustic normal signal
normal_audio = extract_audio_features(
    "datasets/acoustic/test_audio.wav"
)
normal_audio_result = audio_model.predict(normal_audio)

# Acoustic modified signal
sample_rate = 44100
duration = 2

time = np.arange(sample_rate * duration) / sample_rate
modified_signal = 0.9 * np.sin(2 * np.pi * 15000 * time)

import soundfile as sf

sf.write(
    "datasets/acoustic/modified_audio.wav",
    modified_signal,
    sample_rate
)

modified_audio = extract_audio_features(
    "datasets/acoustic/modified_audio.wav"
)

modified_audio_result = audio_model.predict(modified_audio)

print("\n[ACOUSTIC DETECTION]")
print("Normal Audio:", normal_audio_result)
print("Modified Audio:", modified_audio_result)

print("\n===== TEST COMPLETED =====")
