import joblib

from rf_analyzer.rf_detector import (
    generate_rf_signal,
    extract_rf_features
)

from acoustic_analyzer.audio_detector import (
    extract_audio_features
)

print("\n===== AETHERHOUND MODEL TEST =====")

# Load trained models
rf_model = joblib.load("models/rf_model.pkl")
audio_model = joblib.load("models/acoustic_model.pkl")

# Test RF model
print("\n[1] RF MODEL TEST")

rf_signal = generate_rf_signal()
rf_features = extract_rf_features(rf_signal)

rf_result = rf_model.predict(rf_features)

print("RF Status:", rf_result["status"])
print("Anomaly Score:", rf_result["anomaly_score"])

# Test Acoustic model
print("\n[2] ACOUSTIC MODEL TEST")

audio_features = extract_audio_features(
    "datasets/acoustic/test_audio.wav"
)

audio_result = audio_model.predict(audio_features)

print("Audio Status:", audio_result["status"])
print("Anomaly Score:", audio_result["anomaly_score"])

print("\n===== MODEL TEST COMPLETED =====")
