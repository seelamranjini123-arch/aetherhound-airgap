
import numpy as np
import soundfile as sf

from rf_analyzer.rf_detector import (
    generate_rf_signal,
    analyze_rf_signal
)

from acoustic_analyzer.audio_detector import (
    analyze_audio
)


print("\n===== AETHERHOUND TESTING =====")

# Test 1: RF analysis
print("\n[1] Testing RF Analyzer")

rf_signal = generate_rf_signal()

rf_result = analyze_rf_signal(rf_signal)

print("RF Status:", rf_result["status"])
print("RF Features:")

for name, value in rf_result["features"].items():
    print(f"{name}: {value:.4f}")


# Test 2: Acoustic analysis
print("\n[2] Testing Acoustic Analyzer")

sample_rate = 44100
duration = 2

time = np.arange(
    sample_rate * duration
) / sample_rate

audio = 0.3 * np.sin(
    2 * np.pi * 1000 * time
)

sf.write("datasets/acoustic/test_audio.wav",
         audio, sample_rate)

audio_result = analyze_audio(
    "datasets/acoustic/test_audio.wav"
)

print("Audio Status:", audio_result["status"])
print("Audio Features:")

for name, value in audio_result["features"].items():
    print(f"{name}: {value:.4f}")

print("\n===== TESTING COMPLETED =====")
