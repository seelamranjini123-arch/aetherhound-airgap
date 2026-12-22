
import numpy as np
import soundfile as sf

from scipy.signal import welch
from scipy.stats import entropy


def extract_audio_features(file_path):
    """Extract acoustic signal features from a WAV file."""

    audio, sample_rate = sf.read(file_path)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = np.asarray(audio, dtype=np.float64)

    if len(audio) < 32:
        raise ValueError("Audio file is too short.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    rms = np.sqrt(np.mean(audio ** 2))

    peak = np.max(np.abs(audio))

    frequencies, psd = welch(
        audio,
        fs=sample_rate,
        nperseg=min(1024, len(audio))
    )

    normalized_psd = psd / (np.sum(psd) + 1e-12)

    spectral_entropy = entropy(
        normalized_psd + 1e-12
    )

    dominant_frequency = frequencies[
        np.argmax(psd)
    ]

    return {
        "sample_rate": int(sample_rate),
        "duration": float(len(audio) / sample_rate),
        "rms_amplitude": float(rms),
        "peak_amplitude": float(peak),
        "spectral_entropy": float(spectral_entropy),
        "dominant_frequency": float(dominant_frequency)
    }


def analyze_audio(file_path):
    """Perform basic acoustic anomaly screening."""

    features = extract_audio_features(file_path)

    # Demonstration rule; requires calibration on real data.
    suspicious = (
        features["dominant_frequency"] > 18000
        and features["rms_amplitude"] > 0.001
    )

    return {
        "features": features,
        "status": (
            "SUSPICIOUS"
            if suspicious
            else "NORMAL"
        ),
        "source": "Acoustic audio"
    }
