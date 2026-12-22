import numpy as np
from scipy.signal import welch
from scipy.stats import entropy


def generate_rf_signal(sample_count=4096, sample_rate=100000):
    """Generate controlled synthetic RF test signals."""

    time = np.arange(sample_count) / sample_rate

    normal_signal = (
        np.exp(2j * np.pi * 10000 * time)
        + 0.15 * (
            np.random.randn(sample_count)
            + 1j * np.random.randn(sample_count)
        )
    )

    return normal_signal


def extract_rf_features(signal, sample_rate=100000):
    """Extract measurable RF signal characteristics."""

    signal = np.asarray(signal, dtype=np.complex128)

    if signal.size < 32:
        raise ValueError("RF signal must contain at least 32 samples.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("RF signal contains invalid values.")

    power = np.abs(signal) ** 2

    frequencies, psd = welch(
        signal,
        fs=sample_rate,
        nperseg=min(1024, len(signal)),
        return_onesided=False
    )

    total_power = np.sum(psd)

    normalized_psd = psd / (total_power + 1e-12)

    spectral_entropy = entropy(
        normalized_psd + 1e-12
    )

    return {
        "mean_power": float(np.mean(power)),
        "peak_amplitude": float(np.max(np.abs(signal))),
        "rms_amplitude": float(np.sqrt(np.mean(power))),
        "spectral_entropy": float(spectral_entropy),
        "peak_frequency": float(
            frequencies[np.argmax(psd)]
        )
    }


def analyze_rf_signal(signal, sample_rate=100000):
    """Perform a basic RF anomaly screening."""

    features = extract_rf_features(signal, sample_rate)

    # Demonstration threshold, not a validated attack signature.
    suspicious = (
        features["peak_amplitude"] > 3.0
        or features["mean_power"] > 2.0
    )

    return {
        "features": features,
        "status": (
            "SUSPICIOUS"
            if suspicious
            else "NORMAL"
        ),
        "source": "RF signal data"
    }
