
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class SignalAnomalyDetector:
    """Isolation Forest based signal anomaly detector."""

    def __init__(self, contamination=0.05):
        self.scaler = StandardScaler()

        self.model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42
        )

        self.feature_names = None
        self.is_trained = False

    def train(self, normal_features):
        """Train using baseline normal signal features."""

        if len(normal_features) < 10:
            raise ValueError(
                "At least 10 normal training samples are required."
            )

        self.feature_names = sorted(
            normal_features[0].keys()
        )

        data = np.array([
            [sample[name] for name in self.feature_names]
            for sample in normal_features
        ], dtype=float)

        if not np.all(np.isfinite(data)):
            raise ValueError("Training data contains invalid values.")

        scaled_data = self.scaler.fit_transform(data)

        self.model.fit(scaled_data)

        self.is_trained = True

        return len(data)

    def predict(self, features):
        """Predict whether a signal is anomalous."""

        if not self.is_trained:
            raise RuntimeError("Train the detector first.")

        if sorted(features.keys()) != self.feature_names:
            raise ValueError("Feature names do not match training data.")

        data = np.array([
            [features[name] for name in self.feature_names]
        ], dtype=float)

        if not np.all(np.isfinite(data)):
            raise ValueError("Input contains invalid values.")

        scaled_data = self.scaler.transform(data)

        prediction = self.model.predict(scaled_data)[0]

        anomaly_score = self.model.decision_function(
            scaled_data
        )[0]

        return {
            "status": (
                "NORMAL" if prediction == 1
                else "SUSPICIOUS"
            ),
            "anomaly_score": float(anomaly_score)
        }
