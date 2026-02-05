"""
Classical ML model (RandomForest / SVM) for Human vs AI voice classification.
"""
import sys
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RANDOM_STATE, LABEL_NAMES


class ClassicalVoiceClassifier:
    """
    Wrapper for classical ML model (RandomForest by default) with scaler.
    Handles training, evaluation, and inference.
    """

    def __init__(
        self,
        model_type: str = "random_forest",
        random_state: int = RANDOM_STATE,
        class_weight: Optional[str] = "balanced",
    ):
        """
        Args:
            model_type: "random_forest" or "svm".
            random_state: Random seed.
            class_weight: "balanced" to handle class imbalance, or None.
        """
        self.model_type = model_type
        self.random_state = random_state
        self.class_weight = class_weight
        self.scaler = StandardScaler()
        self.model = self._build_model()

    def _build_model(self):
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight=self.class_weight,
                random_state=self.random_state,
                n_jobs=-1,
            )
        if self.model_type == "svm":
            return SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight=self.class_weight,
                random_state=self.random_state,
                probability=True,
            )
        raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicalVoiceClassifier":
        """Fit scaler and model."""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def predict_with_confidence(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict labels and confidence (max probability per sample).

        Returns:
            predictions: (n_samples,) labels.
            confidences: (n_samples,) max proba per sample.
        """
        proba = self.predict_proba(X)
        predictions = np.argmax(proba, axis=1)
        confidences = np.max(proba, axis=1)
        return predictions, confidences

    def save(self, model_path: Path, scaler_path: Path) -> None:
        """Save model and scaler to disk."""
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)

    @classmethod
    def load(
        cls,
        model_path: Path,
        scaler_path: Path,
    ) -> "ClassicalVoiceClassifier":
        """Load model and scaler from disk."""
        obj = cls()
        obj.model = joblib.load(model_path)
        obj.scaler = joblib.load(scaler_path)
        return obj

    @staticmethod
    def label_to_name(label: int) -> str:
        """Convert numeric label to Human / AI string."""
        return LABEL_NAMES.get(int(label), "Unknown")
