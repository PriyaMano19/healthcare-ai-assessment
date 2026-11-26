from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "ml" / "models" / "diabetes_classifier.joblib"


class PredictionService:

    def __init__(self):
        self.model = None

    def load_model(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained diabetes model not found. Run ml/train.py first."
            )

        self.model = joblib.load(MODEL_PATH)

    def predict(self, patient_data: dict):
        if self.model is None:
            raise RuntimeError("Prediction model has not been loaded.")

        features = pd.DataFrame([patient_data])

        prediction = int(self.model.predict(features)[0])

        probability = float(
            self.model.predict_proba(features)[0][1]
        )

        return {
            "prediction": prediction,
            "probability": round(probability, 4)
        }


prediction_service = PredictionService()