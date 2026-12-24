
import joblib
from pathlib import Path

from src.preprocessing import preprocess_input


# Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "Machine Learning model"
    / "model_bundle.joblib"
)


def load_model_bundle():
    """Load the saved model and preprocessing information."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_delivery_risk(user_input, model_bundle):
    """Preprocess input and predict late-delivery risk."""

    model = model_bundle["model"]

    processed_input = preprocess_input(
        user_input,
        model_bundle
    )

    prediction = int(model.predict(processed_input)[0])

    probabilities = model.predict_proba(processed_input)[0]

    # Find the probability belonging to class 1
    class_1_index = list(model.classes_).index(1)

    risk_probability = float(
        probabilities[class_1_index]
    )

    return {
        "prediction": prediction,
        "risk_probability": risk_probability,
        "result": (
            "Late Delivery Risk Predicted"
            if prediction == 1
            else "No Late Delivery Risk Predicted"
        )
    }
