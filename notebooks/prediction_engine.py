
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

NASA_MODELS = {
    "FD001": "turbofan_fd001_rul_model.pkl",
    "FD002": "turbofan_fd002_rul_model.pkl",
    "FD003": "turbofan_fd003_rul_model.pkl",
    "FD004": "turbofan_fd004_rul_model.pkl"
}

def load_nasa_model(dataset):
    dataset = dataset.upper()

    if dataset not in NASA_MODELS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    model_path = MODEL_DIR / NASA_MODELS[dataset]

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return joblib.load(model_path)


def predict_nasa_rul(dataset, sensor_data):
    package = load_nasa_model(dataset)

    model = package["model"]
    feature_cols = package["features"]

    missing_features = [
        feature for feature in feature_cols
        if feature not in sensor_data
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    input_data = pd.DataFrame(
        [[sensor_data[col] for col in feature_cols]],
        columns=feature_cols
    )

    predicted_rul = model.predict(input_data)[0]

    return {
        "dataset": dataset.upper(),
        "predicted_rul": round(float(predicted_rul), 2),
        "unit": "cycles"
    }
