
import joblib
import pandas as pd
import requests
from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# GitHub Release URL
RELEASE_URL = (
    "https://github.com/nida2004-beg/"
    "GenAI-Digital-Twin-Predictive-Maintenance/"
    "releases/download/v1.0-models/"
)

# NASA model filenames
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

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / NASA_MODELS[dataset]

    # Download model if it is missing
    if not model_path.exists():

        print(f"Downloading {dataset} model...")

        url = RELEASE_URL + NASA_MODELS[dataset]

        response = requests.get(
            url,
            stream=True,
            timeout=300
        )

        response.raise_for_status()

        try:
            with open(model_path, "wb") as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)

            print(f"{dataset} model downloaded successfully!")

        except Exception:
            if model_path.exists():
                model_path.unlink()
            raise

        finally:
            response.close()

    # Load model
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
        raise ValueError(
            f"Missing features: {missing_features}"
        )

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
