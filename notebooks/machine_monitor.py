
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "nasa"

# NASA C-MAPSS columns
COLUMNS = (
    ["unit_number", "time_in_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

SUPPORTED_DATASETS = ["FD001", "FD002", "FD003", "FD004"]


# 1. Load selected NASA dataset
def load_nasa_test_data(dataset="FD001"):

    dataset = dataset.upper()

    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    file_path = DATASET_DIR / f"test_{dataset}.txt"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    data = pd.read_csv(file_path, sep=r"\s+", header=None)

    data = data.iloc[:, :26]
    data.columns = COLUMNS

    return data


# 2. Simulate a selected engine
class SimulatedMachine:

    def __init__(self, dataset="FD001", engine_id=1):

        self.dataset = dataset.upper()

        data = load_nasa_test_data(self.dataset)

        self.engine_data = data[
            data["unit_number"] == engine_id
        ].sort_values("time_in_cycles").reset_index(drop=True)

        if self.engine_data.empty:
            raise ValueError(
                f"Engine {engine_id} not found in {self.dataset}"
            )

        self.engine_id = engine_id
        self.current_index = 0

        print(f"Engine {engine_id} initialized successfully!")
        print(f"Dataset: {self.dataset}")
        print(f"Total operating cycles: {len(self.engine_data)}")

    # Get next sensor reading
    def next_reading(self):

        if self.current_index >= len(self.engine_data):
            return None

        reading = self.engine_data.iloc[
            self.current_index
        ].to_dict()

        self.current_index += 1

        return reading

    # Reset simulation
    def reset(self):

        self.current_index = 0

        print(f"{self.dataset} Engine {self.engine_id} reset!")


# 3. Predict RUL using matching model
def predict_machine_rul(dataset, reading):

    from prediction_engine import predict_nasa_rul

    result = predict_nasa_rul(
        dataset=dataset,
        sensor_data=reading
    )

    return result


# 4. Classify machine health
def classify_machine_health(predicted_rul):

    if predicted_rul > 50:
        return "Healthy"

    elif predicted_rul > 20:
        return "Warning"

    else:
        return "Critical"


# 5. Run complete engine simulation
def run_machine_simulation(dataset="FD001", engine_id=1):

    machine = SimulatedMachine(
        dataset=dataset,
        engine_id=engine_id
    )

    monitoring_records = []

    while True:

        reading = machine.next_reading()

        if reading is None:
            break

        prediction = predict_machine_rul(
            machine.dataset,
            reading
        )

        predicted_rul = prediction["predicted_rul"]

        health_status = classify_machine_health(predicted_rul)

        record = {
            "dataset": machine.dataset,
            "engine_id": engine_id,
            "cycle": reading["time_in_cycles"],
            "predicted_rul": predicted_rul,
            "health_status": health_status
        }

        monitoring_records.append(record)

    return pd.DataFrame(monitoring_records)
