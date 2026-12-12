
import pandas as pd
import numpy as np
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATASET_DIR = PROJECT_DIR / "datasets" / "nasa"

# NASA FD001 column names
COLUMNS = (
    ["unit_number", "time_in_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_fd001_data():
    """
    Load NASA C-MAPSS FD001 test dataset.
    """

    file_path = DATASET_DIR / "test_FD001.txt"

    if not file_path.exists():
        raise FileNotFoundError(
            f"FD001 dataset not found: {file_path}"
        )

    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None
    )

    # Remove extra empty columns, if present
    data = data.iloc[:, :26]
    data.columns = COLUMNS

    return data


class SimulatedMachine:
    """
    Simulates an industrial machine using NASA FD001 sensor data.
    """

    def __init__(self, engine_id=1):

        # Load dataset
        data = load_fd001_data()

        # Select the requested engine
        self.engine_data = data[
            data["unit_number"] == engine_id
        ].sort_values("time_in_cycles").reset_index(drop=True)

        if self.engine_data.empty:
            raise ValueError(
                f"Engine {engine_id} not found!"
            )

        self.engine_id = engine_id
        self.current_index = 0

        print(f"Engine {engine_id} initialized successfully!")
        print(f"Total operating cycles: {len(self.engine_data)}")

    def next_reading(self):
        """
        Returns the next sensor observation.
        """

        if self.current_index >= len(self.engine_data):
            return None

        reading = self.engine_data.iloc[
            self.current_index
        ].to_dict()

        self.current_index += 1

        return reading

    def reset(self):
        """
        Restarts the machine simulation.
        """

        self.current_index = 0

        print(f"Engine {self.engine_id} simulation reset!")


def predict_machine_rul(reading):
    """
    Predict remaining useful life using the FD001 model.
    """

    from prediction_engine import predict_nasa_rul

    # Predict RUL using the existing prediction engine
    result = predict_nasa_rul(
        dataset="FD001",
        sensor_data=reading
    )

    return result

def run_machine_simulation(engine_id=1):

    machine = SimulatedMachine(engine_id=engine_id)
    monitoring_records = []

    while True:
        reading = machine.next_reading()

        if reading is None:
            break

        prediction = predict_machine_rul(reading)

        predicted_rul = prediction["predicted_rul"]

        health_status = classify_machine_health(predicted_rul)

        record = {
            "engine_id": engine_id,
            "cycle": reading["time_in_cycles"],
            "predicted_rul": predicted_rul,
            "health_status": health_status
        }

        monitoring_records.append(record)

        print(
            f"Cycle: {record['cycle']:.0f} | "
            f"RUL: {predicted_rul} cycles | "
            f"Health: {health_status}"
        )

    return pd.DataFrame(monitoring_records)
def classify_machine_health(predicted_rul):
    if predicted_rul > 50:
        return "Healthy"
    elif predicted_rul > 20:
        return "Warning"
    else:
        return "Critical"
