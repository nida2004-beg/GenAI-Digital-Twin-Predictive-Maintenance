
from flask import Flask, jsonify, render_template, request

from machine_monitor import (
    SimulatedMachine,
    load_nasa_test_data,
    predict_machine_rul,
    classify_machine_health,
    SUPPORTED_DATASETS
)

app = Flask(__name__)

# Default simulation
machine = SimulatedMachine(dataset="FD001", engine_id=1)


# 1. Dashboard homepage
@app.route("/")
def home():
    return render_template("index.html")


# 2. Get available datasets and engine IDs

@app.route("/api/config")
def get_config():

    return jsonify({
        "datasets": SUPPORTED_DATASETS,
        "current_dataset": machine.dataset,
        "current_engine": machine.engine_id
    })


# 3. Select a dataset and engine
@app.route("/api/start", methods=["POST"])
def start_simulation():

    global machine

    data = request.get_json(silent=True) or {}

    dataset = str(data.get("dataset", "FD001")).upper()

    if dataset not in SUPPORTED_DATASETS:
        return jsonify({
            "status": "error",
            "message": "Invalid dataset selected."
        }), 400

    try:
        engine_id = int(data.get("engine_id", 1))

        # Validate engine ID
        dataset_data = load_nasa_test_data(dataset)

        if engine_id not in dataset_data["unit_number"].values:
            return jsonify({
                "status": "error",
                "message": f"Engine {engine_id} not found in {dataset}."
            }), 400

        # Initialize selected simulation
        machine = SimulatedMachine(
            dataset=dataset,
            engine_id=engine_id
        )

        return jsonify({
            "status": "success",
            "message": "Simulation started successfully.",
            "dataset": dataset,
            "engine_id": engine_id,
            "total_cycles": len(machine.engine_data)
        })

    except ValueError as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


# 4. Get next sensor reading and prediction
@app.route("/api/next-reading")
def next_reading():

    reading = machine.next_reading()

    if reading is None:
        return jsonify({
            "status": "completed",
            "message": "All engine readings have been processed."
        })

    prediction = predict_machine_rul(
        machine.dataset,
        reading
    )

    predicted_rul = prediction["predicted_rul"]

    health = classify_machine_health(predicted_rul)

    sensors = {
        f"sensor_{i}": float(reading[f"sensor_{i}"])
        for i in range(1, 22)
    }

    operating_settings = {
        f"op_setting_{i}": float(reading[f"op_setting_{i}"])
        for i in range(1, 4)
    }

    return jsonify({
        "status": "success",
        "dataset": machine.dataset,
        "engine_id": int(reading["unit_number"]),
        "cycle": int(reading["time_in_cycles"]),
        "sensors": sensors,
        "operating_settings": operating_settings,
        "predicted_rul": predicted_rul,
        "rul_unit": "cycles",
        "health_status": health
    })


# 5. Reset selected simulation
@app.route("/api/reset")
def reset_simulation():

    machine.reset()

    return jsonify({
        "status": "success",
        "message": "Simulation reset successfully.",
        "dataset": machine.dataset,
        "engine_id": machine.engine_id
    })


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
