
from flask import Flask, jsonify, render_template
from machine_monitor import (
    SimulatedMachine,
    predict_machine_rul,
    classify_machine_health
)

app = Flask(__name__)

# Initialize the simulated machine
machine = SimulatedMachine(engine_id=1)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/next-reading")
def next_reading():

    # Get the next actual NASA dataset reading
    reading = machine.next_reading()

    if reading is None:
        return jsonify({
            "status": "completed",
            "message": "All engine readings have been processed."
        })

    # Predict remaining useful life
    prediction = predict_machine_rul(reading)

    predicted_rul = prediction["predicted_rul"]

    # Classify machine health
    health = classify_machine_health(predicted_rul)

    # Extract actual sensor readings
    sensors = {
        f"sensor_{i}": float(reading[f"sensor_{i}"])
        for i in range(1, 22)
    }

    # Extract operating conditions
    operating_settings = {
        f"op_setting_{i}": float(reading[f"op_setting_{i}"])
        for i in range(1, 4)
    }

    response = {
        "status": "success",
        "engine_id": int(reading["unit_number"]),
        "cycle": int(reading["time_in_cycles"]),
        "sensors": sensors,
        "operating_settings": operating_settings,
        "predicted_rul": predicted_rul,
        "rul_unit": "cycles",
        "health_status": health
    }

    return jsonify(response)


@app.route("/api/reset")
def reset_simulation():

    machine.reset()

    return jsonify({
        "status": "success",
        "message": "Simulation reset successfully."
    })


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
