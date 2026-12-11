
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import shap
import os

# --------------------------------------------------
# 1. INITIALIZE FLASK
# --------------------------------------------------

app = Flask(__name__)
CORS(app)

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "rf_model.pkl")

rf_model = joblib.load(MODEL_PATH)

# Extract pipeline components
preprocessor = rf_model.named_steps["preprocessor"]
classifier = rf_model.named_steps["classifier"]

# SHAP explainer
explainer = shap.TreeExplainer(classifier)

# Feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Failure class index
failure_class_index = list(classifier.classes_).index(1)



print("Random Forest model loaded successfully!")

# Store the latest AI prediction and sensor readings
latest_prediction = {
    "success": True,
    "prediction": 0,
    "status": "WAITING",
    "failure_probability": 0.0,
    "sensor_readings": {},
    "shap_explanations": [],
    "maintenance_recommendations": [
        "Waiting for operator readings."
    ]
}






# --------------------------------------------------
# 3. MAINTENANCE RECOMMENDATIONS
# --------------------------------------------------

def generate_recommendations(shap_df):

    recommendations = []

    positive_features = shap_df[
        shap_df["SHAP Value"] > 0
    ].sort_values(
        "SHAP Value",
        ascending=False
    )

    for _, row in positive_features.iterrows():

        feature = row["Feature"]

        if "Rotational speed" in feature:
            recommendations.append(
                "Inspect spindle rotational speed and operating conditions."
            )

        elif "Torque" in feature:
            recommendations.append(
                "Inspect spindle load and torque conditions."
            )

        elif "Tool wear" in feature:
            recommendations.append(
                "Inspect cutting tool condition and maintenance history."
            )

        elif "temperature" in feature.lower():
            recommendations.append(
                "Inspect temperature readings and cooling conditions."
            )

    if not recommendations:
        recommendations.append(
            "Review machine operating conditions and sensor readings."
        )

    return list(dict.fromkeys(recommendations))


# --------------------------------------------------
# 4. DASHBOARD HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# --------------------------------------------------
# 5. MACHINE FAILURE PREDICTION API
# --------------------------------------------------



@app.route("/operator")
def operator():
    return render_template("operator.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "error": "No input data received."
            }), 400

        # Prepare input features
        input_df = pd.DataFrame([{
            "Type": data["Type"],
            "Air temperature [K]": float(data["Air temperature [K]"]),
            "Process temperature [K]": float(data["Process temperature [K]"]),
            "Rotational speed [rpm]": float(data["Rotational speed [rpm]"]),
            "Torque [Nm]": float(data["Torque [Nm]"]),
            "Tool wear [min]": float(data["Tool wear [min]"])
        }])

        # Apply preprocessing
        X_transformed = preprocessor.transform(input_df)

        # Prediction
        prediction = int(rf_model.predict(input_df)[0])

        # Failure probability
        probabilities = rf_model.predict_proba(input_df)[0]

        failure_probability = float(
            probabilities[failure_class_index]
        )

        # SHAP values
        shap_values = explainer.shap_values(X_transformed)

        if isinstance(shap_values, list):

            contributions = np.asarray(
                shap_values[failure_class_index]
            )[0]

        elif np.asarray(shap_values).ndim == 3:

            contributions = np.asarray(
                shap_values
            )[0, :, failure_class_index]

        else:

            contributions = np.asarray(
                shap_values
            )[0]

        # Convert transformed input to array
        if hasattr(X_transformed, "toarray"):
            transformed_readings = X_transformed.toarray()[0]
        else:
            transformed_readings = np.asarray(X_transformed)[0]

        # SHAP explanation dataframe
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": contributions,
            "Sensor Reading": transformed_readings
        })

        shap_df["Importance"] = abs(shap_df["SHAP Value"])

        shap_df = shap_df.sort_values(
            "Importance",
            ascending=False
        )

        # Top five explanations
        top_features = []

        for _, row in shap_df.head(5).iterrows():

            top_features.append({
                "feature": str(row["Feature"]),
                "reading": float(row["Sensor Reading"]),
                "shap_value": float(row["SHAP Value"]),
                "direction": (
                    "increases failure output"
                    if row["SHAP Value"] > 0
                    else "decreases failure output"
                )
            })

        # Maintenance recommendations
        recommendations = generate_recommendations(shap_df)

        # Save the latest prediction for the 3D dashboard
        global latest_prediction

        latest_prediction = {
            "success": True,
            "prediction": prediction,
            "status": "FAILURE" if prediction == 1 else "NORMAL",
            "failure_probability": failure_probability,

            "sensor_readings": {
                "machine_type": data["Type"],
                "air_temperature": float(data["Air temperature [K]"]),
                "process_temperature": float(data["Process temperature [K]"]),
                "rotational_speed": float(data["Rotational speed [rpm]"]),
                "torque": float(data["Torque [Nm]"]),
                "tool_wear": float(data["Tool wear [min]"])
            },

            "shap_explanations": top_features,
            "maintenance_recommendations": recommendations
        }

        # Send prediction to the operator
        return jsonify(latest_prediction)

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400




# --------------------------------------------------
# LIVE MACHINE MONITORING
# --------------------------------------------------

@app.route("/live_status", methods=["GET"])
def live_status():
    return jsonify(latest_prediction)

# --------------------------------------------------
# 6. RUN FLASK SERVER
# --------------------------------------------------

#if __name__ == "__main__":

#    app.run(
#        host="127.0.0.1",
#        port=5000,
#        debug=False,
#       use_reloader=False
#   )

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )
