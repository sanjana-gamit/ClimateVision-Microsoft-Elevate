import azure.functions as func
import joblib
import numpy as np
import json
import os
import logging

app = func.FunctionApp()

# Paths to models
BASE_DIR = os.path.dirname(__file__)
CLIMATE_MODEL = os.path.join(BASE_DIR, "models", "global_temp_model.pkl")
ANOMALY_MODEL = os.path.join(BASE_DIR, "models", "surveillance_anomaly.pkl")

# --- ROUTE 1: Climate Forecasting API ---
@app.route(route="predict_climate", auth_level=func.AuthLevel.ANONYMOUS)
def predict_climate(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()
        sample = np.array([[
            body["year"], body["country"], body["co2"],
            body["sea"], body["rain"], body["population"],
            body["renewable"], body["events"], body["forest"]
        ]])

        if not os.path.exists(CLIMATE_MODEL):
            return func.HttpResponse(json.dumps({"error": "Model not found"}), status_code=500)

        model = joblib.load(CLIMATE_MODEL)
        pred = model.predict(sample)[0]

        return func.HttpResponse(
            json.dumps({"temperature": float(pred), "status": "success"}),
            mimetype="application/json"
        )
    except Exception as e:
        return func.HttpResponse(json.dumps({"error": str(e)}), status_code=400)

# --- ROUTE 2: Surveillance Anomaly API ---
@app.route(route="detect_anomaly", auth_level=func.AuthLevel.ANONYMOUS)
def detect_anomaly(req: func.HttpRequest) -> func.HttpResponse:
    """
    Analyzes optical flow and motion scores to return an anomaly score (0.0 to 1.0).
    """
    try:
        body = req.get_json()
        motion_data = np.array([body["features"]]) # e.g. [optical_flow_mag, flow_dir, speed]
        
        # In a real scenario, you'd use a specifically trained Isolation Forest
        if os.path.exists(ANOMALY_MODEL):
            model = joblib.load(ANOMALY_MODEL)
            score = model.decision_function(motion_data)[0]
            # Normalize score (decision_function returns negative for anomalies)
            is_anomaly = model.predict(motion_data)[0] == -1
            
            # Logic Apps trigger logic could go here
            priority = "High" if score < -0.2 else "Low"

            return func.HttpResponse(
                json.dumps({
                    "anomaly_score": float(np.abs(score)),
                    "is_anomaly": bool(is_anomaly),
                    "priority": priority,
                    "alert": "SECURITY_ALERT" if is_anomaly else "NORMAL"
                }),
                mimetype="application/json"
            )
        else:
            # Mock behavior if model not trained yet
            return func.HttpResponse(json.dumps({"error": "Anomaly model not trained"}), status_code=500)

    except Exception as e:
        return func.HttpResponse(json.dumps({"error": str(e)}), status_code=400)
