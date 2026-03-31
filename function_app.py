import azure.functions as func
import joblib
import numpy as np
import json
import os

# Load the model
# Note: In a real Azure Function deployment, 
# you'd ensure the model file is included in the deployment package.
model_path = os.path.join(os.path.dirname(__file__), "models", "global_temp_model.pkl")

def main(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()

        # Extract features from the request body
        # Expected features order matching the training data
        sample = np.array([[
            body["year"], 
            body["country"], 
            body["co2"],
            body["sea"], 
            body["rain"], 
            body["population"],
            body["renewable"], 
            body["events"], 
            body["forest"]
        ]])

        if not os.path.exists(model_path):
            return func.HttpResponse(
                json.dumps({"error": "Model file not found. Ensure models/global_temp_model.pkl exists."}),
                mimetype="application/json",
                status_code=500
            )

        model = joblib.load(model_path)
        pred = model.predict(sample)[0]

        return func.HttpResponse(
            json.dumps({
                "temperature": float(pred),
                "status": "success",
                "message": "Prediction generated successfully"
            }),
            mimetype="application/json"
        )
    except Exception as e:
        return func.HttpResponse(
            json.dumps({"error": str(e)}),
            mimetype="application/json",
            status_code=400
        )
