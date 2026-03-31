import os
import pandas as pd
import joblib
import json
import logging
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from src.utils import load_config, load_climate_data, upload_to_azure

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_global_model(df):
    """Train global temperature prediction model and calculate metrics."""
    logger.info("Training Global Model...")
    le = LabelEncoder()
    df["Country"] = le.fit_transform(df["Country"])

    X = df.drop("Avg Temperature (°C)", axis=1)
    y = df["Avg Temperature (°C)"]

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X, y)
    
    y_pred = model.predict(X)
    metrics = {
        "mae": round(mean_absolute_error(y, y_pred), 4),
        "r2": round(r2_score(y, y_pred), 4)
    }

    joblib.dump(model, "models/global_temp_model.pkl")
    with open("models/global_metrics.json", "w") as f:
        json.dump(metrics, f)
        
    logger.info(f"Global model saved with R2: {metrics['r2']}")
    return model

def train_delhi_model(train_df, test_df):
    """Train Delhi-specific temperature prediction model and calculate metrics."""
    logger.info("Training Delhi Model...")
    for df in [train_df, test_df]:
        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["day"] = df["date"].dt.day

    features = ["year", "month", "day", "humidity", "wind_speed", "meanpressure"]
    X = train_df[features]
    y = train_df["meantemp"]

    X_test = test_df[features]
    y_test = test_df["meantemp"]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)
    
    y_pred = model.predict(X_test)
    metrics = {
        "mae": round(mean_absolute_error(y_test, y_pred), 4),
        "r2": round(r2_score(y_test, y_pred), 4)
    }

    joblib.dump(model, "models/delhi_temp_model.pkl")
    with open("models/delhi_metrics.json", "w") as f:
        json.dump(metrics, f)
        
    logger.info(f"Delhi model saved with R2: {metrics['r2']}")
    return model

def detect_anomalies(df):
    """Detect high risk zones using Isolation Forest."""
    logger.info("Detecting Anomalies...")
    risk_cols = [
        "CO2 Emissions (Tons/Capita)",
        "Sea Level Rise (mm)",
        "Extreme Weather Events"
    ]
    
    model = IsolationForest(contamination=0.05, random_state=42)
    df["Risk_Alert"] = model.fit_predict(df[risk_cols])
    
    df.to_csv("data/high_risk_zones.csv", index=False)
    logger.info("Risk zones saved to data/high_risk_zones.csv")
    return df

def run_pipeline():
    """Main function to run the climate vision pipeline."""
    config = load_config()
    os.makedirs("models", exist_ok=True)
    
    global_df = pd.read_csv(config["global_data_path"])
    global_df.fillna(global_df.mean(numeric_only=True), inplace=True)
    train_global_model(global_df)
    
    delhi_train = pd.read_csv(config["delhi_train_path"])
    delhi_test = pd.read_csv(config["delhi_test_path"])
    train_delhi_model(delhi_train, delhi_test)
    
    detect_anomalies(global_df)
    
    # Azure Upload
    if upload_to_azure("data/high_risk_zones.csv", "high_risk_zones.csv"):
        logger.info("Pipeline completed successfully with Azure upload.")
    else:
        logger.info("Pipeline completed successfully (Data saved locally).")

if __name__ == "__main__":
    run_pipeline()
