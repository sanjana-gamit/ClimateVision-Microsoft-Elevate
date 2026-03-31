import os
import pandas as pd
import joblib
import logging
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import LabelEncoder
from src.utils import load_config, load_climate_data, upload_to_azure

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_global_model(df):
    """Train global temperature prediction model."""
    logger.info("Training Global Model...")
    le = LabelEncoder()
    df["Country"] = le.fit_transform(df["Country"])

    X = df.drop("Avg Temperature (°C)", axis=1)
    y = df["Avg Temperature (°C)"]

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X, y)
    
    model_path = "models/global_temp_model.pkl"
    joblib.dump(model, model_path)
    logger.info(f"Global model saved to {model_path}")
    return model

def train_delhi_model(train_df, test_df):
    """Train Delhi-specific temperature prediction model."""
    logger.info("Training Delhi Model...")
    for df in [train_df, test_df]:
        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["day"] = df["date"].dt.day

    features = ["year", "month", "day", "humidity", "wind_speed", "meanpressure"]
    X = train_df[features]
    y = train_df["meantemp"]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)
    
    model_path = "models/delhi_temp_model.pkl"
    joblib.dump(model, model_path)
    logger.info(f"Delhi model saved to {model_path}")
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
    
    output_path = "data/high_risk_zones.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Risk zones saved to {output_path}")
    return df

def run_pipeline():
    """Main function to run the climate vision pipeline."""
    config = load_config()
    
    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    
    # 1. Global Model Pipeline
    global_df = pd.read_csv(config["global_data_path"])
    global_df.fillna(global_df.mean(numeric_only=True), inplace=True)
    train_global_model(global_df)
    
    # 2. Delhi Model Pipeline
    delhi_train = pd.read_csv(config["delhi_train_path"])
    delhi_test = pd.read_csv(config["delhi_test_path"])
    train_delhi_model(delhi_train, delhi_test)
    
    # 3. Anomaly Detection
    detect_anomalies(global_df)
    
    # 4. Azure Upload (Optional)
    if upload_to_azure("data/high_risk_zones.csv", "high_risk_zones.csv"):
        logger.info("Pipeline completed successfully with Azure upload.")
    else:
        logger.info("Pipeline completed successfully (Data saved locally).")

if __name__ == "__main__":
    run_pipeline()
