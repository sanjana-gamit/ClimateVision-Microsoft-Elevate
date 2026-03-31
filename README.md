# ClimateVision 360: Azure-Powered AI Climate Intelligence 🌎

This project was developed for the **Microsoft Elevate** initiative. It's a comprehensive climate intelligence platform that leverages Azure cloud services and AI to analyze and forecast global climate trends.

---

## 🚀 Step-by-Step Implementation Guide

### 🟦 STEP 1: Project Setup & Installation
1.  **Clone the repository and install dependencies**:
    ```powershell
    pip install -r requirements.txt
    ```
2.  **Configure `.env`**:
    Add your `AZURE_STORAGE_CONNECTION_STRING` to the [`.env`](file:///e:/ms%20elevate/.env) file.

### 🟦 STEP 2: Dataset Organization
Ensure all datasets are properly placed in the [**`data/`**](file:///e:/ms%20elevate/data/) folder:
- `climate_change_dataset.csv`: Global climate records.
- `DailyDelhiClimateTrain.csv`: Delhi-specific training data.
- `DailyDelhiClimateTest.csv`: Delhi-specific testing data.

### 🟦 STEP 3 & 4: Training Climate Models
Train both global and local forecast models:
```powershell
python src/train_global.py
python src/train_delhi.py
```
This generates the model files in the [**`models/`**](file:///e:/ms%20elevate/models/) directory.

### 🟦 STEP 5: Climate Risk Discovery
Identify high-risk zones using an anomaly detection model:
```powershell
python src/anomaly_detection.py
```
Outputs the report to `data/high_risk_zones.csv`.

### 🟦 STEP 6: Azure Cloud Integration
Upload the results to Azure Blob Storage for centralized management:
```powershell
python src/blob_upload.py
```

### 🟦 STEP 7: Azure ML Studio (Portal Steps)
1.  Create a Workspace in [Azure Portal](https://portal.azure.com/).
2.  Connect your Blob Storage as a Data Store.
3.  Register and manage your models through **Azure ML Studio**.

### 🟦 STEP 8: Real-time Forecasting API (Azure Functions)
Deploy the [**`function_app.py`**](file:///e:/ms%20elevate/function_app.py) to **Azure Functions** for a serverless, real-time prediction endpoint.

### 🟦 STEP 9, 10 & 11: Visualization & Alerts
1.  **Streamlit Dashboard**:
    ```powershell
    streamlit run dashboard/app.py
    ```
2.  **Power BI**: Import your data (from Blob or API) to create professional KPI dashboards.
3.  **Logic Apps**: Set up automated alerts (Email/SMS) based on the "Risk_Alert" flags generated in step 5.

### 🟦 STEP 12: CI/CD with GitHub Actions
Automation is handled by [**`deploy.yml`**](file:///e:/ms%20elevate/.github/workflows/deploy.yml) in `.github/workflows/`, which re-trains models on every push.

---
**This project is a complete Cloud-first ☁️, AI-powered 🤖, and Dashboard-ready 📊 platform for climate resilience.**
