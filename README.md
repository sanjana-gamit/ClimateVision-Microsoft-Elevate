# 🌐 ClimateVision 360  
### 🚀 Azure-Powered AI Climate Intelligence Platform  
![Python](https://img.shields.io/badge/Python-3.10-blue)
![Azure](https://img.shields.io/badge/Microsoft-Azure-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Enterprise-red)
![ML](https://img.shields.io/badge/ML-Climate%20Forecasting-orange)
![Status](https://img.shields.io/badge/Status-MS%20Elevate-success)

---

## 📌 Project Overview
**ClimateVision 360** is an enterprise-grade **AI + Azure climate intelligence platform** developed for the **Microsoft Elevate Capstone Project**.

The platform combines:
- 🌍 Global climate temperature prediction
- 🌡 Regional Delhi forecasting
- ⚠ Climate anomaly detection
- 🔮 2050 digital twin simulation
- 🤖 Azure climate copilot
- 📊 Executive dashboards
- ☁ Azure deployment pipeline
- 🔔 automated climate alerts

The project follows a **modular enterprise software architecture** using `src/` utilities, model pipelines, dashboards, and Azure-ready deployment scripts.

---

## ✨ Enterprise Features
- 🌍 **Global AI Climate Predictor**
- 🌡 **Delhi Regional Forecasting**
- ⚠ **Isolation Forest Risk Detection**
- 📊 **Interactive Executive Dashboard**
- 🔮 **2050 Climate Simulation**
- 🤖 **Azure Climate Copilot**
- 📉 **Explainable AI Support**
- 🚨 **Alert Center**
- 📥 **Risk Report Export**
- ☁ **Azure Blob + Functions Ready**
- 🧩 **Reusable utils.py Architecture**
- 🔄 **CI/CD with GitHub Actions**

---

## 🏗️ Enterprise Architecture
```text
Climate Datasets
      ↓
src/train_global.py
      ↓
src/train_delhi.py
      ↓
src/anomaly_detection.py
      ↓
models/*.pkl
      ↓
dashboard/app.py
      ↓
Azure Blob / Azure ML / Functions
      ↓
Power BI + Logic Apps
```

---

## 📂 Updated Project Structure
```text
ClimateVision360/
│── data/
│   ├── climate_change_dataset.csv
│   ├── DailyDelhiClimateTrain.csv
│   ├── DailyDelhiClimateTest.csv
│   └── high_risk_zones.csv
│
│── models/
│   ├── global_temp_model.pkl
│   ├── delhi_temp_model.pkl
│   └── metrics.json
│
│── dashboard/
│   └── app.py
│
│── src/
│   ├── utils.py
│   ├── train_global.py
│   ├── train_delhi.py
│   ├── anomaly_detection.py
│   ├── blob_upload.py
│   ├── main_pipeline.py
│   └── data_exploration.py
│
│── .github/workflows/
│── requirements.txt
│── README.md
```

---

## 🧠 Tech Stack
### ☁ Microsoft Azure
- Azure Blob Storage
- Azure Machine Learning
- Azure Functions
- Azure Logic Apps

### 🤖 AI/ML
- Scikit-learn
- XGBoost
- TensorFlow / LSTM
- SHAP

### 📊 Dashboard
- Streamlit
- Plotly
- Power BI

---

## ⚙️ Installation
```bash
git clone https://github.com/yourusername/climatevision360.git
cd climatevision360
pip install -r requirements.txt
```

---

## ▶️ Run Full Pipeline
### 1️⃣ Train Global Model
```bash
python src/train_global.py
```

### 2️⃣ Train Delhi Forecast Model
```bash
python src/train_delhi.py
```

### 3️⃣ Run Risk Detection
```bash
python src/anomaly_detection.py
```

### 4️⃣ Run Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 🧩 Utility Layer (`utils.py`)
The reusable utility module powers:
- 📂 Config loading
- 🤖 Safe model loading
- ⚠ Climate risk scoring
- 📊 Data validation
- 🔮 Future simulation input generation

This improves **modularity, maintainability, and enterprise coding standards**.

---

## 📊 Dashboard Modules
- 📈 Executive KPI Dashboard
- 🌍 Global AI Predictor
- 🌡 Delhi Regional Analysis
- ⚠ Risk Discovery Engine
- 🤖 Azure Climate Copilot
- 🔮 2050 Future Simulation
- 🚨 Alert Center
- 📥 Download Reports

---

## 📈 Model Performance
| Model | Performance |
|---|---|
| Global Climate Predictor | R² ≈ 90% |
| Delhi Forecast Model | R² ≈ 85% |
| Risk Engine | Isolation Forest |

---

## ☁ Azure Deployment Flow
- 📦 Azure Blob → dataset storage
- 🤖 Azure ML → model registry
- ⚡ Azure Functions → prediction API
- 📊 Power BI → live insights
- 🔔 Logic Apps → climate alerts
- 🔄 GitHub Actions → CI/CD

---

## 💼 Resume Impact
### 🚀 Microsoft Elevate Capstone
Developed an **enterprise-grade Azure climate intelligence platform** with **AI forecasting, anomaly detection, digital twin simulations, Streamlit dashboards, and modular software engineering architecture**.

---

## 👨‍💻 Author
**Sanjana Gamit**  
Computer Engineering | Microsoft Elevate Final Project  
GitHub: https://github.com/sanjana-gamit  

---

## ⭐ Support
If this project helped you, give it a ⭐ on GitHub.
