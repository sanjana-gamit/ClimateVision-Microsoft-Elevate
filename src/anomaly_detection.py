import pandas as pd
from sklearn.ensemble import IsolationForest

df = pd.read_csv("data/climate_change_dataset.csv")

risk_cols = [
    "CO2 Emissions (Tons/Capita)",
    "Sea Level Rise (mm)",
    "Extreme Weather Events"
]

model = IsolationForest(contamination=0.05)
df["Risk_Alert"] = model.fit_predict(df[risk_cols])

df.to_csv("data/high_risk_zones.csv", index=False)

print("⚠ Risk zones saved")