import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/climate_change_dataset.csv")

df.fillna(df.mean(numeric_only=True), inplace=True)

le = LabelEncoder()
df["Country"] = le.fit_transform(df["Country"])

X = df.drop("Avg Temperature (°C)", axis=1)
y = df["Avg Temperature (°C)"]

model = RandomForestRegressor(n_estimators=300)
model.fit(X, y)

joblib.dump(model, "models/global_temp_model.pkl")

print("✅ Global model trained")