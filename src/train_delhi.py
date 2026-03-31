import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

train = pd.read_csv("data/DailyDelhiClimateTrain.csv")
test = pd.read_csv("data/DailyDelhiClimateTest.csv")

for df in [train, test]:
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

features = ["year", "month", "day", "humidity", "wind_speed", "meanpressure"]

X = train[features]
y = train["meantemp"]

model = RandomForestRegressor(n_estimators=200)
model.fit(X, y)

joblib.dump(model, "models/delhi_temp_model.pkl")

print("✅ Delhi model trained")