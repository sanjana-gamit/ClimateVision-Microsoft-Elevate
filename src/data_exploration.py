import pandas as pd

# Path to your local climate dataset
file_path = 'data/climate_change_dataset.csv'
df = pd.read_csv(file_path)

print("First 5 rows of the dataset:")
print(df.head())

print("\nColumn information:")
print(df.info())

print("\nDescriptive statistics:")
print(df.describe())
