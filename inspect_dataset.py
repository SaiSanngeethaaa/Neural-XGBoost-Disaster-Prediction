
import pandas as pd

# Load the EM-DAT dataset
file_path = "dataset/emdat_data.xlsx"

df = pd.read_excel(file_path)

print("\n===== DATASET LOADED SUCCESSFULLY =====")

# Display first five records
print("\nFirst 5 rows:")
print(df.head())

# Display dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Display all column names
print("\nColumn names:")
for column in df.columns:
    print(column)

# Display missing values
print("\nMissing values:")
print(df.isnull().sum())

# Display disaster categories
print("\nDisaster Type Distribution:")
if "Disaster Type" in df.columns:
    print(df["Disaster Type"].value_counts())
else:
    print("Disaster Type column not found.")
