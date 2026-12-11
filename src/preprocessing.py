
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ----------------------------------
# 1. Load selected disaster dataset
# ----------------------------------

df = pd.read_csv("dataset/selected_disasters.csv")

print("Dataset loaded:", df.shape)

# Remove rows without a target
df = df.dropna(subset=["Disaster Type"]).copy()

# ----------------------------------
# 2. Separate features and target
# ----------------------------------

X = df.drop(columns=["Disaster Type"])
y = df["Disaster Type"]

numeric_features = [
    "Start Year",
    "Start Month",
    "Magnitude",
    "Latitude",
    "Longitude"
]

categorical_features = [
    "Country",
    "Region",
    "Magnitude Scale"
]

# ----------------------------------
# 3. Split training and testing data
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ----------------------------------
# 4. Handle missing values
# ----------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ----------------------------------
# 5. Fit only on training data
# ----------------------------------

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ----------------------------------
# 6. Save prepared data
# ----------------------------------

Path("outputs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

joblib.dump(preprocessor, "models/preprocessor.pkl")

joblib.dump(X_train_processed, "outputs/X_train.pkl")
joblib.dump(X_test_processed, "outputs/X_test.pkl")

joblib.dump(y_train, "outputs/y_train.pkl")
joblib.dump(y_test, "outputs/y_test.pkl")

print("\nData cleaning completed!")
print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nSaved preprocessing model and datasets!")
