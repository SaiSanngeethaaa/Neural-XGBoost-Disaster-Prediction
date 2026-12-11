
import joblib
import numpy as np

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------
# 1. Load extracted neural network features
# ---------------------------------------

X_train = joblib.load(
    "outputs/neural_train_features.pkl"
)

X_test = joblib.load(
    "outputs/neural_test_features.pkl"
)

y_train = joblib.load(
    "outputs/y_train_encoded.pkl"
)

y_test = joblib.load(
    "outputs/y_test_encoded.pkl"
)

print("Neural Network features loaded!")

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ---------------------------------------
# 2. Create XGBoost classifier
# ---------------------------------------

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)


# ---------------------------------------
# 3. Train XGBoost
# ---------------------------------------

print("\nStarting XGBoost training...")

model.fit(X_train, y_train)

print("XGBoost training completed!")


# ---------------------------------------
# 4. Make predictions
# ---------------------------------------

y_pred = model.predict(X_test)


# ---------------------------------------
# 5. Evaluate model
# ---------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

class_names = label_encoder.classes_

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))


# ---------------------------------------
# 6. Save trained XGBoost model
# ---------------------------------------

Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/xgboost_model.pkl"
)

joblib.dump(
    y_pred,
    "outputs/xgboost_predictions.pkl"
)

print("\nXGBoost model saved successfully!")
