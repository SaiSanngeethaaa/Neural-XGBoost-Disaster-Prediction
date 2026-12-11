
import joblib
import numpy as np

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

print("Loading datasets...")

# Load balanced training features
X_train = joblib.load("outputs/X_train_balanced.pkl")
y_train = joblib.load("outputs/y_train_balanced.pkl")

# Load original test data
X_test = joblib.load("outputs/X_test.pkl")
y_test = joblib.load("outputs/y_test.pkl")

# Convert sparse matrices if necessary
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

if hasattr(X_test, "toarray"):
    X_test = X_test.toarray()

X_train = np.asarray(X_train, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

# Encode labels consistently
label_encoder = joblib.load("models/label_encoder.pkl")

y_train = label_encoder.transform(np.asarray(y_train).ravel())
y_test = label_encoder.transform(np.asarray(y_test).ravel())

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Give additional importance to Wildfire class
class_weights = {
    0: 1.0,  # Earthquake
    1: 1.0,  # Flood
    2: 1.5   # Wildfire
}

sample_weights = np.array([
    class_weights[label] for label in y_train
])

print("\nTraining improved XGBoost model...")

model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

print("Training completed!")

# Predictions
predictions = model.predict(X_test)

print("\n========== IMPROVED XGBOOST RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print(
    "Macro F1:",
    round(f1_score(y_test, predictions, average="macro"), 4)
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save improved model and predictions separately
joblib.dump(model, "models/improved_xgboost.pkl")
joblib.dump(predictions, "outputs/improved_xgboost_predictions.pkl")

print("\nImproved model saved successfully!")
