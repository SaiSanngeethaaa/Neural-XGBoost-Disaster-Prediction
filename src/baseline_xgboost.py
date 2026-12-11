
import joblib
import numpy as np

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Loading datasets...")

# 1. Load balanced training features
X_train = joblib.load("outputs/X_train_balanced.pkl")

# 2. Load matching balanced training labels
y_train = joblib.load("outputs/y_train_balanced.pkl")

# 3. Load original test features and labels
X_test = joblib.load("outputs/X_test.pkl")
y_test = joblib.load("outputs/y_test.pkl")

# 4. Convert sparse matrices to dense arrays if necessary
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

if hasattr(X_test, "toarray"):
    X_test = X_test.toarray()

# 5. Convert features to NumPy arrays
X_train = np.asarray(X_train, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

# 6. Convert labels to NumPy arrays
y_train = np.asarray(y_train).ravel()
y_test = np.asarray(y_test).ravel()

# 7. Load the label encoder used by the hybrid model
label_encoder = joblib.load("models/label_encoder.pkl")

# Convert original class names into numeric labels
y_train = label_encoder.transform(y_train)
y_test = label_encoder.transform(y_test)

# 8. Check dataset dimensions
print("\nDataset Information")
print("-------------------")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# Verify matching dimensions
assert X_train.shape[0] == len(y_train), "Training data mismatch!"
assert X_test.shape[0] == len(y_test), "Testing data mismatch!"

# 9. Create standalone XGBoost model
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

# 10. Train model
print("\nStarting standalone XGBoost training...")

model.fit(X_train, y_train)

print("Training completed!")

# 11. Make predictions
predictions = model.predict(X_test)

# 12. Evaluate model
print("\n========== STANDALONE XGBOOST RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print(
    "Macro Precision:",
    round(precision_score(y_test, predictions, average="macro", zero_division=0), 4)
)

print(
    "Macro Recall:",
    round(recall_score(y_test, predictions, average="macro", zero_division=0), 4)
)

print(
    "Macro F1:",
    round(f1_score(y_test, predictions, average="macro", zero_division=0), 4)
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

# 13. Save model
joblib.dump(model, "models/baseline_xgboost.pkl")

# 14. Save predictions
joblib.dump(
    predictions,
    "outputs/baseline_xgboost_predictions.pkl"
)

print("\nStandalone XGBoost model saved successfully!")
print("Predictions saved successfully!")

