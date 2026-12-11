
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load label encoder
encoder = joblib.load("models/label_encoder.pkl")

# Load true test labels
y_test = joblib.load("outputs/y_test.pkl")
y_test = encoder.transform(np.asarray(y_test).ravel())

# Load predictions from all three models
hybrid_pred = joblib.load("outputs/xgboost_predictions.pkl")
baseline_pred = joblib.load("outputs/baseline_xgboost_predictions.pkl")
improved_pred = joblib.load("outputs/improved_xgboost_predictions.pkl")

predictions = {
    "Hybrid Neural-XGBoost": hybrid_pred,
    "Baseline XGBoost": baseline_pred,
    "Improved XGBoost": improved_pred
}

# Calculate metrics
results = {}

for name, pred in predictions.items():
    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0)
    }

# Print comparison
print("\nMODEL PERFORMANCE COMPARISON")
print("--------------------------------")

for name, metrics in results.items():
    print("\n", name)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

# Create output directory if needed
import os
os.makedirs("outputs/plots", exist_ok=True)

# Accuracy and Macro F1 charts
for metric in ["Accuracy", "Macro F1"]:
    plt.figure(figsize=(9, 5))

    names = list(results.keys())
    values = [results[name][metric] for name in names]

    plt.bar(names, values)
    plt.title(f"{metric} Comparison")
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()

    filename = metric.lower().replace(" ", "_")
    plt.savefig(f"outputs/plots/{filename}_comparison.png")
    plt.show()
    plt.close()

# Wildfire precision and recall comparison
plt.figure(figsize=(9, 5))

wildfire_precision = []
wildfire_recall = []

for pred in predictions.values():
    wildfire_precision.append(
        precision_score(y_test, pred, labels=[2], average="macro", zero_division=0)
    )
    wildfire_recall.append(
        recall_score(y_test, pred, labels=[2], average="macro", zero_division=0)
    )

x = np.arange(len(predictions))
width = 0.35

plt.bar(x - width/2, wildfire_precision, width, label="Precision")
plt.bar(x + width/2, wildfire_recall, width, label="Recall")

plt.xticks(x, predictions.keys(), rotation=15)
plt.ylabel("Score")
plt.title("Wildfire Detection Comparison")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig("outputs/plots/wildfire_comparison.png")
plt.show()
plt.close()

# Confusion matrices
for name, pred in predictions.items():
    cm = confusion_matrix(y_test, pred)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_").replace("-", "_")
    plt.savefig(f"outputs/plots/{filename}_confusion_matrix.png")
    plt.show()
    plt.close()

print("\nAll comparison charts saved in outputs/plots/")
