
import joblib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
MODEL_DIR = BASE_DIR / "models"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Load actual labels and model predictions
y_true = np.asarray(
    joblib.load(OUTPUT_DIR / "y_test_encoded.pkl")
).ravel()

hybrid_pred = np.asarray(
    joblib.load(OUTPUT_DIR / "xgboost_predictions.pkl")
).ravel()

baseline_pred = np.asarray(
    joblib.load(OUTPUT_DIR / "baseline_xgboost_predictions.pkl")
).ravel()

improved_pred = np.asarray(
    joblib.load(OUTPUT_DIR / "improved_xgboost_predictions.pkl")
).ravel()

# Load class names
label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
class_names = label_encoder.classes_
class_labels = np.arange(len(class_names))

# Check prediction lengths
assert len(y_true) == len(hybrid_pred)
assert len(y_true) == len(baseline_pred)
assert len(y_true) == len(improved_pred)

models = {
    "Hybrid Neural-XGBoost": hybrid_pred,
    "Baseline XGBoost": baseline_pred,
    "Improved XGBoost": improved_pred
}

print("Loaded predictions successfully.")
print("Classes:", list(class_names))

# ----------------------------------
# 1. Macro F1 comparison
# ----------------------------------

macro_f1 = [
    f1_score(y_true, predictions, average="macro")
    for predictions in models.values()
]

plt.figure(figsize=(9, 5))
plt.bar(list(models.keys()), macro_f1)
plt.title("Macro F1 Score Comparison")
plt.ylabel("Macro F1 Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(PLOT_DIR / "macro_f1_comparison.png", dpi=300)
plt.close()

# ----------------------------------
# 2. Wildfire performance comparison
# ----------------------------------

wildfire_indices = [
    i for i, name in enumerate(class_names)
    if "wildfire" in str(name).lower()
]

if not wildfire_indices:
    raise ValueError("Wildfire class was not found in label encoder.")

wildfire_label = wildfire_indices[0]

wildfire_precision = []
wildfire_recall = []
wildfire_f1 = []

for predictions in models.values():
    wildfire_precision.append(
        precision_score(
            y_true, predictions,
            labels=[wildfire_label],
            average="macro",
            zero_division=0
        )
    )

    wildfire_recall.append(
        recall_score(
            y_true, predictions,
            labels=[wildfire_label],
            average="macro",
            zero_division=0
        )
    )

    wildfire_f1.append(
        f1_score(
            y_true, predictions,
            labels=[wildfire_label],
            average="macro",
            zero_division=0
        )
    )

x = np.arange(len(models))
width = 0.25

plt.figure(figsize=(10, 5))
plt.bar(x - width, wildfire_precision, width, label="Precision")
plt.bar(x, wildfire_recall, width, label="Recall")
plt.bar(x + width, wildfire_f1, width, label="F1 Score")

plt.xticks(x, list(models.keys()), rotation=15)
plt.ylabel("Score")
plt.title("Wildfire Class Performance Comparison")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_DIR / "wildfire_comparison.png", dpi=300)
plt.close()

# ----------------------------------
# 3. Confusion matrices
# ----------------------------------

plot_names = {
    "Hybrid Neural-XGBoost":
        "hybrid_neural_xgboost_confusion_matrix.png",

    "Baseline XGBoost":
        "baseline_xgboost_confusion_matrix.png",

    "Improved XGBoost":
        "improved_xgboost_confusion_matrix.png"
}

for model_name, predictions in models.items():

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=class_labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(model_name + " Confusion Matrix")
    plt.tight_layout()

    filename = plot_names[model_name]
    plt.savefig(PLOT_DIR / filename, dpi=300)
    plt.close()

# ----------------------------------
# 4. Print model results
# ----------------------------------

print("\nMODEL PERFORMANCE RESULTS")

for model_name, predictions in models.items():

    print("\n", model_name)
    print("Accuracy:", round(accuracy_score(y_true, predictions), 4))
    print(
        "Macro F1:",
        round(f1_score(y_true, predictions, average="macro"), 4)
    )

print("\nAll visualizations generated successfully!")
print("Saved in:", PLOT_DIR)
