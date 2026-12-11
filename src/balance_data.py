
import joblib
from imblearn.over_sampling import SMOTE
from collections import Counter

# Load training and testing data
X_train = joblib.load("outputs/X_train.pkl")
X_test = joblib.load("outputs/X_test.pkl")

y_train = joblib.load("outputs/y_train.pkl")
y_test = joblib.load("outputs/y_test.pkl")

# Display original class distribution
print("Before SMOTE:")
print(Counter(y_train))

# Apply SMOTE only to training data
smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

# Display balanced distribution
print("\nAfter SMOTE:")
print(Counter(y_train_balanced))

# Save balanced training data
joblib.dump(
    X_train_balanced,
    "outputs/X_train_balanced.pkl"
)

joblib.dump(
    y_train_balanced,
    "outputs/y_train_balanced.pkl"
)

print("\nSMOTE completed successfully!")

print("Balanced training shape:", X_train_balanced.shape)
print("Testing shape (unchanged):", X_test.shape)
