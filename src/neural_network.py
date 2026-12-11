
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

# -----------------------------------------
# 1. Set random seed and device
# -----------------------------------------

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# -----------------------------------------
# 2. Load balanced training data
# -----------------------------------------

X_train = joblib.load("outputs/X_train_balanced.pkl")
y_train = joblib.load("outputs/y_train_balanced.pkl")

X_test = joblib.load("outputs/X_test.pkl")
y_test = joblib.load("outputs/y_test.pkl")

# Convert sparse matrices to dense arrays if required
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

if hasattr(X_test, "toarray"):
    X_test = X_test.toarray()

X_train = np.asarray(X_train, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)


# -----------------------------------------
# 3. Encode disaster labels
# -----------------------------------------

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

number_of_features = X_train.shape[1]
number_of_classes = len(label_encoder.classes_)

print("\nInput features:", number_of_features)
print("Disaster classes:", list(label_encoder.classes_))


# -----------------------------------------
# 4. Create Neural Network
# -----------------------------------------

class DisasterNeuralNetwork(nn.Module):

    def __init__(self, input_size, number_of_classes):

        super().__init__()

        # Feature extraction layers
        self.feature_extractor = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU()
        )

        # Classification layer used during training
        self.classifier = nn.Linear(32, number_of_classes)

    def forward(self, x):

        features = self.feature_extractor(x)

        output = self.classifier(features)

        return output

    def extract_features(self, x):

        return self.feature_extractor(x)


# -----------------------------------------
# 5. Prepare PyTorch tensors
# -----------------------------------------

X_tensor = torch.tensor(X_train, dtype=torch.float32)

y_tensor = torch.tensor(
    y_train_encoded,
    dtype=torch.long
)

dataset = TensorDataset(X_tensor, y_tensor)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)


# -----------------------------------------
# 6. Initialize the model
# -----------------------------------------

model = DisasterNeuralNetwork(
    number_of_features,
    number_of_classes
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# -----------------------------------------
# 7. Train the Neural Network
# -----------------------------------------

epochs = 50

print("\nStarting Neural Network training...")

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for inputs, labels in loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        predictions = model(inputs)

        loss = criterion(predictions, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {average_loss:.4f}"
        )


# -----------------------------------------
# 8. Extract Neural Network features
# -----------------------------------------

model.eval()

with torch.no_grad():

    train_tensor = torch.tensor(
        X_train, dtype=torch.float32
    ).to(device)

    test_tensor = torch.tensor(
        X_test, dtype=torch.float32
    ).to(device)

    train_features = model.extract_features(
        train_tensor
    ).cpu().numpy()

    test_features = model.extract_features(
        test_tensor
    ).cpu().numpy()


# -----------------------------------------
# 9. Save model and extracted features
# -----------------------------------------

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    "models/neural_network.pth"
)

joblib.dump(
    label_encoder,
    "models/label_encoder.pkl"
)

joblib.dump(
    train_features,
    "outputs/neural_train_features.pkl"
)

joblib.dump(
    test_features,
    "outputs/neural_test_features.pkl"
)

joblib.dump(
    y_train_encoded,
    "outputs/y_train_encoded.pkl"
)

joblib.dump(
    y_test_encoded,
    "outputs/y_test_encoded.pkl"
)

print("\nNeural Network training completed!")

print("Training feature shape:", train_features.shape)
print("Testing feature shape:", test_features.shape)

print("\nSaved Neural Network model successfully!")
