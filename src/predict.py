
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path


# -----------------------------------------
# 1. Neural Network architecture
# -----------------------------------------

class DisasterNeuralNetwork(nn.Module):

    def __init__(self, input_size, number_of_classes):

        super().__init__()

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

        self.classifier = nn.Linear(32, number_of_classes)

    def forward(self, x):

        features = self.feature_extractor(x)
        return self.classifier(features)

    def extract_features(self, x):

        return self.feature_extractor(x)


# -----------------------------------------
# 2. Load saved models
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

device = torch.device("cpu")

preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

xgb_model = joblib.load(
    MODEL_DIR / "xgboost_model.pkl"
)

number_of_features = len(preprocessor.get_feature_names_out())

neural_model = DisasterNeuralNetwork(
    input_size=number_of_features,
    number_of_classes=len(label_encoder.classes_)
)

neural_model.load_state_dict(
    torch.load(
        MODEL_DIR / "neural_network.pth",
        map_location=device
    )
)

neural_model.to(device)
neural_model.eval()


# -----------------------------------------
# 3. Prediction function
# -----------------------------------------

def predict_disaster(input_data):

    # Convert user input into DataFrame
    input_df = pd.DataFrame([input_data])

    # Apply the same preprocessing used during training
    processed_data = preprocessor.transform(input_df)

    # Convert sparse matrix if necessary
    if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()

    processed_data = np.asarray(
        processed_data,
        dtype=np.float32
    )

    # Convert into PyTorch tensor
    input_tensor = torch.tensor(
        processed_data,
        dtype=torch.float32
    ).to(device)

    # Extract Neural Network features
    with torch.no_grad():

        neural_features = neural_model.extract_features(
            input_tensor
        ).cpu().numpy()

    # Predict using trained XGBoost model
    probabilities = xgb_model.predict_proba(
        neural_features
    )[0]

    predicted_index = int(np.argmax(probabilities))

    predicted_class = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(probabilities[predicted_index]) * 100

    # Prepare probability results
    class_probabilities = {
        class_name: float(probability) * 100
        for class_name, probability in zip(
            label_encoder.classes_,
            probabilities
        )
    }

    return {
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": class_probabilities
    }
