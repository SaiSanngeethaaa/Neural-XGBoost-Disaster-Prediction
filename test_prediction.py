
from src.predict import predict_disaster

sample_data = {
    "Country": "India",
    "Region": "Southern Asia",
    "Start Year": 2024,
    "Start Month": 6,
    "Magnitude": 100,
    "Magnitude Scale": "Km2",
    "Latitude": 17.385,
    "Longitude": 78.486
}

result = predict_disaster(sample_data)

print("\n========== DISASTER PREDICTION ==========")

print("Predicted Disaster:", result["prediction"])

print("Confidence:", result["confidence"], "%")

print("\nClass Probabilities:")

for disaster, probability in result["probabilities"].items():

    print(f"{disaster}: {probability:.2f}%")
