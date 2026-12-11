
import joblib
import pandas as pd
import config


def main():

    print("\n====================================")
    print("     HEART DISEASE PREDICTION")
    print("====================================")

    # Load trained Random Forest model
    model = joblib.load(config.RANDOM_FOREST_MODEL_PATH)

    # Get clinical details from user
    print("\nEnter the clinical details:\n")

    fields = {
        "age": "Age",
        "sex": "Sex (1=Male, 0=Female)",
        "cp": "Chest Pain Type (1-4)",
        "trestbps": "Resting Blood Pressure",
        "chol": "Cholesterol",
        "fbs": "Fasting Blood Sugar (1=Yes, 0=No)",
        "restecg": "Resting ECG (0-2)",
        "thalach": "Maximum Heart Rate",
        "exang": "Exercise Angina (1=Yes, 0=No)",
        "oldpeak": "Oldpeak",
        "slope": "Slope (1-3)",
        "ca": "Major Vessels (0-3)",
        "thal": "Thalassemia (3, 6, 7)"
    }

    patient_data = {}

    for column, label in fields.items():

        value = float(input(label + ": "))
        patient_data[column] = value

    # Convert input into DataFrame
    input_data = pd.DataFrame(
        [patient_data],
        columns=config.FEATURE_COLUMNS
    )

    # Make prediction
    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    # Display result
    print("\n====================================")
    print("          PREDICTION RESULT")
    print("====================================")

    if prediction == 1:
        print("Model Prediction: Heart Disease")
    else:
        print("Model Prediction: No Heart Disease")

    print(f"Model Estimated Probability: {probability * 100:.2f}%")

    print("\nNote: This is an experimental ML prediction,")
    print("not a medical diagnosis.")

    print("====================================")


if __name__ == "__main__":
    main()
