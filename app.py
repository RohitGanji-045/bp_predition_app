from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import os
from model_utils import train_and_save_model, load_model, predict_risk

MODEL_PATH = "model.joblib"

app = Flask(__name__)

# Train or load model at startup
if not os.path.exists(MODEL_PATH):
    print("No saved model found — training a demo model on synthetic data...")
    train_and_save_model(MODEL_PATH)
model = load_model(MODEL_PATH)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None)


@app.route("/predict", methods=["POST"])
def predict():
    # Read form values
    try:
        age = int(request.form.get("age", 30))
        gender = request.form.get("gender", "male")
        height_cm = float(request.form.get("height", 170))
        weight_kg = float(request.form.get("weight", 70))
        family_history = int(request.form.get("family_history", 0))
        smoking = int(request.form.get("smoking", 0))
        exercise = int(request.form.get("exercise", 3))
        salty_food = int(request.form.get("salty_food", 0))
        headaches = int(request.form.get("headaches", 0))
    except Exception as e:
        return render_template("index.html", result={"error": "Invalid input: "+str(e)})

    # compute BMI
    height_m = height_cm / 100.0
    bmi = 0.0
    if height_m > 0:
        bmi = weight_kg / (height_m ** 2)

    features = {
        "age": age,
        "bmi": round(bmi, 2),
        "family_history": family_history,
        "smoking": smoking,
        "exercise": exercise,
        "salty_food": salty_food,
        "headaches": headaches
    }

    # Make prediction
    prob, label = predict_risk(model, features)

    # Build user-friendly text
    if label == "Low":
        advice = "Low risk. Maintain healthy lifestyle; re-check periodically."
    elif label == "Moderate":
        advice = "Moderate risk. Consider lifestyle changes and consult a physician if concerned."
    else:
        advice = "High risk. Please consult a healthcare professional for proper evaluation."

    result = {
        "features": features,
        "probability": f"{prob*100:.1f}%",
        "label": label,
        "advice": advice
    }

    return render_template("index.html", result=result)


if __name__ == "__main__":
    # app.run(debug=True)  # for development
    app.run(host="0.0.0.0", port=5000)
