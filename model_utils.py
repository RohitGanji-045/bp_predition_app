import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from joblib import dump, load

# Define the order of features expected by the model
FEATURE_ORDER = ["age", "bmi", "family_history", "smoking", "exercise", "salty_food", "headaches"]

def synthesize_data(n=3000, random_state=42):
    """
    Generate synthetic data for demo purposes.
    Creates a dataset with age, bmi, family history, smoking, exercise, diet, and symptoms.
    """
    rng = np.random.RandomState(random_state)
    ages = rng.randint(18, 80, size=n)
    bmis = rng.normal(26, 5, size=n).clip(15, 45)
    family = rng.binomial(1, 0.25, size=n)
    smoking = rng.binomial(1, 0.18, size=n)
    exercise = rng.randint(0, 7, size=n)  # days per week
    salty = rng.binomial(1, 0.3, size=n)
    headaches = rng.binomial(1, 0.2, size=n)

    # Risk score based on features
    score = (
        0.03 * (ages - 40) +       # older -> higher
        0.12 * (bmis - 25) +       # higher BMI -> higher
        0.8 * family +
        0.9 * smoking -
        0.15 * exercise +
        0.6 * salty +
        0.4 * headaches +
        rng.normal(0, 1, size=n)
    )

    # Convert to probability and label
    probs = 1 / (1 + np.exp(-score / 3.0))
    labels = (probs > 0.6).astype(int)

    df = pd.DataFrame({
        "age": ages,
        "bmi": bmis,
        "family_history": family,
        "smoking": smoking,
        "exercise": exercise,
        "salty_food": salty,
        "headaches": headaches,
        "label": labels
    })
    return df, probs

def train_and_save_model(path="model.joblib"):
    """
    Train a Logistic Regression model on synthetic data and save it to disk.
    """
    df, _ = synthesize_data()
    X = df[FEATURE_ORDER].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    dump({"model": model, "features": FEATURE_ORDER}, path)
    print("✅ Model trained and saved to", path)
    return model

def load_model(path="model.joblib"):
    """
    Load the trained model and feature order from disk.
    """
    return load(path)

def predict_risk(saved, features_dict):
    """
    Use the saved model to predict hypertension risk from user input.
    Returns (probability, label).
    """
    model = saved["model"]
    order = saved["features"]

    x = [features_dict[f] for f in order]
    x_arr = np.array(x).reshape(1, -1)

    prob = model.predict_proba(x_arr)[0][1]  # probability of 'high' risk

    # Map probability to categories
    if prob < 0.30:
        label = "Low"
    elif prob < 0.60:
        label = "Moderate"
    else:
        label = "High"

    return prob, label
