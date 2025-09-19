import pandas as pd
import random

answers = ["yes", "no"]
data = []

while len(data) < 1000:
    salt = random.choice(answers)
    spicy = random.choice(answers)
    anger = random.choice(answers)
    stress = random.choice(answers)
    exercise = random.choice(answers)
    sleep = random.choice(answers)
    smoking = random.choice(answers)
    family = random.choice(answers)

    # Risk score rules
    risk_score = 0
    if salt == "yes": risk_score += 1
    if stress == "yes": risk_score += 2
    if anger == "yes": risk_score += 1
    if smoking == "yes": risk_score += 2
    if sleep == "yes": risk_score += 1  # less sleep = risk
    if family == "yes": risk_score += 2
    if exercise == "no": risk_score += 1

    bp = "high" if risk_score >= 4 else "normal"

    # Add row
    data.append([salt, spicy, anger, stress, exercise, sleep, smoking, family, bp])

df = pd.DataFrame(data, columns=["salt","spicy","anger","stress","exercise","sleep","smoking","family","bp"])

# Check balance
print(df["bp"].value_counts())

df.to_csv("bp_dataset.csv", index=False)
print("✅ Balanced dataset saved as bp_dataset.csv")
