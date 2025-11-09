"""
generate_data.py
Create a synthetic credit approval dataset and save to CSV.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import os

def generate_and_save(csv_path="data/credit_synthetic.csv", n_samples=1000, random_state=42):
    rng = np.random.RandomState(random_state)
    X, y = make_classification(n_samples=n_samples, n_features=5, n_informative=3,
                               n_redundant=0, n_repeated=0, n_classes=2,
                               weights=[0.6, 0.4], class_sep=1.0, random_state=random_state)
    df = pd.DataFrame(X, columns=["f1","f2","f3","f4","f5"])
    df["income"] = np.round((df["f1"] - df["f2"]) * 15000 + 45000)
    df["credit_score"] = np.round((df["f3"] * 150) + 600)
    df["debt"] = np.round((df["f4"] + 1.5) * 5000)
    df["years_employed"] = np.abs(np.round((df["f5"] * 3) + 5))
    df["age"] = np.clip(np.round((df["f1"] * 8) + 40), 18, 75)
    education_levels = ["High School", "Bachelor", "Master", "PhD"]
    df["education"] = rng.choice(education_levels, size=n_samples, p=[0.35, 0.4, 0.2, 0.05])
    marital_status = ["Single", "Married", "Divorced"]
    df["marital_status"] = rng.choice(marital_status, size=n_samples, p=[0.5, 0.4, 0.1])
    df["approved"] = y
    for col in ["income", "credit_score", "education"]:
        mask = rng.rand(n_samples) < 0.03
        df.loc[mask, col] = np.nan
    df["debt_to_income"] = df["debt"] / (df["income"].replace({0:1}))
    df = df.drop(columns=["f1","f2","f3","f4","f5"])
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved synthetic dataset to {csv_path}")

if __name__ == "__main__":
    generate_and_save()
