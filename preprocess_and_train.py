"""
preprocess_and_train.py
Load dataset, run preprocessing pipeline, train logistic regression, save model outputs.
"""
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

def run_pipeline(csv_path="data/credit_synthetic.csv", output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    categorical_features = ["education","marital_status"]
    numeric_features = ["income","credit_score","debt","years_employed","age","debt_to_income"]
    X = df[categorical_features + numeric_features]
    y = df["approved"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])
    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(solver="liblinear", penalty="l2", class_weight="balanced", random_state=42))
    ])
    clf.fit(X_train, y_train)
    # save model
    joblib.dump(clf, os.path.join(output_dir, "pipeline.pkl"))
    # extract features and coefficients
    ohe = clf.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    ohe_feature_names = list(ohe.get_feature_names_out(categorical_features))
    feature_names = numeric_features + ohe_feature_names
    coeffs = clf.named_steps["classifier"].coef_[0]
    odds_ratios = np.exp(coeffs)
    coef_df = pd.DataFrame({"feature": feature_names, "coef": coeffs, "odds_ratio": odds_ratios})
    coef_df.to_csv(os.path.join(output_dir, "coefficients.csv"), index=False)
    print("Training complete. Model and coefficients saved.")
    return clf, X_test, y_test

if __name__ == "__main__":
    run_pipeline()
