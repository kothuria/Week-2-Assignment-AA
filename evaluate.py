"""
evaluate.py
Load trained pipeline, compute metrics and save evaluation plots.
"""
import joblib
import pandas as pd
import numpy as np
import os
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

def evaluate_model(pipeline_path="outputs/pipeline.pkl", X_test=None, y_test=None, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    clf = joblib.load(pipeline_path)
    if X_test is None or y_test is None:
        raise ValueError("Provide X_test and y_test (or modify code to load test split).")
    y_proba = clf.predict_proba(X_test)[:,1]
    y_pred = (y_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }
    with open(os.path.join(output_dir, "metrics.txt"), "w") as f:
        for k,v in metrics.items():
            f.write(f"{k}: {v}\n")
    # save confusion matrix
    plt.figure(figsize=(4,3))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix (threshold=0.5)")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i,j], ha="center", va="center")
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), bbox_inches="tight")
    plt.close()
    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, label=f"ROC AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0,1],[0,1], linestyle="--", color="gray")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), bbox_inches="tight")
    plt.close()
    print("Evaluation complete. Metrics and plots saved.")
    return metrics

if __name__ == "__main__":
    # Example usage: load the pipeline outputs from preprocess_and_train's returned values
    print("This file expects X_test and y_test passed in from preprocess script or another runner.")
