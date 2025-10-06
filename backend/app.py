from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from React

# ------------------- Load Models -------------------
decision_tree = joblib.load("saved_models/decision_tree.pkl")
random_forest = joblib.load("saved_models/random_forest.pkl")
svm = joblib.load("saved_models/svm.pkl")
scaler = joblib.load("saved_models/scaler.pkl")

# Load the feature columns (list of 87 features used for training)
feature_columns = joblib.load("saved_models/feature_columns.pkl")


# ------------------- Feature Extraction -------------------
def extract_features(url_data):
    """
    url_data: dict containing numeric features from frontend
    Returns a numpy array with proper 87 features
    """
    # Convert dict to DataFrame
    df = pd.DataFrame([url_data])

    # Add missing columns with zeros
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    # Keep only columns in the correct order
    df = df[feature_columns]

    return df.values


# ------------------- Prediction -------------------
def map_label(label):
    """Convert string label to integer"""
    if label in [1, "phishing"]:
        return 1
    return 0  # for legitimate or 0


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json  # Expect JSON with URL features

    try:
        # Extract features with proper padding/order
        X = extract_features(data)

        # Decision Tree
        dt_pred_raw = decision_tree.predict(X)[0]
        dt_pred = map_label(dt_pred_raw)

        # Random Forest
        rf_pred_raw = random_forest.predict(X)[0]
        rf_pred = map_label(rf_pred_raw)

        # SVM (needs scaling)
        X_scaled = scaler.transform(X)
        svm_pred_raw = svm.predict(X_scaled)[0]
        svm_pred = map_label(svm_pred_raw)

        return jsonify({
            "decision_tree": dt_pred,
            "random_forest": rf_pred,
            "svm": svm_pred
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
