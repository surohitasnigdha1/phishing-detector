# backend/model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import joblib
import os

class PhishingModel:
    def __init__(self):
        self.models = {
            "decision_tree": DecisionTreeClassifier(),
            "random_forest": RandomForestClassifier(),
            "svm": SVC(probability=True)
        }
        self.scaler = StandardScaler()
        self.trained_models_dir = "saved_models"
        os.makedirs(self.trained_models_dir, exist_ok=True)

    def train_all(self, dataset_path):
        # Load dataset
        df = pd.read_csv(dataset_path)

        # Separate features and target
        X = df.drop("status", axis=1)  # target column
        y = df["status"]

        # Keep only numeric features
        X = X.select_dtypes(include=["int64", "float64"])

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale features for SVM
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train all models
        for name, model in self.models.items():
            if name == "svm":
                model.fit(X_train_scaled, y_train)
                score = model.score(X_test_scaled, y_test)
            else:
                model.fit(X_train, y_train)
                score = model.score(X_test, y_test)

            print(f"{name} accuracy: {score:.2f}")
            joblib.dump(model, os.path.join(self.trained_models_dir, f"{name}.pkl"))

        # Save scaler
        joblib.dump(self.scaler, os.path.join(self.trained_models_dir, "scaler.pkl"))
        print("✅ All models trained and saved!")
