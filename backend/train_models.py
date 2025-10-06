import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("phishing_dataset.csv")  # replace with your dataset path

# Encode target column to numeric
# Assumes column 'status' has values like 'legitimate' and 'phishing'
le = LabelEncoder()
df['status'] = le.fit_transform(df['status'])  # legitimate=0, phishing=1
joblib.dump(le, "saved_models/label_encoder.pkl")  # save for future decoding

y = df["status"]

# Drop non-numeric columns (like URL) and target
X_df = df.drop(columns=["url", "status"])

# Save feature columns for Flask
feature_columns = X_df.columns.tolist()
joblib.dump(feature_columns, "saved_models/feature_columns.pkl")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)

# Scale features for SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "saved_models/scaler.pkl")

# Decision Tree
decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(X_train, y_train)
print("Decision Tree Accuracy:", accuracy_score(y_test, decision_tree.predict(X_test)))
joblib.dump(decision_tree, "saved_models/decision_tree.pkl")

# Random Forest
random_forest = RandomForestClassifier(n_estimators=100, random_state=42)
random_forest.fit(X_train, y_train)
print("Random Forest Accuracy:", accuracy_score(y_test, random_forest.predict(X_test)))
joblib.dump(random_forest, "saved_models/random_forest.pkl")

# SVM
svm = SVC(kernel="linear", probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)
print("SVM Accuracy:", accuracy_score(y_test, svm.predict(X_test_scaled)))
joblib.dump(svm, "saved_models/svm.pkl")

print("✅ All models trained and saved successfully!")
