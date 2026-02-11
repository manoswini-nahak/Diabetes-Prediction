import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def train_and_evaluate():
    # 1. Load Data
    print("Loading data...")
    try:
        df = pd.read_csv('diabetes_data.csv')
    except FileNotFoundError:
        print("Error: diabetes_data.csv not found. Please run generate_data.py first.")
        return

    X = df[['Glucose', 'BMI', 'Age']]
    y = df['Outcome']

    # 2. Split Data
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Standardize Features (Important for specific algorithms like KNN)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Train Logistic Regression
    print("\nTraining Logistic Regression...")
    log_reg = LogisticRegression()
    log_reg.fit(X_train_scaled, y_train)
    y_pred_log = log_reg.predict(X_test_scaled)
    acc_log = accuracy_score(y_test, y_pred_log)
    print(f"Logistic Regression Accuracy: {acc_log:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))

    # 5. Train KNN Classifier
    print("\nTraining KNN Classifier...")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    y_pred_knn = knn.predict(X_test_scaled)
    acc_knn = accuracy_score(y_test, y_pred_knn)
    print(f"KNN Accuracy: {acc_knn:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))

    # 6. Prediction Example
    print("\nPrediction Example:")
    # Example: Glucose=150, BMI=30.0, Age=50 (Should be High Risk)
    sample_data = np.array([[150, 30.0, 50]])
    sample_scaled = scaler.transform(sample_data)
    
    prob_log = log_reg.predict_proba(sample_scaled)[0][1]
    prob_knn = knn.predict_proba(sample_scaled)[0][1]
    
    print(f"Input: Glucose=150, BMI=30.0, Age=50")
    print(f"Logistic Regression Probability of Diabetes: {prob_log:.4f}")
    print(f"KNN Probability of Diabetes: {prob_knn:.4f}")

    # Save models (optional, good practice)
    with open('model_logreg.pkl', 'wb') as f:
        pickle.dump(log_reg, f)
    with open('model_knn.pkl', 'wb') as f:
        pickle.dump(knn, f)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("\nModels saved to disk.")

if __name__ == "__main__":
    train_and_evaluate()
