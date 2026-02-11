import pickle
import numpy as np

def load_models():
    try:
        with open('model_logreg.pkl', 'rb') as f:
            log_reg = pickle.load(f)
        with open('model_knn.pkl', 'rb') as f:
            knn = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return log_reg, knn, scaler
    except FileNotFoundError:
        print("Error: Model files not found. Please run train_model.py first.")
        return None, None, None

def predict_diabetes():
    print("--- Diabetes Prediction CLI ---")
    log_reg, knn, scaler = load_models()
    
    if not log_reg:
        return

    try:
        glucose = float(input("Enter Glucose level: "))
        bmi = float(input("Enter BMI: "))
        age = float(input("Enter Age: "))
    except ValueError:
        print("Invalid input. Please enter numeric values.")
        return

    # Prepare input for prediction
    input_data = np.array([[glucose, bmi, age]])
    
    # Scale the input
    input_scaled = scaler.transform(input_data)
    
    # Get predictions
    pred_log = log_reg.predict(input_scaled)[0]
    prob_log = log_reg.predict_proba(input_scaled)[0][1]
    
    pred_knn = knn.predict(input_scaled)[0]
    prob_knn = knn.predict_proba(input_scaled)[0][1]
    
    print("\n--- Results ---")
    print(f"Logistic Regression: {'Diabetes' if pred_log == 1 else 'No Diabetes'} (Probability: {prob_log:.4f})")
    print(f"KNN Classifier:      {'Diabetes' if pred_knn == 1 else 'No Diabetes'} (Probability: {prob_knn:.4f})")

if __name__ == "__main__":
    predict_diabetes()
