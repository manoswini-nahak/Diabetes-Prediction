# Diabetes Prediction Project

This project uses Machine Learning to predict whether a person has diabetes based on three key features: **Glucose Level**, **BMI**, and **Age**.

## Algorithms Used

We implement and compare two popular algorithms:

1.  **Logistic Regression**:
    *   **How it works**: It estimates the probability that a given instance belongs to a specific class (Diabetes or No Diabetes). It fits a "S" shaped logistic function to the data.
    *   **Detection Logic**: It learns a weighted sum of the input features (e.g., `0.5*Glucose + 0.3*BMI + 0.1*Age`). If the resulting probability is greater than 50%, it predicts "Diabetes".

2.  **K-Nearest Neighbors (KNN)**:
    *   **How it works**: It stores all available cases and classifies new cases based on a similarity measure (e.g., distance functions).
    *   **Detection Logic**: To predict for a new patient, it looks at the 'K' (we used 5) most similar patients in the training data. If the majority of them have diabetes, it predicts "Diabetes" for the new patient.

## Project Structure

*   `generate_data.py`: Generates a synthetic dataset (`diabetes_data.csv`) with realistic correlations (e.g., higher glucose/BMI increases diabetes risk).
*   `train_model.py`:
    *   Loads the data.
    *   Splits it into training (80%) and testing (20%) sets.
    *   Trains both Logistic Regression and KNN models.
    *   Evaluates accuracy on the test set.
    *   Demonstrates a prediction on a sample patient.
    *   Saves the trained models to `.pkl` files for future use.

## How to Run

1.  **Generate Data**:
    ```bash
    python generate_data.py
    ```
    This will create `diabetes_data.csv`.

2.  **Train & Predict**:
    ```bash
    python train_model.py
    ```
    This will output the accuracy of both models and a sample prediction.
3.  **Run Prediction CLI**:
    ```bash
    python predict.py
    ```
    Follow the prompts to enter Glucose, BMI, and Age to get a prediction.

4.  **Run Web App**:
    First, install Streamlit:
    ```bash
    pip install streamlit
    ```
    Then run the app:
    ```bash
    streamlit run app.py
    ```
    This will open a web interface in your browser.

## Example Output

You might see output like this:
```
Logistic Regression Accuracy: 0.8500
KNN Accuracy: 0.8300

Prediction Example:
Input: Glucose=150, BMI=30.0, Age=50
Logistic Regression Probability of Diabetes: 0.8800 (High Risk)
KNN Probability of Diabetes: 0.8000 (High Risk)
```
