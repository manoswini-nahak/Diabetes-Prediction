import pandas as pd
import numpy as np
import random

def generate_diabetes_data(num_samples=500):
    """
    Generates synthetic data for diabetes prediction.
    Features: Glucose, BMI, Age
    Target: Outcome (0: No Diabetes, 1: Diabetes)
    """
    data = []
    
    for _ in range(num_samples):
        # Generate realistic random values
        age = random.randint(20, 80)
        bmi = round(random.uniform(18.0, 45.0), 1)
        glucose = random.randint(70, 200)
        
        # logical probability for diabetes (feature engineering for synthetic correlation)
        probability = 0.1 # base probability
        
        if glucose > 140:
            probability += 0.4
        elif glucose > 100:
            probability += 0.1
            
        if bmi > 30:
            probability += 0.3
        elif bmi > 25:
            probability += 0.1
            
        if age > 50:
            probability += 0.2
        elif age > 35:
            probability += 0.1
            
        # Determine outcome based on probability
        outcome = 1 if random.random() < probability else 0
        
        data.append([glucose, bmi, age, outcome])
        
    df = pd.DataFrame(data, columns=['Glucose', 'BMI', 'Age', 'Outcome'])
    return df

if __name__ == "__main__":
    print("Generating synthetic diabetes data...")
    df = generate_diabetes_data()
    output_file = 'diabetes_data.csv'
    df.to_csv(output_file, index=False)
    print(f"Data saved to {output_file}")
    print(df.head())
    print("\nClass distribution:")
    print(df['Outcome'].value_counts())
