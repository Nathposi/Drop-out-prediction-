import numpy as np
import pandas as pd

# Load the dataset
df = pd.read_csv('student_data.csv')

print("### First 5 rows of the data ###")
print(df.head())

# Basic summary statistics
print("\n### Data Summary ###")
print(df.describe())

# Check the balance of the target variable
print("\n### Dropout Risk Count ###")
print(df['Dropout_Risk'].value_counts())

# --- Step 3: Feature Selection Analysis (Correlation) ---

# Calculate the correlation matrix
correlation_matrix = df.corr()

# Get the correlations with the 'Dropout_Risk' column
target_correlation = correlation_matrix['Dropout_Risk'].sort_values(ascending=False)

print("\n### Feature Correlation with Dropout_Risk ###")
print(target_correlation)

# Select features based on correlation (e.g., magnitude > 0.2)
selected_features = target_correlation[abs(target_correlation) > 0.2].index.tolist()
if 'Dropout_Risk' in selected_features:
    selected_features.remove('Dropout_Risk')

print(f"\nFeatures selected based on correlation magnitude (> 0.2): {selected_features}")

# --- Step 4: Simplified Model Training (Proxy for Prediction) ---

# Select a feature for the simple model (e.g., Absences_Total),
# which was highly correlated in Step 3
model_feature = 'Absences_Total'

# Bin the continuous feature into groups (e.g., Low, Medium, High Absences)
# Use the pandas qcut function to create bins with roughly equal number of students
# The 'retbins=True' option returns the actual numerical cut-points
bins, labels = pd.qcut(df[model_feature], q=3, labels=['Low', 'Medium', 'High'], retbins=True, duplicates='drop')

# Calculate the average dropout risk (mean of Dropout_Risk) for each bin
# This mean value serves as the simple predictive score for that group.
risk_by_group = df.groupby(bins, observed=False)['Dropout_Risk'].mean().reset_index()
risk_by_group.columns = [model_feature + '_Group', 'Average_Risk_Score']

print(f"\n### Simplified Risk Model Based on {model_feature} ###")
print(f"Feature Bins (Cut-points): {labels}")
print(risk_by_group)