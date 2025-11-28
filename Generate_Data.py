import numpy as np
import pandas as pd

# Set a seed for reproducibility
np.random.seed(42)

# Define the number of students
num_students = 100

# Generate Features
# 1. Study Hours (Higher hours -> Lower risk)
study_hours = np.random.uniform(5, 25, num_students).round(1)

# 2. Absences (Higher absences -> Higher risk)
absences = np.random.randint(0, 20, num_students)

# 3. Parental Support (1: Low, 2: Medium, 3: High)
parental_support = np.random.choice([1, 2, 3], num_students, p=[0.25, 0.50, 0.25])

# 4. Extracurricular (0: No, 1: Yes) (Assumption: Little to no impact on risk)
extracurricular = np.random.choice([0, 1], num_students, p=[0.6, 0.4])

# 5. Previous Grade (Higher grade -> Lower risk)
previous_grade = np.random.uniform(50, 95, num_students).round(1)

# Generate Target Variable: Dropout_Risk (1 or 0)
# A simple, weighted linear combination to determine risk
# High Risk = More Absences + Low Study Hours + Low Grade + Low Parental Support
risk_score = (absences * 0.3) - (study_hours * 0.15) - (previous_grade * 0.05) - (parental_support * 0.1) + 5

# Assign Dropout_Risk: if risk_score > threshold (e.g., 2.5), assign 1 (Dropout)
dropout_risk = (risk_score > 2.5).astype(int)

# Create the DataFrame
data = pd.DataFrame({
    'Study_Hours_Wk': study_hours,
    'Absences_Total': absences,
    'Parental_Support': parental_support,
    'Extracurricular': extracurricular,
    'Previous_Grade': previous_grade,
    'Dropout_Risk': dropout_risk
})

# Save to CSV
data.to_csv('student_data.csv', index=False)
print("CSV file 'student_data.csv' created successfully.")