# Experiment 2 - Simple Linear Regression using Python

# Step 1: Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Create a simple dataset
# Example: Predicting Salary based on Years of Experience
data = {
    'YearsExperience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [35000, 40000, 45000, 50000, 60000, 65000, 70000, 75000, 80000, 85000]
}
df = pd.DataFrame(data)
print("=== Original Dataset ===")
print(df)

# Step 3: Split dataset into input (X) and output (Y)
X = df[['YearsExperience']]   # Independent variable
Y = df['Salary']              # Dependent variable

# Step 4: Split into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Step 5: Create and train the model
model = LinearRegression()
model.fit(X_train, Y_train)

# Step 6: Predict salary for test data
Y_pred = model.predict(X_test)

# Step 7: Display coefficients
print("\nIntercept (a):", model.intercept_)
print("Coefficient (b):", model.coef_[0])

# Step 8: Evaluate model
mse = mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)
print("\nMean Squared Error:", mse)
print("R² Score:", r2)

# Step 9: Visualize the regression line
plt.scatter(X, Y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Simple Linear Regression')
plt.legend()
plt.show()