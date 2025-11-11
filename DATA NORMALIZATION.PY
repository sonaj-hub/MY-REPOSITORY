# Experiment: Data Normalization in ML
# Author: Sonali Jadhav
# Date: November 2025

# Step 1: Import Libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Step 2: Load Sample Dataset
# You can replace this with your own CSV file
from sklearn.datasets import load_iris
iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)
print("Original Data (first 5 rows):")
print(df.head())

# Step 3: Min-Max Normalization (0 to 1)
min_max_scaler = MinMaxScaler()
df_minmax = pd.DataFrame(min_max_scaler.fit_transform(df), columns=df.columns)

print("\nData after Min-Max Normalization:")
print(df_minmax.head())

# Step 4: Z-score Normalization (Standardization)
standard_scaler = StandardScaler()
df_standard = pd.DataFrame(standard_scaler.fit_transform(df), columns=df.columns)

print("\nData after Z-Score Normalization:")
print(df_standard.head())

# Step 5: Compare Statistics
print("\n--- Statistical Comparison ---")
print("Original Data Mean:\n", df.mean())
print("Min-Max Scaled Data Mean:\n", df_minmax.mean())
print("Standardized Data Mean:\n", df_standard.mean())

# Step 6: Save the Normalized Data
df_minmax.to_csv("normalized_minmax.csv", index=False)
df_standard.to_csv("normalized_standard.csv", index=False)

print("\n✅ Normalization completed successfully!")
