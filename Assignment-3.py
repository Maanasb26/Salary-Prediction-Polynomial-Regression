# ============================================================
# AI-ML Assignment 3
# Salary Prediction using Polynomial Regression
# ============================================================

# -----------------------------
# Import Libraries
# -----------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# Load Dataset
# ============================================================

print("=" * 70)
print("SALARY PREDICTION USING POLYNOMIAL REGRESSION")
print("=" * 70)

print("\nLoading Dataset...\n")

df = pd.read_csv("Position_Salaries.csv")

# ============================================================
# Display First Five Records
# ============================================================

print("=" * 70)
print("FIRST FIVE RECORDS")
print("=" * 70)

print(df.head())

# ============================================================
# Dataset Information
# ============================================================

print("\n" + "=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

# ============================================================
# Summary Statistics
# ============================================================

print("\n" + "=" * 70)
print("SUMMARY STATISTICS")
print("=" * 70)

print(df.describe())

# ============================================================
# Input Feature
# ============================================================

print("\n" + "=" * 70)
print("INPUT FEATURE")
print("=" * 70)

print("Level")

# ============================================================
# Target Variable
# ============================================================

print("\n" + "=" * 70)
print("TARGET VARIABLE")
print("=" * 70)

print("Salary")

# ============================================================
# Missing Values
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES")
print("=" * 70)

print(df.isnull().sum())

# ============================================================
# Feature Selection
# ============================================================

X = df[["Level"]]

y = df["Salary"]

# ============================================================
# Train-Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n" + "=" * 70)
print("TRAIN TEST SPLIT")
print("=" * 70)

print("Training Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ============================================================
# Polynomial Feature Transformation
# ============================================================

print("\n" + "=" * 70)
print("POLYNOMIAL FEATURE TRANSFORMATION")
print("=" * 70)

poly = PolynomialFeatures(degree=3)

X_train_poly = poly.fit_transform(X_train)

X_test_poly = poly.transform(X_test)

print("Polynomial Features Created Successfully!")

# ============================================================
# Model Training
# ============================================================

print("\n" + "=" * 70)
print("TRAINING POLYNOMIAL REGRESSION MODEL")
print("=" * 70)

model = LinearRegression()

model.fit(X_train_poly, y_train)

print("Model Training Completed Successfully!")

# ============================================================
# Prediction
# ============================================================

y_pred = model.predict(X_test_poly)

# ============================================================
# Model Evaluation
# ============================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(f"Mean Absolute Error (MAE) : {mae:.2f}")
print(f"Mean Squared Error (MSE)  : {mse:.2f}")
print(f"R² Score                  : {r2:.4f}")

# ============================================================
# Scatter Plot of Original Data
# ============================================================

plt.figure(figsize=(8,6))

plt.scatter(
    X,
    y,
    color="blue",
    label="Original Data"
)

plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.title("Original Salary Dataset")
plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig("original_data_scatter.png", dpi=300)

plt.show()

# ============================================================
# Polynomial Regression Curve
# ============================================================

X_grid = np.arange(
    X.min().values[0],
    X.max().values[0],
    0.1
)

X_grid = X_grid.reshape(-1,1)

X_grid_poly = poly.transform(X_grid)

y_grid = model.predict(X_grid_poly)

plt.figure(figsize=(8,6))

plt.scatter(
    X,
    y,
    color="blue",
    label="Actual Data"
)

plt.plot(
    X_grid,
    y_grid,
    color="red",
    linewidth=3,
    label="Polynomial Regression Curve"
)

plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.title("Polynomial Regression (Degree = 3)")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("polynomial_regression_curve.png", dpi=300)

plt.show()

# ============================================================
# Sample Predictions
# ============================================================

print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

results = pd.DataFrame({
    "Actual Salary": y_test.values,
    "Predicted Salary": np.round(y_pred,2)
})

print(results)

# ============================================================
# Model Coefficients
# ============================================================

print("\n" + "=" * 70)
print("MODEL COEFFICIENTS")
print("=" * 70)

print("Intercept :")
print(model.intercept_)

print("\nCoefficients :")
print(model.coef_)

# ============================================================
# Save Model
# ============================================================

joblib.dump(model, "salary_model.pkl")

print("\nModel saved successfully as salary_model.pkl")

# ============================================================
# Observations
# ============================================================

print("\n" + "=" * 70)
print("OBSERVATIONS")
print("=" * 70)

print(f"1. The Polynomial Regression model achieved an R² Score of {r2:.4f}, indicating how well the model fits the salary data.")

print("2. The polynomial curve captures the nonlinear relationship between Position Level and Salary much better than a simple linear model.")

print("3. Salary increases rapidly at higher position levels, and Polynomial Regression models this trend effectively.")

# ============================================================
# Conclusion
# ============================================================

print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)

print(f"""
The Polynomial Regression model was developed to predict
employee salaries based on their position level.

Model Performance:

• Mean Absolute Error (MAE): {mae:.2f}
• Mean Squared Error (MSE): {mse:.2f}
• R² Score: {r2:.4f}

Unlike Linear Regression, Polynomial Regression can model
nonlinear relationships between variables by introducing
higher-degree features.

For this salary dataset, Polynomial Regression provides a
better fit because salary growth is not linear across job
levels. The regression curve closely follows the actual data,
making it more suitable for predicting salaries at different
position levels.

One major advantage of Polynomial Regression is its ability
to capture curved trends while still remaining relatively
simple to implement and interpret.
""")

print("=" * 70)
print("ASSIGNMENT COMPLETED SUCCESSFULLY")
print("=" * 70)