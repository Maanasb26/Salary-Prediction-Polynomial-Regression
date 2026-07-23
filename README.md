# Salary Prediction using Polynomial Regression

## Objective

Develop a Polynomial Regression model to predict employee salaries based on their position level.

---

## Dataset

Position Salaries Dataset

https://www.kaggle.com/datasets/akram24/position-salaries

---

## Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

---

## Methodology

1. Load the dataset.
2. Perform data understanding.
3. Check missing values.
4. Select input feature and target variable.
5. Split the dataset into training and testing sets.
6. Transform the input using Polynomial Features (Degree = 3).
7. Train a Polynomial Regression model.
8. Predict salaries.
9. Evaluate using MAE, MSE and R² Score.
10. Visualize the Polynomial Regression Curve.
11. Save the trained model.

---

## Results

The Polynomial Regression model successfully captures the nonlinear relationship between Position Level and Salary.

Evaluation Metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

The model provides a better fit than a simple Linear Regression model.

---

## Conclusion

Polynomial Regression effectively models nonlinear salary growth across different job levels. Compared to Linear Regression, it can fit curved relationships by introducing polynomial features. This makes it more suitable for salary prediction where salary does not increase linearly with position level.

---

## Author

Maanas Brahme