from pathlib import Path
from data import load_data
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "Models"
IMAGES_DIR = BASE_DIR / "Images"

# File paths
DATA_PATH = DATA_DIR / "Position_Salaries.csv"
MODEL_PATH = MODELS_DIR / "polynomial_regression_model.pkl"
POLY_PATH = MODELS_DIR / "polynomial_features.pkl"
IMAGE_PATH = IMAGES_DIR / "polynomial_regression_model.png"

# Load model and polynomial transformer
polynomial = joblib.load(MODEL_PATH)
poly = joblib.load(POLY_PATH)

# Load original data
X, y = load_data(DATA_PATH)

# Predict a new result
input_value = [[5]]
input_value_poly = poly.transform(input_value)
prediction = polynomial.predict(input_value_poly)
print(f"Predicted salary: {prediction[0]}")

# Create smooth prediction curve
X_grid = np.arange(X.min(), X.max(), 0.1).reshape(-1, 1)
X_grid_poly = poly.transform(X_grid)
y_grid = polynomial.predict(X_grid_poly)

# Plot
plt.scatter(X, y, color="red")
plt.plot(X_grid, y_grid, color="blue")
plt.title("Polynomial Regression")
plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.savefig(IMAGE_PATH, dpi=300, bbox_inches="tight")
plt.show()

print("Plot saved to Images folder")