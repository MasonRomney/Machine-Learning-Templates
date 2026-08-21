from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "Models"
IMAGES_DIR = BASE_DIR / "Images"

# File paths
DATA_PATH = DATA_DIR / "Position_Salaries.csv"
MODEL_PATH = MODELS_DIR / "svr_model.pkl"
X_SCALER_PATH = MODELS_DIR / "x_scaler.pkl"
Y_SCALER_PATH = MODELS_DIR / "y_scaler.pkl"
IMAGE_PATH = IMAGES_DIR / "svr_regression.png"

# Load model and scalers
regressor = joblib.load(MODEL_PATH)
X_scaler = joblib.load(X_SCALER_PATH)
y_scaler = joblib.load(Y_SCALER_PATH)

# Load original data
dataset = pd.read_csv(DATA_PATH)

X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values

# Predict a new result
input_value = [[5]]
scaled_input = X_scaler.transform(input_value)
scaled_prediction = regressor.predict(scaled_input).reshape(-1, 1)
original_prediction = y_scaler.inverse_transform(scaled_prediction)
print(f"Predicted salary: {original_prediction[0][0]:,.2f}")

# Create smooth prediction curve
X_grid = np.arange(X.min(), X.max(), 0.1).reshape(-1, 1)
scaled_X_grid = X_scaler.transform(X_grid)
scaled_y_pred_grid = regressor.predict(scaled_X_grid).reshape(-1, 1)
y_pred_grid = y_scaler.inverse_transform(scaled_y_pred_grid)

# Plot
plt.scatter(X, y, color="red")
plt.plot(X_grid, y_pred_grid, color="blue")
plt.title("SVR Regression")
plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.savefig(IMAGE_PATH, dpi=300, bbox_inches="tight")
plt.show()

print("Plot saved to Images folder")