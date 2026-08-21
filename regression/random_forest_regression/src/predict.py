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
MODEL_PATH = MODELS_DIR / "random_forest_model.pkl"
IMAGE_PATH = IMAGES_DIR / "random_forest_regression.png"

# Load model and scalers
forest = joblib.load(MODEL_PATH)

# Load original data
dataset = pd.read_csv(DATA_PATH)

X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values

# Predict a new result
input_value = [[5]]
prediction = forest.predict(input_value)
print(f"Predicted salary: {prediction}")

# Create smooth prediction curve
X_grid = np.arange(X.min(), X.max(), 0.1).reshape(-1, 1)
y_grid = forest.predict(X_grid).reshape(-1, 1)

# Plot
plt.scatter(X, y, color="red")
plt.plot(X_grid, y_grid, color="blue")
plt.title("Random Forest Regression")
plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.savefig(IMAGE_PATH, dpi=300, bbox_inches="tight")
plt.show()

print("Plot saved to Images folder")