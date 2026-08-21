import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from data import load_data

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "Models"
IMAGES_DIR = BASE_DIR / "Images"

# File paths
DATA_PATH = DATA_DIR / "Salary_Data.csv"
MODEL_PATH = MODELS_DIR / "linear_model.pkl"
IMAGE_PATH = IMAGES_DIR / "linear_model.png"

# Load model 
linear = joblib.load(MODEL_PATH)

# Load original data
X, y = load_data(DATA_PATH)

# Predict a new result
input_value = [[5]]
prediction = linear.predict(input_value)
print(f"Predicted salary: {prediction}")

# Create smooth prediction curve
X_grid = np.arange(X.min(), X.max(), 0.1).reshape(-1, 1)
y_grid = linear.predict(X_grid).reshape(-1, 1)

# Plot
plt.scatter(X, y, color="red")
plt.plot(X_grid, y_grid, color="blue")
plt.title("Salary vs. Years of Experience")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.savefig(IMAGE_PATH, dpi=300, bbox_inches="tight")
plt.show()

print("Plot saved to Images folder")