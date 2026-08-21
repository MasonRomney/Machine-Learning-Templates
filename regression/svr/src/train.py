from pathlib import Path
import joblib

from data import load_data, scale_data
from model import create_model

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "Models"

# File paths
DATA_PATH = DATA_DIR / "Position_Salaries.csv"

MODEL_PATH = MODELS_DIR / "svr_model.pkl"
X_SCALER_PATH = MODELS_DIR / "x_scaler.pkl"
Y_SCALER_PATH = MODELS_DIR / "y_scaler.pkl"

# Load data
X, y = load_data(DATA_PATH)

# Scale data
scaled_X, scaled_y, X_scaler, y_scaler = scale_data(X, y)

# Create and train model
regressor = create_model()
regressor.fit(scaled_X, scaled_y)

# Save model and scalers
joblib.dump(regressor, MODEL_PATH)
joblib.dump(X_scaler, X_SCALER_PATH)
joblib.dump(y_scaler, Y_SCALER_PATH)


print("Model training complete.")
print(f"Model saved to Models Folder")