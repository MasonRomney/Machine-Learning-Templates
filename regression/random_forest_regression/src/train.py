import joblib
from pathlib import Path
from data import load_data
from model import create_model

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "Models"

# File paths
DATA_PATH = DATA_DIR / "Position_Salaries.csv"
MODEL_PATH = MODELS_DIR / "random_forest_model.pkl"

# Load data
X, y = load_data(DATA_PATH)

# Create and train model
forest = create_model()
forest.fit(X, y)

# Save model and scalers
joblib.dump(forest, MODEL_PATH)

print("Model training complete.")
print(f"Model saved to Models Folder")