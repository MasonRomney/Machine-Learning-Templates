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
MODEL_PATH = MODELS_DIR / "polynomial_regression_model.pkl"
POLY_PATH = MODELS_DIR / "polynomial_features.pkl"

# Load data
X, y = load_data(DATA_PATH)

# Create model
poly, polynomial = create_model()

# Transform features
X_poly = poly.fit_transform(X)

# Train model
polynomial.fit(X_poly, y)

# Save model and polynomial transformer
joblib.dump(polynomial, MODEL_PATH)
joblib.dump(poly, POLY_PATH)

print("Model training complete.")
print("Model and polynomial transformer saved to Models folder.")