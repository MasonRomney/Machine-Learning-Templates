import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset and separate features and target
def load_data(file_path):
    
    dataset = pd.read_csv(file_path)

    X = dataset.iloc[:, 1:-1].values
    y = dataset.iloc[:, -1].values

    return X, y
