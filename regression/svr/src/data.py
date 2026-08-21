import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset and separate features and target
def load_data(file_path):
    
    dataset = pd.read_csv(file_path)

    X = dataset.iloc[:, 1:-1].values
    y = dataset.iloc[:, -1].values

    return X, y


# Scale the features and target variables
def scale_data(X, y):

    X_scaler = StandardScaler()
    y_scaler = StandardScaler()

    scaled_X = X_scaler.fit_transform(X)
    scaled_y = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()

    return scaled_X, scaled_y, X_scaler, y_scaler