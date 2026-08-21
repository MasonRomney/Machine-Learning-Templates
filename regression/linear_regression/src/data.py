import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Load dataset and separate features and target
def load_data(file_path):
    
    dataset = pd.read_csv(file_path)

    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values

    return X, y

