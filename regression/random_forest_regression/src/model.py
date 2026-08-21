from sklearn.ensemble import RandomForestRegressor

# Create and return Random Forest model
def create_model():

    forest = RandomForestRegressor(n_estimators = 10, random_state = 0)

    return forest