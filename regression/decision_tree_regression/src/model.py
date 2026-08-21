from sklearn.tree import DecisionTreeRegressor

# Create and return Random Forest model
def create_model():

    tree = DecisionTreeRegressor(random_state = 0)

    return tree