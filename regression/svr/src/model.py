from sklearn.svm import SVR


def create_model():
    """Create and return an SVR model using an RBF kernel."""

    regressor = SVR(kernel='rbf')

    return regressor