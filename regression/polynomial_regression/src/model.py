from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

def create_model():
    poly = PolynomialFeatures(degree=4)
    polynomial = LinearRegression()

    return poly, polynomial