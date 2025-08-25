import numpy as np
import matplotlib.pyplot as plt
def run():
    points = np.genfromtxt('data.csv', delimiter=',')
    x = points[:, 0]
    y = points[:, 1]

    # Hyoerparameters
    n = len(x)
    m = 0
    b = 0
    lr = 0.0001
    iterations = 1000
    error = 0
    print("Starting gradient descent at b = {0}, m = {1}, error = {2}".format(b, m, error))

    # Gradient Descent
    for i in range(iterations):
        y_pred = m * x + b
        D_m = (-2/n) * sum(x * (y - y_pred))
        D_b = (-2/n) * sum(y - y_pred)
        m = m - lr * D_m
        b = b - lr * D_b
        error = (1/n) * sum((y - y_pred) ** 2)
    print("After {0} iterations b = {1}, m = {2}, error = {3}".format(iterations, b, m, error))

    plt.scatter(x, y)
    y_pred = m * x + b
    plt.plot(x, y_pred, color='red', label='Regression Line: y={0}x+{1}'.format(m, b))
    plt.legend()
    plt.xlabel('Income')
    plt.ylabel('Happiness')
    plt.show()


if __name__ == '__main__':
    run()