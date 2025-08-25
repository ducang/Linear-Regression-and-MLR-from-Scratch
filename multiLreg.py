import numpy as np
import matplotlib.pyplot as plt

def run():
    points = np.genfromtxt('Student_Performance.csv', delimiter=',',dtype=None, encoding=None)[1:]
    points[:,2] = np.where(points[:,2] == 'No', 0, 1)
    y = points[:,5].astype(float) # Performance Index - Target variable
    x = points[:,0:5].astype(float) # Other features

    # Standardizing the features
    x = (x - np.mean(x, axis=0)) / np.std(x, axis=0)
    # x = np.c_[np.ones(x.shape[0]), x]  # Adding a column of ones for the intercept term
    
    # Hyperparameters
    n = x.shape[0]
    m = np.zeros(x.shape[1])
    b = 0
    lr = 0.0001
    iterations = 100000
    error = []
    print("Starting gradient descent at m = {0}, b = {1}, error = {2}".format(m, b, error))
    # Gradient Descent
    for i in range(iterations):
        y_pred = np.dot(x, m) + b
        D_m = (-2/n) * np.dot(x.T, (y - y_pred))
        D_b = (-2/n) * np.sum(y - y_pred)
        m = m - lr * D_m
        b = b - lr * D_b
        error.append((1/n) * np.sum((y - y_pred) ** 2))
    # error = np.mean(error)
    print(f"After {iterations} iterations m = {m}, b = {b}, MSE = {error[-1]:.6f}")

    # Plotting the error
    plt.plot(range(iterations), error)
    plt.xlabel('Iterations')
    plt.ylabel('Mean Squared Error')
    plt.title('Error vs Iterations')
    plt.show()
if __name__ == '__main__':
    run()