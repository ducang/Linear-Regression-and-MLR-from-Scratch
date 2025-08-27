import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split 
def run():
    points = np.genfromtxt('Student_Performance.csv', delimiter=',',dtype=None, encoding=None)[1:]
    points[:,2] = np.where(points[:,2] == 'No', 0, 1)
    y = points[:,5].astype(float) # Performance Index - Target variable
    x = points[:,0:5].astype(float) # Other features

    # Splitting the dataset into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    x = x_train
    y = y_train
    # Standardizing the features
    x_mean = np.mean(x, axis=0)
    x_std = np.std(x, axis=0)
    x = (x - x_mean) / x_std    
    x_test = (x_test - x_mean) / x_std
    # Hyperparameters
    n = x.shape[0]
    m = np.zeros(x.shape[1])
    b = 0
    lr = 0.001
    iterations = 10000
    error = []
    print("Starting gradient descent at m = {0}, b = {1}, error = {2}".format(m, b, error))
    # Gradient Descent
    for i in range(iterations):
        y_pred = np.dot(x, m) + b
        D_m = (-2/n) * np.dot(x.T, (y - y_pred))
        D_b = (-2/n) * np.sum(y - y_pred)
        m = m - lr * D_m
        b = b - lr * D_b
        error.append(np.mean(((y - y_pred) ** 2)))
    # error = np.mean(error)
    print(f"After {iterations} iterations m = {m}, b = {b}, MSE = {error[-1]:.6f}")
    # Testing the model
    y_test_pred = np.dot(x_test, m) + b
    accuracy = (1 - np.mean(np.abs((y_test - y_test_pred) / y_test))) * 100
    total_mse = np.mean((y_test - y_test_pred) ** 2)
    print(f"Mean Squared Error on test set: {total_mse:.6f}")
    print(f"Model accuracy on test set: {accuracy:.2f}%")
    r_2 = 1 - (np.sum((y_test - y_test_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2))
    print(f"R^2 Score on test set: {r_2:.4f}")
    # Plotting the error
    plt.plot(range(iterations), error)
    plt.xlabel('Iterations')
    plt.ylabel('Mean Squared Error')
    plt.title('Error vs Iterations')
    plt.show()
if __name__ == '__main__':
    run()