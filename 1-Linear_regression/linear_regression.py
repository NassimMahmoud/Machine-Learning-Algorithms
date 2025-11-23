import numpy as np
import matplotlib.pyplot as plt

class LinearRegression:
    
    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []
        
   
    def fit(self, X, y):
        
        n_samples, n_features = X.shape
        
        # initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            # prediction
            y_pred = np.dot(X, self.weights) + self.bias

            # compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # compute and store loss
            loss = np.mean((y_pred - y) ** 2)
            self.loss_history.append(loss)

    def predict(self, X):
        
        return np.dot(X, self.weights) + self.bias    
    def get_params(self):
        return self.weights, self.bias
    
    def get_loss_history(self):
        return self.loss_history
    
    def plot_loss(self):
        plt.figure(figsize=(7, 4))
        plt.plot(self.loss_history)
        plt.xlabel("Iteration")
        plt.ylabel("MSE Loss")
        plt.title("Loss Curve")
        plt.grid(True)
        plt.show()
    
    
# example dataset
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([3, 5, 7, 9, 11,13,15,17,19,21])  # true relation: y = 2x + 1

model = LinearRegression(lr=0.01, n_iters=10)
model.fit(X, y)

print("Weights:", model.weights)
print("Bias:", model.bias)

print("Loss history:", model.get_loss_history())


X_test = np.array([[11], [12], [13]])
Y_test = np.array([23, 25, 27])

# predictions
preds = model.predict(X_test)
print("Predictions:", preds)

test_loss = np.mean((preds - Y_test) ** 2)
print("Test MSE Loss:", test_loss)
model.plot_loss()

