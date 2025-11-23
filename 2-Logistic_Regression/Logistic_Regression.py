import numpy as np
import matplotlib.pyplot as plt


# Logistic Regression Class
class LogisticRegression:
    def __init__(self, learning_rate=0.01, num_iterations=100):
        """
        Initialize the Logistic Regression model.
        - learning_rate: Controls the step size during gradient descent.
        - num_iterations: Number of iterations for gradient descent.
        """
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None  # Model weights (coefficients for features)
        self.bias = None     # Bias term (intercept)
        self.loss_history = []

        
    def sigmoid(self,z):
        """
        The sigmoid function maps any real-valued number into the range [0, 1].
        It is used to convert the linear model's output into a probability.
        """
        return 1 / (1 + np.exp(-z))


    def fit(self, X, y):
        """
        Train the Logistic Regression model using gradient descent.
        - X: List of feature vectors (each feature vector is a list of feature values).
        - y: List of true labels (0 or 1).
        """
        num_samples , num_features = X.shape

        # Initialize weights and bias to small random values
        self.weights = np.zeros(num_features)
        self.bias = 0

        # Train the model using gradient descent
        for _ in range(self.num_iterations):
            
            # Step 3: Compute gradients for weights and bias
            dw = [0] * num_features  # Gradient for weights
            db = 0  # Gradient for bias
            
            
            # prediction
            y_pred = np.dot(X, self.weights) + self.bias
            
            #apply sigmoid to get probabilities
            y_pred = np.array([self.sigmoid(z) for z in y_pred])
            
            print(y_pred.shape)
            
        
            error = y_pred - y
            
            # Compute gradients
            dw = (1 / num_samples) * np.dot(X.T, (error))
            db = (1 / num_samples) * np.sum(error)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            
            #compute loss
            sample_losses = -(y * np.log(y_pred) +(1 - y) * np.log(1 - y_pred))
            loss = np.mean(sample_losses)
            self.loss_history.append(loss)
    
    def plot_loss(self):
        plt.figure(figsize=(7, 4))
        plt.plot(self.loss_history)
        plt.xlabel("Iteration")
        plt.ylabel("BCE Loss")
        plt.title("Loss Curve")
        plt.grid(True)
        plt.show()
    
    def get_loss_history(self):
        return self.loss_history
    
    
    
    def predict(self, X):
        """
        Predict binary labels (0 or 1) for new data points.
        - X: List of feature vectors.
        Returns: List of predicted labels.
        """
        y_predict = self.sigmoid(np.dot(X, self.weights) + self.bias)
        y_predict_labels = y_predict > 0.5

        return y_predict_labels


# Example Usage
if __name__ == "__main__":
    # Sample dataset (features and labels)
    X =np.array([
        [0.5, 1.5],
        [1.0, 1.0],
        [1.5, 0.5],
        [3.0, 3.5],
        [2.0, 2.0],
        [3.5, 1.0],
        [2.5, 0.5],
        [5.0, 4.5],
        [4.0, 4.0],
        [5.5, 3.0],
        [6.0, 2.5],
        [7.0, 3.5],
        [8.0, 4.0],
        [9.0, 3.0],
        [7.5, 2.0],
        [8.5, 1.5],
        [9.5, 2.5],
        [10.0, 3.0],
        [11.0, 4.0],
        [12.0, 5.0]
        
    ])
    y =np.array([0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1])

    # Initialize and train the model
    model = LogisticRegression(learning_rate=0.01, num_iterations=1000)
    model.fit(X, y)

    # Make predictions
    predictions = model.predict(X)
    print("Predictions:", predictions)
    
    print("Weights:", model.weights)
    print("Bias:", model.bias)

    print("Loss history:", model.get_loss_history())


    # Evaluate accuracy
    correct = sum(1 for true, pred in zip(y, predictions) if true == pred)
    accuracy = correct / len(y)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    
    model.plot_loss()

 
