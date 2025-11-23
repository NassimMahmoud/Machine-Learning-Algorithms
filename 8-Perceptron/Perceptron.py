import random

# Perceptron Class
class Perceptron:
    def __init__(self, learning_rate=0.01, num_iterations=1000):
        """
        Initialize the Perceptron model.
        - learning_rate: Controls the step size during weight updates.
        - num_iterations: Number of iterations for training.
        """
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None  # Model weights (coefficients for features)
        self.bias = None  # Bias term (intercept)

    def activation(self, z):
        """
        Activation function (step function).
        - z: Linear combination of weights and inputs.
        Returns: 1 if z >= 0, else 0.
        """
        return 1 if z >= 0 else 0

    def fit(self, X, y):
        """
        Train the Perceptron model.
        - X: List of feature vectors (each feature vector is a list of feature values).
        - y: List of true labels (0 or 1).
        """
        num_samples = len(X)  # Number of data points
        num_features = len(X[0])  # Number of features

        # Initialize weights and bias to small random values
        self.weights = [random.random()  for _ in range(num_features)]
        self.bias = random.random() 

        # Training loop
        for iteration in range(self.num_iterations):
            for i in range(num_samples):
                # Step 1: Compute the linear combination of weights and inputs
                linear_output = (
                    sum(self.weights[j] * X[i][j] for j in range(num_features)) + self.bias
                )

                # Step 2: Apply the activation function to get the prediction
                prediction = self.activation(linear_output)

                # Step 3: Update weights and bias if the prediction is incorrect
                if prediction != y[i]:
                    error = y[i] - prediction  # Error term
                    for j in range(num_features):
                        self.weights[j] += self.learning_rate * error * X[i][j]
                    self.bias += self.learning_rate * error

            # Optional: Print progress every 100 iterations
            if iteration % 100 == 0:
                accuracy = self.compute_accuracy(X, y)
                print(f"Iteration {iteration}, Accuracy: {accuracy * 100:.2f}%")

    def compute_accuracy(self, X, y):
        """
        Compute the accuracy of the model on the given data.
        - X: List of feature vectors.
        - y: List of true labels.
        Returns: Accuracy as a float between 0 and 1.
        """
        correct = 0
        for i in range(len(X)):
            linear_output = (
                sum(self.weights[j] * X[i][j] for j in range(len(X[i]))) + self.bias
            )
            prediction = self.activation(linear_output)
            if prediction == y[i]:
                correct += 1
        return correct / len(X)

    def predict(self, X):
        """
        Predict binary labels (0 or 1) for new data points.
        - X: List of feature vectors.
        Returns: List of predicted labels.
        """
        predictions = []
        for i in range(len(X)):
            linear_output = (
                sum(self.weights[j] * X[i][j] for j in range(len(X[i]))) + self.bias
            )
            prediction = self.activation(linear_output)
            predictions.append(prediction)
        return predictions


# Example Usage
if __name__ == "__main__":
    # Sample dataset (features and labels)
    X = [
        [2.7810836, 2.550537003],
        [1.465489372, 3.362125076],
        [3.396561688, 4.400293529],
        [2.38807019, 1.850220317],
        [3.06407232, 5.005305973],
        [3.627531214, 2.759262235],
        [2.332441248, 6.088626775],
        [1.465489372, 2.362125076],
        [3.396561688, 1.400293529],
        [1.38807019, 1.850220317],
        [3.06407232, 3.005305973],
        [2.627531214, 2.759262235],
        [5.332441248, 3.088626775],
        [4.465489372, 2.362125076],
        [3.396561688, 4.400293529],
        [2.38807019, 5.850220317],
        [3.06407232, 1.005305973],
        [1.627531214, 2.759262235],
        [5.332441248, 2.088626775],
        [1.922596716, 4.77106367],
        [2.675418651, -5.242068655],
        [4.673756466, 2.508563011],
    ]
    y = [0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1]

    # Initialize and train the model
    model = Perceptron(learning_rate=0.01, num_iterations=10)
    model.fit(X, y)

    # Make predictions
    predictions = model.predict(X)
    print("Predictions:", predictions)

    # Evaluate accuracy
    accuracy = model.compute_accuracy(X, y)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    
    
    
    

    

