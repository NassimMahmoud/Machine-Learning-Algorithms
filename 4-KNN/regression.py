import numpy as np

# K-Nearest Neighbors (KNN) Regression Implementation

class KNNRegressor:
    def __init__(self, k=3):
        self.k = k          # Number of neighbors
        self.X_train = None # Training features
        self.y_train = None # Training targets

    def fit(self, X, y):
        # Store training data
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X):
        X = np.array(X)
        predictions = []
        for x in X:
            # Compute Euclidean distances between x and all training points
            distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
            
            # Get indices of the k smallest distances
            k_indices = np.argsort(distances)[:self.k]
            
            # Extract target values of the k nearest neighbors
            k_targets = self.y_train[k_indices]
            
            # Predict the mean of the neighbors' targets
            predictions.append(np.mean(k_targets))
        return np.array(predictions)
    
# Training data (1 feature)
X_train = np.array([[1.5], [2.7], [3.9], [2], [5]])
y_train = np.array([10, 20, 30, 40, 50])

# Test data
X_test = np.array([[2.5], [3.5]])

# Initialize and fit the model
knn = KNNRegressor(k=2)
knn.fit(X_train, y_train)

# Predict
predictions = knn.predict(X_test)
print("Predictions:", predictions)  