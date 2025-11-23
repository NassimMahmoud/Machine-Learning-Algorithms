import numpy as np
from collections import defaultdict

class NaiveBayes:
    
    def __init__(self):
        self.priors = {}       # Prior probabilities for each class
        self.likelihoods = {}  # Likelihoods for each feature given each class
        self.classes = None    # Unique classes in the dataset

    def fit(self, X, y):
        """
        Train the Naive Bayes model.
        - X: Feature matrix (2D list or numpy array).
        - y: Target labels (1D list or numpy array).
        """
        n_samples, n_features = X.shape
        self.classes = np.unique(y)

        # Step 1: Calculate prior probabilities
        for c in self.classes:
            self.priors[c] = np.sum(y == c) / n_samples

        # Step 2: Calculate likelihoods
        for c in self.classes:
            X_c = X[y == c]  # Filter data for the current class
            self.likelihoods[c] = defaultdict(list)

            for feature_idx in range(n_features):
                feature_values = X_c[:, feature_idx]
                mean = np.mean(feature_values)  # Mean of the feature
                std = np.std(feature_values)  # Standard deviation of the feature
                self.likelihoods[c][feature_idx] = (mean, std)
                
                
    def _calculate_probability(self, x, mean, std):
        """
        Calculate the probability of a feature value using the Gaussian distribution.
        - x: Feature value.
        - mean: Mean of the feature.
        - std: Standard deviation of the feature.
        """
        exponent = np.exp(-((x - mean) ** 2) / (2 * std**2))
        return (1 / (np.sqrt(2 * np.pi) * std)) * exponent

    def predict(self, X):
        """
        Predict the class for each sample in X.
        - X: Feature matrix (2D list or numpy array).
        Returns: Predicted labels (1D list).
        """
        predictions = []
        for sample in X:
            posteriors = []

            # Step 3: Calculate posterior probabilities for each class
            for c in self.classes:
                posterior = self.priors[c]  # Start with the prior probability
                for feature_idx, feature_value in enumerate(sample):
                    mean, std = self.likelihoods[c][feature_idx]
                    likelihood = self._calculate_probability(feature_value, mean, std)
                    posterior *= likelihood  # Multiply by the likelihood
                posteriors.append(posterior)

            # Step 4: Predict the class with the highest posterior probability
            
            predicted_class = self.classes[np.argmax(posteriors)]
            
            predictions.append(predicted_class)

        return predictions


# Example Usage
if __name__ == "__main__":
    # Sample dataset (features and labels)
    X = np.array([
        [5.1, 2.5],
        [4.9, 1.0],
        [6.0, 3.0],
        [2.2, 2.8],
        [5.5, 4.2],
        [3.3, 2.3],
        [4.8, 3.4],
        [5.0, 3.5],
        [4.7, 5.1],
        [5.4, 3.4],
        [9.1, 8.5],
        [4.9, 3.0],
        [6.0, 8.0],
        [6.2, 2.8],
        [5.5, 4.2],
        [6.3, 2.3],
        [4.8, 3.4],
        [5.0, 2.5],
        [6.7, 3.1],
        [2.4, 2.4],
        [5.1, 3.5],
        [4.9, 3.0],
        [6.0, 2.0],
        [2.2, 2.8],
        [1.5, 4.2],
        [6.3, 2.3],
        [4.8, 3.4],
        [5.0, 1.5],
        [3.7, 3.1],
        [1.4, 4.4]
    ])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0])
    
    
    # Binary classes (0 or 1)

    # Initialize and train the model
    model = NaiveBayes()
    model.fit(X, y)

    # Make predictions
    test_samples = np.array([
        [5.9, 2.8],
        [4.9, 1.0],
        [6.0, 3.0],
        [2.2, 2.8],
        [5.5, 4.2],
        [3.3, 2.3],
        [4.8, 3.4],
        [5.0, 3.5],
        
    ])
    
    predictions = model.predict(test_samples)
    y_test=[0, 0, 1, 1, 0, 1, 0, 0]
    print("Predictions:", predictions)
    # Evaluate the model
    def accuracy(y_true, y_pred):
     correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
     return correct / len(y_true)

    acc = accuracy(y_test, predictions)
    print("Accuracy:", acc)
    