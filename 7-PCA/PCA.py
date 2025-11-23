import numpy as np


#dimentionality reduction using Principal Component Analysis (PCA)

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.std = None

    def fit(self, X):
        # Step 1: Standardize the data (mean=0, std=1)
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        X_standardized = (X - self.mean) / self.std

        # Step 2: Compute the covariance matrix
        covariance_matrix = np.cov(X_standardized, rowvar=False)

        # Step 3: Perform eigenvalue decomposition on the covariance matrix
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        # Step 4: Sort eigenvectors by eigenvalues in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]
        sorted_eigenvectors = eigenvectors[:, sorted_indices]

        # Step 5: Select the top n_components eigenvectors
        self.components = sorted_eigenvectors[:, :self.n_components]

    def transform(self, X):
        # Step 6: Standardize the data and project onto the selected components
        X_standardized = (X - self.mean) / self.std
        return np.dot(X_standardized, self.components)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)



# Test the PCA implementation
if __name__ == "__main__":
    # Create a simple synthetic dataset with 3 features
    np.random.seed(42)
    X = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9],
                  [10, 11, 12]])

    print("Original dataset:\n", X)

    # Apply PCA to reduce the dataset to 2 components
    
    Pca = PCA(n_components=2)
    X_transformed = Pca.fit_transform(X)

    print("\nTransformed dataset (2 components):\n", X_transformed)
    
    