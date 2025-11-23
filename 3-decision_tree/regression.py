import numpy as np 
from collections import Counter


class DecisionTree():
    
    def __init__(self,depth=3,min_split=1):
        
        self.max_depth=depth
        self.min_split=min_split
        self.root=None
        
        
    def fit(self, X, y):
        self.tree = self._build_tree(X, y)

    def predict(self, X):
        
        return np.array([self._predict(inputs) for inputs in X])
        
   
    def _build_tree(self,X,y,depth=0):
        
        num_samples=len(X) # number of samples
        
        
        # Stopping criteria
        if depth >= self.max_depth or num_samples <= self.min_split :
            node_value=np.mean(y)
            return {
                "leaf" : True,
                "value": node_value
            }
        
        # know the best feature and treshhold with Gini Impurity
        best_feature,best_Treshhold=self._best_split(X,y)
        
        # Split the data
        left_idxs = X[:, best_feature] < best_Treshhold    # [True,..,False]
        right_idxs = X[:, best_feature] >= best_Treshhold  # [True,..False]
        
        # call the build tree recursively until the stopping criteria is met
        left_tree = self._build_tree(X[left_idxs], y[left_idxs], depth + 1)
        right_tree = self._build_tree(X[right_idxs], y[right_idxs], depth + 1)

        return {
                'leaf': False,
                'feature': best_feature,
                'threshold': best_Treshhold,
                'left': left_tree,
                'right': right_tree
            
        }
        
    def _calculate_mse(self, y_left, y_right):
        left_mse = np.var(y_left) * 1/len(y_left) if len(y_left) > 0 else 0
        right_mse = np.var(y_right) * 1/len(y_right) if len(y_right) > 0 else 0
        
        
        return left_mse + right_mse
    
        
    def _best_split(self,X,y):
        
        features=len(X[0])
        best_feature=None
        best_Treshhold=None
        best_mse =float("inf")
        
        #loop over all features and treshholds to find the best split
        for i in range(features): 
            Treshholsd=np.unique(X[:,i])
            for j in Treshholsd:
                left_mask=X[:,i] < j
                right_mask=X[:,i] >= j 
                if sum(left_mask) == 0 or sum(right_mask) == 0:
                    continue
                y_left=y[left_mask]
                y_right=y[right_mask]
                
                _mse=self._calculate_mse(y_left,y_right)
                if _mse <best_mse:
                    best_mse=_mse
                    best_feature=i
                    best_Treshhold=j
        return best_feature,best_Treshhold
    
    def _predict(self, inputs):
        node = self.tree
        while not node['leaf']:
            if inputs[node['feature']] < node['threshold']:
                node = node['left']
            else:
                node = node['right']
        return node['value']
                    
                    
# Example usage:
if __name__ == "__main__":
    
    np.random.seed(42)
    X = np.array([[1, 2],
                  [3, 4],
                  [5, 6],
                  [7, 8],
                  [9, 10],
                  [11, 12],
                  [13, 14],
                  [15, 16],
                  [17, 18],
                  [19, 20]])
    y = np.array([3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
    
    
    # Train model
    model = DecisionTree(depth=7)
    
    
    model.fit(X, y)
    
    # Predict
    predictions = model.predict(X)
    
    print("Training Accuracy:", np.mean((y - predictions) ** 2))

    
    
    print("Predictions:", predictions)
