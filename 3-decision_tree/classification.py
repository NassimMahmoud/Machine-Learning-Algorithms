import numpy as np 
from collections import Counter


class DecisionTree():
    
    def __init__(self,depth=3,min_split=2):
        
        self.max_depth=depth
        self.min_split=min_split
        self.root=None
        
        
    def fit(self, X, y):
        self.tree = self._build_tree(X, y)

    def predict(self, X):
        return np.array([self._predict(inputs) for inputs in X])
        
    def _most_common(self,y):
        # Find the most common class label in y
        counter = Counter(y)
        return counter.most_common(1)[0][0]
        
    def _build_tree(self,X,y,depth=0):
        
        num_samples=len(X) # number of samples
        
        
        # Stopping criteria
        if depth >= self.max_depth or num_samples <= self.min_split :
            node_value=self._most_common(y)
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
        
    def _gini_impurity(self,y_left,y_right):
        
        n_left = len(y_left)
        n_right = len(y_right)
        n_total = n_left + n_right

        gini_left = 1.0 - sum((np.sum(y_left == label) / n_left) ** 2 for label in np.unique(y_left)) # 1/8
        gini_right = 1.0 - sum((np.sum(y_right == label) / n_right) ** 2 for label in np.unique(y_right)) # (2/3)**2 + (1/3)**2

        gini = (n_left / n_total) * gini_left + (n_right / n_total) * gini_right
        return gini
        
        
    def _best_split(self,X,y):
        
        features=len(X[0])
        best_feature=None
        best_Treshhold=None
        best_gini=float("inf")
        
        #loop over all features and treshholds to find the best split
        for i in range(features): 
            Treshholsd=np.unique(X[:,i])
            for j in Treshholsd:
                y_left=X[:,i] < j
                y_right=X[:,i] >= j 
                if sum(y_left) == 0 or sum(y_right) == 0:
                    continue
                gini_impurity=self._gini_impurity(y[y_left],y[y_right])
                if gini_impurity <best_gini:
                    best_gini=gini_impurity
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
    
    # Sample dataset
    
    X_train = np.array([[2,4, 3], [10,4 ,15], [3,4 ,4], [6, 3 ,8], [10,4 ,10], [2,4, 2], [6,3,5], [3,3,3], [7,4,6]])
    y_train = np.array([0, 1, 0, 0, 1, 0,1, 1,1])
    
   
    # Create and train the decision tree

    tree = DecisionTree(depth=3,min_split=2)

    tree.fit(X_train, y_train)

    # Make predictions

    train_predictions = tree.predict(X_train)


    print("Training Predictions:", train_predictions)

    print("Training Accuracy:", np.mean(train_predictions == y_train))


