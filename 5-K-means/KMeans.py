import numpy as np 
import matplotlib.pyplot as plt


#clusterin algorithm with K-means

class K_means_clustring():
    
    def __init__(self,num_clusters,num_iterrations):
        
        self.num_clusters=num_clusters 
        self.clusters={i:[] for i in range(num_clusters)}
        self.centroids=None
        self.num_iterrations=num_iterrations
        
    def make_random_centroides(self,X,num_of_centroides):

       rand = [np.random.randint(1, len(X)) for _ in range(num_of_centroides)]
       return np.array([X[i] for i in rand])
   
    def euclidean_distance(self,x, y):
     
     #Compute the Euclidean distance between two vectors x and y.
     
     x = np.array(x)
     y = np.array(y)
     return np.sqrt(np.sum((x - y) ** 2))
 
    def assign_clusters_centroieds(self,X):
        
        if self.centroids is None:
            
            initial_centroides=self.make_random_centroides(X,self.num_clusters)
            self.centroids=initial_centroides
         
        else :
            
            self.centroids=np.array([np.mean(self.clusters[i],axis=0) for i in range(self.num_clusters)])
            self.clusters={i:[] for i in range(self.num_clusters)}
            
        for i in range(len(X)):
            
            centroide_index=np.argmin([self.euclidean_distance(X[i],self.centroids[j]) for j in range(self.num_clusters)])
            self.clusters[centroide_index].append(X[i])
        
        return self.centroids
           
    def has_converged(self, old, new, eps=1e-3):
        # check per-centroid movement (use row-wise norm), robust to shapes
        old = np.array(old)
        new = np.array(new)
        
        return np.all(np.array(old - new < eps))
        
    def fit(self,X):
        
        old_centroides=self.assign_clusters_centroieds(X)
        
        for i in range(self.num_iterrations):

            new_centroides=self.assign_clusters_centroieds(X)
            
            if self.has_converged(old_centroides,new_centroides):
             print(f"Converged after {i} iterations")
             return new_centroides,self.clusters
        
            else :
             old_centroides=new_centroides 
             

model=K_means_clustring(3,1000)

#example usage

X=np.random.rand(100,2)

centroids,clusters=model.fit(X)

print("Centroids:",centroids)