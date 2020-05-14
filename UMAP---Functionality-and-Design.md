# Overview
While the primary advertised use-case of UMAP is as a dimension reduction technique (projecting vectors R^n to R^d, with d << n), it is a much more generic algorithm. At a high level, UMAP projects points in one topological (source) space to another topological (target) space via the following steps:
  
Assumptions:
- The points in the source space are uniformly distributed on a Riemannian manifold
- The Riemannian metric is locally constant (or approximately)
- The manifold is locally connected

Procedure:
1. Construct a fuzzy topological representation of the data in the source space:
    1. Approximate the manifold on which the data is assumed to lie
    2. Construct a fuzzy (simplicial) set representation of the approximated manifold
2. Construct a fuzzy topological representation of the data in the target space:
    1. Initialize a representation of the data in the desired target space
    2. Construct a fuzzy set representation of the target manifold
3. Optimize the projection by minimizing the cross entropy between the two fuzzy set representations

# Functionality

## 1. KNN Search
The first stage finds the distances from each point to its k-nearest neighbors. We use [NearestNeighborDescent.jl](https://github.com/dillondaudert/NearestNeighborDescent.jl.git) to find the approximate neighbors of the input data, which has the benefit of working on a variety of input data types and distance functions.

For fitting, this looks like a function
```julia
# Returns a weighted, directed graph with outgoing edges from each point 
# to its k nearest neighbor points (both in data)
knn_search(data, n_neighbors, metric) -> knn_graph
```
And for transforming, a function like
```julia
# Returns a weighted, directed *bipartite* graph with outgoing edges from 
# each point in new_data to its k nearest neighbor points in data
knn_search(data, new_data, n_neighbors, metric) -> knn_graph
```

Alternatively, the user can calculate distances beforehand by some other method and pass them directly to skip this step.

### 1b. KNN Distance Smoothing
Rather than using the knn distances directly, they are smoothed in order to "fix the cardinality of the fuzzy set to a specific value", in this case log2(k).

To achieve this, for each point x_i in the data we define rho_i and sigma_i such that:

- rho_i = min{d(x_i, x_i_j) | 1 <= j <= k, d(x_i, x_i_j) > 0}, and

- sigma_i := sum_{j=1:k} exp( (-max(0, d(x_i, x_i_j) - rho_i)) / sigma_i ) = log2(k).

Then the weights of the graph are defined as 

- w((x_i, x_i_j)) = exp( (-max(0, d(x_i, x_i_j) - rho_i)) / sigma_i )

## 2. Fuzzy Simplicial Set Construction
The knn graph is then converted into a fuzzy simplicial set, where the elements of the set are the edges of the graph (the 1-skeleton) with an associated membership strength function that maps weighted edges to a probability [0, 1] that the given edge exists in the set.