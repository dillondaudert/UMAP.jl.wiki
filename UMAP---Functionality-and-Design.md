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

## 2. Fuzzy Simplicial Set Construction
Each point and its nearest neighbors are converted into a (local) fuzzy simplicial set, which are then combined.
### 2a. Normalize KNN Distances
Rather than using the knn distances directly, they are smoothed in order to "fix the cardinality of the fuzzy set to a specific value", in this case log2(k).

To achieve this, for each point x_i in the data we define rho_i and sigma_i such that:

- rho_i = min{d(x_i, x_i_j) | 1 <= j <= k, d(x_i, x_i_j) > 0}, and

- sigma_i := sum_{j=1:k} exp( (-max(0, d(x_i, x_i_j) - rho_i)) / sigma_i ) = log2(k).

Then the weights of the graph are defined as 

- w((x_i, x_i_j)) = exp( (-max(0, d(x_i, x_i_j) - rho_i)) / sigma_i )

The effect of this is that the weight of each point to its nearest neighbor with nonzero distance is set to 1 (neighbors with distances of 0 also have a weight of 1), with further points having decreasing positive weights. That is, this normalizes all the weights in the graph to lie in [0, 1].
This creates a local fuzzy simplicial set for each point.
### 2b. Combining local fuzzy simplicial sets
Probabilistic t-conorm ...