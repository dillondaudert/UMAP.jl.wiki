Notes on API, supported functionality, polymorphism, etc.

# 1. Types
```julia
"""
A struct encompassing the ways to parameterize the UMAP fit/transform algorithm(s).
"""
struct UMAPConfig{K, S, T, O}
    knn_params::K # n_neighbors, metric(s), precomputed dists, ...
    src_params::S # local_connectivity, set_operation_ratio, bandwidth
    tgt_params::T # initialization, metrics, fit_ab params (min_dist, spread), ...
    opt_params::O # n_epochs, learning_rate, repulsion_strength, neg_sample_rate, ...
end

"""
The return result from `fit(data, ...)`. Passed to `transform(new_data, umap_result, ...)`
"""
struct UMAPResult{DS, DT, C}
    data::DS
    embedding::DT
    config::C
    ...
end 
```

# 2. Internal API
Internally, UMAP can take as input `data` represented as a `Tables.jl` table. For the first half of the algorithm, we need to construct a weighted, undirected graph ("UMAP graph") `G` that approximates the distances between the original (potentially heterogeneous) points in a new metric space. Each column in the table is considered a different "view" of the same dataset, so we need to combine these views by 
1. Finding (or providing) the (approximate) knns of each point, with respect to a particular view (column) and metric
2. Constructing fuzzy simplicial sets in the usual way for each (view, metric) combination
3. Combine (e.g. intersect) the fuzzy set views into a total view for the final UMAP graph

## 2.1 KNN Search
If the input data is a Table, then the KNN search step needs to compute an (approx) KNN graph for each (metric, columns) combination. There are several particular special cases that need to be treated: there's one metric for all columns; there is one precomputed distance matrix (or knn graph); there's a collection of metrics and associated columns for each of them and a set of precomputed distance matrices.

- **NOTE**: In the current API, a precomputed distance matrix replaces the input data. There is the potential to also pass the data in if, for the transform, we want to pass in the data instead of another precomputed distance matrix for that view... however, this seems like a niche case and a lot more complex. It's more straightforward for right now to just assume: If the user passes in the precomputed distance matrix for a particular view of the data, then they will be able to do the same for the transform.

```julia
# Top level to dispatch over multiple knn params
# NOTE: figure out where is best to index data[cols] 
function knn_search(data, knn_params::Sequence{KNNParams})
    return knn_search.((data,), knn_params)
end
# and for transform
function knn_search(data, queries, knn_params::Sequence{KNNParams})
    return knn_search.((data,), (queries,), knn_params)
end

# Basic KNN params where we have one metric
function knn_search(data, knn_params::KNNParams{<:PreMetric, ...}) end
function knn_search(data, queries, knn_params::KNNParams{<:PreMetric, ...}) end

# Basic KNN params where we have one precomputed dist matrix
function knn_search(data, knn_params::KNNParams{<:AbstractMatrix, ...}) end
function knn_search(data, queries, knn_params::KNNParams{<:AbstractMatrix, ...}) end
``` 
### Types
From these, it's clear that we need KNNParams with at least the following parameterizations:
```julia
# nndescent case; cols can be nothing, an instance of col index or a vector of col inds
struct KNNParams{M<:PreMetric,V,P}
    n_neighbors::Int
    metric::M
    cols::V # which columns fall under this metric
    params::P
end

struct KNNParams{M<:AbstractMatrix,P}
    n_neighbors::Int
    dists::M
    params::P
end
```

## 2.2 Fuzzy Simplicial Sets of Views
For each knn graph constructed in step 2.1, we convert into a global fuzzy simplicial set of the respective view of the data. This function will always return a sparse matrix representing a weighted, undirected graph with the edge weights representing the membership probability of that edge in the fuzzy simplicial set. 
- **NOTE**: When initially fitting a dataset, the adjacency matrix of this graph will be square and symmetric. For transforming new data according to a fitted UMAP result, technically the result will only contain a submatrix of the complete adjacency matrix (assuming that we have a graph where the nodes are the union of the points in the original dataset and the points in the new data to be transformed). Since we transform new points by finding their nearest neighbors in the original dataset, all the edges in this submatrix have a source at some point in the new data and a destination at another point in the original data.

```julia
# Handle multiple views of the data, this should handle both singular and sequences of src_params 
function fuzzy_simplicial_set(knn_graphs::Sequence{KNNGraph}, knn_params::Sequence{KNNParams}, src_params, global_src_params)
   view_fuzzy_sets = fuzzy_simplicial_set.(knn_graphs, knn_params, src_params; ...)
   return merge_view_fuzzy_simplicial_sets(view_fuzzy_sets, global_src_params)
end

# handle a single view
function fuzzy_simplicial_set(knn_graph, knn_params, src_params; ...)
    # smooth_knn_dists ...
    # compute_membership_strengths ...
    # combine_fuzzy_sets ...
end
```


### Types
Then we need the following parameterizations of the src_params:
```julia
struct SourceParams # SourceViewParams
    local_connectivity
    set_operation_ratio
    bandwidth
end
```
The idea for the first SourceParams is that it's per-view, so it is broadcast across all the views (either one for all views, or one for each view). 
However, there are some parameters for combining all view fuzzy sets into a single fuzzy set that combines all views. We might instead call the previous struct `SourceViewParams` and in addition have the next struct for the global fuzzy simplicial set parameters:
```julia
struct SourceParams
    sets_mix_weight
    sets_operation_ratio # typically set to 100% intersection
    # weights for each view specifically?
end
```

What we're left with after the view fuzzy sets are merged is a single, global UMAP graph. This encodes the topological information of the input data in the source space. Our next step is to initialize a new representation of the data in the target space and perform optimization.
