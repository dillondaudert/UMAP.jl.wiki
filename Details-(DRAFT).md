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