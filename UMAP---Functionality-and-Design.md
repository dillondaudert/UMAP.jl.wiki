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

...