"""
Pacote `src.clustering` — Camada analítica de descoberta de padrões (Projeto 2).
"""

from .algorithms import ClusteringResult, compute_hierarchical_linkage, run_clustering
from .preprocessing import PreparedClusteringData, prepare_clustering_data
from .profiling import (
    answer_basketball_questions,
    compare_algorithms,
    compare_k_values,
    profile_clusters,
)
from .registry import ALGORITHM_REGISTRY, get_algorithm_spec
from .service import ClusteringRequestParams, build_clustering_view_context, parse_clustering_params
from .theory import KMEANS_HYPERPARAMS_JUSTIFICATION, KMEANS_THEORY_ITEMS, PROJECT2_ALGORITHMS_THEORY

__all__ = [
    "ALGORITHM_REGISTRY",
    "ClusteringRequestParams",
    "ClusteringResult",
    "KMEANS_HYPERPARAMS_JUSTIFICATION",
    "KMEANS_THEORY_ITEMS",
    "PROJECT2_ALGORITHMS_THEORY",
    "PreparedClusteringData",
    "answer_basketball_questions",
    "build_clustering_view_context",
    "compare_algorithms",
    "compare_k_values",
    "compute_hierarchical_linkage",
    "get_algorithm_spec",
    "parse_clustering_params",
    "prepare_clustering_data",
    "profile_clusters",
    "run_clustering",
]

