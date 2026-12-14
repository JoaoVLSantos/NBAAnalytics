"""
Pacote `src.clustering` — Camada analítica de descoberta de padrões e interpretação científica (Projeto 2).
"""

from .algorithms import ClusteringResult, compute_hierarchical_linkage, run_clustering
from .comparison import (
    compare_algorithms,
    compare_gmm_covariances,
    compare_k_values,
    compare_spectral_configs,
    explore_dbscan_grid,
)
from .conclusions import (
    PROJECT2_GENERAL_LIMITATIONS,
    build_comparison_conclusion,
    build_structured_conclusion,
)
from .config import (
    CLUSTERING_VARIABLES,
    DEFAULT_DBSCAN_EPS,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    DEFAULT_GMM_COVARIANCE,
    DEFAULT_HIERARCHICAL_LINKAGE,
    DEFAULT_HIERARCHICAL_METRIC,
    DEFAULT_SCATTER_MODE,
    DEFAULT_SPECTRAL_AFFINITY,
    DEFAULT_SPECTRAL_N_NEIGHBORS,
    VALID_DISTANCE_METRICS,
    VALID_GMM_COVARIANCES,
    VALID_HIERARCHICAL_LINKAGES,
    VALID_SCATTER_MODES,
    VALID_SPECTRAL_AFFINITIES,
)
from .integration import (
    compute_algorithms_ari_matrix,
    integrate_project1_context,
    summarize_temporal_methodology,
)
from .interpretation import (
    compute_gmm_uncertainty,
    compute_pts_ast_and_reb_pts_analysis,
    compute_silhouette_diagnostics,
    compute_team_distribution_similarity,
    summarize_noise_observations,
)
from .metrics import (
    PartitionEvaluation,
    compute_gmm_free_parameters,
    evaluate_clustering_partition,
    evaluate_common_subset_comparison,
)
from .preprocessing import PreparedClusteringData, prepare_clustering_data
from .profiling import (
    answer_basketball_questions,
    compute_feature_leaders,
    compute_origin_proximity_summary,
    compute_team_cluster_matrix,
    profile_clusters,
)
from .questions import VERBATIM_QUESTIONS, build_guiding_questions
from .registry import ALGORITHM_REGISTRY, get_algorithm_spec
from .service import ClusteringRequestParams, build_clustering_view_context, parse_clustering_params
from .theory import (
    KMEANS_HYPERPARAMS_JUSTIFICATION,
    KMEANS_THEORY_ITEMS,
    PROJECT2_ALGORITHMS_THEORY,
    THEORY_REFERENCES,
)

__all__ = [
    "ALGORITHM_REGISTRY",
    "CLUSTERING_VARIABLES",
    "ClusteringRequestParams",
    "ClusteringResult",
    "DEFAULT_DBSCAN_EPS",
    "DEFAULT_DBSCAN_MIN_SAMPLES",
    "DEFAULT_GMM_COVARIANCE",
    "DEFAULT_HIERARCHICAL_LINKAGE",
    "DEFAULT_HIERARCHICAL_METRIC",
    "DEFAULT_SCATTER_MODE",
    "DEFAULT_SPECTRAL_AFFINITY",
    "DEFAULT_SPECTRAL_N_NEIGHBORS",
    "KMEANS_HYPERPARAMS_JUSTIFICATION",
    "KMEANS_THEORY_ITEMS",
    "PROJECT2_ALGORITHMS_THEORY",
    "PROJECT2_GENERAL_LIMITATIONS",
    "PartitionEvaluation",
    "PreparedClusteringData",
    "THEORY_REFERENCES",
    "VALID_DISTANCE_METRICS",
    "VALID_GMM_COVARIANCES",
    "VALID_HIERARCHICAL_LINKAGES",
    "VALID_SCATTER_MODES",
    "VALID_SPECTRAL_AFFINITIES",
    "VERBATIM_QUESTIONS",
    "answer_basketball_questions",
    "build_clustering_view_context",
    "build_comparison_conclusion",
    "build_guiding_questions",
    "build_structured_conclusion",
    "compare_algorithms",
    "compare_gmm_covariances",
    "compare_k_values",
    "compare_spectral_configs",
    "compute_algorithms_ari_matrix",
    "compute_feature_leaders",
    "compute_gmm_free_parameters",
    "compute_gmm_uncertainty",
    "compute_hierarchical_linkage",
    "compute_origin_proximity_summary",
    "compute_pts_ast_and_reb_pts_analysis",
    "compute_silhouette_diagnostics",
    "compute_team_cluster_matrix",
    "compute_team_distribution_similarity",
    "evaluate_clustering_partition",
    "evaluate_common_subset_comparison",
    "explore_dbscan_grid",
    "get_algorithm_spec",
    "integrate_project1_context",
    "parse_clustering_params",
    "prepare_clustering_data",
    "profile_clusters",
    "run_clustering",
    "summarize_noise_observations",
    "summarize_temporal_methodology",
]
