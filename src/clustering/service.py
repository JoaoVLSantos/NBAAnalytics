"""
service.py
==========
Orquestração de caso de uso do Projeto 2 com rigor científico (Etapa 6):
    * Valida filtros GET/POST usando padrões centralizados em `config.py`
    * Executa pré-processamento, algoritmo, perfilagem, métricas complementares e conclusões
    * Integra contexto descritivo do Projeto 1 e gera figuras Plotly padronizadas
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import DEFAULT_GROUP_TEAMS, VALID_K_VALUES
from src.data_prep import TEAM_COL, format_df_for_display
from src.visualization.clustering_charts import (
    build_algorithms_comparison_figure,
    build_cluster_boxplot_figure,
    build_cluster_counts_figure,
    build_cluster_histogram_figure,
    build_cluster_radar_figure,
    build_cluster_scatter_figure,
    build_cluster_timeline_figure,
    build_dbscan_sensitivity_figure,
    build_dendrogram_figure,
    build_gmm_covariance_figure,
    build_k_comparison_figure,
    build_pts_ast_correlation_figure,
    build_reb_pts_quadrants_figure,
    build_team_cluster_distribution_figure,
)

from .algorithms import run_clustering
from .comparison import (
    compare_algorithms,
    compare_gmm_covariances,
    compare_k_values,
    compare_spectral_configs,
    explore_dbscan_grid,
)
from .conclusions import build_structured_conclusion
from .config import (
    DBSCAN_EPS_BOUNDS,
    DBSCAN_MIN_SAMPLES_BOUNDS,
    DEFAULT_DBSCAN_EPS,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    DEFAULT_GMM_COVARIANCE,
    DEFAULT_HIERARCHICAL_LINKAGE,
    DEFAULT_HIERARCHICAL_METRIC,
    DEFAULT_K,
    DEFAULT_SCATTER_MODE,
    DEFAULT_SPECTRAL_AFFINITY,
    DEFAULT_SPECTRAL_N_NEIGHBORS,
    SPECTRAL_NEIGHBORS_BOUNDS,
    VALID_DISTANCE_METRICS,
    VALID_GMM_COVARIANCES,
    VALID_HIERARCHICAL_LINKAGES,
    VALID_SCATTER_MODES,
    VALID_SPECTRAL_AFFINITIES,
)
from .integration import integrate_project1_context, summarize_temporal_methodology
from .interpretation import (
    compute_gmm_uncertainty,
    compute_pts_ast_and_reb_pts_analysis,
    compute_silhouette_diagnostics,
    compute_team_distribution_similarity,
    summarize_noise_observations,
)
from .preprocessing import PreparedClusteringData, prepare_clustering_data
from .profiling import (
    compute_feature_leaders,
    compute_origin_proximity_summary,
    compute_team_cluster_matrix,
    profile_clusters,
)
from .questions import build_guiding_questions
from .registry import ALGORITHM_REGISTRY


@dataclass(frozen=True)
class ClusteringRequestParams:
    """Parâmetros validados vindos de GET ou POST com padrões centralizados."""

    scope: str
    selected_teams: list[str]
    algorithm: str
    k: int
    eps: float
    min_samples: int
    linkage_method: str
    metric: str
    covariance_type: str
    affinity: str
    n_neighbors: int
    variable: str
    scatter_x: str
    scatter_y: str
    scatter_mode: str


def _parse_int(value: str | None, default: int, allowed: tuple[int, ...] | None = None) -> int:
    try:
        parsed = int(value) if value is not None else default
    except (TypeError, ValueError):
        return default
    if allowed is not None and parsed not in allowed:
        return default
    return parsed


def _parse_float(value: str | None, default: float, min_val: float, max_val: float) -> float:
    try:
        parsed = float(value) if value is not None else default
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


def parse_clustering_params(
    raw_params,
    *,
    all_teams: list[str],
    features: list[str],
    default_scope: str = "selected_teams",
    default_algorithm: str = "kmeans",
    allowed_algorithms: tuple[str, ...] | None = None,
) -> ClusteringRequestParams:
    """Valida e normaliza filtros de clustering com fallbacks seguros e padrões únicos."""
    scope = raw_params.get("scope", default_scope)
    if scope not in ("selected_teams", "all_teams"):
        scope = default_scope

    raw_teams = raw_params.getlist("teams") if hasattr(raw_params, "getlist") else []
    if len(raw_teams) == 1 and "," in raw_teams[0]:
        raw_teams = [t.strip().upper() for t in raw_teams[0].split(",") if t.strip()]
    selected_teams = [t for t in raw_teams if t in all_teams]
    if not selected_teams:
        selected_teams = [t for t in DEFAULT_GROUP_TEAMS if t in all_teams] or all_teams[:3]

    algorithm = raw_params.get("algorithm", raw_params.get("algo", default_algorithm))
    valid_algos = allowed_algorithms or tuple(ALGORITHM_REGISTRY.keys())
    if algorithm not in valid_algos:
        algorithm = default_algorithm

    k = _parse_int(raw_params.get("k"), DEFAULT_K, allowed=VALID_K_VALUES)
    eps = _parse_float(raw_params.get("eps"), DEFAULT_DBSCAN_EPS, *DBSCAN_EPS_BOUNDS)
    min_samples = max(
        DBSCAN_MIN_SAMPLES_BOUNDS[0],
        min(DBSCAN_MIN_SAMPLES_BOUNDS[1], _parse_int(raw_params.get("min_samples"), DEFAULT_DBSCAN_MIN_SAMPLES)),
    )

    linkage_method = raw_params.get("linkage_method", DEFAULT_HIERARCHICAL_LINKAGE)
    if linkage_method not in VALID_HIERARCHICAL_LINKAGES:
        linkage_method = DEFAULT_HIERARCHICAL_LINKAGE

    metric = raw_params.get("metric", DEFAULT_HIERARCHICAL_METRIC)
    if metric not in VALID_DISTANCE_METRICS:
        metric = DEFAULT_HIERARCHICAL_METRIC

    covariance_type = raw_params.get("covariance_type", DEFAULT_GMM_COVARIANCE)
    if covariance_type not in VALID_GMM_COVARIANCES:
        covariance_type = DEFAULT_GMM_COVARIANCE

    affinity = raw_params.get("affinity", DEFAULT_SPECTRAL_AFFINITY)
    if affinity not in VALID_SPECTRAL_AFFINITIES:
        affinity = DEFAULT_SPECTRAL_AFFINITY

    n_neighbors = max(
        SPECTRAL_NEIGHBORS_BOUNDS[0],
        min(
            SPECTRAL_NEIGHBORS_BOUNDS[1],
            _parse_int(raw_params.get("n_neighbors"), DEFAULT_SPECTRAL_N_NEIGHBORS),
        ),
    )

    variable = raw_params.get("variable", features[0])
    if variable not in features:
        variable = features[0]

    scatter_x = raw_params.get("scatter_x", "PTS" if "PTS" in features else features[0])
    if scatter_x not in features:
        scatter_x = features[0]

    default_y = "AST" if "AST" in features else features[min(1, len(features) - 1)]
    scatter_y = raw_params.get("scatter_y", default_y)
    if scatter_y not in features:
        scatter_y = default_y

    scatter_mode = raw_params.get("scatter_mode", DEFAULT_SCATTER_MODE)
    if scatter_mode not in VALID_SCATTER_MODES:
        scatter_mode = DEFAULT_SCATTER_MODE

    return ClusteringRequestParams(
        scope=scope,
        selected_teams=selected_teams,
        algorithm=algorithm,
        k=k,
        eps=eps,
        min_samples=min_samples,
        linkage_method=linkage_method,
        metric=metric,
        covariance_type=covariance_type,
        affinity=affinity,
        n_neighbors=n_neighbors,
        variable=variable,
        scatter_x=scatter_x,
        scatter_y=scatter_y,
        scatter_mode=scatter_mode,
    )


def build_clustering_view_context(
    df: pd.DataFrame,
    *,
    features: list[str],
    req_params: ClusteringRequestParams,
    include_k_comparison: bool = True,
    include_algo_comparison: bool = False,
    part_id: str = "parte1",
) -> dict:
    """Executa o pipeline analítico e monta contexto científico completo para os templates."""
    prepared: PreparedClusteringData = prepare_clustering_data(
        df,
        scope=req_params.scope,
        teams=req_params.selected_teams,
        features=features,
    )
    result = run_clustering(
        prepared,
        algorithm=req_params.algorithm,
        n_clusters=req_params.k,
        eps=req_params.eps,
        min_samples=req_params.min_samples,
        linkage_method=req_params.linkage_method,
        metric=req_params.metric,
        covariance_type=req_params.covariance_type,
        affinity=req_params.affinity,
        n_neighbors=req_params.n_neighbors,
    )
    profiles = profile_clusters(prepared, result)
    feature_leaders = compute_feature_leaders(prepared, result)
    origin_summary = compute_origin_proximity_summary(profiles)
    team_cluster_matrix = compute_team_cluster_matrix(prepared, result)
    team_similarity = compute_team_distribution_similarity(team_cluster_matrix)
    sil_diagnostics = compute_silhouette_diagnostics(prepared, result)
    noise_summary = summarize_noise_observations(prepared, result)
    pts_ast_reb_pts = compute_pts_ast_and_reb_pts_analysis(df, prepared, result)
    gmm_uncertainty = compute_gmm_uncertainty(prepared, result)
    p1_integration = integrate_project1_context(df, prepared, result)
    temporal_summary = summarize_temporal_methodology(df, prepared, result)

    k_comparison = (
        compare_k_values(
            prepared,
            algorithm=req_params.algorithm,
            k_values=VALID_K_VALUES,
            linkage_method=req_params.linkage_method,
            metric=req_params.metric,
            covariance_type=req_params.covariance_type,
            affinity=req_params.affinity,
            n_neighbors=req_params.n_neighbors,
        )
        if include_k_comparison
        else None
    )
    dbscan_grid = explore_dbscan_grid(prepared) if req_params.algorithm == "dbscan" else None
    gmm_covariances = compare_gmm_covariances(prepared, n_clusters=req_params.k) if req_params.algorithm == "gmm" else None
    spectral_configs = (
        compare_spectral_configs(prepared, n_clusters=req_params.k) if req_params.algorithm == "spectral" else None
    )
    algo_comparison = (
        compare_algorithms(
            prepared,
            n_clusters=req_params.k,
            eps=req_params.eps,
            min_samples=req_params.min_samples,
            linkage_method=req_params.linkage_method,
            metric=req_params.metric,
            covariance_type=req_params.covariance_type,
            affinity=req_params.affinity,
            n_neighbors=req_params.n_neighbors,
        )
        if include_algo_comparison
        else None
    )

    questions_answers = build_guiding_questions(
        prepared,
        result,
        profiles,
        leaders_summary=feature_leaders,
        origin_summary=origin_summary,
        team_matrix=team_cluster_matrix,
        team_similarity=team_similarity,
        pts_ast_reb_pts=pts_ast_reb_pts,
        sil_diagnostics=sil_diagnostics,
    )
    structured_conclusion = build_structured_conclusion(
        prepared,
        result,
        profiles,
        part_id=part_id,
        leaders_summary=feature_leaders,
        origin_summary=origin_summary,
        k_comparison=k_comparison,
        sil_diagnostics=sil_diagnostics,
        gmm_uncertainty=gmm_uncertainty,
        p1_integration=p1_integration,
    )

    charts: dict[str, str] = {
        "scatter": build_cluster_scatter_figure(
            prepared, result, req_params.scatter_x, req_params.scatter_y, scatter_mode=req_params.scatter_mode
        ),
        "boxplot": build_cluster_boxplot_figure(prepared, result, req_params.variable),
        "radar": build_cluster_radar_figure(profiles, features),
        "histogram": build_cluster_histogram_figure(prepared, result, req_params.variable),
        "timeline": build_cluster_timeline_figure(df, prepared, result, req_params.variable),
        "counts": build_cluster_counts_figure(profiles, prepared.scope),
        "team_dist": (
            build_team_cluster_distribution_figure(team_cluster_matrix)
            if prepared.scope == "selected_teams" and team_cluster_matrix.get("rows")
            else ""
        ),
        "k_comp": build_k_comparison_figure(k_comparison) if k_comparison else "",
        "algo_comp": build_algorithms_comparison_figure(algo_comparison) if algo_comparison else "",
        "dendrogram": (
            build_dendrogram_figure(
                prepared,
                linkage_method=req_params.linkage_method,
                metric=str(result.effective_params.get("metric", req_params.metric)),
            )
            if req_params.algorithm == "hierarchical"
            else ""
        ),
        "dbscan_sensitivity": build_dbscan_sensitivity_figure(dbscan_grid) if dbscan_grid else "",
        "gmm_covariances": build_gmm_covariance_figure(gmm_covariances) if gmm_covariances else "",
        "pts_ast_corr": build_pts_ast_correlation_figure(prepared, result, pts_ast_reb_pts),
        "reb_pts_quad": build_reb_pts_quadrants_figure(prepared, result, pts_ast_reb_pts),
    }

    tagged_df = prepared.work_df.copy()
    tagged_df["CLUSTER"] = ["Ruído (-1)" if int(c) == -1 else f"Cluster {int(c) + 1}" for c in result.labels]
    display_cols = [
        c
        for c in ("GAME_ID", "TEAM_ID", TEAM_COL, "GAME_DATE", "N_GAMES", "CLUSTER", *features)
        if c in tagged_df.columns
    ]
    sample_df = format_df_for_display(tagged_df[display_cols].head(35))

    return {
        "prepared": prepared,
        "selected_teams": prepared.selected_teams,
        "n_observations": len(prepared.work_df),
        "result": result,
        "profiles": profiles,
        "feature_leaders": feature_leaders,
        "origin_summary": origin_summary,
        "team_cluster_matrix": team_cluster_matrix,
        "team_similarity": team_similarity,
        "sil_diagnostics": sil_diagnostics,
        "noise_summary": noise_summary,
        "pts_ast_reb_pts": pts_ast_reb_pts,
        "gmm_uncertainty": gmm_uncertainty,
        "p1_integration": p1_integration,
        "temporal_summary": temporal_summary,
        "k_comparison": k_comparison,
        "dbscan_grid": dbscan_grid,
        "gmm_covariances": gmm_covariances,
        "spectral_configs": spectral_configs,
        "algo_comparison": algo_comparison,
        "structured_conclusion": structured_conclusion,
        "charts": charts,
        "questions_answers": questions_answers,
        "display_cols": display_cols,
        "sample_rows": sample_df.values.tolist(),
    }
