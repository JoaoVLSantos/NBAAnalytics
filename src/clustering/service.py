"""
service.py
==========
Camada de serviço compartilhada para as páginas do Projeto 2.

Centraliza parsing de parâmetros, execução do clustering, geração de perfis,
comparativos e construção dos gráficos Plotly, evitando duplicação entre rotas.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import DEFAULT_GROUP_TEAMS, VALID_K_VALUES
from src.data_prep import TEAM_COL
from src.visualization.clustering_charts import (
    build_algorithms_comparison_figure,
    build_cluster_boxplot_figure,
    build_cluster_counts_figure,
    build_cluster_histogram_figure,
    build_cluster_radar_figure,
    build_cluster_scatter_figure,
    build_cluster_timeline_figure,
    build_dendrogram_figure,
    build_k_comparison_figure,
)

from .algorithms import ClusteringResult, run_clustering
from .preprocessing import PreparedClusteringData, prepare_clustering_data
from .profiling import (
    answer_basketball_questions,
    compare_algorithms,
    compare_k_values,
    profile_clusters,
)
from .registry import ALGORITHM_REGISTRY


@dataclass(frozen=True)
class ClusteringRequestParams:
    """Parâmetros validados vindos de GET ou POST."""

    scope: str
    selected_teams: list[str]
    algorithm: str
    k: int
    eps: float
    min_samples: int
    variable: str
    scatter_x: str
    scatter_y: str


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
    """Valida e normaliza filtros de clustering com fallbacks seguros."""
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

    k = _parse_int(raw_params.get("k"), 3, allowed=VALID_K_VALUES)
    eps = _parse_float(raw_params.get("eps"), 1.8, 0.3, 6.0)
    min_samples = max(2, min(20, _parse_int(raw_params.get("min_samples"), 4)))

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

    return ClusteringRequestParams(
        scope=scope,
        selected_teams=selected_teams,
        algorithm=algorithm,
        k=k,
        eps=eps,
        min_samples=min_samples,
        variable=variable,
        scatter_x=scatter_x,
        scatter_y=scatter_y,
    )


def build_clustering_view_context(
    df: pd.DataFrame,
    *,
    features: list[str],
    req_params: ClusteringRequestParams,
    include_k_comparison: bool = True,
    include_algo_comparison: bool = False,
) -> dict:
    """Executa o pipeline analítico e monta o contexto completo para os templates."""
    prepared: PreparedClusteringData = prepare_clustering_data(
        df,
        scope=req_params.scope,
        teams=req_params.selected_teams,
        features=features,
    )
    result: ClusteringResult = run_clustering(
        prepared,
        algorithm=req_params.algorithm,
        n_clusters=req_params.k,
        eps=req_params.eps,
        min_samples=req_params.min_samples,
    )
    profiles = profile_clusters(prepared, result)
    questions_answers = answer_basketball_questions(prepared, result, profiles)

    k_comparison = (
        compare_k_values(prepared, algorithm=req_params.algorithm, k_values=VALID_K_VALUES)
        if include_k_comparison
        else None
    )
    algo_comparison = (
        compare_algorithms(
            prepared,
            n_clusters=req_params.k,
            eps=req_params.eps,
            min_samples=req_params.min_samples,
        )
        if include_algo_comparison
        else None
    )

    charts: dict[str, str | None] = {
        "scatter": build_cluster_scatter_figure(prepared, result, req_params.scatter_x, req_params.scatter_y),
        "boxplot": build_cluster_boxplot_figure(prepared, result, req_params.variable),
        "radar": build_cluster_radar_figure(profiles, features),
        "histogram": build_cluster_histogram_figure(prepared, result, req_params.variable),
        "timeline": build_cluster_timeline_figure(df, prepared, result, req_params.variable),
        "counts": build_cluster_counts_figure(profiles, req_params.scope),
        "k_comp": build_k_comparison_figure(k_comparison) if k_comparison else None,
        "algo_comp": build_algorithms_comparison_figure(algo_comparison) if algo_comparison else None,
        "dendrogram": build_dendrogram_figure(prepared) if req_params.algorithm == "hierarchical" else None,
    }

    tagged_df = prepared.work_df.copy()
    tagged_df["CLUSTER"] = [
        "Ruído (-1)" if int(c) == -1 else f"Cluster {int(c) + 1}" for c in result.labels
    ]
    base_cols = [TEAM_COL] if req_params.scope == "all_teams" else ["GAME_DATE", TEAM_COL, "MATCHUP"]
    display_cols = [c for c in base_cols + ["CLUSTER"] + features if c in tagged_df.columns]
    sample_rows = (
        tagged_df[display_cols]
        .head(35)
        .astype(object)
        .where(tagged_df[display_cols].head(35).notna(), None)
        .values.tolist()
    )

    return {
        "prepared": prepared,
        "n_observations": len(prepared.work_df),
        "selected_teams": prepared.selected_teams,
        "result": result,
        "profiles": profiles,
        "k_comparison": k_comparison,
        "algo_comparison": algo_comparison,
        "questions_answers": questions_answers,
        "charts": charts,
        "display_cols": display_cols,
        "sample_rows": sample_rows,
    }

