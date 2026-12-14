"""
config.py
=========
Configuração centralizada de hiperparâmetros, escopos e regras de compatibilidade
para os algoritmos de clustering do Projeto 2.

Centraliza padrões únicos entre Parte 1, Parte 2, Parte 3 e Comparação para evitar
divergências silenciosas de configuração.
"""

from __future__ import annotations

from src.config import VALID_K_VALUES
from src.data_prep import TARGET_VARS

CLUSTERING_VARIABLES: tuple[str, ...] = tuple(TARGET_VARS)

DEFAULT_RANDOM_STATE: int = 42
DEFAULT_K: int = 3
DEFAULT_KMEANS_INIT: str = "k-means++"
DEFAULT_KMEANS_N_INIT: int = 10

VALID_HIERARCHICAL_LINKAGES: tuple[str, ...] = ("ward", "complete", "average", "single")
VALID_DISTANCE_METRICS: tuple[str, ...] = ("euclidean", "manhattan", "cosine")
DEFAULT_HIERARCHICAL_LINKAGE: str = "ward"
DEFAULT_HIERARCHICAL_METRIC: str = "euclidean"

# Padrão único para DBSCAN entre Parte 2, Parte 3 e Comparação (sem sobrescrita oculta)
DEFAULT_DBSCAN_EPS: float = 1.8
DEFAULT_DBSCAN_MIN_SAMPLES: int = 3
DEFAULT_DBSCAN_METRIC: str = "euclidean"
DBSCAN_EPS_BOUNDS: tuple[float, float] = (0.3, 6.0)
DBSCAN_MIN_SAMPLES_BOUNDS: tuple[int, int] = (2, 20)

DBSCAN_GRID_EPS: tuple[float, ...] = (1.2, 1.4, 1.5, 1.8, 2.0, 2.2)
DBSCAN_GRID_MIN_SAMPLES: tuple[int, ...] = (2, 3, 4, 5)

VALID_GMM_COVARIANCES: tuple[str, ...] = ("full", "tied", "diag", "spherical")
DEFAULT_GMM_COVARIANCE: str = "full"
DEFAULT_GMM_N_INIT: int = 5

VALID_SPECTRAL_AFFINITIES: tuple[str, ...] = ("nearest_neighbors", "rbf")
DEFAULT_SPECTRAL_AFFINITY: str = "nearest_neighbors"
DEFAULT_SPECTRAL_N_NEIGHBORS: int = 10
SPECTRAL_NEIGHBORS_GRID: tuple[int, ...] = (4, 5, 8, 10)
SPECTRAL_NEIGHBORS_BOUNDS: tuple[int, int] = (2, 30)

VALID_SCATTER_MODES: tuple[str, ...] = ("vars", "pca")
DEFAULT_SCATTER_MODE: str = "vars"

UNIT_LABELS_BY_SCOPE: dict[str, dict[str, str]] = {
    "selected_teams": {
        "singular": "observação equipe-partida",
        "plural": "observações equipe-partida",
        "short": "partidas",
        "title": "Partidas das Equipes Selecionadas",
    },
    "all_teams": {
        "singular": "equipe (franquia)",
        "plural": "equipes (franquias)",
        "short": "equipes",
        "title": "Perfil Médio das 30 Franquias da NBA",
    },
}


def resolve_hierarchical_compatibility(
    linkage_method: str,
    metric: str,
) -> tuple[str, str, list[str]]:
    """Garante compatibilidade entre critério de linkage e métrica de distância."""
    warnings_out: list[str] = []
    eff_linkage = linkage_method if linkage_method in VALID_HIERARCHICAL_LINKAGES else DEFAULT_HIERARCHICAL_LINKAGE
    eff_metric = metric if metric in VALID_DISTANCE_METRICS else DEFAULT_HIERARCHICAL_METRIC

    if eff_linkage == "ward" and eff_metric != "euclidean":
        warnings_out.append(
            f"O método de Ward exige métrica Euclidiana; métrica '{eff_metric}' foi ajustada para 'euclidean'."
        )
        eff_metric = "euclidean"

    return eff_linkage, eff_metric, warnings_out


def resolve_spectral_neighbors(requested_neighbors: int, n_samples: int) -> tuple[int, list[str]]:
    """Ajusta `n_neighbors` apenas quando matematicamente inviável (`n_neighbors >= n_samples`)."""
    warnings_out: list[str] = []
    bounded = max(SPECTRAL_NEIGHBORS_BOUNDS[0], min(SPECTRAL_NEIGHBORS_BOUNDS[1], int(requested_neighbors)))
    if n_samples <= 2:
        return 1, [f"Amostra insuficiente (N={n_samples}) para construir grafo de vizinhos."]
    if bounded >= n_samples:
        eff = n_samples - 1
        warnings_out.append(
            f"n_neighbors solicitado ({bounded}) >= N ({n_samples}); ajustado para {eff}."
        )
        return eff, warnings_out
    return bounded, warnings_out


__all__ = [
    "CLUSTERING_VARIABLES",
    "DBSCAN_EPS_BOUNDS",
    "DBSCAN_GRID_EPS",
    "DBSCAN_GRID_MIN_SAMPLES",
    "DBSCAN_MIN_SAMPLES_BOUNDS",
    "DEFAULT_DBSCAN_EPS",
    "DEFAULT_DBSCAN_METRIC",
    "DEFAULT_DBSCAN_MIN_SAMPLES",
    "DEFAULT_GMM_COVARIANCE",
    "DEFAULT_GMM_N_INIT",
    "DEFAULT_HIERARCHICAL_LINKAGE",
    "DEFAULT_HIERARCHICAL_METRIC",
    "DEFAULT_K",
    "DEFAULT_KMEANS_INIT",
    "DEFAULT_KMEANS_N_INIT",
    "DEFAULT_RANDOM_STATE",
    "DEFAULT_SCATTER_MODE",
    "DEFAULT_SPECTRAL_AFFINITY",
    "DEFAULT_SPECTRAL_N_NEIGHBORS",
    "SPECTRAL_NEIGHBORS_BOUNDS",
    "SPECTRAL_NEIGHBORS_GRID",
    "UNIT_LABELS_BY_SCOPE",
    "VALID_DISTANCE_METRICS",
    "VALID_GMM_COVARIANCES",
    "VALID_HIERARCHICAL_LINKAGES",
    "VALID_K_VALUES",
    "VALID_SCATTER_MODES",
    "VALID_SPECTRAL_AFFINITIES",
    "resolve_hierarchical_compatibility",
    "resolve_spectral_neighbors",
]
