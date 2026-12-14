"""
metrics.py
==========
Avaliação matemática rigorosa de partições de clustering:
    * Cobertura de agrupamento (total, agrupados, ruído, %)
    * Silhouette Score com guarda exata (2 <= K_válido <= n_eval - 1)
    * Separação explícita de universo avaliado (global vs. excluindo ruído)
    * Davies-Bouldin Index (menor melhor) e Calinski-Harabasz Index (maior melhor)
    * Contagem analítica de parâmetros livres para modelos GMM
    * Comparação secundária opcional em subconjunto comum não-ruído
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


@dataclass(frozen=True)
class PartitionEvaluation:
    """Métricas padronizadas e cobertura de uma partição de clustering."""

    n_total: int
    n_valid_clusters: int
    grouped_count: int
    noise_count: int
    coverage_pct: float
    eval_universe: str
    n_eval: int
    n_excluded_eval: int
    eval_pct: float
    silhouette_label: str
    silhouette: float | None
    davies_bouldin: float | None
    calinski_harabasz: float | None


def _is_metric_valid(X_eval: np.ndarray, labels_eval: np.ndarray) -> bool:
    """Valida a regra 2 <= K_válido <= n_eval - 1 e pelo menos 3 observações."""
    n_eval = len(labels_eval)
    if n_eval < 3 or len(X_eval) != n_eval:
        return False
    n_unique = len(np.unique(labels_eval))
    return 2 <= n_unique <= (n_eval - 1)


def evaluate_clustering_partition(X_scaled: np.ndarray, labels: np.ndarray) -> PartitionEvaluation:
    """Calcula métricas internas e cobertura sem jamais mascarar falhas com 0.0."""
    n_total = len(labels)
    valid_mask = labels != -1
    grouped_count = int(valid_mask.sum())
    noise_count = int((labels == -1).sum())
    coverage_pct = round(100.0 * grouped_count / n_total, 1) if n_total > 0 else 0.0

    X_eval = X_scaled[valid_mask] if n_total > 0 else X_scaled
    labels_eval = labels[valid_mask] if n_total > 0 else labels
    n_valid_clusters = len(np.unique(labels_eval)) if grouped_count > 0 else 0
    n_eval = len(labels_eval)
    n_excluded = n_total - n_eval
    eval_pct = round(100.0 * n_eval / n_total, 1) if n_total > 0 else 0.0

    silhouette: float | None = None
    davies_bouldin: float | None = None
    calinski_harabasz: float | None = None

    if _is_metric_valid(X_eval, labels_eval):
        silhouette = round(float(silhouette_score(X_eval, labels_eval)), 4)
        # Protege Davies-Bouldin/Calinski caso algum cluster tenha variância colapsada extrema
        try:
            db_val = float(davies_bouldin_score(X_eval, labels_eval))
            davies_bouldin = round(db_val, 4) if np.isfinite(db_val) else None
        except Exception:
            davies_bouldin = None
        try:
            ch_val = float(calinski_harabasz_score(X_eval, labels_eval))
            calinski_harabasz = round(ch_val, 2) if np.isfinite(ch_val) else None
        except Exception:
            calinski_harabasz = None

    if silhouette is None:
        eval_universe = "unavailable"
        silhouette_label = "Métrica indisponível (clusters inválidos ou amostra insuficiente)"
    elif noise_count > 0:
        eval_universe = "clustered_only"
        silhouette_label = "Silhouette dos pontos agrupados, excluindo ruído (-1)"
    else:
        eval_universe = "all"
        silhouette_label = "Silhouette global (100% das observações)"

    return PartitionEvaluation(
        n_total=n_total,
        n_valid_clusters=n_valid_clusters,
        grouped_count=grouped_count,
        noise_count=noise_count,
        coverage_pct=coverage_pct,
        eval_universe=eval_universe,
        n_eval=n_eval,
        n_excluded_eval=n_excluded,
        eval_pct=eval_pct,
        silhouette_label=silhouette_label,
        silhouette=silhouette,
        davies_bouldin=davies_bouldin,
        calinski_harabasz=calinski_harabasz,
    )


def compute_gmm_free_parameters(n_components: int, n_features: int, covariance_type: str) -> int:
    """Calcula exatamente o número de parâmetros livres p de um GMM."""
    k = int(n_components)
    d = int(n_features)
    weight_params = k - 1
    mean_params = k * d
    if covariance_type == "full":
        cov_params = k * d * (d + 1) // 2
    elif covariance_type == "tied":
        cov_params = d * (d + 1) // 2
    elif covariance_type == "diag":
        cov_params = k * d
    elif covariance_type == "spherical":
        cov_params = k
    else:
        raise ValueError(f"covariance_type desconhecido: {covariance_type}")
    return weight_params + mean_params + cov_params


def evaluate_common_subset_comparison(
    X_scaled: np.ndarray,
    labels_by_algo: dict[str, np.ndarray],
) -> dict | None:
    """Compara Silhouette apenas nas observações agrupadas simultaneamente por todos os algoritmos."""
    if not labels_by_algo:
        return None
    n_total = len(X_scaled)
    if n_total < 3:
        return None

    common_mask = np.ones(n_total, dtype=bool)
    any_noise = False
    for lbl in labels_by_algo.values():
        if len(lbl) != n_total:
            return None
        is_grouped = lbl != -1
        if not bool(is_grouped.all()):
            any_noise = True
        common_mask &= is_grouped

    if not any_noise:
        return None

    n_common = int(common_mask.sum())
    common_pct = round(100.0 * n_common / n_total, 1) if n_total > 0 else 0.0
    scores: list[dict] = []
    if n_common >= 3:
        X_sub = X_scaled[common_mask]
        for algo_key, lbl in labels_by_algo.items():
            lbl_sub = lbl[common_mask]
            n_uniq = len(np.unique(lbl_sub))
            sil = (
                round(float(silhouette_score(X_sub, lbl_sub)), 4)
                if 2 <= n_uniq <= (n_common - 1)
                else None
            )
            scores.append({"algorithm": algo_key, "silhouette_common": sil, "clusters_in_common": n_uniq})

    return {
        "n_common": n_common,
        "n_total": n_total,
        "common_pct": common_pct,
        "scores": scores,
        "note": (
            f"Comparação secundária restrita às {n_common}/{n_total} observações ({common_pct:.1f}%) "
            "não classificadas como ruído por nenhum método; não substitui a comparação global com cobertura."
        ),
    }


__all__ = [
    "PartitionEvaluation",
    "compute_gmm_free_parameters",
    "evaluate_clustering_partition",
    "evaluate_common_subset_comparison",
]
