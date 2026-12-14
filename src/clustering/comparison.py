"""
comparison.py
=============
Avaliação multidimensional e comparativa de clustering:
    * Comparação K = 2, 3, 4 (K-Means, Hierárquico, GMM, Spectral) nas Partes 1, 2 e 3
    * Grade de sensibilidade do DBSCAN (eps × min_samples) + quantis de k-distância
    * Comparação de estruturas de covariância do GMM (full, tied, diag, spherical)
    * Comparação de afinidade/vizinhos do Spectral Clustering
    * Comparação multidimensional dos 5 algoritmos sem viés de cobertura parcial
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .algorithms import run_clustering
from .config import (
    DBSCAN_GRID_EPS,
    DBSCAN_GRID_MIN_SAMPLES,
    DEFAULT_DBSCAN_EPS,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    DEFAULT_GMM_COVARIANCE,
    DEFAULT_HIERARCHICAL_LINKAGE,
    DEFAULT_HIERARCHICAL_METRIC,
    DEFAULT_K,
    DEFAULT_SPECTRAL_AFFINITY,
    DEFAULT_SPECTRAL_N_NEIGHBORS,
    SPECTRAL_NEIGHBORS_GRID,
    VALID_GMM_COVARIANCES,
    VALID_K_VALUES,
)
from .metrics import evaluate_common_subset_comparison
from .preprocessing import PreparedClusteringData
from .registry import ALGORITHM_REGISTRY


def compare_k_values(
    prepared: PreparedClusteringData,
    *,
    algorithm: str = "kmeans",
    k_values: tuple[int, ...] = VALID_K_VALUES,
    linkage_method: str = DEFAULT_HIERARCHICAL_LINKAGE,
    metric: str = DEFAULT_HIERARCHICAL_METRIC,
    covariance_type: str = DEFAULT_GMM_COVARIANCE,
    affinity: str = DEFAULT_SPECTRAL_AFFINITY,
    n_neighbors: int = DEFAULT_SPECTRAL_N_NEIGHBORS,
) -> dict:
    """Avalia K = 2, 3 e 4 para algoritmos baseados em K em qualquer escopo (Partes 1, 2 e 3)."""
    note = ""
    effective_algo = algorithm
    if algorithm == "dbscan":
        effective_algo = "kmeans"
        note = "DBSCAN não utiliza K pré-definido; exibindo referência de K-Means para K = 2, 3 e 4."

    rows: list[dict] = []
    for k in k_values:
        if k >= len(prepared.X_scaled):
            continue
        res = run_clustering(
            prepared,
            algorithm=effective_algo,
            n_clusters=k,
            linkage_method=linkage_method,
            metric=metric,
            covariance_type=covariance_type,
            affinity=affinity,
            n_neighbors=n_neighbors,
        )
        rows.append({
            "k": k,
            "silhouette": res.silhouette,
            "davies_bouldin": res.davies_bouldin,
            "calinski_harabasz": res.calinski_harabasz,
            "inertia": res.extra_metrics.get("inertia_wcss"),
            "aic": res.extra_metrics.get("aic"),
            "bic": res.extra_metrics.get("bic"),
            "n_free_params": res.n_free_params,
            "n_clusters_found": res.n_clusters_found,
            "warnings_count": len(res.warnings_list),
        })

    valid_rows = [r for r in rows if r["silhouette"] is not None]
    best_row = max(valid_rows, key=lambda r: r["silhouette"]) if valid_rows else None
    best_db_row = min([r for r in rows if r["davies_bouldin"] is not None], key=lambda r: r["davies_bouldin"], default=None)
    best_bic_row = min([r for r in rows if r["bic"] is not None], key=lambda r: r["bic"], default=None)

    if best_row:
        parts = [
            f"Entre os valores avaliados, K = {best_row['k']} apresentou maior Silhouette médio "
            f"({best_row['silhouette']:.4f})."
        ]
        if best_db_row:
            parts.append(f"Pelo índice Davies-Bouldin (menor preferível), menor valor em K = {best_db_row['k']} ({best_db_row['davies_bouldin']:.4f}).")
        if best_bic_row:
            parts.append(f"Pelo critério BIC do GMM (menor preferível), menor penalização de complexidade em K = {best_bic_row['k']} ({best_bic_row['bic']:.2f}).")
        if effective_algo == "kmeans":
            parts.append("A inércia (WCSS) reduz-se monotonicamente com K, exigindo parcimônia além da compactação.")
        justification = " ".join(parts)
    else:
        justification = "Não foi possível calcular métricas válidas de separação para os valores de K testados."

    return {
        "algorithm_key": effective_algo,
        "algorithm_used": ALGORITHM_REGISTRY[effective_algo].short_name,
        "note": note,
        "rows": rows,
        "best_k": best_row["k"] if best_row else None,
        "best_silhouette": best_row["silhouette"] if best_row else None,
        "best_db_k": best_db_row["k"] if best_db_row else None,
        "best_bic_k": best_bic_row["k"] if best_bic_row else None,
        "justification": justification,
    }


def explore_dbscan_grid(
    prepared: PreparedClusteringData,
    *,
    eps_values: tuple[float, ...] = DBSCAN_GRID_EPS,
    min_samples_values: tuple[int, ...] = DBSCAN_GRID_MIN_SAMPLES,
) -> dict:
    """Mapeia sensibilidade do DBSCAN em (eps, min_samples) expondo clusters, cobertura e ruído."""
    rows: list[dict] = []
    for eps_val in eps_values:
        for ms_val in min_samples_values:
            res = run_clustering(prepared, algorithm="dbscan", eps=eps_val, min_samples=ms_val)
            rows.append({
                "eps": float(eps_val),
                "min_samples": int(ms_val),
                "valid_clusters": res.n_clusters_found,
                "grouped_count": res.grouped_count,
                "noise_count": res.n_noise,
                "coverage_pct": res.coverage_pct,
                "core_count": res.core_count or 0,
                "border_count": res.border_count or 0,
                "silhouette": res.silhouette,
                "davies_bouldin": res.davies_bouldin,
                "status": res.status,
                "eval_note": (
                    "Apenas agrupados" if res.silhouette is not None and res.n_noise > 0
                    else ("Global" if res.silhouette is not None else "<2 clusters")
                ),
            })

    knn_quantiles: dict[str, float] = {}
    n_obs = len(prepared.X_scaled)
    k_ref = min(DEFAULT_DBSCAN_MIN_SAMPLES, n_obs)
    if n_obs >= 3 and k_ref >= 2:
        nn = NearestNeighbors(n_neighbors=k_ref).fit(prepared.X_scaled)
        dists, _ = nn.kneighbors(prepared.X_scaled)
        k_dists = np.sort(dists[:, k_ref - 1])
        knn_quantiles = {
            "k": k_ref,
            "q25": round(float(np.percentile(k_dists, 25)), 3),
            "median": round(float(np.percentile(k_dists, 50)), 3),
            "q75": round(float(np.percentile(k_dists, 75)), 3),
            "q90": round(float(np.percentile(k_dists, 90)), 3),
        }

    return {"rows": rows, "knn_quantiles": knn_quantiles}


def compare_gmm_covariances(prepared: PreparedClusteringData, *, n_clusters: int = DEFAULT_K) -> dict:
    """Compara estruturas de covariância do GMM evidenciando parâmetros livres, BIC/AIC e sobreajuste."""
    rows: list[dict] = []
    n_samples = len(prepared.X_scaled)
    for cov in VALID_GMM_COVARIANCES:
        res = run_clustering(prepared, algorithm="gmm", n_clusters=n_clusters, covariance_type=cov)
        p_free = int(res.n_free_params or 0)
        ratio = round(p_free / max(1, n_samples), 2)
        rows.append({
            "covariance_type": cov,
            "n_free_params": p_free,
            "params_per_obs": ratio,
            "overfit_risk": p_free >= n_samples,
            "converged": bool(res.convergence.get("converged", False)),
            "aic": res.extra_metrics.get("aic"),
            "bic": res.extra_metrics.get("bic"),
            "log_likelihood": res.extra_metrics.get("log_likelihood"),
            "silhouette": res.silhouette,
            "davies_bouldin": res.davies_bouldin,
            "calinski_harabasz": res.calinski_harabasz,
        })
    valid_bic = [r for r in rows if r["bic"] is not None]
    best_bic = min(valid_bic, key=lambda r: r["bic"]) if valid_bic else None
    return {"rows": rows, "best_bic_covariance": best_bic["covariance_type"] if best_bic else None}


def compare_spectral_configs(prepared: PreparedClusteringData, *, n_clusters: int = DEFAULT_K) -> dict:
    """Compara afinidades e `n_neighbors` compatíveis no Spectral Clustering."""
    rows: list[dict] = []
    n_samples = len(prepared.X_scaled)
    for nn_val in SPECTRAL_NEIGHBORS_GRID:
        if nn_val >= n_samples:
            continue
        res = run_clustering(
            prepared, algorithm="spectral", n_clusters=n_clusters, affinity="nearest_neighbors", n_neighbors=nn_val
        )
        rows.append({
            "config_label": f"k-NN (n={nn_val})",
            "affinity": "nearest_neighbors",
            "n_neighbors": nn_val,
            "n_clusters_found": res.n_clusters_found,
            "silhouette": res.silhouette,
            "davies_bouldin": res.davies_bouldin,
            "calinski_harabasz": res.calinski_harabasz,
            "warnings_count": len(res.warnings_list),
        })
    res_rbf = run_clustering(prepared, algorithm="spectral", n_clusters=n_clusters, affinity="rbf")
    rows.append({
        "config_label": "RBF (Gaussiano)",
        "affinity": "rbf",
        "n_neighbors": "Não aplicável",
        "n_clusters_found": res_rbf.n_clusters_found,
        "silhouette": res_rbf.silhouette,
        "davies_bouldin": res_rbf.davies_bouldin,
        "calinski_harabasz": res_rbf.calinski_harabasz,
        "warnings_count": len(res_rbf.warnings_list),
    })
    return {"rows": rows}


def _format_algo_config(key: str, res) -> str:
    ep = res.effective_params
    if key == "kmeans":
        return f"K={ep.get('n_clusters')}, {ep.get('init')}, n_init={ep.get('n_init')}"
    if key == "hierarchical":
        return f"K={ep.get('n_clusters')}, {ep.get('linkage')} ({ep.get('metric')})"
    if key == "dbscan":
        return f"ε={ep.get('eps')}, minPts={ep.get('min_samples')}"
    if key == "gmm":
        return f"K={ep.get('n_components')}, cov={ep.get('covariance_type')}"
    if ep.get("affinity") == "nearest_neighbors":
        return f"K={ep.get('n_clusters')}, k-NN({ep.get('n_neighbors')})"
    return f"K={ep.get('n_clusters')}, RBF"


def compare_algorithms(
    prepared: PreparedClusteringData,
    *,
    n_clusters: int = DEFAULT_K,
    eps: float = DEFAULT_DBSCAN_EPS,
    min_samples: int = DEFAULT_DBSCAN_MIN_SAMPLES,
    linkage_method: str = DEFAULT_HIERARCHICAL_LINKAGE,
    metric: str = DEFAULT_HIERARCHICAL_METRIC,
    covariance_type: str = DEFAULT_GMM_COVARIANCE,
    affinity: str = DEFAULT_SPECTRAL_AFFINITY,
    n_neighbors: int = DEFAULT_SPECTRAL_N_NEIGHBORS,
) -> dict:
    """Executa comparação multidimensional dos 5 algoritmos sem viés de cobertura parcial."""
    rows: list[dict] = []
    labels_by_algo: dict[str, np.ndarray] = {}

    for key, spec in ALGORITHM_REGISTRY.items():
        res = run_clustering(
            prepared,
            algorithm=key,
            n_clusters=n_clusters,
            eps=eps,
            min_samples=min_samples,
            linkage_method=linkage_method,
            metric=metric,
            covariance_type=covariance_type,
            affinity=affinity,
            n_neighbors=n_neighbors,
        )
        labels_by_algo[key] = res.labels
        valid_counts = [int(v) for cid, v in res.cluster_counts.items() if cid != -1]
        partial = res.coverage_pct < 100.0
        if res.silhouette is None:
            eval_note = "Indisponível (<2 clusters)"
        elif res.eval_universe == "clustered_only":
            eval_note = f"Somente agrupados ({res.grouped_count}/{res.n_total})"
        else:
            eval_note = f"Global ({res.n_total}/{res.n_total})"

        rows.append({
            "key": key,
            "name": spec.short_name,
            "full_name": spec.name,
            "family": spec.family,
            "config_summary": _format_algo_config(key, res),
            "status": res.status,
            "n_clusters": res.n_clusters_found,
            "total_count": res.n_total,
            "grouped_count": res.grouped_count,
            "n_noise": res.n_noise,
            "coverage_pct": res.coverage_pct,
            "silhouette": res.silhouette,
            "eval_universe": res.eval_universe,
            "eval_note": eval_note,
            "davies_bouldin": res.davies_bouldin,
            "calinski_harabasz": res.calinski_harabasz,
            "min_cluster_size": min(valid_counts) if valid_counts else 0,
            "max_cluster_size": max(valid_counts) if valid_counts else 0,
            "extra": res.extra_metrics,
            "warnings_list": res.warnings_list,
            "limitations": res.limitations,
            "partial_coverage": partial,
        })

    full_cov_ranked = [r for r in rows if r["coverage_pct"] == 100.0 and r["silhouette"] is not None]
    best_full = max(full_cov_ranked, key=lambda r: r["silhouette"]) if full_cov_ranked else None
    db_ranked = [r for r in full_cov_ranked if r["davies_bouldin"] is not None]
    ch_ranked = [r for r in full_cov_ranked if r["calinski_harabasz"] is not None]
    best_db = min(db_ranked, key=lambda r: r["davies_bouldin"]) if db_ranked else None
    best_ch = max(ch_ranked, key=lambda r: r["calinski_harabasz"]) if ch_ranked else None

    any_ranked = [r for r in rows if r["silhouette"] is not None]
    best_grouped = max(any_ranked, key=lambda r: r["silhouette"]) if any_ranked else None

    best_key = best_full["key"] if best_full else (best_grouped["key"] if best_grouped else None)
    common_subset = evaluate_common_subset_comparison(prepared.X_scaled, labels_by_algo)

    db_row = next((r for r in rows if r["key"] == "dbscan"), None)
    summary_parts: list[str] = []
    if best_full:
        summary_parts.append(
            f"Entre as partições de cobertura completa (100%, N={best_full['total_count']}), o {best_full['full_name']} "
            f"registrou o maior Silhouette ({best_full['silhouette']:.4f}; DB={best_full['davies_bouldin'] or 'Indefinido'}; "
            f"CH={best_full['calinski_harabasz'] or 'Indefinido'}), formando {best_full['n_clusters']} grupos."
        )
        if best_db and best_ch and (best_db["key"] != best_full["key"] or best_ch["key"] != best_full["key"]):
            summary_parts.append(
                f"Há divergência entre critérios: menor Davies-Bouldin em {best_db['name']} ({best_db['davies_bouldin']:.4f}) e "
                f"maior Calinski-Harabasz em {best_ch['name']} ({best_ch['calinski_harabasz']:.2f})."
            )
    if db_row:
        if db_row["silhouette"] is not None and db_row["partial_coverage"]:
            summary_parts.append(
                f"O DBSCAN apresentou Silhouette de {db_row['silhouette']:.4f}, porém avaliado exclusivamente nas "
                f"{db_row['grouped_count']}/{db_row['total_count']} observações agrupadas ({db_row['coverage_pct']:.1f}% de cobertura), "
                f"deixando {db_row['n_noise']} fora de estruturas densas (-1) — não comparável diretamente ao recorte 100%."
            )
        elif db_row["silhouette"] is None:
            summary_parts.append(
                f"Com ε={eps} e minPts={min_samples}, o DBSCAN formou {db_row['n_clusters']} grupo(s) "
                f"e atribuiu rótulo -1 a {db_row['n_noise']}/{db_row['total_count']} observações (Silhouette Indefinido)."
            )
    if not summary_parts:
        summary_parts.append("Ajuste os parâmetros para explorar diferentes estruturas ou consulte as limitações da densidade escolhida.")

    return {
        "rows": rows,
        "best_algorithm": best_key,
        "best_full_coverage": best_full,
        "best_db_full": best_db,
        "best_ch_full": best_ch,
        "best_grouped_silhouette": best_grouped,
        "common_subset": common_subset,
        "summary": " ".join(summary_parts),
    }


__all__ = [
    "compare_algorithms",
    "compare_gmm_covariances",
    "compare_k_values",
    "compare_spectral_configs",
    "explore_dbscan_grid",
]
