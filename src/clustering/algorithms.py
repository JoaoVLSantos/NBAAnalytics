"""
algorithms.py
=============
Execução uniforme e cientificamente auditável dos 5 algoritmos de clustering
(K-Means, Hierarchical, DBSCAN, GMM, Spectral) com captura explícita de
convergência, avisos, parâmetros solicitados vs. efetivos e cobertura.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

from .config import (
    DEFAULT_DBSCAN_EPS,
    DEFAULT_DBSCAN_METRIC,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    DEFAULT_GMM_COVARIANCE,
    DEFAULT_GMM_N_INIT,
    DEFAULT_HIERARCHICAL_LINKAGE,
    DEFAULT_HIERARCHICAL_METRIC,
    DEFAULT_K,
    DEFAULT_KMEANS_INIT,
    DEFAULT_KMEANS_N_INIT,
    DEFAULT_RANDOM_STATE,
    DEFAULT_SPECTRAL_AFFINITY,
    DEFAULT_SPECTRAL_N_NEIGHBORS,
    VALID_GMM_COVARIANCES,
    VALID_SPECTRAL_AFFINITIES,
    resolve_hierarchical_compatibility,
    resolve_spectral_neighbors,
)
from .metrics import compute_gmm_free_parameters, evaluate_clustering_partition
from .preprocessing import PreparedClusteringData


@dataclass
class ClusteringResult:
    """Resultado padronizado de qualquer algoritmo de clustering com cobertura e diagnósticos."""

    algorithm: str
    labels: np.ndarray
    n_clusters_found: int
    n_noise: int
    silhouette: float | None
    centers_scaled: np.ndarray | None = None
    centers_raw: np.ndarray | None = None
    extra_metrics: dict[str, float | int | str | bool] = field(default_factory=dict)
    hyperparameters: dict[str, object] = field(default_factory=dict)
    status: str = "ok"
    applicable: bool = True
    unit: str = "observação equipe-partida"
    variables: list[str] = field(default_factory=list)
    n_total: int = 0
    n_valid: int = 0
    grouped_count: int = 0
    coverage_pct: float = 100.0
    eval_universe: str = "all"
    n_eval: int = 0
    n_excluded_eval: int = 0
    eval_pct: float = 0.0
    silhouette_label: str = ""
    davies_bouldin: float | None = None
    calinski_harabasz: float | None = None
    core_count: int | None = None
    border_count: int | None = None
    requested_params: dict[str, object] = field(default_factory=dict)
    effective_params: dict[str, object] = field(default_factory=dict)
    cluster_counts: dict[int, int] = field(default_factory=dict)
    convergence: dict[str, object] = field(default_factory=dict)
    n_free_params: int | None = None
    warnings_list: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    empirical_centers_note: str = ""


def _reorder_labels_by_pts(labels: np.ndarray, X_raw: np.ndarray, features: list[str]) -> np.ndarray:
    """Ordena rótulos não-negativos de forma determinística (maior -> menor média de PTS)."""
    pts_idx = features.index("PTS") if "PTS" in features else 0
    valid_ids = [int(c) for c in np.unique(labels) if c != -1]
    if not valid_ids:
        return labels.astype(int)
    ordered = sorted(valid_ids, key=lambda c: float(X_raw[labels == c, pts_idx].mean()), reverse=True)
    mapping = {old_id: new_id for new_id, old_id in enumerate(ordered)}
    mapping[-1] = -1
    return np.array([mapping[int(lbl)] for lbl in labels], dtype=int)


def _compute_centroids(X: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    """Calcula perfis médios empíricos por cluster válido (exclui ruído -1)."""
    valid_ids = sorted(int(c) for c in np.unique(labels) if c != -1)
    if not valid_ids:
        return None
    return np.vstack([X[labels == c].mean(axis=0) for c in valid_ids])


def _counts_by_cluster(labels: np.ndarray) -> dict[int, int]:
    """Contagem exata de observações por rótulo (incluindo -1 se existir)."""
    return {int(cid): int((labels == cid).sum()) for cid in sorted(int(c) for c in np.unique(labels))}


def run_clustering(
    prepared: PreparedClusteringData,
    *,
    algorithm: str = "kmeans",
    n_clusters: int = DEFAULT_K,
    eps: float = DEFAULT_DBSCAN_EPS,
    min_samples: int = DEFAULT_DBSCAN_MIN_SAMPLES,
    linkage_method: str = DEFAULT_HIERARCHICAL_LINKAGE,
    metric: str = DEFAULT_HIERARCHICAL_METRIC,
    covariance_type: str = DEFAULT_GMM_COVARIANCE,
    affinity: str = DEFAULT_SPECTRAL_AFFINITY,
    n_neighbors: int = DEFAULT_SPECTRAL_N_NEIGHBORS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ClusteringResult:
    """Executa o algoritmo selecionado sobre `PreparedClusteringData` com diagnósticos completos."""
    X_scaled = prepared.X_scaled
    X_raw = prepared.X_raw
    n_samples, n_features = X_scaled.shape
    req_k = max(2, int(n_clusters))
    warnings_list: list[str] = list(prepared.prep_warnings)
    limitations: list[str] = []

    if n_samples < 2:
        labels = np.full(n_samples, -1, dtype=int)
        limitations.append(f"Amostra insuficiente (N={n_samples}): clustering requer ao menos 2 observações.")
        return ClusteringResult(
            algorithm=algorithm,
            labels=labels,
            n_clusters_found=0,
            n_noise=n_samples,
            silhouette=None,
            status="inapplicable",
            applicable=False,
            unit=prepared.unit_of_analysis,
            variables=list(prepared.features),
            n_total=n_samples,
            n_valid=n_samples,
            grouped_count=0,
            coverage_pct=0.0,
            eval_universe="unavailable",
            warnings_list=warnings_list,
            limitations=limitations,
        )

    n_distinct = len(np.unique(X_scaled, axis=0))
    eff_k = max(2, min(req_k, n_distinct)) if n_distinct >= 2 else 1
    if algorithm != "dbscan" and eff_k != req_k:
        warnings_list.append(
            f"K solicitado ({req_k}) excede pontos distintos ({n_distinct}); ajustado para K = {eff_k}."
        )

    extra_metrics: dict[str, float | int | str | bool] = {}
    requested_params: dict[str, object] = {}
    effective_params: dict[str, object] = {}
    convergence: dict[str, object] = {}
    n_free_params: int | None = None
    core_count: int | None = None
    border_count: int | None = None
    empirical_note = ""

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")

        if algorithm == "hierarchical":
            eff_linkage, eff_metric, compat_warns = resolve_hierarchical_compatibility(linkage_method, metric)
            warnings_list.extend(compat_warns)
            requested_params = {"n_clusters": req_k, "linkage": linkage_method, "metric": metric}
            effective_params = {"n_clusters": eff_k, "linkage": eff_linkage, "metric": eff_metric}
            model = AgglomerativeClustering(n_clusters=eff_k, linkage=eff_linkage, metric=eff_metric)
            raw_labels = model.fit_predict(X_scaled)
            extra_metrics = {"n_leaves": int(getattr(model, "n_leaves_", n_samples)), "linkage": eff_linkage}
            empirical_note = (
                "Perfis médios dos clusters obtidos de forma empírica pós-agrupamento "
                "(AgglomerativeClustering não otimiza centroides durante as fusões)."
            )

        elif algorithm == "dbscan":
            eff_eps = float(eps)
            eff_min = int(min_samples)
            requested_params = {"eps": eff_eps, "min_samples": eff_min, "metric": DEFAULT_DBSCAN_METRIC}
            effective_params = dict(requested_params)
            if eff_min > n_samples:
                limitations.append(
                    f"min_samples ({eff_min}) excede o total de observações (N={n_samples}); "
                    "nenhuma observação atinge densidade central."
                )
            model = DBSCAN(eps=eff_eps, min_samples=eff_min, metric=DEFAULT_DBSCAN_METRIC)
            raw_labels = model.fit_predict(X_scaled)
            core_count = int(len(model.core_sample_indices_))
            grouped_raw = int((raw_labels != -1).sum())
            border_count = max(0, grouped_raw - core_count)
            extra_metrics = {
                "core_points": core_count,
                "border_points": border_count,
                "noise_points": int((raw_labels == -1).sum()),
            }

        elif algorithm == "gmm":
            eff_cov = covariance_type if covariance_type in VALID_GMM_COVARIANCES else DEFAULT_GMM_COVARIANCE
            requested_params = {
                "n_components": req_k,
                "covariance_type": covariance_type,
                "n_init": DEFAULT_GMM_N_INIT,
                "random_state": random_state,
            }
            effective_params = {
                "n_components": eff_k,
                "covariance_type": eff_cov,
                "n_init": DEFAULT_GMM_N_INIT,
                "random_state": random_state,
            }
            model = GaussianMixture(
                n_components=eff_k,
                covariance_type=eff_cov,
                n_init=DEFAULT_GMM_N_INIT,
                reg_covar=1e-5,
                random_state=random_state,
            )
            raw_labels = model.fit_predict(X_scaled)
            probs = model.predict_proba(X_scaled)
            n_free_params = compute_gmm_free_parameters(eff_k, n_features, eff_cov)
            params_ratio = round(n_free_params / max(1, n_samples), 2)
            converged = bool(model.converged_)
            n_iter = int(model.n_iter_)
            bic_val = round(float(model.bic(X_scaled)), 2)
            aic_val = round(float(model.aic(X_scaled)), 2)
            ll_val = round(float(model.lower_bound_), 4)
            mean_post = round(float(probs.max(axis=1).mean()), 4)
            convergence = {
                "converged": converged,
                "n_iter": n_iter,
                "lower_bound": ll_val,
                "mean_max_posterior": mean_post,
            }
            extra_metrics = {
                "bic": bic_val,
                "aic": aic_val,
                "log_likelihood": ll_val,
                "n_free_params": n_free_params,
                "params_per_obs": params_ratio,
                "converged": converged,
                "n_iter": n_iter,
                "mean_max_posterior": mean_post,
            }
            if n_free_params >= n_samples:
                limitations.append(
                    f"Risco de sobreparametrização no GMM ({eff_cov}): {n_free_params} parâmetros livres "
                    f"para {n_samples} observações ({params_ratio:.2f} parâmetros/obs)."
                )
            if not converged:
                warnings_list.append("GMM (EM) não atingiu tolerância de convergência dentro de max_iter.")

        elif algorithm == "spectral":
            eff_aff = affinity if affinity in VALID_SPECTRAL_AFFINITIES else DEFAULT_SPECTRAL_AFFINITY
            eff_nn, nn_warns = resolve_spectral_neighbors(n_neighbors, n_samples)
            warnings_list.extend(nn_warns)
            requested_params = {
                "n_clusters": req_k,
                "affinity": affinity,
                "n_neighbors": int(n_neighbors),
                "random_state": random_state,
            }
            effective_params = {
                "n_clusters": eff_k,
                "affinity": eff_aff,
                "n_neighbors": eff_nn if eff_aff == "nearest_neighbors" else None,
                "random_state": random_state,
            }
            sp_kwargs: dict[str, object] = {
                "n_clusters": eff_k,
                "affinity": eff_aff,
                "assign_labels": "kmeans",
                "random_state": random_state,
            }
            if eff_aff == "nearest_neighbors":
                sp_kwargs["n_neighbors"] = eff_nn
            model = SpectralClustering(**sp_kwargs)
            raw_labels = model.fit_predict(X_scaled)
            extra_metrics = {
                "affinity": eff_aff,
                "n_neighbors": eff_nn if eff_aff == "nearest_neighbors" else "RBF",
            }
            convergence = {"assign_labels": "kmeans", "random_state": random_state}

        else:
            algorithm = "kmeans"
            requested_params = {
                "n_clusters": req_k,
                "init": DEFAULT_KMEANS_INIT,
                "n_init": DEFAULT_KMEANS_N_INIT,
                "random_state": random_state,
            }
            effective_params = {
                "n_clusters": eff_k,
                "init": DEFAULT_KMEANS_INIT,
                "n_init": DEFAULT_KMEANS_N_INIT,
                "random_state": random_state,
            }
            model = KMeans(
                n_clusters=eff_k,
                init=DEFAULT_KMEANS_INIT,
                n_init=DEFAULT_KMEANS_N_INIT,
                random_state=random_state,
            )
            raw_labels = model.fit_predict(X_scaled)
            inertia_val = round(float(model.inertia_), 2)
            n_iter = int(model.n_iter_)
            convergence = {
                "converged": True,
                "n_iter": n_iter,
                "n_init": DEFAULT_KMEANS_N_INIT,
                "note": "K-Means++ reduz risco de mínimos locais ruins, mas não garante ótimo global.",
            }
            extra_metrics = {"inertia_wcss": inertia_val, "n_iter": n_iter}

    for w in caught_warnings:
        msg = str(w.message).strip()
        if msg and msg not in warnings_list:
            warnings_list.append(msg)

    labels = _reorder_labels_by_pts(raw_labels, X_raw, prepared.features)
    ev = evaluate_clustering_partition(X_scaled, labels)

    if ev.n_valid_clusters == 0:
        status = "degenerate"
        limitations.append("Todos os registros ficaram sem agrupamento válido (100% ruído).")
    elif ev.n_valid_clusters < 2:
        status = "degenerate"
        limitations.append(
            f"Apenas {ev.n_valid_clusters} cluster válido formado: Silhouette/Davies-Bouldin/Calinski-Harabasz indisponíveis."
        )
    elif algorithm != "dbscan" and ev.n_valid_clusters < eff_k:
        status = "degenerate"
        limitations.append(
            f"O algoritmo formou {ev.n_valid_clusters} clusters não vazios abaixo de K = {eff_k}."
        )
    elif ev.coverage_pct < 100.0:
        status = "ok"
        limitations.append(
            f"Partição parcial do {algorithm.upper()}: {ev.noise_count} observação(ões) ({100.0 - ev.coverage_pct:.1f}%) "
            "marcada(s) como ruído (-1) e excluída(s) do Silhouette."
        )
    else:
        status = "ok"

    return ClusteringResult(
        algorithm=algorithm,
        labels=labels,
        n_clusters_found=ev.n_valid_clusters,
        n_noise=ev.noise_count,
        silhouette=ev.silhouette,
        centers_scaled=_compute_centroids(X_scaled, labels),
        centers_raw=_compute_centroids(X_raw, labels),
        extra_metrics=extra_metrics,
        hyperparameters=dict(effective_params),
        status=status,
        applicable=True,
        unit=prepared.unit_of_analysis,
        variables=list(prepared.features),
        n_total=ev.n_total,
        n_valid=n_samples,
        grouped_count=ev.grouped_count,
        coverage_pct=ev.coverage_pct,
        eval_universe=ev.eval_universe,
        n_eval=ev.n_eval,
        n_excluded_eval=ev.n_excluded_eval,
        eval_pct=ev.eval_pct,
        silhouette_label=ev.silhouette_label,
        davies_bouldin=ev.davies_bouldin,
        calinski_harabasz=ev.calinski_harabasz,
        core_count=core_count,
        border_count=border_count,
        requested_params=requested_params,
        effective_params=effective_params,
        cluster_counts=_counts_by_cluster(labels),
        convergence=convergence,
        n_free_params=n_free_params,
        warnings_list=warnings_list,
        limitations=limitations,
        empirical_centers_note=empirical_note,
    )


def compute_hierarchical_linkage(
    prepared: PreparedClusteringData,
    *,
    linkage_method: str = DEFAULT_HIERARCHICAL_LINKAGE,
    metric: str = DEFAULT_HIERARCHICAL_METRIC,
) -> np.ndarray:
    """Calcula a matriz de linkage validando compatibilidade para renderização do dendrograma."""
    eff_linkage, eff_metric, _ = resolve_hierarchical_compatibility(linkage_method, metric)
    return linkage(prepared.X_scaled, method=eff_linkage, metric=eff_metric)
