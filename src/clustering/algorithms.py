"""
algorithms.py
=============
Execução uniforme dos 5 algoritmos de clustering (K-Means, Hierarchical, DBSCAN, GMM, Spectral).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from .preprocessing import PreparedClusteringData


@dataclass
class ClusteringResult:
    """Resultado padronizado de qualquer algoritmo de clustering."""

    algorithm: str
    labels: np.ndarray
    n_clusters_found: int
    n_noise: int
    silhouette: float | None
    centers_scaled: np.ndarray | None = None
    centers_raw: np.ndarray | None = None
    extra_metrics: dict[str, float | int | str] = field(default_factory=dict)
    hyperparameters: dict[str, object] = field(default_factory=dict)


def _safe_silhouette(X_scaled: np.ndarray, labels: np.ndarray) -> float | None:
    """Calcula Silhouette Score ignorando ruído (-1) do DBSCAN e protegendo casos degenerados."""
    valid_mask = labels != -1
    if valid_mask.sum() < 3:
        return None
    valid_labels = labels[valid_mask]
    unique_labels = np.unique(valid_labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(valid_labels):
        return None
    return round(float(silhouette_score(X_scaled[valid_mask], valid_labels)), 4)


def _reorder_labels_by_pts(labels: np.ndarray, X_raw: np.ndarray, features: list[str]) -> np.ndarray:
    """Ordena rótulos não-negativos de forma determinística (maior -> menor média de PTS) para estabilidade visual."""
    pts_idx = features.index("PTS") if "PTS" in features else 0
    valid_ids = [int(c) for c in np.unique(labels) if c != -1]
    if not valid_ids:
        return labels
    ordered = sorted(valid_ids, key=lambda c: float(X_raw[labels == c, pts_idx].mean()), reverse=True)
    mapping = {old_id: new_id for new_id, old_id in enumerate(ordered)}
    mapping[-1] = -1
    return np.array([mapping[int(lbl)] for lbl in labels], dtype=int)


def _compute_centroids(X: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    """Calcula os centroides médios para cada cluster válido (exclui ruído -1)."""
    valid_ids = sorted(int(c) for c in np.unique(labels) if c != -1)
    if not valid_ids:
        return None
    return np.vstack([X[labels == c].mean(axis=0) for c in valid_ids])


def run_clustering(
    prepared: PreparedClusteringData,
    *,
    algorithm: str = "kmeans",
    n_clusters: int = 3,
    eps: float = 1.8,
    min_samples: int = 4,
    random_state: int = 42,
) -> ClusteringResult:
    """Executa o algoritmo selecionado sobre `PreparedClusteringData`."""
    X_scaled = prepared.X_scaled
    X_raw = prepared.X_raw
    n_samples = len(X_scaled)
    k = max(2, min(int(n_clusters), max(2, n_samples - 1)))

    extra_metrics: dict[str, float | int | str] = {}
    hyperparameters: dict[str, object] = {}

    if algorithm == "hierarchical":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        raw_labels = model.fit_predict(X_scaled)
        hyperparameters = {"n_clusters": k, "linkage": "ward", "metric": "euclidean"}

    elif algorithm == "dbscan":
        # Em modo agregado (30 times), usa vizinhança ajustada se o padrão vier muito restrito
        eff_eps = float(eps)
        eff_min = max(2, min(int(min_samples), max(2, n_samples // 3)))
        model = DBSCAN(eps=eff_eps, min_samples=eff_min)
        raw_labels = model.fit_predict(X_scaled)
        hyperparameters = {"eps": eff_eps, "min_samples": eff_min, "metric": "euclidean"}

    elif algorithm == "gmm":
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=5,
            random_state=random_state,
        )
        raw_labels = model.fit_predict(X_scaled)
        extra_metrics = {
            "bic": round(float(model.bic(X_scaled)), 2),
            "aic": round(float(model.aic(X_scaled)), 2),
            "log_likelihood": round(float(model.lower_bound_), 4),
        }
        hyperparameters = {
            "n_components": k,
            "covariance_type": "full",
            "n_init": 5,
            "random_state": random_state,
        }

    elif algorithm == "spectral":
        n_neighbors = max(2, min(10, n_samples - 1))
        model = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=n_neighbors,
            assign_labels="kmeans",
            random_state=random_state,
        )
        raw_labels = model.fit_predict(X_scaled)
        hyperparameters = {
            "n_clusters": k,
            "affinity": "nearest_neighbors",
            "n_neighbors": n_neighbors,
            "random_state": random_state,
        }

    else:
        algorithm = "kmeans"
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            random_state=random_state,
        )
        raw_labels = model.fit_predict(X_scaled)
        extra_metrics = {
            "inertia_wcss": round(float(model.inertia_), 2),
            "n_iter": int(model.n_iter_),
        }
        hyperparameters = {
            "n_clusters": k,
            "init": "k-means++",
            "n_init": 10,
            "random_state": random_state,
        }

    labels = _reorder_labels_by_pts(raw_labels, X_raw, prepared.features)
    n_noise = int((labels == -1).sum())
    n_clusters_found = len([c for c in np.unique(labels) if c != -1])
    silhouette = _safe_silhouette(X_scaled, labels)

    return ClusteringResult(
        algorithm=algorithm,
        labels=labels,
        n_clusters_found=n_clusters_found,
        n_noise=n_noise,
        silhouette=silhouette,
        centers_scaled=_compute_centroids(X_scaled, labels),
        centers_raw=_compute_centroids(X_raw, labels),
        extra_metrics=extra_metrics,
        hyperparameters=hyperparameters,
    )


def compute_hierarchical_linkage(prepared: PreparedClusteringData) -> np.ndarray:
    """Calcula a matriz de linkage (Ward) para renderização do dendrograma."""
    return linkage(prepared.X_scaled, method="ward")

