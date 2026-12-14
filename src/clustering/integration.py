"""
integration.py
==============
Integração analítica entre Projeto 1 e Projeto 2 + concordância entre partições (ARI)
e documentação metodológica da dimensão temporal:
    * Estatísticas descritivas complementares (CV%, IQR, assimetria) sem alterar X
    * Contrastes de regularidade entre equipes no mesmo cluster (Parte 3)
    * Comparação entre outliers do Projeto 1 e ruído (-1) do DBSCAN
    * Matriz de concordância Adjusted Rand Index (ARI) invariante à permutação
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.data_prep import TEAM_COL
from src.outlier_detection import analyze_ecod, analyze_iqr
from src.stats_comparative import build_summary_matrices, compute_team_variable_grid

from .algorithms import ClusteringResult, run_clustering
from .config import (
    DEFAULT_DBSCAN_EPS,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    DEFAULT_GMM_COVARIANCE,
    DEFAULT_HIERARCHICAL_LINKAGE,
    DEFAULT_HIERARCHICAL_METRIC,
    DEFAULT_K,
    DEFAULT_SPECTRAL_AFFINITY,
    DEFAULT_SPECTRAL_N_NEIGHBORS,
)
from .preprocessing import PreparedClusteringData
from .registry import ALGORITHM_REGISTRY


def integrate_project1_context(
    full_df: pd.DataFrame,
    prepared: PreparedClusteringData,
    result: ClusteringResult,
) -> dict:
    """Reutiliza medidas descritivas (CV, IQR) e detectores (IQR/ECOD) sem incorporá-los à matriz X."""
    teams = sorted(prepared.work_df[TEAM_COL].dropna().unique().tolist()) if TEAM_COL in prepared.work_df.columns else []
    features = prepared.features

    regularity_contrasts: list[dict] = []
    team_cv_pts: dict[str, float | None] = {}
    team_iqr_pts: dict[str, float | None] = {}

    if teams:
        grid = compute_team_variable_grid(full_df, teams, features)
        for t in teams:
            team_cv_pts[t] = grid["PTS"][t].get("cv_pct") if "PTS" in grid else None
            team_iqr_pts[t] = grid["PTS"][t].get("iqr") if "PTS" in grid else None

        # Identifica contrastes de regularidade entre equipes alocadas no mesmo cluster válido
        for cid in sorted(int(c) for c in np.unique(result.labels) if c != -1):
            c_mask = result.labels == cid
            c_teams = sorted(prepared.work_df.loc[c_mask, TEAM_COL].dropna().unique().tolist())
            cvs = [(t, team_cv_pts[t], team_iqr_pts[t]) for t in c_teams if team_cv_pts.get(t) is not None]
            if len(cvs) >= 2:
                cvs.sort(key=lambda item: float(item[1]))
                low_t, high_t = cvs[0], cvs[-1]
                diff_cv = round(float(high_t[1]) - float(low_t[1]), 2)
                if diff_cv >= 1.0:
                    regularity_contrasts.append({
                        "cluster_name": f"Cluster {cid + 1}",
                        "low_cv_team": low_t[0],
                        "low_cv_pct": low_t[1],
                        "low_iqr": low_t[2],
                        "high_cv_team": high_t[0],
                        "high_cv_pct": high_t[1],
                        "high_iqr": high_t[2],
                        "cv_gap": diff_cv,
                    })

    # Relação complementar entre outliers (Projeto 1) e ruído DBSCAN (-1)
    outlier_relation: dict = {"available": False}
    if prepared.scope == "selected_teams":
        sub_df = prepared.work_df
        iqr_pts = analyze_iqr(sub_df, "PTS", k=1.5) if "PTS" in sub_df.columns else {"mask": np.zeros(len(sub_df), dtype=bool)}
        ecod_7d = analyze_ecod(sub_df, features, contamination=0.05, scope="multivariate")
        m_iqr = np.asarray(iqr_pts["mask"], dtype=bool)
        m_ecod = np.asarray(ecod_7d["mask"], dtype=bool)
        m_noise = result.labels == -1
        outlier_relation = {
            "available": True,
            "n_pts_iqr": int(m_iqr.sum()),
            "n_ecod_7d": int(m_ecod.sum()),
            "n_dbscan_noise": int(m_noise.sum()),
            "overlap_noise_ecod": int((m_noise & m_ecod).sum()),
            "overlap_noise_iqr": int((m_noise & m_iqr).sum()),
            "note": (
                "Outliers univariados (IQR em PTS), anomalias multivariadas (ECOD 7D) e ruído do DBSCAN (-1) "
                "operam sob definições matemáticas e hiperparâmetros distintos. Os outliers do Projeto 1 foram "
                "preservados integralmente na matriz de clustering para não distorcer a amostra."
            ),
        }

    # Resumo compacto das matrizes CV/IQR para equipes do recorte
    cv_summary_rows: list[dict] = []
    if teams:
        sample_teams = teams[:8] if len(teams) > 8 else teams
        grid_sub = compute_team_variable_grid(full_df, sample_teams, ["PTS", "REB"])
        mats = build_summary_matrices(grid_sub, sample_teams, ["PTS", "REB"])
        cv_summary_rows = mats.get("cv", [])

    return {
        "regularity_contrasts": regularity_contrasts[:4],
        "outlier_relation": outlier_relation,
        "cv_summary_rows": cv_summary_rows,
        "method_note": (
            "As estatísticas descritivas (CV%, IQR e G₁, com ddof = 1) e detectores do Projeto 1 enriquecem "
            "a leitura dos clusters sem integrar a matriz X de 7 variáveis padronizadas do Projeto 2."
        ),
    }


def compute_algorithms_ari_matrix(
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
    """Calcula concordância par a par via Adjusted Rand Index (invariante à permutação de rótulos)."""
    algo_keys = list(ALGORITHM_REGISTRY.keys())
    labels_map: dict[str, np.ndarray] = {}
    for key in algo_keys:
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
        labels_map[key] = res.labels

    n_total = len(prepared.X_scaled)
    rows: list[dict] = []
    for ka in algo_keys:
        cells = []
        for kb in algo_keys:
            ari = round(float(adjusted_rand_score(labels_map[ka], labels_map[kb])), 4) if n_total >= 2 else None
            cells.append({"key": kb, "ari": ari})
        rows.append({"key": ka, "name": ALGORITHM_REGISTRY[ka].short_name, "cells": cells})

    # Universo comum excluindo ruído do DBSCAN quando existir
    non_noise_mask = np.ones(n_total, dtype=bool)
    has_noise = False
    for lbl in labels_map.values():
        if bool((lbl == -1).any()):
            has_noise = True
        non_noise_mask &= (lbl != -1)

    common_ari_note = ""
    if has_noise and int(non_noise_mask.sum()) >= 3:
        n_com = int(non_noise_mask.sum())
        common_ari_note = (
            f"O ARI global acima trata o ruído (-1) do DBSCAN como categoria própria em N={n_total}; "
            f"sobre o subconjunto agrupado comum ({n_com}/{n_total}), K-Means × Hierárquico = "
            f"{adjusted_rand_score(labels_map['kmeans'][non_noise_mask], labels_map['hierarchical'][non_noise_mask]):.4f} "
            f"e K-Means × DBSCAN = {adjusted_rand_score(labels_map['kmeans'][non_noise_mask], labels_map['dbscan'][non_noise_mask]):.4f}."
        )

    return {
        "algo_keys": algo_keys,
        "algo_names": [ALGORITHM_REGISTRY[k].short_name for k in algo_keys],
        "rows": rows,
        "has_noise": has_noise,
        "common_ari_note": common_ari_note,
        "note": (
            "O ARI ([-0,5, +1,0]) mede concordância entre partições de forma invariante à numeração arbitrária "
            "dos clusters. Concordância alta indica partições estruturais parecidas, não validação externa."
        ),
    }


def summarize_temporal_methodology(full_df: pd.DataFrame, prepared: PreparedClusteringData, result: ClusteringResult) -> dict:
    """Documenta unidade temporal, contagem mensal por cluster e regra de agregação na Parte 3."""
    if prepared.scope == "all_teams":
        lbl_map = {
            row[TEAM_COL]: ("Ruído (-1)" if int(lbl) == -1 else f"Cluster {int(lbl) + 1}")
            for (_, row), lbl in zip(prepared.work_df.iterrows(), result.labels)
        }
        src = full_df.copy()
        src["Cluster"] = src[TEAM_COL].map(lbl_map)
        src = src.dropna(subset=["Cluster"])
    else:
        src = prepared.work_df.copy()
        src["Cluster"] = [("Ruído (-1)" if int(c) == -1 else f"Cluster {int(c) + 1}") for c in result.labels]

    months_rows: list[dict] = []
    if "GAME_DATE" in src.columns:
        dates = pd.to_datetime(src["GAME_DATE"], errors="coerce")
        src = src.loc[dates.notna()].copy()
        src["MONTH"] = dates.loc[dates.notna()].dt.to_period("M").astype(str)
        for m_val, grp in src.groupby("MONTH"):
            counts = grp["Cluster"].value_counts().to_dict()
            months_rows.append({"month": m_val, "total_obs": int(len(grp)), "cluster_counts": counts})
        months_rows.sort(key=lambda item: item["month"])

    date_min = months_rows[0]["month"] if months_rows else "N/D"
    date_max = months_rows[-1]["month"] if months_rows else "N/D"
    if prepared.scope == "all_teams":
        explanation = (
            f"Na Parte 3, os clusters são ajustados uma única vez sobre as médias globais das 30 equipes "
            f"no período observado ({date_min} a {date_max}). O gráfico recupera as observações equipe-partida originais "
            "para acompanhar a média mensal ponderada pelo número de jogos no mês; trata-se de rastreio retrospectivo "
            "(não reclusterização mensal nem previsão)."
        )
    else:
        explanation = (
            f"Nas Partes 1 e 2, cada ponto mensal representa a média das observações equipe-partida associadas ao cluster "
            f"naquele mês ({date_min} a {date_max}). Rótulos numéricos de cluster não são ordinais (mudanças mensais "
            "de proporção refletem frequência de partidas de perfil distinto e calendário desigual)."
        )

    return {
        "period_start": date_min,
        "period_end": date_max,
        "months": months_rows,
        "explanation": explanation,
    }


__all__ = [
    "compute_algorithms_ari_matrix",
    "integrate_project1_context",
    "summarize_temporal_methodology",
]
