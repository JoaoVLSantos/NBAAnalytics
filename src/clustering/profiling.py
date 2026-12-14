"""
profiling.py
============
Perfilagem estatística objetiva dos clusters, liderança independente por variável,
indicadores B_k e M_k à origem padronizada e matriz Equipe × Cluster.
"""

from __future__ import annotations

import math

import numpy as np

from src.config import CLUSTER_PALETTE, NOISE_COLOR
from src.data_prep import DATA_DICTIONARY, TEAM_COL

from .algorithms import ClusteringResult
from .comparison import (
    compare_algorithms,
    compare_gmm_covariances,
    compare_k_values,
    compare_spectral_configs,
    explore_dbscan_grid,
)
from .preprocessing import PreparedClusteringData

_TRAIT_CATALOG: dict[str, tuple[str, str]] = {
    "PTS": (
        "Maior Produção Média de Pontos (PTS)",
        "Padrão estatístico caracterizado pela maior média de pontos entre os grupos analisados.",
    ),
    "AST": (
        "Maior Média de Assistências (AST)",
        "Padrão associado a maior volume médio de assistências e circulação coletiva observada.",
    ),
    "REB": (
        "Maior Média de Rebotes Totais (REB)",
        "Padrão com maior contagem média de rebotes totais (defensivos e ofensivos somados).",
    ),
    "FG3M": (
        "Maior Média de Cestas de 3 Pontos (FG3M)",
        "Padrão com maior volume médio de arremessos convertidos de três pontos.",
    ),
    "PF": (
        "Maior Frequência Média de Faltas (PF)",
        "Padrão com maior média de faltas pessoais registradas (não indica qualidade defensiva).",
    ),
    "STL": (
        "Maior Média de Roubos de Bola (STL)",
        "Padrão caracterizado por maior frequência observada em roubos de bola.",
    ),
    "BLK": (
        "Maior Média de Bloqueios (BLK)",
        "Padrão caracterizado por maior frequência média de bloqueios registrados.",
    ),
}


def _classify_cluster_trait(
    z_vec: np.ndarray,
    features: list[str],
    cluster_id: int,
    origin_bk: float,
    max_abs_z: float,
) -> tuple[str, str, str]:
    """Classifica o pico relativo em Z-score usando convenção exploratória explícita."""
    if cluster_id == -1:
        return (
            "Ruído / Fora de Estruturas Densas (-1 · DBSCAN)",
            "Observações não incorporadas às regiões de densidade identificadas na configuração selecionada.",
            "atypical",
        )

    max_idx = int(np.argmax(z_vec))
    max_var = features[max_idx]
    max_z = float(z_vec[max_idx])

    # Convenção exploratória: proximidade moderada sem desvios pronunciados em nenhuma das 7 dimensões
    if origin_bk < 0.75 and max_abs_z < 0.45:
        return (
            f"Próximo ao Perfil Médio (convenção B_k = {origin_bk:.2f})",
            f"Menores desvios em torno do centroide global (B_k={origin_bk:.2f}, M_k={max_abs_z:.2f}σ; não implica equilíbrio tático).",
            "balanced",
        )

    title, desc = _TRAIT_CATALOG.get(
        max_var,
        ("Perfil Estatístico Distinto", "Combinação específica de médias nas 7 variáveis analisadas."),
    )
    return title, f"{desc} Maior Z-score positivo em {max_var} ({max_z:+.2f}σ; B_k={origin_bk:.2f}).", max_var.lower()


def profile_clusters(prepared: PreparedClusteringData, result: ClusteringResult) -> list[dict]:
    """Constrói perfis descritivos com média, mediana, dispersão interna, Z-scores, B_k e M_k."""
    df_tagged = prepared.work_df.copy()
    df_tagged["_cluster"] = result.labels
    features = prepared.features
    n_total = len(df_tagged) or 1
    sample_means = prepared.X_raw.mean(axis=0)

    unique_ids = sorted(int(c) for c in np.unique(result.labels) if c != -1)
    if -1 in result.labels:
        unique_ids.append(-1)

    profiles: list[dict] = []
    valid_bks: list[tuple[int, float]] = []

    for cid in unique_ids:
        mask_arr = result.labels == cid
        sub_raw = prepared.X_raw[mask_arr]
        sub_scaled = prepared.X_scaled[mask_arr]
        n_c = int(mask_arr.sum())

        raw_mean_vec = sub_raw.mean(axis=0)
        raw_median_vec = np.median(sub_raw, axis=0)
        raw_std_vec = np.std(sub_raw, axis=0, ddof=1) if n_c > 1 else np.zeros(len(features))
        z_mean_vec = sub_scaled.mean(axis=0)

        origin_bk = float(math.sqrt(float(np.sum(z_mean_vec ** 2))))
        max_abs_z = float(np.max(np.abs(z_mean_vec))) if len(z_mean_vec) else 0.0

        means = {col: round(float(raw_mean_vec[idx]), 2) for idx, col in enumerate(features)}
        means_exact = {col: float(raw_mean_vec[idx]) for idx, col in enumerate(features)}
        medians = {col: round(float(raw_median_vec[idx]), 2) for idx, col in enumerate(features)}
        stds = {col: round(float(raw_std_vec[idx]), 2) for idx, col in enumerate(features)}
        deltas_mean = {col: round(float(raw_mean_vec[idx] - sample_means[idx]), 2) for idx, col in enumerate(features)}
        z_means = {col: round(float(z_mean_vec[idx]), 3) for idx, col in enumerate(features)}

        max_idx = int(np.argmax(z_mean_vec))
        trait_title, trait_desc, badge_key = _classify_cluster_trait(z_mean_vec, features, cid, origin_bk, max_abs_z)
        display_name = "Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}"
        color = NOISE_COLOR if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]

        teams_list: list[str] = []
        if TEAM_COL in df_tagged.columns:
            teams_list = sorted(df_tagged.loc[mask_arr, TEAM_COL].dropna().unique().tolist())

        if cid != -1:
            valid_bks.append((cid, origin_bk))

        profiles.append({
            "cluster_id": cid,
            "display_name": display_name,
            "trait_title": trait_title,
            "trait_desc": trait_desc,
            "badge_key": badge_key,
            "color": color,
            "count": n_c,
            "pct": round(float(n_c) / n_total * 100.0, 2),
            "means": means,
            "means_exact": means_exact,
            "medians": medians,
            "stds": stds,
            "deltas_mean": deltas_mean,
            "z_means": z_means,
            "origin_distance_bk": round(origin_bk, 4),
            "origin_distance_bk_exact": origin_bk,
            "max_abs_z_mk": round(max_abs_z, 4),
            "is_closest_to_origin": False,
            "dominant_var": features[max_idx] if cid != -1 else None,
            "dominant_z": round(float(z_mean_vec[max_idx]), 3),
            "teams": teams_list,
        })

    if valid_bks:
        closest_cid = min(valid_bks, key=lambda item: item[1])[0]
        for prof in profiles:
            if prof["cluster_id"] == closest_cid:
                prof["is_closest_to_origin"] = True

    return profiles


def compute_origin_proximity_summary(profiles: list[dict]) -> dict:
    """Ordena clusters válidos por B_k = sqrt(sum(c_kj^2)) e expõe M_k = max |c_kj|."""
    valid = [p for p in profiles if p["cluster_id"] != -1]
    ordered = sorted(valid, key=lambda p: p["origin_distance_bk_exact"])
    return {
        "rows": [
            {
                "cluster_id": p["cluster_id"],
                "display_name": p["display_name"],
                "color": p["color"],
                "count": p["count"],
                "origin_distance_bk": p["origin_distance_bk"],
                "max_abs_z_mk": p["max_abs_z_mk"],
                "dominant_var": p["dominant_var"],
                "dominant_z": p["dominant_z"],
                "is_closest": p["is_closest_to_origin"],
            }
            for p in ordered
        ],
        "closest": ordered[0] if ordered else None,
        "farthest": ordered[-1] if ordered else None,
        "note": (
            "B_k = √(∑ c_kj²) mede a distância ao centroide global padronizado (0) e M_k = max_j |c_kj| revela o maior afastamento "
            "dimensional. Proximidade relativa à média da amostra não comprova equilíbrio tático; não há remoção por testes post-hoc."
        ),
    }


def compute_feature_leaders(prepared: PreparedClusteringData, result: ClusteringResult) -> dict:
    """Identifica líderes por variável em precisão total, com magnitude de diferença e tratamento de empates."""
    valid_ids = sorted(int(c) for c in np.unique(result.labels) if c != -1)
    if not valid_ids:
        return {"leaders": [], "noise_excluded": result.n_noise}

    features = prepared.features
    leaders: list[dict] = []
    for f_idx, col in enumerate(features):
        col_means = [
            (
                cid,
                f"Cluster {cid + 1}",
                float(prepared.X_raw[result.labels == cid, f_idx].mean()),
                float(prepared.X_scaled[result.labels == cid, f_idx].mean()),
            )
            for cid in valid_ids
        ]
        col_means.sort(key=lambda item: item[2], reverse=True)
        best_val = col_means[0][2]
        best_z = col_means[0][3]
        tied = [item for item in col_means if abs(item[2] - best_val) <= 1e-12]
        runner = next((item for item in col_means if abs(item[2] - best_val) > 1e-12), None)

        pct_gap = None
        if runner and abs(runner[2]) > 1e-9:
            pct_gap = round((best_val - runner[2]) / abs(runner[2]) * 100.0, 1)

        meta = DATA_DICTIONARY.get(col, {})
        leaders.append({
            "variable": col,
            "label": meta.get("label", col),
            "unit": meta.get("unit", "unid."),
            "leader_clusters": [item[0] for item in tied],
            "leader_names": " = ".join(item[1] for item in tied),
            "is_tie": len(tied) > 1,
            "best_value": round(best_val, 2),
            "best_z": round(best_z, 3),
            "runner_up_name": runner[1] if runner else "—",
            "runner_up_value": round(runner[2], 2) if runner else None,
            "gap": round(best_val - runner[2], 2) if runner else None,
            "z_gap": round(best_z - runner[3], 3) if runner else None,
            "pct_gap": pct_gap,
        })

    return {"leaders": leaders, "noise_excluded": result.n_noise}


def compute_team_cluster_matrix(prepared: PreparedClusteringData, result: ClusteringResult) -> dict:
    """Constrói matriz Equipe × Cluster com contagens exatas n_{t,k} e proporções p_{t,k}."""
    df_w = prepared.work_df
    if TEAM_COL not in df_w.columns:
        return {"columns": [], "rows": [], "totals": {}, "has_noise": False, "scope": prepared.scope}

    cluster_ids = sorted(int(c) for c in np.unique(result.labels) if c != -1)
    has_noise = -1 in result.labels
    all_cids = cluster_ids + ([-1] if has_noise else [])
    columns = [
        {
            "cluster_id": cid,
            "name": "Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}",
            "color": NOISE_COLOR if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
        }
        for cid in all_cids
    ]

    teams = sorted(df_w[TEAM_COL].dropna().unique().tolist())
    rows: list[dict] = []
    totals_by_cid = {cid: 0 for cid in all_cids}
    total_obs = 0

    for team in teams:
        t_mask = (df_w[TEAM_COL] == team).to_numpy()
        t_labels = result.labels[t_mask]
        n_t = int(len(t_labels))
        total_obs += n_t
        counts = {cid: int((t_labels == cid).sum()) for cid in all_cids}
        for cid in all_cids:
            totals_by_cid[cid] += counts[cid]
        pcts = {cid: round(100.0 * counts[cid] / n_t, 1) if n_t > 0 else 0.0 for cid in all_cids}
        grouped_t = n_t - counts.get(-1, 0)
        grouped_pcts = {
            cid: round(100.0 * counts[cid] / grouped_t, 1) if (cid != -1 and grouped_t > 0) else None
            for cid in cluster_ids
        }
        rows.append({
            "team": team,
            "total": n_t,
            "grouped_total": grouped_t,
            "counts": counts,
            "pcts": pcts,
            "grouped_pcts": grouped_pcts,
            "n_games": int(df_w.loc[t_mask, "N_GAMES"].iloc[0]) if "N_GAMES" in df_w.columns else n_t,
        })

    totals_pcts = {
        cid: round(100.0 * totals_by_cid[cid] / total_obs, 1) if total_obs > 0 else 0.0
        for cid in all_cids
    }
    return {
        "scope": prepared.scope,
        "columns": columns,
        "rows": rows,
        "totals": {"total": total_obs, "counts": totals_by_cid, "pcts": totals_pcts},
        "has_noise": has_noise,
    }


def answer_basketball_questions(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    profiles: list[dict],
    leaders_summary: dict | None = None,
    origin_summary: dict | None = None,
    team_matrix: dict | None = None,
    team_similarity: dict | None = None,
    pts_ast_reb_pts: dict | None = None,
    sil_diagnostics: dict | None = None,
) -> list[dict[str, object]]:
    """Wrapper retrocompatível delegando às respostas estruturadas de `questions.py`."""
    from .interpretation import (
        compute_pts_ast_and_reb_pts_analysis,
        compute_silhouette_diagnostics,
        compute_team_distribution_similarity,
    )
    from .questions import build_guiding_questions

    leaders = leaders_summary or compute_feature_leaders(prepared, result)
    origin = origin_summary or compute_origin_proximity_summary(profiles)
    matrix = team_matrix or compute_team_cluster_matrix(prepared, result)
    sim = team_similarity or compute_team_distribution_similarity(matrix)
    pts_reb = pts_ast_reb_pts or compute_pts_ast_and_reb_pts_analysis(prepared.work_df, prepared, result)
    sil_diag = sil_diagnostics or compute_silhouette_diagnostics(prepared, result)
    return build_guiding_questions(
        prepared,
        result,
        profiles,
        leaders_summary=leaders,
        origin_summary=origin,
        team_matrix=matrix,
        team_similarity=sim,
        pts_ast_reb_pts=pts_reb,
        sil_diagnostics=sil_diag,
    )


__all__ = [
    "answer_basketball_questions",
    "compare_algorithms",
    "compare_gmm_covariances",
    "compare_k_values",
    "compare_spectral_configs",
    "compute_feature_leaders",
    "compute_origin_proximity_summary",
    "compute_team_cluster_matrix",
    "explore_dbscan_grid",
    "profile_clusters",
]
