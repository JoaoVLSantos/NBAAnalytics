"""
interpretation.py
=================
Diagnósticos matemáticos complementares para fundamentação científica da Etapa 6:
    * Distribuição individual de Silhouette por observação e por cluster
    * Caracterização separada de observações marcadas como ruído (-1) no DBSCAN
    * Distância de variação total D_TV(P, Q) entre distribuições das equipes
    * Associação PTS × AST (Pearson r e Spearman rho) e quadrantes REB × PTS
    * Entropia posterior H_i e incerteza de atribuição do GMM
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import silhouette_samples
from sklearn.mixture import GaussianMixture

from src.config import CLUSTER_PALETTE, NOISE_COLOR
from src.data_prep import TEAM_COL

from .algorithms import ClusteringResult
from .preprocessing import PreparedClusteringData


def compute_silhouette_diagnostics(prepared: PreparedClusteringData, result: ClusteringResult) -> dict:
    """Calcula Silhouette individual por observação e por cluster sobre o universo válido."""
    labels = result.labels
    valid_mask = labels != -1
    X_eval = prepared.X_scaled[valid_mask]
    labels_eval = labels[valid_mask]
    n_eval = len(labels_eval)
    unique_valid = sorted(int(c) for c in np.unique(labels_eval)) if n_eval > 0 else []

    if n_eval < 3 or len(unique_valid) < 2 or len(unique_valid) >= n_eval:
        return {
            "available": False,
            "eval_universe": result.eval_universe,
            "n_eval": n_eval,
            "n_excluded": result.n_noise,
            "per_cluster": [],
            "negative_count": 0,
            "negative_pct": 0.0,
            "highest_overlap_cluster": None,
            "note": (
                "Análise por observação indisponível: requer ao menos 2 clusters válidos e N_eval >= 3 "
                "(e menor que o total de pontos avaliados)."
            ),
        }

    samples = silhouette_samples(X_eval, labels_eval)
    neg_count = int((samples < 0.0).sum())
    neg_pct = round(100.0 * neg_count / n_eval, 1)

    per_cluster: list[dict] = []
    for cid in unique_valid:
        c_mask = labels_eval == cid
        c_vals = samples[c_mask]
        c_neg = int((c_vals < 0.0).sum())
        per_cluster.append({
            "cluster_id": cid,
            "display_name": f"Cluster {cid + 1}",
            "color": CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
            "n_eval": int(c_mask.sum()),
            "mean_sil": round(float(c_vals.mean()), 4),
            "median_sil": round(float(np.median(c_vals)), 4),
            "min_sil": round(float(c_vals.min()), 4),
            "max_sil": round(float(c_vals.max()), 4),
            "neg_count": c_neg,
            "neg_pct": round(100.0 * c_neg / len(c_vals), 1),
        })

    highest_overlap = min(per_cluster, key=lambda item: item["mean_sil"]) if per_cluster else None
    excluded_note = (
        f" Avaliado exclusivamente nos {n_eval} registros agrupados ({result.n_noise} ruídos excluídos)."
        if result.n_noise > 0
        else f" Avaliado em 100% da amostra (N = {n_eval})."
    )
    return {
        "available": True,
        "eval_universe": result.eval_universe,
        "n_eval": n_eval,
        "n_excluded": result.n_noise,
        "mean_sil": round(float(samples.mean()), 4),
        "median_sil": round(float(np.median(samples)), 4),
        "min_sil": round(float(samples.min()), 4),
        "max_sil": round(float(samples.max()), 4),
        "negative_count": neg_count,
        "negative_pct": neg_pct,
        "per_cluster": per_cluster,
        "highest_overlap_cluster": highest_overlap,
        "note": (
            f"{neg_count}/{n_eval} observações ({neg_pct:.1f}%) apresentaram coeficiente s_i < 0 "
            "(mais próximas geometricamente do centroide/vizinhança de outro cluster). Em clustering não "
            "supervisionado isso não significa 'erro de classificação', mas sobreposição no espaço 7D."
            + excluded_note
        ),
    }


def summarize_noise_observations(prepared: PreparedClusteringData, result: ClusteringResult) -> dict | None:
    """Descreve separadamente observações com rótulo -1 (DBSCAN) sem equipará-las a erro ou cluster."""
    noise_mask = result.labels == -1
    n_noise = int(noise_mask.sum())
    if n_noise == 0:
        return None

    df_noise = prepared.work_df.loc[noise_mask]
    teams = sorted(df_noise[TEAM_COL].dropna().unique().tolist()) if TEAM_COL in df_noise.columns else []
    means_noise = {col: round(float(prepared.X_raw[noise_mask, i].mean()), 2) for i, col in enumerate(prepared.features)}
    stds_noise = {
        col: round(float(np.std(prepared.X_raw[noise_mask, i], ddof=1)), 2) if n_noise > 1 else 0.0
        for i, col in enumerate(prepared.features)
    }
    diffs_z = {col: round(float(prepared.X_scaled[noise_mask, i].mean()), 3) for i, col in enumerate(prepared.features)}
    pct_noise = round(100.0 * n_noise / max(1, len(result.labels)), 1)

    return {
        "count": n_noise,
        "pct": pct_noise,
        "teams": teams,
        "means": means_noise,
        "stds": stds_noise,
        "z_means": diffs_z,
        "statement": (
            f"{n_noise} observação(ões) ({pct_noise:.1f}%) não foram incorporadas às estruturas de densidade "
            "identificadas pelo DBSCAN na configuração selecionada. Rótulo -1 reflete baixa densidade local em 7D, "
            "não dados inválidos nem inferioridade esportiva."
        ),
    }


def compute_team_distribution_similarity(team_matrix: dict) -> dict:
    """Calcula D_TV(P, Q) = 0.5 * sum |p_k - q_k| entre distribuições das equipes (Partes 1 e 2)."""
    rows = team_matrix.get("rows", [])
    cols = team_matrix.get("columns", [])
    if team_matrix.get("scope") != "selected_teams" or len(rows) < 2 or not cols:
        return {"available": False, "pairs": [], "most_similar": None, "most_distinct": None, "note": ""}

    cids = [col["cluster_id"] for col in cols]
    pairs: list[dict] = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            ra, rb = rows[i], rows[j]
            na = max(1, int(ra["total"]))
            nb = max(1, int(rb["total"]))
            dtv = 0.5 * sum(abs(ra["counts"][c] / na - rb["counts"][c] / nb) for c in cids)
            pairs.append({
                "team_a": ra["team"],
                "team_b": rb["team"],
                "d_tv": round(float(dtv), 4),
                "similarity_pct": round((1.0 - float(dtv)) * 100.0, 1),
            })

    pairs.sort(key=lambda item: item["d_tv"])
    convention = (
        "inclui ruído (-1) como categoria explícita no vetor P de proporções de todas as equipes"
        if team_matrix.get("has_noise")
        else "cobre 100% das observações de cada equipe nos clusters válidos"
    )
    return {
        "available": True,
        "pairs": pairs,
        "most_similar": pairs[0],
        "most_distinct": pairs[-1],
        "note": (
            f"A distância de variação total D_TV(P, Q) ∈ [0, 1] compara composições percentuais dentro desta execução ({convention}). "
            "Valores próximos de 0 indicam distribuição semelhante entre clusters; mesmo assim, duas equipes com proporções "
            "parecidas podem divergir em médias ou regularidade interna."
        ),
    }


def _safe_corr_pair(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    """Calcula Pearson r e Spearman rho descritivamente com guarda de variância nula e N < 3."""
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    if len(xv) < 3 or np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return None, None
    r_val = float(pearsonr(xv, yv).statistic)
    rho_val = float(spearmanr(xv, yv).statistic)
    return (round(r_val, 4) if np.isfinite(r_val) else None, round(rho_val, 4) if np.isfinite(rho_val) else None)


def compute_pts_ast_and_reb_pts_analysis(
    full_df: pd.DataFrame,
    prepared: PreparedClusteringData,
    result: ClusteringResult,
) -> dict:
    """Analisa correlação descritiva PTS × AST (Pearson e Spearman) e quadrantes REB × PTS."""
    df_w = prepared.work_df
    n_obs = len(df_w)
    r_scope, rho_scope = (
        _safe_corr_pair(df_w["PTS"].to_numpy(float), df_w["AST"].to_numpy(float))
        if {"PTS", "AST"}.issubset(df_w.columns)
        else (None, None)
    )
    r_league, rho_league = (
        _safe_corr_pair(
            pd.to_numeric(full_df["PTS"], errors="coerce").to_numpy(float),
            pd.to_numeric(full_df["AST"], errors="coerce").to_numpy(float),
        )
        if {"PTS", "AST"}.issubset(full_df.columns)
        else (None, None)
    )

    within_team_corrs: list[dict] = []
    if prepared.scope == "selected_teams" and TEAM_COL in df_w.columns:
        for team in prepared.selected_teams:
            sub = df_w[df_w[TEAM_COL] == team]
            rt, rhot = _safe_corr_pair(sub["PTS"].to_numpy(float), sub["AST"].to_numpy(float))
            within_team_corrs.append({"team": team, "n": len(sub), "pearson_r": rt, "spearman_rho": rhot})

    # Quadrantes REB x PTS frente à média explícita do recorte atual
    quadrants = {"both_high": 0, "reb_high_pts_low": 0, "reb_low_pts_high": 0, "both_low": 0}
    reb_ref = float(df_w["REB"].mean()) if "REB" in df_w.columns and n_obs > 0 else 0.0
    pts_ref = float(df_w["PTS"].mean()) if "PTS" in df_w.columns and n_obs > 0 else 0.0
    high_reb_low_pts_teams: list[str] = []

    if {"REB", "PTS"}.issubset(df_w.columns) and n_obs > 0:
        reb_vals = df_w["REB"].to_numpy(float)
        pts_vals = df_w["PTS"].to_numpy(float)
        quadrants = {
            "both_high": int(((reb_vals >= reb_ref) & (pts_vals >= pts_ref)).sum()),
            "reb_high_pts_low": int(((reb_vals >= reb_ref) & (pts_vals < pts_ref)).sum()),
            "reb_low_pts_high": int(((reb_vals < reb_ref) & (pts_vals >= pts_ref)).sum()),
            "both_low": int(((reb_vals < reb_ref) & (pts_vals < pts_ref)).sum()),
        }
        if TEAM_COL in df_w.columns:
            team_means = df_w.groupby(TEAM_COL)[["REB", "PTS"]].mean()
            cand = team_means[(team_means["REB"] >= reb_ref) & (team_means["PTS"] < pts_ref)]
            high_reb_low_pts_teams = sorted(cand.index.tolist())

    level_label = "médias agregadas das 30 equipes" if prepared.scope == "all_teams" else "observações equipe-partida do recorte"
    return {
        "n_obs": n_obs,
        "level_label": level_label,
        "pearson_scope": r_scope,
        "spearman_scope": rho_scope,
        "pearson_league_games": r_league,
        "spearman_league_games": rho_league,
        "within_team_corrs": within_team_corrs,
        "reb_ref_mean": round(reb_ref, 2),
        "pts_ref_mean": round(pts_ref, 2),
        "quadrants": quadrants,
        "high_reb_low_pts_teams": high_reb_low_pts_teams,
        "caveat": (
            "Pearson mede associação linear e Spearman mede associação monotônica por postos de modo descritivo "
            "(sem p-valores inferenciais por dependência entre jogos repetidos e confrontos diretos); associação não implica causalidade."
        ),
    }


def compute_gmm_uncertainty(prepared: PreparedClusteringData, result: ClusteringResult) -> dict | None:
    """Calcula entropia posterior H_i = -sum p_ik ln(p_ik) e incerteza do GMM."""
    if result.algorithm != "gmm" or not result.applicable or result.n_clusters_found < 2:
        return None
    eff_k = int(result.effective_params.get("n_components", 3))
    eff_cov = str(result.effective_params.get("covariance_type", "full"))
    rstate = int(result.effective_params.get("random_state", 42))

    model = GaussianMixture(
        n_components=eff_k,
        covariance_type=eff_cov,
        n_init=int(result.effective_params.get("n_init", 5)),
        reg_covar=1e-5,
        random_state=rstate,
    )
    model.fit(prepared.X_scaled)
    probs = model.predict_proba(prepared.X_scaled)
    safe_p = np.clip(probs, 1e-12, 1.0)
    entropies = -np.sum(safe_p * np.log(safe_p), axis=1)
    max_entropy = math.log(eff_k) if eff_k > 1 else 1.0
    norm_entropies = entropies / max_entropy
    max_probs = probs.max(axis=1)
    ambiguous_count = int((max_probs < 0.70).sum())

    return {
        "n_components": eff_k,
        "covariance_type": eff_cov,
        "mean_entropy": round(float(entropies.mean()), 4),
        "mean_norm_entropy": round(float(norm_entropies.mean()), 4),
        "mean_max_posterior": round(float(max_probs.mean()), 4),
        "median_max_posterior": round(float(np.median(max_probs)), 4),
        "ambiguous_count": ambiguous_count,
        "ambiguous_pct": round(100.0 * ambiguous_count / max(1, len(max_probs)), 1),
        "component_mean_probs": [round(float(m), 4) for m in probs.mean(axis=0)],
        "note": (
            f"Entropia normalizada média = {norm_entropies.mean():.4f} (0 = atribuição determinística; 1 = incerteza máxima). "
            f"{ambiguous_count}/{len(max_probs)} observações ({100.0 * ambiguous_count / max(1, len(max_probs)):.1f}%) "
            "tiveram probabilidade máxima < 0,70 (corte puramente exploratório; não comprova erro nem validade do modelo)."
        ),
    }


__all__ = [
    "compute_gmm_uncertainty",
    "compute_pts_ast_and_reb_pts_analysis",
    "compute_silhouette_diagnostics",
    "compute_team_distribution_similarity",
    "summarize_noise_observations",
]
