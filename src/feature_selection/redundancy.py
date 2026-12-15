"""
redundancy.py
=============
Diagnóstico de redundância entre preditores, identidades lineares exatas, relações
de razão/produto, reconstrução aproximada contemporânea de PTS e estudo de
sensibilidade à remoção de `MIN` em casos de alavancagem unitária.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._method_common import extract_training_slice
from ._ols_engine import fit_ols_with_uncertainty
from .config import (
    DEFAULT_ALPHA,
    HIGH_CORRELATION_FLAG_THRESHOLD,
    compute_hac_default_lags,
)
from .contracts import MethodResult, PreparedFeatureSelectionData
from .eligibility import resolve_eligibility_plan
from .leakage import KNOWN_LINEAR_IDENTITIES
from .validation import assess_structural_viability


def _corr_matrices_and_high_pairs(
    X_df: pd.DataFrame,
    threshold: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Calcula matrizes de Pearson e Spearman entre preditores e pares |r| >= threshold."""
    valid_cols = [
        str(c) for c in X_df.columns
        if np.all(np.isfinite(X_df[c].to_numpy(dtype=float)))
        and float(np.std(X_df[c].to_numpy(dtype=float), ddof=0)) > 1e-12
    ]
    p = len(valid_cols)
    if p == 0:
        return {"columns": [], "values": []}, {"columns": [], "values": []}, []

    arr = X_df[valid_cols].to_numpy(dtype=float)
    r_mat = np.corrcoef(arr, rowvar=False) if p > 1 else np.array([[1.0]])
    r_mat = np.asarray(r_mat, dtype=float)
    if r_mat.ndim == 0:
        r_mat = np.array([[1.0]])

    if p > 1:
        sp_res = stats.spearmanr(arr, axis=0)
        rho_mat = np.asarray(sp_res.statistic, dtype=float)
        if rho_mat.ndim == 0:
            rho_mat = np.array([[1.0, float(rho_mat)], [float(rho_mat), 1.0]])
    else:
        rho_mat = np.array([[1.0]])

    high_pairs: list[dict[str, Any]] = []
    for i in range(p):
        for j in range(i + 1, p):
            r_ij = float(r_mat[i, j]) if np.isfinite(r_mat[i, j]) else 0.0
            rho_ij = float(rho_mat[i, j]) if np.isfinite(rho_mat[i, j]) else 0.0
            if abs(r_ij) >= threshold or abs(rho_ij) >= threshold:
                high_pairs.append(
                    {
                        "feature_a": valid_cols[i],
                        "feature_b": valid_cols[j],
                        "pearson_r": r_ij,
                        "spearman_rho": rho_ij,
                        "flagged_by": (
                            "ambas"
                            if (abs(r_ij) >= threshold and abs(rho_ij) >= threshold)
                            else ("pearson" if abs(r_ij) >= threshold else "spearman")
                        ),
                    }
                )
    high_pairs.sort(key=lambda d: max(abs(d["pearson_r"]), abs(d["spearman_rho"])), reverse=True)

    p_json = [[(None if not np.isfinite(v) else float(v)) for v in row] for row in r_mat]
    s_json = [[(None if not np.isfinite(v) else float(v)) for v in row] for row in rho_mat]
    return {"columns": valid_cols, "values": p_json}, {"columns": valid_cols, "values": s_json}, high_pairs


def _check_approximate_pts_reconstruction(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    scope: str,
    target: str,
    suffix: str,
) -> dict[str, Any]:
    """
    Investiga a reconstrução aproximada PTS ≈ 2·FGA·FG_PCT + FG3A·FG3_PCT + FTA·FT_PCT
    (e relações com volume/eficiência) exclusivamente no recorte de treino.
    """
    req_bases = ("FGA", "FG_PCT", "FG3A", "FG3_PCT", "FTA", "FT_PCT")
    cols_map = {b: (f"{b}{suffix}" if scope == "temporal" else b) for b in req_bases}
    present = all(c in X_tr.columns for c in cols_map.values())
    if not present:
        return {"evaluated": False, "reason": "Nem todas as 6 colunas de arremesso estão presentes em X."}

    fga = X_tr[cols_map["FGA"]].to_numpy(dtype=float)
    fgp = X_tr[cols_map["FG_PCT"]].to_numpy(dtype=float)
    fg3a = X_tr[cols_map["FG3A"]].to_numpy(dtype=float)
    fg3p = X_tr[cols_map["FG3_PCT"]].to_numpy(dtype=float)
    fta = X_tr[cols_map["FTA"]].to_numpy(dtype=float)
    ftp = X_tr[cols_map["FT_PCT"]].to_numpy(dtype=float)

    pts_approx = 2.0 * (fga * fgp) + (fg3a * fg3p) + (fta * ftp)

    if scope == "contemporaneo" and target == "PTS":
        y_vals = y_tr.to_numpy(dtype=float)
        err = y_vals - pts_approx
        tss = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
        r2_rec = float(1.0 - float(err @ err) / tss) if tss > 0 else None
        return {
            "evaluated": True,
            "comparison_target": "PTS contemporâneo (mesma partida t)",
            "formula": "PTS ≈ 2·FGA·FG_PCT + FG3A·FG3_PCT + FTA·FT_PCT",
            "max_abs_error": float(np.max(np.abs(err))),
            "mean_abs_error": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2_reconstruction": r2_rec,
            "is_contemporaneous_leakage_risk": True,
            "note": (
                "Reconstrução multiplicativa quase exata (erro decorre apenas do arredondamento de "
                "FG_PCT/FG3_PCT/FT_PCT), explicando R² > 0,99 no Escopo A mesmo sem FGM/FG3M/FTM."
            ),
        }

    # No Escopo B (ou outro alvo com PTS em X), quantifica associação entre preditores e separa de leakage do alvo
    pts_pred_col = f"PTS{suffix}" if scope == "temporal" else ("PTS" if "PTS" in X_tr.columns else None)
    if pts_pred_col and pts_pred_col in X_tr.columns:
        pts_pred = X_tr[pts_pred_col].to_numpy(dtype=float)
        err_pred = pts_pred - pts_approx
        tss_h = float(np.sum((pts_pred - np.mean(pts_pred)) ** 2))
        r2_pred = float(1.0 - float(err_pred @ err_pred) / tss_h) if tss_h > 0 else None
        corr_with_future_y = (
            float(stats.pearsonr(pts_approx, y_tr.to_numpy(dtype=float)).statistic)
            if np.std(y_tr.to_numpy(dtype=float)) > 0 and np.std(pts_approx) > 0
            else 0.0
        )
        is_temp = scope == "temporal"
        return {
            "evaluated": True,
            "comparison_target": (
                f"{pts_pred_col} (histórico s < t, NÃO alvo futuro {target}_t)"
                if is_temp
                else f"PTS (preditor contemporâneo na partida t; alvo={target})"
            ),
            "formula": f"{pts_pred_col} ≈ 2·{cols_map['FGA']}·{cols_map['FG_PCT']} + ...",
            "max_abs_error": float(np.max(np.abs(err_pred))),
            "mean_abs_error": float(np.mean(np.abs(err_pred))),
            "rmse": float(np.sqrt(np.mean(err_pred ** 2))),
            "r2_reconstruction": r2_pred,
            "pearson_vs_future_target": corr_with_future_y,
            "is_contemporaneous_leakage_risk": False,
            "note": (
                "Relação ocorre estritamente entre atributos históricos passados (s < t), caracterizando "
                "redundância entre preditores (e diferença média-do-produto vs. produto-das-médias em MAs), NÃO vazamento temporal do alvo t."
                if is_temp
                else "Reconstrução multiplicativa entre preditores contemporâneos (erro de arredondamento de percentuais); não reconstrói diretamente o alvo atual."
            ),
        }

    return {
        "evaluated": True,
        "comparison_target": f"Combinação multiplicativa entre arremessos ({scope})",
        "formula": "2·FGA·FG_PCT + FG3A·FG3_PCT + FTA·FT_PCT",
        "approx_std": float(np.std(pts_approx, ddof=0)),
        "is_contemporaneous_leakage_risk": False,
        "note": "Reconstrução multiplicativa não envolve vazamento do alvo contemporâneo neste recorte.",
    }


def _investigate_min_unit_leverage_sensitivity(
    prepared: PreparedFeatureSelectionData,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    scope_label: str,
) -> dict[str, Any]:
    """Avalia separadamente a sensibilidade à remoção de MIN em alavancagem unitária (sem substituir HC3)."""
    if prepared.effective_config.scope != "contemporaneo" or "MIN" not in X_tr.columns:
        return {"applicable": False, "reason": "Aplicável apenas ao Escopo A quando MIN integra X."}
    min_vals = X_tr["MIN"].to_numpy(dtype=float)
    if float(np.std(min_vals, ddof=0)) <= 1e-12:
        return {"applicable": False, "reason": "MIN já possui variância nula e foi podada estruturalmente."}

    n_obs = len(X_tr)
    elig = resolve_eligibility_plan(prepared.effective_config)
    viab_with = assess_structural_viability(
        X_tr, scope_label=scope_label,
        min_ols_df_res=prepared.effective_config.min_ols_df_res,
        temporal_source_map=elig.temporal_source_map,
    )
    if not viab_with.post_pruning_ols_viable:
        return {"applicable": False, "reason": "OLS original com MIN já é estruturalmente inviável neste recorte."}

    cols_with = list(viab_with.post_pruning_features)
    cols_wo = [c for c in cols_with if c != "MIN"]
    if not cols_wo:
        return {"applicable": False, "reason": "Nenhuma preditora restante sem MIN."}

    fit_with = fit_ols_with_uncertainty(
        X_tr[cols_with].to_numpy(dtype=float), y_tr.to_numpy(dtype=float), cols_with,
        alpha=DEFAULT_ALPHA, hac_lags=compute_hac_default_lags(n_obs),
        min_ols_df_res=prepared.effective_config.min_ols_df_res,
        condition_number=viab_with.post_pruning_condition_number,
    )
    viab_wo = assess_structural_viability(
        X_tr.drop(columns=["MIN"]), scope_label=f"{scope_label}_sem_MIN",
        min_ols_df_res=prepared.effective_config.min_ols_df_res,
        temporal_source_map=elig.temporal_source_map,
    )
    fit_wo = fit_ols_with_uncertainty(
        X_tr[cols_wo].to_numpy(dtype=float), y_tr.to_numpy(dtype=float), cols_wo,
        alpha=DEFAULT_ALPHA, hac_lags=compute_hac_default_lags(n_obs),
        min_ols_df_res=prepared.effective_config.min_ols_df_res,
        condition_number=viab_wo.post_pruning_condition_number,
    )
    n_ot_games = int(np.sum(np.abs(min_vals - float(np.median(min_vals))) > 1e-6))

    return {
        "applicable": True,
        "note": "Análise de sensibilidade separada (não substitui o resultado oficial com MIN).",
        "n_obs": n_obs,
        "n_non_median_min_games": n_ot_games,
        "with_min": {
            "n_predictors": fit_with.p_eval,
            "max_leverage": fit_with.max_leverage,
            "extreme_unit_leverage": fit_with.extreme_unit_lev,
            "hc3_available": fit_with.h3_ok,
            "r2": fit_with.r2,
        },
        "without_min_sensitivity": {
            "n_predictors": fit_wo.p_eval,
            "max_leverage": fit_wo.max_leverage,
            "extreme_unit_leverage": fit_wo.extreme_unit_lev,
            "hc3_available": fit_wo.h3_ok,
            "r2": fit_wo.r2,
            "n_significant_bh": sum(
                1 for r in fit_wo.uncertainty_rows if r["p_hc3_bh"] is not None and r["p_hc3_bh"] < DEFAULT_ALPHA
            ),
        },
    }


def analyze_predictor_redundancy(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    vif_result: MethodResult | None = None,
    high_corr_threshold: float = HIGH_CORRELATION_FLAG_THRESHOLD,
) -> dict[str, Any]:
    """Executa auditoria completa de redundância no recorte de desenvolvimento ou fold."""
    sl = extract_training_slice(prepared, data_split=data_split, fold=fold)
    elig = resolve_eligibility_plan(prepared.effective_config)
    viab = sl.viability or assess_structural_viability(
        sl.X, scope_label=sl.scope_label,
        min_ols_df_res=prepared.effective_config.min_ols_df_res,
        temporal_source_map=elig.temporal_source_map,
    )

    pearson_mat, spearman_mat, high_pairs = _corr_matrices_and_high_pairs(sl.X, high_corr_threshold)

    exact_checks: list[dict[str, Any]] = []
    reverse_map = {elig.temporal_source_map.get(c, c): c for c in sl.X.columns}
    for rule in KNOWN_LINEAR_IDENTITIES:
        agg_b = str(rule["aggregate"])
        comps_b = tuple(str(c) for c in rule["components"])
        if agg_b in reverse_map and all(cb in reverse_map for cb in comps_b):
            agg_f = reverse_map[agg_b]
            comp_fs = [reverse_map[cb] for cb in comps_b]
            if agg_b == "REB":
                err = np.abs(sl.X[agg_f].to_numpy(dtype=float) - (sl.X[comp_fs[0]].to_numpy(dtype=float) + sl.X[comp_fs[1]].to_numpy(dtype=float)))
            else:
                err = np.abs(sl.X[agg_f].to_numpy(dtype=float) - (2.0 * sl.X[comp_fs[0]].to_numpy(dtype=float) + sl.X[comp_fs[1]].to_numpy(dtype=float) + sl.X[comp_fs[2]].to_numpy(dtype=float)))
            exact_checks.append({
                "identity": str(rule["name"]),
                "features": [agg_f, *comp_fs],
                "max_abs_error": float(np.max(err)),
                "present_in_x": True,
                "pruned_for_multivariate": agg_f not in set(viab.post_pruning_features),
            })

    ratio_checks: list[dict[str, Any]] = []
    for made_b, att_b, pct_b in (("FGM", "FGA", "FG_PCT"), ("FG3M", "FG3A", "FG3_PCT"), ("FTM", "FTA", "FT_PCT")):
        if made_b in reverse_map and att_b in reverse_map and pct_b in reverse_map:
            mf, af, pf = reverse_map[made_b], reverse_map[att_b], reverse_map[pct_b]
            diff = np.abs(sl.X[mf].to_numpy(dtype=float) - sl.X[af].to_numpy(dtype=float) * sl.X[pf].to_numpy(dtype=float))
            ratio_checks.append({
                "relation": f"{made_b} ≈ {att_b} · {pct_b}",
                "features": [mf, af, pf],
                "max_abs_error": float(np.max(diff)),
                "mean_abs_error": float(np.mean(diff)),
            })

    suffix = {"ma5": "_MA5", "ma3": "_MA3", "lag1": "_LAG1", "none": ""}[prepared.effective_config.temporal_transform]
    approx_pts = _check_approximate_pts_reconstruction(
        sl.X, sl.y, prepared.effective_config.scope, prepared.effective_config.target, suffix,
    )
    min_sens = _investigate_min_unit_leverage_sensitivity(prepared, sl.X, sl.y, sl.scope_label)

    vif_ev = dict(vif_result.interpretation_evidence) if vif_result is not None else {}
    before_after = {
        "rank_pre": viab.rank_with_intercept,
        "expected_full_rank_pre": viab.expected_full_rank,
        "rank_post": viab.post_pruning_rank,
        "expected_full_rank_post": len(viab.post_pruning_features) + 1,
        "condition_number_pre": viab.condition_number,
        "condition_number_pre_is_infinite": viab.condition_number_is_infinite,
        "condition_number_post": viab.post_pruning_condition_number,
        "vif_infinite_pre_count": vif_ev.get("n_vif_infinite_pre"),
        "vif_infinite_post_count": vif_ev.get("n_vif_infinite_post"),
        "vif_gt_5_post_count": vif_ev.get("n_vif_gt_5"),
        "vif_gt_10_post_count": vif_ev.get("n_vif_gt_10"),
        "pruned_features": [c for c in sl.X.columns if c not in set(viab.post_pruning_features)],
    }

    return {
        "scope_label": sl.scope_label,
        "n_obs": int(len(sl.X)),
        "high_corr_threshold": high_corr_threshold,
        "pearson_matrix": pearson_mat,
        "spearman_matrix": spearman_mat,
        "high_corr_pairs": high_pairs,
        "exact_linear_checks": exact_checks,
        "ratio_checks": ratio_checks,
        "approx_pts_reconstruction": approx_pts,
        "structural_before_after": before_after,
        "min_unit_leverage_sensitivity": min_sens,
        "redundancy_groups_flagged": [dict(r) for r in prepared.redundancy_flagged_features],
        "distinction_note": (
            "No Escopo B, relações determinísticas entre estatísticas de jogos passados (t-1..t-w) "
            "refletem redundância estrutural entre preditores, NÃO vazamento temporal do alvo da partida t."
        ),
    }


def check_contemporaneous_target_reconstruction_warning(
    prepared: PreparedFeatureSelectionData,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
) -> tuple[str | None, dict[str, Any]]:
    """
    Verifica risco de reconstrução matemática contemporânea do alvo no Escopo A
    (ex.: PTS ≈ 2·FGA·FG_PCT + FG3A·FG3_PCT + FTA·FT_PCT) para advertência explícita em RF e LASSO.
    """
    cfg = prepared.effective_config
    if cfg.scope != "contemporaneo":
        return None, {"contemporaneous_reconstruction_risk": False}
    approx = _check_approximate_pts_reconstruction(X_tr, y_tr, cfg.scope, cfg.target, "")
    if approx.get("evaluated") and approx.get("is_contemporaneous_leakage_risk"):
        r2_val = approx.get("r2_reconstruction")
        mae_val = approx.get("mean_abs_error")
        warn = (
            f"Escopo A (contemporâneo) com alvo '{cfg.target}': os preditores de volume e aproveitamento em X "
            f"reconstroem matematicamente o alvo (MAE={mae_val:.4f}, R²={r2_val:.6f}), portanto a importância/ajuste "
            "reflete identidade aproximada da mesma partida."
        )
        return warn, {"contemporaneous_reconstruction_risk": True, "approx_pts_reconstruction": approx}
    warn = (
        f"Escopo A (contemporâneo) com alvo '{cfg.target}': associação estritamente da mesma partida t "
        "(não constitui previsão temporal nem elimina eventuais reconstruções parciais entre estatísticas do box score)."
    )
    return warn, {"contemporaneous_reconstruction_risk": False, "approx_pts_reconstruction": approx}
