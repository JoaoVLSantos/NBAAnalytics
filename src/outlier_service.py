"""
outlier_service.py
==================
Camada analítica centralizada para detecção de outliers univariados (1D) e
anomalias multivariadas (7D), garantindo consistência entre cartões, tabelas,
matriz de concordância (Jaccard) e visualizações sem reexecuções redundantes.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .config import OUTLIER_METHODS
from .data_prep import TEAM_COL, format_df_for_display
from .outlier_detection import (
    analyze_dbscan,
    analyze_ecod,
    analyze_grubbs,
    analyze_iqr,
    analyze_knn,
    analyze_lof,
    analyze_modified_zscore,
    analyze_zscore,
)

UNIVARIATE_METHODS: tuple[str, ...] = (
    "iqr", "iqr_ext", "zscore", "mod_zscore", "grubbs", "ecod", "knn", "dbscan", "lof",
)
MULTIVARIATE_METHODS: tuple[str, ...] = ("ecod", "knn", "dbscan", "lof")


def run_outlier_detector(
    df: pd.DataFrame,
    cols: list[str],
    method: str,
    *,
    scope: str | None = None,
    contamination: float = 0.05,
    knn_k: int = 5,
    lof_k: int = 20,
    eps: float | None = None,
    min_samples: int = 8,
    z_threshold: float = 3.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Executa um único detector sob escopo e hiperparâmetros explícitos."""
    active_scope = scope or ("univariate" if len(cols) == 1 else "multivariate")

    if active_scope == "multivariate" and method in ("iqr", "iqr_ext", "zscore", "mod_zscore", "grubbs"):
        return {
            "method": method,
            "method_label": OUTLIER_METHODS.get(method, method),
            "scope": "multivariate",
            "dimensionality": len(cols),
            "variables": list(cols),
            "applicable": False,
            "status": "not_applicable",
            "reason": "Método puramente univariado (1D); não aplicável simultaneamente sobre 7 dimensões.",
            "n_valid": int(len(df[cols].dropna())) if set(cols).issubset(df.columns) else 0,
            "n_missing_dropped": 0,
            "n_outliers": None,
            "pct_outliers": None,
            "mask": pd.Series(False, index=df.index),
            "scores": None,
            "score_label": "—",
            "threshold": None,
            "comparison_rule": "—",
            "requested_params": {},
            "effective_params": {},
            "details": {},
            "warnings": ["Selecione ECOD, K-NN, DBSCAN ou LOF no escopo multivariado (7D)."],
            "interpretation": "Método univariado não aplicável ao espaço multivariado de 7 variáveis.",
        }

    col0 = cols[0]
    if method == "iqr":
        return analyze_iqr(df, col0, k=1.5)
    if method == "iqr_ext":
        return analyze_iqr(df, col0, k=3.0)
    if method == "zscore":
        return analyze_zscore(df, col0, threshold=z_threshold)
    if method == "mod_zscore":
        return analyze_modified_zscore(df, col0, threshold=3.5)
    if method == "grubbs":
        return analyze_grubbs(df, col0, alpha=alpha)
    if method == "ecod":
        return analyze_ecod(df, cols, contamination=contamination, scope=active_scope)
    if method == "knn":
        return analyze_knn(df, cols, contamination=contamination, n_neighbors=knn_k, scope=active_scope)
    if method == "dbscan":
        return analyze_dbscan(df, cols, eps=eps, min_samples=min_samples, scope=active_scope)
    if method == "lof":
        return analyze_lof(df, cols, contamination=contamination, n_neighbors=lof_k, scope=active_scope)
    raise ValueError(f"Método desconhecido: {method}")


def _build_stable_ids(df: pd.DataFrame) -> pd.Series:
    """Chave estável independente da ordenação de linhas (GAME_ID + TEAM_ID quando disponível)."""
    if {"GAME_ID", "TEAM_ID"}.issubset(df.columns):
        return df["GAME_ID"].astype(str) + ":" + df["TEAM_ID"].astype(str)
    if {"GAME_DATE", TEAM_COL}.issubset(df.columns):
        return df["GAME_DATE"].astype(str) + ":" + df[TEAM_COL].astype(str)
    return df.index.to_series().astype(str)


def compute_concordance(results_by_method: dict[str, dict], df: pd.DataFrame) -> dict[str, Any]:
    """Calcula concordância par-a-par (Índice de Jaccard) entre métodos do mesmo escopo."""
    ids = _build_stable_ids(df)
    applicable_keys = [k for k, r in results_by_method.items() if r.get("applicable")]

    flag_sets: dict[str, set[str]] = {}
    record_hits: dict[str, list[str]] = {}
    for m_key in applicable_keys:
        mask = results_by_method[m_key]["mask"]
        flagged_ids = set(ids.loc[mask].tolist())
        flag_sets[m_key] = flagged_ids
        for rid in flagged_ids:
            record_hits.setdefault(rid, []).append(m_key)

    matrix_rows: list[dict[str, Any]] = []
    for m_a in applicable_keys:
        cells: list[dict[str, Any]] = []
        set_a = flag_sets[m_a]
        for m_b in applicable_keys:
            set_b = flag_sets[m_b]
            union_sz = len(set_a | set_b)
            inter_sz = len(set_a & set_b)
            if union_sz == 0:
                j_val: float | None = None
                text = "N/A (vazios)"
            else:
                j_val = round(inter_sz / union_sz, 3)
                text = f"{j_val:.3f} ({inter_sz}/{union_sz})"
            cells.append({"method": m_b, "jaccard": j_val, "text": text})
        matrix_rows.append({"method": m_a, "label": OUTLIER_METHODS.get(m_a, m_a), "cells": cells})

    multi_ids = {rid for rid, ms in record_hits.items() if len(ms) >= 2}
    single_ids = {rid for rid, ms in record_hits.items() if len(ms) == 1}
    all_ids = {rid for rid, ms in record_hits.items() if len(ms) == len(applicable_keys)} if applicable_keys else set()

    return {
        "methods": applicable_keys,
        "matrix": matrix_rows,
        "n_any": len(record_hits),
        "n_multi": len(multi_ids),
        "n_single": len(single_ids),
        "n_all": len(all_ids),
        "note": (
            "O índice de Jaccard J(A,B) = |A∩B| / |A∪B| compara concordância operacional entre detectores no mesmo escopo. "
            "Concordância não comprova erro de coleta; divergências decorrem de critérios distintos (quantil fixo, caudas "
            "globais, distância ao k-ésimo vizinho ou densidade local/global)."
        ),
    }


def _format_hyperparams(res: dict[str, Any]) -> str:
    eff = res.get("effective_params", {})
    req = res.get("requested_params", {})
    if not eff:
        return "—"
    parts = [f"{k}={v}" for k, v in eff.items() if k not in ("implementation", "metric", "standardization")]
    if req.get("n_neighbors") and eff.get("n_neighbors") and req["n_neighbors"] != eff["n_neighbors"]:
        parts.append(f"(solic. k={req['n_neighbors']})")
    return ", ".join(parts)


def run_scope_analysis(
    df: pd.DataFrame,
    *,
    scope: str,
    variable: str,
    target_vars: list[str],
    active_method: str,
    contamination: float = 0.05,
    knn_k: int = 5,
    lof_k: int = 20,
    eps: float | None = None,
    min_samples: int = 8,
) -> dict[str, Any]:
    """Executa uma única vez todos os métodos pertinentes ao escopo selecionado."""
    scope_clean = "multivariate" if scope == "multivariate" else "univariate"
    methods_for_scope = MULTIVARIATE_METHODS if scope_clean == "multivariate" else UNIVARIATE_METHODS
    cols = list(target_vars) if scope_clean == "multivariate" else [variable]

    if active_method not in methods_for_scope:
        active_method = methods_for_scope[0]

    results_by_method: dict[str, dict[str, Any]] = {}
    for m_key in methods_for_scope:
        results_by_method[m_key] = run_outlier_detector(
            df,
            cols,
            m_key,
            scope=scope_clean,
            contamination=contamination,
            knn_k=knn_k,
            lof_k=lof_k,
            eps=eps,
            min_samples=min_samples,
        )

    active_res = results_by_method[active_method]
    cards: list[dict[str, Any]] = []
    comparison_table: list[dict[str, Any]] = []
    for m_key in methods_for_scope:
        r = results_by_method[m_key]
        h_summary = _format_hyperparams(r)
        cards.append({
            "key": m_key,
            "label": OUTLIER_METHODS.get(m_key, m_key),
            "applicable": r["applicable"],
            "count": r["n_outliers"],
            "pct": r["pct_outliers"],
            "dimensionality": r["dimensionality"],
            "hyperparams": h_summary,
            "reason": r["reason"],
        })
        comparison_table.append({
            "method": OUTLIER_METHODS.get(m_key, m_key),
            "key": m_key,
            "scope": "Multivariado (7D)" if scope_clean == "multivariate" else f"Univariado (1D: {variable})",
            "n_obs": r["n_valid"],
            "hyperparams": h_summary,
            "count": r["n_outliers"],
            "pct": r["pct_outliers"],
            "applicable": r["applicable"],
        })

    # Tabela rastreável de registros classificados pelo método ativo
    active_mask = active_res["mask"]
    flagged = df.loc[active_mask].copy()
    scores_series = active_res.get("scores")
    if not flagged.empty and scores_series is not None:
        flagged["_ANOMALY_SCORE"] = scores_series.reindex(flagged.index)
        sort_cols = ["_ANOMALY_SCORE"]
        asc = [False]
    else:
        flagged["_ANOMALY_SCORE"] = pd.NA
        sort_cols = [variable] if variable in flagged.columns else []
        asc = [False] if sort_cols else []

    for tie_col in ("GAME_DATE", "GAME_ID", "TEAM_ID"):
        if tie_col in flagged.columns:
            sort_cols.append(tie_col)
            asc.append(True)
    if sort_cols:
        flagged = flagged.sort_values(by=sort_cols, ascending=asc, kind="mergesort")

    if scope_clean == "multivariate":
        obs_cols = list(target_vars)
        classification_tag = "Ruído DBSCAN (7D)" if active_method == "dbscan" else "Anomalia Multivariada (7D)"
    else:
        extra = [variable] if variable not in target_vars else []
        obs_cols = extra + [c for c in ("PTS", "REB", "AST") if c != variable and c in df.columns]
        classification_tag = "Ruído DBSCAN (1D)" if active_method == "dbscan" else f"Outlier 1D ({variable})"

    id_cols = [c for c in ("GAME_ID", "TEAM_ID", "GAME_DATE", TEAM_COL, "MATCHUP") if c in flagged.columns]
    disp_cols = id_cols + obs_cols

    top_flagged = flagged.head(50)
    disp_df = format_df_for_display(top_flagged[disp_cols])
    record_rows: list[dict[str, Any]] = []
    for idx, row in disp_df.iterrows():
        raw_score = top_flagged.loc[idx, "_ANOMALY_SCORE"]
        record_rows.append({
            "cells": [row[c] for c in disp_cols],
            "score": None if pd.isna(raw_score) else round(float(raw_score), 4),
            "classification": classification_tag,
        })

    grubbs_res = results_by_method.get("grubbs")
    grubbs_info = grubbs_res["details"] if grubbs_res else {"applicable": False, "g_stat": None, "g_crit": None, "p_value": None, "is_outlier": False}
    iqr_mod_res = results_by_method.get("iqr")
    iqr_ext_res = results_by_method.get("iqr_ext")

    return {
        "scope": scope_clean,
        "variables": cols,
        "active_method": active_method,
        "active_result": active_res,
        "results_by_method": results_by_method,
        "method_cards": cards,
        "comparison_table": comparison_table,
        "concordance": compute_concordance(results_by_method, df),
        "record_cols": disp_cols,
        "record_rows": record_rows,
        "n_total": active_res["n_valid"],
        "n_outliers": active_res["n_outliers"] if active_res["n_outliers"] is not None else 0,
        "pct_outliers": active_res["pct_outliers"] if active_res["pct_outliers"] is not None else 0.0,
        "grubbs_info": grubbs_info,
        "iqr_details": iqr_mod_res["details"] if iqr_mod_res else {},
        "iqr_ext_details": iqr_ext_res["details"] if iqr_ext_res else {},
    }
