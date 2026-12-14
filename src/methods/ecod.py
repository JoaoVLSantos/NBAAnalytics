"""
ecod.py
=======
ECOD (Empirical Cumulative Distribution-based Outlier Detection — Li et al., 2022)
implementado diretamente via NumPy/SciPy sem dependência de PyOD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ._anomaly_common import not_applicable_anomaly, prepare_numeric_matrix, quantile_cutoff

ECOD_THEORY: dict[str, str] = {
    "key": "ecod",
    "code": "ECOD",
    "name": "Empirical Cumulative Distribution-based Outlier Detection (Li et al., 2022)",
    "category": "Multivariado / Univariado · Não-paramétrico (Sem PyOD)",
    "formula": r"\[O(x_i) = \max\!\left(-\sum_{j=1}^d \ln \hat{F}_L(x_{ij}),\; -\sum_{j=1}^d \ln \hat{F}_R(x_{ij}),\; -\sum_{j=1}^d \ln \hat{p}_{\text{skew}}(x_{ij})\right)\]",
    "theory": (
        "Implementação vetorial fiel à formulação de Li et al. (2022) sem necessidade da biblioteca PyOD: estima as "
        "ECDFs marginais esquerda F̂_L(x) e direita F̂_R(x) via rank_max/(n + 1), combina com a cauda direcionada "
        "pela assimetria de cada dimensão e agrega por log-probabilidades negativas. O limiar é obtido no quantil "
        "(1 − contamination) com regra estrita O(x_i) > limiar (preservando invariância à ordem das linhas)."
    ),
    "why_use": (
        "Livre de hiperparâmetros de distância/vizinhança, escalável em O(n·d·log n) e robusto a variáveis assimétricas. "
        "Em 1D avalia ambas as caudas da variável única; em 7D detecta anomalias conjuntas entre métricas. O parâmetro "
        "contamination ajusta apenas a taxa de corte esperada nos escores, não comprovando erro nos registros."
    ),
}


def analyze_ecod(
    df: pd.DataFrame,
    cols: list[str],
    *,
    contamination: float = 0.05,
    scope: str | None = None,
) -> dict:
    """Executa ECOD vetorial retornando máscara, escores contínuos, empates e metadados completos."""
    active_scope = scope or ("univariate" if len(cols) == 1 else "multivariate")
    label = f"ECOD · ECDF ({contamination:.0%})"
    req_params = {"contamination": contamination}

    if not (0.0 < contamination < 0.5):
        return not_applicable_anomaly(
            df.index, method="ecod", method_label=label, cols=cols, scope=active_scope,
            requested_params=req_params, reason=f"contamination inválido ({contamination}; esperado 0 < c < 0,5).",
        )

    prep = prepare_numeric_matrix(df, cols, min_rows=3)
    if not prep["ok"]:
        return not_applicable_anomaly(
            df.index, method="ecod", method_label=label, cols=cols, scope=active_scope,
            requested_params=req_params, reason=prep["reason"],
            n_valid=prep["n_valid"], n_missing_dropped=prep["n_missing_dropped"],
        )

    clean_df = prep["clean_df"]
    X = prep["X_raw"]
    used_cols = prep["used_cols"]
    n = len(clean_df)

    u_l = np.zeros_like(X, dtype=float)
    u_r = np.zeros_like(X, dtype=float)
    u_s = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        col_vals = X[:, j]
        f_left = stats.rankdata(col_vals, method="max") / (n + 1.0)
        f_right = stats.rankdata(-col_vals, method="max") / (n + 1.0)
        u_l[:, j] = -np.log(np.clip(f_left, 1e-12, 1.0))
        u_r[:, j] = -np.log(np.clip(f_right, 1e-12, 1.0))
        skew_j = float(stats.skew(col_vals))
        u_s[:, j] = u_l[:, j] if (not np.isnan(skew_j) and skew_j < 0.0) else u_r[:, j]

    scores_arr = np.maximum(u_l.sum(axis=1), np.maximum(u_r.sum(axis=1), u_s.sum(axis=1)))
    is_out, qinfo = quantile_cutoff(scores_arr, contamination)

    mask = pd.Series(False, index=df.index)
    mask.loc[clean_df.index] = is_out
    scores = pd.Series(scores_arr, index=clean_df.index, dtype=float)

    warnings_list: list[str] = []
    if prep["constant_cols"]:
        warnings_list.append(
            f"Coluna(s) constante(s) ignorada(s) no cálculo de ECDF: {', '.join(prep['constant_cols'])}."
        )
    if qinfo["n_tied_at_threshold"] > 0:
        warnings_list.append(
            f"Empates discretos na fronteira: {qinfo['n_tied_at_threshold']} registro(s) com escore igual ao corte "
            f"{qinfo['threshold']:.4f} não foram classificados (regra estrita >), resultando em {qinfo['pct_detected']:.2f}%."
        )

    return {
        "method": "ecod",
        "method_label": label,
        "scope": active_scope,
        "dimensionality": len(used_cols),
        "variables": used_cols,
        "applicable": True,
        "status": "ok",
        "reason": "",
        "n_valid": n,
        "n_missing_dropped": prep["n_missing_dropped"],
        "n_outliers": qinfo["n_detected"],
        "pct_outliers": qinfo["pct_detected"],
        "mask": mask,
        "scores": scores,
        "score_label": "O_ECOD(x) (log-raridade empírica)",
        "threshold": qinfo["threshold"],
        "comparison_rule": f"O_ECOD(x) > {qinfo['threshold']:.4f} (quantil {1.0 - contamination:.0%}; estrito)",
        "requested_params": req_params,
        "effective_params": {
            "contamination": contamination,
            "ecdf_convention": "rank_max / (n + 1)",
            "dimensionality": len(used_cols),
            "implementation": "numpy/scipy vetorial (sem PyOD)",
        },
        "details": {
            **qinfo,
            "score_min": round(float(scores_arr.min()), 4),
            "score_median": round(float(np.median(scores_arr)), 4),
            "score_max": round(float(scores_arr.max()), 4),
        },
        "warnings": warnings_list,
        "interpretation": (
            f"Em escopo {('univariado' if len(used_cols) == 1 else 'multivariado ' + str(len(used_cols)) + 'D')} "
            f"({', '.join(used_cols)}, n = {n}), o ECOD classificou {qinfo['n_detected']} registro(s) ({qinfo['pct_detected']:.2f}%) "
            f"acima do corte de raridade O(x) > {qinfo['threshold']:.4f} (contamination = {contamination:.2f})."
        ),
    }


def detect_outliers_ecod(
    df: pd.DataFrame, cols: list[str], contamination: float = 0.05
) -> pd.Series:
    """Detecção de outliers via ECOD vetorial (compatível com máscara booleana)."""
    return analyze_ecod(df, cols, contamination=contamination)["mask"]
