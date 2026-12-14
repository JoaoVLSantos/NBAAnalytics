"""
dbscan.py
=========
DBSCAN (Density-Based Spatial Clustering of Applications with Noise — Ester et al., 1996)
aplicado exclusivamente à detecção de ruído/anomalias no Projeto 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._anomaly_common import not_applicable_anomaly, prepare_numeric_matrix

DBSCAN_THEORY: dict[str, str] = {
    "key": "dbscan",
    "code": "DBSCAN",
    "name": "DBSCAN — Agrupamento por Densidade e Ruído (1996)",
    "category": "Multivariado / Univariado · Densidade",
    "formula": r"\[N_\varepsilon(x_i) = \{x_j : d(x_i, x_j) \le \varepsilon\} \implies \text{Ruído } (-1) \text{ se não central nem fronteira}\]",
    "theory": (
        "Padroniza os atributos (StandardScaler, distância euclidiana) e distingue pontos centrais (|N_ε| ≥ min_samples), "
        "pontos de fronteira (alcançáveis a partir de um núcleo) e pontos de ruído (label = −1). Não impõe uma taxa "
        "fixa de contaminação. Na regra adaptativa padrão, utiliza ε = 0,65 em 1D e ε = 0,85·√d em d dimensões."
    ),
    "why_use": (
        "Isola observações que não integram regiões densas sob (ε, min_samples). Pontos rotulados como ruído indicam "
        "isolamento relativo à densidade configurada, não devendo ser interpretados automaticamente como erros de registro."
    ),
}


def analyze_dbscan(
    df: pd.DataFrame,
    cols: list[str],
    *,
    eps: float | None = None,
    min_samples: int = 8,
    scope: str | None = None,
) -> dict:
    """Executa DBSCAN expondo eps solicitado/efetivo, pontos centrais, fronteira e ruído."""
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler

    active_scope = scope or ("univariate" if len(cols) == 1 else "multivariate")
    label = f"DBSCAN · Ruído de Densidade (min_samples = {min_samples})"
    req_params = {"eps": eps, "min_samples": min_samples}

    if min_samples < 2 or (eps is not None and eps <= 0.0):
        return not_applicable_anomaly(
            df.index, method="dbscan", method_label=label, cols=cols, scope=active_scope,
            requested_params=req_params, reason=f"hiperparâmetros inválidos (eps={eps}, min_samples={min_samples}).",
        )

    prep = prepare_numeric_matrix(df, cols, min_rows=min_samples)
    if not prep["ok"]:
        return not_applicable_anomaly(
            df.index, method="dbscan", method_label=label, cols=cols, scope=active_scope,
            requested_params=req_params, reason=prep["reason"],
            n_valid=prep["n_valid"], n_missing_dropped=prep["n_missing_dropped"],
        )

    clean_df = prep["clean_df"]
    X_raw = prep["X_raw"]
    used_cols = prep["used_cols"]
    d = len(used_cols)
    n = len(clean_df)

    effective_eps = float(eps) if eps is not None else (0.65 if d == 1 else round(float(0.85 * np.sqrt(d)), 2))
    eps_rule = "informado explicitamente" if eps is not None else ("regra 1D (0,65)" if d == 1 else f"0,85·√{d} = {effective_eps:.2f}")

    X = StandardScaler().fit_transform(X_raw)
    clustering = DBSCAN(eps=effective_eps, min_samples=min_samples, metric="euclidean").fit(X)
    raw_labels = clustering.labels_

    noise_mask_arr = raw_labels == -1
    n_noise = int(noise_mask_arr.sum())
    pct_noise = round(n_noise / n * 100.0, 2)
    n_clusters = int(len(set(raw_labels) - {-1}))
    n_core = int(len(clustering.core_sample_indices_))
    n_border = int(n - n_core - n_noise)

    warnings_list: list[str] = []
    if prep["constant_cols"]:
        warnings_list.append(f"Coluna(s) constante(s) removida(s): {', '.join(prep['constant_cols'])}.")
    if n_clusters == 0:
        warnings_list.append("Todos os pontos foram classificados como ruído nesta configuração de (eps, min_samples).")
    elif n_clusters == 1:
        warnings_list.append("Formou-se 1 único aglomerado denso principal, isolando como ruído apenas observações periféricas.")

    mask = pd.Series(False, index=df.index)
    mask.loc[clean_df.index] = noise_mask_arr

    return {
        "method": "dbscan",
        "method_label": f"DBSCAN · Ruído (ε = {effective_eps:.2f}, min = {min_samples})",
        "scope": active_scope,
        "dimensionality": d,
        "variables": used_cols,
        "applicable": True,
        "status": "ok",
        "reason": "",
        "n_valid": n,
        "n_missing_dropped": prep["n_missing_dropped"],
        "n_outliers": n_noise,
        "pct_outliers": pct_noise,
        "mask": mask,
        "scores": None,
        "score_label": "Classificação por densidade (sem escore contínuo único)",
        "threshold": effective_eps,
        "comparison_rule": f"label == −1 fora de clusters com ε = {effective_eps:.2f}, min_samples = {min_samples}",
        "requested_params": req_params,
        "effective_params": {
            "eps": effective_eps,
            "eps_rule": eps_rule,
            "min_samples": min_samples,
            "metric": "euclidean",
            "standardization": "StandardScaler",
        },
        "details": {
            "n_clusters": n_clusters,
            "n_core_points": n_core,
            "n_border_points": n_border,
            "n_noise": n_noise,
            "pct_noise": pct_noise,
            "eps_effective": effective_eps,
            "eps_rule": eps_rule,
        },
        "warnings": warnings_list,
        "interpretation": (
            f"Em {d}D ({', '.join(used_cols)}, n = {n}) com ε = {effective_eps:.2f} ({eps_rule}) e min_samples = {min_samples}, "
            f"o DBSCAN formou {n_clusters} cluster(s) denso(s) ({n_core} pontos centrais, {n_border} fronteira) e rotulou "
            f"{n_noise} registro(s) ({pct_noise:.2f}%) como ruído estrutural — não equivalente a erro automático de dados."
        ),
    }


def detect_outliers_dbscan(
    df: pd.DataFrame, cols: list[str], eps: float | None = None, min_samples: int = 8
) -> pd.Series:
    """Detecção de anomalias via DBSCAN (pontos de ruído com label == -1)."""
    return analyze_dbscan(df, cols, eps=eps, min_samples=min_samples)["mask"]
