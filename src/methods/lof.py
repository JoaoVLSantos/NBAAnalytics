"""
lof.py
======
LOF (Local Outlier Factor — Breunig et al., 2000) em modo `novelty=False`
para detecção de outliers na própria amostra observada.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ._anomaly_common import not_applicable_anomaly, prepare_numeric_matrix

LOF_THEORY: dict[str, str] = {
    "key": "lof",
    "code": "LOF",
    "name": "Local Outlier Factor (Breunig et al., 2000)",
    "category": "Multivariado / Univariado · Densidade Local Relativa",
    "formula": r"\[\text{LOF}_k(x_i) = \frac{\frac{1}{k}\sum_{o \in N_k(x_i)} \text{lrd}_k(o)}{\text{lrd}_k(x_i)} \quad (\text{menor densidade local se } \text{LOF}_k \gg 1)\]",
    "theory": (
        "Usa distância de alcançabilidade e densidade local lrd_k comparando cada ponto aos seus k vizinhos em espaço "
        "padronizado (StandardScaler). Utiliza modo padrão de treinamento (novelty = False, distinto de novelty = True "
        "para novos registros). No scikit-learn, negative_outlier_factor_ retorna −LOF_k (inliers ≈ −1; outliers ≪ −1), "
        "reportando-se aqui LOF_k = −negative_outlier_factor_ (> 1 indica menor densidade local)."
    ),
    "why_use": (
        "Detecta anomalias locais em dados com densidades heterogêneas entre equipes/estilos. Limitação em contagens "
        "discretas 1D: mais de k pontos idênticos geram k-distância nula, podendo provocar instabilidade numérica na lrd_k."
    ),
}


def analyze_lof(
    df: pd.DataFrame,
    cols: list[str],
    *,
    contamination: float = 0.05,
    n_neighbors: int = 20,
    scope: str | None = None,
) -> dict:
    """Executa LOF padronizado (novelty=False), registrando ajustes de k e avisos do solver."""
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler

    active_scope = scope or ("univariate" if len(cols) == 1 else "multivariate")
    label = f"LOF · Densidade Local (k = {n_neighbors}, {contamination:.0%})"
    req_params = {"n_neighbors": n_neighbors, "contamination": contamination, "novelty": False}

    if n_neighbors < 1 or not (0.0 < contamination < 0.5):
        return not_applicable_anomaly(
            df.index, method="lof", method_label=label, cols=cols, scope=active_scope,
            requested_params=req_params, reason=f"parâmetros inválidos (k={n_neighbors}, contamination={contamination}).",
        )

    prep = prepare_numeric_matrix(df, cols, min_rows=4)
    if not prep["ok"]:
        return not_applicable_anomaly(
            df.index, method="lof", method_label=label, cols=cols, scope=active_scope,
            requested_params=req_params, reason=prep["reason"],
            n_valid=prep["n_valid"], n_missing_dropped=prep["n_missing_dropped"],
        )

    clean_df = prep["clean_df"]
    X_raw = prep["X_raw"]
    used_cols = prep["used_cols"]
    n = len(clean_df)

    warnings_list: list[str] = []
    if prep["constant_cols"]:
        warnings_list.append(f"Coluna(s) constante(s) removida(s): {', '.join(prep['constant_cols'])}.")

    effective_k = n_neighbors
    if effective_k >= n:
        effective_k = max(2, n - 1)
        warnings_list.append(
            f"n_neighbors solicitado ({n_neighbors}) ≥ n ({n}); ajustado explicitamente para k_efetivo = {effective_k}."
        )

    X = StandardScaler().fit_transform(X_raw)
    lof = LocalOutlierFactor(n_neighbors=effective_k, contamination=contamination, metric="euclidean", novelty=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preds = lof.fit_predict(X)

    for w in caught:
        msg = str(w.message).strip()
        if msg and msg not in warnings_list:
            warnings_list.append(f"Aviso LOF (dados discretos/duplicados): {msg}")

    lof_scores = -lof.negative_outlier_factor_
    cutoff = float(-lof.offset_)
    is_out = preds == -1
    n_out = int(is_out.sum())
    pct_out = round(n_out / n * 100.0, 2)
    n_tied = int((np.isclose(lof_scores, cutoff, rtol=1e-12, atol=1e-12) & (~is_out)).sum())

    mask = pd.Series(False, index=df.index)
    mask.loc[clean_df.index] = is_out
    scores = pd.Series(lof_scores, index=clean_df.index, dtype=float)

    return {
        "method": "lof",
        "method_label": f"LOF · Densidade Local (k = {effective_k}, {contamination:.0%})",
        "scope": active_scope,
        "dimensionality": len(used_cols),
        "variables": used_cols,
        "applicable": True,
        "status": "ok",
        "reason": "",
        "n_valid": n,
        "n_missing_dropped": prep["n_missing_dropped"],
        "n_outliers": n_out,
        "pct_outliers": pct_out,
        "mask": mask,
        "scores": scores,
        "score_label": "Escore LOF_k (−negative_outlier_factor_)",
        "threshold": round(cutoff, 4),
        "comparison_rule": f"LOF_k > {cutoff:.4f} (novelty=False, contamination={contamination:.2f})",
        "requested_params": req_params,
        "effective_params": {
            "n_neighbors": effective_k,
            "contamination": contamination,
            "metric": "euclidean",
            "novelty": False,
            "standardization": "StandardScaler",
        },
        "details": {
            "threshold": round(cutoff, 4),
            "n_tied_at_threshold": n_tied,
            "score_median": round(float(np.median(lof_scores)), 4),
            "score_max": round(float(lof_scores.max()), 4),
        },
        "warnings": warnings_list,
        "interpretation": (
            f"O LOF (novelty=False, k_efetivo = {effective_k}, {', '.join(used_cols)}, n = {n}) identificou "
            f"{n_out} ponto(s) ({pct_out:.2f}%) com densidade local inferior à vizinhança (LOF_k > {cutoff:.4f})."
        ),
    }


def detect_outliers_lof(
    df: pd.DataFrame, cols: list[str], contamination: float = 0.05, n_neighbors: int = 20
) -> pd.Series:
    """Detecção de anomalias por densidade local relativa via LOF (máscara booleana)."""
    return analyze_lof(df, cols, contamination=contamination, n_neighbors=n_neighbors)["mask"]
