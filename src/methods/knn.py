"""
knn.py
======
K-NN (K-Nearest Neighbors) para Detecção de Anomalias (Ramaswamy et al., 2000),
usando distância euclidiana padronizada ao k-ésimo vizinho mais próximo (`largest`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._anomaly_common import not_applicable_anomaly, prepare_numeric_matrix, quantile_cutoff

KNN_THEORY: dict[str, str] = {
    "key": "knn",
    "code": "K-NN Anomalias",
    "name": "K-Nearest Neighbors — Distância ao k-ésimo Vizinho (2000)",
    "category": "Multivariado / Univariado · Baseado em Distância (Sem PyOD)",
    "formula": r"\[\text{Score}_{\text{KNN}}(x_i) = d\!\left(x_i,\, N_k(x_i)\right) \quad (\text{distância Euclidiana padronizada ao } k\text{-ésimo vizinho})\]",
    "theory": (
        "Após padronização Z (StandardScaler), mede a distância euclidiana ao k-ésimo vizinho mais próximo ('largest', "
        "Ramaswamy et al., 2000 — distinta da distância média ou mediana dos k vizinhos) excluindo estritamente a "
        "própria observação mesmo diante de linhas duplicadas. Maiores distâncias sinalizam baixa densidade no espaço."
    ),
    "why_use": (
        "Em 7D captura combinações atípicas invisíveis em análises marginais. Em 1D discreto (ex.: pontos inteiros), "
        "observações repetidas geram distância nula e empates na fronteira do quantil (1 − contamination)."
    ),
}


def analyze_knn(
    df: pd.DataFrame,
    cols: list[str],
    *,
    contamination: float = 0.05,
    n_neighbors: int = 5,
    scope: str | None = None,
) -> dict:
    """Executa K-NN (k-ésimo vizinho) padronizado com validação transparente de k e empates."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    active_scope = scope or ("univariate" if len(cols) == 1 else "multivariate")
    label = f"K-NN · k-ésimo Vizinho (k = {n_neighbors}, {contamination:.0%})"
    req_params = {"n_neighbors": n_neighbors, "contamination": contamination, "variant": "kth_distance"}

    if n_neighbors < 1 or not (0.0 < contamination < 0.5):
        return not_applicable_anomaly(
            df.index, method="knn", method_label=label, cols=cols, scope=active_scope,
            requested_params=req_params, reason=f"parâmetros inválidos (k = {n_neighbors}, contamination = {contamination}).",
        )

    prep = prepare_numeric_matrix(df, cols, min_rows=3)
    if not prep["ok"]:
        return not_applicable_anomaly(
            df.index, method="knn", method_label=label, cols=cols, scope=active_scope,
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
        effective_k = n - 1
        warnings_list.append(
            f"n_neighbors solicitado ({n_neighbors}) excede n − 1 ({n - 1}); ajustado explicitamente para k_efetivo = {effective_k}."
        )

    X = StandardScaler().fit_transform(X_raw)
    # kneighbors() sem argumento exclui automaticamente o próprio índice (mesmo em duplicatas exatas)
    nn = NearestNeighbors(n_neighbors=effective_k, metric="euclidean").fit(X)
    distances, _ = nn.kneighbors()
    kth_dist = distances[:, -1]

    is_out, qinfo = quantile_cutoff(kth_dist, contamination)
    if qinfo["n_tied_at_threshold"] > 0:
        warnings_list.append(
            f"Empates discretos no limiar d_k = {qinfo['threshold']:.4f}: {qinfo['n_tied_at_threshold']} registro(s) "
            f"empatado(s) mantido(s) como normais pela comparação estrita (>), resultando em {qinfo['pct_detected']:.2f}%."
        )

    mask = pd.Series(False, index=df.index)
    mask.loc[clean_df.index] = is_out
    scores = pd.Series(kth_dist, index=clean_df.index, dtype=float)

    return {
        "method": "knn",
        "method_label": f"K-NN · k-ésimo Vizinho (k = {effective_k}, {contamination:.0%})",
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
        "score_label": f"Distância euclidiana ao {effective_k}.º vizinho",
        "threshold": qinfo["threshold"],
        "comparison_rule": f"d_k(x) > {qinfo['threshold']:.4f} (quantil {1.0 - contamination:.0%}; estrito)",
        "requested_params": req_params,
        "effective_params": {
            "n_neighbors": effective_k,
            "contamination": contamination,
            "metric": "euclidean",
            "variant": "kth_neighbor_distance (excluindo auto-índice)",
            "standardization": "StandardScaler",
        },
        "details": {
            **qinfo,
            "n_zero_dist": int((kth_dist == 0.0).sum()),
            "score_median": round(float(np.median(kth_dist)), 4),
            "score_max": round(float(kth_dist.max()), 4),
        },
        "warnings": warnings_list,
        "interpretation": (
            f"Com StandardScaler e k_efetivo = {effective_k} ({', '.join(used_cols)}, n = {n}), "
            f"{qinfo['n_detected']} registro(s) ({qinfo['pct_detected']:.2f}%) apresentaram distância ao {effective_k}.º "
            f"vizinho superior a {qinfo['threshold']:.4f} (corte ajustado por contamination = {contamination:.2f})."
        ),
    }


def detect_outliers_knn(
    df: pd.DataFrame, cols: list[str], contamination: float = 0.05, n_neighbors: int = 5
) -> pd.Series:
    """Detecção de anomalias via K-Nearest Neighbors (máscara booleana)."""
    return analyze_knn(df, cols, contamination=contamination, n_neighbors=n_neighbors)["mask"]
