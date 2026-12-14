"""
_anomaly_common.py
==================
Utilitários compartilhados para detectores de anomalias (`ecod`, `knn`, `dbscan`, `lof`):
preparação padronizada de matriz, checagem de colunas constantes, estatísticas de empate
no corte por quantil e estrutura canônica de resultado.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def prepare_numeric_matrix(
    df: pd.DataFrame,
    cols: list[str],
    *,
    min_rows: int = 3,
) -> dict[str, Any]:
    """Extrai matriz numérica limpa removendo NaNs e detectando colunas constantes."""
    present_cols = [c for c in cols if c in df.columns]
    if not present_cols:
        return {
            "ok": False,
            "reason": f"nenhuma das colunas solicitadas ({', '.join(cols)}) está presente.",
            "n_valid": 0,
            "n_missing_dropped": int(len(df)),
        }

    num_df = df[present_cols].apply(pd.to_numeric, errors="coerce")
    clean_df = num_df.dropna()
    n_valid = int(len(clean_df))
    n_missing_dropped = int(len(df) - n_valid)

    if n_valid < min_rows:
        return {
            "ok": False,
            "reason": f"amostra válida insuficiente (n = {n_valid} < {min_rows}).",
            "n_valid": n_valid,
            "n_missing_dropped": n_missing_dropped,
        }

    varied_cols: list[str] = []
    constant_cols: list[str] = []
    for c in present_cols:
        vals = clean_df[c].to_numpy(dtype=float)
        if np.std(vals) > 0.0:
            varied_cols.append(c)
        else:
            constant_cols.append(c)

    if not varied_cols:
        return {
            "ok": False,
            "reason": f"variância nula em todas as colunas analisadas ({', '.join(present_cols)}).",
            "n_valid": n_valid,
            "n_missing_dropped": n_missing_dropped,
        }

    return {
        "ok": True,
        "clean_df": clean_df,
        "X_raw": clean_df[varied_cols].to_numpy(dtype=float),
        "used_cols": varied_cols,
        "constant_cols": constant_cols,
        "n_valid": n_valid,
        "n_missing_dropped": n_missing_dropped,
    }


def quantile_cutoff(scores: np.ndarray, contamination: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Classifica `scores > Q_(1 - contamination)` e contabiliza empates exatos na fronteira."""
    threshold = float(np.quantile(scores, 1.0 - contamination))
    is_above = scores > threshold
    is_tied = np.isclose(scores, threshold, rtol=1e-12, atol=1e-12) & (~is_above)
    return is_above, {
        "threshold": round(threshold, 4),
        "n_above": int(is_above.sum()),
        "n_tied_at_threshold": int(is_tied.sum()),
        "n_detected": int(is_above.sum()),
        "pct_detected": round(float(is_above.mean() * 100.0), 2) if len(scores) else 0.0,
    }


def not_applicable_anomaly(
    index: pd.Index,
    *,
    method: str,
    method_label: str,
    cols: list[str],
    scope: str,
    requested_params: dict[str, Any],
    reason: str,
    n_valid: int = 0,
    n_missing_dropped: int = 0,
) -> dict[str, Any]:
    """Retorna estrutura canônica para detector não aplicável sem fabricar números."""
    return {
        "method": method,
        "method_label": method_label,
        "scope": scope,
        "dimensionality": len(cols),
        "variables": list(cols),
        "applicable": False,
        "status": "not_applicable",
        "reason": reason,
        "n_valid": n_valid,
        "n_missing_dropped": n_missing_dropped or int(len(index)),
        "n_outliers": None,
        "pct_outliers": None,
        "mask": pd.Series(False, index=index),
        "scores": None,
        "score_label": "—",
        "threshold": None,
        "comparison_rule": "—",
        "requested_params": requested_params,
        "effective_params": dict(requested_params),
        "details": {},
        "warnings": [reason],
        "interpretation": f"{method_label} não aplicável ({', '.join(cols)}): {reason}",
    }
