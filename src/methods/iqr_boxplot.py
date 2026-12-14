"""
iqr_boxplot.py
==============
Detecção de outliers pelo Intervalo Interquartil (Cercas de Tukey / Boxplot, 1977).
"""

from __future__ import annotations

import pandas as pd

IQR_THEORY: dict[str, str] = {
    "key": "iqr",
    "code": "IQR / Boxplot",
    "name": "Intervalo Interquartil (Cercas de Tukey) & Extremos",
    "category": "Univariado · Não-paramétrico",
    "formula": r"\[\text{IQR} = Q_3 - Q_1, \quad \text{LI} = Q_1 - k\cdot\text{IQR}, \quad \text{LS} = Q_3 + k\cdot\text{IQR} \;\;(k \in \{1{,}5;\; 3{,}0\})\]",
    "theory": (
        "Utiliza os quartis amostrais Q₁ e Q₃ (interpolação linear / Hyndman-Fan tipo 7), onde IQR = Q₃ − Q₁ "
        "mede a dispersão dos 50% centrais. No Boxplot de Tukey (1977), diferenciam-se as cercas teóricas [LI, LS] "
        "dos bigodes observados (mínimo ≥ LI e máximo ≤ LS). Pontos estritamente fora das cercas (< LI ou > LS) "
        "são classificados como outliers; valores exatamente sobre LI ou LS não são classificados."
    ),
    "why_use": (
        "Não pressupõe normalidade e possui ponto de ruptura de 25%, resistindo ao efeito de mascaramento. "
        "Em distribuições discretas muito concentradas pode ocorrer IQR = 0 (Q₁ = Q₃): nessa situação, LI = LS = Q₁ "
        "e qualquer valor diferente da mediana excede as cercas estatísticas sem implicar erro automático no dado."
    ),
}


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Cercas teóricas de Tukey: [Q1 - k·IQR, Q3 + k·IQR] (quartis lineares / tipo 7)."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return 0.0, 0.0
    q1, q3 = clean.quantile([0.25, 0.75], interpolation="linear")
    iqr = float(q3 - q1)
    return float(q1 - k * iqr), float(q3 + k * iqr)


def detect_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Máscara booleana dos outliers pelo critério estrito x < LI ou x > LS (NaN -> False)."""
    num = pd.to_numeric(series, errors="coerce")
    clean = num.dropna()
    if clean.empty:
        return pd.Series(False, index=series.index)
    lower, upper = iqr_bounds(clean, k)
    return ((num < lower) | (num > upper)).fillna(False)


def analyze_iqr(df: pd.DataFrame, col: str, *, k: float = 1.5) -> dict:
    """Executa diagnóstico completo de IQR separando cercas teóricas, bigodes e extremos."""
    method_key = "iqr_ext" if k >= 3.0 else "iqr"
    method_label = f"IQR / Boxplot {'Extremo' if k >= 3.0 else 'Moderado'} (k = {k:.1f})"

    if col not in df.columns:
        return _not_applicable_iqr(df.index, col, method_key, method_label, k, f"coluna '{col}' ausente.")

    raw_num = pd.to_numeric(df[col], errors="coerce")
    clean = raw_num.dropna()
    n_valid = int(len(clean))
    n_missing = int(len(df) - n_valid)
    if n_valid == 0:
        return _not_applicable_iqr(df.index, col, method_key, method_label, k, "nenhuma observação numérica válida.")

    q1, q3 = [float(v) for v in clean.quantile([0.25, 0.75], interpolation="linear")]
    iqr = float(q3 - q1)
    lower_fence = float(q1 - k * iqr)
    upper_fence = float(q3 + k * iqr)

    low_mask = (raw_num < lower_fence).fillna(False)
    high_mask = (raw_num > upper_fence).fillna(False)
    mask = low_mask | high_mask
    inliers = clean.loc[~mask.loc[clean.index]]

    lower_whisker = float(inliers.min()) if not inliers.empty else None
    upper_whisker = float(inliers.max()) if not inliers.empty else None
    n_low = int(low_mask.sum())
    n_high = int(high_mask.sum())
    n_out = int(mask.sum())
    pct_out = round(n_out / n_valid * 100.0, 2)

    warnings_list: list[str] = []
    if iqr == 0.0:
        warnings_list.append(
            f"IQR = 0 em {col} (Q₁ = Q₃ = {q1:.3g}): ao menos 50% das observações concentram-se no mesmo valor, "
            "logo LI = LS = Q₁ e qualquer valor distinto é sinalizado pelas cercas."
        )
    if float(clean.min()) == float(clean.max()):
        warnings_list.append(f"Distribuição constante em {col} (todos os valores = {q1:.3g}).")

    # Distância padronizada às cercas apenas como escore informativo (0 dentro de [LI, LS])
    scores = pd.Series(0.0, index=clean.index, dtype=float)
    denom = iqr if iqr > 0 else 1.0
    below = clean < lower_fence
    above = clean > upper_fence
    scores.loc[below] = (lower_fence - clean.loc[below]) / denom
    scores.loc[above] = (clean.loc[above] - upper_fence) / denom

    interpretation = (
        f"Na configuração univariada ({col}, n = {n_valid}), o critério IQR (k = {k:.1f}; "
        f"cercas [{lower_fence:.2f} ; {upper_fence:.2f}]) classificou {n_out} registro(s) ({pct_out:.2f}%): "
        f"{n_low} inferior(es) e {n_high} superior(es). Trata-se de extremos estatísticos em relação à distribuição "
        "analisada, sem evidência automática de erro nos dados."
    )

    return {
        "method": method_key,
        "method_label": method_label,
        "scope": "univariate",
        "dimensionality": 1,
        "variables": [col],
        "applicable": True,
        "status": "ok",
        "reason": "",
        "n_valid": n_valid,
        "n_missing_dropped": n_missing,
        "n_outliers": n_out,
        "pct_outliers": pct_out,
        "mask": mask,
        "scores": scores,
        "score_label": "Desvio além da cerca (em unidades de IQR)",
        "threshold": {"lower_fence": round(lower_fence, 4), "upper_fence": round(upper_fence, 4)},
        "comparison_rule": f"x < {lower_fence:.3f} ou x > {upper_fence:.3f} (limites inclusos)",
        "requested_params": {"k": k, "quantile_method": "linear"},
        "effective_params": {"k": k, "quantile_method": "linear (type 7)"},
        "details": {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_fence": round(lower_fence, 4),
            "upper_fence": round(upper_fence, 4),
            "lower_whisker": round(lower_whisker, 4) if lower_whisker is not None else None,
            "upper_whisker": round(upper_whisker, 4) if upper_whisker is not None else None,
            "n_low": n_low,
            "n_high": n_high,
            "iqr_zero": bool(iqr == 0.0),
        },
        "warnings": warnings_list,
        "interpretation": interpretation,
    }


def _not_applicable_iqr(
    index: pd.Index, col: str, method_key: str, method_label: str, k: float, reason: str
) -> dict:
    return {
        "method": method_key,
        "method_label": method_label,
        "scope": "univariate",
        "dimensionality": 1,
        "variables": [col],
        "applicable": False,
        "status": "not_applicable",
        "reason": reason,
        "n_valid": 0,
        "n_missing_dropped": int(len(index)),
        "n_outliers": None,
        "pct_outliers": None,
        "mask": pd.Series(False, index=index),
        "scores": None,
        "score_label": "—",
        "threshold": None,
        "comparison_rule": "—",
        "requested_params": {"k": k},
        "effective_params": {"k": k},
        "details": {},
        "warnings": [f"IQR não aplicável: {reason}"],
        "interpretation": f"Método IQR não aplicável para {col}: {reason}",
    }
