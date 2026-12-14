"""
zscore.py
=========
Detecção de outliers pelo Z-Score Clássico (média e desvio padrão amostral) e Z-Score Modificado (MAD).
"""

from __future__ import annotations

import pandas as pd

MAD_SCALE_FACTOR = 0.6745

ZSCORE_THEORY: dict[str, str] = {
    "key": "zscore",
    "code": "Z-Score",
    "name": "Z-Score Clássico (Desvio Padrão) & Modificado (MAD)",
    "category": "Univariado · Paramétrico / Robusto",
    "formula": r"\[z_i = \frac{x_i - \bar{x}}{s}\;(|z_i| > 3{,}0) \qquad \text{e} \qquad M_i = \frac{0{,}6745\,(x_i - \text{Md})}{\text{MAD}}\;(|M_i| > 3{,}5)\]",
    "theory": (
        "O Z-Score clássico padroniza x_i pela média x̄ e pelo desvio padrão amostral s (ddof = 1). Pode ser calculado "
        "sem pressupor normalidade, mas a regra probabilística (~99,73% em [x̄ ± 3s]) depende de normalidade aproximada "
        "e é sensível a valores extremos (que inflam s — efeito masking) e à assimetria. O Z-Score modificado de "
        "Iglewicz & Hoaglin (1993) substitui x̄ e s pela mediana e pelo Desvio Absoluto Mediano (MAD)."
    ),
    "why_use": (
        "Permite comparar desvios em escala adimensional. Quando a distribuição é assimétrica ou possui extremos "
        "severos, o Z-Score modificado (MAD) evita colapso de sensibilidade, exceto quando MAD = 0 (>50% de empates "
        "na mediana), caso em que o detector retorna estado não aplicável sem fabricar infinitos."
    ),
}


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Máscara booleana pelo Z-score clássico |z| > threshold (ddof = 1)."""
    num = pd.to_numeric(series, errors="coerce")
    clean = num.dropna()
    if len(clean) < 2:
        return pd.Series(False, index=series.index)
    std = float(clean.std(ddof=1))
    if pd.isna(std) or std == 0.0:
        return pd.Series(False, index=series.index)
    z = (num - float(clean.mean())) / std
    return (z.abs() > threshold).fillna(False)


def detect_outliers_modified_zscore(series: pd.Series, threshold: float = 3.5) -> pd.Series:
    """Z-score modificado (Iglewicz & Hoaglin) — retorna False se MAD = 0 ou n < 2."""
    num = pd.to_numeric(series, errors="coerce")
    clean = num.dropna()
    if len(clean) < 2:
        return pd.Series(False, index=series.index)
    median = float(clean.median())
    mad = float((clean - median).abs().median())
    if pd.isna(mad) or mad == 0.0:
        return pd.Series(False, index=series.index)
    mz = MAD_SCALE_FACTOR * (num - median) / mad
    return (mz.abs() > threshold).fillna(False)


def analyze_zscore(df: pd.DataFrame, col: str, *, threshold: float = 3.0) -> dict:
    """Análise univariada completa pelo Z-Score clássico (ddof = 1)."""
    label = f"Z-Score Clássico (|z| > {threshold:.1f})"
    if col not in df.columns:
        return _not_applicable_z(df.index, col, "zscore", label, {"threshold": threshold}, f"coluna '{col}' ausente.")

    num = pd.to_numeric(df[col], errors="coerce")
    clean = num.dropna()
    n_valid = int(len(clean))
    n_missing = int(len(df) - n_valid)
    if n_valid < 2:
        return _not_applicable_z(
            df.index, col, "zscore", label, {"threshold": threshold, "ddof": 1},
            f"amostra insuficiente (n = {n_valid} < 2).",
        )

    mean_val = float(clean.mean())
    std_val = float(clean.std(ddof=1))
    if pd.isna(std_val) or std_val == 0.0:
        return _not_applicable_z(
            df.index, col, "zscore", label, {"threshold": threshold, "ddof": 1},
            f"desvio padrão amostral nulo (s = 0 em {col}: série constante).",
        )

    scores = ((clean - mean_val) / std_val).abs()
    mask = pd.Series(False, index=df.index)
    mask.loc[scores.index] = scores > threshold
    n_out = int(mask.sum())
    pct_out = round(n_out / n_valid * 100.0, 2)

    warnings_list = [
        "Limiar |z| > 3,0 assume referência aproximada à Normal para interpretação probabilística (~0,27% nas caudas) e sofre influência de extremos em x̄ e s."
    ]

    return {
        "method": "zscore",
        "method_label": label,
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
        "score_label": "|z_i|",
        "threshold": float(threshold),
        "comparison_rule": f"|z_i| > {threshold:.2f} (s com ddof = 1)",
        "requested_params": {"threshold": threshold, "ddof": 1},
        "effective_params": {"threshold": threshold, "ddof": 1},
        "details": {
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "ddof": 1,
            "max_abs_z": round(float(scores.max()), 4),
        },
        "warnings": warnings_list,
        "interpretation": (
            f"Em {col} (n = {n_valid}, x̄ = {mean_val:.2f}, s = {std_val:.2f}), {n_out} observação(ões) "
            f"({pct_out:.2f}%) apresentaram |z| > {threshold:.1f}. Esse resultado sinaliza afastamento em desvios-padrão, "
            "não significando automaticamente erro de medição."
        ),
    }


def analyze_modified_zscore(df: pd.DataFrame, col: str, *, threshold: float = 3.5) -> dict:
    """Análise univariada completa pelo Z-Score modificado via MAD (Iglewicz & Hoaglin, 1993)."""
    label = f"Z-Score Modificado / MAD (|M_i| > {threshold:.1f})"
    if col not in df.columns:
        return _not_applicable_z(df.index, col, "mod_zscore", label, {"threshold": threshold}, f"coluna '{col}' ausente.")

    num = pd.to_numeric(df[col], errors="coerce")
    clean = num.dropna()
    n_valid = int(len(clean))
    n_missing = int(len(df) - n_valid)
    if n_valid < 2:
        return _not_applicable_z(
            df.index, col, "mod_zscore", label, {"threshold": threshold, "scale_factor": MAD_SCALE_FACTOR},
            f"amostra insuficiente (n = {n_valid} < 2).",
        )

    median_val = float(clean.median())
    mad_val = float((clean - median_val).abs().median())
    if pd.isna(mad_val) or mad_val == 0.0:
        return _not_applicable_z(
            df.index, col, "mod_zscore", label, {"threshold": threshold, "scale_factor": MAD_SCALE_FACTOR},
            f"MAD = 0 em {col} (mais de 50% das observações coincidem com a mediana {median_val:.3g}); divisão por zero bloqueada sem classificações artificiais.",
        )

    scores = (MAD_SCALE_FACTOR * (clean - median_val) / mad_val).abs()
    mask = pd.Series(False, index=df.index)
    mask.loc[scores.index] = scores > threshold
    n_out = int(mask.sum())
    pct_out = round(n_out / n_valid * 100.0, 2)

    return {
        "method": "mod_zscore",
        "method_label": label,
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
        "score_label": "|M_i|",
        "threshold": float(threshold),
        "comparison_rule": f"|0,6745·(x_i − Md)/MAD| > {threshold:.2f}",
        "requested_params": {"threshold": threshold, "scale_factor": MAD_SCALE_FACTOR},
        "effective_params": {"threshold": threshold, "scale_factor": MAD_SCALE_FACTOR},
        "details": {
            "median": round(median_val, 4),
            "mad": round(mad_val, 4),
            "scale_factor": MAD_SCALE_FACTOR,
            "max_abs_mz": round(float(scores.max()), 4),
        },
        "warnings": [],
        "interpretation": (
            f"Pelo Z-Score Modificado em {col} (Md = {median_val:.2f}, MAD = {mad_val:.2f}), {n_out} registro(s) "
            f"({pct_out:.2f}%) excederam |M_i| > {threshold:.1f}. Por usar mediana e MAD, a referência não é inflada por caudas extremas."
        ),
    }


def _not_applicable_z(
    index: pd.Index, col: str, method_key: str, label: str, params: dict, reason: str
) -> dict:
    return {
        "method": method_key,
        "method_label": label,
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
        "requested_params": params,
        "effective_params": params,
        "details": {},
        "warnings": [reason],
        "interpretation": f"{label} não aplicável em {col}: {reason}",
    }
