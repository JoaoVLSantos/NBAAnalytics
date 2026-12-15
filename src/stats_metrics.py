"""
stats_metrics.py
================
Medidas de estatística descritiva univariada e integração com o detector IQR (Etapa 3).

Convenções adotadas:
    * Variância e desvio padrão AMOSTRAIS (ddof = 1), unidades quadráticas vs. originais.
    * Quartis calculados por interpolação linear (Hyndman & Fan tipo 7, padrão pandas/NumPy).
    * Assimetria ajustada de Fisher-Pearson (G₁) via `scipy.stats.skew(..., bias=False)`.
    * Cercas e máscara de outliers reutilizam exclusivamente `src.methods.iqr_boxplot.analyze_iqr`.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .methods.iqr_boxplot import analyze_iqr

_DEC = 2
_DEC_SHAPE = 3


def _round(value: Any, ndigits: int = _DEC) -> float | None:
    """Converte para float nativo arredondado; NaN/inf retornam None."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, ndigits)


def _compute_modes(clean: pd.Series) -> dict[str, Any]:
    """Retorna todas as modas, frequência modal e tipologia (unimodal, bimodal, multimodal, amodal)."""
    n_unique = int(clean.nunique())
    if clean.empty or n_unique == 0:
        return {
            "modes": [],
            "modes_raw": [],
            "mode": None,
            "mode_freq": 0,
            "n_modes": 0,
            "mode_informative": False,
            "mode_type": "Indefinida (sem dados)",
        }

    if n_unique == 1:
        val = float(clean.iloc[0])
        return {
            "modes": [_round(val)],
            "modes_raw": [val],
            "mode": _round(val),
            "mode_freq": int(clean.size),
            "n_modes": 1,
            "mode_informative": True,
            "mode_type": "Unimodal (distribuição constante)",
        }

    vc = clean.value_counts()
    max_freq = int(vc.max())
    min_freq = int(vc.min())
    if max_freq == min_freq:
        return {
            "modes": [],
            "modes_raw": [],
            "mode": None,
            "mode_freq": max_freq,
            "n_modes": 0,
            "mode_informative": False,
            "mode_type": f"Sem moda destacada (todos os {n_unique} valores têm frequência {max_freq})",
        }

    sorted_modes = sorted(float(v) for v in vc[vc == max_freq].index.tolist())
    n_modes = len(sorted_modes)
    if n_modes == 1:
        m_type = "Unimodal"
    elif n_modes == 2:
        m_type = "Bimodal"
    else:
        m_type = f"Multimodal ({n_modes} modas)"

    rounded_modes = [_round(m) for m in sorted_modes if _round(m) is not None]
    return {
        "modes": rounded_modes,
        "modes_raw": sorted_modes,
        "mode": rounded_modes[0] if rounded_modes else None,
        "mode_freq": max_freq,
        "n_modes": n_modes,
        "mode_informative": True,
        "mode_type": m_type,
    }


def _empty_result(n_missing: int, iqr_k: float) -> dict[str, Any]:
    """Resultado canônico quando não existem observações válidas."""
    null_keys = [
        "mean", "median", "mode", "min", "max", "range", "q1", "q3", "iqr",
        "variance", "std", "cv_pct", "skewness", "lower_fence", "upper_fence",
        "lower_whisker", "upper_whisker", "n_outliers_low", "n_outliers_high",
        "n_outliers", "pct_outliers", "dr_iqr_median", "ratio_range_iqr",
    ]
    res: dict[str, Any] = {k: None for k in null_keys}
    res.update({
        "applicable": False,
        "n": 0,
        "n_missing": n_missing,
        "modes": [],
        "mode_freq": 0,
        "n_modes": 0,
        "mode_informative": False,
        "mode_type": "Indefinida (sem observações válidas)",
        "iqr_k": iqr_k,
        "iqr_zero": False,
        "pct_within_iqr": None,
        "warnings": ["Nenhuma observação numérica válida no recorte selecionado."],
        "raw": {},
    })
    return res


def calculate_univariate_stats(series: pd.Series, *, iqr_k: float = 1.5) -> dict[str, Any]:
    """Calcula medidas descritivas completas e integra cercas/outliers via `analyze_iqr`."""
    numeric = pd.to_numeric(series, errors="coerce")
    numeric = numeric.mask(np.isinf(numeric))
    clean = numeric.dropna()
    n = int(clean.size)
    n_missing = int(numeric.size - n)

    if n == 0:
        return _empty_result(n_missing, iqr_k)

    mean_raw = float(clean.mean())
    median_raw = float(clean.median())
    mode_info = _compute_modes(clean)

    min_raw = float(clean.min())
    max_raw = float(clean.max())
    range_raw = float(max_raw - min_raw)
    q1_raw = float(clean.quantile(0.25, interpolation="linear"))
    q3_raw = float(clean.quantile(0.75, interpolation="linear"))
    iqr_raw = float(q3_raw - q1_raw)

    variance_raw = float(clean.var(ddof=1)) if n > 1 else None
    std_raw = float(clean.std(ddof=1)) if n > 1 else None
    cv_raw = (std_raw / mean_raw) * 100.0 if (std_raw is not None and mean_raw > 0.0) else None

    skew_raw: float | None = None
    if n >= 3 and std_raw is not None and std_raw > 0.0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sk = float(stats.skew(clean.to_numpy(dtype=float), bias=False))
            if not math.isnan(sk) and not math.isinf(sk):
                skew_raw = sk

    # Integração com a Etapa 3 (sem reimplementar IQR)
    iqr_analysis = analyze_iqr(clean.to_frame(name="_X"), "_X", k=iqr_k)
    iqr_det = iqr_analysis["details"]
    lower_fence = float(iqr_det["lower_fence"])
    upper_fence = float(iqr_det["upper_fence"])
    lower_whisker = iqr_det["lower_whisker"]
    upper_whisker = iqr_det["upper_whisker"]

    # Proporção real dentro de [Q1, Q3] (importante em variáveis discretas com empates)
    pct_within_iqr = float(((clean >= q1_raw) & (clean <= q3_raw)).mean() * 100.0)
    dr_raw = (iqr_raw / median_raw) * 100.0 if median_raw != 0.0 else None
    ra_raw = (range_raw / iqr_raw) if iqr_raw > 0.0 else None

    warnings_list: list[str] = list(iqr_analysis["warnings"])
    if n == 1:
        warnings_list.append("Com n = 1, variância, desvio padrão (ddof=1), CV e assimetria são indefinidos.")
    elif std_raw == 0.0:
        warnings_list.append("Distribuição constante (s = 0, IQR = 0): assimetria é indefinida.")
    if mean_raw == 0.0 and n > 1:
        warnings_list.append("Média igual a zero: Coeficiente de Variação (CV) é matematicamente indefinido.")
    elif mean_raw < 0.0 and n > 1:
        warnings_list.append(
            "Média negativa: Coeficiente de Variação (CV) só é válido para escalas de razão estritamente positivas."
        )

    raw_values = {
        "n": n,
        "mean": mean_raw,
        "median": median_raw,
        "modes": mode_info["modes_raw"],
        "min": min_raw,
        "max": max_raw,
        "range": range_raw,
        "q1": q1_raw,
        "q3": q3_raw,
        "iqr": iqr_raw,
        "variance": variance_raw,
        "std": std_raw,
        "cv_pct": cv_raw,
        "skewness": skew_raw,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "lower_whisker": lower_whisker,
        "upper_whisker": upper_whisker,
        "dr_iqr_median": dr_raw,
        "ratio_range_iqr": ra_raw,
        "pct_within_iqr": pct_within_iqr,
    }

    return {
        "applicable": True,
        "n": n,
        "n_missing": n_missing,
        "mean": _round(mean_raw),
        "median": _round(median_raw),
        "mode": mode_info["mode"],
        "modes": mode_info["modes"],
        "mode_freq": mode_info["mode_freq"],
        "n_modes": mode_info["n_modes"],
        "mode_informative": mode_info["mode_informative"],
        "mode_type": mode_info["mode_type"],
        "min": _round(min_raw),
        "max": _round(max_raw),
        "range": _round(range_raw),
        "q1": _round(q1_raw),
        "q3": _round(q3_raw),
        "iqr": _round(iqr_raw),
        "variance": _round(variance_raw),
        "std": _round(std_raw),
        "cv_pct": _round(cv_raw),
        "skewness": _round(skew_raw, _DEC_SHAPE),
        "iqr_k": iqr_k,
        "lower_fence": _round(lower_fence),
        "upper_fence": _round(upper_fence),
        "lower_whisker": _round(lower_whisker),
        "upper_whisker": _round(upper_whisker),
        "n_outliers_low": iqr_det["n_low"],
        "n_outliers_high": iqr_det["n_high"],
        "n_outliers": iqr_analysis["n_outliers"],
        "pct_outliers": iqr_analysis["pct_outliers"],
        "iqr_zero": bool(iqr_raw == 0.0),
        "pct_within_iqr": _round(pct_within_iqr, 1),
        "dr_iqr_median": _round(dr_raw),
        "ratio_range_iqr": _round(ra_raw),
        "warnings": warnings_list,
        "raw": raw_values,
    }


def interpret_skewness(skewness: float | None) -> str:
    """Critério heurístico de Bulmer (1979): <0,5 aprox. simétrica; 0,5–1 moderada; ≥1 forte."""
    if skewness is None:
        return "Indeterminada (dados insuficientes ou série constante)"
    magnitude = abs(skewness)
    if magnitude < 0.5:
        return "Aproximadamente simétrica"
    side = "à direita (positiva)" if skewness > 0 else "à esquerda (negativa)"
    level = "Moderadamente" if magnitude < 1.0 else "Fortemente"
    return f"{level} assimétrica {side}"


def describe_skewness_direction_and_intensity(skewness: float | None) -> dict[str, str]:
    """Separa formalmente sinal/direção numérica da intensidade heurística de Bulmer."""
    if skewness is None:
        return {"direction": "Indefinida", "intensity": "Indefinida", "summary": interpret_skewness(None)}
    if abs(skewness) < 1e-9:
        direction = "Nula (G₁ ≈ 0)"
    elif skewness > 0:
        direction = "Positiva (cauda à direita)"
    else:
        direction = "Negativa (cauda à esquerda)"

    mag = abs(skewness)
    if mag < 0.5:
        intensity = "Desprezível / aproximadamente simétrica (|G₁| < 0,5)"
    elif mag < 1.0:
        intensity = "Moderada (0,5 ≤ |G₁| < 1,0)"
    else:
        intensity = "Forte (|G₁| ≥ 1,0)"
    return {"direction": direction, "intensity": intensity, "summary": interpret_skewness(skewness)}


def interpret_cv(cv_pct: float | None) -> str:
    """Classificação heurística habitual da dispersão relativa pelo CV%."""
    if cv_pct is None:
        return "Indeterminada"
    cv = abs(cv_pct)
    if cv < 15:
        return "Baixa dispersão"
    if cv < 30:
        return "Dispersão moderada"
    return "Alta dispersão"
