"""
grubbs.py
=========
Teste clássico de Grubbs (1950) para um único outlier e aplicação sequencial/iterativa de Grubbs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

GRUBBS_THEORY: dict[str, str] = {
    "key": "grubbs",
    "code": "Grubbs",
    "name": "Teste de Grubbs (1950) — Único Extremo e Remoção Sequencial",
    "category": "Univariado · Teste de Hipótese Formal",
    "formula": r"\[G = \frac{\max |x_i - \bar{x}|}{s} > G_{\text{crít}} = \frac{n - 1}{\sqrt{n}}\sqrt{\frac{t^2_{\alpha/(2n),\,n-2}}{n - 2 + t^2_{\alpha/(2n),\,n-2}}}\]",
    "theory": (
        "Na forma clássica (Grubbs, 1950), testa H₀: 'não há outlier na amostra' contra H₁: 'a observação mais "
        "afastada da média é um outlier', sob pressuposto de normalidade aproximada. Quando aplicado iterativamente "
        "(remoção sequencial enquanto G > G_crít), o procedimento difere do Generalized ESD formal de Rosner (1983), "
        "pois recalcula G_crít passo a passo sem limitar previamente o número máximo r de candidatos, podendo elevar "
        "o erro Tipo I familiar em múltiplas etapas."
    ),
    "why_use": (
        "Ajusta o limiar crítico dinamicamente ao tamanho amostral n e fornece p-valor formal para o ponto mais "
        "extremo. Limitação: depende de normalidade aproximada; em contagens esportivas discretas ou assimétricas "
        "(ex.: BLK, STL, FT_PCT), desvios da Normal devem ser interpretados com cautela."
    ),
}


def grubbs_test_summary(series: pd.Series, alpha: float = 0.05) -> dict:
    """Calcula a estatística G do Teste clássico de Grubbs (1950), valor crítico G_crít e p-valor (passo único)."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    n = len(clean)
    if n < 3:
        return {
            "applicable": False,
            "status": "not_applicable",
            "reason": f"amostra insuficiente (n = {n} < 3).",
            "g_stat": None,
            "g_crit": None,
            "p_value": None,
            "is_outlier": False,
        }

    std = float(clean.std(ddof=1))
    if pd.isna(std) or std == 0.0:
        return {
            "applicable": False,
            "status": "not_applicable",
            "reason": "desvio padrão amostral nulo (s = 0: série constante).",
            "g_stat": None,
            "g_crit": None,
            "p_value": None,
            "is_outlier": False,
        }

    mean = float(clean.mean())
    deviations = (clean - mean).abs()
    g_stat = float(deviations.max() / std)

    t_crit = float(stats.t.ppf(1.0 - alpha / (2.0 * n), df=n - 2))
    g_crit = float(((n - 1) / np.sqrt(n)) * np.sqrt((t_crit ** 2) / (n - 2 + t_crit ** 2)))

    ratio_sq = (g_stat * np.sqrt(n) / (n - 1)) ** 2
    if ratio_sq >= 1.0:
        p_val = 0.0
    else:
        t_obs = np.sqrt((n - 2) * ratio_sq / (1.0 - ratio_sq))
        p_val = float(min(1.0, 2.0 * n * (1.0 - stats.t.cdf(t_obs, df=n - 2))))

    return {
        "applicable": True,
        "status": "ok",
        "reason": "",
        "g_stat": round(g_stat, 3),
        "g_crit": round(g_crit, 3),
        "p_value": round(p_val, 4),
        "is_outlier": bool(g_stat > g_crit),
    }


def detect_outliers_grubbs(series: pd.Series, alpha: float = 0.05, max_iter: int = 150) -> pd.Series:
    """Aplicação sequencial/iterativa do Teste de Grubbs enquanto G > G_crít (distinta do Generalized ESD)."""
    work = pd.to_numeric(series, errors="coerce").dropna().copy()
    outlier_indices: list = []

    for _ in range(max_iter):
        n = len(work)
        if n < 3:
            break
        std = float(work.std(ddof=1))
        if pd.isna(std) or std == 0.0:
            break
        mean = float(work.mean())
        devs = (work - mean).abs()
        max_idx = devs.idxmax()
        g_stat = float(devs.loc[max_idx] / std)

        t_crit = float(stats.t.ppf(1.0 - alpha / (2.0 * n), df=n - 2))
        g_crit = float(((n - 1) / np.sqrt(n)) * np.sqrt((t_crit ** 2) / (n - 2 + t_crit ** 2)))

        if g_stat > g_crit:
            outlier_indices.append(max_idx)
            work = work.drop(index=max_idx)
        else:
            break

    mask = pd.Series(False, index=series.index)
    if outlier_indices:
        mask.loc[outlier_indices] = True
    return mask


def analyze_grubbs(df: pd.DataFrame, col: str, *, alpha: float = 0.05, max_iter: int = 150) -> dict:
    """Retorna estrutura padronizada unindo Teste de Grubbs clássico (passo 1) e remoção sequencial."""
    label = f"Teste de Grubbs (Sequencial, α = {alpha:.2f})"
    if col not in df.columns:
        return _not_applicable_grubbs(df.index, col, label, alpha, f"coluna '{col}' ausente.")

    num = pd.to_numeric(df[col], errors="coerce")
    clean = num.dropna()
    n_valid = int(len(clean))
    n_missing = int(len(df) - n_valid)

    summary = grubbs_test_summary(clean, alpha=alpha)
    if not summary["applicable"]:
        return _not_applicable_grubbs(df.index, col, label, alpha, summary["reason"], n_valid, n_missing)

    mask = detect_outliers_grubbs(num, alpha=alpha, max_iter=max_iter)
    n_out = int(mask.sum())
    pct_out = round(n_out / n_valid * 100.0, 2)
    scores = (clean - float(clean.mean())).abs() / float(clean.std(ddof=1))

    warnings_list = [
        "Assume normalidade aproximada; em variáveis discretas ou assimétricas (ex.: contagens esportivas), o p-valor pode perder calibração.",
        "Procedimento iterativo sequencial de Grubbs (não equivalente ao Generalized ESD formal de Rosner, 1983): remoções sucessivas podem elevar o erro Tipo I global.",
    ]

    if n_out == 0:
        interp = (
            f"O teste clássico de Grubbs em {col} (n = {n_valid}, G = {summary['g_stat']:.3f} ≤ "
            f"G_crít = {summary['g_crit']:.3f}, p = {summary['p_value']:.4f}) não rejeitou H₀ ao nível α = {alpha:.2f}."
        )
    else:
        interp = (
            f"O teste clássico detectou G = {summary['g_stat']:.3f} > G_crít = {summary['g_crit']:.3f} "
            f"(p = {summary['p_value']:.4f}); a remoção sequencial de Grubbs sinalizou {n_out} extremo(s) ({pct_out:.2f}%) em {col}."
        )

    return {
        "method": "grubbs",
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
        "score_label": "Desvio estudentizado inicial |x_i − x̄| / s",
        "threshold": summary["g_crit"],
        "comparison_rule": f"Grubbs iterativo sequencial: G > G_crít (α = {alpha:.2f})",
        "requested_params": {"alpha": alpha, "max_iter": max_iter},
        "effective_params": {"alpha": alpha, "max_iter": max_iter, "procedure": "sequential_grubbs"},
        "details": summary,
        "warnings": warnings_list,
        "interpretation": interp,
    }


def _not_applicable_grubbs(
    index: pd.Index, col: str, label: str, alpha: float, reason: str, n_valid: int = 0, n_missing: int = 0
) -> dict:
    return {
        "method": "grubbs",
        "method_label": label,
        "scope": "univariate",
        "dimensionality": 1,
        "variables": [col],
        "applicable": False,
        "status": "not_applicable",
        "reason": reason,
        "n_valid": n_valid,
        "n_missing_dropped": n_missing or int(len(index)),
        "n_outliers": None,
        "pct_outliers": None,
        "mask": pd.Series(False, index=index),
        "scores": None,
        "score_label": "—",
        "threshold": None,
        "comparison_rule": "—",
        "requested_params": {"alpha": alpha},
        "effective_params": {"alpha": alpha},
        "details": {"applicable": False, "g_stat": None, "g_crit": None, "p_value": None, "is_outlier": False},
        "warnings": [reason],
        "interpretation": f"Teste de Grubbs não aplicável em {col}: {reason}",
    }
