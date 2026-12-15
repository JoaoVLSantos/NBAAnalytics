"""
stats_comparative.py
====================
Análises comparativas entre equipes selecionadas e as 7 variáveis obrigatórias:
perfis descritivos, padronização Z-Score com população de referência explícita,
quadros-resumo (Assimetria, CV e IQR), sensibilidade do desvio padrão a extremos
e extração rastreável de outliers reutilizando `src.methods.iqr_boxplot`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data_prep import DATA_DICTIONARY, TEAM_COL, format_df_for_display
from .methods.iqr_boxplot import analyze_iqr
from .stats_metrics import calculate_univariate_stats, describe_skewness_direction_and_intensity, interpret_cv

METRIC_LABELS: dict[str, dict[str, str]] = {
    "mean": {"label": "Média", "symbol": "x̄", "scale": "unit"},
    "median": {"label": "Mediana", "symbol": "Md", "scale": "unit"},
    "std": {"label": "Desvio Padrão Amostral", "symbol": "s", "scale": "unit"},
    "variance": {"label": "Variância Amostral", "symbol": "s²", "scale": "squared"},
    "range": {"label": "Amplitude", "symbol": "A", "scale": "unit"},
    "iqr": {"label": "Intervalo Interquartil", "symbol": "IQR", "scale": "unit"},
    "cv_pct": {"label": "Coeficiente de Variação", "symbol": "CV%", "scale": "percent"},
    "skewness": {"label": "Assimetria (Fisher-Pearson)", "symbol": "G₁", "scale": "dimensionless"},
}


def compute_team_variable_grid(
    df: pd.DataFrame,
    teams: list[str],
    variables: list[str],
    *,
    iqr_k: float = 1.5,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Calcula `calculate_univariate_stats` para cada par (variável, equipe)."""
    grid: dict[str, dict[str, dict[str, Any]]] = {}
    for var in variables:
        grid[var] = {}
        for team in teams:
            sub = df.loc[df[TEAM_COL] == team, var]
            grid[var][team] = calculate_univariate_stats(sub, iqr_k=iqr_k)
    return grid


def compute_zscore_reference_comparison(
    df: pd.DataFrame,
    grid: dict[str, dict[str, dict[str, Any]]],
    teams: list[str],
    variables: list[str],
    *,
    metric: str = "mean",
    ref_mode: str = "league",
) -> dict[str, Any]:
    """Padroniza médias/medidas das equipes frente a uma população comum de referência.

    Para `metric == 'mean'` (padrão): z_{t,v} = (x̄_{t,v} − μ_{ref,v}) / σ_{ref,v},
    onde μ_{ref,v} e σ_{ref,v} (ddof=1) são calculados sobre as observações equipe-partida
    da população de referência comum ('league' ou 'group'). Evita padronizar cada equipe
    internamente (o que zeraria diferenças entre médias).
    """
    ref_df = df if ref_mode == "league" else df[df[TEAM_COL].isin(teams)]
    ref_desc = (
        "Liga completa (todas as observações equipe-partida do período observado)"
        if ref_mode == "league"
        else f"Conjunto selecionado ({', '.join(teams)}; {len(ref_df)} observações equipe-partida)"
    )

    ref_params: dict[str, dict[str, float | None]] = {}
    z_profiles: dict[str, dict[str, float | None]] = {var: {} for var in variables}

    for var in variables:
        s_ref = pd.to_numeric(ref_df[var], errors="coerce").dropna() if var in ref_df.columns else pd.Series([], dtype=float)
        if len(s_ref) > 1:
            mu_ref = float(s_ref.mean())
            sd_ref = float(s_ref.std(ddof=1))
        else:
            mu_ref = float(s_ref.mean()) if not s_ref.empty else None
            sd_ref = None
        ref_params[var] = {
            "mean": round(mu_ref, 3) if mu_ref is not None else None,
            "std": round(sd_ref, 3) if sd_ref is not None else None,
            "n": int(len(s_ref)),
        }
        for team in teams:
            raw_val = grid[var][team]["raw"].get(metric)
            if raw_val is None or mu_ref is None or sd_ref is None or sd_ref == 0.0:
                z_profiles[var][team] = None
            else:
                z_profiles[var][team] = round((float(raw_val) - mu_ref) / sd_ref, 3)

    # Modo alternativo entre médias agregadas das métricas (quando metric != 'mean')
    metric_z_single: dict[str, dict[str, float | None]] = {}
    for var in variables:
        vals = {t: grid[var][t]["raw"].get(metric) for t in teams}
        valid_vals = [float(v) for v in vals.values() if v is not None]
        if len(valid_vals) > 1:
            m_agg = float(np.mean(valid_vals))
            s_agg = float(np.std(valid_vals, ddof=1))
        else:
            m_agg = valid_vals[0] if valid_vals else None
            s_agg = None
        metric_z_single[var] = {}
        for t in teams:
            v = vals[t]
            if v is None or s_agg is None or s_agg == 0.0:
                metric_z_single[var][t] = None
            else:
                metric_z_single[var][t] = round((float(v) - m_agg) / s_agg, 3)

    return {
        "ref_mode": ref_mode,
        "ref_label": ref_desc,
        "ref_params": ref_params,
        "z_profiles": z_profiles,
        "metric_z_between_teams": metric_z_single,
        "explanation": (
            "Calcula-se z = (x̄_equipe − μ_ref) / σ_ref sobre uma única população de referência (μ_ref, σ_ref "
            "das observações equipe-partida). Valores > 0 indicam média da equipe acima da média de referência; "
            "valores < 0 indicam posição abaixo. Em PF (faltas pessoais), Z > 0 significa maior frequência de faltas, não vantagem."
        ),
    }


def _find_extremes_from_raw(raw_map: dict[str, float | None]) -> dict[str, Any]:
    """Identifica menor e maior sem usar valores arredondados (com detecção de empates exatos)."""
    valid = [(t, float(v)) for t, v in raw_map.items() if v is not None]
    if not valid:
        return {"min_teams": [], "max_teams": [], "min_val": None, "max_val": None, "diff": None, "tied": False}
    min_val = min(v for _, v in valid)
    max_val = max(v for _, v in valid)
    min_teams = [t for t, v in valid if abs(v - min_val) <= 1e-12]
    max_teams = [t for t, v in valid if abs(v - max_val) <= 1e-12]
    return {
        "min_teams": min_teams,
        "max_teams": max_teams,
        "min_val": min_val,
        "max_val": max_val,
        "diff": round(max_val - min_val, 3),
        "tied": len(min_teams) > 1 or len(max_teams) > 1 or abs(max_val - min_val) <= 1e-12,
    }


def build_summary_matrices(
    grid: dict[str, dict[str, dict[str, Any]]],
    teams: list[str],
    variables: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Constrói os quadros-resumo obrigatórios (Assimetria, CV% e IQR) usando valores brutos nos rankings."""
    skew_matrix: list[dict[str, Any]] = []
    cv_matrix: list[dict[str, Any]] = []
    iqr_matrix: list[dict[str, Any]] = []

    for var in variables:
        meta = DATA_DICTIONARY.get(var, {})
        label = meta.get("label", var)
        unit = meta.get("unit", "—")

        # 1. Assimetria
        raw_abs_sk = {t: (abs(grid[var][t]["raw"]["skewness"]) if grid[var][t]["raw"].get("skewness") is not None else None) for t in teams}
        sk_ext = _find_extremes_from_raw(raw_abs_sk)
        sk_cells = []
        for t in teams:
            st = grid[var][t]
            val = st["skewness"]
            det = describe_skewness_direction_and_intensity(val)
            badge = "Indefinido"
            if val is not None:
                if abs(val) < 0.5:
                    badge = "≈ Sim."
                elif val > 0:
                    badge = "+ Mod." if abs(val) < 1.0 else "+ Forte"
                else:
                    badge = "− Mod." if abs(val) < 1.0 else "− Forte"
            sk_cells.append({
                "team": t,
                "value": val,
                "raw": st["raw"].get("skewness"),
                "badge": badge,
                "detail": det["summary"],
                "is_most_asym": t in sk_ext["max_teams"] and sk_ext["max_val"] is not None,
                "is_least_asym": t in sk_ext["min_teams"] and sk_ext["min_val"] is not None,
            })
        skew_matrix.append({"var": var, "label": label, "unit": unit, "cells": sk_cells, "extremes": sk_ext})

        # 2. CV%
        raw_cv = {t: grid[var][t]["raw"].get("cv_pct") for t in teams}
        cv_ext = _find_extremes_from_raw(raw_cv)
        cv_cells = []
        for t in teams:
            st = grid[var][t]
            val = st["cv_pct"]
            cv_cells.append({
                "team": t,
                "value": val,
                "raw": st["raw"].get("cv_pct"),
                "dr": st["dr_iqr_median"],
                "class_label": interpret_cv(val),
                "is_min": t in cv_ext["min_teams"] and cv_ext["min_val"] is not None,
                "is_max": t in cv_ext["max_teams"] and cv_ext["max_val"] is not None,
            })
        cv_matrix.append({"var": var, "label": label, "unit": unit, "cells": cv_cells, "extremes": cv_ext})

        # 3. IQR
        raw_iqr = {t: grid[var][t]["raw"].get("iqr") for t in teams}
        iqr_ext = _find_extremes_from_raw(raw_iqr)
        iqr_cells = []
        for t in teams:
            st = grid[var][t]
            iqr_cells.append({
                "team": t,
                "value": st["iqr"],
                "raw": st["raw"].get("iqr"),
                "q1": st["q1"],
                "q3": st["q3"],
                "range_ratio": st["ratio_range_iqr"],
                "is_min": t in iqr_ext["min_teams"] and iqr_ext["min_val"] is not None,
                "is_max": t in iqr_ext["max_teams"] and iqr_ext["max_val"] is not None,
            })
        iqr_matrix.append({"var": var, "label": label, "unit": unit, "cells": iqr_cells, "extremes": iqr_ext})

    return {"skewness": skew_matrix, "cv": cv_matrix, "iqr": iqr_matrix}


def compute_univariate_outlier_integration(
    subset: pd.DataFrame,
    variable: str,
    stats_dict: dict[str, Any],
    *,
    iqr_k: float = 1.5,
) -> dict[str, Any]:
    """Reutiliza `analyze_iqr` (Etapa 3) para listar outliers estáveis e análise de sensibilidade de s e IQR."""
    iqr_res = analyze_iqr(subset, variable, k=iqr_k)
    mask = iqr_res["mask"]
    det = iqr_res["details"]
    flagged = subset.loc[mask].copy()

    lower_fence = det.get("lower_fence")
    upper_fence = det.get("upper_fence")

    # Identificação estável e direção (inferior vs superior)
    records: list[dict[str, Any]] = []
    if not flagged.empty and lower_fence is not None and upper_fence is not None:
        flagged = flagged.sort_values(by=variable, ascending=False, kind="mergesort")
        disp = format_df_for_display(flagged)
        for _, row in disp.iterrows():
            val = float(row[variable])
            is_low = val < lower_fence
            records.append({
                "team": row.get(TEAM_COL, "—"),
                "game_id": row.get("GAME_ID", "—"),
                "team_id": row.get("TEAM_ID", "—"),
                "game_date": row.get("GAME_DATE", "—"),
                "matchup": row.get("MATCHUP", "—"),
                "variable": variable,
                "value": round(val, 2),
                "fence": round(lower_fence if is_low else upper_fence, 2),
                "kind": "Outlier inferior (< LI)" if is_low else "Outlier superior (> LS)",
            })

    # Análise de sensibilidade (Seção 34): recalcula s, IQR e média excluindo temporariamente os extremos
    sensitivity: dict[str, Any] = {"performed": False, "n_excluded": int(mask.sum())}
    if iqr_res["applicable"] and int(mask.sum()) > 0:
        clean_no_out = subset.loc[~mask, variable]
        st_clean = calculate_univariate_stats(clean_no_out, iqr_k=iqr_k)
        s_orig = stats_dict["raw"].get("std")
        s_clean = st_clean["raw"].get("std")
        iqr_orig = stats_dict["raw"].get("iqr")
        iqr_clean = st_clean["raw"].get("iqr")
        m_orig = stats_dict["raw"].get("mean")
        m_clean = st_clean["raw"].get("mean")
        if s_orig is not None and s_clean is not None:
            delta_s = s_clean - s_orig
            delta_s_pct = (delta_s / s_orig * 100.0) if s_orig != 0 else None
        else:
            delta_s = delta_s_pct = None
        if iqr_orig is not None and iqr_clean is not None:
            delta_iqr = iqr_clean - iqr_orig
            delta_iqr_pct = (delta_iqr / iqr_orig * 100.0) if iqr_orig != 0 else None
        else:
            delta_iqr = delta_iqr_pct = None

        sensitivity = {
            "performed": True,
            "n_excluded": int(mask.sum()),
            "std_orig": stats_dict["std"],
            "std_clean": st_clean["std"],
            "delta_std": round(delta_s, 2) if delta_s is not None else None,
            "delta_std_pct": round(delta_s_pct, 1) if delta_s_pct is not None else None,
            "iqr_orig": stats_dict["iqr"],
            "iqr_clean": st_clean["iqr"],
            "delta_iqr": round(delta_iqr, 2) if delta_iqr is not None else None,
            "delta_iqr_pct": round(delta_iqr_pct, 1) if delta_iqr_pct is not None else None,
            "mean_orig": stats_dict["mean"],
            "mean_clean": st_clean["mean"],
            "delta_mean": round(m_clean - m_orig, 2) if (m_clean is not None and m_orig is not None) else None,
        }

    # Checa observações exatamente sobre as cercas teóricas [LI, LS]
    on_fences = 0
    if not subset.empty and lower_fence is not None and upper_fence is not None:
        s_num = pd.to_numeric(subset[variable], errors="coerce").dropna()
        on_fences = int(((s_num == lower_fence) | (s_num == upper_fence)).sum())

    return {
        "iqr_result": iqr_res,
        "mask": mask,
        "records": records,
        "on_fences_count": on_fences,
        "sensitivity": sensitivity,
    }
