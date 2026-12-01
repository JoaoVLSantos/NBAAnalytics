"""
routes/quality.py
=================
Rota `/qualidade`: qualidade dos dados, missing, testes formais e imputação.
"""

from __future__ import annotations

import pandas as pd
from flask import Flask, render_template, request

from src.data_prep import DATA_DICTIONARY, TEAM_COL
from src.data_store import get_clean_df, get_raw_df, get_target_variables
from src.missing_analysis import (
    MISSING_MECHANISMS,
    MISSING_TESTS_GUIDE,
    evaluate_missing_tests,
    impute,
    missing_by_group,
    missing_summary,
)
from src.stats_metrics import calculate_univariate_stats
from src.visualization.plotly_theme import build_quality_figure


def register(app: Flask) -> None:
    """Registra a rota `/qualidade`."""

    @app.route("/qualidade", methods=["GET", "POST"], endpoint="qualidade")
    def qualidade():
        """Diagnóstico de qualidade dos dados, valores em falta, mecanismos e testes estatísticos."""
        raw_df = get_raw_df()
        df = get_clean_df()
        target_vars = get_target_variables()

        params = request.form if request.method == "POST" else request.args
        strategy = params.get("strategy", "median")
        if strategy not in ("median", "mean", "zero"):
            strategy = "median"
        variable = params.get("variable", target_vars[0])
        if variable not in target_vars:
            variable = target_vars[0]
        sim_mode = params.get("sim_mode", params.get("sim", "real"))
        if sim_mode not in ("real", "mcar", "mar"):
            sim_mode = "real"

        ms_df = missing_summary(df)
        missing_rows = [
            {
                "column": col,
                "label": DATA_DICTIONARY.get(col, {}).get("label", col),
                "dtype": row["dtype"],
                "valid": int(len(df) - row["missing"]),
                "missing": int(row["missing"]),
                "pct_missing": float(row["pct_missing"]),
            }
            for col, row in ms_df.iterrows()
        ]

        test_results = evaluate_missing_tests(df, target_vars, variable, sim_mode=sim_mode)
        active_df = test_results["work_df"]

        group_ms = missing_by_group(active_df, TEAM_COL, target_vars)
        group_rows = [
            {"team": team, "values": [float(group_ms.loc[team, c]) for c in target_vars]}
            for team in group_ms.index
        ]

        imputed_df = impute(active_df, target_vars, strategy=strategy)
        stats_before = calculate_univariate_stats(active_df[variable])
        stats_after = calculate_univariate_stats(imputed_df[variable])

        pct_cols = [c for c in ["W_PCT", "FG_PCT", "FG3_PCT", "FT_PCT"] if c in raw_df.columns]
        scale_fixes = []
        total_scale_fixes = 0
        for col in pct_cols:
            raw_num = pd.to_numeric(raw_df[col], errors="coerce")
            fixed = int((raw_num > 1.0).sum())
            total_scale_fixes += fixed
            scale_fixes.append({
                "column": col,
                "label": DATA_DICTIONARY.get(col, {}).get("label", col),
                "fixed_count": fixed,
                "valid_original": int(len(raw_df) - fixed),
                "pct_fixed": round(fixed / len(raw_df) * 100, 1) if len(raw_df) else 0.0,
            })

        quality_kpis = {
            "total_cells": int(df.size),
            "total_missing": int(df.isna().sum().sum()),
            "pct_completeness": round((1 - df.isna().sum().sum() / (df.size or 1)) * 100, 2),
            "duplicates_removed": int(len(raw_df) - len(raw_df.drop_duplicates())),
            "total_scale_fixes": total_scale_fixes,
            "new_cols_created": int(df.shape[1] - raw_df.shape[1]),
        }

        graph_json = build_quality_figure(scale_fixes) if scale_fixes else None

        return render_template(
            "data_cleaning.html",
            quality_kpis=quality_kpis,
            missing_rows=missing_rows,
            scale_fixes=scale_fixes,
            group_rows=group_rows,
            mechanisms=MISSING_MECHANISMS,
            tests_guide=MISSING_TESTS_GUIDE,
            test_results=test_results,
            variables=target_vars,
            dictionary=DATA_DICTIONARY,
            selected_strategy=strategy,
            selected_variable=variable,
            selected_sim_mode=sim_mode,
            stats_before=stats_before,
            stats_after=stats_after,
            graph_json=graph_json,
        )
