"""
routes/quality.py
=================
Rota `/qualidade`: qualidade dos dados, missing, testes formais e imputação.
"""

from __future__ import annotations

from flask import Flask, render_template, request

from src.data_prep import DATA_DICTIONARY, TEAM_COL
from src.data_store import get_clean_df, get_quality_audit, get_raw_df, get_target_variables
from src.missing_analysis import (
    MISSING_INFERENTIAL_CAVEATS,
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
        """Diagnóstico de qualidade dos dados, valores ausentes, mecanismos e testes estatísticos."""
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

        audit = get_quality_audit()
        percentage_audit = audit.get("percentage_audit", [])
        scale_fixes = [
            {
                **item,
                "fixed_count": item["total_corrected"],
                "valid_original": item["preserved"],
                "pct_fixed": item["pct_corrected"],
            }
            for item in percentage_audit
        ]
        total_scale_fixes = sum(item["total_corrected"] for item in percentage_audit)

        total_missing = int(df.isna().sum().sum())
        total_cells = int(df.size)
        temporal = audit.get("temporal", {})
        duplicates_info = audit.get("duplicates", {})

        quality_kpis = {
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "n_raw_rows": int(len(raw_df)),
            "n_raw_cols": int(raw_df.shape[1]),
            "total_cells": total_cells,
            "total_missing": total_missing,
            "pct_missing": round(total_missing / (total_cells or 1) * 100, 2),
            "pct_completeness": round((1 - total_missing / (total_cells or 1)) * 100, 2),
            "duplicates_removed": int(duplicates_info.get("exact_duplicates", 0)),
            "key_duplicates": int(duplicates_info.get("key_duplicates", 0)),
            "unique_games": int(duplicates_info.get("unique_game_ids", 0)),
            "total_scale_fixes": int(total_scale_fixes),
            "new_cols_created": int(df.shape[1] - raw_df.shape[1]),
            "n_invalid_dates": int(temporal.get("n_invalid", 0)),
            "min_date": temporal.get("min_date"),
            "max_date": temporal.get("max_date"),
        }

        graph_json = build_quality_figure(scale_fixes) if scale_fixes else None

        return render_template(
            "data_cleaning.html",
            quality_kpis=quality_kpis,
            audit=audit,
            missing_rows=missing_rows,
            scale_fixes=scale_fixes,
            group_rows=group_rows,
            mechanisms=MISSING_MECHANISMS,
            caveats=MISSING_INFERENTIAL_CAVEATS,
            tests_guide=MISSING_TESTS_GUIDE,
            test_results=test_results,
            sim_meta=test_results["sim_meta"],
            variables=target_vars,
            dictionary=DATA_DICTIONARY,
            selected_strategy=strategy,
            selected_variable=variable,
            selected_sim_mode=sim_mode,
            stats_before=stats_before,
            stats_after=stats_after,
            graph_json=graph_json,
        )
