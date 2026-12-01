"""
routes/outliers.py
==================
Rota `/outliers`: auditoria por coluna e deteção univariada/multivariada de outliers.
"""

from __future__ import annotations

from flask import Flask, render_template, request

from src.config import ALL_TEAMS, OUTLIER_METHODS
from src.data_prep import DATA_DICTIONARY, TEAM_COL
from src.data_store import (
    get_clean_df,
    get_column_outlier_summary,
    get_quantitative_variables,
    get_target_variables,
    get_teams,
)
from src.outlier_detection import (
    OUTLIER_THEORY_GUIDE,
    detect_outliers_dbscan,
    detect_outliers_ecod,
    detect_outliers_grubbs,
    detect_outliers_iqr,
    detect_outliers_knn,
    detect_outliers_lof,
    detect_outliers_modified_zscore,
    detect_outliers_zscore,
    grubbs_test_summary,
    iqr_bounds,
)
from src.visualization.plotly_theme import build_outliers_figure


def register(app: Flask) -> None:
    """Registra a rota `/outliers`."""

    @app.route("/outliers", methods=["GET", "POST"], endpoint="outliers")
    def outliers():
        """Deteção de valores inconsistentes e outliers univariados e multivariados."""
        df = get_clean_df()
        teams = get_teams()
        target_vars = get_target_variables()
        quant_vars = get_quantitative_variables()
        col_summary = get_column_outlier_summary()

        params = request.form if request.method == "POST" else request.args

        team = params.get("team", ALL_TEAMS)
        if team != ALL_TEAMS and team not in teams:
            team = ALL_TEAMS
        variable = params.get("variable", quant_vars[0])
        if variable not in quant_vars:
            variable = quant_vars[0]
        method = params.get("method", "iqr")
        if method not in OUTLIER_METHODS:
            method = "iqr"

        subset = df if team == ALL_TEAMS else df[df[TEAM_COL] == team]
        series = subset[variable]

        masks = {
            "iqr": detect_outliers_iqr(series, k=1.5),
            "iqr_ext": detect_outliers_iqr(series, k=3.0),
            "zscore": detect_outliers_zscore(series, threshold=3.0),
            "mod_zscore": detect_outliers_modified_zscore(series, threshold=3.5),
            "grubbs": detect_outliers_grubbs(series, alpha=0.05),
            "ecod": detect_outliers_ecod(subset, target_vars, contamination=0.05),
            "knn": detect_outliers_knn(subset, target_vars, contamination=0.05),
            "dbscan": detect_outliers_dbscan(subset, target_vars),
            "lof": detect_outliers_lof(subset, target_vars, contamination=0.05),
        }

        active_mask = masks[method]
        lower_iqr, upper_iqr = iqr_bounds(series.dropna(), k=1.5) if not series.dropna().empty else (None, None)
        lower_ext, upper_ext = iqr_bounds(series.dropna(), k=3.0) if not series.dropna().empty else (None, None)
        grubbs_info = grubbs_test_summary(series, alpha=0.05)

        method_counts = [
            {
                "key": k,
                "label": label,
                "count": int(m.sum()),
                "pct": round(float(m.mean() * 100), 2) if len(m) else 0.0,
            }
            for k, (label, m) in zip(OUTLIER_METHODS.keys(), zip(OUTLIER_METHODS.values(), masks.values()))
        ]

        outlier_df = subset[active_mask].sort_values(by=variable, ascending=False)
        extra_var = [variable] if variable not in target_vars else []
        display_cols = [
            c for c in ["GAME_DATE", TEAM_COL, "MATCHUP", "WL"] + extra_var + target_vars if c in outlier_df.columns
        ]
        outlier_rows = (
            outlier_df[display_cols]
            .head(50)
            .astype(object)
            .where(outlier_df[display_cols].head(50).notna(), None)
            .values.tolist()
        )

        graph_json = build_outliers_figure(subset, variable, active_mask, method) if not subset.empty else None

        return render_template(
            "outliers.html",
            teams=teams,
            variables=quant_vars,
            methods=OUTLIER_METHODS,
            dictionary=DATA_DICTIONARY,
            selected_team=team,
            selected_variable=variable,
            selected_method=method,
            method_counts=method_counts,
            column_summary=col_summary,
            theory_guide=OUTLIER_THEORY_GUIDE,
            grubbs_info=grubbs_info,
            n_total=len(subset),
            n_outliers=int(active_mask.sum()),
            pct_outliers=round(float(active_mask.mean() * 100), 2) if len(subset) else 0.0,
            lower_iqr=lower_iqr,
            upper_iqr=upper_iqr,
            lower_ext=lower_ext,
            upper_ext=upper_ext,
            outlier_cols=display_cols,
            outlier_rows=outlier_rows,
            graph_json=graph_json,
        )
