"""
routes/descriptive.py
=====================
Rota `/descritiva`: estatística descritiva univariada por Time e Variável.
"""

from __future__ import annotations

from flask import Flask, render_template, request

from src.config import ALL_TEAMS, STAT_GROUPS
from src.data_prep import DATA_DICTIONARY, TEAM_COL
from src.data_store import get_clean_df, get_target_variables, get_teams
from src.stats_metrics import calculate_univariate_stats, interpret_cv, interpret_skewness
from src.visualization.plotly_theme import build_distribution_figure


def register(app: Flask) -> None:
    """Registra a rota `/descritiva`."""

    @app.route("/descritiva", methods=["GET", "POST"], endpoint="descritiva")
    def descritiva():
        """Estatística descritiva univariada filtrada por Time e Variável."""
        df = get_clean_df()
        teams = get_teams()
        target_vars = get_target_variables()

        params = request.form if request.method == "POST" else request.args

        team = params.get("team", ALL_TEAMS)
        if team != ALL_TEAMS and team not in teams:
            team = ALL_TEAMS
        variable = params.get("variable", target_vars[0])
        if variable not in target_vars:
            variable = target_vars[0]

        subset = df if team == ALL_TEAMS else df[df[TEAM_COL] == team]
        series = subset[variable]

        stats = calculate_univariate_stats(series)
        graph_json = build_distribution_figure(series, variable, stats) if stats["n"] else None

        return render_template(
            "descriptive.html",
            teams=teams,
            variables=target_vars,
            dictionary=DATA_DICTIONARY,
            selected_team=team,
            selected_variable=variable,
            stats=stats,
            stat_groups=STAT_GROUPS,
            skew_text=interpret_skewness(stats["skewness"]),
            cv_text=interpret_cv(stats["cv_pct"]),
            graph_json=graph_json,
        )
