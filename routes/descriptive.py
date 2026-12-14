"""
routes/descriptive.py
=====================
Rota `/descritiva`: 6 módulos analíticos (Univariada & Boxplot, Comparação & Z-Score,
Assimetria & KDE, Coeficiente de Variação, Intervalo Interquartil e Síntese Integrada).
"""

from __future__ import annotations

from flask import Flask, render_template, request

from src.config import ALL_TEAMS, DEFAULT_GROUP_TEAMS, STAT_GROUPS
from src.data_prep import DATA_DICTIONARY
from src.data_store import get_cached_descriptive_bundle, get_target_variables, get_teams
from src.descriptive_service import DESCRIPTIVE_FORMULAS, DESCRIPTIVE_TABS
from src.stats_comparative import METRIC_LABELS

VALID_TABS = tuple(t["id"] for t in DESCRIPTIVE_TABS)


def _parse_comp_teams(params, all_teams: list[str]) -> list[str]:
    if request.method == "POST":
        picked = params.getlist("comp_teams") if hasattr(params, "getlist") else []
        if not picked and params.get("comp_teams_csv"):
            picked = params.get("comp_teams_csv", "").split(",")
    else:
        raw = params.get("comp_teams", "")
        picked = raw.split(",") if raw else []
    cleaned = [t.strip() for t in picked if t.strip() in all_teams]
    if not cleaned:
        cleaned = [t for t in DEFAULT_GROUP_TEAMS if t in all_teams] or all_teams[:3]
    # Preserva ordem única
    seen: set[str] = set()
    return [t for t in cleaned if not (t in seen or seen.add(t))]


def register(app: Flask) -> None:
    """Registra a rota `/descritiva`."""

    @app.route("/descritiva", methods=["GET", "POST"], endpoint="descritiva")
    def descritiva():
        """Estatística descritiva modular para os requisitos das páginas 3–5 do Projeto 1."""
        teams = get_teams()
        target_vars = get_target_variables()
        params = request.form if request.method == "POST" else request.args

        tab = params.get("tab", "univariada")
        if tab not in VALID_TABS:
            tab = "univariada"

        team = params.get("team", ALL_TEAMS)
        if team != ALL_TEAMS and team not in teams:
            team = ALL_TEAMS

        variable = params.get("variable", target_vars[0])
        if variable not in target_vars:
            variable = target_vars[0]

        comp_teams = _parse_comp_teams(params, teams)
        bar_metric = params.get("bar_metric", "mean")
        if bar_metric not in METRIC_LABELS:
            bar_metric = "mean"

        z_ref = params.get("z_ref", "league")
        if z_ref not in ("league", "group"):
            z_ref = "league"

        raw_z_mode = params.get("zscore_mode", "1")
        zscore_mode = str(raw_z_mode).lower() in ("1", "true", "on", "zscore")

        try:
            iqr_k = float(params.get("iqr_k", "1.5"))
        except (TypeError, ValueError):
            iqr_k = 1.5
        if iqr_k not in (1.5, 3.0):
            iqr_k = 1.5

        bundle = get_cached_descriptive_bundle(
            team=team,
            variable=variable,
            comp_teams_key=",".join(comp_teams),
            bar_metric=bar_metric,
            z_ref=z_ref,
            zscore_mode=zscore_mode,
            iqr_k=iqr_k,
        )

        return render_template(
            "descriptive.html",
            tabs=DESCRIPTIVE_TABS,
            formulas=DESCRIPTIVE_FORMULAS,
            selected_tab=tab,
            teams=teams,
            variables=target_vars,
            dictionary=DATA_DICTIONARY,
            stat_groups=STAT_GROUPS,
            selected_team=team,
            selected_variable=variable,
            selected_comp_teams=comp_teams,
            selected_bar_metric=bar_metric,
            selected_z_ref=z_ref,
            selected_zscore_mode=zscore_mode,
            selected_iqr_k=iqr_k,
            bundle=bundle,
            stats=bundle["stats"],
            skew_text=bundle["skew_text"],
            cv_text=bundle["cv_text"],
            graph_json=bundle["charts"]["boxplot"],
        )
