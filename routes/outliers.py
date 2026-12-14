"""
routes/outliers.py
==================
Rota `/outliers`: auditoria por coluna, separação explícita entre Escopo Univariado (1D)
e Escopo Multivariado (7D), concordância de Jaccard, gráficos e registros rastreáveis.
"""

from __future__ import annotations

from flask import Flask, render_template, request

from src.config import ALL_TEAMS, DEFAULT_GROUP_TEAMS, OUTLIER_METHODS
from src.data_prep import DATA_DICTIONARY, TEAM_COL
from src.data_store import (
    get_cached_outlier_scope,
    get_clean_df,
    get_column_outlier_summary,
    get_quantitative_variables,
    get_target_variables,
    get_teams,
)
from src.outlier_detection import CONCEPTUAL_DISTINCTIONS, OUTLIER_THEORY_GUIDE
from src.outlier_service import MULTIVARIATE_METHODS, UNIVARIATE_METHODS
from src.visualization.outlier_charts import (
    build_multivariate_outlier_figure,
    build_score_or_comparison_figure,
    build_univariate_outlier_figure,
)

VALID_CONTAM = (0.01, 0.02, 0.05, 0.10)
VALID_KNN_K = (3, 5, 10, 15)
VALID_LOF_K = (10, 20, 30)
VALID_MIN_SAMPLES = (4, 5, 8, 12)
VALID_EPS = (None, 0.5, 0.65, 1.0, 1.5, 2.0, 2.25, 2.5)


def _parse_float_choice(raw: str | None, valid: tuple[float, ...], default: float) -> float:
    try:
        val = round(float(raw), 4) if raw is not None and raw != "" else default
    except (TypeError, ValueError):
        return default
    for opt in valid:
        if abs(val - opt) < 1e-6:
            return opt
    return default


def _parse_int_choice(raw: str | None, valid: tuple[int, ...], default: int) -> int:
    try:
        val = int(raw) if raw is not None and raw != "" else default
    except (TypeError, ValueError):
        return default
    return val if val in valid else default


def _parse_eps(raw: str | None) -> float | None:
    if raw is None or raw in ("", "auto", "None"):
        return None
    try:
        val = round(float(raw), 2)
    except (TypeError, ValueError):
        return None
    return val if val in VALID_EPS else None


def _parse_team_key(raw_team: str | None, teams: list[str]) -> tuple[str, list[str]]:
    default_group_key = ",".join(DEFAULT_GROUP_TEAMS)
    if not raw_team or raw_team == ALL_TEAMS:
        return ALL_TEAMS, teams
    if raw_team == "GROUP_DEFAULT":
        chosen = [t for t in DEFAULT_GROUP_TEAMS if t in teams]
        return (",".join(chosen), chosen) if chosen else (ALL_TEAMS, teams)
    if "," in raw_team:
        chosen = sorted({t.strip() for t in raw_team.split(",") if t.strip() in teams})
        if chosen:
            key = default_group_key if chosen == sorted(DEFAULT_GROUP_TEAMS) else ",".join(chosen)
            return key, chosen
        return ALL_TEAMS, teams
    if raw_team in teams:
        return raw_team, [raw_team]
    return ALL_TEAMS, teams


def register(app: Flask) -> None:
    """Registra a rota `/outliers`."""

    @app.route("/outliers", methods=["GET", "POST"], endpoint="outliers")
    def outliers():
        """Detecção auditável separando Escopo Univariado (1D) e Escopo Multivariado (7D)."""
        df = get_clean_df()
        teams = get_teams()
        target_vars = get_target_variables()
        quant_vars = get_quantitative_variables()
        col_summary = get_column_outlier_summary()

        params = request.form if request.method == "POST" else request.args

        scope = params.get("scope", "univariate")
        if scope not in ("univariate", "multivariate"):
            scope = "univariate"

        team_key, selected_team_list = _parse_team_key(params.get("team", ALL_TEAMS), teams)
        variable = params.get("variable", quant_vars[0])
        if variable not in quant_vars:
            variable = quant_vars[0]

        allowed_methods = MULTIVARIATE_METHODS if scope == "multivariate" else UNIVARIATE_METHODS
        method = params.get("method", allowed_methods[0])
        if method not in allowed_methods:
            method = allowed_methods[0]

        contamination = _parse_float_choice(params.get("contamination"), VALID_CONTAM, 0.05)
        knn_k = _parse_int_choice(params.get("knn_k"), VALID_KNN_K, 5)
        lof_k = _parse_int_choice(params.get("lof_k"), VALID_LOF_K, 20)
        eps_val = _parse_eps(params.get("eps"))
        min_samples = _parse_int_choice(params.get("min_samples"), VALID_MIN_SAMPLES, 8)

        vis_mode = params.get("vis_mode", "pca")
        if vis_mode not in ("pca", "scatter"):
            vis_mode = "pca"
        vis_x = params.get("vis_x", target_vars[0])
        if vis_x not in target_vars:
            vis_x = target_vars[0]
        vis_y = params.get("vis_y", target_vars[2] if len(target_vars) > 2 else target_vars[-1])
        if vis_y not in target_vars:
            vis_y = target_vars[2] if len(target_vars) > 2 else target_vars[-1]

        variable_cache_key = "__7D__" if scope == "multivariate" else variable
        analysis = get_cached_outlier_scope(
            team_key,
            scope,
            variable_cache_key,
            method,
            contamination,
            knn_k,
            lof_k,
            eps_val,
            min_samples,
        )

        subset = df if team_key == ALL_TEAMS else df[df[TEAM_COL].isin(selected_team_list)]
        active_result = analysis["active_result"]

        vis_note = None
        if scope == "multivariate":
            mv_fig = build_multivariate_outlier_figure(
                subset, target_vars, active_result, vis_mode=vis_mode, vis_x=vis_x, vis_y=vis_y
            )
            graph_json = mv_fig["graph_json"] if mv_fig else None
            vis_note = mv_fig["note"] if mv_fig else None
        else:
            graph_json = build_univariate_outlier_figure(subset, variable, active_result)

        score_graph_json = build_score_or_comparison_figure(analysis["method_cards"], active_result)
        iqr_det = analysis["iqr_details"]
        iqr_ext_det = analysis["iqr_ext_details"]

        return render_template(
            "outliers.html",
            teams=teams,
            default_group_key=",".join(DEFAULT_GROUP_TEAMS),
            variables=quant_vars,
            target_vars=target_vars,
            methods=OUTLIER_METHODS,
            scope_methods=allowed_methods,
            dictionary=DATA_DICTIONARY,
            distinctions=CONCEPTUAL_DISTINCTIONS,
            column_summary=col_summary,
            n_base_rows=len(df),
            n_base_cols=df.shape[1],
            theory_guide=OUTLIER_THEORY_GUIDE,
            selected_scope=scope,
            selected_team=team_key,
            selected_variable=variable,
            selected_method=method,
            selected_contamination=contamination,
            selected_knn_k=knn_k,
            selected_lof_k=lof_k,
            selected_eps=eps_val,
            selected_min_samples=min_samples,
            selected_vis_mode=vis_mode,
            selected_vis_x=vis_x,
            selected_vis_y=vis_y,
            valid_contam=VALID_CONTAM,
            valid_knn_k=VALID_KNN_K,
            valid_lof_k=VALID_LOF_K,
            valid_eps=VALID_EPS,
            valid_min_samples=VALID_MIN_SAMPLES,
            analysis=analysis,
            active_result=active_result,
            method_counts=analysis["method_cards"],
            grubbs_info=analysis["grubbs_info"],
            n_total=analysis["n_total"],
            n_outliers=analysis["n_outliers"],
            pct_outliers=analysis["pct_outliers"],
            lower_iqr=iqr_det.get("lower_fence"),
            upper_iqr=iqr_det.get("upper_fence"),
            lower_ext=iqr_ext_det.get("lower_fence"),
            upper_ext=iqr_ext_det.get("upper_fence"),
            outlier_cols=analysis["record_cols"],
            outlier_rows=analysis["record_rows"],
            vis_note=vis_note,
            graph_json=graph_json,
            score_graph_json=score_graph_json,
        )
