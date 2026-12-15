"""
routes/projeto3.py
==================
Rotas HTTP modulares do Projeto 3 (Feature Selection) atuando exclusivamente como
controlador fino sobre `src/feature_selection/service.py` e `src/visualization/`.

Nenhuma rota implementa cálculos estatísticos nem expõe `evaluate_locked_heldout_test`.
"""

from __future__ import annotations

from typing import Any

from flask import Flask, abort, render_template, request

from src.data_store import get_clean_df, get_quality_audit, get_teams
from src.feature_selection import (
    FALLACY_GUARDS,
    build_scientific_interpretation,
    get_cache_stats,
    get_theoretical_reference,
    prepare_analysis,
    run_consolidated_diagnostics,
    run_hybrid_analysis,
    run_method,
    run_selection_evaluation,
    run_stability_analysis,
)
from src.visualization.fs_charts import build_method_ranking_figure, build_temporal_splits_figure
from src.visualization.fs_companion_charts import build_method_companion_figure
from src.visualization.fs_hybrid_charts import (
    build_agreement_heatmap_figure,
    build_diagnostics_corr_figure,
    build_diagnostics_skew_figure,
    build_hybrid_heatmap_figure,
    build_hybrid_ranking_figure,
    build_selection_eval_figure,
    build_stability_folds_figure,
)

from .p3_helpers import (
    P3_METHOD_META,
    build_shared_context,
    parse_fs_params,
)


def _method_kwargs_for_request(method_key: str, state: Any) -> dict[str, Any] | None:
    if method_key == "random_forest" and state.compute_permutation:
        return {"compute_permutation": True}
    if method_key == "mutual_information" and (state.mi_k != 3 or state.mi_strategy != "type_aware"):
        return {"n_neighbors": state.mi_k, "discrete_strategy": state.mi_strategy}
    return None


def _build_prep_sample_preview(prep: Any, max_rows: int = 8) -> dict[str, Any]:
    """Prepara amostra ilustrativa somente do desenvolvimento (nunca expõe o teste)."""
    X_dev, y_dev, ids_dev = prep.get_exploratory_dev_data()
    n_show = min(max_rows, len(X_dev))
    cols = list(X_dev.columns[:8])
    rows = []
    dev_idx = list(prep.splits.dev_indices)[:n_show]
    src_dates = prep.feature_source_dates
    tgt_dates = prep.target_dates
    for local_i in range(n_show):
        orig_i = dev_idx[local_i]
        row_vals = [float(X_dev[c].iloc[local_i]) for c in cols]
        src_desc = (
            str(src_dates.iloc[orig_i]["FEATURE_ORIGIN_SUMMARY"])
            if "FEATURE_ORIGIN_SUMMARY" in src_dates.columns
            else "—"
        )
        rows.append({
            "game_id": str(ids_dev["GAME_ID"].iloc[local_i]),
            "target_date": str(tgt_dates.iloc[orig_i])[:10],
            "source_origin": src_desc,
            "target_val": float(y_dev.iloc[local_i]),
            "x_vals": row_vals,
        })
    return {"cols": cols, "total_p": len(X_dev.columns), "rows": rows}


def register(app: Flask) -> None:
    """Registra as 12 entradas web do Projeto 3 preservando integralmente P1 e P2."""

    @app.route("/projeto3", methods=["GET", "POST"], endpoint="projeto3_overview")
    def projeto3_overview():
        all_teams = get_teams()
        raw = request.form if request.method == "POST" else request.args
        state = parse_fs_params(raw, all_teams)
        df = get_clean_df()
        audit = get_quality_audit()
        temporal = audit.get("temporal", {})
        theory = get_theoretical_reference()
        ctx = build_shared_context(state, all_teams, "overview")
        return render_template(
            "projeto3/overview.html",
            n_rows=len(df),
            n_cols=df.shape[1],
            n_teams=len(all_teams),
            n_games=int(df["GAME_ID"].nunique()) if "GAME_ID" in df.columns else 0,
            min_date=temporal.get("min_date", "2025-10-21"),
            max_date=temporal.get("max_date", "2026-03-29"),
            fs_vs_pca=theory["fs_vs_pca"],
            methods_meta=list(P3_METHOD_META.values()),
            **ctx,
        )

    @app.route("/projeto3/preparacao", methods=["GET", "POST"], endpoint="projeto3_preparacao")
    def projeto3_preparacao():
        all_teams = get_teams()
        raw = request.form if request.method == "POST" else request.args
        state = parse_fs_params(raw, all_teams)
        prep = prepare_analysis(
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
            display_top_k=state.display_top_k,
        )
        timeline_chart = build_temporal_splits_figure(prep)
        sample_preview = _build_prep_sample_preview(prep) if prep.available else None
        ctx = build_shared_context(state, all_teams, "prep")
        return render_template(
            "projeto3/prep.html",
            prep=prep,
            timeline_chart=timeline_chart,
            sample_preview=sample_preview,
            **ctx,
        )

    @app.route("/projeto3/metodo/<method_slug>", methods=["GET", "POST"], endpoint="projeto3_metodo")
    def projeto3_metodo(method_slug: str):
        meta = P3_METHOD_META.get(method_slug)
        if meta is None:
            abort(404)
        all_teams = get_teams()
        raw = request.form if request.method == "POST" else request.args
        state = parse_fs_params(raw, all_teams)
        method_key = meta["method"]

        prep = prepare_analysis(
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
            display_top_k=state.display_top_k,
        )
        m_kwargs = _method_kwargs_for_request(method_key, state)
        result = run_method(
            method_key,
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
            display_top_k=state.display_top_k,
            method_kwargs=m_kwargs,
        )

        # Sempre entrega o ranking completo para filtragem/realce instantâneo Top K em JS sem refit
        primary_chart = build_method_ranking_figure(result, prep, top_k=state.display_top_k)
        companion_chart = build_method_companion_figure(result, prep)
        ctx = build_shared_context(state, all_teams, method_slug)
        return render_template(
            "projeto3/method.html",
            meta=meta,
            prep=prep,
            result=result,
            displayed_rows=result.top_k(state.display_top_k),
            primary_chart=primary_chart,
            companion_chart=companion_chart,
            cache_stats=get_cache_stats(),
            **ctx,
        )

    @app.route("/projeto3/hibrido", methods=["GET", "POST"], endpoint="projeto3_hibrido")
    def projeto3_hibrido():
        all_teams = get_teams()
        raw = request.form if request.method == "POST" else request.args
        state = parse_fs_params(raw, all_teams)
        prep = prepare_analysis(
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
            display_top_k=state.display_top_k,
        )
        hybrid = run_hybrid_analysis(
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
            display_top_k=state.display_top_k,
            selected_methods=state.selected_methods,
            include_vif=state.include_vif,
        )
        stability = (
            run_stability_analysis(
                team=state.team,
                target=state.target,
                scope=state.scope,
                temporal_transform=state.temporal_transform,
                feature_pool=state.feature_pool,
                align_common_dates=state.align_common_dates,
                methods=state.selected_methods,
                include_vif=state.include_vif,
            )
            if state.run_stability
            else None
        )
        # Somente folds de desenvolvimento ('temporal_cv'), NUNCA teste reservado
        selection_eval = (
            run_selection_evaluation(
                team=state.team,
                target=state.target,
                scope=state.scope,
                temporal_transform=state.temporal_transform,
                feature_pool=state.feature_pool,
                align_common_dates=state.align_common_dates,
                methods=state.selected_methods,
                include_vif=state.include_vif,
                mode="temporal_cv",
            )
            if state.run_selection_eval
            else None
        )
        interp = build_scientific_interpretation(
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
            selected_methods=state.selected_methods,
            include_vif=state.include_vif,
            include_stability=state.run_stability,
            include_selection_eval=state.run_selection_eval,
        )

        agree_sp = build_agreement_heatmap_figure(hybrid.agreement, matrix_key="spearman_matrix", title_suffix="Spearman entre Rankings") if hybrid.applicable else None
        agree_jac = build_agreement_heatmap_figure(hybrid.agreement, matrix_key="jaccard_top5", title_suffix="Jaccard Top 5") if hybrid.applicable else None
        ctx = build_shared_context(state, all_teams, "hybrid")
        return render_template(
            "projeto3/hybrid.html",
            prep=prep,
            hybrid=hybrid,
            displayed_rows=hybrid.top_k(state.display_top_k),
            stability=stability,
            selection_eval=selection_eval,
            interp=interp,
            fallacy_guards=FALLACY_GUARDS,
            bar_chart=build_hybrid_ranking_figure(hybrid, top_k=state.display_top_k),
            heatmap_chart=build_hybrid_heatmap_figure(hybrid, top_k=state.display_top_k),
            agree_sp_chart=agree_sp,
            agree_jac_chart=agree_jac,
            stab_chart=build_stability_folds_figure(stability) if stability else None,
            eval_chart=build_selection_eval_figure(selection_eval, state.target) if selection_eval else None,
            cache_stats=get_cache_stats(),
            **ctx,
        )

    @app.route("/projeto3/diagnosticos", methods=["GET", "POST"], endpoint="projeto3_diagnosticos")
    def projeto3_diagnosticos():
        all_teams = get_teams()
        raw = request.form if request.method == "POST" else request.args
        state = parse_fs_params(raw, all_teams)
        prep = prepare_analysis(
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
        )
        advanced = state.diag_mode == "advanced"
        bundle = run_consolidated_diagnostics(
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
            include_ml=advanced,
            include_stability=advanced,
            include_selection_eval=advanced,
        )
        stability = (
            run_stability_analysis(
                team=state.team,
                target=state.target,
                scope=state.scope,
                temporal_transform=state.temporal_transform,
                feature_pool=state.feature_pool,
                align_common_dates=state.align_common_dates,
            )
            if advanced
            else None
        )

        vif_res = run_method(
            "vif",
            team=state.team,
            target=state.target,
            scope=state.scope,
            temporal_transform=state.temporal_transform,
            feature_pool=state.feature_pool,
            align_common_dates=state.align_common_dates,
        )
        ctx = build_shared_context(state, all_teams, "diagnostics")
        return render_template(
            "projeto3/diagnostics.html",
            prep=prep,
            bundle=bundle,
            stability=stability,
            advanced_mode=advanced,
            corr_chart=build_diagnostics_corr_figure(bundle),
            skew_chart=build_diagnostics_skew_figure(bundle),
            vif_chart=build_method_companion_figure(vif_res, prep),
            stab_chart=build_stability_folds_figure(stability) if stability else None,
            **ctx,
        )

    @app.route("/projeto3/teoria", endpoint="projeto3_teoria")
    def projeto3_teoria():
        all_teams = get_teams()
        state = parse_fs_params(request.args, all_teams)
        theory = get_theoretical_reference()
        ctx = build_shared_context(state, all_teams, "theory")
        return render_template(
            "projeto3/theory.html",
            theory=theory,
            fallacy_guards=FALLACY_GUARDS,
            **ctx,
        )
