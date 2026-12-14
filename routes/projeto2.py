"""
routes/projeto2.py
==================
Rotas modulares do Projeto 2:
    * /projeto2             -> Visão Geral do Projeto 2
    * /projeto2/parte1      -> Parte 1: K-Means (times selecionados)
    * /projeto2/parte2      -> Parte 2: Hierarchical, DBSCAN, GMM e Spectral (sub-abas)
    * /projeto2/parte3      -> Parte 3: Agrupamento de Equipes (todos os 30 times)
    * /projeto2/comparacao  -> Comparação dos 5 Algoritmos (Partidas vs. Equipes)
    * /projeto2/teoria      -> Fundamentação Teórica (K-Means + 5 Algoritmos + Referências)
"""

from __future__ import annotations

from flask import Flask, render_template, request

from src.clustering import (
    ALGORITHM_REGISTRY,
    KMEANS_HYPERPARAMS_JUSTIFICATION,
    KMEANS_THEORY_ITEMS,
    PROJECT2_ALGORITHMS_THEORY,
    THEORY_REFERENCES,
    VALID_DISTANCE_METRICS,
    VALID_GMM_COVARIANCES,
    VALID_HIERARCHICAL_LINKAGES,
    VALID_SCATTER_MODES,
    VALID_SPECTRAL_AFFINITIES,
    build_clustering_view_context,
    build_comparison_conclusion,
    compare_algorithms,
    compute_algorithms_ari_matrix,
    parse_clustering_params,
    prepare_clustering_data,
)
from src.config import VALID_K_VALUES
from src.data_prep import DATA_DICTIONARY
from src.data_store import get_clean_df, get_target_variables, get_teams
from src.visualization.clustering_charts import build_algorithms_comparison_figure

PART2_ALGORITHMS: tuple[str, ...] = ("hierarchical", "dbscan", "gmm", "spectral")


def register(app: Flask) -> None:
    """Registra todas as rotas independentes do Projeto 2."""

    @app.route("/projeto2", endpoint="projeto2")
    def projeto2():
        """Visão Geral do Projeto 2 e mapa de navegação entre as partes."""
        df = get_clean_df()
        all_teams = get_teams()
        features = get_target_variables()
        return render_template(
            "projeto2/overview.html",
            n_rows=len(df),
            n_teams=len(all_teams),
            features=features,
            dictionary=DATA_DICTIONARY,
            algorithms=ALGORITHM_REGISTRY,
        )

    @app.route("/projeto2/parte1", methods=["GET", "POST"], endpoint="projeto2_parte1")
    def projeto2_parte1():
        """Parte 1 — K-Means sobre observações equipe-partida das equipes selecionadas."""
        df = get_clean_df()
        all_teams = get_teams()
        features = get_target_variables()
        raw_params = request.form if request.method == "POST" else request.args

        req = parse_clustering_params(
            raw_params,
            all_teams=all_teams,
            features=features,
            default_scope="selected_teams",
            default_algorithm="kmeans",
            allowed_algorithms=("kmeans",),
        )
        ctx = build_clustering_view_context(
            df,
            features=features,
            req_params=req,
            include_k_comparison=True,
            include_algo_comparison=False,
            part_id="parte1",
        )
        return render_template(
            "projeto2/parte1_kmeans.html",
            all_teams=all_teams,
            features=features,
            dictionary=DATA_DICTIONARY,
            algorithms=ALGORITHM_REGISTRY,
            k_values=VALID_K_VALUES,
            scatter_modes=VALID_SCATTER_MODES,
            selected_scope=req.scope,
            selected_algorithm=req.algorithm,
            selected_k=req.k,
            selected_variable=req.variable,
            scatter_x=req.scatter_x,
            scatter_y=req.scatter_y,
            scatter_mode=req.scatter_mode,
            hyperparams_guide=KMEANS_HYPERPARAMS_JUSTIFICATION,
            **ctx,
        )

    @app.route("/projeto2/parte2", methods=["GET", "POST"], endpoint="projeto2_parte2")
    def projeto2_parte2():
        """Parte 2 — Hierarchical, DBSCAN, GMM e Spectral em sub-abas independentes."""
        df = get_clean_df()
        all_teams = get_teams()
        features = get_target_variables()
        raw_params = request.form if request.method == "POST" else request.args

        req = parse_clustering_params(
            raw_params,
            all_teams=all_teams,
            features=features,
            default_scope="selected_teams",
            default_algorithm="hierarchical",
            allowed_algorithms=PART2_ALGORITHMS,
        )
        ctx = build_clustering_view_context(
            df,
            features=features,
            req_params=req,
            include_k_comparison=(req.algorithm != "dbscan"),
            include_algo_comparison=False,
            part_id="parte2",
        )
        algo_theory = next(
            (item for item in PROJECT2_ALGORITHMS_THEORY if item["key"] == req.algorithm),
            None,
        )
        return render_template(
            "projeto2/parte2_algorithms.html",
            all_teams=all_teams,
            features=features,
            dictionary=DATA_DICTIONARY,
            algorithms=ALGORITHM_REGISTRY,
            part2_algorithms=PART2_ALGORITHMS,
            k_values=VALID_K_VALUES,
            linkage_options=VALID_HIERARCHICAL_LINKAGES,
            metric_options=VALID_DISTANCE_METRICS,
            covariance_options=VALID_GMM_COVARIANCES,
            affinity_options=VALID_SPECTRAL_AFFINITIES,
            scatter_modes=VALID_SCATTER_MODES,
            selected_scope=req.scope,
            selected_algorithm=req.algorithm,
            selected_k=req.k,
            selected_eps=req.eps,
            selected_min_samples=req.min_samples,
            selected_linkage=req.linkage_method,
            selected_metric=req.metric,
            selected_covariance=req.covariance_type,
            selected_affinity=req.affinity,
            selected_n_neighbors=req.n_neighbors,
            selected_variable=req.variable,
            scatter_x=req.scatter_x,
            scatter_y=req.scatter_y,
            scatter_mode=req.scatter_mode,
            algo_theory=algo_theory,
            **ctx,
        )

    @app.route("/projeto2/parte3", methods=["GET", "POST"], endpoint="projeto2_parte3")
    def projeto2_parte3():
        """Parte 3 — Agrupamento de Equipes considerando todos os 30 times do dataset."""
        df = get_clean_df()
        all_teams = get_teams()
        features = get_target_variables()
        raw_params = request.form if request.method == "POST" else request.args

        req = parse_clustering_params(
            raw_params,
            all_teams=all_teams,
            features=features,
            default_scope="all_teams",
            default_algorithm="kmeans",
        )
        req = req.__class__(
            scope="all_teams",
            selected_teams=all_teams,
            algorithm=req.algorithm,
            k=req.k,
            eps=req.eps,
            min_samples=req.min_samples,
            linkage_method=req.linkage_method,
            metric=req.metric,
            covariance_type=req.covariance_type,
            affinity=req.affinity,
            n_neighbors=req.n_neighbors,
            variable=req.variable,
            scatter_x=req.scatter_x,
            scatter_y=req.scatter_y,
            scatter_mode=req.scatter_mode,
        )
        ctx = build_clustering_view_context(
            df,
            features=features,
            req_params=req,
            include_k_comparison=(req.algorithm != "dbscan"),
            include_algo_comparison=False,
            part_id="parte3",
        )
        return render_template(
            "projeto2/parte3_teams.html",
            all_teams=all_teams,
            features=features,
            dictionary=DATA_DICTIONARY,
            algorithms=ALGORITHM_REGISTRY,
            k_values=VALID_K_VALUES,
            linkage_options=VALID_HIERARCHICAL_LINKAGES,
            metric_options=VALID_DISTANCE_METRICS,
            covariance_options=VALID_GMM_COVARIANCES,
            affinity_options=VALID_SPECTRAL_AFFINITIES,
            scatter_modes=VALID_SCATTER_MODES,
            selected_scope="all_teams",
            selected_algorithm=req.algorithm,
            selected_k=req.k,
            selected_eps=req.eps,
            selected_min_samples=req.min_samples,
            selected_linkage=req.linkage_method,
            selected_metric=req.metric,
            selected_covariance=req.covariance_type,
            selected_affinity=req.affinity,
            selected_n_neighbors=req.n_neighbors,
            selected_variable=req.variable,
            scatter_x=req.scatter_x,
            scatter_y=req.scatter_y,
            scatter_mode=req.scatter_mode,
            **ctx,
        )

    @app.route("/projeto2/comparacao", methods=["GET", "POST"], endpoint="projeto2_comparacao")
    def projeto2_comparacao():
        """Comparação multidimensional dos 5 algoritmos, concordância ARI e síntese geral."""
        df = get_clean_df()
        all_teams = get_teams()
        features = get_target_variables()
        raw_params = request.form if request.method == "POST" else request.args

        req = parse_clustering_params(
            raw_params,
            all_teams=all_teams,
            features=features,
            default_scope="selected_teams",
            default_algorithm="kmeans",
        )

        common_kwargs = {
            "n_clusters": req.k,
            "eps": req.eps,
            "min_samples": req.min_samples,
            "linkage_method": req.linkage_method,
            "metric": req.metric,
            "covariance_type": req.covariance_type,
            "affinity": req.affinity,
            "n_neighbors": req.n_neighbors,
        }
        prep_matches = prepare_clustering_data(
            df, scope="selected_teams", teams=req.selected_teams, features=features
        )
        comp_matches = compare_algorithms(prep_matches, **common_kwargs)
        ari_matches = compute_algorithms_ari_matrix(prep_matches, **common_kwargs)
        chart_matches = build_algorithms_comparison_figure(comp_matches)

        prep_teams = prepare_clustering_data(df, scope="all_teams", features=features)
        comp_teams = compare_algorithms(prep_teams, **common_kwargs)
        ari_teams = compute_algorithms_ari_matrix(prep_teams, **common_kwargs)
        chart_teams = build_algorithms_comparison_figure(comp_teams)

        general_conclusion = build_comparison_conclusion(comp_matches, comp_teams, ari_matches, ari_teams)

        return render_template(
            "projeto2/comparacao.html",
            all_teams=all_teams,
            selected_teams=prep_matches.selected_teams,
            k_values=VALID_K_VALUES,
            covariance_options=VALID_GMM_COVARIANCES,
            selected_k=req.k,
            selected_eps=req.eps,
            selected_min_samples=req.min_samples,
            selected_covariance=req.covariance_type,
            n_matches=len(prep_matches.work_df),
            n_teams=len(prep_teams.work_df),
            comp_matches=comp_matches,
            comp_teams=comp_teams,
            ari_matches=ari_matches,
            ari_teams=ari_teams,
            general_conclusion=general_conclusion,
            chart_matches=chart_matches,
            chart_teams=chart_teams,
        )

    @app.route("/projeto2/teoria", endpoint="projeto2_teoria")
    def projeto2_teoria():
        """Página independente de Fundamentação Teórica dos 5 algoritmos + Referências."""
        return render_template(
            "projeto2/teoria.html",
            hyperparams_guide=KMEANS_HYPERPARAMS_JUSTIFICATION,
            kmeans_theory=KMEANS_THEORY_ITEMS,
            algorithms_theory=PROJECT2_ALGORITHMS_THEORY,
            theory_references=THEORY_REFERENCES,
        )
