"""
Testes unitários para o pacote `src.clustering` e gráficos padronizados do Projeto 2.
"""

from __future__ import annotations

import json
import unittest

import tests  # noqa: F401
from src.clustering import (
    ALGORITHM_REGISTRY,
    answer_basketball_questions,
    compare_algorithms,
    compare_k_values,
    prepare_clustering_data,
    profile_clusters,
    run_clustering,
)
from src.data_store import get_clean_df, get_target_variables
from src.visualization.clustering_charts import (
    build_algorithms_comparison_figure,
    build_cluster_boxplot_figure,
    build_cluster_counts_figure,
    build_cluster_histogram_figure,
    build_cluster_radar_figure,
    build_cluster_scatter_figure,
    build_cluster_timeline_figure,
    build_dendrogram_figure,
    build_k_comparison_figure,
)


class TestUnitClustering(unittest.TestCase):
    """Valida pré-processamento, os 5 algoritmos, métricas, perfis e gráficos."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = get_clean_df()
        cls.features = get_target_variables()

    def test_prepare_selected_teams_and_all_teams(self) -> None:
        prep_sel = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL"], features=self.features
        )
        self.assertEqual(set(prep_sel.selected_teams), {"BOS", "LAL"})
        self.assertGreater(len(prep_sel.work_df), 100)
        self.assertEqual(prep_sel.X_scaled.shape[1], 7)

        prep_all = prepare_clustering_data(
            self.df, scope="all_teams", features=self.features
        )
        self.assertEqual(len(prep_all.work_df), 30)
        self.assertEqual(prep_all.X_scaled.shape, (30, 7))

    def test_all_five_algorithms_on_both_scopes(self) -> None:
        prep_sel = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL", "GSW"], features=self.features
        )
        prep_all = prepare_clustering_data(self.df, scope="all_teams", features=self.features)

        for prep in (prep_sel, prep_all):
            for algo_key in ALGORITHM_REGISTRY:
                res = run_clustering(prep, algorithm=algo_key, n_clusters=3, eps=1.8, min_samples=3)
                self.assertEqual(len(res.labels), len(prep.work_df))
                if algo_key != "dbscan":
                    self.assertEqual(res.n_clusters_found, 3)
                    self.assertIsNotNone(res.silhouette)

    def test_k_comparison_algorithm_comparison_and_questions(self) -> None:
        prep = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL", "GSW"], features=self.features
        )
        res = run_clustering(prep, algorithm="kmeans", n_clusters=3)
        profiles = profile_clusters(prep, res)
        self.assertEqual(len(profiles), 3)
        self.assertAlmostEqual(sum(p["pct"] for p in profiles), 100.0, delta=0.2)

        k_comp = compare_k_values(prep, algorithm="kmeans", k_values=(2, 3, 4))
        self.assertEqual([r["k"] for r in k_comp["rows"]], [2, 3, 4])
        self.assertIn(k_comp["best_k"], (2, 3, 4))

        algo_comp = compare_algorithms(prep, n_clusters=3)
        self.assertEqual(len(algo_comp["rows"]), 5)

        qas = answer_basketball_questions(prep, res, profiles)
        self.assertEqual(len(qas), 6)

    def test_clustering_charts_have_titles_and_labels(self) -> None:
        prep = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL"], features=self.features
        )
        res = run_clustering(prep, algorithm="hierarchical", n_clusters=3)
        profiles = profile_clusters(prep, res)
        k_comp = compare_k_values(prep, algorithm="hierarchical")
        algo_comp = compare_algorithms(prep, n_clusters=3)

        figures_json = [
            build_cluster_scatter_figure(prep, res, "PTS", "AST"),
            build_cluster_boxplot_figure(prep, res, "PTS"),
            build_cluster_radar_figure(profiles, self.features),
            build_cluster_histogram_figure(prep, res, "PTS"),
            build_cluster_timeline_figure(self.df, prep, res, "PTS"),
            build_cluster_counts_figure(profiles, "selected_teams"),
            build_k_comparison_figure(k_comp),
            build_algorithms_comparison_figure(algo_comp),
            build_dendrogram_figure(prep),
        ]
        for fig_str in figures_json:
            fig_dict = json.loads(fig_str)
            self.assertIn("title", fig_dict["layout"])
            self.assertTrue(fig_dict["layout"]["title"]["text"])


if __name__ == "__main__":
    unittest.main()

