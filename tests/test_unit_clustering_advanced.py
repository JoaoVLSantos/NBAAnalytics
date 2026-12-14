"""
Testes unitários avançados para Etapa 5 (`COR-P2-CLU-001`):
    * Rastreamento de exclusão/NaN/Inf/variância nula no pré-processamento
    * Casos degenerados e fronteiras matemáticas dos 5 algoritmos
    * Proteção contra o viés Silhouette vs. Cobertura no DBSCAN
    * Liderança independente por variável, empates, B_k e matriz Equipe × Cluster
    * Gráficos PCA 2D, Radar linear deslocado, Histograma com bins comuns e Cronologia
"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import tests  # noqa: F401
from src.clustering import (
    DEFAULT_DBSCAN_EPS,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    PreparedClusteringData,
    compare_algorithms,
    compare_gmm_covariances,
    compare_k_values,
    compare_spectral_configs,
    compute_feature_leaders,
    compute_gmm_free_parameters,
    compute_origin_proximity_summary,
    compute_team_cluster_matrix,
    explore_dbscan_grid,
    prepare_clustering_data,
    profile_clusters,
    run_clustering,
)
from src.data_store import get_clean_df, get_target_variables
from src.visualization.clustering_charts import (
    build_cluster_histogram_figure,
    build_cluster_radar_figure,
    build_cluster_scatter_figure,
    build_cluster_timeline_figure,
    build_dbscan_sensitivity_figure,
    build_gmm_covariance_figure,
    build_team_cluster_distribution_figure,
)


def _make_synthetic_df(n_a: int = 12, n_b: int = 12, include_outliers: bool = True) -> pd.DataFrame:
    """Gera base sintética controlada com 2 grupos densos e eventuais pontos esparsos."""
    rng = np.random.default_rng(123)
    feats = ["PTS", "REB", "AST", "STL", "BLK", "PF", "FG3M"]
    cluster_a = rng.normal(loc=[125, 48, 30, 9, 6, 18, 16], scale=0.12, size=(n_a, 7))
    cluster_b = rng.normal(loc=[95, 36, 18, 5, 3, 24, 8], scale=0.12, size=(n_b, 7))
    rows = np.vstack([cluster_a, cluster_b])
    teams = ["AAA"] * n_a + ["BBB"] * n_b
    if include_outliers:
        sparse = np.array([
            [140 + (i % 3) * 35, 10 + (i * 19) % 70, 5 + (i * 23) % 55, 2 + (i % 5) * 4, (i * 7) % 15, 35 - (i % 4) * 8, 25 - (i % 6) * 4]
            for i in range(18)
        ], dtype=float)
        rows = np.vstack([rows, sparse])
        teams += ["CCC"] * 18

    df = pd.DataFrame(rows, columns=feats)
    df["TEAM_ABBREVIATION"] = teams
    df["TEAM_ID"] = [100 if t == "AAA" else (200 if t == "BBB" else 300) for t in teams]
    df["GAME_ID"] = [f"00225{idx:05d}" for idx in range(len(df))]
    df["GAME_DATE"] = pd.date_range("2025-10-21", periods=len(df), freq="D")
    return df


class TestUnitClusteringAdvanced(unittest.TestCase):
    """Valida invariantes científicas, casos degenerados e comparação multidimensional."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = get_clean_df()
        cls.features = get_target_variables()

    def test_preprocessing_audit_nan_inf_constant_and_order(self) -> None:
        df_syn = _make_synthetic_df(include_outliers=False).copy()
        df_syn["CONST"] = 5.0
        df_syn.loc[0, "PTS"] = np.inf
        df_syn.loc[1, "AST"] = np.nan

        prep = prepare_clustering_data(
            df_syn,
            scope="selected_teams",
            teams=["AAA", "BBB"],
            features=["PTS", "AST", "CONST"],
        )
        self.assertEqual(prep.n_initial, 24)
        self.assertEqual(prep.n_excluded, 2)
        self.assertEqual(prep.n_valid, 22)
        self.assertEqual(prep.constant_features, ["CONST"])
        self.assertTrue(np.allclose(prep.X_scaled[:, 2], 0.0))

        # Ordem canônica das 7 variáveis obrigatórias
        prep_nba = prepare_clustering_data(self.df, scope="all_teams")
        self.assertEqual(prep_nba.features, ["PTS", "REB", "AST", "STL", "BLK", "PF", "FG3M"])
        self.assertEqual(prep_nba.n_valid, 30)
        self.assertGreaterEqual(prep_nba.n_games_min or 0, 70)

    def test_insufficient_samples_and_degenerate_dbscan(self) -> None:
        df_one = _make_synthetic_df(n_a=1, n_b=0, include_outliers=False).iloc[:1]
        prep_one = prepare_clustering_data(df_one, scope="selected_teams", teams=["AAA"])
        res_one = run_clustering(prep_one, algorithm="kmeans", n_clusters=2)
        self.assertFalse(res_one.applicable)
        self.assertEqual(res_one.status, "inapplicable")
        self.assertIsNone(res_one.silhouette)

        prep_real = prepare_clustering_data(self.df, scope="all_teams", features=self.features)
        # Tudo ruído (sem sobrescrita oculta)
        res_noise = run_clustering(prep_real, algorithm="dbscan", eps=0.2, min_samples=4)
        self.assertEqual(res_noise.status, "degenerate")
        self.assertEqual(res_noise.n_clusters_found, 0)
        self.assertEqual(res_noise.grouped_count, 0)
        self.assertEqual(res_noise.n_noise, 30)
        self.assertEqual(res_noise.coverage_pct, 0.0)
        self.assertIsNone(res_noise.silhouette)
        self.assertEqual(res_noise.effective_params["min_samples"], 4)

        # Único cluster (eps gigante -> N_clusters = 1 -> Silhouette deve ser None, nunca 0.0)
        res_single = run_clustering(prep_real, algorithm="dbscan", eps=10.0, min_samples=2)
        self.assertEqual(res_single.n_clusters_found, 1)
        self.assertIsNone(res_single.silhouette)

    def test_dbscan_coverage_trap_and_ari_separated_blobs(self) -> None:
        df_trap = _make_synthetic_df(n_a=8, n_b=8, include_outliers=True)
        prep_trap = prepare_clustering_data(df_trap, scope="selected_teams", teams=["AAA", "BBB", "CCC"])

        comp = compare_algorithms(prep_trap, n_clusters=2, eps=0.35, min_samples=3)
        rows_by_key = {r["key"]: r for r in comp["rows"]}
        db_row = rows_by_key["dbscan"]
        self.assertLess(db_row["coverage_pct"], 60.0)
        self.assertIsNotNone(db_row["silhouette"])
        self.assertEqual(db_row["eval_universe"], "clustered_only")
        # DBSCAN parcial não pode vencer partição global 100%
        self.assertNotEqual(comp["best_algorithm"], "dbscan")
        self.assertEqual(rows_by_key[comp["best_algorithm"]]["coverage_pct"], 100.0)
        self.assertIsNotNone(comp["common_subset"])

        # Valida também o caso real da Parte 3 (30 equipes): eps=1.8, min_samples=3 -> 40% cobertura
        prep_real_all = prepare_clustering_data(self.df, scope="all_teams", features=self.features)
        comp_real = compare_algorithms(prep_real_all, n_clusters=3, eps=1.8, min_samples=3)
        real_rows = {r["key"]: r for r in comp_real["rows"]}
        self.assertEqual(real_rows["dbscan"]["grouped_count"], 12)
        self.assertEqual(real_rows["dbscan"]["coverage_pct"], 40.0)
        self.assertEqual(comp_real["best_algorithm"], "hierarchical")

        # Validação invariante à permutação de rótulos (ARI == 1.0) em blobs puros
        df_clean_blobs = _make_synthetic_df(n_a=15, n_b=15, include_outliers=False)
        prep_blobs = prepare_clustering_data(df_clean_blobs, scope="selected_teams", teams=["AAA", "BBB"])
        res_km = run_clustering(prep_blobs, algorithm="kmeans", n_clusters=2)
        true_labels = np.array([0] * 15 + [1] * 15)
        self.assertEqual(adjusted_rand_score(true_labels, res_km.labels), 1.0)

    def test_hierarchical_gmm_spectral_guards_and_formulas(self) -> None:
        prep_all = prepare_clustering_data(self.df, scope="all_teams", features=self.features)

        # Ward só aceita Euclidiana
        res_h = run_clustering(prep_all, algorithm="hierarchical", n_clusters=3, linkage_method="ward", metric="manhattan")
        self.assertEqual(res_h.effective_params["metric"], "euclidean")
        self.assertTrue(any("Ward" in w for w in res_h.warnings_list))
        self.assertTrue(res_h.empirical_centers_note)

        # Contagem analítica exata de parâmetros livres do GMM (K=3, d=7)
        self.assertEqual(compute_gmm_free_parameters(3, 7, "full"), 107)
        self.assertEqual(compute_gmm_free_parameters(3, 7, "tied"), 51)
        self.assertEqual(compute_gmm_free_parameters(3, 7, "diag"), 44)
        self.assertEqual(compute_gmm_free_parameters(3, 7, "spherical"), 26)

        res_gmm_full = run_clustering(prep_all, algorithm="gmm", n_clusters=3, covariance_type="full")
        self.assertEqual(res_gmm_full.n_free_params, 107)
        self.assertTrue(any("sobreparametriz" in lim.lower() for lim in res_gmm_full.limitations))

        gmm_covs = compare_gmm_covariances(prep_all, n_clusters=3)
        self.assertEqual(len(gmm_covs["rows"]), 4)
        self.assertEqual(sum(1 for r in gmm_covs["rows"] if not r["overfit_risk"]), 1)

        # Spectral preserva n_neighbors=10 em N=30 e ajusta apenas quando n_neighbors >= N
        res_sp_30 = run_clustering(prep_all, algorithm="spectral", n_clusters=3, n_neighbors=10)
        self.assertEqual(res_sp_30.effective_params["n_neighbors"], 10)

        df_small = _make_synthetic_df(n_a=3, n_b=2, include_outliers=False)
        prep_small = prepare_clustering_data(df_small, scope="selected_teams", teams=["AAA", "BBB"])
        res_sp_small = run_clustering(prep_small, algorithm="spectral", n_clusters=2, n_neighbors=10)
        self.assertEqual(res_sp_small.effective_params["n_neighbors"], 4)
        self.assertTrue(any("n_neighbors" in w for w in res_sp_small.warnings_list))

        spec_confs = compare_spectral_configs(prep_all, n_clusters=3)
        self.assertGreaterEqual(len(spec_confs["rows"]), 4)

    def test_leaders_ties_bk_matrix_and_advanced_visualizations(self) -> None:
        prep = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL", "GSW"], features=self.features
        )
        res = run_clustering(prep, algorithm="kmeans", n_clusters=3)
        profiles = profile_clusters(prep, res)
        leaders = compute_feature_leaders(prep, res)
        origin = compute_origin_proximity_summary(profiles)
        matrix = compute_team_cluster_matrix(prep, res)

        # Confirma precisão matemática exata de B_k = sqrt(sum(z^2))
        for prof in profiles:
            expected_bk = math.sqrt(sum((prepared_z := float(prep.X_scaled[res.labels == prof["cluster_id"], idx].mean())) ** 2 for idx in range(7)))
            self.assertAlmostEqual(prof["origin_distance_bk_exact"], expected_bk, places=9)
        self.assertEqual(sum(1 for p in profiles if p["is_closest_to_origin"]), 1)
        self.assertEqual(origin["closest"]["origin_distance_bk"], min(p["origin_distance_bk"] for p in profiles))

        # Somas da matriz Equipe x Cluster devem fechar exatamente em N_total
        self.assertEqual(sum(r["total"] for r in matrix["rows"]), len(prep.work_df))
        for trow in matrix["rows"]:
            self.assertEqual(sum(trow["counts"].values()), trow["total"])
            self.assertAlmostEqual(sum(trow["pcts"].values()), 100.0, delta=0.3)

        # Testa empate explícito de líderes com clusters idênticos em uma variável
        df_tie = _make_synthetic_df(n_a=6, n_b=6, include_outliers=False)
        df_tie["PTS"] = 100.0
        prep_tie = prepare_clustering_data(df_tie, scope="selected_teams", teams=["AAA", "BBB"])
        res_tie = run_clustering(prep_tie, algorithm="kmeans", n_clusters=2)
        tie_leaders = compute_feature_leaders(prep_tie, res_tie)
        pts_entry = next(r for r in tie_leaders["leaders"] if r["variable"] == "PTS")
        self.assertTrue(pts_entry["is_tie"])
        self.assertEqual(len(pts_entry["leader_clusters"]), 2)

        # Gráficos novos e corrigidos (PCA 2D, Radar sem raio negativo, Timeline cronológica, DB grid, Team dist)
        figs = [
            build_cluster_scatter_figure(prep, res, "PTS", "AST", scatter_mode="pca"),
            build_cluster_radar_figure(profiles, self.features),
            build_cluster_histogram_figure(prep, res, "PTS"),
            build_cluster_timeline_figure(self.df, prep, res, "PTS"),
            build_team_cluster_distribution_figure(matrix),
            build_dbscan_sensitivity_figure(explore_dbscan_grid(prep)),
            build_gmm_covariance_figure(compare_gmm_covariances(prep, n_clusters=3)),
        ]
        for idx, fig_json in enumerate(figs):
            fig_dict = json.loads(fig_json)
            self.assertTrue(fig_dict["layout"]["title"]["text"])
            if idx == 1:  # Radar: r deslocado sempre >= 0
                for trace in fig_dict["data"]:
                    self.assertTrue(all(float(v) >= 0.0 for v in trace["r"]))
            if idx == 2:  # Histograma: bins idênticos em todos os traces
                starts = {t["xbins"]["start"] for t in fig_dict["data"]}
                sizes = {t["xbins"]["size"] for t in fig_dict["data"]}
                self.assertEqual(len(starts), 1)
                self.assertEqual(len(sizes), 1)


if __name__ == "__main__":
    unittest.main()
