"""
Testes unitários da Etapa 6 (`COR-P2-INT-001`):
    * Diagnósticos por observação (Silhouette negativo, próximo de zero e indisponível)
    * Perguntas norteadoras literais, dinamismo por recorte/algoritmo/hiperparâmetros
    * Similaridade D_TV(P, Q), correlações Pearson/Spearman, ARI e entropia GMM H_i
    * Conclusões estruturadas, limitações, linguagem causal/eficiência e integração Projeto 1
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import tests  # noqa: F401
from src.clustering import (
    PROJECT2_GENERAL_LIMITATIONS,
    VERBATIM_QUESTIONS,
    build_comparison_conclusion,
    compare_algorithms,
    compute_algorithms_ari_matrix,
    compute_gmm_uncertainty,
    compute_pts_ast_and_reb_pts_analysis,
    compute_silhouette_diagnostics,
    compute_team_cluster_matrix,
    compute_team_distribution_similarity,
    integrate_project1_context,
    parse_clustering_params,
    build_clustering_view_context,
    prepare_clustering_data,
    profile_clusters,
    run_clustering,
    summarize_noise_observations,
)
from src.data_store import get_clean_df, get_target_variables, get_teams


class TestUnitClusteringInterpretation(unittest.TestCase):
    """Valida interpretações científicas, restrições de inferência e medidas complementares."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = get_clean_df()
        cls.features = get_target_variables()
        cls.all_teams = get_teams()

    def test_verbatim_questions_dynamic_and_forbidden_inferences_absent(self) -> None:
        req_km = parse_clustering_params(
            {"teams": "BOS,LAL,GSW", "k": "3", "algorithm": "kmeans"},
            all_teams=self.all_teams,
            features=self.features,
        )
        ctx_km = build_clustering_view_context(self.df, features=self.features, req_params=req_km, part_id="parte1")

        qas = ctx_km["questions_answers"]
        self.assertEqual(len(qas), 6)
        for idx, expected_q in enumerate(VERBATIM_QUESTIONS):
            self.assertEqual(qas[idx]["raw_question"], expected_q)
            self.assertTrue(qas[idx]["direct_answer"])
            self.assertTrue(qas[idx]["evidence"])
            self.assertTrue(qas[idx]["limitations"])
            self.assertIn("KMEANS", qas[idx]["config_id"])
            combined = (qas[idx]["direct_answer"] + " " + qas[idx]["context"]).lower()
            self.assertNotIn("melhor algoritmo universal", combined)
            self.assertNotIn("intensidade defensiva", combined)

        # Mudança de algoritmo e cobertura degenerada atualiza respostas dinamicamente
        req_db_deg = parse_clustering_params(
            {"algorithm": "dbscan", "eps": "0.3", "min_samples": "5", "scope": "all_teams"},
            all_teams=self.all_teams,
            features=self.features,
            default_scope="all_teams",
        )
        req_db_deg = req_db_deg.__class__(
            **{**req_db_deg.__dict__, "scope": "all_teams", "selected_teams": self.all_teams}
        )
        ctx_db = build_clustering_view_context(
            self.df, features=self.features, req_params=req_db_deg, include_k_comparison=False, part_id="parte3"
        )
        self.assertFalse(ctx_db["structured_conclusion"]["is_valid"])
        self.assertEqual(ctx_db["questions_answers"][5]["status"], "degenerate")
        self.assertIsNotNone(ctx_db["noise_summary"])
        self.assertEqual(ctx_db["noise_summary"]["count"], 30)

    def test_silhouette_sample_diagnostics_and_cluster_extremes(self) -> None:
        prep = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL", "GSW"], features=self.features
        )
        res = run_clustering(prep, algorithm="kmeans", n_clusters=3)
        diag = compute_silhouette_diagnostics(prep, res)
        self.assertTrue(diag["available"])
        self.assertEqual(diag["eval_universe"], "all")
        self.assertEqual(len(diag["per_cluster"]), 3)
        self.assertGreater(diag["negative_count"], 0)
        self.assertIsNotNone(diag["highest_overlap_cluster"])

        # DBSCAN com 1 grupo apenas -> indisponível sem erro
        res_single = run_clustering(prep, algorithm="dbscan", eps=4.5, min_samples=2)
        diag_single = compute_silhouette_diagnostics(prep, res_single)
        self.assertFalse(diag_single["available"])

        # Silhouette próximo de zero em sobreposição sintética
        rng = np.random.default_rng(7)
        noise_df = pd.DataFrame(rng.normal(100, 10, size=(30, 7)), columns=self.features)
        noise_df["TEAM_ABBREVIATION"] = ["AAA"] * 15 + ["BBB"] * 15
        prep_ov = prepare_clustering_data(noise_df, scope="selected_teams", teams=["AAA", "BBB"], features=self.features)
        res_ov = run_clustering(prep_ov, algorithm="kmeans", n_clusters=2)
        self.assertLess(abs(res_ov.silhouette or 0.0), 0.35)

    def test_dtv_similarity_pearson_spearman_constant_and_ari_invariance(self) -> None:
        prep = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL", "GSW"], features=self.features
        )
        res = run_clustering(prep, algorithm="kmeans", n_clusters=3)
        matrix = compute_team_cluster_matrix(prep, res)
        sim = compute_team_distribution_similarity(matrix)
        self.assertTrue(sim["available"])
        self.assertEqual(len(sim["pairs"]), 3)  # C(3,2) = 3 pares
        for p in sim["pairs"]:
            self.assertGreaterEqual(p["d_tv"], 0.0)
            self.assertLessEqual(p["d_tv"], 1.0)

        # Autodistância D_TV(P, P) == 0
        same_matrix = {**matrix, "rows": [matrix["rows"][0], {**matrix["rows"][0], "team": "COPY"}]}
        self.assertEqual(compute_team_distribution_similarity(same_matrix)["pairs"][0]["d_tv"], 0.0)

        # Variável constante -> correlação guarda como None sem crash
        const_df = pd.DataFrame({
            "PTS": [100.0] * 10,
            "AST": list(range(10, 20)),
            "REB": list(range(30, 40)),
            "STL": [5.0] * 10,
            "BLK": [4.0] * 10,
            "PF": [20.0] * 10,
            "FG3M": [10.0] * 10,
            "TEAM_ABBREVIATION": ["AAA"] * 10,
        })
        prep_const = prepare_clustering_data(const_df, scope="selected_teams", teams=["AAA"], features=self.features)
        res_const = run_clustering(prep_const, algorithm="kmeans", n_clusters=2)
        corr_const = compute_pts_ast_and_reb_pts_analysis(const_df, prep_const, res_const)
        self.assertIsNone(corr_const["pearson_scope"])
        self.assertIsNone(corr_const["spearman_scope"])

        # Matriz ARI simétrica com diagonal unitária e concordância em subconjunto comum
        prep_all = prepare_clustering_data(self.df, scope="all_teams", features=self.features)
        ari = compute_algorithms_ari_matrix(prep_all, n_clusters=3, eps=1.8, min_samples=3)
        for idx, row in enumerate(ari["rows"]):
            self.assertAlmostEqual(row["cells"][idx]["ari"], 1.0, places=4)
        self.assertTrue(ari["has_noise"])
        self.assertIn("subconjunto agrupado comum", ari["common_ari_note"])

    def test_gmm_entropy_project1_integration_and_metric_divergence_conclusion(self) -> None:
        prep_all = prepare_clustering_data(self.df, scope="all_teams", features=self.features)
        res_gmm = run_clustering(prep_all, algorithm="gmm", n_clusters=3, covariance_type="spherical")
        unc = compute_gmm_uncertainty(prep_all, res_gmm)
        self.assertIsNotNone(unc)
        self.assertGreaterEqual(unc["mean_norm_entropy"], 0.0)
        self.assertLessEqual(unc["mean_norm_entropy"], 1.0)
        self.assertAlmostEqual(sum(unc["component_mean_probs"]), 1.0, places=2)

        # Integração Projeto 1 preserva exatamente as 7 variáveis no clustering (sem CV na matriz X)
        self.assertEqual(prep_all.X_scaled.shape, (30, 7))
        p1_ctx = integrate_project1_context(self.df, prep_all, res_gmm)
        self.assertGreaterEqual(len(p1_ctx["cv_summary_rows"]), 1)

        # Divergência explícita em N=30 (Hierárquico em Sil vs K-Means em CH/DB) sem 'Melhor Global'
        prep_sel = prepare_clustering_data(
            self.df, scope="selected_teams", teams=["BOS", "LAL", "GSW"], features=self.features
        )
        comp_m = compare_algorithms(prep_sel, n_clusters=3)
        comp_t = compare_algorithms(prep_all, n_clusters=3, eps=1.8, min_samples=3)
        conc = build_comparison_conclusion(comp_m, comp_t)
        self.assertEqual(len(conc["synthesis_items"]), 10)
        self.assertEqual(len(conc["limitations"]), len(PROJECT2_GENERAL_LIMITATIONS))
        self.assertIn("divergem", conc["divergence_teams"].lower())
        self.assertNotIn("melhor global", conc["synthesis_items"][4]["text"].lower())


if __name__ == "__main__":
    unittest.main()
