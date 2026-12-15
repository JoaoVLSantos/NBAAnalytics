"""
Testes unitários e estruturais para a Etapa 4 (`COR-P1-DESC-001`):
medidas básicas, múltiplas modas, casos especiais, assimetria + KDE, CV, IQR,
comparação entre equipes com Z-Score, sensibilidade e validação de gráficos Plotly.
"""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.data_store import get_cached_descriptive_bundle, get_clean_df, get_target_variables
from src.methods.iqr_boxplot import analyze_iqr
from src.stats_comparative import (
    build_summary_matrices,
    compute_team_variable_grid,
    compute_univariate_outlier_integration,
    compute_zscore_reference_comparison,
)
from src.stats_metrics import (
    calculate_univariate_stats,
    describe_skewness_direction_and_intensity,
    interpret_cv,
    interpret_skewness,
)
from src.stats_synthesis import analyze_cv_validity, analyze_skewness_module, compute_kde_curve
from src.visualization.descriptive_charts import (
    build_complete_boxplot_figure,
    build_kde_histogram_figure,
    build_multi_var_profile_bar_figure,
    build_team_comparison_bar_figure,
)


class TestUnitStatsMetrics(unittest.TestCase):
    """Valida cálculos descritivos, casos especiais, quadros comparativos e figuras Plotly."""

    def test_calculate_univariate_stats_standard_and_multimodal_cases(self) -> None:
        s = pd.Series([10, 20, 20, 30, 40, np.nan])
        res = calculate_univariate_stats(s)
        self.assertTrue(res["applicable"])
        self.assertEqual(res["n"], 5)
        self.assertEqual(res["n_missing"], 1)
        self.assertEqual(res["mean"], 24.0)
        self.assertEqual(res["median"], 20.0)
        self.assertEqual(res["modes"], [20.0])
        self.assertEqual(res["mode_freq"], 2)
        self.assertEqual(res["n_modes"], 1)
        self.assertEqual(res["q1"], 20.0)
        self.assertEqual(res["q3"], 30.0)
        self.assertEqual(res["iqr"], 10.0)
        self.assertAlmostEqual(res["variance"], 130.0, places=2)
        self.assertAlmostEqual(res["std"], 11.40, places=2)
        self.assertAlmostEqual(res["skewness"], float(scipy_stats.skew([10, 20, 20, 30, 40], bias=False)), places=3)

        # Bimodal & Multimodal (ex.: PTS real trimodal na NBA)
        bimodal = calculate_univariate_stats(pd.Series([1, 2, 2, 3, 3, 4]))
        self.assertEqual(bimodal["modes"], [2.0, 3.0])
        self.assertEqual(bimodal["n_modes"], 2)
        self.assertIn("Bimodal", bimodal["mode_type"])

        df_real = get_clean_df()
        pts_res = calculate_univariate_stats(df_real["PTS"])
        self.assertEqual(pts_res["modes"], [110.0, 115.0, 116.0])
        self.assertEqual(pts_res["mode_freq"], 75)
        self.assertEqual(pts_res["n_modes"], 3)

        # Sem moda destacada (todos valores com mesma frequência, n_unq > 1) vs constante
        uniform = calculate_univariate_stats(pd.Series([10.0, 20.0, 30.0, 40.0]))
        self.assertFalse(uniform["mode_informative"])
        self.assertIsNone(uniform["mode"])
        self.assertEqual(uniform["modes"], [])
        self.assertIn("Sem moda destacada", uniform["mode_type"])

        const_pos = calculate_univariate_stats(pd.Series([5.0, 5.0, 5.0, 5.0]))
        self.assertTrue(const_pos["mode_informative"])
        self.assertEqual(const_pos["modes"], [5.0])
        self.assertEqual(const_pos["std"], 0.0)
        self.assertEqual(const_pos["cv_pct"], 0.0)
        self.assertEqual(const_pos["iqr"], 0.0)
        self.assertIsNone(const_pos["skewness"])

    def test_degenerate_cases_empty_single_two_and_zeros(self) -> None:
        empty = calculate_univariate_stats(pd.Series([np.nan, np.inf, "abc"]))
        self.assertFalse(empty["applicable"])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["mean"])
        self.assertIsNone(empty["iqr"])

        one = calculate_univariate_stats(pd.Series([42.0]))
        self.assertEqual(one["n"], 1)
        self.assertIsNone(one["variance"])
        self.assertIsNone(one["std"])
        self.assertIsNone(one["cv_pct"])
        self.assertIsNone(one["skewness"])

        two = calculate_univariate_stats(pd.Series([10.0, 20.0]))
        self.assertIsNotNone(two["std"])
        self.assertIsNone(two["skewness"])

        zero_mean = calculate_univariate_stats(pd.Series([-10.0, 0.0, 10.0]))
        self.assertIsNone(zero_mean["cv_pct"])
        self.assertIsNone(zero_mean["dr_iqr_median"])
        cv_info = analyze_cv_validity(zero_mean, "PTS", "teste")
        self.assertEqual(cv_info["status"], "Indefinido")

        neg_mean = calculate_univariate_stats(pd.Series([-20.0, -10.0, -5.0]))
        cv_neg = analyze_cv_validity(neg_mean, "PLUS_MINUS", "teste")
        self.assertIn("negativa", cv_neg["status"])

    def test_skewness_classification_and_kde_curve(self) -> None:
        self.assertEqual(interpret_skewness(0.49), "Aproximadamente simétrica")
        self.assertIn("Moderadamente", interpret_skewness(0.5))
        self.assertIn("Moderadamente", interpret_skewness(0.99))
        self.assertIn("Fortemente", interpret_skewness(1.0))
        self.assertIn("à esquerda", interpret_skewness(-1.2))
        det_small_pos = describe_skewness_direction_and_intensity(0.046)
        self.assertIn("Positiva", det_small_pos["direction"])
        self.assertIn("Desprezível", det_small_pos["intensity"])

        kde_ok = compute_kde_curve(pd.Series([0.0, 1.0, 1.0, 2.0, 3.0, 5.0, 8.0]))
        self.assertTrue(kde_ok["applicable"])
        self.assertGreater(len(kde_ok["x"]), 100)
        self.assertTrue(kde_ok["has_negative_extension"])

        kde_const = compute_kde_curve(pd.Series([4.0, 4.0, 4.0, 4.0]))
        self.assertFalse(kde_const["applicable"])
        kde_tiny = compute_kde_curve(pd.Series([1.0, 2.0]))
        self.assertFalse(kde_tiny["applicable"])

        st_skew = calculate_univariate_stats(pd.Series([1.0, 1.0, 2.0, 2.0, 3.0, 12.0, 25.0]))
        sk_mod = analyze_skewness_module(st_skew, "BLK", "teste", kde_ok)
        self.assertIn("G₁", sk_mod["visual_confrontation"])

        self.assertEqual(interpret_cv(None), "Indeterminada")
        self.assertEqual(interpret_cv(10.0), "Baixa dispersão")

    def test_iqr_consistency_sensitivity_zscore_and_unrounded_rankings(self) -> None:
        # 1. Consistência exata com analyze_iqr (Etapa 3) e sensibilidade sem alterar original
        df_syn = pd.DataFrame({
            "GAME_ID": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "TEAM_ID": [1] * 9,
            "GAME_DATE": pd.date_range("2025-11-01", periods=9),
            "TEAM_ABBREVIATION": ["BOS"] * 9,
            "MATCHUP": ["BOS vs LAL"] * 9,
            "PTS": [1.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 29.0, 90.0],
        })
        st = calculate_univariate_stats(df_syn["PTS"], iqr_k=1.5)
        iqr3 = analyze_iqr(df_syn, "PTS", k=1.5)
        self.assertEqual(st["q1"], iqr3["details"]["q1"])
        self.assertEqual(st["q3"], iqr3["details"]["q3"])
        self.assertEqual(st["iqr"], iqr3["details"]["iqr"])
        self.assertEqual(st["n_outliers"], iqr3["n_outliers"])

        bundle_out = compute_univariate_outlier_integration(df_syn, "PTS", st, iqr_k=1.5)
        self.assertEqual(len(bundle_out["records"]), 1)
        self.assertEqual(bundle_out["records"][0]["game_id"], 9)
        self.assertTrue(bundle_out["sensitivity"]["performed"])
        self.assertLess(bundle_out["sensitivity"]["std_clean"], bundle_out["sensitivity"]["std_orig"])

        # 2. Ranking por valores brutos (sem usar arredondamento): 10.004 vs 10.001
        df_rank = pd.DataFrame({
            "TEAM_ABBREVIATION": ["T1"] * 4 + ["T2"] * 4,
            "PTS": [90.0, 100.0, 100.0, 110.0, 88.0, 100.0, 100.0, 112.0],
            "CONST": [5.0] * 8,
        })
        grid = compute_team_variable_grid(df_rank, ["T1", "T2"], ["PTS", "CONST"])
        mats = build_summary_matrices(grid, ["T1", "T2"], ["PTS", "CONST"])
        cv_pts = next(r for r in mats["cv"] if r["var"] == "PTS")
        self.assertEqual(cv_pts["extremes"]["min_teams"], ["T1"])
        self.assertEqual(cv_pts["extremes"]["max_teams"], ["T2"])

        # 3. Padronização Z-score com população comum e guarda para variável constante
        zdata = compute_zscore_reference_comparison(df_rank, grid, ["T1", "T2"], ["PTS", "CONST"], ref_mode="league")
        self.assertIsNone(zdata["z_profiles"]["CONST"]["T1"])
        self.assertEqual(zdata["ref_params"]["PTS"]["mean"], 100.0)
        self.assertEqual(zdata["z_profiles"]["PTS"]["T1"], 0.0)

    def test_plotly_figures_structure_and_coordinates(self) -> None:
        df = get_clean_df()
        tv = get_target_variables()
        b = get_cached_descriptive_bundle("ALL", "PTS", "BOS,LAL,GSW", "mean", "league", True, 1.5)

        # 1. Boxplot completo (9 elementos + coordenadas consistentes com backend)
        box_fig = json.loads(b["charts"]["boxplot"])
        box_names = [tr.get("name", "") for tr in box_fig["data"]]
        self.assertTrue(any("Caixa" in n for n in box_names))
        self.assertTrue(any("Cerca Inferior" in n for n in box_names))
        self.assertTrue(any("Cerca Superior" in n for n in box_names))
        self.assertTrue(any("Média" in n for n in box_names))
        self.assertTrue(any("Mediana" in n for n in box_names))
        self.assertTrue(any("Moda" in n for n in box_names))
        self.assertTrue(any("Outliers Inferiores" in n for n in box_names))
        self.assertTrue(any("Outliers Superiores" in n for n in box_names))

        box_trace = next(tr for tr in box_fig["data"] if tr.get("type") == "box")
        self.assertEqual(box_trace["q1"][0], b["stats"]["raw"]["q1"])
        self.assertEqual(box_trace["q3"][0], b["stats"]["raw"]["q3"])
        self.assertEqual(box_trace["lowerfence"][0], b["stats"]["raw"]["lower_whisker"])
        self.assertEqual(box_trace["upperfence"][0], b["stats"]["raw"]["upper_whisker"])

        moda_trace = next(tr for tr in box_fig["data"] if "Moda" in tr.get("name", ""))
        self.assertEqual(moda_trace["x"], [110.0, 115.0, 116.0])

        # 2. Histograma + KDE
        kde_fig = json.loads(b["charts"]["kde_hist"])
        hist_tr = next(tr for tr in kde_fig["data"] if tr.get("type") == "histogram")
        self.assertEqual(hist_tr["histnorm"], "probability density")
        self.assertTrue(any("KDE" in tr.get("name", "") for tr in kde_fig["data"]))

        # 3. Barras comparativas (original vs Z-score)
        bar_fig = json.loads(b["charts"]["bar_profile"])
        self.assertEqual(bar_fig["layout"]["barmode"], "group")
        self.assertEqual(len(bar_fig["data"]), 3)
        self.assertEqual(bar_fig["data"][0]["x"], tv)
        self.assertIn("title", bar_fig["layout"])
        self.assertIn("yaxis", bar_fig["layout"])
        bar_single = json.loads(b["charts"]["bar_single"])
        self.assertEqual(bar_single["data"][0]["x"], ["BOS", "LAL", "GSW"])

        # Direct figure constructors return None gracefully on empty data
        empty_sub = df.iloc[0:0]
        empty_st = calculate_univariate_stats(empty_sub["PTS"])
        self.assertIsNone(build_complete_boxplot_figure(empty_sub, "PTS", empty_st, pd.Series(dtype=bool), scope_label="vazio"))
        self.assertIsNone(build_kde_histogram_figure(empty_sub["PTS"], "PTS", empty_st, {"applicable": False}, scope_label="vazio"))
        self.assertIsNone(build_team_comparison_bar_figure({}, {}, [], "PTS", "mean"))
        self.assertIsNone(build_multi_var_profile_bar_figure({}, {}, [], tv))

    def test_manual_textbook_reference_and_negative_mean_cv_guard(self) -> None:
        # Conjunto manual clássico [2, 4, 4, 4, 5, 5, 7, 9]: média=5, s²=32/7, Q1=4, Q3=5.5
        s_ref = pd.Series([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
        st = calculate_univariate_stats(s_ref)
        self.assertAlmostEqual(st["raw"]["mean"], 5.0, places=6)
        self.assertAlmostEqual(st["raw"]["variance"], 32.0 / 7.0, places=6)
        self.assertAlmostEqual(st["raw"]["std"], np.sqrt(32.0 / 7.0), places=6)
        self.assertAlmostEqual(st["raw"]["q1"], 4.0, places=6)
        self.assertAlmostEqual(st["raw"]["q3"], 5.5, places=6)
        self.assertAlmostEqual(st["raw"]["iqr"], 1.5, places=6)
        self.assertEqual(st["modes"], [4.0])

        # Média negativa (viola escala de razão estritamente positiva) não deve retornar CV negativo
        st_neg = calculate_univariate_stats(pd.Series([-10.0, -5.0, 0.0]))
        self.assertIsNone(st_neg["cv_pct"])
        self.assertTrue(any("Média negativa" in w for w in st_neg["warnings"]))


if __name__ == "__main__":
    unittest.main()
