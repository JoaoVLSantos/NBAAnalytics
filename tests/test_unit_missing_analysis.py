"""
Testes unitários para o módulo `src.missing_analysis` e os 4 testes em `src.methods`.
"""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from src.methods._em import estimate_em_moments
from src.methods.fairclough_logistic import fairclough_logistic_test
from src.methods.jamshidian_jalal import jamshidian_jalal_test
from src.methods.listing_schlittgen import listing_schlittgen_test
from src.methods.little_test import littles_mcar_test
from src.missing_analysis import (
    MISSING_INFERENTIAL_CAVEATS,
    MISSING_MECHANISMS,
    MISSING_TESTS_GUIDE,
    evaluate_missing_tests,
    impute,
    missing_by_group,
    missing_summary,
)


class TestUnitMissingAnalysis(unittest.TestCase):
    """Valida contagens de missing, imputações e os 4 testes estatísticos."""

    def setUp(self) -> None:
        rng = np.random.default_rng(123)
        n = 150
        self.df = pd.DataFrame({
            "TEAM_ABBREVIATION": rng.choice(["BOS", "LAL", "GSW"], size=n),
            "PTS": rng.normal(112, 12, size=n),
            "REB": rng.normal(44, 6, size=n),
            "AST": rng.normal(26, 5, size=n),
            "STL": rng.normal(7.5, 2.5, size=n),
        })

    def test_missing_summary_and_by_group(self) -> None:
        df = self.df.copy()
        df.loc[0:9, "PTS"] = np.nan
        summary = missing_summary(df)

        self.assertEqual(summary.loc["PTS", "missing"], 10)
        self.assertGreater(summary.loc["PTS", "pct_missing"], 0.0)
        self.assertEqual(summary.loc["REB", "missing"], 0)

        by_group = missing_by_group(df, "TEAM_ABBREVIATION", ["PTS", "REB"])
        self.assertIn("PTS", by_group.columns)
        self.assertEqual(len(by_group), 3)

    def test_impute_strategies(self) -> None:
        df = pd.DataFrame({"PTS": [100.0, 110.0, 120.0, np.nan]})

        imp_median = impute(df, ["PTS"], strategy="median")
        self.assertEqual(imp_median["PTS"].isna().sum(), 0)
        self.assertEqual(imp_median.loc[3, "PTS"], 110.0)

        imp_mean = impute(df, ["PTS"], strategy="mean")
        self.assertEqual(imp_mean.loc[3, "PTS"], 110.0)

        imp_zero = impute(df, ["PTS"], strategy="zero")
        self.assertEqual(imp_zero.loc[3, "PTS"], 0.0)

        with self.assertRaises(ValueError):
            impute(df, ["PTS"], strategy="invalid")

    def test_four_missing_tests_complete_and_simulated(self) -> None:
        cols = ["PTS", "REB", "AST", "STL"]

        # 1. Base completa (0 missing) -> NUNCA fabricar p = 1.0 ou stat = 0.0
        res_real = evaluate_missing_tests(self.df, cols, target_col="PTS", sim_mode="real")
        self.assertFalse(res_real["sim_meta"]["is_simulation"])
        for key in ("little", "jamshidian", "listing_schlittgen", "fairclough"):
            self.assertFalse(res_real[key]["applicable"])
            self.assertEqual(res_real[key]["status"], "not_applicable")
            self.assertIsNone(res_real[key]["p_value"])
            self.assertIsNone(res_real[key]["statistic"])
            self.assertIn("não aplicável", res_real[key]["decision"].lower())

        # 2. Cenário MCAR simulado (serializável e reprodutível)
        res_mcar_1 = evaluate_missing_tests(self.df, cols, target_col="PTS", sim_mode="mcar", seed=42)
        res_mcar_2 = evaluate_missing_tests(self.df, cols, target_col="PTS", sim_mode="mcar", seed=42)
        self.assertTrue(res_mcar_1["sim_meta"]["is_simulation"])
        self.assertEqual(res_mcar_1["sim_meta"]["seed"], 42)
        for key in ("little", "jamshidian", "listing_schlittgen", "fairclough"):
            self.assertTrue(res_mcar_1[key]["applicable"])
            self.assertIsNotNone(res_mcar_1[key]["p_value"])
            self.assertGreaterEqual(res_mcar_1[key]["p_value"], 0.0)
            self.assertLessEqual(res_mcar_1[key]["p_value"], 1.0)
            self.assertEqual(res_mcar_1[key]["p_value"], res_mcar_2[key]["p_value"])
            self.assertEqual(res_mcar_1[key]["statistic"], res_mcar_2[key]["statistic"])
        # JSON estrito sem NaN ou Infinity
        json.dumps(
            {k: v for k, v in res_mcar_1.items() if k != "work_df"},
            allow_nan=False,
        )

        # 3. Cenário MAR simulado (ausência fortemente dependente de REB + AST)
        res_mar = evaluate_missing_tests(self.df, cols, target_col="PTS", sim_mode="mar", seed=42)
        self.assertTrue(res_mar["listing_schlittgen"]["applicable"])
        self.assertGreater(len(res_mar["listing_schlittgen"]["details"]), 0)
        self.assertLess(res_mar["listing_schlittgen"]["p_value"], 0.05)
        self.assertLess(res_mar["fairclough"]["p_value"], 0.05)

    def test_edge_cases_and_statistical_guards(self) -> None:
        cols = ["PTS", "REB", "AST", "STL"]

        # Coluna inteiramente ausente
        df_all_nan = self.df.copy()
        df_all_nan["PTS"] = np.nan
        r_ls = listing_schlittgen_test(df_all_nan, "PTS", ["REB", "AST"])
        self.assertFalse(r_ls["applicable"])
        r_fc = fairclough_logistic_test(df_all_nan, "PTS", ["REB", "AST"])
        self.assertFalse(r_fc["applicable"])

        # Poucos padrões válidos para Jamshidian-Jalal
        df_few = self.df.copy()
        df_few.loc[0:1, "PTS"] = np.nan
        r_jj = jamshidian_jalal_test(df_few, cols, min_group_size=6)
        self.assertFalse(r_jj["applicable"])

        # Colinearidade perfeita em preditores auxiliares de Fairclough
        df_col = self.df.copy()
        df_col["AST_COPY"] = df_col["AST"] * 2.0 + 1.0
        df_col["CONST"] = 5.0
        mask = df_col["REB"] > df_col["REB"].median()
        df_col.loc[mask, "PTS"] = np.nan
        r_col = fairclough_logistic_test(df_col, "PTS", ["REB", "AST", "AST_COPY", "CONST"])
        self.assertTrue(r_col["applicable"])
        self.assertGreater(len(r_col["warnings"]), 0)
        self.assertLessEqual(r_col["n_predictors"], 2)

        # Separação perfeita em Fairclough deve emitir aviso explícito sem explodir
        df_sep = self.df.copy()
        df_sep.loc[df_sep["REB"] > df_sep["REB"].quantile(0.75), "PTS"] = np.nan
        r_sep = fairclough_logistic_test(df_sep, "PTS", ["REB"])
        self.assertTrue(r_sep["applicable"])
        self.assertIsNotNone(r_sep["statistic"])

        # Limite de iterações do EM reportado explicitamente
        df_em = self.df[cols].copy()
        df_em.loc[0:15, "PTS"] = np.nan
        df_em.loc[10:25, "REB"] = np.nan
        em_1 = estimate_em_moments(df_em, cols, tol=1e-12, max_iter=1)
        self.assertTrue(em_1.applicable)
        self.assertEqual(em_1.n_iter, 1)
        em_full = estimate_em_moments(df_em, cols, tol=1e-6, max_iter=200)
        self.assertTrue(em_full.converged)

    def test_mcar_multiseed_calibration(self) -> None:
        cols = ["PTS", "REB", "AST", "STL"]
        non_reject_little = 0
        non_reject_fc = 0
        for seed in (11, 22, 33, 44, 55):
            rng = np.random.default_rng(seed)
            mvn = pd.DataFrame(rng.normal(size=(400, 4)), columns=cols)
            for c in cols:
                mvn.loc[rng.random(len(mvn)) < 0.08, c] = np.nan
            if littles_mcar_test(mvn, cols)["p_value"] >= 0.05:
                non_reject_little += 1
            if fairclough_logistic_test(mvn, "PTS", ["REB", "AST", "STL"])["p_value"] >= 0.05:
                non_reject_fc += 1
        self.assertGreaterEqual(non_reject_little, 3)
        self.assertGreaterEqual(non_reject_fc, 3)

    def test_mechanisms_and_guides_metadata(self) -> None:
        self.assertEqual(len(MISSING_MECHANISMS), 3)
        self.assertEqual([m["code"] for m in MISSING_MECHANISMS], ["MCAR", "MAR", "MNAR"])
        self.assertEqual(len(MISSING_TESTS_GUIDE), 4)
        self.assertGreaterEqual(len(MISSING_INFERENTIAL_CAVEATS), 3)


if __name__ == "__main__":
    unittest.main()
