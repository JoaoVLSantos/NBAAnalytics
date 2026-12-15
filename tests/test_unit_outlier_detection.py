"""
Testes unitários e de consistência para detecção de outliers (Etapa 3 / COR-P1-OUT-001).
Cobre métodos estatísticos, detectores de anomalias, casos degenerados e invariância.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data_prep import DATA_DICTIONARY
from src.data_store import get_cached_outlier_scope, get_clean_df, get_column_outlier_summary, get_target_variables
from src.outlier_detection import (
    CONCEPTUAL_DISTINCTIONS,
    OUTLIER_THEORY_GUIDE,
    analyze_dbscan,
    analyze_ecod,
    analyze_grubbs,
    analyze_iqr,
    analyze_knn,
    analyze_lof,
    analyze_modified_zscore,
    analyze_zscore,
    detect_outliers_dbscan,
    detect_outliers_ecod,
    detect_outliers_grubbs,
    detect_outliers_iqr,
    detect_outliers_knn,
    detect_outliers_lof,
    detect_outliers_modified_zscore,
    detect_outliers_pyod,
    detect_outliers_zscore,
    grubbs_test_summary,
    iqr_bounds,
    summarize_columns_inconsistencies_and_outliers,
)
from src.outlier_service import compute_concordance, run_outlier_detector, run_scope_analysis
from src.visualization.outlier_charts import build_multivariate_outlier_figure


class TestUnitOutlierDetection(unittest.TestCase):
    """Valida métodos estatísticos, anomalias e garantias de consistência."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        normal_pts = rng.normal(110, 5, size=98)
        pts = np.concatenate([normal_pts, [185.0, 40.0]])
        reb = np.concatenate([rng.normal(44, 3, size=98), [80.0, 15.0]])
        ast = np.concatenate([rng.normal(25, 3, size=98), [55.0, 5.0]])
        self.df = pd.DataFrame({
            "GAME_ID": np.arange(1000, 1100),
            "TEAM_ID": [10] * 50 + [20] * 50,
            "TEAM_ABBREVIATION": ["BOS"] * 50 + ["LAL"] * 50,
            "PTS": pts,
            "REB": reb,
            "AST": ast,
            "FG_PCT": [0.48] * 99 + [0.52],
        })

    def test_iqr_and_zscore_methods_and_degenerate_cases(self) -> None:
        # Fórmulas exatas (type 7: Q1=11.5, Q3=18.5, IQR=7.0 -> LI=1.0, LS=29.0) e pontos na cerca preservados
        known = pd.DataFrame({"X": [0.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 50.0]})
        res_iqr = analyze_iqr(known, "X", k=1.5)
        self.assertTrue(res_iqr["applicable"])
        self.assertEqual(res_iqr["details"]["lower_fence"], 1.0)
        self.assertEqual(res_iqr["details"]["upper_fence"], 29.0)
        self.assertEqual(res_iqr["details"]["n_low"], 1)
        self.assertEqual(res_iqr["details"]["n_high"], 1)
        # Pontos exatamente sobre LI (1.0) e LS (29.0) NÃO devem ser marcados
        on_fence = pd.DataFrame({"X": [1.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 29.0]})
        self.assertEqual(analyze_iqr(on_fence, "X", k=1.5)["n_outliers"], 0)

        # IQR == 0 em distribuição discreta muito concentrada (>= 75% em 0.0 -> Q1=Q3=0.0)
        zero_iqr_df = pd.DataFrame({"X": [0.0] * 9 + [2.0, 5.0]})
        r_ziqr = analyze_iqr(zero_iqr_df, "X", k=1.5)
        self.assertTrue(r_ziqr["details"]["iqr_zero"])
        self.assertEqual(r_ziqr["n_outliers"], 2)
        self.assertTrue(any("IQR = 0" in w for w in r_ziqr["warnings"]))

        # Série vazia e constante em Z-Score e MAD = 0 em Z-Score Modificado
        empty_df = pd.DataFrame({"X": [np.nan, np.nan]})
        self.assertFalse(analyze_iqr(empty_df, "X")["applicable"])
        const_df = pd.DataFrame({"X": [7.0] * 10})
        r_zc = analyze_zscore(const_df, "X")
        self.assertFalse(r_zc["applicable"])
        self.assertIsNone(r_zc["n_outliers"])

        mad_zero_df = pd.DataFrame({"X": [1.0, 1.0, 1.0, 1.0, 1.0, 20.0]})
        r_mz = analyze_modified_zscore(mad_zero_df, "X")
        self.assertFalse(r_mz["applicable"])
        self.assertIn("MAD = 0", r_mz["reason"])
        self.assertFalse(detect_outliers_modified_zscore(mad_zero_df["X"]).any())

        # Máscaras padrão na série principal
        s = self.df["PTS"]
        self.assertTrue(detect_outliers_iqr(s, k=1.5).iloc[98])
        self.assertGreaterEqual(detect_outliers_iqr(s, k=1.5).sum(), detect_outliers_iqr(s, k=3.0).sum())
        self.assertTrue(detect_outliers_zscore(s, threshold=3.0).iloc[98])
        self.assertTrue(detect_outliers_modified_zscore(s, threshold=3.5).iloc[98])

    def test_grubbs_method_and_guards(self) -> None:
        s = self.df["PTS"]
        summary = grubbs_test_summary(s, alpha=0.05)
        self.assertTrue(summary["applicable"])
        self.assertTrue(summary["is_outlier"])
        self.assertGreater(summary["g_stat"], summary["g_crit"])
        self.assertTrue(detect_outliers_grubbs(s, alpha=0.05).iloc[98])

        const_res = analyze_grubbs(pd.DataFrame({"X": [5.0] * 10}), "X")
        self.assertFalse(const_res["applicable"])
        self.assertIsNone(const_res["details"]["p_value"])
        tiny_res = analyze_grubbs(pd.DataFrame({"X": [1.0, 2.0]}), "X")
        self.assertFalse(tiny_res["applicable"])

    def test_ecod_knn_dbscan_lof_1d_and_multivariate(self) -> None:
        cols = ["PTS", "REB", "AST"]

        # 1D e Multivariado nos 4 detectores
        for m_fn, extra in ((analyze_ecod, {}), (analyze_knn, {}), (analyze_dbscan, {}), (analyze_lof, {})):
            r1 = m_fn(self.df, ["PTS"], **extra)
            rm = m_fn(self.df, cols, **extra)
            self.assertTrue(r1["applicable"])
            self.assertEqual(r1["dimensionality"], 1)
            self.assertTrue(rm["applicable"])
            self.assertEqual(rm["dimensionality"], 3)
            self.assertTrue(rm["mask"].iloc[98])
            self.assertTrue(rm["mask"].iloc[99])

        # K-NN exclui auto-índice em duplicatas e alerta ajuste explícito quando k >= n
        dup_df = pd.DataFrame({"X": [10.0] * 6 + [50.0]})
        r_dup = analyze_knn(dup_df, ["X"], n_neighbors=5, contamination=0.2)
        self.assertEqual(r_dup["scores"].iloc[0], 0.0)
        r_small_k = analyze_knn(dup_df, ["X"], n_neighbors=10, contamination=0.2)
        self.assertEqual(r_small_k["requested_params"]["n_neighbors"], 10)
        self.assertEqual(r_small_k["effective_params"]["n_neighbors"], 6)
        self.assertTrue(len(r_small_k["warnings"]) > 0)

        # Configurações inválidas e constantes
        self.assertFalse(analyze_knn(self.df, cols, n_neighbors=0)["applicable"])
        self.assertFalse(analyze_ecod(pd.DataFrame({"X": [3.0] * 10}), ["X"])["applicable"])
        self.assertFalse(analyze_dbscan(pd.DataFrame({"X": [1.0, 2.0, 3.0]}), ["X"], min_samples=8)["applicable"])
        self.assertFalse(analyze_lof(pd.DataFrame({"X": [1.0, 2.0, 3.0]}), ["X"])["applicable"])

        # Compatibilidade sem PyOD
        self.assertTrue(detect_outliers_pyod(self.df, cols, method="ecod").equals(detect_outliers_ecod(self.df, cols)))
        self.assertTrue(detect_outliers_pyod(self.df, cols, method="knn").equals(detect_outliers_knn(self.df, cols)))
        self.assertTrue(detect_outliers_pyod(self.df, cols, method="dbscan").equals(detect_outliers_dbscan(self.df, cols)))
        self.assertTrue(detect_outliers_pyod(self.df, cols, method="lof").equals(detect_outliers_lof(self.df, cols)))
        with self.assertRaises(ValueError):
            detect_outliers_pyod(self.df, cols, method="iforest")

        # Método univariado rejeitado explicitamente no escopo multivariado
        na_mv = run_outlier_detector(self.df, cols, "iqr", scope="multivariate")
        self.assertFalse(na_mv["applicable"])
        self.assertEqual(na_mv["status"], "not_applicable")

    def test_consistency_summary_vs_cards_jaccard_and_permutation_invariance(self) -> None:
        df = get_clean_df()
        tv = get_target_variables()
        col_summary = {r["column"]: r for r in get_column_outlier_summary()}

        # 1. Tabela geral 1D == escopo univariado (team='ALL') para as 7 variáveis e todos os 9 métodos
        key_map = {"iqr_mod": "iqr", "iqr_ext": "iqr_ext", "zscore": "zscore", "mod_zscore": "mod_zscore",
                   "grubbs": "grubbs", "ecod": "ecod", "knn": "knn", "dbscan": "dbscan", "lof": "lof"}
        for var in tv:
            uni = run_scope_analysis(df, scope="univariate", variable=var, target_vars=tv, active_method="iqr")
            for sum_k, method_k in key_map.items():
                self.assertEqual(col_summary[var][sum_k], uni["results_by_method"][method_k]["n_outliers"], f"{var}.{method_k}")

        # 2. Mudar variável visual em 7D NÃO altera a classificação multivariada nem cache
        mv_a = get_cached_outlier_scope("ALL", "multivariate", "__7D__", "ecod", 0.05, 5, 20, None, 8)
        mv_b = run_scope_analysis(df, scope="multivariate", variable="BLK", target_vars=tv, active_method="ecod")
        self.assertEqual(mv_a["n_outliers"], mv_b["n_outliers"])
        self.assertTrue(mv_a["active_result"]["mask"].equals(mv_b["active_result"]["mask"]))
        pca_fig = build_multivariate_outlier_figure(df, tv, mv_a["active_result"], vis_mode="pca")
        self.assertIsNotNone(pca_fig["explained_total"])

        # 3. Jaccard com conjuntos vazios tratados como None ('N/A (vazios)')
        empty_mask = pd.Series(False, index=self.df.index)
        conc_empty = compute_concordance(
            {"a": {"applicable": True, "mask": empty_mask}, "b": {"applicable": True, "mask": empty_mask}},
            self.df,
        )
        self.assertIsNone(conc_empty["matrix"][0]["cells"][0]["jaccard"])
        self.assertIn("N/A", conc_empty["matrix"][0]["cells"][0]["text"])

        # 4. Invariância à permutação de linhas por (GAME_ID, TEAM_ID) no subconjunto de PTS
        shuffled = df.sample(frac=1.0, random_state=7)
        s_orig = run_scope_analysis(df, scope="univariate", variable="PTS", target_vars=tv, active_method="ecod")
        s_perm = run_scope_analysis(shuffled, scope="univariate", variable="PTS", target_vars=tv, active_method="ecod")
        for m_k in ("iqr", "zscore", "mod_zscore", "grubbs", "ecod", "knn", "dbscan"):
            ids_o = set(zip(df.loc[s_orig["results_by_method"][m_k]["mask"], "GAME_ID"],
                            df.loc[s_orig["results_by_method"][m_k]["mask"], "TEAM_ID"]))
            ids_p = set(zip(shuffled.loc[s_perm["results_by_method"][m_k]["mask"], "GAME_ID"],
                            shuffled.loc[s_perm["results_by_method"][m_k]["mask"], "TEAM_ID"]))
            self.assertEqual(ids_o, ids_p, f"Permutation invariant check failed on {m_k}")

    def test_column_summary_inconsistencies_and_metadata(self) -> None:
        raw_df = self.df.copy()
        raw_df.loc[0, "FG_PCT"] = 480.0
        rows = summarize_columns_inconsistencies_and_outliers(raw_df, self.df, DATA_DICTIONARY)
        by_col = {r["column"]: r for r in rows}
        self.assertEqual(by_col["FG_PCT"]["inconsistent"], 1)
        self.assertFalse(by_col["TEAM_ABBREVIATION"]["is_quantitative"])
        self.assertTrue(by_col["PTS"]["is_quantitative"])
        self.assertEqual(len(OUTLIER_THEORY_GUIDE), 7)
        self.assertEqual(len(CONCEPTUAL_DISTINCTIONS), 4)

    def test_ecod_reference_consistency_and_domain_tolerance(self) -> None:
        import numpy as np
        from scipy import stats as sp_stats
        from src.data_schema import PCT_TOLERANCE

        self.assertEqual(PCT_TOLERANCE, 0.002)
        # Comparação independente do ECOD (rank_max/(n+1) vs ECDF rank/n de Li et al. 2022)
        real_df = get_clean_df()
        tv = get_target_variables()
        X = real_df[tv].to_numpy(dtype=float)
        n, d = X.shape
        u_l = np.zeros((n, d))
        u_r = np.zeros((n, d))
        u_s = np.zeros((n, d))
        for j in range(d):
            col = X[:, j]
            u_l[:, j] = -np.log(np.clip(sp_stats.rankdata(col, method="max") / n, 1e-12, 1.0))
            u_r[:, j] = -np.log(np.clip(sp_stats.rankdata(-col, method="max") / n, 1e-12, 1.0))
            u_s[:, j] = u_l[:, j] if sp_stats.skew(col) < 0 else u_r[:, j]
        ref_scores = np.maximum(u_l.sum(axis=1), np.maximum(u_r.sum(axis=1), u_s.sum(axis=1)))
        ref_mask = ref_scores > float(np.quantile(ref_scores, 0.95))

        ecod_res = run_scope_analysis(real_df, scope="multivariate", variable="PTS", target_vars=tv, active_method="ecod")
        app_mask = ecod_res["active_result"]["mask"].to_numpy(dtype=bool)
        jaccard = float((app_mask & ref_mask).sum() / (app_mask | ref_mask).sum())
        corr = float(sp_stats.spearmanr(ecod_res["active_result"]["scores"].to_numpy(), ref_scores).statistic)
        self.assertEqual(jaccard, 1.0)
        self.assertGreater(corr, 0.9999)
