"""
test_unit_fs_methods.py
=======================
Suíte unitária e científica dos três primeiros métodos obrigatórios de Feature Selection
(P3-E03): Correlação de Pearson, Correlação de Spearman e Significância Estatística (OLS
com intercepto, HC3 principal, Clássico, HAC Newey-West, BH e Holm).
"""

from __future__ import annotations

import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from src.data_schema import TEAM_COL
from src.data_store import get_clean_df, get_teams
from src.feature_selection import (
    P3_ALL_GAME_METRICS,
    P3_QUANTITATIVE_TARGETS,
    build_analysis_config,
    build_prepared_data,
    prepare_feature_selection_data,
    run_pearson_selection,
    run_significance_selection,
    run_spearman_selection,
)
from src.feature_selection._method_common import compute_bh_and_holm
from src.feature_selection._ols_engine import fit_ols_with_uncertainty
from src.feature_selection.contracts import AnalysisConfig, PreparedFeatureSelectionData, TemporalSplitPlan, FoldSplit
from src.feature_selection.leakage import get_scope_notice


def _make_direct_prepared(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    team: str = "SYN",
    target: str = "PTS",
    min_ols_df_res: int = 5,
) -> PreparedFeatureSelectionData:
    """Constrói PreparedFeatureSelectionData mínimo para testes matemáticos controlados."""
    n = len(X)
    gids = tuple(range(1000, 1000 + n))
    dates = [(date(2025, 11, 1) + timedelta(days=i)).isoformat() for i in range(n)]
    n_test = max(1, int(round(0.2 * n)))
    n_dev = max(1, n - n_test) if n > 1 else n
    dev_idx = tuple(range(0, n_dev))
    test_idx = tuple(range(n_dev, n)) if n > 1 else ()
    folds = ()
    if n_dev >= 15:
        folds = (
            FoldSplit(
                fold=1,
                train_indices=tuple(range(0, n_dev - 5)),
                val_indices=tuple(range(n_dev - 5, n_dev)),
                train_game_ids=gids[: n_dev - 5],
                val_game_ids=gids[n_dev - 5 : n_dev],
                train_date_range=(dates[0], dates[n_dev - 6]),
                val_date_range=(dates[n_dev - 5], dates[n_dev - 1]),
                n_train=n_dev - 5,
                n_val=5,
                viability=None,
            ),
        )
    cfg = AnalysisConfig(
        team=team, target=target, scope="temporal", temporal_transform="ma5",
        feature_pool="parsimonious", min_ols_df_res=min_ols_df_res,
    )
    stable_ids = pd.DataFrame({"GAME_ID": list(gids), "TEAM_ID": [1] * n, TEAM_COL: [team] * n})
    target_dates = pd.Series(dates, name="GAME_DATE")
    src_dates = pd.DataFrame({"GAME_ID": list(gids), "TARGET_GAME_DATE": dates})
    splits = TemporalSplitPlan(
        n_raw=n, n_dropped_structural=0, n_usable=n, rounding_rule="ROUND_HALF_UP",
        test_ratio=0.20, val_block_size=5, n_splits_requested=1, n_splits_effective=len(folds),
        dev_indices=dev_idx, test_indices=test_idx,
        dev_game_ids=tuple(gids[i] for i in dev_idx),
        test_game_ids=tuple(gids[i] for i in test_idx),
        dev_date_range=(dates[0], dates[dev_idx[-1]]),
        test_date_range=(dates[test_idx[0]], dates[test_idx[-1]]) if test_idx else None,
        folds=folds, available=bool(folds), unavailability_reason=None if folds else "Amostra sintética reduzida.",
    )
    return PreparedFeatureSelectionData(
        requested_config=cfg, effective_config=cfg, scope_notice=get_scope_notice("temporal"),
        X=X.reset_index(drop=True).astype(float), y=y.reset_index(drop=True).astype(float),
        stable_ids=stable_ids, target_dates=target_dates, feature_source_dates=src_dates,
        attribute_funnel=(), candidate_features=tuple(X.columns), eligible_features=tuple(X.columns),
        excluded_features=(), redundancy_flagged_features=(), evaluated_features=tuple(X.columns),
        splits=splits, warnings=(), available=True, unavailability_reason=None,
        dataset_signature="synthetic", game_ids_signature="synthetic",
    )


class TestPearsonAndSpearmanMethods(unittest.TestCase):
    """Testes matemáticos e de contorno para Pearson e Spearman."""

    def test_pearson_positive_negative_ties_topk_and_non_monotonic(self) -> None:
        rng = np.random.default_rng(10)
        n = 80
        x_pos = rng.normal(0.0, 1.0, size=n)
        x_neg = rng.normal(0.0, 1.0, size=n)
        # Empate exato de ranqueamento em T_A e T_B
        t_tie = rng.normal(0.0, 1.0, size=n)
        u_shape = rng.normal(0.0, 1.0, size=n)
        y = 4.0 * x_pos - 3.0 * x_neg + 1.5 * t_tie + rng.normal(0.0, 0.2, size=n)

        X = pd.DataFrame({
            "X_POS": x_pos,
            "X_NEG": x_neg,
            "T_B": t_tie,
            "T_A": t_tie.copy(),
            "U_QUAD": u_shape,
        })
        prep = _make_direct_prepared(X, pd.Series(y))
        res_p = run_pearson_selection(prep, data_split="dev")

        self.assertTrue(res_p.applicable)
        self.assertEqual(res_p.status, "ok")
        by_feat = {e.feature: e for e in res_p.full_ranking}
        # Confirma empates com posto médio e preservação de sinal
        self.assertAlmostEqual(by_feat["T_A"].rank, by_feat["T_B"].rank, places=9)
        self.assertLess(by_feat["X_NEG"].signed_value, -0.5)
        self.assertGreater(by_feat["X_POS"].signed_value, 0.5)

        # Relação simétrica quadrática exata no desenvolvimento (dev = 45 inteiros exatos -22..+22)
        sym_dev = np.arange(-22, 23, dtype=float)
        sym_all = np.concatenate([sym_dev, np.zeros(11)])
        X_u = pd.DataFrame({"U": sym_all, "Z": np.arange(len(sym_all), dtype=float)})
        y_u = pd.Series(X_u["U"].to_numpy() ** 2)
        prep_u = _make_direct_prepared(X_u, y_u)
        res_u = run_pearson_selection(prep_u)
        self.assertAlmostEqual(res_u.original_scores["U"], 0.0, places=9)

        # Top K fatiado sem alterar full_ranking nem preencher < 10 artificialmente
        full_before = res_p.full_ranking
        top3 = res_p.top_k(3)
        top10 = res_p.top_k(10)
        self.assertEqual(len(top3), 3)
        self.assertEqual(len(top10), len(X.columns))
        self.assertEqual(res_p.full_ranking, full_before)

    def test_spearman_monotonic_heavy_ties_and_non_monotonic(self) -> None:
        # 1. Monotônica fortemente não linear: exp(x) -> rho = 1.0 > |r|
        x = np.linspace(0.5, 6.0, 50)
        y_exp = np.exp(x)
        X_exp = pd.DataFrame({"EXP_X": x, "QUAD_CENTERED": np.linspace(-3.0, 3.0, 50)})
        prep_m = _make_direct_prepared(X_exp, pd.Series(y_exp))
        res_s = run_spearman_selection(prep_m)
        res_p = run_pearson_selection(prep_m)
        self.assertAlmostEqual(res_s.original_scores["EXP_X"], 1.0, places=10)
        self.assertGreater(abs(res_s.original_scores["EXP_X"]), abs(res_p.original_scores["EXP_X"]))

        # Quadrática simétrica exatamente sobre dev (45 inteiros -22..+22) -> Spearman == 0.0 exato
        parab_all = np.concatenate([np.arange(-22, 23, dtype=float), np.zeros(11)])
        X_sym = pd.DataFrame({"PARAB": parab_all, "LIN": np.arange(len(parab_all), dtype=float)})
        prep_sym = _make_direct_prepared(X_sym, pd.Series(X_sym["PARAB"].to_numpy() ** 2))
        self.assertAlmostEqual(run_spearman_selection(prep_sym).original_scores["PARAB"], 0.0, places=9)

        # 2. Empates pesados (variável binária vs discreta): comprova correção exata para empates
        # (fórmula ingênua sem correção 1 - 6*sum(d^2)/(n*(n^2-1)) fabrica viés ~ +0,245 quando rho real == 0!)
        x_dev_bin = np.array([0.0] * 6 + [1.0] * 6)
        y_dev_bin = np.array([0.0, 1.0] * 6)
        x_tie = np.concatenate([x_dev_bin, np.array([0.0, 1.0, 0.0])])
        y_tie = np.concatenate([y_dev_bin, np.array([10.0, 20.0, 30.0])])
        prep_t = _make_direct_prepared(pd.DataFrame({"X_TIE": x_tie, "X_LIN": np.arange(len(x_tie), dtype=float)}), pd.Series(y_tie))
        res_t = run_spearman_selection(prep_t)
        by_f = {e.feature: e for e in res_t.full_ranking}

        expected_dev_rho = stats.pearsonr(stats.rankdata(x_dev_bin), stats.rankdata(y_dev_bin)).statistic
        naive_no_tie = 1.0 - (6.0 * np.sum((stats.rankdata(x_dev_bin) - stats.rankdata(y_dev_bin)) ** 2)) / (12 * (12**2 - 1))
        self.assertAlmostEqual(res_t.original_scores["X_TIE"], float(expected_dev_rho), places=10)
        self.assertAlmostEqual(float(expected_dev_rho), 0.0, places=10)
        self.assertGreater(abs(float(expected_dev_rho) - float(naive_no_tie)), 0.20)
        self.assertGreater(by_f["X_TIE"].extra["x_tied_obs"], 0)

    def test_constant_features_constant_target_and_insufficient_sample(self) -> None:
        n = 40
        X = pd.DataFrame({
            "CONST": np.full(n, 240.0),
            "VAR1": np.linspace(1.0, 10.0, n),
            "VAR2": np.sin(np.linspace(0.0, 3.0, n)),
        })
        y = pd.Series(2.0 * X["VAR1"] + np.cos(np.linspace(0.0, 4.0, n)))
        prep = _make_direct_prepared(X, y)

        for fn in (run_pearson_selection, run_spearman_selection, run_significance_selection):
            res = fn(prep)
            self.assertEqual(res.status, "partial")
            self.assertTrue(res.applicable)
            self.assertNotIn("CONST", res.evaluated_universe)
            self.assertTrue(any(r["feature"] == "CONST" for r in res.excluded_attributes))

        # Alvo constante
        prep_cy = _make_direct_prepared(X[["VAR1", "VAR2"]], pd.Series(np.full(n, 100.0)))
        for fn in (run_pearson_selection, run_spearman_selection, run_significance_selection):
            res = fn(prep_cy)
            self.assertEqual(res.status, "unavailable")
            self.assertFalse(res.applicable)

        # Amostra n < 3 para Pearson/Spearman/OLS
        X_tiny = pd.DataFrame({"V1": [1.0, 2.0, 3.0], "V2": [2.0, 1.0, 4.0]})
        prep_tiny = _make_direct_prepared(X_tiny, pd.Series([10.0, 20.0, 30.0]))
        # dev tem 2 linhas (3 - 1 de teste) -> n_dev = 2 < 3
        for fn in (run_pearson_selection, run_spearman_selection, run_significance_selection):
            res = fn(prep_tiny)
            self.assertEqual(res.status, "unavailable")
            self.assertFalse(res.applicable)


class TestOLSSignificanceHC3HACAndMultiplicity(unittest.TestCase):
    """Testes exatos de OLS, HC3, HAC, BH, Holm, posto deficiente e alavancagem."""

    def test_ols_closed_form_sklearn_equivalence_bh_holm_and_no_intercept_in_family(self) -> None:
        # 1. Prova exata de BH e Holm contra referências conhecidas
        bh, hm = compute_bh_and_holm([0.001, 0.015, 0.040, 0.200])
        np.testing.assert_allclose(bh, [0.004, 0.030, 0.160 / 3.0, 0.200], rtol=0, atol=1e-12)
        np.testing.assert_allclose(hm, [0.004, 0.045, 0.080, 0.200], rtol=0, atol=1e-12)

        # 2. OLS com solução conhecida e resíduos não degenerados
        rng = np.random.default_rng(99)
        n = 75
        x1 = rng.normal(10.0, 2.0, size=n)
        x2 = rng.normal(50.0, 8.0, size=n)
        x3 = rng.normal(0.0, 1.0, size=n)
        y = 5.0 + 3.0 * x1 - 1.5 * x2 + rng.normal(0.0, 1.2, size=n)
        X = pd.DataFrame({"X1": x1, "X2": x2, "X3": x3})
        prep = _make_direct_prepared(X, pd.Series(y))

        res_ols = run_significance_selection(prep, data_split="dev", alpha=0.05)
        self.assertTrue(res_ols.applicable)
        self.assertEqual(res_ols.status, "ok")

        X_dev, y_dev, _ = prep.get_exploratory_dev_data()
        lr = LinearRegression().fit(X_dev.to_numpy(), y_dev.to_numpy())
        for j, feat in enumerate(X_dev.columns):
            self.assertAlmostEqual(res_ols.original_scores[feat], float(lr.coef_[j]), places=10)
        self.assertAlmostEqual(
            res_ols.interpretation_evidence["intercept"]["beta_raw"],
            float(lr.intercept_),
            places=10,
        )

        # Valida beta_std_x == beta_raw * std(X) e ajuste BH apenas sobre família de preditoras (m=3)
        by_f = {e.feature: e for e in res_ols.full_ranking}
        for feat in X_dev.columns:
            self.assertAlmostEqual(
                by_f[feat].extra["beta_std_x"],
                res_ols.original_scores[feat] * float(np.std(X_dev[feat].to_numpy(), ddof=0)),
                places=10,
            )
        p_raw_order = [e.p_raw for e in res_ols.full_ranking]
        expected_bh = stats.false_discovery_control(p_raw_order, method="bh")
        np.testing.assert_allclose([e.p_adj for e in res_ols.full_ranking], expected_bh, atol=1e-12)
        self.assertTrue(res_ols.interpretation_evidence["intercept"]["excluded_from_hypothesis_family"])

    def test_hc3_under_heteroscedasticity_and_hac_under_serial_dependence(self) -> None:
        rng = np.random.default_rng(7)
        n = 90
        # Caso heterocedástico forte ligado a x1 extremo -> HC3 deve superar EP clássico substancialmente
        x1 = rng.normal(0.0, 1.0, size=n)
        x1[10] = 5.5
        x2 = rng.normal(0.0, 1.0, size=n)
        eps_het = (0.3 + 1.8 * (x1 ** 2)) * rng.normal(0.0, 1.0, size=n)
        y_het = 2.0 + 1.5 * x1 - 0.8 * x2 + eps_het
        res_het = run_significance_selection(_make_direct_prepared(pd.DataFrame({"X1": x1, "X2": x2}), pd.Series(y_het)))
        row_x1 = [r for r in res_het.interpretation_evidence["uncertainty_comparison"] if r["feature"] == "X1"][0]
        self.assertGreater(row_x1["se_hc3"], 1.4 * row_x1["se_classic"])

        # Caso autocorrelacionado AR(1) forte em X e nos resíduos -> HAC aumenta EP frente ao Clássico
        n_hac = 150
        u_e = rng.normal(0.0, 1.0, size=n_hac)
        u_x = rng.normal(0.0, 1.0, size=n_hac)
        e_ar = np.zeros(n_hac)
        x_ar = np.zeros(n_hac)
        for t in range(1, n_hac):
            e_ar[t] = 0.90 * e_ar[t - 1] + u_e[t]
            x_ar[t] = 0.90 * x_ar[t - 1] + u_x[t]
        y_ar = 1.0 + 2.0 * x_ar + e_ar
        res_ar = run_significance_selection(
            _make_direct_prepared(pd.DataFrame({"X_AR": x_ar, "X_WN": rng.normal(size=n_hac)}), pd.Series(y_ar)),
            hac_maxlags=6,
        )
        row_ar = [r for r in res_ar.interpretation_evidence["uncertainty_comparison"] if r["feature"] == "X_AR"][0]
        self.assertGreater(row_ar["se_hac"], 1.35 * row_ar["se_classic"])

        with self.assertRaises(ValueError):
            run_significance_selection(_make_direct_prepared(pd.DataFrame({"X_AR": x_ar, "X_WN": rng.normal(size=n)}), pd.Series(y_ar)), hac_maxlags=-1)

    def test_deficient_rank_extreme_leverage_perfect_fit_and_insufficient_df(self) -> None:
        rng = np.random.default_rng(11)
        n = 50
        x1 = rng.normal(size=n)
        # 1. Posto deficiente inesperado (X2 = 2*X1) -> OLS indisponível sem regularização oculta
        X_def = pd.DataFrame({"X1": x1, "X2": 2.0 * x1 + 3.0, "X3": rng.normal(size=n)})
        fit_def = fit_ols_with_uncertainty(
            X_def.to_numpy(), rng.normal(size=n), ["X1", "X2", "X3"],
            alpha=0.05, hac_lags=2, min_ols_df_res=5, condition_number=None,
        )
        self.assertIsNone(fit_def.cov_classic)
        self.assertIn("Singularidade", fit_def.warnings[0])

        # 2. df_res insuficiente (dev = 24, p = 20 -> df_res = 3 < min_ols_df_res=5)
        X_small = pd.DataFrame({f"F{i}": rng.normal(size=30) for i in range(20)})
        res_small = run_significance_selection(_make_direct_prepared(X_small, pd.Series(rng.normal(size=30)), min_ols_df_res=5))
        self.assertEqual(res_small.status, "unavailable")
        self.assertFalse(res_small.applicable)

        # 3. Alavancagem extrema h_max == 1.0 (dummy unitário) -> bloqueia HC3 sem 0/0 espúrio
        spike = np.zeros(n)
        spike[5] = 1.0
        X_lev = pd.DataFrame({"SPIKE": spike, "X1": x1})
        y_lev = pd.Series(1.0 + 2.0 * x1 + 4.0 * spike + rng.normal(0.0, 0.5, size=n))
        res_lev = run_significance_selection(_make_direct_prepared(X_lev, y_lev))
        self.assertFalse(res_lev.applicable)
        self.assertEqual(res_lev.status, "unavailable")
        self.assertTrue(res_lev.interpretation_evidence["regression_summary"]["extreme_unit_leverage"])
        self.assertIsNone(res_lev.interpretation_evidence["cov_hc3"])

        # 4. Ajuste perfeito (RSS = 0, R² = 1) -> p-valores e ICs inválidos (indisponível)
        X_perf = pd.DataFrame({"X1": x1, "X2": rng.normal(size=n)})
        y_perf = pd.Series(3.0 + 2.0 * X_perf["X1"] - 4.0 * X_perf["X2"])
        res_perf = run_significance_selection(_make_direct_prepared(X_perf, y_perf))
        self.assertEqual(res_perf.status, "unavailable")
        self.assertFalse(res_perf.applicable)
        self.assertIn("Ajuste perfeito", str(res_perf.unavailability_reason))


class TestLeakageImmutabilityAndRealNBA(unittest.TestCase):
    """Preservação do teste reservado, imutabilidade, folds e varredura 30 × 18."""

    def test_heldout_test_protection_fold_usage_and_immutability(self) -> None:
        df = get_clean_df().copy(deep=True)
        prep_base = build_prepared_data(df, team="GSW", target="AST", scope="temporal", temporal_transform="ma5")

        # Bloqueio estrito ao tentar passar data_split='test'
        for fn in (run_pearson_selection, run_spearman_selection, run_significance_selection):
            with self.assertRaises(ValueError):
                fn(prep_base, data_split="test")

        # Mutação exclusiva nos jogos do teste reservado NÃO altera dev nem folds
        test_gids = set(prep_base.splits.test_game_ids)
        df_mut = df.copy(deep=True)
        mask = (df_mut[TEAM_COL] == "GSW") & (df_mut["GAME_ID"].isin(test_gids))
        for col in P3_ALL_GAME_METRICS:
            df_mut.loc[mask, col] = 999.0 if col != "MIN" else 310.0
        prep_mut = build_prepared_data(df_mut, team="GSW", target="AST", scope="temporal", temporal_transform="ma5")

        for fn in (run_pearson_selection, run_spearman_selection, run_significance_selection):
            r_b = fn(prep_base, data_split="dev")
            r_m = fn(prep_mut, data_split="dev")
            self.assertEqual(r_b.evaluated_universe, r_m.evaluated_universe)
            self.assertEqual(dict(r_b.original_scores), dict(r_m.original_scores))
            self.assertEqual([e.to_dict() for e in r_b.full_ranking], [e.to_dict() for e in r_m.full_ranking])

            # Execução em folds individuais para futura estabilidade também é idêntica
            f1_b = fn(prep_base, data_split="fold", fold=1)
            f1_m = fn(prep_mut, data_split="fold", fold=1)
            self.assertEqual(dict(f1_b.original_scores), dict(f1_m.original_scores))

            # Imutabilidade do contrato de saída
            with self.assertRaises(TypeError):
                r_b.original_scores["X_NEW"] = 1.0  # type: ignore[index]

    def test_real_nba_bos_gsw_den_and_30x18_applicability_sweep(self) -> None:
        df = get_clean_df()
        by_team = {t: df[df[TEAM_COL] == t] for t in get_teams()}

        # BOS, GSW e DEN em múltiplos alvos, escopos e transformações
        for team, target, scope, tf in (
            ("BOS", "PTS", "temporal", "ma5"),
            ("GSW", "AST", "temporal", "ma3"),
            ("DEN", "REB", "temporal", "lag1"),
            ("DEN", "FG3M", "contemporaneo", "none"),
        ):
            p = prepare_feature_selection_data(
                by_team[team], build_analysis_config(team=team, target=target, scope=scope, temporal_transform=tf)
            )
            rp = run_pearson_selection(p)
            rs = run_spearman_selection(p)
            ro = run_significance_selection(p)
            self.assertTrue(rp.applicable)
            self.assertTrue(rs.applicable)
            self.assertTrue(ro.applicable)
            # Spearman compara Pearson sobre exatamente os mesmos atributos/observações válidas
            self.assertEqual(set(rp.evaluated_universe), set(rs.evaluated_universe))

        # Casos específicos no universo amplo (Pearson/Spearman preservam redundantes; OLS poda apenas identidades exatas/constantes)
        p_broad = prepare_feature_selection_data(
            by_team["BOS"], build_analysis_config(team="BOS", target="AST", scope="temporal", temporal_transform="ma5", feature_pool="broad")
        )
        rp_b = run_pearson_selection(p_broad)
        ro_b = run_significance_selection(p_broad)
        self.assertGreater(len(rp_b.evaluated_universe), len(ro_b.evaluated_universe))
        self.assertIn("REB_MA5", rp_b.evaluated_universe)
        self.assertNotIn("REB_MA5", ro_b.evaluated_universe)

        # Varredura integral 30 equipes × 18 alvos (Escopo B MA5 + Escopo A representativo + casos unit-leverage)
        for team in get_teams():
            tdf = by_team[team]
            for target in P3_QUANTITATIVE_TARGETS:
                p_b = prepare_feature_selection_data(
                    tdf, build_analysis_config(team=team, target=target, scope="temporal", temporal_transform="ma5")
                )
                self.assertTrue(run_pearson_selection(p_b).applicable)
                self.assertTrue(run_spearman_selection(p_b).applicable)
                self.assertTrue(run_significance_selection(p_b).applicable)

        # Escopo A em BOS dev detecta corretamente alavancagem unitária (h_max == 1.0 em jogo único OT) sem mascarar
        p_bos_a = prepare_feature_selection_data(
            by_team["BOS"], build_analysis_config(team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none")
        )
        ro_bos_a = run_significance_selection(p_bos_a)
        self.assertEqual(ro_bos_a.status, "unavailable")
        self.assertTrue(ro_bos_a.interpretation_evidence["regression_summary"]["extreme_unit_leverage"])
        self.assertTrue(run_pearson_selection(p_bos_a).applicable)
        self.assertTrue(run_spearman_selection(p_bos_a).applicable)


if __name__ == "__main__":
    unittest.main()
