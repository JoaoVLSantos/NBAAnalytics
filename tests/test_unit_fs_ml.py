"""
test_unit_fs_ml.py
==================
Suíte científica, unitária e de prevenção de Data Leakage da etapa P3-E05:
- Ajustes localizados da P3-E04 (tolerância VIF, infinito matemático vs. numérico, MI).
- Random Forest Feature Importance (MDI + Permutation Importance negativa/positiva).
- Regressão LASSO com Pipeline(StandardScaler, Lasso) sob GridSearchCV temporal.
- Extensões diagnósticas (#4, #5, #10, #11, #12) e isolamento temporal estrito.
"""

from __future__ import annotations

import json
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.data_schema import TEAM_COL
from src.data_store import get_clean_df
from src.feature_selection import (
    build_prepared_data,
    compute_vif_records,
    run_feature_diagnostics,
    run_lasso_selection,
    run_mutual_information_selection,
    run_random_forest_selection,
)
from src.feature_selection.contracts import (
    AnalysisConfig,
    FoldSplit,
    PreparedFeatureSelectionData,
    TemporalSplitPlan,
)
from src.feature_selection.leakage import get_scope_notice

GAME_ID_COL = "GAME_ID"
MATCHUP_COL = "MATCHUP"


def _strict_json(obj: object) -> str:
    """Serializa resultado em JSON estrito rejeitando NaN/Infinity."""

    def _conv(x: object) -> object:
        if hasattr(x, "to_dict") and callable(x.to_dict):
            return _conv(x.to_dict())
        if hasattr(x, "to_display_rows") and callable(x.to_display_rows):
            return {
                "method": getattr(x, "method", None),
                "status": getattr(x, "status", None),
                "applicable": getattr(x, "applicable", None),
                "effective_config": _conv(dict(getattr(x, "effective_config", {}))),
                "full_ranking": _conv(x.to_display_rows()),
                "original_scores": _conv(dict(getattr(x, "original_scores", {}))),
                "interpretation_evidence": _conv(dict(getattr(x, "interpretation_evidence", {}))),
                "unavailability_reason": getattr(x, "unavailability_reason", None),
            }
        if isinstance(x, dict) or type(x).__name__ == "mappingproxy":
            return {str(k): _conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_conv(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        return x

    return json.dumps(_conv(obj), allow_nan=False)


def _make_direct_prepared(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    team: str = "SYN",
    target: str = "PTS",
    scope: str = "temporal",
    temporal_transform: str = "ma5",
    val_block_size: int = 8,
) -> PreparedFeatureSelectionData:
    """Constrói PreparedFeatureSelectionData sintético com folds expansivos reais."""
    n = len(X)
    gids = tuple(range(3000, 3000 + n))
    dates = [(date(2025, 11, 1) + timedelta(days=i)).isoformat() for i in range(n)]
    n_test = max(1, int(round(0.2 * n)))
    n_dev = max(1, n - n_test) if n > 1 else n
    dev_idx = tuple(range(0, n_dev))
    test_idx = tuple(range(n_dev, n)) if n > 1 else ()
    folds: list[FoldSplit] = []
    b = min(val_block_size, max(2, n_dev // 6))
    if n_dev >= 20 and b >= 2:
        for k in range(3):
            v_end = n_dev - (2 - k) * b
            tr_end = v_end - b
            if tr_end >= 8:
                folds.append(
                    FoldSplit(
                        fold=k + 1,
                        train_indices=tuple(range(0, tr_end)),
                        val_indices=tuple(range(tr_end, v_end)),
                        train_game_ids=gids[:tr_end],
                        val_game_ids=gids[tr_end:v_end],
                        train_date_range=(dates[0], dates[tr_end - 1]),
                        val_date_range=(dates[tr_end], dates[v_end - 1]),
                        n_train=tr_end,
                        n_val=b,
                    )
                )
    cfg = AnalysisConfig(
        team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool="parsimonious", align_common_dates=False, test_ratio=0.20,
        n_expanding_splits=max(1, len(folds)), val_block_size=b, min_train_obs=8,
        min_ols_df_res=3, display_top_k=None, random_state=42,
    )
    split_plan = TemporalSplitPlan(
        n_raw=n, n_dropped_structural=0, n_usable=n, rounding_rule="ROUND_HALF_UP",
        test_ratio=0.20, val_block_size=b, n_splits_requested=max(1, len(folds)),
        n_splits_effective=len(folds), dev_indices=dev_idx, test_indices=test_idx,
        dev_game_ids=tuple(gids[i] for i in dev_idx), test_game_ids=tuple(gids[i] for i in test_idx),
        dev_date_range=(dates[0], dates[n_dev - 1]),
        test_date_range=(dates[n_dev], dates[-1]) if test_idx else None,
        folds=tuple(folds), available=True, unavailability_reason=None,
    )
    return PreparedFeatureSelectionData(
        requested_config=cfg, effective_config=cfg, scope_notice=get_scope_notice(scope),
        X=X.reset_index(drop=True), y=y.reset_index(drop=True),
        stable_ids=pd.DataFrame({GAME_ID_COL: list(gids), TEAM_COL: [team] * n, MATCHUP_COL: ["SYN vs. OPP"] * n}),
        target_dates=pd.Series(dates, name="GAME_DATE"), feature_source_dates=pd.DataFrame({"source_end": dates}),
        attribute_funnel=(), candidate_features=tuple(X.columns), eligible_features=tuple(X.columns),
        excluded_features=(), redundancy_flagged_features=(), evaluated_features=tuple(X.columns),
        splits=split_plan, warnings=(), available=True, unavailability_reason=None,
        dataset_signature="syn_e05_sig", game_ids_signature="syn_e05_gid",
    )


class TestE04LocalizedAdjustments(unittest.TestCase):
    """Ajustes pontuais da E04 solicitados na Seção 10 da P3-E05."""

    def test_vif_math_vs_numerical_infinite_and_tolerance_formula(self) -> None:
        rng = np.random.default_rng(7)
        x1 = rng.normal(size=80)
        x2 = rng.normal(size=80)
        eps_hidden = rng.normal(size=80)
        # Ruído externo não incluído em X: 1 - R² ≈ (5e-5)^2 ≈ 2.5e-9 ∈ (1e-12, 1e-8] => tratado numericamente como ∞
        x_num_inf = x1 + 5e-5 * eps_hidden
        recs, ok, _ = compute_vif_records(pd.DataFrame({"x1": x1, "x_num": x_num_inf, "x2": x2}))
        self.assertTrue(ok)
        by_f = {r["feature"]: r for r in recs}
        self.assertTrue(by_f["x_num"]["vif_is_infinite"])
        self.assertEqual(by_f["x_num"]["vif_infinity_nature"], "tratado_numericamente_como_infinito")
        self.assertAlmostEqual(by_f["x2"]["tolerance"], 1.0 - by_f["x2"]["r2_aux"], places=12)

        # Identidade exata REB = OREB + DREB => Tol <= 1e-12 => matematicamente infinito
        oreb = rng.integers(2, 16, size=80).astype(float)
        dreb = rng.integers(18, 40, size=80).astype(float)
        recs_id, _, _ = compute_vif_records(
            pd.DataFrame({"OREB": oreb, "DREB": dreb, "REB": oreb + dreb}),
            temporal_source_map={"OREB": "OREB", "DREB": "DREB", "REB": "REB"},
        )
        self.assertEqual(recs_id[0]["vif_infinity_nature"], "matematicamente_infinito")
        # Tolerância = 1 - R² coerente nas finitas
        self.assertAlmostEqual(recs_id[0]["tolerance"], 1.0 - recs_id[0]["r2_aux"], places=12)

    def test_mi_truncation_documented_and_no_plugin_score_on_continuous_targets(self) -> None:
        df = get_clean_df()
        # Alvo contínuo de aproveitamento FG_PCT no Escopo A (contém IS_HOME binária e contagens em X)
        prep = build_prepared_data(
            df, team="BOS", target="FG_PCT", scope="contemporaneo", temporal_transform="none", feature_pool="parsimonious"
        )
        mi_res = run_mutual_information_selection(prep, data_split="dev")
        self.assertTrue(mi_res.applicable)
        for entry in mi_res.full_ranking:
            self.assertIsNone(entry.extra["mi_plugin_discrete"])
        self.assertIn("truncamento", mi_res.interpretation_evidence["mi_zero_truncation_note"])

        # Escopo A PTS em RF e LASSO preserva aviso de reconstrução matemática contemporânea
        prep_pts = build_prepared_data(
            df, team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none", feature_pool="parsimonious"
        )
        rf_pts = run_random_forest_selection(prep_pts, data_split="dev", compute_permutation=False)
        la_pts = run_lasso_selection(prep_pts, data_split="dev")
        self.assertTrue(rf_pts.interpretation_evidence["contemporaneous_reconstruction"]["contemporaneous_reconstruction_risk"])
        self.assertTrue(la_pts.interpretation_evidence["contemporaneous_reconstruction"]["contemporaneous_reconstruction_risk"])


class TestRandomForestModule(unittest.TestCase):
    """Testes científicos e contratuais de Random Forest Feature Importance."""

    def test_linear_nonlinear_interaction_normalized_and_reproducible(self) -> None:
        rng = np.random.default_rng(42)
        n = 120
        x_a = rng.uniform(-2.0, 2.0, n)
        x_b = rng.uniform(-2.0, 2.0, n)
        x_nl = rng.uniform(-3.0, 3.0, n)
        noise1 = rng.normal(size=n)
        noise2 = rng.normal(size=n)
        const_col = np.ones(n) * 3.0
        y = 2.0 * x_nl**2 + 3.0 * (x_a * x_b) + 1.5 * x_a + rng.normal(0.0, 0.25, n)

        X = pd.DataFrame({
            "x_a": x_a, "x_b": x_b, "x_nl": x_nl,
            "noise1": noise1, "noise2": noise2, "const_col": const_col,
        })
        prep = _make_direct_prepared(X, pd.Series(y))

        rf1 = run_random_forest_selection(prep, data_split="dev", random_state=42)
        rf2 = run_random_forest_selection(prep, data_split="dev", random_state=42)
        self.assertTrue(rf1.applicable)
        self.assertEqual(dict(rf1.original_scores), dict(rf2.original_scores))
        self.assertNotIn("const_col", rf1.evaluated_universe)
        ev = rf1.interpretation_evidence
        self.assertTrue(ev["importance_sum_is_unit"])
        self.assertAlmostEqual(ev["importance_sum"], 1.0, places=8)
        top3_feats = {e.feature for e in rf1.top_k(3)}
        self.assertTrue({"x_nl", "x_a", "x_b"}.intersection(top3_feats))
        self.assertGreater(min(rf1.original_scores[f] for f in ("x_a", "x_b", "x_nl")), rf1.original_scores["noise1"])
        # Permutation Importance calculada sobre validação nos folds
        self.assertEqual(len(ev["fold_evaluations"]), 3)
        self.assertIn("rf_fit_ms", ev["timings_ms"])
        _strict_json(rf1)

    def test_degenerate_no_split_forest_negative_permutation_and_unavailable_guards(self) -> None:
        rng = np.random.default_rng(13)
        X_d = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40)})
        y_d = pd.Series(rng.normal(100.0, 5.0, size=40))
        prep = _make_direct_prepared(X_d, y_d)
        # min_samples_leaf=30 em dev(n=32) impede qualquer divisão (árvores degeneradas)
        rf_deg = run_random_forest_selection(prep, data_split="dev", min_samples_leaf=30, compute_permutation=False)
        self.assertTrue(rf_deg.applicable)
        self.assertTrue(rf_deg.interpretation_evidence["degenerate_no_splits"])
        self.assertTrue(all(v == 0.0 for v in rf_deg.original_scores.values()))

        # Permutation importance negativa preservada explicitamente (não zerada)
        h_feat = rng.normal(0.0, 2.0, 90)
        X_neg = pd.DataFrame({"good": rng.normal(size=90), "harmful": h_feat})
        y_neg = pd.Series(5.0 * X_neg["good"] + np.where(np.arange(90) < 48, 2.5 * h_feat, -2.5 * h_feat))
        prep_neg = _make_direct_prepared(X_neg, y_neg)
        rf_neg = run_random_forest_selection(prep_neg, data_split="dev", max_depth=4, min_samples_leaf=3, permutation_n_repeats=5)
        perm_good = next(e for e in rf_neg.full_ranking if e.feature == "good").extra["perm_importance_mean"]
        perm_harm = next(e for e in rf_neg.full_ranking if e.feature == "harmful").extra["perm_importance_mean"]
        self.assertGreater(float(perm_good), 0.0)
        self.assertLess(float(perm_harm), 0.0)  # negativa preservada sem clamping para 0.0

        # Amostra insuficiente e alvo constante -> unavailable
        prep_small = _make_direct_prepared(X_d.iloc[:4], y_d.iloc[:4])
        self.assertFalse(run_random_forest_selection(prep_small, data_split="dev").applicable)
        prep_const_y = _make_direct_prepared(X_d, pd.Series(np.full(40, 99.0)))
        self.assertFalse(run_random_forest_selection(prep_const_y, data_split="dev").applicable)


class TestLassoModule(unittest.TestCase):
    """Testes científicos, numéricos e contratuais de Regressão LASSO."""

    def test_scales_sparsity_negative_signs_and_correlated_predictors(self) -> None:
        rng = np.random.default_rng(42)
        n = 110
        x_huge = rng.normal(1000.0, 500.0, n)  # escala 10^3
        x_tiny = rng.normal(0.0, 0.005, n)     # escala 10^-3
        x_corr = x_huge + rng.normal(0.0, 5.0, n)
        x_irrel1 = rng.normal(size=n)
        x_irrel2 = rng.normal(size=n)
        z_huge = (x_huge - np.mean(x_huge)) / np.std(x_huge)
        z_tiny = (x_tiny - np.mean(x_tiny)) / np.std(x_tiny)
        # Relação real com sinais positivos e negativos em escalas díspares
        y = 5.0 * z_huge - 4.0 * z_tiny + rng.normal(0.0, 0.3, n)

        X = pd.DataFrame({
            "x_huge": x_huge, "x_tiny": x_tiny, "x_corr": x_corr,
            "x_irrel1": x_irrel1, "x_irrel2": x_irrel2,
        })
        prep = _make_direct_prepared(X, pd.Series(y))
        la = run_lasso_selection(prep, data_split="dev")
        self.assertTrue(la.applicable)
        ev = la.interpretation_evidence
        self.assertTrue(ev["converged_all"])
        # Padronização garantiu captura de x_tiny com sinal negativo mesmo com escala 10^-3
        by_f = {e.feature: e for e in la.full_ranking}
        self.assertEqual(by_f["x_tiny"].selection_status, "selected")
        self.assertLess(by_f["x_tiny"].signed_value, 0.0)
        # x_corr colinear não precisou ser podada como OLS
        self.assertIn("x_corr", la.evaluated_universe)
        self.assertIn("grid_search_ms", ev["timings_ms"])
        _strict_json(la)

    def test_all_zeroed_coefficients_not_padded_and_convergence_guard(self) -> None:
        rng = np.random.default_rng(99)
        n = 90
        X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
        y = pd.Series(rng.normal(50.0, 2.0, n))
        prep = _make_direct_prepared(X, y)

        # Alpha muito elevado zera todos os coeficientes; não completa Top 3/5/10 artificialmente
        la_zero = run_lasso_selection(prep, data_split="dev", alphas=[100.0, 200.0])
        self.assertTrue(la_zero.applicable)
        ev = la_zero.interpretation_evidence
        self.assertTrue(ev["all_coefficients_zeroed"])
        self.assertEqual(ev["n_selected"], 0)
        self.assertEqual(ev["n_zeroed"], 6)
        self.assertEqual(la_zero.top_k(3), ())
        self.assertEqual(la_zero.top_k(5), ())
        self.assertEqual(la_zero.top_k(10), ())
        self.assertEqual(len(la_zero.full_ranking), 6)
        self.assertTrue(all(e.selection_status == "zeroed_lasso" and e.score == 0.0 and not e.in_top_3 for e in la_zero.full_ranking))

        # Guarda explícita de não convergência (max_iter insuficiente em preditores quase colineares com sinais opostos)
        c1 = rng.normal(size=n)
        c2 = c1 + rng.normal(0.0, 1e-4, n)
        c3 = rng.normal(size=n)
        X_nc = pd.DataFrame({"c1": c1, "c2": c2, "c3": c3})
        y_nc = pd.Series(25.0 * c1 - 24.0 * c2 + 2.0 * c3 + rng.normal(0.0, 0.05, n))
        prep_nc = _make_direct_prepared(X_nc, y_nc)
        la_nc = run_lasso_selection(prep_nc, data_split="dev", alphas=[1e-6], max_iter=10, tol=1e-12)
        self.assertTrue(la_nc.applicable)
        self.assertFalse(la_nc.interpretation_evidence["converged_final"])
        self.assertEqual(la_nc.status, "partial")


class TestMlDataLeakageDiagnosticsAndRealNBA(unittest.TestCase):
    """Testes críticos de Data Leakage, extensões diagnósticas e cenários reais."""

    def test_heldout_and_post_fold_isolation_plus_no_global_scaler_and_topk_invariance(self) -> None:
        df = get_clean_df()
        prep = build_prepared_data(
            df, team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        with self.assertRaises(ValueError):
            run_random_forest_selection(prep, data_split="test")
        with self.assertRaises(ValueError):
            run_lasso_selection(prep, data_split="test")
        with self.assertRaises(ValueError):
            run_feature_diagnostics(prep, data_split="test", include_ml=True)

        # 1. Held-out test invariance para dev
        rf_base = run_random_forest_selection(prep, data_split="dev", permutation_n_repeats=3)
        la_base = run_lasso_selection(prep, data_split="dev")

        # Top-K invariance sem reajustar o modelo
        full_la_before = la_base.to_display_rows()
        _ = la_base.top_k(3)
        _ = la_base.top_k(5)
        self.assertEqual(la_base.to_display_rows(), full_la_before)

        # Mutar saídas não altera contrato interno
        rows_copy = list(rf_base.to_display_rows())
        rows_copy[0]["score"] = -999.0
        self.assertNotEqual(rf_base.full_ranking[0].score, -999.0)

        # Verifica que o scaler de cada fold do LASSO usou exatamente mean/std do treino daquele fold
        for f_eval in la_base.interpretation_evidence["fold_evaluations"]:
            X_tr_f, _, _, _, _, _ = prep.get_fold_training_data(f_eval["fold"])
            for c, fitted_m in f_eval["scaler_train_means"].items():
                self.assertAlmostEqual(fitted_m, float(np.mean(X_tr_f[c])), places=10)
                self.assertAlmostEqual(f_eval["scaler_train_scales"][c], float(np.std(X_tr_f[c], ddof=0)), places=10)

        # Mutação exclusiva no teste reservado não muda nada em dev
        df_test_mut = df.copy(deep=True)
        test_gids = set(prep.splits.test_game_ids)
        m_test = (df_test_mut[TEAM_COL] == "BOS") & (df_test_mut[GAME_ID_COL].isin(test_gids))
        df_test_mut.loc[m_test, "PTS"] = 999
        df_test_mut.loc[m_test, "FGA"] = 333
        prep_tmut = build_prepared_data(
            df_test_mut, team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        rf_tmut = run_random_forest_selection(prep_tmut, data_split="dev", permutation_n_repeats=3)
        la_tmut = run_lasso_selection(prep_tmut, data_split="dev")
        self.assertEqual(dict(rf_base.original_scores), dict(rf_tmut.original_scores))
        self.assertEqual(rf_base.interpretation_evidence["fold_evaluations"], rf_tmut.interpretation_evidence["fold_evaluations"])
        self.assertEqual(dict(la_base.original_scores), dict(la_tmut.original_scores))
        self.assertEqual(la_base.interpretation_evidence["alpha_selected"], la_tmut.interpretation_evidence["alpha_selected"])

        # 2. Mutação em dados posteriores ao Fold 1 não muda RF nem LASSO treinados no Fold 1
        rf_f1_base = run_random_forest_selection(prep, data_split="fold", fold=1)
        la_f1_base = run_lasso_selection(prep, data_split="fold", fold=1)
        fold1_max_gid = set(prep.splits.folds[0].train_game_ids)
        df_post_f1 = df.copy(deep=True)
        m_post_f1 = (df_post_f1[TEAM_COL] == "BOS") & (~df_post_f1[GAME_ID_COL].isin(fold1_max_gid))
        # Só alteramos alvos/estatísticas de jogos posteriores ao Fold 1 (mantendo estrutura útil)
        post_target_gids = set(prep.stable_ids[GAME_ID_COL].iloc[list(prep.splits.folds[0].val_indices) + list(prep.splits.test_indices)])
        m_later = (df_post_f1[TEAM_COL] == "BOS") & (df_post_f1[GAME_ID_COL].isin(post_target_gids))
        self.assertGreater(int(m_later.sum()), 0)
        df_post_f1.loc[m_later, "PTS"] = 888
        prep_later = build_prepared_data(
            df_post_f1, team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        rf_f1_mut = run_random_forest_selection(prep_later, data_split="fold", fold=1)
        la_f1_mut = run_lasso_selection(prep_later, data_split="fold", fold=1)
        self.assertEqual(dict(rf_f1_base.original_scores), dict(rf_f1_mut.original_scores))
        self.assertEqual(dict(la_f1_base.original_scores), dict(la_f1_mut.original_scores))
        self.assertEqual(la_f1_base.interpretation_evidence["alpha_selected"], la_f1_mut.interpretation_evidence["alpha_selected"])

    def test_ml_extended_diagnostics_and_real_nba_scenarios(self) -> None:
        df = get_clean_df()
        scenarios = [
            dict(team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"),
            dict(team="GSW", target="AST", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"),
            dict(team="DEN", target="REB", scope="temporal", temporal_transform="lag1", feature_pool="parsimonious"),
            dict(team="LAL", target="AST", scope="temporal", temporal_transform="ma5", feature_pool="broad"),
            dict(team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none", feature_pool="parsimonious"),
        ]
        for idx, kw in enumerate(scenarios):
            prep = build_prepared_data(df, **kw)
            rf_r = run_random_forest_selection(prep, data_split="dev", permutation_n_repeats=5)
            la_r = run_lasso_selection(prep, data_split="dev")
            self.assertTrue(rf_r.applicable)
            self.assertTrue(la_r.applicable)
            _strict_json(rf_r)
            _strict_json(la_r)
            diag = run_feature_diagnostics(prep, data_split="dev", rf_result=rf_r, lasso_result=la_r)
            self.assertEqual(len(diag.items), 12)
            self.assertEqual(diag.get(5).status, "disponivel")
            self.assertEqual(diag.get(10).status, "pendente_etapa_posterior")
            self.assertEqual(diag.get(11).status, "disponivel")
            self.assertFalse(diag.get(12).observed_result["selection_bias_eliminated"])
            _strict_json(diag)
            if idx == 0:
                self.assertTrue(diag.get(4).observed_result["ml_overfitting_summary"]["lasso"]["available"])
                self.assertIn("lasso", diag.get(10).observed_result["fold_rankings_snapshot"])


if __name__ == "__main__":
    unittest.main()
