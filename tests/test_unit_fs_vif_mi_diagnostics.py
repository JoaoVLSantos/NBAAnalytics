"""
test_unit_fs_vif_mi_diagnostics.py
===================================
Suíte unitária e científica dos módulos da etapa P3-E04:
1. Variance Inflation Factor (VIF) pré e pós-tratamento.
2. Mutual Information (MI) com sensibilidade a estimadores, sementes e vizinhos.
3. Redundância, reconstrução aproximada de PTS e sensibilidade a MIN em alavancagem unitária.
4. Infraestrutura dos 12 diagnósticos obrigatórios e ajustes localizados da P3-E03.
"""

from __future__ import annotations

import json
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.data_schema import TEAM_COL

GAME_ID_COL = "GAME_ID"
MATCHUP_COL = "MATCHUP"
from src.data_store import get_clean_df, get_teams
from src.feature_selection import (
    P3_QUANTITATIVE_TARGETS,
    VALID_DIAGNOSTIC_STATUSES,
    analyze_predictor_redundancy,
    build_prepared_data,
    compute_vif_records,
    run_feature_diagnostics,
    run_mutual_information_selection,
    run_pearson_selection,
    run_significance_selection,
    run_spearman_selection,
    run_vif_selection,
)
from src.feature_selection._method_common import format_p_value
from src.feature_selection.contracts import (
    AnalysisConfig,
    FoldSplit,
    PreparedFeatureSelectionData,
    TemporalSplitPlan,
)
from src.feature_selection.leakage import get_scope_notice


def _to_json_strict(obj: object) -> str:
    """Converte estruturas de resultado para JSON estrito (rejeita NaN/Infinity)."""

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
    min_ols_df_res: int = 5,
) -> PreparedFeatureSelectionData:
    """Constroi PreparedFeatureSelectionData sintetico para validacao controlada."""
    n = len(X)
    gids = tuple(range(2000, 2000 + n))
    dates = [(date(2025, 11, 1) + timedelta(days=i)).isoformat() for i in range(n)]
    n_test = max(1, int(round(0.2 * n)))
    n_dev = max(1, n - n_test) if n > 1 else n
    dev_idx = tuple(range(0, n_dev))
    test_idx = tuple(range(n_dev, n)) if n > 1 else ()
    folds: tuple[FoldSplit, ...] = ()
    if n_dev >= 15:
        folds = (
            FoldSplit(
                fold=1,
                train_indices=tuple(range(0, n_dev - 5)),
                val_indices=tuple(range(n_dev - 5, n_dev)),
                train_game_ids=gids[: n_dev - 5],
                val_game_ids=gids[n_dev - 5 : n_dev],
                train_date_range=(dates[0], dates[max(0, n_dev - 6)]),
                val_date_range=(dates[n_dev - 5], dates[n_dev - 1]),
                n_train=n_dev - 5,
                n_val=5,
            ),
        )
    cfg = AnalysisConfig(
        team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool="parsimonious", align_common_dates=False, test_ratio=0.20,
        n_expanding_splits=max(1, len(folds)), val_block_size=5, min_train_obs=5,
        min_ols_df_res=min_ols_df_res, display_top_k=None, random_state=42,
    )
    split_plan = TemporalSplitPlan(
        n_raw=n, n_dropped_structural=0, n_usable=n, rounding_rule="ROUND_HALF_UP",
        test_ratio=0.20, val_block_size=5, n_splits_requested=max(1, len(folds)),
        n_splits_effective=len(folds), dev_indices=dev_idx, test_indices=test_idx,
        dev_game_ids=tuple(gids[i] for i in dev_idx), test_game_ids=tuple(gids[i] for i in test_idx),
        dev_date_range=(dates[0], dates[n_dev - 1]),
        test_date_range=(dates[n_dev], dates[-1]) if test_idx else None,
        folds=folds, available=True, unavailability_reason=None,
    )
    return PreparedFeatureSelectionData(
        requested_config=cfg, effective_config=cfg, scope_notice=get_scope_notice(scope),
        X=X.reset_index(drop=True), y=y.reset_index(drop=True),
        stable_ids=pd.DataFrame({GAME_ID_COL: list(gids), TEAM_COL: [team] * n, MATCHUP_COL: ["SYN vs. OPP"] * n}),
        target_dates=pd.Series(dates, name="GAME_DATE"), feature_source_dates=pd.DataFrame({"source_end": dates}),
        attribute_funnel=(), candidate_features=tuple(X.columns), eligible_features=tuple(X.columns),
        excluded_features=(), redundancy_flagged_features=(), evaluated_features=tuple(X.columns),
        splits=split_plan, warnings=(), available=True, unavailability_reason=None,
        dataset_signature="syn_e04_sig", game_ids_signature="syn_e04_gid",
    )


class TestVifModule(unittest.TestCase):
    """Testes matematicos e contratuais de Variance Inflation Factor."""

    def test_orthogonal_predictors_have_vif_equal_one(self) -> None:
        X = pd.DataFrame({
            "o1": np.tile([1.0, -1.0, 1.0, -1.0], 16),
            "o2": np.tile([1.0, 1.0, -1.0, -1.0], 16),
            "o3": np.repeat([1.0, -1.0], 32),
        })
        records, ok, err = compute_vif_records(X)
        self.assertTrue(ok)
        self.assertIsNone(err)
        for rec in records:
            self.assertFalse(rec["vif_is_infinite"])
            self.assertAlmostEqual(float(rec["vif"]), 1.0, places=10)
            self.assertEqual(rec["status"], "baixo")

    def test_exact_identity_vs_numerical_singularity_vs_high_collinearity(self) -> None:
        rng = np.random.default_rng(42)
        n = 90
        z1 = rng.normal(0.0, 1.0, n)
        z2 = rng.normal(0.0, 1.0, n)
        # Colinearidade severa porém finita: R² ≈ 0.9999, VIF ≈ 10.000 (1 - R² > 1e-8)
        z3_near = z1 + 0.5 * z2 + rng.normal(0.0, 0.01, n)
        rec_high, ok_high, _ = compute_vif_records(pd.DataFrame({"z1": z1, "z2": z2, "z3_near": z3_near}))
        self.assertTrue(ok_high)
        by_name_high = {r["feature"]: r for r in rec_high}
        for col in ("z1", "z2", "z3_near"):
            self.assertFalse(by_name_high[col]["vif_is_infinite"])
            self.assertGreater(float(by_name_high[col]["vif"]), 100.0)
            self.assertEqual(by_name_high[col]["status"], "multicolinearidade_elevada")

        # Identidade matemática exata conhecida: REB = OREB + DREB
        oreb = rng.integers(3, 18, size=n).astype(float)
        dreb = rng.integers(20, 40, size=n).astype(float)
        rec_id, ok_id, _ = compute_vif_records(
            pd.DataFrame({"OREB": oreb, "DREB": dreb, "REB": oreb + dreb, "AST": rng.normal(24.0, 4.0, n)}),
            temporal_source_map={"OREB": "OREB", "DREB": "DREB", "REB": "REB", "AST": "AST"},
        )
        self.assertTrue(ok_id)
        by_id = {r["feature"]: r for r in rec_id}
        for col in ("OREB", "DREB", "REB"):
            self.assertTrue(by_id[col]["vif_is_infinite"])
            self.assertIsNone(by_id[col]["vif"])
            self.assertEqual(by_id[col]["status"], "identidade_matematica_exata")
        self.assertFalse(by_id["AST"]["vif_is_infinite"])

        # Singularidade numérica fora de regra conhecida (sintética)
        rec_sing, ok_sing, _ = compute_vif_records(pd.DataFrame({"u": z1, "w": 3.0 * z1 - 2.0 * z2, "v": z2}))
        self.assertTrue(ok_sing)
        for rec in rec_sing:
            self.assertTrue(rec["vif_is_infinite"])
            self.assertEqual(rec["status"], "singularidade_numerica")

    def test_pre_post_vif_ordering_top_k_and_strict_json_serialization(self) -> None:
        df = get_clean_df()
        prep = build_prepared_data(
            df, team="DEN", target="FG3M", scope="contemporaneo", temporal_transform="none", feature_pool="broad"
        )
        res = run_vif_selection(prep, data_split="dev")
        self.assertTrue(res.applicable)
        self.assertEqual(res.status, "partial")
        ev = res.interpretation_evidence
        self.assertGreater(ev["n_vif_infinite_pre"], 0)
        self.assertEqual(ev["n_vif_infinite_post"], 0)

        # Pré-tratamento contém REB com VIF = ∞ serializado em JSON estrito como null + flag
        pre_by_f = {r["feature"]: r for r in ev["pre_treatment"]}
        self.assertTrue(pre_by_f["REB"]["vif_is_infinite"])
        self.assertIsNone(pre_by_f["REB"]["vif"])

        # Pós-tratamento ordenado crescente em full_ranking (Rank 1 = menor VIF) e Top K invariante
        finite_scores = [e.score for e in res.full_ranking if e.score is not None]
        self.assertEqual(finite_scores, sorted(finite_scores))
        full_before = res.to_display_rows()
        top3 = res.top_k(3)
        top5 = res.top_k(5)
        self.assertLessEqual(len(top3), 3)
        self.assertLessEqual(len(top5), 5)
        self.assertEqual(res.to_display_rows(), full_before)

        # Ordem decrescente para diagnóstico coloca maiores VIFs / infinitos no topo
        desc = ev["diagnostic_order_descending"]
        desc_vals = [float("inf") if r["vif_is_infinite"] else float(r["vif"]) for r in desc]
        self.assertEqual(desc_vals, sorted(desc_vals, reverse=True))

        # Serialização JSON estrita sem NaN/Infinity literal
        serialized = _to_json_strict(res)
        self.assertNotIn("Infinity", serialized)
        self.assertNotIn("NaN", serialized)

    def test_constant_feature_and_insufficient_sample_unavailable(self) -> None:
        rng = np.random.default_rng(11)
        # Amostra com n <= p após split -> indisponível (distinto de VIF = ∞)
        X_small = pd.DataFrame({f"x{i}": rng.normal(size=10) for i in range(12)})
        prep_small = _make_direct_prepared(X_small, pd.Series(rng.normal(size=10)))
        res_small = run_vif_selection(prep_small, data_split="dev")
        self.assertFalse(res_small.applicable)
        self.assertEqual(res_small.status, "unavailable")
        self.assertIsNotNone(res_small.unavailability_reason)
        _to_json_strict(res_small)

        # Preditora constante removida no pós-tratamento sem impedir demais atributos
        X_ok = pd.DataFrame({
            "a": rng.normal(size=50),
            "b": rng.normal(size=50),
            "const_col": np.ones(50) * 9.0,
        })
        prep_const = _make_direct_prepared(X_ok, pd.Series(rng.normal(size=50)))
        res_const = run_vif_selection(prep_const, data_split="dev")
        self.assertTrue(res_const.applicable)
        self.assertNotIn("const_col", res_const.evaluated_universe)
        self.assertTrue(any(r["feature"] == "const_col" for r in res_const.excluded_attributes))


class TestMutualInformationModule(unittest.TestCase):
    """Testes de Informação Mútua: não linearidades, tipos, sensibilidade e reprodutibilidade."""

    def test_symmetric_quadratic_nonlinear_detected_when_pearson_near_zero(self) -> None:
        rng = np.random.default_rng(42)
        n = 160
        x_quad = np.linspace(-3.0, 3.0, n)
        rng.shuffle(x_quad)
        y_vals = x_quad ** 2 + rng.normal(0.0, 0.05, size=n)
        x_lin = 0.8 * y_vals + rng.normal(0.0, 0.5, size=n)
        x_indep = rng.normal(0.0, 1.0, size=n)
        X = pd.DataFrame({"x_quad": x_quad, "x_lin": x_lin, "x_indep": x_indep})
        prep = _make_direct_prepared(X, pd.Series(y_vals))

        p_res = run_pearson_selection(prep, data_split="dev")
        mi_res = run_mutual_information_selection(prep, data_split="dev", n_neighbors=3, random_state=42)
        self.assertTrue(mi_res.applicable)
        self.assertLess(abs(float(p_res.original_scores["x_quad"])), 0.25)
        self.assertGreater(float(mi_res.original_scores["x_quad"]), 0.60)
        self.assertGreaterEqual(float(mi_res.original_scores["x_indep"]), 0.0)
        self.assertGreater(float(mi_res.original_scores["x_quad"]), float(mi_res.original_scores["x_indep"]))

        # Reprodutibilidade determinística e sensibilidade a k ∈ {2, 3, 5}
        mi_repeat = run_mutual_information_selection(prep, data_split="dev", n_neighbors=3, random_state=42)
        self.assertEqual(dict(mi_res.original_scores), dict(mi_repeat.original_scores))
        sens = mi_res.interpretation_evidence["neighbor_sensitivity"]
        for k_str in ("k=2", "k=3", "k=5"):
            self.assertIn(k_str, sens)

    def test_feature_types_discrete_target_notice_and_mi_zero_vs_unavailable(self) -> None:
        df = get_clean_df()
        # Escopo A contemporâneo possui binária (IS_HOME) e contagens discretas (FGA, OREB, etc.)
        prep = build_prepared_data(
            df, team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none", feature_pool="parsimonious"
        )
        mi_type = run_mutual_information_selection(prep, data_split="dev", discrete_strategy="type_aware")
        mi_cont = run_mutual_information_selection(prep, data_split="dev", discrete_strategy="all_continuous")
        self.assertTrue(mi_type.applicable)
        ev = mi_type.interpretation_evidence
        self.assertIn("IS_HOME", ev["discrete_features_list"])
        self.assertTrue(ev["target_treated_as_continuous"])
        self.assertTrue(ev["target_has_integer_counts"])
        by_f = {e.feature: e for e in mi_type.full_ranking}
        self.assertEqual(by_f["IS_HOME"].extra["feature_type"], "binary")
        self.assertIsNotNone(by_f["IS_HOME"].extra["mi_all_continuous"])
        self.assertEqual(by_f["IS_HOME"].extra["mi_all_continuous"], mi_cont.original_scores["IS_HOME"])

        # Alvo constante -> indisponível; atributo com MI=0 exata mantém status disponível
        X_zero = pd.DataFrame({"sig": np.linspace(0.0, 10.0, 60), "const_f": np.ones(60)})
        prep_const_y = _make_direct_prepared(X_zero, pd.Series(np.full(60, 105.0)))
        res_cy = run_mutual_information_selection(prep_const_y, data_split="dev")
        self.assertFalse(res_cy.applicable)
        self.assertEqual(res_cy.status, "unavailable")

        # Constante preditora é removida, mas outra preditora ainda gera MI finito (>=0)
        prep_ok_y = _make_direct_prepared(X_zero, pd.Series(np.linspace(80.0, 120.0, 60)))
        res_ok_y = run_mutual_information_selection(prep_ok_y, data_split="dev")
        self.assertTrue(res_ok_y.applicable)
        self.assertEqual(res_ok_y.status, "partial")
        self.assertEqual(res_ok_y.evaluated_universe, ("sig",))


class TestRedundancyAndTwelveDiagnostics(unittest.TestCase):
    """Testes de redundância, reconstrução aproximada, sensibilidade MIN e 12 diagnósticos."""

    def test_approximate_pts_reconstruction_and_temporal_vs_contemporaneous_distinction(self) -> None:
        df = get_clean_df()
        # Escopo A em BOS/PTS: reconstrução aproximada do próprio alvo contemporâneo (erro <= 1 pt)
        prep_bos_c = build_prepared_data(
            df, team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none", feature_pool="parsimonious"
        )
        red_bos_c = analyze_predictor_redundancy(prep_bos_c, data_split="dev")
        approx_bos_c = red_bos_c["approx_pts_reconstruction"]
        self.assertTrue(approx_bos_c["evaluated"])
        self.assertTrue(approx_bos_c["is_contemporaneous_leakage_risk"])
        self.assertLess(approx_bos_c["max_abs_error"], 1.0)
        self.assertGreater(approx_bos_c["r2_reconstruction"], 0.99)

        # Escopo A amplo em DEN/REB: identidades exatas presentes e rank reduzido pré -> pós
        prep_c = build_prepared_data(
            df, team="DEN", target="REB", scope="contemporaneo", temporal_transform="none", feature_pool="broad"
        )
        vif_c = run_vif_selection(prep_c, data_split="dev")
        red_c = analyze_predictor_redundancy(prep_c, data_split="dev", vif_result=vif_c)
        approx_c = red_c["approx_pts_reconstruction"]
        self.assertTrue(approx_c["evaluated"])
        self.assertFalse(approx_c["is_contemporaneous_leakage_risk"])
        self.assertLess(approx_c["max_abs_error"], 1.0)
        ba = red_c["structural_before_after"]
        self.assertLess(ba["rank_pre"], ba["expected_full_rank_pre"])
        self.assertEqual(ba["rank_post"], ba["expected_full_rank_post"])

        # Escopo B amplo em BOS/AST: PTS_MA5 ≈ 2*FGA_MA5*FG_PCT_MA5 + ... não é vazamento do alvo futuro
        prep_t = build_prepared_data(
            df, team="BOS", target="AST", scope="temporal", temporal_transform="ma5", feature_pool="broad"
        )
        red_t = analyze_predictor_redundancy(prep_t, data_split="dev")
        approx_t = red_t["approx_pts_reconstruction"]
        self.assertTrue(approx_t["evaluated"])
        self.assertFalse(approx_t["is_contemporaneous_leakage_risk"])
        self.assertIn("s < t", approx_t["comparison_target"])
        self.assertIn("t-1..t-w", red_t["distinction_note"])
        self.assertIn("NÃO vazamento", red_t["distinction_note"])

    def test_bos_min_unit_leverage_sensitivity_does_not_replace_hc3(self) -> None:
        df = get_clean_df()
        prep = build_prepared_data(
            df, team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none", feature_pool="parsimonious"
        )
        sig = run_significance_selection(prep, data_split="dev")
        red = analyze_predictor_redundancy(prep, data_split="dev")
        min_s = red["min_unit_leverage_sensitivity"]
        self.assertTrue(min_s["applicable"])
        self.assertTrue(min_s["with_min"]["extreme_unit_leverage"])
        self.assertFalse(min_s["with_min"]["hc3_available"])
        self.assertTrue(min_s["without_min_sensitivity"]["hc3_available"])
        # Resultado oficial de significance.py permanece inalterado com HC3 bloqueado e breakdown explícito
        bd = sig.interpretation_evidence["availability_breakdown"]
        self.assertTrue(bd["ols_fit"])
        self.assertFalse(bd["hc3_cov"])
        self.assertTrue(bd["classic_cov"])
        self.assertFalse(bd["hc3_primary_ranking"])

    def test_twelve_diagnostics_bundle_statuses_outliers_preserved_and_e03_fixes(self) -> None:
        df = get_clean_df()
        prep = build_prepared_data(
            df, team="GSW", target="FG3M", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        p_res = run_pearson_selection(prep, data_split="dev")
        s_res = run_spearman_selection(prep, data_split="dev")
        bundle = run_feature_diagnostics(prep, data_split="dev", pearson_result=p_res, spearman_result=s_res)
        self.assertEqual(len(bundle.items), 12)
        for item in bundle.items:
            self.assertIn(item.status, VALID_DIAGNOSTIC_STATUSES)

        # Status honestos das pendências de etapas futuras E05/E06
        for n_partial in (4, 5, 11, 12):
            self.assertEqual(bundle.get(n_partial).status, "parcialmente_disponivel")
        self.assertEqual(bundle.get(10).status, "pendente_etapa_posterior")
        # Outliers preservados sem remoção automática e IQR=0 separado de std=0
        self.assertEqual(bundle.get(7).observed_result["auto_removed_outliers"], 0)
        self.assertIn("iqr_zero_but_nonconstant", bundle.get(6).observed_result)

        # Ajustes localizados P3-E03 em Pearson/Spearman e formatação científica de p-valor
        self.assertIn("direction", p_res.full_ranking[0].extra)
        self.assertIn("intensity", p_res.full_ranking[0].extra)
        self.assertIn("nominal_significant", p_res.full_ranking[0].extra)
        self.assertIn("direction", s_res.full_ranking[0].extra)
        self.assertEqual(format_p_value(7.069e-13), "7,069e-13")

        import re
        serialized = _to_json_strict(bundle)
        self.assertIsNone(re.search(r'(?<!")\b(NaN|Infinity|-Infinity)\b', serialized))


class TestLeakageIsolationAndApplicabilitySweep(unittest.TestCase):
    """Isolamento estrito do teste reservado, imutabilidade e varredura 30 equipes x 18 alvos."""

    def test_heldout_test_blocked_and_mutation_invariant_with_no_shared_mutation(self) -> None:
        df = get_clean_df()
        prep = build_prepared_data(
            df, team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        for fn in (
            run_vif_selection,
            run_mutual_information_selection,
            analyze_predictor_redundancy,
            run_feature_diagnostics,
        ):
            with self.assertRaises(ValueError):
                fn(prep, data_split="test")

        # Congela snapshot do desenvolvimento antes da mutação exclusiva dos jogos do teste reservado
        vif_base = _to_json_strict(run_vif_selection(prep, data_split="dev"))
        mi_base = _to_json_strict(run_mutual_information_selection(prep, data_split="dev"))
        red_base = _to_json_strict(analyze_predictor_redundancy(prep, data_split="dev"))
        diag_base = _to_json_strict(run_feature_diagnostics(prep, data_split="dev"))

        df_mut = df.copy(deep=True)
        test_gids = set(prep.splits.test_game_ids)
        mask_mut = (df_mut[TEAM_COL] == "BOS") & (df_mut[GAME_ID_COL].isin(test_gids))
        self.assertGreater(int(mask_mut.sum()), 0)
        df_mut.loc[mask_mut, "PTS"] = 999
        df_mut.loc[mask_mut, "FGA"] = 333

        prep_mut = build_prepared_data(
            df_mut, team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        self.assertEqual(vif_base, _to_json_strict(run_vif_selection(prep_mut, data_split="dev")))
        self.assertEqual(mi_base, _to_json_strict(run_mutual_information_selection(prep_mut, data_split="dev")))
        self.assertEqual(red_base, _to_json_strict(analyze_predictor_redundancy(prep_mut, data_split="dev")))
        self.assertEqual(diag_base, _to_json_strict(run_feature_diagnostics(prep_mut, data_split="dev")))

        # Sem mutação compartilhada ao modificar saídas convertidas em dict
        diag_obj = run_feature_diagnostics(prep, data_split="dev")
        out_dict = diag_obj.to_dict()
        out_dict["items"][0]["status"] = "MUTADO"
        self.assertNotEqual(diag_obj.items[0].status, "MUTADO")

    def test_applicability_sweep_across_30_teams_and_18_targets(self) -> None:
        df = get_clean_df()
        teams = get_teams()
        self.assertEqual(len(teams), 30)
        self.assertEqual(len(P3_QUANTITATIVE_TARGETS), 18)

        # Cobre todas as 30 equipes (com alvo alternado) + todos os 18 alvos em BOS/GSW/DEN
        checked: list[tuple[str, str]] = [(tm, P3_QUANTITATIVE_TARGETS[i % 18]) for i, tm in enumerate(teams)]
        for tm in ("BOS", "GSW", "DEN"):
            for tg in P3_QUANTITATIVE_TARGETS:
                checked.append((tm, tg))

        for team, target in dict.fromkeys(checked):
            prep = build_prepared_data(
                df, team=team, target=target, scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
            )
            vif_res = run_vif_selection(prep, data_split="dev")
            mi_res = run_mutual_information_selection(prep, data_split="dev")
            self.assertTrue(vif_res.applicable, f"VIF falhou em {team}/{target}: {vif_res.unavailability_reason}")
            self.assertTrue(mi_res.applicable, f"MI falhou em {team}/{target}: {mi_res.unavailability_reason}")
            _to_json_strict(vif_res)
            _to_json_strict(mi_res)


if __name__ == "__main__":
    unittest.main()
