"""
test_unit_fs_hybrid_stability_service.py
========================================
Suíte científica e de integração analítica da etapa P3-E06:
- Média de postos manual, empates, universo comum U e atributos não comparáveis.
- Métodos indisponíveis, rankings totalmente empatados, LASSO=0 parcial/integral e VIF opcional.
- Concordância (Spearman, Kendall tau-b, Jaccard) com guarda de correlação indefinida.
- Estabilidade temporal, seleção intra-fold, avaliação complementar e trava do teste reservado.
- Consolidação dos 12 diagnósticos, interpretação científica, teoria KaTeX, serviço e cache.
"""

from __future__ import annotations

import json
import unittest
from types import MappingProxyType

import numpy as np
import pandas as pd
from scipy import stats

from src.data_schema import TEAM_COL
from src.data_store import get_clean_df
from src.feature_selection import (
    FALLACY_GUARDS,
    build_analysis_config,
    build_prepared_data,
    build_scientific_interpretation,
    clear_fs_caches,
    compute_hybrid_ranking,
    compute_temporal_stability,
    compute_vif_records,
    evaluate_locked_heldout_test,
    evaluate_temporal_selection_cv,
    get_cache_stats,
    get_theoretical_reference,
    run_consolidated_diagnostics,
    run_hybrid_analysis,
    run_lasso_selection,
    run_method,
    run_pearson_selection,
    run_selection_evaluation,
    run_significance_selection,
    run_spearman_selection,
    run_vif_selection,
)
from src.feature_selection.contracts import (
    AnalysisConfig,
    FoldSplit,
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    TemporalSplitPlan,
)
from src.feature_selection.leakage import get_scope_notice

GAME_ID_COL = "GAME_ID"


def _strict_json(obj: object) -> str:
    def _conv(x: object) -> object:
        if hasattr(x, "to_dict") and callable(x.to_dict):
            return _conv(x.to_dict())
        if hasattr(x, "to_display_rows") and callable(x.to_display_rows):
            return _conv(list(x.to_display_rows()))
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


def _synth_prepared(feats: list[str], *, n: int = 40, team: str = "BOS", target: str = "PTS") -> PreparedFeatureSelectionData:
    cfg = AnalysisConfig(team=team, target=target, scope="temporal", temporal_transform="ma5", feature_pool="parsimonious")
    rng = np.random.default_rng(7)
    X = pd.DataFrame({f: rng.normal(size=n) for f in feats})
    y = pd.Series(rng.normal(110.0, 5.0, size=n))
    gids = tuple(range(500, 500 + n))
    splits = TemporalSplitPlan(
        n_raw=n, n_dropped_structural=0, n_usable=n, rounding_rule="ROUND_HALF_UP",
        test_ratio=0.20, val_block_size=5, n_splits_requested=1, n_splits_effective=1,
        dev_indices=tuple(range(n - 8)), test_indices=tuple(range(n - 8, n)),
        dev_game_ids=gids[: n - 8], test_game_ids=gids[n - 8 :],
        dev_date_range=("2026-01-01", "2026-02-01"), test_date_range=("2026-02-02", "2026-02-15"),
        folds=(FoldSplit(1, tuple(range(n - 13)), tuple(range(n - 13, n - 8)), gids[: n - 13], gids[n - 13 : n - 8], ("2026-01-01", "2026-01-20"), ("2026-01-21", "2026-02-01"), n - 13, 5),),
        available=True, unavailability_reason=None,
    )
    return PreparedFeatureSelectionData(
        requested_config=cfg, effective_config=cfg, scope_notice=get_scope_notice("temporal"),
        X=X, y=y, stable_ids=pd.DataFrame({GAME_ID_COL: list(gids), TEAM_COL: [team] * n}),
        target_dates=pd.Series(["2026-01-01"] * n), feature_source_dates=pd.DataFrame({"s": ["2026-01-01"] * n}),
        attribute_funnel=(), candidate_features=tuple(feats), eligible_features=tuple(feats),
        excluded_features=(), redundancy_flagged_features=(), evaluated_features=tuple(feats),
        splits=splits, warnings=(), available=True, unavailability_reason=None,
        dataset_signature="syn_hyb", game_ids_signature="syn_gid",
    )


def _mock_method_result(
    cfg: AnalysisConfig,
    method: str,
    scores: dict[str, float | None],
    *,
    applicable: bool = True,
    zero_lasso_feats: set[str] | None = None,
    excluded: tuple[dict[str, str], ...] = (),
    vif_inf_feats: dict[str, tuple[str, float]] | None = None,
) -> MethodResult:
    """Constrói MethodResult controlado para provas matemáticas fechadas."""
    if not applicable:
        return MethodResult(
            method=method, method_label=method, status="unavailable", applicable=False,
            requested_config=MappingProxyType(cfg.to_dict()), effective_config=MappingProxyType(cfg.to_dict()),
            data_scope_label="dev", evaluated_universe=(), excluded_attributes=MappingProxyType({}) if False else (),
            full_ranking=(), original_scores=MappingProxyType({}),
            criteria_table=(MethodCriteriaEntry("c", "r", "d"),),
            warnings=(), limitations=(), interpretation_evidence=MappingProxyType({}),
            unavailability_reason=f"{method} indisponível no cenário.",
        )

    zl = zero_lasso_feats or set()
    vi = vif_inf_feats or {}
    items = list(scores.items())
    if method == "vif":
        items.sort(key=lambda kv: (1 if kv[0] in vi else 0, float(kv[1]) if kv[1] is not None else 0.0, kv[0]))
        ranks = stats.rankdata([float("inf") if k in vi else float(v) for k, v in items], method="average")
    elif method == "significance":
        items.sort(key=lambda kv: (float(kv[1]), kv[0]))
        ranks = stats.rankdata([float(v) for _, v in items], method="average")
    else:
        items.sort(key=lambda kv: (-abs(float(kv[1])), kv[0]))
        ranks = stats.rankdata([-abs(float(v)) for _, v in items], method="average")

    entries = []
    for pos, ((feat, val), rk) in enumerate(zip(items, ranks)):
        is_z = (method == "lasso") and (feat in zl)
        is_inf = (method == "vif") and (feat in vi)
        st = "zeroed_lasso" if is_z else ("flagged_redundant" if is_inf else "selected")
        extra = {}
        if method == "vif" and feat in vi:
            nat, tol_v = vi[feat]
            extra = {"vif_is_infinite": True, "vif_infinity_nature": nat, "tolerance": tol_v, "vif_status": "singularidade_numerica"}
        entries.append(
            MethodRankingEntry(
                rank=float(rk), feature=feat, label=feat, unit="u", score=val,
                signed_value=val if method in ("pearson", "spearman", "lasso") else None,
                abs_value=abs(val) if val is not None else None,
                p_raw=val if method == "significance" else None,
                p_adj=val if method == "significance" else None,
                p_adj_secondary=None, selection_status=st,
                in_top_3=(not is_z) and pos < 3, in_top_5=(not is_z) and pos < 5, in_top_10=(not is_z) and pos < 10,
                direction_class="test", n_obs=32, extra=MappingProxyType(extra),
            )
        )
    return MethodResult(
        method=method, method_label=method, status="ok", applicable=True,
        requested_config=MappingProxyType(cfg.to_dict()), effective_config=MappingProxyType(cfg.to_dict()),
        data_scope_label="dev", evaluated_universe=tuple(e.feature for e in entries),
        excluded_attributes=tuple(MappingProxyType(d) for d in excluded),
        full_ranking=tuple(entries), original_scores=MappingProxyType(dict(scores)),
        criteria_table=(MethodCriteriaEntry("c", "r", "d"),),
        warnings=(), limitations=(), interpretation_evidence=MappingProxyType({"n_selected": len(scores) - len(zl)}),
    )


class TestHybridRankingManualAndSpecialCases(unittest.TestCase):
    """Testes fechados de média de postos, empates, LASSO=0, U comum e VIF opcional."""

    def test_manual_rank_average_ties_common_universe_and_agreement_metrics(self) -> None:
        prep = _synth_prepared(["A", "B", "C", "D", "X_ONLY"])
        cfg = prep.effective_config
        # Pearson avaliou X_ONLY; Spearman/LASSO avaliaram apenas A,B,C,D -> U = {A,B,C,D}
        r_pearson = _mock_method_result(cfg, "pearson", {"X_ONLY": 0.99, "A": 0.80, "B": 0.60, "C": 0.40, "D": 0.20})
        r_spearman = _mock_method_result(cfg, "spearman", {"A": 0.50, "B": 0.50, "C": 0.90, "D": 0.10})
        # No LASSO, A selecionado (1º) e C,B,D zerados -> posto médio da cauda = (2+3+4)/3 = 3.0!
        r_lasso = _mock_method_result(cfg, "lasso", {"A": 1.2, "B": 0.0, "C": 0.0, "D": 0.0}, zero_lasso_feats={"B", "C", "D"})
        # OLS indisponível -> omitido sem inventar posto
        r_ols = _mock_method_result(cfg, "significance", {}, applicable=False)

        hyb = compute_hybrid_ranking(
            prep, {"pearson": r_pearson, "spearman": r_spearman, "lasso": r_lasso, "significance": r_ols},
            selected_methods=("pearson", "spearman", "lasso", "significance"),
        )
        self.assertTrue(hyb.applicable)
        self.assertEqual(hyb.common_universe, ("A", "B", "C", "D"))
        self.assertEqual([u["method"] for u in hyb.unavailable_methods], ["significance"])
        self.assertEqual([nc["feature"] for nc in hyb.non_comparable_attributes], ["X_ONLY"])
        # Ranking original do Pearson preservou X_ONLY como #1 sem mutação
        self.assertEqual(r_pearson.full_ranking[0].feature, "X_ONLY")

        by_f = {e.feature: e for e in hyb.full_ranking}
        # Recálculo em U={A,B,C,D}: Pearson -> A:1, B:2, C:3, D:4 | Spearman -> C:1, A:2.5, B:2.5, D:4 | LASSO -> A:1, B/C/D:3.0
        self.assertAlmostEqual(by_f["A"].mean_rank, (1.0 + 2.5 + 1.0) / 3.0, places=10)
        self.assertAlmostEqual(by_f["B"].mean_rank, (2.0 + 2.5 + 3.0) / 3.0, places=10)
        self.assertAlmostEqual(by_f["C"].mean_rank, (3.0 + 1.0 + 3.0) / 3.0, places=10)
        self.assertAlmostEqual(by_f["D"].mean_rank, (4.0 + 4.0 + 3.0) / 3.0, places=10)
        self.assertEqual(by_f["B"].special_states["lasso"], "zeroed_lasso")
        self.assertEqual(hyb.full_ranking[0].feature, "A")

        # Concordância Spearman(Pearson, Spearman) sobre U={A,B,C,D} validada contra SciPy
        exp_rho = float(stats.spearmanr([1.0, 2.0, 3.0, 4.0], [2.5, 2.5, 1.0, 4.0]).statistic)
        exp_tau = float(stats.kendalltau([1.0, 2.0, 3.0, 4.0], [2.5, 2.5, 1.0, 4.0], variant="b").statistic)
        ag = hyb.agreement
        self.assertAlmostEqual(ag["spearman_matrix"]["values"][0][1], exp_rho, places=10)
        self.assertAlmostEqual(ag["kendall_tau_b_matrix"]["values"][0][1], exp_tau, places=10)
        # Advertência de empate na fronteira Top 3 do LASSO (B, C, D empatados em 3.0 cruzam Top 3)
        self.assertIn("lasso", ag["boundary_tie_warnings"])
        # Top K não modifica full_ranking
        before = hyb.to_display_rows()
        _ = hyb.top_k(3)
        self.assertEqual(hyb.to_display_rows(), before)

    def test_all_zero_lasso_no_consensus_constant_corr_undefined_and_vif_audit(self) -> None:
        prep = _synth_prepared(["A", "B", "C", "D"])
        cfg = prep.effective_config
        r_lasso_z = _mock_method_result(cfg, "lasso", {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}, zero_lasso_feats={"A", "B", "C", "D"})
        r_rf_tie = _mock_method_result(cfg, "random_forest", {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0})

        hyb_nc = compute_hybrid_ranking(prep, {"lasso": r_lasso_z, "random_forest": r_rf_tie}, selected_methods=("lasso", "random_forest"))
        self.assertTrue(hyb_nc.applicable)
        self.assertEqual(hyb_nc.status, "no_consensus")
        self.assertFalse(hyb_nc.has_discriminative_signal)
        self.assertEqual(hyb_nc.top_k(3), ())
        self.assertTrue(all(abs(e.mean_rank - 2.5) < 1e-12 for e in hyb_nc.full_ranking))
        # Correlação entre rankings constantes deve ser None (indefinida), jamais 0.0
        self.assertIsNone(hyb_nc.agreement["spearman_matrix"]["values"][0][1])
        self.assertGreater(len(hyb_nc.agreement["undefined_constant_pairs"]), 0)

        # Participação opcional do VIF e correção de infinitude numérica vs. matemática
        r_p = _mock_method_result(cfg, "pearson", {"A": 0.8, "B": 0.4, "C": 0.2, "D": 0.1})
        r_v = _mock_method_result(
            cfg, "vif", {"A": 2.0, "B": 1.1, "C": None, "D": None},
            vif_inf_feats={"C": ("matematicamente_infinito", 5e-9), "D": ("matematicamente_infinito", 0.0)},
        )
        hyb_vif = compute_hybrid_ranking(prep, {"pearson": r_p, "vif": r_v}, selected_methods=("pearson",), include_vif=True)
        self.assertIn("vif", hyb_vif.participating_methods)
        by_fv = {e.feature: e for e in hyb_vif.full_ranking}
        # C possuía tolerância 5e-9 > 1e-12 sem identidade exata -> corrigido para tratado_numericamente_como_infinito
        self.assertEqual(by_fv["C"].special_states["vif"], "vif_tratado_numericamente_como_infinito")
        self.assertEqual(by_fv["D"].special_states["vif"], "vif_matematicamente_infinito")
        _strict_json(hyb_vif)


class TestStabilitySelectionEvalAndLeakage(unittest.TestCase):
    """Estabilidade temporal, avaliação intra-fold sem leakage e trava do teste reservado."""

    def test_stability_intrafold_eval_and_future_plus_test_mutation_invariance(self) -> None:
        df = get_clean_df()
        prep = build_prepared_data(
            df, team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        fast_methods = ("pearson", "spearman", "significance", "lasso")
        stab = compute_temporal_stability(prep, methods=fast_methods)
        self.assertTrue(stab.applicable)
        self.assertEqual(stab.n_folds, 3)
        self.assertIn("sobrepostas", stab.overlap_disclaimer)
        self.assertTrue(stab.hybrid_stability["applicable"])

        cv_eval = evaluate_temporal_selection_cv(prep, methods=fast_methods)
        self.assertEqual(cv_eval.evaluation_mode, "internal_cv_validation")
        self.assertEqual(len(cv_eval.per_fold_details), 3)

        # Trava do teste reservado: protocol_locked=False dispara ValueError
        with self.assertRaises(ValueError):
            evaluate_locked_heldout_test(prep, protocol_locked=False, methods=fast_methods)
        locked_te = evaluate_locked_heldout_test(prep, protocol_locked=True, methods=fast_methods)
        self.assertEqual(locked_te.evaluation_mode, "locked_heldout_test")
        self.assertTrue(locked_te.heldout_protocol_locked)

        # Invariância frente à mutação do teste reservado E dados posteriores ao Fold 1
        df_mut = df.copy(deep=True)
        post_f1_gids = set(prep.stable_ids[GAME_ID_COL].iloc[list(prep.splits.folds[0].val_indices) + list(prep.splits.test_indices)])
        mask_mut = (df_mut[TEAM_COL] == "BOS") & (df_mut[GAME_ID_COL].isin(post_f1_gids))
        self.assertGreater(int(mask_mut.sum()), 0)
        df_mut.loc[mask_mut, "PTS"] = 777
        prep_mut = build_prepared_data(
            df_mut, team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", feature_pool="parsimonious"
        )
        # Método executado no Fold 1 e seleção do Fold 1 dentro de cv_eval permanecem idênticos!
        l1_orig = run_lasso_selection(prep, data_split="fold", fold=1)
        l1_mut = run_lasso_selection(prep_mut, data_split="fold", fold=1)
        self.assertEqual(dict(l1_orig.original_scores), dict(l1_mut.original_scores))
        self.assertEqual(l1_orig.interpretation_evidence["alpha_selected"], l1_mut.interpretation_evidence["alpha_selected"])
        _strict_json(stab)
        _strict_json(cv_eval)


class TestServiceCacheConsolidatedDiagnosticsAndTheory(unittest.TestCase):
    """Fachada service.py, cache sem Top K, diagnósticos consolidados, narrativa e teoria."""

    def test_service_cache_topk_invariance_diagnostics_interpretation_and_theory(self) -> None:
        clear_fs_caches()
        hyb_3 = run_hybrid_analysis(team="DEN", target="REB", scope="temporal", temporal_transform="lag1", display_top_k=3)
        st_after_first = get_cache_stats()
        misses_1 = st_after_first["hybrid_cache"]["misses"]
        hyb_10 = run_hybrid_analysis(team="DEN", target="REB", scope="temporal", temporal_transform="lag1", display_top_k=10)
        st_after_second = get_cache_stats()
        # Trocar Top K NÃO gera recomputação nem altera misses do híbrido
        self.assertEqual(st_after_second["hybrid_cache"]["misses"], misses_1)
        self.assertGreaterEqual(st_after_second["hybrid_cache"]["hits"], 1)
        self.assertEqual(hyb_3.to_display_rows(), hyb_10.to_display_rows())
        self.assertLess(len(hyb_3.top_k(3)), len(hyb_10.top_k(10)))

        # Mutar saídas exportadas não corrompe cache interno
        exported = hyb_3.to_dict()
        exported["full_ranking"][0]["mean_rank"] = -999.0
        self.assertNotEqual(run_hybrid_analysis(team="DEN", target="REB", scope="temporal", temporal_transform="lag1").full_ranking[0].mean_rank, -999.0)

        # Diagnósticos consolidados completos (12/12 disponíveis em DEN/REB) + auditoria além de PTS
        diag_full = run_consolidated_diagnostics(team="BOS", target="PTS", scope="temporal", temporal_transform="ma5", include_stability=True, include_selection_eval=True)
        self.assertEqual(len(diag_full.items), 12)
        self.assertEqual(diag_full.get(4).status, "disponivel")
        self.assertEqual(diag_full.get(10).status, "disponivel")
        self.assertEqual(diag_full.get(12).status, "disponivel")
        self.assertFalse(diag_full.get(12).observed_result["selection_bias_eliminated"])
        _strict_json(diag_full)

        # Auditoria contemporânea para alvo além de PTS (ex.: FGM em BOS Escopo A)
        diag_fgm = run_consolidated_diagnostics(team="BOS", target="FGM", scope="contemporaneo", temporal_transform="none", feature_pool="broad")
        audit_fgm = diag_fgm.get(2).observed_result["contemporaneous_target_audit"]
        self.assertTrue(audit_fgm["applicable"])
        self.assertTrue(len(audit_fgm["remaining_contemporaneous_relations"]) >= 1)

        # Interpretação científica ancorada nos resultados + sem falácias + caso OLS-HC3 indisponível / LASSO=0
        interp = build_scientific_interpretation(team="DEN", target="REB", scope="temporal", temporal_transform="lag1", include_stability=True)
        self.assertIn("zero", " ".join(interp["caution_flags"]).lower())
        self.assertEqual(len(interp["fallacy_guards"]), len(FALLACY_GUARDS))
        self.assertTrue(len(interp["attribute_justifications"]) == len(hyb_3.common_universe))
        _strict_json(interp)

        # Caso real NBA com OLS-HC3 indisponível (BOS/PTS Escopo A: alavancagem unitária h_ii = 1) e universo amplo (LAL/AST)
        hyb_contemp = run_hybrid_analysis(team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none")
        unavail_names = {u["method"] for u in hyb_contemp.unavailable_methods}
        self.assertIn("significance", unavail_names)
        self.assertNotIn("significance", hyb_contemp.participating_methods)
        self.assertTrue(hyb_contemp.applicable)
        self.assertEqual(hyb_contemp.status, "partial")
        self.assertIn("Escopo A", " ".join(hyb_contemp.warnings))
        interp_contemp = build_scientific_interpretation(team="BOS", target="PTS", scope="contemporaneo", temporal_transform="none")
        caution_joined = " ".join(interp_contemp["caution_flags"]).lower()
        self.assertIn("ols-hc3 indisponível", caution_joined)
        self.assertIn("escopo a", caution_joined)
        hyb_broad = run_hybrid_analysis(team="LAL", target="AST", scope="temporal", temporal_transform="ma5", feature_pool="broad")
        self.assertTrue(len(hyb_broad.non_comparable_attributes) >= 1)

        # Fundamentação teórica KaTeX + referências verificáveis + FS vs PCA
        th = get_theoretical_reference()
        self.assertEqual(len(th["methods"]), 7)
        self.assertTrue(any("PCA" in row["pca"] for row in th["fs_vs_pca"]))
        self.assertGreaterEqual(len(th["references"]), 7)
        _strict_json(th)

    def test_e08a_scientific_audit_regression_fixes(self) -> None:
        # 1. VIF: tol <= 1e-12 com posto SVD completo NAO deve ser classificado matematicamente infinito
        rng = np.random.default_rng(19)
        x1 = rng.normal(size=80)
        x2 = rng.normal(size=80)
        eps = rng.normal(size=80)
        x_near = x1 + 5e-7 * eps
        recs_near, ok_n, _ = compute_vif_records(pd.DataFrame({"x1": x1, "x_near": x_near, "x2": x2}))
        self.assertTrue(ok_n)
        by_n = {r["feature"]: r for r in recs_near}
        self.assertTrue(by_n["x_near"]["vif_is_infinite"])
        self.assertLessEqual(by_n["x_near"]["tolerance"], 1e-12)
        self.assertEqual(by_n["x_near"]["vif_infinity_nature"], "tratado_numericamente_como_infinito")

        # Dependência exata linear real (queda exata de posto SVD) segue matematicamente infinita
        recs_ex, ok_e, _ = compute_vif_records(pd.DataFrame({"u": x1, "v": x2, "w": 3.0 * x1 - 2.0 * x2}))
        self.assertTrue(ok_e)
        self.assertEqual({r["vif_infinity_nature"] for r in recs_ex}, {"matematicamente_infinito"})

        # 2. Diagnósticos consolidados no Modo Básico refletem disponibilidade sob demanda (sem texto obsoleto de E06)
        diag_basic = run_consolidated_diagnostics(
            team="BOS", target="PTS", scope="temporal", temporal_transform="ma5",
            include_ml=False, include_stability=False, include_selection_eval=False,
        )
        self.assertEqual(diag_basic.get(4).status, "parcialmente_disponivel")
        self.assertEqual(diag_basic.get(5).status, "parcialmente_disponivel")
        self.assertEqual(diag_basic.get(10).status, "parcialmente_disponivel")
        self.assertTrue(diag_basic.get(10).observed_result.get("on_demand_available"))
        self.assertNotIn("aguardam a etapa P3-E06", " ".join(diag_basic.get(10).limitations))

        # 3. Paridade service.run_selection_evaluation(..., expected_config_key=...) e PT-BR sem 'N/A'
        with self.assertRaises(ValueError):
            run_selection_evaluation(
                team="BOS", target="PTS", scope="temporal", temporal_transform="ma5",
                mode="locked_heldout_test", protocol_locked=True, expected_config_key=("mismatch",),
            )
        interp_nol = build_scientific_interpretation(
            team="BOS", target="PTS", scope="temporal", temporal_transform="ma5",
            selected_methods=("pearson", "spearman"),
        )
        self.assertNotIn("N/A", " ".join(interp_nol["key_findings"]))


if __name__ == "__main__":
    unittest.main()
