"""
test_unit_fs_temporal_and_prep.py
================================
Suíte científica e unitária para a etapa P3-E02 (Preparação de Atributos,
Engenharia Temporal, Viabilidade Estrutural OLS, Cache e Prevenção de Data Leakage).
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.data_schema import TARGET_VARS, TEAM_COL
from src.data_store import (
    get_cached_fs_prepared,
    get_clean_df,
    get_fs_targets,
    get_target_variables,
    get_teams,
)
from src.feature_selection import (
    COMMON_ALIGNMENT_LOSS,
    P3_ALL_GAME_METRICS,
    P3_PARSIMONIOUS_BASE_METRICS,
    P3_QUANTITATIVE_TARGETS,
    assess_structural_viability,
    build_analysis_config,
    build_prepared_data,
    prepare_feature_selection_data,
    resolve_eligibility_plan,
    round_half_up,
)


def _make_synthetic_nba_df(
    n_games_per_team: int = 12,
    *,
    teams: tuple[str, ...] = ("AAA",),
    duplicate_second_date: bool = False,
) -> pd.DataFrame:
    """Gera DataFrame sintético compatível com o schema de `nba_cleaned.csv`."""
    rows: list[dict[str, object]] = []
    start = date(2025, 11, 1)
    for t_idx, team in enumerate(teams):
        team_id = 1610612700 + t_idx
        wins = 0
        for g in range(n_games_per_team):
            # Intercala datas com saltos de 1 a 3 dias para testar REST_DAYS
            day_offset = g * 2 + (g % 2)
            if duplicate_second_date and g == 2:
                # Força mesma data que g == 1 para testar ordem intra-dia desconhecida
                day_offset = 1 * 2 + (1 % 2)
            gdate = (start + timedelta(days=day_offset)).isoformat()
            # GAME_ID intencionalmente não monotônico no final para testar ordenação por data
            game_id = 900000 - g if g % 3 == 0 else 22500000 + t_idx * 1000 + g

            fgm = 30.0 + g + t_idx * 100.0
            fga = 70.0 + g + t_idx * 100.0
            fg3m = 10.0 + g * 0.5
            fg3a = 28.0 + g
            ftm = 15.0 + g * 0.5
            fta = 20.0 + g
            oreb = 8.0 + g
            dreb = 25.0 + g * 2.0
            reb = orebed = oreb + dreb
            pts = 2.0 * fgm + fg3m + ftm
            is_win = (g % 2 == 0)
            if is_win:
                wins += 1
            losses = (g + 1) - wins
            rows.append(
                {
                    "TEAM_ID": team_id,
                    TEAM_COL: team,
                    "TEAM_NAME": f"Team {team}",
                    "GAME_ID": game_id,
                    "GAME_DATE": gdate,
                    "MATCHUP": f"{team} vs. OPP" if g % 2 == 0 else f"{team} @ OPP",
                    "WL": "W" if is_win else "L",
                    "W": wins,
                    "L": losses,
                    "W_PCT": round(wins / (g + 1), 6),
                    "MIN": 240.0,
                    "FGM": fgm,
                    "FGA": fga,
                    "FG_PCT": fgm / fga,
                    "FG3M": fg3m,
                    "FG3A": fg3a,
                    "FG3_PCT": fg3m / fg3a,
                    "FTM": ftm,
                    "FTA": fta,
                    "FT_PCT": ftm / fta,
                    "OREB": oreb,
                    "DREB": dreb,
                    "REB": reb,
                    "AST": 20.0 + g + t_idx * 50.0,
                    "STL": 6.0 + (g % 4),
                    "BLK": 4.0 + (g % 3),
                    "TOV": 12.0 + (g % 5),
                    "PF": 18.0 + (g % 4),
                    "PTS": pts,
                }
            )
            _ = orebed
    return pd.DataFrame(rows)


class TestTemporalFeaturesAndCausality(unittest.TestCase):
    """Testes unitários e manuais de ordenação, defasagens, contexto e isolamento."""

    def test_chronological_sort_manual_lags_and_target_game_excluded(self) -> None:
        df = _make_synthetic_nba_df(n_games_per_team=10, teams=("AAA",))
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

        # Sequência original cronológica de AST é [20, 21, 22, ..., 29]
        p_lag1 = build_prepared_data(
            shuffled, team="AAA", target="AST", scope="temporal",
            temporal_transform="lag1", feature_pool="parsimonious",
        )
        # Lag 1 perde apenas a 1a observação (g=0) -> resta g=1..9 (9 linhas)
        self.assertEqual(len(p_lag1.X), 9)
        self.assertEqual(p_lag1.splits.n_dropped_structural, 1)
        self.assertListEqual(p_lag1.y.tolist(), [21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0])
        self.assertListEqual(p_lag1.X["AST_LAG1"].tolist(), [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0])

        # MA3: para g=3 (y=23), média exata de g=0,1,2 -> (20+21+22)/3 = 21.0
        p_ma3 = build_prepared_data(
            shuffled, team="AAA", target="AST", scope="temporal",
            temporal_transform="ma3", feature_pool="parsimonious",
        )
        self.assertEqual(len(p_ma3.X), 7)
        self.assertEqual(p_ma3.splits.n_dropped_structural, 3)
        self.assertAlmostEqual(float(p_ma3.X["AST_MA3"].iloc[0]), 21.0, places=9)
        self.assertAlmostEqual(float(p_ma3.y.iloc[0]), 23.0, places=9)

        # MA5: para g=5 (y=25), média exata de g=0..4 -> (20+21+22+23+24)/5 = 22.0
        p_ma5 = build_prepared_data(
            shuffled, team="AAA", target="AST", scope="temporal",
            temporal_transform="ma5", feature_pool="parsimonious",
        )
        self.assertEqual(len(p_ma5.X), 5)
        self.assertEqual(p_ma5.splits.n_dropped_structural, 5)
        self.assertAlmostEqual(float(p_ma5.X["AST_MA5"].iloc[0]), 22.0, places=9)
        self.assertAlmostEqual(float(p_ma5.y.iloc[0]), 25.0, places=9)
        self.assertTrue((p_ma5.feature_source_dates["HIST_WINDOW_END_DATE"] < p_ma5.target_dates).all())

    def test_cross_team_isolation_and_pregame_context(self) -> None:
        df_multi = _make_synthetic_nba_df(n_games_per_team=10, teams=("AAA", "BBB"))
        prep_only_a = build_prepared_data(
            df_multi[df_multi[TEAM_COL] == "AAA"].copy(),
            team="AAA", target="PTS", scope="temporal", temporal_transform="ma5",
        )
        # Altera drasticamente os dados de BBB sem tocar AAA
        df_mut_b = df_multi.copy()
        df_mut_b.loc[df_mut_b[TEAM_COL] == "BBB", "PTS"] = 9999.0
        df_mut_b.loc[df_mut_b[TEAM_COL] == "BBB", "W_PCT"] = 0.0
        prep_multi = build_prepared_data(
            df_mut_b, team="AAA", target="PTS", scope="temporal", temporal_transform="ma5",
        )
        pd.testing.assert_frame_equal(prep_only_a.X, prep_multi.X)
        pd.testing.assert_series_equal(prep_only_a.y, prep_multi.y)

        # Confirma IS_HOME, REST_DAYS e W_PCT_HIST estritamente pré-jogo (t-1)
        raw_a = df_multi[df_multi[TEAM_COL] == "AAA"].sort_values("GAME_DATE").reset_index(drop=True)
        # A primeira linha útil em MA5 é g=5: Mando g=5 é ímpar ('@' -> 0.0)
        self.assertEqual(float(prep_only_a.X["IS_HOME"].iloc[0]), 0.0)
        expected_rest_g5 = (pd.to_datetime(raw_a.loc[5, "GAME_DATE"]) - pd.to_datetime(raw_a.loc[4, "GAME_DATE"])).days
        self.assertEqual(float(prep_only_a.X["REST_DAYS"].iloc[0]), float(expected_rest_g5))
        self.assertAlmostEqual(float(prep_only_a.X["W_PCT_HIST"].iloc[0]), float(raw_a.loc[4, "W_PCT"]), places=9)

    def test_same_date_unknown_intraday_order_is_blocked_conservatively(self) -> None:
        df_dup = _make_synthetic_nba_df(n_games_per_team=12, teams=("AAA",), duplicate_second_date=True)
        prep_lag1 = build_prepared_data(
            df_dup, team="AAA", target="PTS", scope="temporal", temporal_transform="lag1",
        )
        # g=1 e g=2 têm a mesma data, e g=3 depende de t-1 (ordem desconhecida entre g=1 e g=2)
        self.assertGreaterEqual(prep_lag1.ambiguous_intraday_dropped, 3)
        dup_date = df_dup.loc[1, "GAME_DATE"]
        self.assertNotIn(dup_date, prep_lag1.target_dates.tolist())
        self.assertTrue(any("intra-dia" in w for w in prep_lag1.warnings))

        prep_cont = build_prepared_data(
            df_dup, team="AAA", target="PTS", scope="contemporaneo",
        )
        self.assertEqual(prep_cont.ambiguous_intraday_dropped, 2)
        self.assertNotIn(dup_date, prep_cont.target_dates.tolist())

    def test_no_target_history_duplication_and_funnel_states(self) -> None:
        df = _make_synthetic_nba_df(n_games_per_team=12, teams=("AAA",))
        # AST está nas 13 bases -> 13 + 3 contexto = 16 colunas, apenas 1 AST_MA5
        p_ast = build_prepared_data(df, team="AAA", target="AST", scope="temporal", temporal_transform="ma5")
        self.assertEqual(len(p_ast.eligible_features), 16)
        self.assertEqual(p_ast.X.columns.tolist().count("AST_MA5"), 1)
        # PTS não está nas 13 bases -> 13 + PTS_MA5 + 3 contexto = 17 colunas
        p_pts = build_prepared_data(df, team="AAA", target="PTS", scope="temporal", temporal_transform="ma5")
        self.assertEqual(len(p_pts.eligible_features), 17)
        self.assertEqual(p_pts.X.columns.tolist().count("PTS_MA5"), 1)
        # Nenhum atributo marcado como selecionado em P3-E02
        self.assertTrue(all(rec.funnel_stage != "selecionado" for rec in p_ast.attribute_funnel))

        # Escopo A exclui o alvo e reconstrutores determinísticos (PTS -> exclui FGM, FG3M, FTM)
        elig_a = resolve_eligibility_plan(
            build_analysis_config(team="AAA", target="PTS", scope="contemporaneo", feature_pool="broad")
        )
        for forbidden in ("PTS", "FGM", "FG3M", "FTM", "WL", "W", "L", "W_PCT", "GAME_ID", "TEAM_ID"):
            self.assertNotIn(forbidden, elig_a.eligible_features)


class TestValidationStructuralViabilityAndCache(unittest.TestCase):
    """Testes de particionamento ROUND_HALF_UP, alinhamento comum, posto, parâmetros e cache."""

    def test_round_half_up_and_insufficient_sample_unavailability(self) -> None:
        self.assertEqual(round_half_up(13.8), 14)
        self.assertEqual(round_half_up(14.5), 15)
        self.assertEqual(round_half_up(14.49), 14)

        small_df = _make_synthetic_nba_df(n_games_per_team=35, teams=("AAA",))
        # n_raw=35, MA5 -> n_usable=30, dev=24 < 10 + 3*9=37 -> indisponível com motivo claro
        prep_small = build_prepared_data(small_df, team="AAA", target="PTS", scope="temporal", temporal_transform="ma5")
        self.assertFalse(prep_small.available)
        self.assertFalse(prep_small.splits.available)
        self.assertIsNotNone(prep_small.unavailability_reason)

    def test_constant_features_rank_df_res_and_multicollinearity(self) -> None:
        df = _make_synthetic_nba_df(n_games_per_team=75, teams=("AAA",))
        # No conjunto broad, MIN=240 constante + identidades exatas REB=OREB+DREB e PTS=2*FGM+FG3M+FTM
        prep_broad = build_prepared_data(
            df, team="AAA", target="AST", scope="temporal", temporal_transform="ma5", feature_pool="broad",
        )
        self.assertTrue(prep_broad.available)
        dv = prep_broad.splits.dev_viability
        assert dv is not None
        self.assertIn("MIN_MA5", dv.constant_features)
        self.assertFalse(dv.is_full_rank)
        self.assertGreater(len(dv.known_linear_identities), 0)
        self.assertEqual(dv.df_res, dv.n_rows - dv.rank_with_intercept)

        # Caso de covariável colinear imperfeita (posto completo, porém kappa > 30): sinaliza sem podar
        rng = np.random.default_rng(123)
        n = 60
        x1 = rng.normal(0.0, 1.0, size=n)
        x2 = x1 + rng.normal(0.0, 0.005, size=n)
        X_mc = pd.DataFrame({"X1": x1, "X2": x2})
        viab_mc = assess_structural_viability(
            X_mc, scope_label="synthetic_mc", min_ols_df_res=5, temporal_source_map={"X1": "X1", "X2": "X2"},
        )
        self.assertTrue(viab_mc.is_full_rank)
        self.assertTrue(viab_mc.ols_viable)
        self.assertGreater(len(viab_mc.high_multicollinearity_flags), 0)
        self.assertEqual(viab_mc.post_pruning_features, ("X1", "X2"))

        # Alvo constante exclusivamente no desenvolvimento (índices g=0..64 cobrem g=5..60 do dev)
        df_const_y = df.copy()
        df_const_y.loc[df_const_y.index[:65], "STL"] = 5.0
        prep_const_y = build_prepared_data(df_const_y, team="AAA", target="STL", scope="temporal", temporal_transform="ma5")
        self.assertFalse(prep_const_y.available)
        self.assertIn("variância nula", str(prep_const_y.unavailability_reason))

        # Caso de posto deficiente não-resgatável ou df_res < min_ols_df_res identificado sem mascaramento
        X_rank_def = pd.DataFrame({"A": np.arange(20.0), "B": np.arange(20.0) * 2.0 + 1.0})
        viab_def = assess_structural_viability(
            X_rank_def, scope_label="synthetic_def", min_ols_df_res=5, temporal_source_map={"A": "A", "B": "B"},
        )
        self.assertFalse(viab_def.post_pruning_ols_viable)
        self.assertIsNotNone(viab_def.infeasibility_reason)

    def test_invalid_parameters_and_incompatible_combinations(self) -> None:
        teams = get_teams()
        with self.assertRaises(ValueError):
            build_analysis_config(team="INVALID_TEAM", available_teams=teams)
        with self.assertRaises(ValueError):
            build_analysis_config(team="BOS", target="PLUS_MINUS", available_teams=teams)
        with self.assertRaises(ValueError):
            build_analysis_config(team="BOS", target="WL", available_teams=teams)
        with self.assertRaises(ValueError):
            build_analysis_config(team="BOS", scope="contemporaneo", temporal_transform="ma5")
        with self.assertRaises(ValueError):
            build_analysis_config(team="BOS", scope="temporal", temporal_transform="none")
        with self.assertRaises(ValueError):
            build_analysis_config(team="BOS", scope="contemporaneo", align_common_dates=True)
        with self.assertRaises(ValueError):
            build_analysis_config(team="BOS", display_top_k=7)
        with self.assertRaises(ValueError):
            build_analysis_config(team="BOS", test_ratio=0.80)

    def test_real_partitions_common_date_alignment_and_cache_integrity(self) -> None:
        df = get_clean_df()
        # Verifica preservação dos alvos P1/P2 e disponibilização dos 18 alvos no núcleo P3
        self.assertEqual(TARGET_VARS, ["PTS", "REB", "AST", "STL", "BLK", "PF", "FG3M"])
        self.assertEqual(len(get_target_variables()), 7)
        self.assertEqual(len(P3_QUANTITATIVE_TARGETS), 18)
        self.assertEqual(len(get_fs_targets()), 18)

        expected = {
            "BOS": (74, 69, 55, 14, [28, 37, 46]),
            "GSW": (75, 70, 56, 14, [29, 38, 47]),
            "DEN": (76, 71, 57, 14, [30, 39, 48]),
        }
        for team, (n_raw, n_use, n_dev, n_test, fold_trs) in expected.items():
            prep = build_prepared_data(df, team=team, target="PTS", scope="temporal", temporal_transform="ma5")
            self.assertEqual(prep.splits.n_raw, n_raw)
            self.assertEqual(prep.splits.n_usable, n_use)
            self.assertEqual(len(prep.splits.dev_indices), n_dev)
            self.assertEqual(len(prep.splits.test_indices), n_test)
            self.assertEqual([f.n_train for f in prep.splits.folds], fold_trs)
            self.assertEqual([f.n_val for f in prep.splits.folds], [9, 9, 9])

        # Alinhamento por datas comuns torna Lag 1, MA3 e MA5 idênticos nas partidas-alvo e partições
        p_lag_c = build_prepared_data(df, team="BOS", target="PTS", temporal_transform="lag1", align_common_dates=True)
        p_ma3_c = build_prepared_data(df, team="BOS", target="PTS", temporal_transform="ma3", align_common_dates=True)
        p_ma5_c = build_prepared_data(df, team="BOS", target="PTS", temporal_transform="ma5", align_common_dates=True)
        self.assertEqual(p_lag_c.splits.dev_game_ids, p_ma5_c.splits.dev_game_ids)
        self.assertEqual(p_ma3_c.splits.test_game_ids, p_ma5_c.splits.test_game_ids)
        self.assertListEqual(p_lag_c.target_dates.tolist(), p_ma5_c.target_dates.tolist())
        self.assertEqual(COMMON_ALIGNMENT_LOSS, 5)

        # Cache: troca apenas visual de display_top_k dá cache hit e mutação do consumidor é isolada
        get_cached_fs_prepared.cache_clear()
        c_none = get_cached_fs_prepared(team="BOS", target="PTS", display_top_k=None)
        info1 = get_cached_fs_prepared.cache_info()
        c_k5 = get_cached_fs_prepared(team="BOS", target="PTS", display_top_k=5)
        info2 = get_cached_fs_prepared.cache_info()
        self.assertEqual(info1.misses, 1)
        self.assertEqual(info2.misses, 1)
        self.assertEqual(info2.hits, 1)
        self.assertEqual(c_k5.effective_config.display_top_k, 5)

        orig_val = float(c_none.X.iloc[0, 0])
        orig_src_date = str(c_none.feature_source_dates["TARGET_GAME_DATE"].iloc[0])
        c_none.X.iloc[0, 0] = -999999.0
        c_none.y.iloc[0] = -999999.0
        c_none.feature_source_dates.iloc[0, 1] = "1900-01-01"
        c_fresh = get_cached_fs_prepared(team="BOS", target="PTS", display_top_k=None)
        self.assertEqual(float(c_fresh.X.iloc[0, 0]), orig_val)
        self.assertEqual(str(c_fresh.feature_source_dates["TARGET_GAME_DATE"].iloc[0]), orig_src_date)


class TestCriticalDataLeakageAndCoverage(unittest.TestCase):
    """Testes críticos de causalidade temporal, blindagem do teste reservado e cobertura 30×18."""

    def test_critical_leakage_mutating_future_games_does_not_alter_past_features(self) -> None:
        df = get_clean_df().copy(deep=True)
        for tf in ("lag1", "ma3", "ma5"):
            base = build_prepared_data(df, team="BOS", target="PTS", scope="temporal", temporal_transform=tf)
            cutoff_date = str(base.target_dates.iloc[25])

            df_future_mut = df.copy(deep=True)
            bos_dates = pd.to_datetime(df_future_mut["GAME_DATE"]).dt.strftime("%Y-%m-%d")
            fut_mask = (df_future_mut[TEAM_COL] == "BOS") & (bos_dates >= cutoff_date)
            for col in ("PTS", "FGM", "FGA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "W_PCT"):
                df_future_mut.loc[fut_mask, col] = 777.0 if col != "W_PCT" else 0.999

            mut = build_prepared_data(df_future_mut, team="BOS", target="PTS", scope="temporal", temporal_transform=tf)
            strict_past = base.target_dates < cutoff_date
            at_cutoff = base.target_dates == cutoff_date
            # Atributos e alvos estritamente anteriores permanecem idênticos
            pd.testing.assert_frame_equal(base.X.loc[strict_past], mut.X.loc[strict_past])
            pd.testing.assert_series_equal(base.y.loc[strict_past], mut.y.loc[strict_past])
            # Mesmo na data de corte, X_t usa só s < t, permanecendo inalterado
            pd.testing.assert_frame_equal(base.X.loc[at_cutoff], mut.X.loc[at_cutoff])

    def test_critical_leakage_mutating_heldout_test_rows_leaves_dev_and_folds_unchanged(self) -> None:
        df = get_clean_df().copy(deep=True)
        for pool in ("parsimonious", "broad"):
            base = build_prepared_data(
                df, team="GSW", target="AST", scope="temporal", temporal_transform="ma5", feature_pool=pool,
            )
            test_gids = set(base.splits.test_game_ids)
            self.assertGreater(len(test_gids), 0)

            df_test_mut = df.copy(deep=True)
            mask = (df_test_mut[TEAM_COL] == "GSW") & (df_test_mut["GAME_ID"].isin(test_gids))
            self.assertEqual(int(mask.sum()), len(test_gids))
            for col in P3_ALL_GAME_METRICS:
                df_test_mut.loc[mask, col] = 999.0 if col != "MIN" else 300.0
            df_test_mut.loc[mask, "W_PCT"] = 0.01

            mut = build_prepared_data(
                df_test_mut, team="GSW", target="AST", scope="temporal", temporal_transform="ma5", feature_pool=pool,
            )

            dev_X_b, dev_y_b, dev_id_b = base.get_exploratory_dev_data()
            dev_X_m, dev_y_m, dev_id_m = mut.get_exploratory_dev_data()
            pd.testing.assert_frame_equal(dev_X_b, dev_X_m)
            pd.testing.assert_series_equal(dev_y_b, dev_y_m)
            pd.testing.assert_frame_equal(dev_id_b, dev_id_m)

            self.assertEqual(base.eligible_features, mut.eligible_features)
            self.assertEqual(base.excluded_features, mut.excluded_features)
            self.assertEqual(base.redundancy_flagged_features, mut.redundancy_flagged_features)
            self.assertEqual(base.splits.dev_viability, mut.splits.dev_viability)

            for fold_id in range(1, base.splits.n_splits_effective + 1):
                self.assertEqual(
                    base.splits.folds[fold_id - 1].viability,
                    mut.splits.folds[fold_id - 1].viability,
                )
                tr_X_b, tr_y_b, _, va_X_b, va_y_b, _ = base.get_fold_training_data(fold_id)
                tr_X_m, tr_y_m, _, va_X_m, va_y_m, _ = mut.get_fold_training_data(fold_id)
                pd.testing.assert_frame_equal(tr_X_b, tr_X_m)
                pd.testing.assert_series_equal(tr_y_b, tr_y_m)
                pd.testing.assert_frame_equal(va_X_b, va_X_m)
                pd.testing.assert_series_equal(va_y_b, va_y_m)

    def test_coverage_all_30_teams_and_18_targets_detects_feasible_and_infeasible_cases(self) -> None:
        df = get_clean_df()
        teams = get_teams()
        self.assertEqual(len(teams), 30)
        self.assertEqual(len(P3_QUANTITATIVE_TARGETS), 18)

        # Filtra uma vez por equipe para manter a varredura rápida (< 3s para 30 x 18)
        by_team = {t: df[df[TEAM_COL] == t] for t in teams}
        viable_count = 0
        for team in teams:
            tdf = by_team[team]
            for target in P3_QUANTITATIVE_TARGETS:
                # Temporal MA5 parcimonioso: todas as 30 x 18 devem estar viáveis
                p_ma5 = prepare_feature_selection_data(
                    tdf, build_analysis_config(team=team, target=target, scope="temporal", temporal_transform="ma5"),
                )
                self.assertTrue(p_ma5.available)
                self.assertEqual(p_ma5.splits.n_splits_effective, 3)
                assert p_ma5.splits.dev_viability is not None
                if p_ma5.splits.dev_viability.post_pruning_ols_viable:
                    viable_count += 1

                # Escopo A contemporâneo parcimonioso e Lag 1 / MA3 nos 18 alvos (amostra rotativa p/ lag1/ma3 + completo em contemporaneo)
                p_cont = prepare_feature_selection_data(
                    tdf,
                    build_analysis_config(team=team, target=target, scope="contemporaneo", temporal_transform="none"),
                )
                self.assertTrue(p_cont.available)
                self.assertNotIn(target, p_cont.eligible_features)
                if target in ("PTS", "REB", "AST", "FG_PCT"):
                    for tf in ("lag1", "ma3"):
                        p_alt = prepare_feature_selection_data(
                            tdf,
                            build_analysis_config(team=team, target=target, scope="temporal", temporal_transform=tf),
                        )
                        self.assertTrue(p_alt.available)

        self.assertEqual(viable_count, 30 * 18)

        # Confirma identificação correta de variância nula em LAL broad (MIN_MA5 constante nos 3 folds)
        # e coexistência de identidades exatas (REB_MA5 e PTS_MA5) sem forçar posto completo
        lal_broad = prepare_feature_selection_data(
            by_team["LAL"],
            build_analysis_config(team="LAL", target="AST", scope="temporal", temporal_transform="ma5", feature_pool="broad"),
        )
        const_folds = [
            fs.fold
            for fs in lal_broad.splits.folds
            if fs.viability and "MIN_MA5" in fs.viability.constant_features
        ]
        self.assertEqual(const_folds, [1, 2, 3])
        assert lal_broad.splits.dev_viability is not None
        self.assertFalse(lal_broad.splits.dev_viability.is_full_rank)
        self.assertGreater(len(lal_broad.splits.dev_viability.known_linear_identities), 0)


if __name__ == "__main__":
    unittest.main()
