"""
Testes unitários para o módulo `src.data_prep` (limpeza, auditoria de escala e derivadas).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_prep import (
    DATA_DICTIONARY,
    RAW_PATH,
    TARGET_VARS,
    TEAM_COL,
    audit_data_quality,
    clean_data,
    format_df_for_display,
    get_temporal_summary,
    load_dataset,
    load_raw_dataset,
    parse_wl_series,
)


class TestUnitDataPrep(unittest.TestCase):
    """Valida a preparação, higienização e enriquecimento dos dados."""

    def test_clean_data_fixes_scale_and_extracts_team_abbreviation(self) -> None:
        raw_sample = pd.DataFrame({
            "MATCHUP": [" BOS vs. MIA ", "LAL @ GSW", "LAL @ GSW"],
            "GAME_DATE": ["2024-01-10", "2024-01-11", "2024-01-11"],
            "MIN": [240.0, 240.0, 240.0],
            "PTS": [115, 110, 110],
            "REB": [45, 42, 42],
            "AST": [28, 25, 25],
            "STL": [8, 7, 7],
            "BLK": [5, 4, 4],
            "PF": [18, 20, 20],
            "FG3M": [15, 12, 12],
            "W_PCT": [650.0, 0.550, 0.550],    # 650.0 -> deve ser corrigido para 0.650
            "FG_PCT": [485.0, 0.470, 0.470],   # 485.0 -> deve ser corrigido para 0.485
            "FG3_PCT": [412.0, 0.360, 0.360],  # 412.0 -> deve ser corrigido para 0.412
            "FT_PCT": [825.0, 0.780, 0.780],   # 825.0 -> deve ser corrigido para 0.825
        })

        cleaned = clean_data(raw_sample)

        # Duplicados exatos devem ser removidos (3 linhas -> 2 linhas)
        self.assertEqual(len(cleaned), 2)

        # TEAM_ABBREVIATION extraída de MATCHUP
        self.assertIn(TEAM_COL, cleaned.columns)
        self.assertIn("BOS", cleaned[TEAM_COL].values)
        self.assertIn("LAL", cleaned[TEAM_COL].values)

        # Correções de escala (÷ 1000) nas colunas de proporção
        bos_row = cleaned[cleaned[TEAM_COL] == "BOS"].iloc[0]
        self.assertAlmostEqual(bos_row["W_PCT"], 0.650, places=3)
        self.assertAlmostEqual(bos_row["FG_PCT"], 0.485, places=3)
        self.assertAlmostEqual(bos_row["FG3_PCT"], 0.412, places=3)
        self.assertAlmostEqual(bos_row["FT_PCT"], 0.825, places=3)

    def test_clean_data_removes_negative_counts(self) -> None:
        df = pd.DataFrame({
            "TEAM_ABBREVIATION": ["BOS", "LAL"],
            "PTS": [110, -5],
            "REB": [44, 40],
        })
        cleaned = clean_data(df)
        self.assertTrue(np.isnan(cleaned.loc[1, "PTS"]))
        self.assertEqual(cleaned.loc[0, "PTS"], 110.0)

    def test_load_real_and_processed_datasets(self) -> None:
        raw_df = load_raw_dataset()
        clean_df = load_dataset()
        self.assertGreater(len(raw_df), 2000)
        self.assertEqual(len(clean_df), 2238)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(clean_df["GAME_DATE"]))
        self.assertTrue(clean_df["GAME_DATE"].is_monotonic_increasing)
        self.assertEqual(str(clean_df["WL"].dtype), "Int64")
        self.assertEqual(set(clean_df["WL"].dropna().unique()), {0, 1})
        for col in TARGET_VARS + [TEAM_COL]:
            self.assertIn(col, clean_df.columns)
            self.assertIn(col, DATA_DICTIONARY)

    def test_game_date_datetime_sort_invalid_logging_and_roundtrip(self) -> None:
        raw = pd.DataFrame({
            "TEAM_ABBREVIATION": ["BOS", "LAL", "MIA"],
            "GAME_ID": [102, 101, 103],
            "TEAM_ID": [1, 2, 3],
            "GAME_DATE": ["2025-11-10", "2025-10-21", "data-invalida"],
            "PTS": [110, 105, 99],
        })
        raw_snapshot = raw.copy(deep=True)
        cleaned = clean_data(raw)
        # Entrada original nao deve ser mutada
        pd.testing.assert_frame_equal(raw, raw_snapshot)
        temporal = get_temporal_summary(raw, cleaned)
        self.assertEqual(temporal["n_valid"], 2)
        self.assertEqual(temporal["n_invalid"], 1)
        self.assertEqual(temporal["invalid_examples"], ["data-invalida"])
        self.assertEqual(temporal["min_date"], "2025-10-21")
        self.assertEqual(temporal["max_date"], "2025-11-10")

        self.assertTrue(pd.api.types.is_datetime64_any_dtype(cleaned["GAME_DATE"]))
        self.assertEqual(int(cleaned["GAME_DATE"].isna().sum()), 1)
        self.assertEqual(cleaned.iloc[0]["GAME_DATE"].strftime("%Y-%m-%d"), "2025-10-21")

        # Roundtrip em CSV tratado deve reconstruir datetime64 e ordenacao
        valid_only = cleaned.dropna(subset=["GAME_DATE"]).copy()
        valid_only["REB"] = [40.0, 42.0]
        valid_only["AST"] = [25.0, 22.0]
        valid_only["STL"] = [7.0, 6.0]
        valid_only["BLK"] = [4.0, 5.0]
        valid_only["PF"] = [18.0, 19.0]
        valid_only["FG3M"] = [12.0, 10.0]
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "cleaned.csv"
            valid_only.to_csv(csv_path, index=False)
            reloaded = load_dataset(csv_path)
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(reloaded["GAME_DATE"]))
            self.assertTrue(reloaded["GAME_DATE"].is_monotonic_increasing)

    def test_wl_defensive_parsing_and_special_values(self) -> None:
        s = pd.Series(["W", "l", "1", "0", 1, 0, "invalido", 2, None])
        parsed, meta = parse_wl_series(s)
        self.assertEqual(str(parsed.dtype), "Int64")
        self.assertEqual(meta["valid_numeric"], 2)
        self.assertEqual(meta["converted_from_text"], 4)
        self.assertEqual(meta["invalid_count"], 2)
        self.assertEqual(parsed.iloc[:6].tolist(), [1, 0, 1, 0, 1, 0])
        self.assertTrue(pd.isna(parsed.iloc[6]))
        self.assertTrue(pd.isna(parsed.iloc[7]))

        # Zeros esportivos validos em STL/BLK e negativos legitimos em PLUS_MINUS preservados
        df = pd.DataFrame({
            "TEAM_ABBREVIATION": ["BOS", "LAL"],
            "STL": [0, 8],
            "BLK": [0, 3],
            "PF": [15, -2],
            "PLUS_MINUS": [-12.0, 12.0],
            "WL": ["L", "W"],
        })
        cleaned = clean_data(df)
        self.assertEqual(cleaned.loc[0, "STL"], 0.0)
        self.assertEqual(cleaned.loc[0, "BLK"], 0.0)
        self.assertTrue(np.isnan(cleaned.loc[1, "PF"]))
        self.assertEqual(cleaned.loc[0, "PLUS_MINUS"], -12.0)
        self.assertEqual(cleaned["WL"].tolist(), [0, 1])

    def test_percentage_scales_domain_rules_and_duplicates_audit(self) -> None:
        raw = pd.DataFrame({
            "GAME_ID": [1, 1, 1, 2],
            "TEAM_ID": [10, 20, 20, 10],
            "GAME_DATE": ["2025-10-21", "2025-10-21", "2025-10-21", "2025-10-22"],
            "TEAM_ABBREVIATION": ["BOS", "MIA", "MIA", "BOS"],
            "WL": [1, 0, 0, 0],
            "W": [1, 0, 0, 1],
            "L": [0, 1, 1, 1],
            "W_PCT": [1.0, 0.0, 0.0, 500.0],
            "FGM": [40, 38, 38, 42],
            "FGA": [80, 80, 80, 80],
            "FG_PCT": [500.0, 47.5, 47.5, 525.0],  # 500 -> /1000, 47.5 -> /100
            "FG3M": [10, 12, 12, 10],
            "FG3A": [0, 30, 30, 25],  # FG3M > FG3A proposital na linha 0
            "FG3_PCT": [0.0, 400.0, 400.0, 400.0],
            "FTM": [10, 10, 10, 10],
            "FTA": [12, 10, 10, 12],
            "FT_PCT": [833.0, 1.0, 1.0, 833.0],
            "OREB": [10, 10, 10, 8],
            "DREB": [30, 30, 30, 32],
            "REB": [40, 40, 40, 40],
            "PTS": [100, 98, 98, 104],
        })
        cleaned = clean_data(raw)
        # Duplicata exata removida (4 -> 3), mantendo 2 linhas distintas para GAME_ID=1
        self.assertEqual(len(cleaned), 3)
        self.assertAlmostEqual(cleaned.iloc[0]["FG_PCT"], 0.5, places=3)
        self.assertAlmostEqual(cleaned.iloc[1]["FG_PCT"], 0.475, places=3)

        audit = audit_data_quality(raw, cleaned)
        self.assertEqual(audit["duplicates"]["exact_duplicates"], 1)
        self.assertEqual(audit["duplicates"]["shared_game_id_rows"], 1)
        fg3_rule = next(r for r in audit["domain_rules"] if r["rule"] == "FG3M ≤ FG3A")
        self.assertEqual(fg3_rule["violations"], 1)

        # Base real: 0 violacoes de dominio, 0 duplicidades exatas, 29 entradas enriquecidas
        real_raw = load_raw_dataset()
        real_clean = load_dataset()
        real_audit = audit_data_quality(real_raw, real_clean)
        self.assertTrue(all(r["violations"] == 0 for r in real_audit["domain_rules"]))
        self.assertEqual(real_audit["duplicates"]["exact_duplicates"], 0)
        self.assertEqual(real_audit["duplicates"]["key_duplicates"], 0)
        self.assertEqual(len(real_audit["column_audit"]), 29)
        self.assertEqual(len(real_audit["treatment_policy"]), 6)

        disp = format_df_for_display(real_clean.head(2))
        self.assertRegex(disp.iloc[0]["GAME_DATE"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertTrue(RAW_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
