"""
data_prep.py
============
Fachada pública compatível de pré-processamento, esquema e auditoria dos dados.

Módulos internos coesos (todos ≤ 500 linhas):
    * `src/data_schema.py`   — caminhos, constantes de domínio e `DATA_DICTIONARY`.
    * `src/data_cleaning.py` — limpeza tipada (`GAME_DATE`, `WL`, `*_PCT`), formatação e I/O.
    * `src/data_audit.py`    — auditoria temporal, consistência cruzada e política em 6 etapas.
"""

from __future__ import annotations

from .data_audit import audit_data_quality, get_temporal_summary
from .data_cleaning import (
    build_processed_dataset,
    clean_data,
    clean_percentage_series,
    format_df_for_display,
    load_dataset,
    load_raw_dataset,
    parse_wl_series,
)
from .data_schema import (
    AUX_METADATA_COLS,
    BASE_DIR,
    CATEGORICAL_COLS,
    COUNT_VARS,
    DATA_DICTIONARY,
    ID_COLS,
    PCT_RELATIONS,
    PCT_TOLERANCE,
    PCT_VARS,
    PROCESSED_PATH,
    RAW_DIR,
    RAW_PATH,
    SIGNED_NUMERIC_VARS,
    TARGET_VARS,
    TEAM_COL,
    TEMPORAL_COLS,
)

__all__ = [
    "AUX_METADATA_COLS",
    "BASE_DIR",
    "CATEGORICAL_COLS",
    "COUNT_VARS",
    "DATA_DICTIONARY",
    "ID_COLS",
    "PCT_RELATIONS",
    "PCT_TOLERANCE",
    "PCT_VARS",
    "PROCESSED_PATH",
    "RAW_DIR",
    "RAW_PATH",
    "SIGNED_NUMERIC_VARS",
    "TARGET_VARS",
    "TEAM_COL",
    "TEMPORAL_COLS",
    "audit_data_quality",
    "build_processed_dataset",
    "clean_data",
    "clean_percentage_series",
    "format_df_for_display",
    "get_temporal_summary",
    "load_dataset",
    "load_raw_dataset",
    "parse_wl_series",
]

if __name__ == "__main__":
    build_processed_dataset()
