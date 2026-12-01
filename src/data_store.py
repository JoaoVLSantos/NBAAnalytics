"""
data_store.py
=============
Camada de acesso e cache *lazy* aos dados e sumários pré-computados.

Evita cálculos pesados durante o `import` da aplicação (melhorando o cold start
em ambientes serverless como a Vercel e facilitando testes isolados).
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.data_prep import (
    DATA_DICTIONARY,
    PROCESSED_PATH,
    TARGET_VARS,
    TEAM_COL,
    load_dataset,
    load_raw_dataset,
)
from src.outlier_detection import summarize_columns_inconsistencies_and_outliers


@lru_cache(maxsize=1)
def get_raw_df() -> pd.DataFrame:
    """Carrega e mantém em cache o dataset bruto original."""
    return load_raw_dataset()


@lru_cache(maxsize=1)
def get_clean_df() -> pd.DataFrame:
    """Carrega e mantém em cache o dataset tratado."""
    return load_dataset(PROCESSED_PATH)


@lru_cache(maxsize=1)
def get_target_variables() -> list[str]:
    """Lista as variáveis-alvo disponíveis no dataset tratado."""
    df = get_clean_df()
    return [v for v in TARGET_VARS if v in df.columns]


@lru_cache(maxsize=1)
def get_teams() -> list[str]:
    """Lista ordenada de todas as siglas de times presentes no dataset."""
    df = get_clean_df()
    return sorted(df[TEAM_COL].dropna().unique().tolist())


@lru_cache(maxsize=1)
def get_column_outlier_summary() -> list[dict]:
    """Resumo por coluna de inconsistências e outliers (calculado sob demanda)."""
    return summarize_columns_inconsistencies_and_outliers(
        get_raw_df(), get_clean_df(), DATA_DICTIONARY
    )


@lru_cache(maxsize=1)
def get_quantitative_variables() -> list[str]:
    """Lista ordenada de variáveis quantitativas para análise."""
    target_vars = get_target_variables()
    summary = get_column_outlier_summary()
    return target_vars + [
        r["column"]
        for r in summary
        if r["is_quantitative"] and r["column"] not in target_vars
    ]

