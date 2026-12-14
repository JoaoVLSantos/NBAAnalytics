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

from src.config import ALL_TEAMS
from src.data_prep import (
    DATA_DICTIONARY,
    PROCESSED_PATH,
    TARGET_VARS,
    TEAM_COL,
    audit_data_quality,
    load_dataset,
    load_raw_dataset,
)
from src.outlier_detection import summarize_columns_inconsistencies_and_outliers
from src.outlier_service import run_scope_analysis
from src.descriptive_service import build_descriptive_bundle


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
    """Resumo por coluna de inconsistências e outliers 1D (calculado sob demanda)."""
    return summarize_columns_inconsistencies_and_outliers(
        get_raw_df(), get_clean_df(), DATA_DICTIONARY
    )


@lru_cache(maxsize=1)
def get_quality_audit() -> dict:
    """Auditoria completa de qualidade, domínio, datas, WL e escalas (em cache)."""
    return audit_data_quality(get_raw_df(), get_clean_df())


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


@lru_cache(maxsize=32)
def get_cached_outlier_scope(
    team_key: str,
    scope: str,
    variable_key: str,
    active_method: str,
    contamination: float,
    knn_k: int,
    lof_k: int,
    eps: float | None,
    min_samples: int,
) -> dict:
    """Executa e armazena em cache resultados de `/outliers` com chave parametrizada completa."""
    df = get_clean_df()
    target_vars = get_target_variables()
    if team_key == ALL_TEAMS:
        subset = df
    elif "," in team_key:
        team_list = [t.strip() for t in team_key.split(",") if t.strip()]
        subset = df[df[TEAM_COL].isin(team_list)]
    else:
        subset = df[df[TEAM_COL] == team_key]

    return run_scope_analysis(
        subset,
        scope=scope,
        variable=variable_key,
        target_vars=target_vars,
        active_method=active_method,
        contamination=contamination,
        knn_k=knn_k,
        lof_k=lof_k,
        eps=eps,
        min_samples=min_samples,
    )


@lru_cache(maxsize=32)
def get_cached_descriptive_bundle(
    team: str,
    variable: str,
    comp_teams_key: str,
    bar_metric: str,
    z_ref: str,
    zscore_mode: bool,
    iqr_k: float,
) -> dict:
    """Cache completo da análise descritiva parametrizado por equipe, variável, grupo e configuração."""
    df = get_clean_df()
    all_teams = get_teams()
    target_vars = get_target_variables()
    comp_teams = [t for t in comp_teams_key.split(",") if t in all_teams]
    return build_descriptive_bundle(
        df,
        team=team,
        variable=variable,
        comp_teams=comp_teams,
        target_vars=target_vars,
        bar_metric=bar_metric,
        z_ref=z_ref,
        zscore_mode=zscore_mode,
        iqr_k=iqr_k,
    )
