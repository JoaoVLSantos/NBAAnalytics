"""
data_store.py
=============
Camada de acesso e cache *lazy* aos dados e sumários pré-computados.

Evita cálculos pesados durante o `import` da aplicação (melhorando o cold start
em ambientes serverless como a Vercel e facilitando testes isolados).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
import json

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
from src.feature_selection import (
    AnalysisConfig,
    P3_QUANTITATIVE_TARGETS,
    PreparedFeatureSelectionData,
    build_analysis_config,
    prepare_feature_selection_data,
)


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


@lru_cache(maxsize=1)
def get_dataset_signature() -> str:
    """Identidade determinística (SHA-256 parcial) do dataset tratado em disco."""
    if PROCESSED_PATH.exists():
        digest = hashlib.sha256(PROCESSED_PATH.read_bytes()).hexdigest()
        return digest[:16]
    df = get_clean_df()
    return f"mem-{len(df)}x{len(df.columns)}"


@lru_cache(maxsize=1)
def get_fs_targets() -> list[str]:
    """Lista ordenada dos 18 alvos quantitativos disponíveis para o Projeto 3."""
    df = get_clean_df()
    return [col for col in P3_QUANTITATIVE_TARGETS if col in df.columns]


def _team_raw_games_signature(df: pd.DataFrame, team: str) -> str:
    """Assinatura das partidas da equipe para invalidar cache se linhas mudarem."""
    sub = df.loc[df[TEAM_COL] == team, ["GAME_DATE", "GAME_ID"]].copy()
    sub = sub.sort_values(["GAME_DATE", "GAME_ID"], kind="mergesort")
    payload = "|".join(f"{d}:{g}" for d, g in zip(sub["GAME_DATE"].astype(str), sub["GAME_ID"].astype(str)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=32)
def _cached_fs_prepared_inner(
    dataset_signature: str,
    methodology_version: str,
    team: str,
    target: str,
    scope: str,
    temporal_transform: str,
    feature_pool: str,
    align_common_dates: bool,
    test_ratio_key: float,
    n_expanding_splits: int,
    val_block_size: int,
    min_train_obs: int,
    min_ols_df_res: int,
    method: str | None,
    hyperparams_json: str,
    random_state: int,
    raw_game_ids_signature: str,
) -> PreparedFeatureSelectionData:
    """Executa preparação em cache sem incluir parâmetros puramente visuais como `display_top_k`."""
    df = get_clean_df()
    cfg = build_analysis_config(
        team=team,
        target=target,
        scope=scope,
        temporal_transform=temporal_transform,
        feature_pool=feature_pool,
        align_common_dates=align_common_dates,
        available_teams=get_teams(),
        test_ratio=test_ratio_key,
        n_expanding_splits=n_expanding_splits,
        val_block_size=val_block_size,
        min_train_obs=min_train_obs,
        min_ols_df_res=min_ols_df_res,
        hyperparams=json.loads(hyperparams_json) if hyperparams_json else {},
        random_state=random_state,
    )
    if method is not None or methodology_version != cfg.methodology_version:
        cfg = replace(cfg, method=method, methodology_version=methodology_version)
    return prepare_feature_selection_data(df, cfg, dataset_signature=dataset_signature)


def get_cached_fs_prepared(
    config: AnalysisConfig | None = None,
    *,
    team: str = "BOS",
    target: str = "PTS",
    scope: str = "temporal",
    temporal_transform: str | None = None,
    feature_pool: str = "parsimonious",
    align_common_dates: bool = False,
    display_top_k: int | None = None,
) -> PreparedFeatureSelectionData:
    """
    Devolve `PreparedFeatureSelectionData` via cache limitado por chave analítica
    (excluindo `display_top_k`), sempre retornando cópia profunda isolada contra mutação.
    """
    resolved = (
        config
        if config is not None
        else build_analysis_config(
            team=team,
            target=target,
            scope=scope,
            temporal_transform=temporal_transform,
            feature_pool=feature_pool,
            align_common_dates=align_common_dates,
            available_teams=get_teams(),
            display_top_k=display_top_k,
        )
    )
    df = get_clean_df()
    ds_sig = get_dataset_signature()
    raw_gids_sig = _team_raw_games_signature(df, resolved.team)
    cache_key = resolved.analytical_cache_key(ds_sig, raw_gids_sig)

    cached = _cached_fs_prepared_inner(*cache_key)
    isolated = cached.copy()
    if resolved.display_top_k != isolated.requested_config.display_top_k:
        isolated = replace(
            isolated,
            requested_config=replace(isolated.requested_config, display_top_k=resolved.display_top_k),
            effective_config=replace(isolated.effective_config, display_top_k=resolved.display_top_k),
        )
    return isolated


get_cached_fs_prepared.cache_info = _cached_fs_prepared_inner.cache_info  # type: ignore[attr-defined]
get_cached_fs_prepared.cache_clear = _cached_fs_prepared_inner.cache_clear  # type: ignore[attr-defined]
