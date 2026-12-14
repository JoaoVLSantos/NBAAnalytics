"""
preprocessing.py
================
Preparação de matrizes de características para clustering nas duas estratégias:
    * scope="selected_teams" (Partes 1 e 2): observações equipe-partida dos times selecionados.
    * scope="all_teams"      (Parte 3):      perfil médio agregado das 30 franquias do dataset.

Garante ordem canônica das 7 variáveis, rastreamento explícito de retenção/exclusão,
preservação de identificadores estáveis (`GAME_ID`, `TEAM_ID`) e padronização Z-Score (`ddof = 0`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_GROUP_TEAMS
from src.data_prep import TEAM_COL

from .config import CLUSTERING_VARIABLES, UNIT_LABELS_BY_SCOPE


@dataclass(frozen=True)
class PreparedClusteringData:
    """Estrutura imutável com os dados prontos e metadados de auditoria do pré-processamento."""

    scope: str
    selected_teams: list[str]
    features: list[str]
    work_df: pd.DataFrame
    X_raw: np.ndarray
    X_scaled: np.ndarray
    scaler_means: dict[str, float]
    scaler_stds: dict[str, float]
    unit_of_analysis: str = "observação equipe-partida"
    n_initial: int = 0
    n_valid: int = 0
    n_excluded: int = 0
    exclusion_reasons: dict[str, int] = field(default_factory=dict)
    constant_features: list[str] = field(default_factory=list)
    n_games_min: int | None = None
    n_games_max: int | None = None
    scaling_note: str = (
        "StandardScaler (média 0 e desvio padrão populacional ddof = 0; "
        "convenção distinta da estatística descritiva amostral ddof = 1 do Projeto 1)."
    )
    prep_warnings: list[str] = field(default_factory=list)


def _resolve_features(df: pd.DataFrame, features: list[str] | tuple[str, ...] | None) -> list[str]:
    """Valida as variáveis numéricas respeitando a ordem canônica do Projeto 2."""
    requested = list(features) if features is not None else list(CLUSTERING_VARIABLES)
    if features is None:
        missing_std = [col for col in CLUSTERING_VARIABLES if col not in df.columns]
        if missing_std:
            raise ValueError(
                f"Variáveis obrigatórias de clustering ausentes no dataset: {missing_std}"
            )
    feature_cols = [c for c in requested if c in df.columns]
    if len(feature_cols) < 2:
        raise ValueError("São necessárias pelo menos 2 variáveis numéricas para clustering.")
    return feature_cols


def prepare_clustering_data(
    df: pd.DataFrame,
    *,
    scope: str = "selected_teams",
    teams: list[str] | None = None,
    features: list[str] | None = None,
) -> PreparedClusteringData:
    """Filtra ou agrega o dataset sem descartar silenciosamente dados inválidos e aplica Z-Score."""
    feature_cols = _resolve_features(df, features)
    if TEAM_COL not in df.columns:
        raise ValueError(f"Coluna identificadora de equipe '{TEAM_COL}' ausente.")

    available_teams = sorted(df[TEAM_COL].dropna().unique().tolist())
    prep_warnings: list[str] = []
    exclusion_reasons: dict[str, int] = {"non_finite_or_missing": 0}
    n_games_min: int | None = None
    n_games_max: int | None = None

    if scope == "all_teams":
        selected_teams = available_teams
        cols_keep = [c for c in (TEAM_COL, "TEAM_ID", "TEAM_NAME") if c in df.columns]
        num_df = df[cols_keep + feature_cols].copy()
        for col in feature_cols:
            num_df[col] = pd.to_numeric(num_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        valid_game_mask = num_df[feature_cols].notna().all(axis=1)
        excluded_obs = int((~valid_game_mask).sum())
        if excluded_obs > 0:
            exclusion_reasons["non_finite_or_missing_obs"] = excluded_obs
            prep_warnings.append(f"{excluded_obs} observação(ões) com NaN/Inf ignoradas antes da agregação por equipe.")

        num_valid = num_df.loc[valid_game_mask].copy()
        n_initial = len(available_teams)

        # Agrega primeiro em unidades originais; padroniza depois sobre a matriz de equipes
        grouped = (
            num_valid.groupby(TEAM_COL, as_index=False)[feature_cols]
            .mean()
            .sort_values(TEAM_COL)
            .reset_index(drop=True)
        )
        game_counts = num_valid.groupby(TEAM_COL).size().rename("N_GAMES").reset_index()
        work_df = grouped.merge(game_counts, on=TEAM_COL, how="left")
        for opt_col in ("TEAM_ID", "TEAM_NAME"):
            if opt_col in num_valid.columns:
                meta = num_valid[[TEAM_COL, opt_col]].drop_duplicates(subset=[TEAM_COL])
                work_df = work_df.merge(meta, on=TEAM_COL, how="left")

        if "N_GAMES" in work_df.columns and not work_df.empty:
            n_games_min = int(work_df["N_GAMES"].min())
            n_games_max = int(work_df["N_GAMES"].max())
        n_excluded = max(0, n_initial - len(work_df))
        if len(work_df) <= 30:
            prep_warnings.append(
                f"Modo agregado por franquia (N={len(work_df)}): médias comprimem a variância intra-equipe "
                f"(jogos por equipe entre {n_games_min or 0} e {n_games_max or 0})."
            )
    else:
        scope = "selected_teams"
        selected_teams = [t for t in (teams or []) if t in available_teams]
        if not selected_teams:
            selected_teams = [t for t in DEFAULT_GROUP_TEAMS if t in available_teams] or available_teams[:3]

        filtered = df[df[TEAM_COL].isin(selected_teams)].copy()
        n_initial = len(filtered)
        for col in feature_cols:
            filtered[col] = pd.to_numeric(filtered[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        valid_mask = filtered[feature_cols].notna().all(axis=1)
        n_invalid = int((~valid_mask).sum())
        if n_invalid > 0:
            exclusion_reasons["non_finite_or_missing"] = n_invalid
            prep_warnings.append(
                f"{n_invalid} de {n_initial} linha(s) excluída(s) por valores ausentes ou não finitos nas 7 métricas."
            )
        work_df = filtered.loc[valid_mask].copy()
        sort_cols = [c for c in ("GAME_DATE", "GAME_ID", "TEAM_ID", TEAM_COL) if c in work_df.columns]
        if sort_cols:
            work_df = work_df.sort_values(sort_cols, kind="mergesort")
        work_df = work_df.reset_index(drop=True)
        n_excluded = n_initial - len(work_df)

    if work_df.empty:
        raise ValueError("Nenhuma observação válida restante após o filtro e validação numérica.")

    X_raw = work_df[feature_cols].to_numpy(dtype=float)
    col_stds_raw = np.std(X_raw, axis=0, ddof=0)
    constant_features = [col for col, std_val in zip(feature_cols, col_stds_raw) if float(std_val) <= 1e-12]
    if constant_features:
        prep_warnings.append(
            f"Variável(is) com variância nula detectada(s): {', '.join(constant_features)} (escaladas para 0.0)."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    if not np.all(np.isfinite(X_scaled)):
        raise ValueError("A matriz padronizada contém valores não finitos.")

    scaler_means = {col: round(float(m), 4) for col, m in zip(feature_cols, scaler.mean_)}
    scaler_stds = {col: round(float(s), 4) for col, s in zip(feature_cols, scaler.scale_)}
    unit_info = UNIT_LABELS_BY_SCOPE.get(scope, UNIT_LABELS_BY_SCOPE["selected_teams"])

    if len(work_df) < 3:
        prep_warnings.append(
            f"Amostra muito reduzida (N={len(work_df)}): métricas de separação como Silhouette exigem N >= 3."
        )

    return PreparedClusteringData(
        scope=scope,
        selected_teams=selected_teams,
        features=feature_cols,
        work_df=work_df,
        X_raw=X_raw,
        X_scaled=X_scaled,
        scaler_means=scaler_means,
        scaler_stds=scaler_stds,
        unit_of_analysis=unit_info["singular"],
        n_initial=n_initial,
        n_valid=len(work_df),
        n_excluded=n_excluded,
        exclusion_reasons={k: v for k, v in exclusion_reasons.items() if v > 0},
        constant_features=constant_features,
        n_games_min=n_games_min,
        n_games_max=n_games_max,
        prep_warnings=prep_warnings,
    )
