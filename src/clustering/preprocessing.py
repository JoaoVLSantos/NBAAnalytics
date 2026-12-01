"""
preprocessing.py
================
Preparação de matrizes de características para clustering nas duas estratégias:
    * scope="selected_teams" (Partes 1 e 2): partidas individuais dos times selecionados.
    * scope="all_teams"      (Parte 3):      perfil médio agregado dos 30 times do dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_GROUP_TEAMS
from src.data_prep import TARGET_VARS, TEAM_COL


@dataclass(frozen=True)
class PreparedClusteringData:
    """Estrutura imutável com os dados prontos para qualquer algoritmo de clustering."""

    scope: str
    selected_teams: list[str]
    features: list[str]
    work_df: pd.DataFrame
    X_raw: np.ndarray
    X_scaled: np.ndarray
    scaler_means: dict[str, float]
    scaler_stds: dict[str, float]


def prepare_clustering_data(
    df: pd.DataFrame,
    *,
    scope: str = "selected_teams",
    teams: list[str] | None = None,
    features: list[str] | None = None,
) -> PreparedClusteringData:
    """Filtra/agrega o dataset e aplica padronização Z-Score (StandardScaler)."""
    feature_cols = [c for c in (features or TARGET_VARS) if c in df.columns]
    if len(feature_cols) < 2:
        raise ValueError("São necessárias pelo menos 2 variáveis numéricas para clustering.")

    available_teams = sorted(df[TEAM_COL].dropna().unique().tolist())

    if scope == "all_teams":
        # Parte 3: agregação por franquia (perfil estatístico médio de cada um dos 30 times)
        numeric_df = df[[TEAM_COL] + feature_cols].copy()
        for col in feature_cols:
            numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce")
        grouped = (
            numeric_df.groupby(TEAM_COL, as_index=False)[feature_cols]
            .mean()
            .sort_values(TEAM_COL)
            .reset_index(drop=True)
        )
        # Adiciona contagem de jogos e vitórias/média de pontos quando disponível
        game_counts = df.groupby(TEAM_COL).size().rename("N_GAMES").reset_index()
        work_df = grouped.merge(game_counts, on=TEAM_COL, how="left")
        if "TEAM_NAME" in df.columns:
            team_names = df[[TEAM_COL, "TEAM_NAME"]].drop_duplicates(subset=[TEAM_COL])
            work_df = work_df.merge(team_names, on=TEAM_COL, how="left")
        chosen_teams = available_teams
    else:
        # Partes 1 e 2: partidas individuais dos times selecionados pelo grupo/usuário
        chosen_teams = [t for t in (teams or list(DEFAULT_GROUP_TEAMS)) if t in available_teams]
        if not chosen_teams:
            chosen_teams = [t for t in DEFAULT_GROUP_TEAMS if t in available_teams] or available_teams[:3]

        subset = df[df[TEAM_COL].isin(chosen_teams)].copy()
        for col in feature_cols:
            subset[col] = pd.to_numeric(subset[col], errors="coerce")
        work_df = subset.dropna(subset=feature_cols).reset_index(drop=True)
        if "GAME_DATE" in work_df.columns:
            work_df = work_df.sort_values("GAME_DATE").reset_index(drop=True)

    X_raw = work_df[feature_cols].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    scaler_means = {col: round(float(m), 2) for col, m in zip(feature_cols, scaler.mean_)}
    scaler_stds = {col: round(float(s), 2) for col, s in zip(feature_cols, scaler.scale_)}

    return PreparedClusteringData(
        scope=scope,
        selected_teams=chosen_teams,
        features=feature_cols,
        work_df=work_df,
        X_raw=X_raw,
        X_scaled=X_scaled,
        scaler_means=scaler_means,
        scaler_stds=scaler_stds,
    )

