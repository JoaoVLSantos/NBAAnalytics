"""
temporal_features.py
====================
Engenharia temporal estritamente causal por equipe para o Projeto 3.

Regras garantidas:
1. Ordenação determinística `(TEAM_ABBREVIATION, GAME_DATE, GAME_ID)` (`mergesort`).
2. Bloqueio conservador de linhas com mesma data no mesmo time (ordem intra-dia
   desconhecida) e de observações futuras cujo histórico dependa dessas linhas.
3. `shift(1)` e `rolling(w, min_periods=w)` executados exclusivamente dentro de cada equipe,
   excluindo a partida-alvo t.
4. Extração sem vazamento de `IS_HOME`, `REST_DAYS`, `W_PCT_HIST` e alinhamento por
   datas-alvo comuns quando solicitado.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_schema import TEAM_COL

from .config import (
    COMMON_ALIGNMENT_LOSS,
    P3_ALL_GAME_METRICS,
    TEMPORAL_TRANSFORM_SPECS,
)
from .contracts import AnalysisConfig


@dataclass(frozen=True)
class TemporalFrameBundle:
    """Saída da engenharia temporal para uma equipe antes do particionamento em splits."""

    frame: pd.DataFrame
    feature_source_dates: pd.DataFrame
    raw_team_rows: int
    n_dropped_structural: int
    ambiguous_intraday_dropped: int
    warnings: tuple[str, ...]


def _parse_is_home(matchup_series: pd.Series) -> pd.Series:
    """Extrai indicador binário de mando pré-jogo de MATCHUP ('vs.' -> 1.0, '@' -> 0.0)."""
    text = matchup_series.astype(str)
    is_vs = text.str.contains("vs.", regex=False)
    is_at = text.str.contains("@", regex=False)
    values = np.where(
        is_vs & ~is_at,
        1.0,
        np.where(is_at & ~is_vs, 0.0, np.nan),
    )
    return pd.Series(values, index=matchup_series.index, dtype=float)


def _compute_blocked_intraday_mask(
    same_day_flags: pd.Series,
    team_series: pd.Series,
    scope: str,
    eff_window: int,
) -> pd.Series:
    """
    Bloqueia observações em datas repetidas (ordem intra-dia desconhecida) e, no
    Escopo B, qualquer observação posterior cujo histórico dependa da data ambígua.
    """
    same_day = same_day_flags.fillna(False).astype(bool)
    if scope == "contemporaneo":
        return same_day

    lag_span = max(int(eff_window), 1)
    shifted_flag = same_day.astype(int).groupby(team_series, sort=False).shift(1, fill_value=0)
    prior_max = (
        shifted_flag.groupby(team_series, sort=False)
        .rolling(lag_span, min_periods=1)
        .max()
        .reset_index(level=0, drop=True)
    )
    prior_ambiguous = prior_max.reindex(same_day.index).fillna(0).gt(0)
    return same_day | prior_ambiguous


def build_temporal_feature_frame(
    df: pd.DataFrame,
    config: AnalysisConfig,
    eligible_features: tuple[str, ...] | list[str],
) -> TemporalFrameBundle:
    """
    Constrói atributos históricos ou contemporâneos de `config.team` sem mutar `df`,
    retornando observações alinhadas e rastreabilidade temporal das origens.
    """
    required_cols = {
        TEAM_COL,
        "TEAM_ID",
        "GAME_ID",
        "GAME_DATE",
        "MATCHUP",
        "W_PCT",
        config.target,
        *P3_ALL_GAME_METRICS,
    }
    missing_cols = sorted(col for col in required_cols if col not in df.columns)
    if missing_cols:
        raise ValueError(f"Dataset incompatível: colunas obrigatórias ausentes: {missing_cols}.")

    work = df.copy(deep=True)
    work["_GAME_DATE_DT"] = pd.to_datetime(work["GAME_DATE"], errors="raise")
    work["_DATE_NORM"] = work["_GAME_DATE_DT"].dt.normalize()
    work["_GAME_ID_NUM"] = pd.to_numeric(work["GAME_ID"], errors="coerce")
    work["_GAME_ID_STR"] = work["GAME_ID"].astype(str)

    # Ordenação estritamente cronológica por equipe; GAME_ID atua apenas como desempate determinístico
    work = work.sort_values(
        [TEAM_COL, "_GAME_DATE_DT", "_GAME_ID_NUM", "_GAME_ID_STR"],
        kind="mergesort",
    ).reset_index(drop=True)

    same_day_counts = work.groupby([TEAM_COL, "_DATE_NORM"])["GAME_ID"].transform("count")
    work["_IS_SAME_DAY_AMBIGUOUS"] = same_day_counts > 1

    tf = config.temporal_transform
    spec = TEMPORAL_TRANSFORM_SPECS[tf]
    window = int(spec["window"])
    eff_window = max(window, COMMON_ALIGNMENT_LOSS if config.align_common_dates else 0, 1 if config.scope == "temporal" else 0)
    work["_BLOCKED_BY_INTRADAY"] = _compute_blocked_intraday_mask(
        work["_IS_SAME_DAY_AMBIGUOUS"],
        work[TEAM_COL],
        config.scope,
        eff_window,
    )

    grp = work.groupby(TEAM_COL, sort=False)
    work["IS_HOME"] = _parse_is_home(work["MATCHUP"])
    work["REST_DAYS"] = grp["_DATE_NORM"].diff().dt.days.astype(float)
    work["W_PCT_HIST"] = grp["W_PCT"].shift(1).astype(float)
    work["_PREV_GAME_DATE"] = grp["_DATE_NORM"].shift(1)

    if config.scope == "temporal":
        suffix = str(spec["suffix"])
        metrics_df = work[list(P3_ALL_GAME_METRICS)].astype(float)
        shifted_df = metrics_df.groupby(work[TEAM_COL], sort=False).shift(1)
        if tf == "lag1":
            transformed_df = shifted_df
        else:
            transformed_df = (
                shifted_df.groupby(work[TEAM_COL], sort=False)
                .rolling(window=window, min_periods=window)
                .mean()
                .reset_index(level=0, drop=True)
            )
        transformed_df.columns = [f"{col}{suffix}" for col in P3_ALL_GAME_METRICS]
        work = pd.concat([work, transformed_df], axis=1)
        work["_HIST_WINDOW_END_DT"] = grp["_DATE_NORM"].shift(1)
        work["_HIST_WINDOW_START_DT"] = grp["_DATE_NORM"].shift(window)
        work["_COMMON_ANCHOR_OK"] = grp["_DATE_NORM"].shift(COMMON_ALIGNMENT_LOSS).notna()
    else:
        for col in P3_ALL_GAME_METRICS:
            work[col] = work[col].astype(float)
        work["_HIST_WINDOW_END_DT"] = work["_DATE_NORM"]
        work["_HIST_WINDOW_START_DT"] = work["_DATE_NORM"]
        work["_COMMON_ANCHOR_OK"] = True

    team_df = work[work[TEAM_COL] == config.team].copy()
    if team_df.empty:
        raise ValueError(f"Equipe '{config.team}' não possui registros no dataset informado.")

    raw_team_rows = int(len(team_df))
    warnings: list[str] = []

    ambig_mask = team_df["_BLOCKED_BY_INTRADAY"].astype(bool)
    ambiguous_intraday_dropped = int(ambig_mask.sum())
    if ambiguous_intraday_dropped > 0:
        dup_dates = sorted(
            team_df.loc[team_df["_IS_SAME_DAY_AMBIGUOUS"], "_DATE_NORM"]
            .dt.strftime("%Y-%m-%d")
            .unique()
            .tolist()
        )
        warnings.append(
            f"Ordem cronológica intra-dia desconhecida na(s) data(s) {dup_dates} para {config.team}: "
            f"{ambiguous_intraday_dropped} observação(ões) bloqueada(s) conservadoramente."
        )

    # Verifica finitude de y e de todos os atributos elegíveis (+ âncora comum se solicitada)
    check_cols = [config.target, *eligible_features]
    finite_mask = pd.Series(True, index=team_df.index)
    for col in check_cols:
        vals = pd.to_numeric(team_df[col], errors="coerce").to_numpy(dtype=float)
        finite_mask &= np.isfinite(vals)

    if config.align_common_dates and config.scope == "temporal":
        finite_mask &= team_df["_COMMON_ANCHOR_OK"].astype(bool)

    usable_mask = (~ambig_mask) & finite_mask
    n_dropped_structural = int((~usable_mask).sum()) - ambiguous_intraday_dropped

    usable = team_df.loc[usable_mask].copy().reset_index(drop=True)
    usable["GAME_DATE"] = usable["_DATE_NORM"].dt.strftime("%Y-%m-%d")

    target_dates_str = usable["_DATE_NORM"].dt.strftime("%Y-%m-%d")
    prev_dates_str = usable["_PREV_GAME_DATE"].dt.strftime("%Y-%m-%d").fillna("—")
    hist_start_str = usable["_HIST_WINDOW_START_DT"].dt.strftime("%Y-%m-%d").fillna("—")
    hist_end_str = usable["_HIST_WINDOW_END_DT"].dt.strftime("%Y-%m-%d").fillna("—")

    if config.scope == "temporal":
        origin_summary = [
            f"hist[{s}..{e}] + rest_prev[{p}] < target[{t}]"
            for s, e, p, t in zip(hist_start_str, hist_end_str, prev_dates_str, target_dates_str)
        ]
    else:
        origin_summary = [
            f"contemp[{t}] (descanso ref [{p}])"
            for p, t in zip(prev_dates_str, target_dates_str)
        ]

    feature_source_dates = pd.DataFrame(
        {
            "GAME_ID": usable["GAME_ID"].astype(int),
            "TARGET_GAME_DATE": target_dates_str,
            "PREGAME_CONTEXT_DATE": target_dates_str,
            "PREV_GAME_DATE": prev_dates_str,
            "HIST_WINDOW_START_DATE": hist_start_str,
            "HIST_WINDOW_END_DATE": hist_end_str,
            "FEATURE_ORIGIN_SUMMARY": origin_summary,
        }
    )

    return TemporalFrameBundle(
        frame=usable,
        feature_source_dates=feature_source_dates,
        raw_team_rows=raw_team_rows,
        n_dropped_structural=max(n_dropped_structural, 0),
        ambiguous_intraday_dropped=ambiguous_intraday_dropped,
        warnings=tuple(warnings),
    )
