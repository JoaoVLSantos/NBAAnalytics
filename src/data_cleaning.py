"""
data_cleaning.py
================
Funções puras de limpeza defensiva, conversão tipada de datas/WL/percentuais,
formatação para exibição tabular e rotinas de leitura/gravação do dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data_schema import (
    COUNT_VARS,
    PCT_RELATIONS,
    PCT_TOLERANCE,
    PROCESSED_PATH,
    RAW_DIR,
    RAW_PATH,
    SIGNED_NUMERIC_VARS,
    TARGET_VARS,
    TEAM_COL,
)

logger = logging.getLogger(__name__)


def _find_raw_csv() -> Path | None:
    if RAW_PATH.is_file():
        return RAW_PATH
    if RAW_DIR.is_dir():
        csv_files = sorted(RAW_DIR.glob("*.csv"))
        if csv_files:
            return csv_files[0]
    return None


def _abbreviate_team_name(name: str) -> str:
    """Gera sigla de 3 letras a partir do nome da equipe quando MATCHUP não está presente."""
    words = str(name).strip().split()
    if not words:
        return ""
    if len(words) == 1:
        return words[0][:3].upper()
    if len(words) == 2:
        return (words[0][0] + words[1][:2]).upper()
    return (words[0][0] + words[1][0] + words[2][0]).upper()


def parse_wl_series(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Converte WL de forma defensiva para Int64 anulável (1=Vitória, 0=Derrota)."""
    valid_numeric = 0
    converted_text = 0
    invalid = 0
    parsed: list[Any] = []

    for val in series:
        if pd.isna(val):
            parsed.append(pd.NA)
            continue
        if isinstance(val, (bool, np.bool_)):
            parsed.append(int(val))
            valid_numeric += 1
            continue
        if isinstance(val, (int, float, np.integer, np.floating)):
            if not np.isnan(val) and val in (0, 1, 0.0, 1.0):
                parsed.append(int(val))
                valid_numeric += 1
            else:
                parsed.append(pd.NA)
                invalid += 1
            continue

        text = str(val).strip()
        upper = text.upper()
        if upper == "W":
            parsed.append(1)
            converted_text += 1
        elif upper == "L":
            parsed.append(0)
            converted_text += 1
        elif text in ("1", "1.0"):
            parsed.append(1)
            converted_text += 1
        elif text in ("0", "0.0"):
            parsed.append(0)
            converted_text += 1
        else:
            parsed.append(pd.NA)
            invalid += 1

    return pd.Series(parsed, index=series.index, dtype="Int64"), {
        "valid_numeric": valid_numeric,
        "converted_from_text": converted_text,
        "invalid_count": invalid,
    }


def clean_percentage_series(
    pct_series: pd.Series,
    num_series: pd.Series | None = None,
    den_series: pd.Series | None = None,
    tol: float = PCT_TOLERANCE,
) -> tuple[pd.Series, dict[str, Any]]:
    """Valida e corrige proporções [0, 1] cruzando com num/den quando disponível.

    Escalas testadas para valores > 1:
        1. ÷ 1 000 (formato comum do dataset NBA exportado sem separador decimal, ex.: 506 -> 0.506)
        2. ÷ 100   (formato percentual 0–100, ex.: 50.6 -> 0.506)
    Valores incompatíveis com a razão num/den ou fora de [0, 1] após correção são convertidos em NaN.
    """
    raw_num = pd.to_numeric(pct_series, errors="coerce")
    cleaned = raw_num.copy()

    has_ref = num_series is not None and den_series is not None
    if has_ref:
        n_s = pd.to_numeric(num_series, errors="coerce")
        d_s = pd.to_numeric(den_series, errors="coerce")
        expected = np.where(d_s > 0, n_s / d_s, np.nan)
    else:
        d_s = pd.Series(np.nan, index=pct_series.index)
        expected = np.full(len(pct_series), np.nan)

    stats = {
        "total": int(len(pct_series)),
        "missing_raw": int(pct_series.isna().sum()),
        "preserved": 0,
        "corrected_1000": 0,
        "corrected_100": 0,
        "zero_denom": 0,
        "unrecoverable": 0,
        "tol_used": tol,
        "examples": [],
    }

    for idx_pos, idx in enumerate(pct_series.index):
        val = raw_num.loc[idx]
        if pd.isna(val):
            continue

        exp_val = expected[idx_pos]
        den_val = d_s.iloc[idx_pos] if has_ref else np.nan

        if val < 0:
            cleaned.loc[idx] = np.nan
            stats["unrecoverable"] += 1
            continue

        if has_ref and not pd.isna(den_val) and den_val == 0:
            stats["zero_denom"] += 1
            if val == 0:
                cleaned.loc[idx] = 0.0
                stats["preserved"] += 1
            else:
                cleaned.loc[idx] = np.nan
                stats["unrecoverable"] += 1
            continue

        if 0.0 <= val <= 1.0:
            if not np.isnan(exp_val) and abs(val - exp_val) > tol:
                cleaned.loc[idx] = np.nan
                stats["unrecoverable"] += 1
            else:
                cleaned.loc[idx] = round(float(val), 3)
                stats["preserved"] += 1
            continue

        if not np.isnan(exp_val):
            c1000 = val / 1000.0
            c100 = val / 100.0
            if 0.0 <= c1000 <= 1.0 and abs(c1000 - exp_val) <= tol:
                cleaned.loc[idx] = round(float(c1000), 3)
                stats["corrected_1000"] += 1
                if len(stats["examples"]) < 3:
                    stats["examples"].append({
                        "before": float(val),
                        "after": round(float(c1000), 3),
                        "expected": round(float(exp_val), 3),
                        "rule": "÷ 1 000",
                    })
            elif 0.0 <= c100 <= 1.0 and abs(c100 - exp_val) <= tol:
                cleaned.loc[idx] = round(float(c100), 3)
                stats["corrected_100"] += 1
                if len(stats["examples"]) < 3:
                    stats["examples"].append({
                        "before": float(val),
                        "after": round(float(c100), 3),
                        "expected": round(float(exp_val), 3),
                        "rule": "÷ 100",
                    })
            else:
                cleaned.loc[idx] = np.nan
                stats["unrecoverable"] += 1
        elif val <= 1000.0:
            c1000 = round(float(val / 1000.0), 3)
            cleaned.loc[idx] = c1000
            stats["corrected_1000"] += 1
            if len(stats["examples"]) < 3:
                stats["examples"].append({
                    "before": float(val),
                    "after": c1000,
                    "expected": None,
                    "rule": "÷ 1 000 (sem ref.)",
                })
        else:
            cleaned.loc[idx] = np.nan
            stats["unrecoverable"] += 1

    return cleaned, stats


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline de limpeza idempotente, auditável e com tipagem temporal/categórica rigorosa."""
    out = df.copy()
    out.columns = [str(c).strip().upper().replace(" ", "_") for c in out.columns]
    out = out.drop_duplicates().reset_index(drop=True)

    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    if "GAME_DATE" in out.columns:
        raw_dates = out["GAME_DATE"].copy()
        parsed_dates = pd.to_datetime(raw_dates, errors="coerce")
        n_invalid_dates = int((parsed_dates.isna() & raw_dates.notna()).sum())
        if n_invalid_dates > 0:
            logger.warning(
                "[data_prep] %d registro(s) com GAME_DATE inválida convertidos em NaT.",
                n_invalid_dates,
            )
        out["GAME_DATE"] = parsed_dates

    if TEAM_COL not in out.columns:
        if "MATCHUP" in out.columns:
            out[TEAM_COL] = out["MATCHUP"].astype(str).str.split().str[0]
        elif "TEAM_NAME" in out.columns:
            out[TEAM_COL] = out["TEAM_NAME"].map(_abbreviate_team_name)

    if "WL" in out.columns:
        wl_parsed, wl_info = parse_wl_series(out["WL"])
        if wl_info["invalid_count"] > 0:
            logger.warning(
                "[data_prep] %d valor(es) inválido(s) em WL convertidos em <NA>.",
                wl_info["invalid_count"],
            )
        out["WL"] = wl_parsed

    numeric_nonneg_cols = [c for c in (*COUNT_VARS, "MIN") if c in out.columns]
    for col in numeric_nonneg_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] < 0, col] = np.nan

    for col in [c for c in SIGNED_NUMERIC_VARS if c in out.columns]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for pct_col, (num_col, den_col) in PCT_RELATIONS.items():
        if pct_col in out.columns:
            num_s = out[num_col] if num_col in out.columns else None
            den_s = out[den_col] if den_col in out.columns else None
            out[pct_col], _ = clean_percentage_series(out[pct_col], num_s, den_s)

    if "W_PCT" in out.columns:
        if {"W", "L"}.issubset(out.columns):
            w_plus_l = out["W"] + out["L"]
            out["W_PCT"], _ = clean_percentage_series(out["W_PCT"], out["W"], w_plus_l)
        else:
            out["W_PCT"], _ = clean_percentage_series(out["W_PCT"])

    if "GAME_DATE" in out.columns and out["GAME_DATE"].notna().any():
        sort_cols = ["GAME_DATE"]
        if "GAME_ID" in out.columns:
            sort_cols.append("GAME_ID")
        if TEAM_COL in out.columns:
            sort_cols.append(TEAM_COL)
        out = out.sort_values(sort_cols, kind="mergesort", na_position="last").reset_index(drop=True)

    return out


def format_df_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Formata colunas datetime64 para YYYY-MM-DD e converte NaN/NaT em None para Jinja2."""
    disp = df.copy()
    for col in disp.columns:
        if pd.api.types.is_datetime64_any_dtype(disp[col]):
            disp[col] = disp[col].dt.strftime("%Y-%m-%d")
    return disp.astype(object).where(disp.notna(), None)


def load_raw_dataset() -> pd.DataFrame:
    """Carrega o CSV bruto original de `data/raw/` sem aplicar limpeza."""
    raw_file = _find_raw_csv()
    if raw_file is None:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em {RAW_DIR}")
    return pd.read_csv(raw_file)


def load_dataset(path: Path | str = PROCESSED_PATH) -> pd.DataFrame:
    """Carrega o CSV tratado e aplica `clean_data` para garantir tipos (ex.: GAME_DATE datetime64)."""
    path = Path(path)
    if not path.is_file():
        try:
            build_processed_dataset()
        except OSError:
            df = clean_data(load_raw_dataset())
            logger.info("Dados processados em memória (%d linhas)", len(df))
            return df

    df = clean_data(pd.read_csv(path)) if path.is_file() else clean_data(load_raw_dataset())
    if df.empty:
        raise ValueError(f"O arquivo CSV em {path} está vazio.")
    missing_cols = [c for c in TARGET_VARS + [TEAM_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing_cols}")

    logger.info("Dados carregados de %s (%d linhas)", path, len(df))
    return df


def build_processed_dataset() -> Path:
    """Gera `data/processed/nba_cleaned.csv` a partir do CSV em `data/raw/`."""
    raw_file = _find_raw_csv()
    if raw_file is None:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em {RAW_DIR}")

    raw = pd.read_csv(raw_file)
    print(f"[data_prep] Raw encontrado: {raw_file} ({len(raw)} linhas)")

    cleaned = clean_data(raw)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_PATH, index=False)
    print(f"[data_prep] Processado gravado em {PROCESSED_PATH} ({len(cleaned)} linhas)")
    return PROCESSED_PATH
