"""
data_audit.py
=============
Auditoria centralizada de qualidade dos dados: janela temporal (`GAME_DATE`),
consistência de `WL` contra `W`/`L`, duplicidade por chave `(GAME_ID, TEAM_ID)`,
regras de domínio do basquete e balanço de valores especiais por coluna.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .data_cleaning import clean_percentage_series, parse_wl_series
from .data_schema import (
    COUNT_VARS,
    DATA_DICTIONARY,
    PCT_RELATIONS,
    PCT_TOLERANCE,
    PCT_VARS,
    SIGNED_NUMERIC_VARS,
    TEAM_COL,
)


def get_temporal_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict[str, Any]:
    """Sumariza o tratamento de GAME_DATE (datas válidas, inválidas e intervalo temporal)."""
    raw_norm = raw_df.copy()
    raw_norm.columns = [str(c).strip().upper().replace(" ", "_") for c in raw_norm.columns]

    n_total = len(clean_df)
    if "GAME_DATE" not in clean_df.columns:
        return {"present": False, "n_total": n_total, "n_valid": 0, "n_invalid": 0}

    raw_col = raw_norm["GAME_DATE"] if "GAME_DATE" in raw_norm.columns else pd.Series([], dtype=object)
    raw_parsed = pd.to_datetime(raw_col, errors="coerce") if not raw_col.empty else pd.Series([], dtype="datetime64[ns]")
    invalid_mask = raw_parsed.isna() & raw_col.notna() if not raw_col.empty else pd.Series([], dtype=bool)
    invalid_examples = raw_col[invalid_mask].astype(str).head(5).tolist() if not raw_col.empty else []

    valid_dates = clean_df["GAME_DATE"].dropna()
    return {
        "present": True,
        "dtype": str(clean_df["GAME_DATE"].dtype),
        "n_total": n_total,
        "n_valid": int(valid_dates.shape[0]),
        "n_invalid": int(invalid_mask.sum()) if not raw_col.empty else int(clean_df["GAME_DATE"].isna().sum()),
        "invalid_examples": invalid_examples,
        "min_date": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else "—",
        "max_date": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else "—",
        "is_sorted": bool(valid_dates.is_monotonic_increasing) if not valid_dates.empty else True,
    }


def _check_sequential_wl(df: pd.DataFrame) -> int:
    """Verifica consistência entre variações sequenciais de W/L e WL por franquia."""
    req = {"GAME_DATE", "W", "L", "WL"}
    team_key = "TEAM_ID" if "TEAM_ID" in df.columns else TEAM_COL
    if not req.issubset(df.columns) or team_key not in df.columns:
        return 0

    work = df.dropna(subset=["GAME_DATE", "W", "L", "WL", team_key]).sort_values([team_key, "GAME_DATE"])
    mismatches = 0
    for _, grp in work.groupby(team_key):
        dw = grp["W"].diff()
        dl = grp["L"].diff()
        wl_num = grp["WL"].astype(float)
        step1 = (dw + dl) == 1
        bad = step1 & ((dw != wl_num) | (dl != (1.0 - wl_num)))
        mismatches += int(bad.sum())
        if not grp.empty:
            first = grp.iloc[0]
            if (first["W"] + first["L"]) == 1 and (float(first["W"]) != float(first["WL"])):
                mismatches += 1
    return mismatches


def audit_data_quality(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict[str, Any]:
    """Auditoria completa de duplicidades, domínio, datas, WL, escalas e valores especiais."""
    raw_norm = raw_df.copy()
    raw_norm.columns = [str(c).strip().upper().replace(" ", "_") for c in raw_norm.columns]
    for col in raw_norm.select_dtypes(include=["object", "string"]).columns:
        raw_norm[col] = raw_norm[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # 1. Duplicidades
    exact_duplicates = int(raw_norm.duplicated().sum())
    dedup_raw = raw_norm.drop_duplicates().reset_index(drop=True)
    key_cols = [c for c in ("GAME_ID", "TEAM_ID") if c in dedup_raw.columns]
    key_duplicates = int(dedup_raw.duplicated(subset=key_cols).sum()) if len(key_cols) == 2 else 0
    unique_game_ids = int(dedup_raw["GAME_ID"].nunique()) if "GAME_ID" in dedup_raw.columns else 0
    shared_game_rows = int(len(dedup_raw) - unique_game_ids) if unique_game_ids else 0

    duplicates_info = {
        "exact_duplicates": exact_duplicates,
        "key_cols": " + ".join(key_cols) if key_cols else "—",
        "key_duplicates": key_duplicates,
        "unique_game_ids": unique_game_ids,
        "total_rows": int(len(dedup_raw)),
        "shared_game_id_rows": shared_game_rows,
        "explanation": (
            "Cada partida (GAME_ID) possui 2 observações legítimas (uma por equipe participante). "
            "Portanto, apenas linhas integralmente duplicadas são removidas; a chave única da unidade "
            "de análise é (GAME_ID, TEAM_ID)."
        ),
    }

    # 2. Auditoria temporal e WL
    temporal_info = get_temporal_summary(raw_df, clean_df)
    if "WL" in raw_norm.columns:
        _, wl_parse_stats = parse_wl_series(raw_norm["WL"])
    else:
        wl_parse_stats = {"valid_numeric": 0, "converted_from_text": 0, "invalid_count": 0}
    wl_seq_mismatches = _check_sequential_wl(clean_df)
    wl_audit = {
        **wl_parse_stats,
        "sequential_mismatches": wl_seq_mismatches,
        "dtype": str(clean_df["WL"].dtype) if "WL" in clean_df.columns else "—",
    }

    # 3. Escalas percentuais
    pct_audit: list[dict[str, Any]] = []
    pct_invalid_by_col: dict[str, int] = {}
    pct_corr_by_col: dict[str, int] = {}
    pct_pres_by_col: dict[str, int] = {}

    for pct_col in PCT_VARS:
        if pct_col not in raw_norm.columns:
            continue
        if pct_col in PCT_RELATIONS:
            num_c, den_c = PCT_RELATIONS[pct_col]
            num_s = pd.to_numeric(raw_norm[num_c], errors="coerce") if num_c in raw_norm.columns else None
            den_s = pd.to_numeric(raw_norm[den_c], errors="coerce") if den_c in raw_norm.columns else None
            formula_txt = f"{num_c} / {den_c}"
        elif pct_col == "W_PCT" and {"W", "L"}.issubset(raw_norm.columns):
            w_s = pd.to_numeric(raw_norm["W"], errors="coerce")
            l_s = pd.to_numeric(raw_norm["L"], errors="coerce")
            num_s = w_s
            den_s = w_s + l_s
            formula_txt = "W / (W + L)"
        else:
            num_s = den_s = None
            formula_txt = "Intervalo [0, 1]"

        _, pstats = clean_percentage_series(raw_norm[pct_col], num_s, den_s)
        total_corr = pstats["corrected_1000"] + pstats["corrected_100"]
        pct_corr_by_col[pct_col] = total_corr
        pct_invalid_by_col[pct_col] = pstats["unrecoverable"]
        pct_pres_by_col[pct_col] = pstats["preserved"]
        pct_audit.append({
            "column": pct_col,
            "label": DATA_DICTIONARY.get(pct_col, {}).get("label", pct_col),
            "formula": formula_txt,
            "preserved": pstats["preserved"],
            "corrected_1000": pstats["corrected_1000"],
            "corrected_100": pstats["corrected_100"],
            "total_corrected": total_corr,
            "zero_denom": pstats["zero_denom"],
            "unrecoverable": pstats["unrecoverable"],
            "pct_corrected": round(total_corr / (pstats["total"] or 1) * 100, 1),
            "examples": pstats["examples"],
        })

    # 4. Regras de domínio esportivo e consistência cruzada
    domain_rules: list[dict[str, Any]] = []

    def _add_rule(name: str, mask_violation: pd.Series | int, note: str) -> None:
        v_count = int(mask_violation.sum()) if isinstance(mask_violation, pd.Series) else int(mask_violation)
        domain_rules.append({
            "rule": name,
            "violations": v_count,
            "status": "OK" if v_count == 0 else "Alerta",
            "note": note,
        })

    if {"FGM", "FGA"}.issubset(clean_df.columns):
        _add_rule("FGM ≤ FGA", clean_df["FGM"] > clean_df["FGA"], "Arremessos convertidos não podem exceder tentados.")
    if {"FG3M", "FG3A"}.issubset(clean_df.columns):
        _add_rule("FG3M ≤ FG3A", clean_df["FG3M"] > clean_df["FG3A"], "Cestas de 3 pontos convertidas não podem exceder tentadas.")
    if {"FTM", "FTA"}.issubset(clean_df.columns):
        _add_rule("FTM ≤ FTA", clean_df["FTM"] > clean_df["FTA"], "Lances livres convertidos não podem exceder tentados.")
    if {"FG3M", "FGM"}.issubset(clean_df.columns):
        _add_rule("FG3M ≤ FGM", clean_df["FG3M"] > clean_df["FGM"], "Cestas de 3 pontos convertidas são subconjunto de FGM.")
    if {"FG3A", "FGA"}.issubset(clean_df.columns):
        _add_rule("FG3A ≤ FGA", clean_df["FG3A"] > clean_df["FGA"], "Cestas de 3 pontos tentadas são subconjunto de FGA.")
    if {"REB", "OREB", "DREB"}.issubset(clean_df.columns):
        _add_rule("REB = OREB + DREB", clean_df["REB"] != (clean_df["OREB"] + clean_df["DREB"]), "Rebotes totais devem igualar ofensivos + defensivos.")
    if {"PTS", "FGM", "FG3M", "FTM"}.issubset(clean_df.columns):
        pts_expected = 2 * clean_df["FGM"] + clean_df["FG3M"] + clean_df["FTM"]
        _add_rule("PTS = 2·FGM + FG3M + FTM", clean_df["PTS"] != pts_expected, "Identidade exata de pontuação no basquete.")
    _add_rule("Consistência sequencial W/L vs WL", wl_seq_mismatches, "Em jogos consecutivos de uma equipe, ΔW = WL e ΔL = 1 − WL.")
    if temporal_info["present"]:
        _add_rule("Validade de GAME_DATE", temporal_info["n_invalid"], "Datas parseáveis para datetime64[ns].")

    # 5. Auditoria detalhada por coluna (valores especiais)
    column_audit: list[dict[str, Any]] = []
    for col in clean_df.columns:
        meta = DATA_DICTIONARY.get(col, {})
        clean_s = clean_df[col]
        raw_s = raw_norm[col] if col in raw_norm.columns else pd.Series([pd.NA] * len(clean_df))
        total = int(len(clean_s))
        missing_clean = int(clean_s.isna().sum())

        zeros: int | None = None
        negatives: int | None = None
        out_of_domain = 0
        corrected = 0
        removed = exact_duplicates

        if col == "GAME_DATE":
            out_of_domain = temporal_info["n_invalid"]
            corrected = int(temporal_info["n_valid"])
            preserved = int(temporal_info["n_valid"])
            rule = "pd.to_datetime(errors='coerce')"
        elif col == "WL":
            out_of_domain = wl_parse_stats["invalid_count"]
            corrected = wl_parse_stats["converted_from_text"]
            preserved = wl_parse_stats["valid_numeric"]
            rule = "Domínio binário {0, 1}; aceita W/L"
        elif col in PCT_VARS:
            raw_num_s = pd.to_numeric(raw_s, errors="coerce") if col in raw_norm.columns else pd.Series([], dtype=float)
            zeros = int((clean_s == 0).sum())
            negatives = int((raw_num_s < 0).sum()) if not raw_num_s.empty else 0
            corrected = pct_corr_by_col.get(col, 0)
            out_of_domain = pct_invalid_by_col.get(col, 0)
            preserved = pct_pres_by_col.get(col, total - missing_clean - corrected)
            rule = f"[0, 1] validado contra razão (tol={PCT_TOLERANCE})"
        elif col in COUNT_VARS or col == "MIN":
            raw_num_s = pd.to_numeric(raw_s, errors="coerce") if col in raw_norm.columns else clean_s
            zeros = int((clean_s == 0).sum())
            negatives = int((raw_num_s < 0).sum()) if not raw_num_s.empty else 0
            out_of_domain = negatives + (int(raw_num_s.isna().sum() - raw_s.isna().sum()) if col in raw_norm.columns else 0)
            preserved = int((clean_s.notna()).sum())
            rule = "Não negativo (≥ 0); zeros esportivos preservados"
        elif col in SIGNED_NUMERIC_VARS:
            zeros = int((clean_s == 0).sum())
            negatives = int((clean_s < 0).sum())
            preserved = int((clean_s.notna()).sum())
            rule = "Numérica com sinal permitido"
        else:
            preserved = int((clean_s.notna()).sum())
            corrected = 1 if col == TEAM_COL and TEAM_COL not in raw_norm.columns else 0
            rule = meta.get("domain", "Texto / Identificador não nulo")

        column_audit.append({
            "column": col,
            "orig_name": meta.get("orig_name", col),
            "label": meta.get("label", col),
            "stat_type": meta.get("type", "—"),
            "dtype_raw": str(raw_s.dtype) if col in raw_norm.columns else "— (derivada)",
            "dtype_clean": str(clean_s.dtype),
            "role": meta.get("role", "—"),
            "total": total,
            "missing": missing_clean,
            "zeros": zeros,
            "negatives": negatives,
            "out_of_domain": out_of_domain,
            "inconsistent": out_of_domain + corrected,
            "corrected": corrected,
            "preserved": preserved,
            "removed": removed,
            "rule": rule,
        })

    treatment_policy = [
        {
            "step": "1. Identificação",
            "desc": "Verificação de datas inválidas, duplicidades exatas vs. chaves (GAME_ID, TEAM_ID), sinais, zeros, escalas e identidades do basquete.",
        },
        {
            "step": "2. Correção Validada",
            "desc": f"Normalização de escalas percentuais (÷1000 ou ÷100) apenas quando compatível com a razão num/den dentro de tol = {PCT_TOLERANCE}, e conversão defensiva de WL.",
        },
        {
            "step": "3. Inconsistentes → Ausentes",
            "desc": "Valores negativos em contagens, percentuais fora de [0, 1] incompatíveis e datas inválidas passam a NaN/NaT (sem estimativa arbitrária).",
        },
        {
            "step": "4. Imputação",
            "desc": "Não executada no pré-processamento; reservada à análise diagnóstica de mecanismos em missing_analysis.py.",
        },
        {
            "step": "5. Exclusão de Registros",
            "desc": "Somente linhas integralmente duplicadas são removidas; duas linhas com mesmo GAME_ID (uma por equipe) são preservadas.",
        },
        {
            "step": "6. Preservação de Legítimos",
            "desc": "Zeros esportivos reais (ex.: 0 tocos ou 0 roubos), negativos válidos (ex.: PLUS_MINUS) e desempenhos extremos são mantidos intactos.",
        },
    ]

    return {
        "temporal": temporal_info,
        "wl_audit": wl_audit,
        "duplicates": duplicates_info,
        "percentage_audit": pct_audit,
        "domain_rules": domain_rules,
        "column_audit": column_audit,
        "treatment_policy": treatment_policy,
    }
