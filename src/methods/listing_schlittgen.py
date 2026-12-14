"""
listing_schlittgen.py
=====================
Teste de Listing & Schlittgen (1998) para comparação de variáveis auxiliares observadas
entre o subgrupo observado (R_j = 1) e o subgrupo ausente (R_j = 0):
    Listing, J., & Schlittgen, R. (1998). Tests if dropouts are missed at random.
    Biometrical Journal, 40(8), 929–935.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

LISTING_SCHLITTGEN_GUIDE: dict[str, str] = {
    "id": "listing_schlittgen",
    "module": "listing_schlittgen.py",
    "name": "Teste de Listing & Schlittgen (LS, 1998)",
    "reference": "Listing, J., & Schlittgen, R. (1998). Tests if dropouts are missed at random. Biometrical Journal, 40(8), 929–935.",
    "hypothesis": r"\(H_0: \mu(Y_k \mid R_j = 1) = \mu(Y_k \mid R_j = 0)\;\forall k \quad\text{vs.}\quad H_1: \text{Médias diferem em alguma } Y_k\)",
    "how_to_use": (
        "Para uma variável alvo Y_j com ausências, cria-se o indicador binário M_j (1 = ausente, 0 = observado) "
        "e compara-se cada variável auxiliar Y_k entre os dois grupos pelo teste t de Welch (sem assumir variâncias iguais), "
        "aplicando correção de Bonferroni para múltiplos testes (p_adj = min(1, m · p_bruto)). "
        "Como análise complementar não-paramétrica, reporta-se também o teste U de Mann-Whitney (que testa "
        "dominância estocástica/distribuição — hipótese distinta do teste de médias)."
    ),
    "why_use": (
        "Identifica exatamente quais variáveis observadas Y_k estão associadas à ausência de Y_j, orientando "
        "a seleção de preditores para imputação múltipla ou modelos de propensão. Limitação: testa associações "
        "marginais par-a-par e não distingue MAR de MNAR."
    ),
}


def _not_applicable(target_col: str, n_mis: int, reason: str) -> dict:
    return {
        "applicable": False,
        "status": "not_applicable",
        "target_col": target_col,
        "n_missing": n_mis,
        "statistic": None,
        "p_value": None,
        "raw_p_value": None,
        "most_associated_col": "—",
        "correction_method": "Bonferroni",
        "details": [],
        "reason": reason,
        "decision": f"Teste não aplicável — {reason}",
    }


def listing_schlittgen_test(df: pd.DataFrame, target_col: str, aux_cols: list[str]) -> dict:
    """Executa comparação Welch t-test (com Bonferroni) + Mann-Whitney complementar para todas as auxiliares."""
    if target_col not in df.columns:
        return _not_applicable(target_col, 0, f"coluna alvo '{target_col}' ausente do DataFrame.")

    is_missing = df[target_col].isna()
    n_mis = int(is_missing.sum())
    n_obs = int((~is_missing).sum())

    if n_mis == 0:
        return _not_applicable(target_col, 0, "não foram identificados valores ausentes no recorte analisado.")
    if n_mis < 2 or n_obs < 2:
        return _not_applicable(
            target_col,
            n_mis,
            f"tamanho insuficiente nos subgrupos de {target_col} (n_ausentes={n_mis}, n_observados={n_obs}; mínimo 2 cada).",
        )

    raw_results: list[dict] = []
    for col in aux_cols:
        if col == target_col or col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        g_obs = s[~is_missing].dropna()
        g_mis = s[is_missing].dropna()
        if len(g_obs) < 2 or len(g_mis) < 2:
            continue
        if float(g_obs.std(ddof=1)) == 0.0 and float(g_mis.std(ddof=1)) == 0.0:
            continue

        t_stat, p_val = stats.ttest_ind(g_obs, g_mis, equal_var=False)
        if np.isnan(t_stat) or np.isnan(p_val):
            continue

        mw_u, mw_p = stats.mannwhitneyu(g_obs, g_mis, alternative="two-sided")
        raw_results.append({
            "aux_col": col,
            "n_obs": int(len(g_obs)),
            "n_mis": int(len(g_mis)),
            "mean_obs": round(float(g_obs.mean()), 2),
            "mean_mis": round(float(g_mis.mean()), 2),
            "t_stat": round(float(t_stat), 3),
            "p_raw": float(p_val),
            "mw_u": round(float(mw_u), 1),
            "mw_p": round(float(mw_p), 4),
        })

    if not raw_results:
        return _not_applicable(target_col, n_mis, "nenhuma variável auxiliar válida com variância positiva disponível.")

    n_tested = len(raw_results)
    for row in raw_results:
        adj_p = min(1.0, row["p_raw"] * n_tested)
        row["p_raw_fmt"] = round(row["p_raw"], 4)
        row["p_adj"] = round(adj_p, 4)

    raw_results.sort(key=lambda r: r["p_raw"])
    top = raw_results[0]
    best_stat = top["t_stat"]
    adj_p = top["p_adj"]
    best_col = top["aux_col"]

    decision = (
        f"Rejeita MCAR (p_adj = {adj_p:.4f} < 0,05 em {best_col}; {n_tested} variáveis via Bonferroni)"
        if adj_p < 0.05
        else f"Não rejeita MCAR (menor p_adj = {adj_p:.4f} ≥ 0,05 em {best_col}; {n_tested} variáveis via Bonferroni)"
    )

    return {
        "applicable": True,
        "status": "ok",
        "target_col": target_col,
        "n_missing": n_mis,
        "statistic": best_stat,
        "p_value": adj_p,
        "raw_p_value": round(top["p_raw"], 4),
        "most_associated_col": best_col,
        "correction_method": f"Bonferroni (m = {n_tested})",
        "details": raw_results,
        "reason": "",
        "decision": decision,
    }
