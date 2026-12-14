"""
little_test.py
==============
Teste MCAR de Little (Little, R. J. A., 1988, JASA 83(404), 1198–1202)
com estimação formal de média e covariância via algoritmo EM iterativo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ._em import estimate_em_moments

LITTLE_TEST_GUIDE: dict[str, str] = {
    "id": "little",
    "module": "little_test.py",
    "name": "Teste de Little (Little's MCAR Test, 1988)",
    "reference": "Little, R. J. A. (1988). A test of missing completely at random for multivariate data with missing values. JASA, 83(404), 1198–1202.",
    "hypothesis": r"\(H_0: \text{Os dados são MCAR} \quad\text{vs.}\quad H_1: \text{Os dados não são MCAR (MAR ou MNAR)}\)",
    "how_to_use": (
        "Estima o vetor global de médias μ̂ e a matriz de covariância Σ̂ pelo algoritmo iterativo EM "
        "(Expectation-Maximization) sob normalidade multivariada, agrupa as observações por padrão de ausência "
        "e calcula a soma ponderada das distâncias de Mahalanobis d² = ∑ n_j (ȳ_oj − μ̂_oj)ᵀ Σ̂_oj⁻¹ (ȳ_oj − μ̂_oj) ~ χ²_df, "
        "com graus de liberdade df = (∑ p_j) − p."
    ),
    "why_use": (
        "Fornece um teste global único para a matriz multivariada inteira. Limitações: assume normalidade "
        "multivariada, detecta apenas desvios nas médias entre padrões (não em covariâncias), e a não rejeição "
        "de H₀ não comprova MCAR isoladamente (pode refletir baixo poder estatístico)."
    ),
}


def _not_applicable(reason: str) -> dict:
    return {
        "applicable": False,
        "status": "not_applicable",
        "statistic": None,
        "df": None,
        "p_value": None,
        "n_patterns": 0,
        "converged": None,
        "n_iter": 0,
        "regularized": False,
        "reason": reason,
        "decision": f"Teste não aplicável — {reason}",
    }


def littles_mcar_test(df: pd.DataFrame, cols: list[str]) -> dict:
    """Calcula o Teste MCAR de Little (1988) via EM iterativo sobre `cols`."""
    data = df[cols].apply(pd.to_numeric, errors="coerce")
    total_missing = int(data.isna().sum().sum())
    if total_missing == 0:
        return _not_applicable("não foram identificados valores ausentes no recorte analisado.")

    em = estimate_em_moments(data, cols, tol=1e-6, max_iter=200)
    if not em.applicable or em.mu is None or em.cov is None:
        return _not_applicable(em.reason)

    sub = data[em.valid_cols]
    sub = sub.loc[sub.notna().any(axis=1)]
    p = len(em.valid_cols)

    patterns = sub.notna()
    pattern_keys = patterns.apply(lambda r: tuple(r.values), axis=1)

    d2 = 0.0
    total_pj = 0
    n_patterns = 0
    used_pinv = em.regularized

    for pattern, group in sub.groupby(pattern_keys):
        obs_idx = [i for i, is_obs in enumerate(pattern) if is_obs]
        if not obs_idx:
            continue
        obs_cols = [em.valid_cols[i] for i in obs_idx]
        n_j = len(group)
        n_patterns += 1
        total_pj += len(obs_idx)

        y_bar_j = group[obs_cols].mean().to_numpy(dtype=float)
        mu_oj = em.mu[obs_idx]
        diff = y_bar_j - mu_oj
        sub_cov = em.cov[np.ix_(obs_idx, obs_idx)]

        try:
            inv_cov = np.linalg.inv(sub_cov)
        except np.linalg.LinAlgError:
            inv_cov = np.linalg.pinv(sub_cov)
            used_pinv = True

        d2 += float(n_j * (diff.T @ inv_cov @ diff))

    if n_patterns < 2:
        return _not_applicable("apenas 1 padrão de observação presente; são necessários ≥ 2 padrões.")

    dof = total_pj - p
    if dof <= 0:
        return _not_applicable(f"graus de liberdade inválidos (df = {dof} ≤ 0).")

    if not em.converged:
        return _not_applicable(f"o algoritmo EM não convergiu em {em.n_iter} iterações (Δ = {em.max_delta:.2e}).")

    p_val = float(1.0 - stats.chi2.cdf(d2, dof))
    reg_note = " (com regularização numérica)" if used_pinv else ""
    decision = (
        f"Rejeita MCAR (d² = {d2:.2f}, df = {dof}, p = {p_val:.4f} < 0,05 → incompatível com MCAR){reg_note}"
        if p_val < 0.05
        else f"Não rejeita MCAR (d² = {d2:.2f}, df = {dof}, p = {p_val:.4f} ≥ 0,05 — não comprova MCAR){reg_note}"
    )

    return {
        "applicable": True,
        "status": "ok",
        "statistic": round(float(d2), 3),
        "df": int(dof),
        "p_value": round(p_val, 4),
        "n_patterns": int(n_patterns),
        "converged": em.converged,
        "n_iter": em.n_iter,
        "regularized": used_pinv,
        "dropped_cols": em.dropped_cols,
        "reason": "",
        "decision": decision,
    }
