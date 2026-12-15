"""
jamshidian_jalal.py
===================
Teste de Jamshidian & Jalal (2010) para homogeneidade de covariâncias/distribuições
e normalidade entre padrões de ausência:
    Jamshidian, M., & Jalal, S. (2010). Tests of homoscedasticity, normality, and
    missing completely at random for incomplete multivariate data. Psychometrika, 75(4), 649–674.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ._em import estimate_em_moments

JAMSHIDIAN_TEST_GUIDE: dict[str, str] = {
    "id": "jamshidian",
    "module": "jamshidian_jalal.py",
    "name": "Teste de Jamshidian & Jalal (2010) — Hawkins + Anderson-Darling",
    "reference": "Jamshidian, M., & Jalal, S. (2010). Psychometrika, 75(4), 649–674; Hawkins, D. M. (1981). Technometrics, 23(1), 105–110.",
    "hypothesis": r"\(H_0: \Sigma_1 = \dots = \Sigma_k \text{ e distribuições iguais (MCAR)} \quad\text{vs.}\quad H_1: \text{Padrões diferem (MAR/MNAR)}\)",
    "how_to_use": (
        "1) Agrupa as observações por padrão de ausência (mín. n_g ≥ 6); 2) Imputa valores ausentes de forma "
        "condicional via EM preservando a covariância residual (semente fixa = 42); 3) Aplica a transformação de "
        "Hawkins (1981) baseada em distâncias de Mahalanobis intra-grupo v_ij -> F_ij ~ F(p, n−g−p) -> A_ij = P(F > F_ij); "
        "4) Avalia a homogeneidade não-paramétrica dos A_ij entre os k padrões via Anderson-Darling k-amostras "
        "(com p-valor por permutação) e testa a normalidade/homocedasticidade conjunta de Hawkins."
    ),
    "why_use": (
        "Aproximação metodológica inspirada em Jamshidian & Jalal (2010): supera limitações de testes baseados apenas em média "
        "ao investigar heterogeneidade de dispersão/covariâncias entre padrões. Limitações: por utilizar imputação condicional "
        "única (seed 42) e permutação direta sobre os escores de Hawkins (sem reamostragem bootstrap integral do algoritmo EM "
        "como no pacote original MissMech), contagens discretas assimétricas (ex.: BLK, STL) podem apresentar taxa de rejeição "
        "inflacionada sob MCAR (~33% em simulação) e baixo poder quando MAR atua somente em deslocamento de média; interprete "
        "sempre em conjunto com Little, Listing-Schlittgen e Fairclough."
    ),
}


def _not_applicable(reason: str) -> dict:
    return {
        "applicable": False,
        "status": "not_applicable",
        "statistic": None,
        "p_value": None,
        "hawkins_statistic": None,
        "hawkins_p_value": None,
        "n_groups": 0,
        "reason": reason,
        "decision": f"Teste não aplicável — {reason}",
    }


def _stochastic_em_impute(
    Y: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Imputação condicional única preservando a variância residual (Jamshidian & Jalal, 2010)."""
    rng = np.random.default_rng(seed)
    Y_imp = Y.copy()
    obs_mask = ~np.isnan(Y_imp)

    patterns: dict[tuple[bool, ...], list[int]] = {}
    for idx in range(len(Y_imp)):
        key = tuple(bool(b) for b in obs_mask[idx])
        patterns.setdefault(key, []).append(idx)

    for key, row_idxs in patterns.items():
        o_idx = np.array([i for i, f in enumerate(key) if f], dtype=int)
        m_idx = np.array([i for i, f in enumerate(key) if not f], dtype=int)
        if m_idx.size == 0 or o_idx.size == 0:
            continue

        cov_oo = cov[np.ix_(o_idx, o_idx)]
        inv_oo = np.linalg.pinv(cov_oo)
        beta = cov[np.ix_(m_idx, o_idx)] @ inv_oo
        cov_cond = cov[np.ix_(m_idx, m_idx)] - beta @ cov[np.ix_(o_idx, m_idx)]
        cov_cond = 0.5 * (cov_cond + cov_cond.T)
        # Garante semidefinição positiva para amostragem normal
        eigvals, eigvecs = np.linalg.eigh(cov_cond)
        eigvals = np.clip(eigvals, 0.0, None)
        cov_cond_psd = (eigvecs * eigvals) @ eigvecs.T

        Y_o = Y_imp[np.ix_(row_idxs, o_idx)]
        mean_cond = mu[m_idx] + (Y_o - mu[o_idx]) @ beta.T
        noise = rng.multivariate_normal(np.zeros(m_idx.size), cov_cond_psd, size=len(row_idxs))
        Y_imp[np.ix_(row_idxs, m_idx)] = mean_cond + noise

    return Y_imp


def jamshidian_jalal_test(
    df: pd.DataFrame,
    cols: list[str],
    min_group_size: int = 6,
) -> dict:
    """Implementa o procedimento de Hawkins + Anderson-Darling k-amostras de Jamshidian & Jalal (2010)."""
    data = df[cols].apply(pd.to_numeric, errors="coerce")
    total_missing = int(data.isna().sum().sum())
    if total_missing == 0:
        return _not_applicable("não foram identificados valores ausentes no recorte analisado.")

    em = estimate_em_moments(data, cols, tol=1e-6, max_iter=200)
    if not em.applicable or em.mu is None or em.cov is None:
        return _not_applicable(em.reason)

    sub = data[em.valid_cols]
    sub = sub.loc[sub.notna().any(axis=1)].copy()
    p = len(em.valid_cols)

    # Identifica padrões com ao menos `min_group_size` observações
    pattern_keys = sub.notna().apply(lambda r: tuple(r.values), axis=1)
    counts = pattern_keys.value_counts()
    valid_patterns = [pat for pat, cnt in counts.items() if cnt >= min_group_size and any(pat)]

    if len(valid_patterns) < 2:
        return _not_applicable(
            f"são necessários ao menos 2 padrões de ausência com n ≥ {min_group_size} observações "
            f"(encontrados: {len(valid_patterns)})."
        )

    keep_mask = pattern_keys.isin(valid_patterns)
    sub_filtered = sub.loc[keep_mask]
    pats_filtered = pattern_keys.loc[keep_mask]

    Y_raw = sub_filtered.to_numpy(dtype=float)
    Y_imp = _stochastic_em_impute(Y_raw, em.mu, em.cov, seed=42)

    # Agrupa linhas imputadas por padrão válido
    groups_X: list[np.ndarray] = []
    for pat in valid_patterns:
        idx_mask = (pats_filtered == pat).to_numpy()
        groups_X.append(Y_imp[idx_mask])

    g = len(groups_X)
    n = int(sum(len(grp) for grp in groups_X))
    if n - g - p <= 0:
        return _not_applicable(f"graus de liberdade insuficientes para Hawkins (n - g - p = {n - g - p} ≤ 0).")

    # Matriz de covariância pooled dentro dos grupos: S_pool = 1/(n-g) * sum((X_ij - Xbar_i)(...)^T)
    W = np.zeros((p, p), dtype=float)
    group_means: list[np.ndarray] = []
    for grp in groups_X:
        m_i = grp.mean(axis=0)
        group_means.append(m_i)
        centered = grp - m_i
        W += centered.T @ centered

    S_pool = W / float(n - g)
    try:
        S_inv = np.linalg.inv(S_pool)
    except np.linalg.LinAlgError:
        S_inv = np.linalg.pinv(S_pool)

    # Transformação exata de Hawkins (1981): v_ij -> F_ij -> A_ij = P(F > F_ij)
    A_groups: list[np.ndarray] = []
    for grp, m_i in zip(groups_X, group_means):
        n_i = len(grp)
        centered = grp - m_i
        v_ij = np.einsum("ij,jk,ik->i", centered, S_inv, centered)
        denom = p * ((n_i - 1.0) * (n - g) - n_i * v_ij)
        # Proteção numérica contra denom <= 0 (casos extremos na fronteira)
        valid_f = denom > 1e-12
        F_ij = np.empty(n_i, dtype=float)
        F_ij[valid_f] = ((n - g - p) * n_i * v_ij[valid_f]) / denom[valid_f]
        F_ij[~valid_f] = 1e6
        A_ij = 1.0 - stats.f.cdf(F_ij, dfn=p, dfd=n - g - p)
        A_groups.append(np.clip(A_ij, 1e-12, 1.0 - 1e-12))

    # 1. Diagnóstico paramétrico conjunto de Hawkins (A_ij ~ Uniform(0, 1))
    A_all = np.concatenate(A_groups)
    hawkins_stat, hawkins_p = stats.kstest(A_all, "uniform")

    # 2. Teste não-paramétrico k-amostras de Anderson-Darling entre padrões (Jamshidian & Jalal, 2010)
    try:
        perm = stats.PermutationMethod(n_resamples=499, rng=np.random.default_rng(42))
    except TypeError:
        perm = stats.PermutationMethod(n_resamples=499, random_state=42)

    try:
        ad_res = stats.anderson_ksamp(A_groups, variant="midrank", method=perm)
    except TypeError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad_res = stats.anderson_ksamp(A_groups)

    ad_stat = float(ad_res.statistic)
    ad_p = float(ad_res.pvalue)

    decision = (
        f"Rejeita MCAR (Anderson-Darling k={g} padrões: AD = {ad_stat:.3f}, p = {ad_p:.4f} < 0,05 → covariâncias/distribuições diferem)"
        if ad_p < 0.05
        else f"Não rejeita MCAR (Anderson-Darling k={g} padrões: AD = {ad_stat:.3f}, p = {ad_p:.4f} ≥ 0,05; Hawkins p = {hawkins_p:.4f})"
    )

    return {
        "applicable": True,
        "status": "ok",
        "statistic": round(ad_stat, 4),
        "p_value": round(ad_p, 4),
        "hawkins_statistic": round(float(hawkins_stat), 4),
        "hawkins_p_value": round(float(hawkins_p), 4),
        "n_groups": int(g),
        "n_used": int(n),
        "reason": "",
        "decision": decision,
    }
