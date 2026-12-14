"""
_em.py
======
Estimação iterativa por Expectation-Maximization (EM) sob normalidade multivariada
para dados incompletos (Dempster, Laird & Rubin, 1977; Little, 1988).

Compartilhada entre `little_test.py` e `jamshidian_jalal.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EMResult:
    """Resultado da estimação EM de vetor de médias e matriz de covariância."""

    applicable: bool
    reason: str
    valid_cols: list[str]
    dropped_cols: list[str]
    mu: np.ndarray | None
    cov: np.ndarray | None
    converged: bool
    n_iter: int
    max_delta: float
    regularized: bool
    n_rows_used: int


def _stabilize_cov(cov: np.ndarray) -> tuple[np.ndarray, bool]:
    """Garante simetria e invertibilidade mínima em matrizes degeneradas."""
    sym = 0.5 * (cov + cov.T)
    diag_mean = float(np.mean(np.diag(sym))) if sym.size else 1.0
    scale = max(diag_mean, 1.0)
    try:
        cond = float(np.linalg.cond(sym))
    except np.linalg.LinAlgError:
        cond = np.inf

    if not np.isfinite(cond) or cond > 1e10 or np.any(np.diag(sym) <= 1e-12):
        jitter = 1e-6 * scale
        return sym + jitter * np.eye(sym.shape[0]), True
    return sym, False


def estimate_em_moments(
    df: pd.DataFrame,
    cols: list[str],
    *,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> EMResult:
    """Estima média μ e covariância Σ via EM iterativo sobre `cols`."""
    data = df[cols].apply(pd.to_numeric, errors="coerce")

    dropped_cols: list[str] = []
    valid_cols: list[str] = []
    for c in cols:
        s = data[c].dropna()
        if s.empty:
            dropped_cols.append(f"{c} (100% ausente)")
        elif float(s.std(ddof=1)) == 0.0 if len(s) > 1 else True:
            dropped_cols.append(f"{c} (variância zero / constante)")
        else:
            valid_cols.append(c)

    if len(valid_cols) < 2:
        return EMResult(
            applicable=False,
            reason="Menos de 2 variáveis válidas com variância positiva para estimação multivariada.",
            valid_cols=valid_cols,
            dropped_cols=dropped_cols,
            mu=None,
            cov=None,
            converged=False,
            n_iter=0,
            max_delta=np.inf,
            regularized=False,
            n_rows_used=0,
        )

    sub = data[valid_cols]
    # Remove linhas inteiramente ausentes nas variáveis válidas
    non_empty_rows = sub.notna().any(axis=1)
    sub = sub.loc[non_empty_rows].copy()
    n_rows, p = sub.shape
    if n_rows < p + 2:
        return EMResult(
            applicable=False,
            reason=f"Tamanho amostral insuficiente (n = {n_rows}, requer ao menos p + 2 = {p + 2}).",
            valid_cols=valid_cols,
            dropped_cols=dropped_cols,
            mu=None,
            cov=None,
            converged=False,
            n_iter=0,
            max_delta=np.inf,
            regularized=False,
            n_rows_used=n_rows,
        )

    Y = sub.to_numpy(dtype=float)
    obs_mask = ~np.isnan(Y)

    # Inicialização com médias marginais e covariância pairwise estabilizada
    mu = np.nanmean(Y, axis=0)
    cov_df = sub.cov().fillna(0.0)
    cov, regularized = _stabilize_cov(cov_df.to_numpy(dtype=float))

    # Agrupa índices de linhas por padrão de observação
    pattern_groups: dict[tuple[bool, ...], np.ndarray] = {}
    for row_idx in range(n_rows):
        key = tuple(bool(b) for b in obs_mask[row_idx])
        pattern_groups.setdefault(key, []).append(row_idx)
    grouped_patterns = [
        (np.array([i for i, flag in enumerate(key) if flag], dtype=int),
         np.array([i for i, flag in enumerate(key) if not flag], dtype=int),
         np.array(idxs, dtype=int))
        for key, idxs in pattern_groups.items()
    ]

    converged = False
    n_iter = 0
    max_delta = np.inf

    for it in range(1, max_iter + 1):
        n_iter = it
        T1 = np.zeros(p, dtype=float)
        T2 = np.zeros((p, p), dtype=float)

        for o_idx, m_idx, row_idxs in grouped_patterns:
            n_g = len(row_idxs)
            if m_idx.size == 0:
                Y_g = Y[row_idxs]
                T1 += Y_g.sum(axis=0)
                T2 += Y_g.T @ Y_g
            else:
                cov_oo = cov[np.ix_(o_idx, o_idx)]
                inv_oo = np.linalg.pinv(cov_oo)
                cov_mo = cov[np.ix_(m_idx, o_idx)]
                beta = cov_mo @ inv_oo
                cov_cond = cov[np.ix_(m_idx, m_idx)] - beta @ cov[np.ix_(o_idx, m_idx)]

                Y_o = Y[np.ix_(row_idxs, o_idx)]
                Y_m_hat = mu[m_idx] + (Y_o - mu[o_idx]) @ beta.T

                Y_full = np.empty((n_g, p), dtype=float)
                Y_full[:, o_idx] = Y_o
                Y_full[:, m_idx] = Y_m_hat

                T1 += Y_full.sum(axis=0)
                T2 += Y_full.T @ Y_full
                T2[np.ix_(m_idx, m_idx)] += n_g * cov_cond

        mu_new = T1 / n_rows
        cov_new = (T2 / n_rows) - np.outer(mu_new, mu_new)
        cov_new, step_reg = _stabilize_cov(cov_new)
        regularized = regularized or step_reg

        max_delta = float(max(np.max(np.abs(mu_new - mu)), np.max(np.abs(cov_new - cov))))
        mu, cov = mu_new, cov_new
        if max_delta < tol:
            converged = True
            break

    return EMResult(
        applicable=True,
        reason="OK" if converged else f"EM não convergiu em {max_iter} iterações (Δ = {max_delta:.2e}).",
        valid_cols=valid_cols,
        dropped_cols=dropped_cols,
        mu=mu,
        cov=cov,
        converged=converged,
        n_iter=n_iter,
        max_delta=max_delta,
        regularized=regularized,
        n_rows_used=n_rows,
    )
