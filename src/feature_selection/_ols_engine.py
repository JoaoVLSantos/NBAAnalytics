"""
_ols_engine.py
==============
Motor numérico OLS com intercepto baseado em SVD escalonado (sem inversão
explícita de X'X), diagnósticos de alavancagem e estimadores de covariância
Clássico, HC3 e HAC (Newey-West Bartlett com correção amostral finita).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from ._method_common import compute_bh_and_holm
from .config import HIGH_CONDITION_THRESHOLD


@dataclass(frozen=True)
class OLSEstimationOutput:
    """Resultado numérico completo do ajuste OLS e das três matrizes de covariância."""

    n_obs: int
    p_eval: int
    k_params: int
    rank_svd: int
    df_res: int
    r2: float | None
    r2_adj: float | None
    rss: float
    tss: float
    s2_classic: float
    max_leverage: float
    high_lev_cutoff: float
    high_lev_count: int
    extreme_unit_lev: bool
    perfect_fit: bool
    beta_raw: np.ndarray
    beta_std_x: np.ndarray
    h_diag: np.ndarray
    cov_classic: np.ndarray | None
    cov_hc3: np.ndarray | None
    cov_hac: np.ndarray | None
    h3_ok: bool
    cl_ok: bool
    ha_ok: bool
    intercept_info: dict[str, Any]
    uncertainty_rows: list[dict[str, Any]]
    warnings: list[str]


def stats_from_cov(
    betas: np.ndarray,
    cov: np.ndarray | None,
    df_res: int,
    t_crit: float,
) -> tuple[list[float | None], list[float | None], list[float | None], list[float | None], list[float | None], bool]:
    """Extrai EP, t, p-valor bicaudal Student-t(df_res) e ICs a partir de covariância k×k."""
    k = len(betas)
    if cov is None or not np.all(np.isfinite(cov)):
        nones: list[float | None] = [None] * k
        return nones, nones, nones, nones, nones, False

    diag = np.diag(cov)
    se_list: list[float | None] = []
    t_list: list[float | None] = []
    p_list: list[float | None] = []
    lo_list: list[float | None] = []
    hi_list: list[float | None] = []
    any_invalid = False

    for j in range(k):
        var_j = float(diag[j])
        if not np.isfinite(var_j) or var_j <= 1e-18:
            any_invalid = True
            se_list.append(None)
            t_list.append(None)
            p_list.append(None)
            lo_list.append(None)
            hi_list.append(None)
            continue
        se_j = float(np.sqrt(var_j))
        t_j = float(betas[j] / se_j)
        p_j = float(2.0 * stats.t.sf(abs(t_j), df=df_res))
        lo_j = float(betas[j] - t_crit * se_j)
        hi_j = float(betas[j] + t_crit * se_j)
        if not (np.isfinite(t_j) and np.isfinite(p_j) and np.isfinite(lo_j) and np.isfinite(hi_j)):
            any_invalid = True
            se_list.append(None)
            t_list.append(None)
            p_list.append(None)
            lo_list.append(None)
            hi_list.append(None)
            continue
        se_list.append(se_j)
        t_list.append(t_j)
        p_list.append(p_j)
        lo_list.append(lo_j)
        hi_list.append(hi_j)

    return se_list, t_list, p_list, lo_list, hi_list, (not any_invalid)


def compute_hac_cov(
    pinv_D: np.ndarray,
    resid: np.ndarray,
    hac_lags: int,
    df_res: int,
) -> np.ndarray:
    """Newey-West HAC via pseudoinversa SVD (kernel Bartlett + correção amostral n/df_res)."""
    n_obs = len(resid)
    q_xu = pinv_D * resid[None, :]
    cov_hac = q_xu @ q_xu.T
    for lag in range(1, hac_lags + 1):
        weight = 1.0 - float(lag) / float(hac_lags + 1)
        cross = q_xu[:, lag:] @ q_xu[:, :-lag].T
        cov_hac = cov_hac + weight * (cross + cross.T)
    return (float(n_obs) / float(df_res)) * cov_hac


def fit_ols_with_uncertainty(
    X_post: np.ndarray,
    y_vals: np.ndarray,
    post_cols: list[str],
    *,
    alpha: float,
    hac_lags: int,
    min_ols_df_res: int,
    condition_number: float | None,
) -> OLSEstimationOutput:
    """Estima regressão OLS com intercepto por SVD e calcula erros Clássicos, HC3 e HAC."""
    n_obs, p_eval = X_post.shape
    k_params = p_eval + 1
    D_raw = np.column_stack([np.ones(n_obs, dtype=float), X_post])
    col_rms = np.sqrt(np.mean(D_raw ** 2, axis=0))
    scales = np.where(col_rms > 1e-12, col_rms, 1.0)
    D_work = D_raw / scales

    U, sv, Vt = np.linalg.svd(D_work, full_matrices=False)
    sv_tol = max(D_work.shape) * np.finfo(float).eps * sv[0]
    rank_svd = int(np.sum(sv > sv_tol))
    df_res = n_obs - rank_svd

    h_diag = np.clip(np.sum(U ** 2, axis=1), 0.0, 1.0)
    max_leverage = float(np.max(h_diag)) if n_obs > 0 else 0.0
    high_lev_cutoff = min(0.99, 2.0 * float(k_params) / float(max(n_obs, 1)))
    high_lev_count = int(np.sum(h_diag > high_lev_cutoff))
    extreme_unit_lev = bool(np.any((1.0 - h_diag) <= 1e-8))

    if rank_svd < k_params or df_res < min_ols_df_res or df_res <= 0:
        return OLSEstimationOutput(
            n_obs=n_obs, p_eval=p_eval, k_params=k_params, rank_svd=rank_svd, df_res=df_res,
            r2=None, r2_adj=None, rss=0.0, tss=0.0, s2_classic=0.0,
            max_leverage=max_leverage, high_lev_cutoff=high_lev_cutoff, high_lev_count=high_lev_count,
            extreme_unit_lev=extreme_unit_lev, perfect_fit=False,
            beta_raw=np.array([]), beta_std_x=np.array([]), h_diag=h_diag,
            cov_classic=None, cov_hc3=None, cov_hac=None, h3_ok=False, cl_ok=False, ha_ok=False,
            intercept_info={}, uncertainty_rows=[],
            warnings=[f"Singularidade numérica ou df_res insuficiente em SVD (rank={rank_svd}, k={k_params}, df_res={df_res})."],
        )

    pinv_D = ((Vt.T / sv) / scales[:, None]) @ U.T
    beta_raw = pinv_D @ y_vals
    beta_std_x = beta_raw[1:] * np.std(X_post, axis=0, ddof=0)

    resid = y_vals - (D_raw @ beta_raw)
    rss = float(resid @ resid)
    tss = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
    r2 = float(1.0 - (rss / tss)) if tss > 0.0 else None
    r2_adj = float(1.0 - (1.0 - r2) * float(n_obs - 1) / float(df_res)) if (r2 is not None and df_res > 0) else None
    s2_classic = rss / float(df_res)

    perfect_fit = bool(rss <= 1e-12 * max(tss, 1.0) or (r2 is not None and (1.0 - r2) <= 1e-8))
    if perfect_fit:
        return OLSEstimationOutput(
            n_obs=n_obs, p_eval=p_eval, k_params=k_params, rank_svd=rank_svd, df_res=df_res,
            r2=r2, r2_adj=r2_adj, rss=rss, tss=tss, s2_classic=s2_classic,
            max_leverage=max_leverage, high_lev_cutoff=high_lev_cutoff, high_lev_count=high_lev_count,
            extreme_unit_lev=extreme_unit_lev, perfect_fit=True,
            beta_raw=beta_raw, beta_std_x=beta_std_x, h_diag=h_diag,
            cov_classic=None, cov_hc3=None, cov_hac=None, h3_ok=False, cl_ok=False, ha_ok=False,
            intercept_info={}, uncertainty_rows=[],
            warnings=["Ajuste perfeito ou quase perfeito detectado (R² ≈ 1, RSS ≈ 0): inferência t e p-valores degenerados."],
        )

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_res))
    cov_classic = s2_classic * (pinv_D @ pinv_D.T)
    warnings: list[str] = []

    if extreme_unit_lev:
        cov_hc3 = None
        warnings.append(
            f"Alavancagem extrema próxima de 1 (h_max = {max_leverage:.6f}; 1 - h_ii <= 1e-8) torna os pesos HC3 indefinidos."
        )
    else:
        w_hc3 = (resid / (1.0 - h_diag)) ** 2
        cov_hc3 = (pinv_D * w_hc3[None, :]) @ pinv_D.T
        if max_leverage >= 0.85:
            warnings.append(
                f"Alavancagem elevada detectada (h_max = {max_leverage:.4f}); erros HC3 ampliam fortemente observações extremas."
            )

    cov_hac = compute_hac_cov(pinv_D, resid, hac_lags, df_res)

    se_cl, t_cl, p_cl, lo_cl, hi_cl, cl_ok = stats_from_cov(beta_raw, cov_classic, df_res, t_crit)
    se_h3, t_h3, p_h3, lo_h3, hi_h3, h3_ok = stats_from_cov(beta_raw, cov_hc3, df_res, t_crit)
    se_ha, t_ha, p_ha, lo_ha, hi_ha, ha_ok = stats_from_cov(beta_raw, cov_hac, df_res, t_crit)

    if not ha_ok:
        warnings.append("Variância HAC negativa ou não finita em amostra pequena; estimativas HAC marcadas como indisponíveis.")
    if not cl_ok:
        warnings.append("Variância clássica não finita ou nula em algum parâmetro.")
    if condition_number is not None and condition_number > HIGH_CONDITION_THRESHOLD:
        warnings.append(
            f"Número de condição elevado após poda estrutural (κ = {condition_number:.2f} > {HIGH_CONDITION_THRESHOLD:.0f}); EPs podem estar inflados."
        )

    # Família de hipóteses exclui estritamente o intercepto (índice 0)
    bh_h3, holm_h3 = compute_bh_and_holm(p_h3[1:])
    bh_cl, holm_cl = compute_bh_and_holm(p_cl[1:])
    bh_ha, holm_ha = compute_bh_and_holm(p_ha[1:])

    uncertainty_rows: list[dict[str, Any]] = []
    for idx_j, feat in enumerate(post_cols):
        k_j = idx_j + 1
        uncertainty_rows.append(
            {
                "feature": feat,
                "beta_raw": float(beta_raw[k_j]),
                "beta_std_x": float(beta_std_x[idx_j]),
                "se_hc3": se_h3[k_j], "t_hc3": t_h3[k_j], "p_hc3_raw": p_h3[k_j],
                "p_hc3_bh": bh_h3[idx_j], "p_hc3_holm": holm_h3[idx_j],
                "ci_low_hc3": lo_h3[k_j], "ci_high_hc3": hi_h3[k_j],
                "se_classic": se_cl[k_j], "t_classic": t_cl[k_j], "p_classic_raw": p_cl[k_j],
                "p_classic_bh": bh_cl[idx_j], "p_classic_holm": holm_cl[idx_j],
                "ci_low_classic": lo_cl[k_j], "ci_high_classic": hi_cl[k_j],
                "se_hac": se_ha[k_j], "t_hac": t_ha[k_j], "p_hac_raw": p_ha[k_j],
                "p_hac_bh": bh_ha[idx_j], "p_hac_holm": holm_ha[idx_j],
                "ci_low_hac": lo_ha[k_j], "ci_high_hac": hi_ha[k_j],
            }
        )

    intercept_info = {
        "beta_raw": float(beta_raw[0]),
        "se_hc3": se_h3[0], "t_hc3": t_h3[0], "p_hc3_raw": p_h3[0],
        "ci_low_hc3": lo_h3[0], "ci_high_hc3": hi_h3[0],
        "se_classic": se_cl[0], "t_classic": t_cl[0], "p_classic_raw": p_cl[0],
        "ci_low_classic": lo_cl[0], "ci_high_classic": hi_cl[0],
        "se_hac": se_ha[0], "t_hac": t_ha[0], "p_hac_raw": p_ha[0],
        "ci_low_hac": lo_ha[0], "ci_high_hac": hi_ha[0],
        "excluded_from_hypothesis_family": True,
    }

    return OLSEstimationOutput(
        n_obs=n_obs, p_eval=p_eval, k_params=k_params, rank_svd=rank_svd, df_res=df_res,
        r2=r2, r2_adj=r2_adj, rss=rss, tss=tss, s2_classic=s2_classic,
        max_leverage=max_leverage, high_lev_cutoff=high_lev_cutoff, high_lev_count=high_lev_count,
        extreme_unit_lev=extreme_unit_lev, perfect_fit=False,
        beta_raw=beta_raw, beta_std_x=beta_std_x, h_diag=h_diag,
        cov_classic=cov_classic, cov_hc3=cov_hc3, cov_hac=cov_hac,
        h3_ok=h3_ok, cl_ok=cl_ok, ha_ok=ha_ok,
        intercept_info=intercept_info,
        uncertainty_rows=uncertainty_rows,
        warnings=warnings,
    )
