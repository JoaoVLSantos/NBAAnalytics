"""
fairclough_logistic.py
======================
Regressão Logística de Fairclough para modelagem da probabilidade de ausência P(M_j = 1 | X):
    Fairclough, D. L. (2002). Design and Analysis of Quality of Life Studies in Clinical Trials.
    Chapman & Hall/CRC; Fairclough et al. (1998), Statistics in Medicine.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
from scipy import stats

FAIRCLOUGH_LOGISTIC_GUIDE: dict[str, str] = {
    "id": "fairclough",
    "module": "fairclough_logistic.py",
    "name": "Regressão Logística de Fairclough (1998 / 2002)",
    "reference": "Fairclough, D. L. (2002). Design and Analysis of Quality of Life Studies in Clinical Trials (Chapman & Hall/CRC); Fairclough et al. (1998).",
    "hypothesis": r"\(H_0: \beta_1 = \beta_2 = \dots = \beta_p = 0 \quad\text{vs.}\quad H_1: \exists\, \beta_k \ne 0\)",
    "how_to_use": (
        "Define-se a variável resposta binária M_j = 1 (se Y_j ausente) e M_j = 0 (se observada) e ajusta-se "
        "logit[P(M_j = 1 | X)] = β₀ + β₁X₁ + ... + β_pX_p sobre os preditores observados padronizados. "
        "Compara-se a verossimilhança do modelo completo com o modelo nulo via Teste da Razão de Verossimilhança "
        "(G² = 2·(ℓ_modelo − ℓ_nulo) ~ χ²_p)."
    ),
    "why_use": (
        "Avalia conjuntamente o poder preditivo de múltiplas covariáveis sobre a probabilidade de ausência. "
        "Limitação fundamental: encontrar associação significativa com variáveis observadas refuta MCAR, "
        "mas NÃO prova isoladamente que o mecanismo seja MAR — a ausência pode ainda depender de Y_mis (MNAR)."
    ),
}


def _not_applicable(target_col: str, reason: str) -> dict:
    return {
        "applicable": False,
        "status": "not_applicable",
        "target_col": target_col,
        "statistic": None,
        "df": None,
        "p_value": None,
        "top_predictor": "—",
        "n_predictors": 0,
        "converged": None,
        "separation_warning": False,
        "warnings": [],
        "reason": reason,
        "decision": f"Teste não aplicável — {reason}",
    }


def fairclough_logistic_test(df: pd.DataFrame, target_col: str, predictor_cols: list[str]) -> dict:
    """Ajusta Regressão Logística para P(M_j = 1 | X) com Teste global da Razão de Verossimilhança."""
    if target_col not in df.columns:
        return _not_applicable(target_col, f"coluna alvo '{target_col}' ausente.")

    y = df[target_col].isna().astype(int)
    n_mis = int(y.sum())
    n_obs = int((1 - y).sum())

    if n_mis == 0:
        return _not_applicable(target_col, "não foram identificados valores ausentes no recorte analisado.")
    if n_obs == 0:
        return _not_applicable(target_col, f"a variável {target_col} está 100% ausente (sem variação de classe).")
    if n_mis < 5 or n_obs < 5:
        return _not_applicable(
            target_col,
            f"tamanho amostral insuficiente por classe (ausentes={n_mis}, observados={n_obs}; mínimo 5 cada).",
        )

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    cand_preds = [c for c in predictor_cols if c != target_col and c in df.columns]
    X_raw = df[cand_preds].apply(pd.to_numeric, errors="coerce")

    # Remove preditores totalmente vazios ou constantes
    valid_preds: list[str] = []
    dropped_const: list[str] = []
    for c in cand_preds:
        s = X_raw[c].dropna()
        if len(s) >= 2 and float(s.std(ddof=1)) > 0.0:
            valid_preds.append(c)
        else:
            dropped_const.append(c)

    if not valid_preds:
        return _not_applicable(target_col, "nenhum preditor numérico com variância positiva disponível.")

    X_imputed = X_raw[valid_preds].fillna(X_raw[valid_preds].median())
    X_std = StandardScaler().fit_transform(X_imputed.to_numpy(dtype=float))

    # Remove colunas perfeitamente colineares para manter posto completo (evita df inflado)
    keep_idx: list[int] = []
    dropped_collinear: list[str] = []
    for j in range(X_std.shape[1]):
        trial = X_std[:, keep_idx + [j]]
        if np.linalg.matrix_rank(trial) == len(keep_idx) + 1:
            keep_idx.append(j)
        else:
            dropped_collinear.append(valid_preds[j])
    valid_preds = [valid_preds[j] for j in keep_idx]
    X_std = X_std[:, keep_idx]

    if not valid_preds or len(df) < len(valid_preds) + 5:
        return _not_applicable(target_col, "amostra insuficiente frente ao número de preditores.")

    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "alpha" in lr_params:
            clf = LogisticRegression(alpha=0.0, max_iter=1000)
        elif "penalty" in lr_params:
            clf = LogisticRegression(penalty=None, max_iter=1000)
        else:
            clf = LogisticRegression(C=float("inf"), max_iter=1000)
        clf.fit(X_std, y)

    converged = bool(np.all(clf.n_iter_ < clf.max_iter))
    coefs = clf.coef_[0]
    p_hat = np.clip(clf.predict_proba(X_std)[:, 1], 1e-12, 1.0 - 1e-12)
    p_null = np.clip(float(y.mean()), 1e-12, 1.0 - 1e-12)

    # Verifica indício de separação completa/quase-completa
    separation_warning = bool(np.max(np.abs(coefs)) > 10.0)

    ll_model = float(np.sum(y * np.log(p_hat) + (1 - y) * np.log(1 - p_hat)))
    ll_null = float(np.sum(y * np.log(p_null) + (1 - y) * np.log(1 - p_null)))
    lr_stat = max(0.0, 2.0 * (ll_model - ll_null))
    dof = len(valid_preds)
    p_val = float(1.0 - stats.chi2.cdf(lr_stat, dof))

    top_pred = valid_preds[int(np.argmax(np.abs(coefs)))]
    warn_notes: list[str] = []
    if dropped_const:
        warn_notes.append(f"constantes removidos: {', '.join(dropped_const)}")
    if dropped_collinear:
        warn_notes.append(f"colineares removidos: {', '.join(dropped_collinear)}")
    if not converged:
        warn_notes.append("não convergiu plenamente")
    if separation_warning:
        warn_notes.append("indício de separação/coeficiente extremo")
    note_str = f" [Aviso: {'; '.join(warn_notes)}]" if warn_notes else ""

    decision = (
        f"Rejeita MCAR (G² = {lr_stat:.2f}, df = {dof}, p = {p_val:.4f} < 0,05; preditor de maior magnitude padronizada: {top_pred} — compatível com MAR ou MNAR){note_str}"
        if p_val < 0.05
        else f"Não rejeita MCAR (G² = {lr_stat:.2f}, df = {dof}, p = {p_val:.4f} ≥ 0,05 — não comprova MCAR){note_str}"
    )

    return {
        "applicable": True,
        "status": "ok",
        "target_col": target_col,
        "statistic": round(lr_stat, 3),
        "df": int(dof),
        "p_value": round(p_val, 4),
        "top_predictor": top_pred,
        "n_predictors": int(dof),
        "converged": converged,
        "separation_warning": separation_warning,
        "warnings": warn_notes,
        "reason": "",
        "decision": decision,
    }
