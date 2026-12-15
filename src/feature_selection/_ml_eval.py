"""
_ml_eval.py
===========
Utilitários compartilhados de avaliação temporal para Random Forest e LASSO
(P3-E05): métricas MAE/RMSE/R², baselines temporais causais sem vazamento e
validação cruzada expansiva interna.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from .contracts import PreparedFeatureSelectionData


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Calcula MAE, RMSE e R² (retornando None em R² se variância nula ou n < 2)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = int(yt.size)
    if n == 0 or yt.size != yp.size or not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        return {"n_obs": n, "mae": None, "rmse": None, "r2": None}

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    tss = float(np.sum((yt - float(np.mean(yt))) ** 2))
    if n < 2 or tss <= 1e-12:
        r2 = None
    else:
        rss = float(np.sum((yt - yp) ** 2))
        r2 = float(1.0 - (rss / tss))
    return {"n_obs": n, "mae": mae, "rmse": rmse, "r2": r2}


def compute_temporal_baselines(y_train: np.ndarray, y_val: np.ndarray) -> dict[str, Any]:
    """
    Calcula duas referências temporais causais sem olhar o futuro nem o teste:
    1. `mean_train`: média histórica ajustada exclusivamente em `y_train`.
    2. `last_observed`: último valor observado imediatamente anterior (s = t - 1);
       na validação contígua imediatamente posterior ao treino, a 1ª observação usa
       `y_train[-1]` e as seguintes usam `y_val[i - 1]` (disponível antes de i).
    """
    yt = np.asarray(y_train, dtype=float)
    yv = np.asarray(y_val, dtype=float)
    mean_tr = float(np.mean(yt)) if yt.size > 0 else 0.0

    pred_mean_tr = np.full(yt.size, mean_tr, dtype=float)
    pred_mean_val = np.full(yv.size, mean_tr, dtype=float)
    mean_tr_metrics = compute_regression_metrics(yt, pred_mean_tr)
    mean_val_metrics = compute_regression_metrics(yv, pred_mean_val)

    last_val_metrics: dict[str, float | None] = {"n_obs": int(yv.size), "mae": None, "rmse": None, "r2": None}
    last_tr_metrics: dict[str, float | None] = {"n_obs": max(0, int(yt.size) - 1), "mae": None, "rmse": None, "r2": None}
    if yt.size >= 2:
        last_tr_metrics = compute_regression_metrics(yt[1:], yt[:-1])
    if yt.size >= 1 and yv.size >= 1:
        pred_last_val = np.empty(yv.size, dtype=float)
        pred_last_val[0] = float(yt[-1])
        if yv.size > 1:
            pred_last_val[1:] = yv[:-1]
        last_val_metrics = compute_regression_metrics(yv, pred_last_val)

    return {
        "mean_train_value": mean_tr,
        "mean_train": {
            "train": mean_tr_metrics,
            "val": mean_val_metrics,
            "availability_rule": "Calculada exclusivamente sobre o conjunto de treinamento do fold.",
        },
        "last_observed": {
            "train": last_tr_metrics,
            "val": last_val_metrics,
            "availability_rule": (
                "Usa y_{t-1} real observado antes da partida t (na 1ª partida da validação usa y_train[-1]; "
                "nas seguintes usa y_val[i-1], sem informação da partida-alvo ou do conjunto de teste)."
            ),
        },
    }


def extract_dev_fold_cv_indices(prepared: PreparedFeatureSelectionData) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Mapeia os folds expansivos de `TemporalSplitPlan` para posições locais dentro de `dev`.
    """
    pos_by_orig = {orig: pos for pos, orig in enumerate(prepared.splits.dev_indices)}
    cv_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for fs in prepared.splits.folds:
        tr = np.asarray([pos_by_orig[i] for i in fs.train_indices if i in pos_by_orig], dtype=int)
        va = np.asarray([pos_by_orig[i] for i in fs.val_indices if i in pos_by_orig], dtype=int)
        if tr.size >= 2 and va.size >= 1:
            cv_pairs.append((tr, va))
    return cv_pairs


def build_expanding_internal_cv(
    n_obs: int,
    *,
    max_splits: int = 3,
    min_train_obs: int = 6,
    min_val_obs: int = 2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Constrói divisões temporais expansivas contíguas estritamente dentro de um único
    subconjunto (usado em `data_split='fold'` ou séries sintéticas curtas sem folds pré-definidos).
    """
    if n_obs < min_train_obs + min_val_obs:
        return []
    usable_after_min = n_obs - min_train_obs
    eff_splits = min(max_splits, usable_after_min // min_val_obs)
    if eff_splits < 2:
        val_len = max(min_val_obs, n_obs // 4)
        tr_end = n_obs - val_len
        if tr_end >= min_train_obs and val_len >= 1:
            return [(np.arange(0, tr_end, dtype=int), np.arange(tr_end, n_obs, dtype=int))]
        return []

    block = max(min_val_obs, usable_after_min // (eff_splits + 1))
    cv_list: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(eff_splits):
        val_end = n_obs - (eff_splits - 1 - k) * block
        tr_end = val_end - block
        if tr_end < min_train_obs:
            continue
        cv_list.append((np.arange(0, tr_end, dtype=int), np.arange(tr_end, val_end, dtype=int)))
    return cv_list


def compare_train_val_gap(
    train_metrics: dict[str, float | None],
    val_metrics: dict[str, float | None],
) -> dict[str, float | None]:
    """Calcula diferenças diagnósticas entre erro/ajuste de treino e validação."""
    tr_mae, va_mae = train_metrics.get("mae"), val_metrics.get("mae")
    tr_rmse, va_rmse = train_metrics.get("rmse"), val_metrics.get("rmse")
    tr_r2, va_r2 = train_metrics.get("r2"), val_metrics.get("r2")
    return {
        "mae_gap_val_minus_train": (float(va_mae - tr_mae) if tr_mae is not None and va_mae is not None else None),
        "rmse_gap_val_minus_train": (float(va_rmse - tr_rmse) if tr_rmse is not None and va_rmse is not None else None),
        "r2_gap_train_minus_val": (float(tr_r2 - va_r2) if tr_r2 is not None and va_r2 is not None else None),
    }
