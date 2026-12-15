"""
_diagnostics_ml.py
==================
Extensões diagnósticas dependentes de Random Forest e LASSO (P3-E05):
- Atualiza #4 (Overfitting: erros treino vs. validação por fold + baselines).
- Atualiza #5 (Variáveis potencialmente irrelevantes: LASSO=0, RF MDI=0, Perm<=0).
- Prepara #10 (Instabilidade: coleta rankings por fold sem calcular estabilidade global).
- Atualiza #11 (Escalas diferentes: demonstra StandardScaler por fold do LASSO).
- Atualiza #12 (Viés de seleção: tuning interno, amostra e ausência multi-temporada).
"""

from __future__ import annotations

from typing import Any

from .contracts import MethodResult, PreparedFeatureSelectionData


def collect_fold_rankings_snapshot(
    prepared: PreparedFeatureSelectionData,
    *,
    max_folds: int | None = None,
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    """
    Executa ou coleta os rankings individuais de cada fold de treinamento temporal
    para consumo posterior da etapa P3-E06 (`stability.py`), sem computar Jaccard/Spearman aqui.
    """
    from .lasso import run_lasso_selection
    from .mutual_information import run_mutual_information_selection
    from .pearson import run_pearson_selection
    from .random_forest import run_random_forest_selection
    from .spearman import run_spearman_selection

    runners = {
        "pearson": run_pearson_selection,
        "spearman": run_spearman_selection,
        "mutual_information": run_mutual_information_selection,
        "random_forest": run_random_forest_selection,
        "lasso": run_lasso_selection,
    }
    folds = list(prepared.splits.folds)
    if max_folds is not None:
        folds = folds[: int(max_folds)]

    snapshot: dict[str, dict[int, list[dict[str, Any]]]] = {m: {} for m in runners}
    for fs in folds:
        for m_name, fn in runners.items():
            res = fn(prepared, data_split="fold", fold=fs.fold)
            snapshot[m_name][fs.fold] = [
                {
                    "rank": e.rank,
                    "feature": e.feature,
                    "score": e.score,
                    "selection_status": e.selection_status,
                }
                for e in res.full_ranking
            ]
    return snapshot


def summarize_overfitting_ml(
    rf_res: MethodResult | None,
    lasso_res: MethodResult | None,
) -> dict[str, Any]:
    """Extrai métricas treino vs. validação e baselines para o diagnóstico #4 (Overfitting)."""
    out: dict[str, Any] = {}
    for label, res in (("random_forest", rf_res), ("lasso", lasso_res)):
        if res is None or not res.applicable:
            out[label] = {"available": False}
            continue
        ev = dict(res.interpretation_evidence)
        folds = [dict(f) for f in ev.get("fold_evaluations", []) if f.get("applicable")]
        tr_maes = [float(f["train"]["mae"]) for f in folds if f.get("train", {}).get("mae") is not None]
        va_maes = [float(f["val"]["mae"]) for f in folds if f.get("val", {}).get("mae") is not None]
        gaps = [float(f["gaps"]["mae_gap_val_minus_train"]) for f in folds if f.get("gaps", {}).get("mae_gap_val_minus_train") is not None]
        mean_bl_maes = [
            float(f["baselines"]["mean_train"]["val"]["mae"])
            for f in folds
            if f.get("baselines", {}).get("mean_train", {}).get("val", {}).get("mae") is not None
        ]
        last_bl_maes = [
            float(f["baselines"]["last_observed"]["val"]["mae"])
            for f in folds
            if f.get("baselines", {}).get("last_observed", {}).get("val", {}).get("mae") is not None
        ]
        out[label] = {
            "available": True,
            "in_sample_metrics": dict(ev.get("in_sample_metrics", {})),
            "n_folds_evaluated": len(folds),
            "mean_fold_train_mae": float(sum(tr_maes) / len(tr_maes)) if tr_maes else None,
            "mean_fold_val_mae": float(sum(va_maes) / len(va_maes)) if va_maes else None,
            "mean_mae_gap_val_minus_train": float(sum(gaps) / len(gaps)) if gaps else None,
            "mean_baseline_mean_train_val_mae": float(sum(mean_bl_maes) / len(mean_bl_maes)) if mean_bl_maes else None,
            "mean_baseline_last_observed_val_mae": float(sum(last_bl_maes) / len(last_bl_maes)) if last_bl_maes else None,
            "fold_details": [
                {
                    "fold": f["fold"],
                    "train_mae": f["train"].get("mae"),
                    "val_mae": f["val"].get("mae"),
                    "train_rmse": f["train"].get("rmse"),
                    "val_rmse": f["val"].get("rmse"),
                    "train_r2": f["train"].get("r2"),
                    "val_r2": f["val"].get("r2"),
                    "mae_gap_val_minus_train": f["gaps"].get("mae_gap_val_minus_train"),
                }
                for f in folds
            ],
        }
    return out


def extract_ml_irrelevance_signals(
    rf_res: MethodResult | None,
    lasso_res: MethodResult | None,
) -> dict[str, Any]:
    """Coleta coeficientes LASSO zerados, MDI == 0 e Permutation <= 0 (sem declarar irrelevância universal)."""
    lasso_zeroed: list[str] = []
    rf_mdi_zero: list[str] = []
    rf_perm_nonpos: list[str] = []

    if lasso_res is not None and lasso_res.applicable:
        lasso_zeroed = [e.feature for e in lasso_res.full_ranking if e.selection_status == "zeroed_lasso"]

    if rf_res is not None and rf_res.applicable:
        for e in rf_res.full_ranking:
            if e.extra.get("mdi_is_zero"):
                rf_mdi_zero.append(e.feature)
            pm = e.extra.get("perm_importance_mean")
            if pm is not None and float(pm) <= 0.0:
                rf_perm_nonpos.append(e.feature)

    return {
        "has_ml_signals": bool((rf_res is not None) or (lasso_res is not None)),
        "lasso_zeroed_features": lasso_zeroed,
        "rf_mdi_zero_features": rf_mdi_zero,
        "rf_perm_nonpositive_features": rf_perm_nonpos,
    }


def extract_lasso_fold_scaler_evidence(lasso_res: MethodResult | None) -> dict[str, Any]:
    """Demonstra médias e desvios do StandardScaler ajustados isoladamente dentro de cada fold."""
    if lasso_res is None or not lasso_res.applicable:
        return {"available": False, "lasso_pipeline_scaler_pending": True}

    ev = dict(lasso_res.interpretation_evidence)
    folds_sc = []
    for f in ev.get("fold_evaluations", []):
        if not f.get("applicable"):
            continue
        means = dict(f.get("scaler_train_means", {}))
        scales = dict(f.get("scaler_train_scales", {}))
        sample_cols = list(means.keys())[:3]
        folds_sc.append({
            "fold": f["fold"],
            "n_train": f["n_train"],
            "sample_means": {c: means[c] for c in sample_cols},
            "sample_scales": {c: scales[c] for c in sample_cols},
        })
    return {
        "available": True,
        "lasso_pipeline_scaler_pending": False,
        "scaler_fit_scope": ev.get("scaler_fit_scope"),
        "alpha_selected": ev.get("alpha_selected"),
        "per_fold_scaler_audit": folds_sc,
    }


def build_ml_extended_payload(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str,
    rf_res: MethodResult | None,
    lasso_res: MethodResult | None,
    base_weak_cols: tuple[str, ...],
    collect_fold_snapshot: bool,
) -> dict[str, Any]:
    """Consolida dados ML para #4, #5, #10, #11 e #12 sem sobrecarregar diagnostics.py."""
    overfit = summarize_overfitting_ml(rf_res, lasso_res)
    irrel = extract_ml_irrelevance_signals(rf_res, lasso_res)
    scaler_ev = extract_lasso_fold_scaler_evidence(lasso_res)
    fold_snap = (
        collect_fold_rankings_snapshot(prepared)
        if (collect_fold_snapshot and str(data_split).strip().lower() == "dev" and prepared.splits.folds)
        else {}
    )
    ml_active = (rf_res is not None) or (lasso_res is not None)
    merged_irrel = tuple(sorted({
        *base_weak_cols,
        *irrel["lasso_zeroed_features"],
        *irrel["rf_mdi_zero_features"],
        *irrel["rf_perm_nonpositive_features"],
    }))
    return {
        "ml_active": ml_active,
        "overfit": overfit,
        "irrel": irrel,
        "merged_weak_cols": merged_irrel,
        "scaler_ev": scaler_ev,
        "fold_rankings_snapshot": fold_snap,
    }
