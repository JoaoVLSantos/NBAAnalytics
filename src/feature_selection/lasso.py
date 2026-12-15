"""
lasso.py
========
Módulo independente de seleção de atributos por Regressão LASSO (regularização L1)
utilizando `GridSearchCV` temporal envolvendo integralmente `Pipeline([("scaler",
StandardScaler()), ("lasso", Lasso(...))])`, garantindo ajuste do escalonador
exclusivamente no conjunto de treinamento de cada divisão e seleção de `alpha` via MAE.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ._method_common import (
    build_unavailable_method_result,
    compute_average_ranks,
    extract_training_slice,
    feature_display_meta,
    filter_valid_correlation_predictors,
)
from ._ml_eval import (
    build_expanding_internal_cv,
    compare_train_val_gap,
    compute_regression_metrics,
    compute_temporal_baselines,
    extract_dev_fold_cv_indices,
)
from .config import (
    DEFAULT_LASSO_ALPHA_FACTORS,
    DEFAULT_LASSO_COEF_ZERO_TOL,
    DEFAULT_LASSO_MAX_ITER,
    DEFAULT_LASSO_TOL,
    P3_METHOD_LABELS,
)
from .contracts import (
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    deep_freeze_value,
)
from .redundancy import check_contemporaneous_target_reconstruction_warning

LASSO_LIMITATIONS: tuple[str, ...] = (
    "Entre preditores altamente correlacionados (sobretudo no conjunto amplo), L1 tende a selecionar arbitrariamente uma variável e zerar as colineares, gerando instabilidade de seleção.",
    "Quando o sinal linear temporal é fraco em relação à penalização ótima por MAE, LASSO pode zerar todos os coeficientes (resultado legítimo preservado sem redução artificial de alpha).",
    "Coeficientes estimados dependem da grade positiva de alpha e da escala do alvo Y (reportam-se coeficientes com X padronizado na unidade de Y e razão padronizada X+Y).",
    "A comparação de alpha nos próprios folds de validação utilizados pelo GridSearchCV constitui métrica de ajuste interno, NÃO avaliação independente fora da amostra.",
)


def _lasso_criteria_table(
    alpha_selected: float | None,
    n_alphas: int,
    zero_tol: float,
    max_iter: int,
    seed: int,
) -> tuple[MethodCriteriaEntry, ...]:
    """Tabela de critérios matemáticos e validação temporal da regressão LASSO."""
    alpha_str = f"{alpha_selected:.6g}" if alpha_selected is not None else "Indisponível"
    return (
        MethodCriteriaEntry(
            criterion="Função objetivo L1",
            rule="min_{β0,β} [ (1 / 2n) Σ (y_i − ŷ_i)² + α Σ |β_j| ] com X padronizado por StandardScaler no treino",
            detail="Penalização L1 encolhe coeficientes irrelevantes/redundantes exatamente a zero sem regularização do intercepto.",
        ),
        MethodCriteriaEntry(
            criterion="Seleção temporal de α sem vazamento",
            rule=f"GridSearchCV(Pipeline(StandardScaler, Lasso), cv=folds_temporais, scoring='neg_mean_absolute_error') com {n_alphas} alphas",
            detail=f"α selecionado = {alpha_str}; StandardScaler ajustado separadamente dentro de cada subconjunto de treinamento (max_iter={max_iter}, seed={seed}).",
        ),
        MethodCriteriaEntry(
            criterion="Ordenação, tolerância de zero e seleção",
            rule=f"Decrescente por |β_j(X_std)|; |β_j| <= {zero_tol:.1e} => 'zeroed_lasso' (0,0), caso contrário => 'selected'",
            detail="Preserva coeficientes zerados (não completa Top 3/5/10 artificialmente) e distingue zero L1 de resultado indisponível.",
        ),
        MethodCriteriaEntry(
            criterion="Universos amplo vs. parcimonioso e convergência",
            rule="Sem poda de identidades exatas OLS; audita ConvergenceWarning explicitamente",
            detail="Divergências de convergência marcam converged=False sem declarar convergência falsa.",
        ),
    )


def _resolve_cv_splits(
    prepared: PreparedFeatureSelectionData,
    y_vals: np.ndarray,
    data_split: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seleciona divisões temporais sem vazamento de validação/teste para o GridSearchCV."""
    n_obs = int(y_vals.size)
    raw_cv = (
        extract_dev_fold_cv_indices(prepared)
        if str(data_split).strip().lower() == "dev"
        else build_expanding_internal_cv(n_obs)
    )
    if not raw_cv and str(data_split).strip().lower() == "dev":
        raw_cv = build_expanding_internal_cv(n_obs)

    valid_cv: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in raw_cv:
        y_tr = y_vals[tr_idx]
        if y_tr.size >= 4 and float(np.std(y_tr, ddof=0)) > 1e-12 and va_idx.size >= 1:
            valid_cv.append((tr_idx, va_idx))
    return valid_cv


def _build_training_alpha_grid(
    y_earliest_train: np.ndarray,
    custom_alphas: Sequence[float] | None,
) -> tuple[list[float], bool]:
    """Constrói grade positiva de alphas usando apenas o 1º treino do CV (ou grade explícita)."""
    if custom_alphas is not None:
        cleaned = sorted({float(a) for a in custom_alphas})
        if not cleaned or any((not np.isfinite(a)) or a <= 0.0 for a in cleaned):
            raise ValueError(f"Grade de alphas do LASSO inválida: {custom_alphas}. Todos devem ser positivos e finitos.")
        return cleaned, False

    y_std_base = float(np.std(y_earliest_train, ddof=0))
    scale = y_std_base if np.isfinite(y_std_base) and y_std_base > 1e-12 else 1.0
    grid = sorted({float(f * scale) for f in DEFAULT_LASSO_ALPHA_FACTORS if f * scale > 0.0})
    return grid, True


def _evaluate_lasso_folds(
    prepared: PreparedFeatureSelectionData,
    valid_cols: list[str],
    best_alpha: float,
    max_iter: int,
    tol: float,
    seed: int,
    coef_zero_tol: float,
) -> tuple[list[dict[str, Any]], float, int]:
    """Avalia LASSO isoladamente em cada fold expansivo registrando médias/desvios do scaler."""
    fold_evals: list[dict[str, Any]] = []
    t_fold_acc = 0.0
    fold_conv_warnings = 0

    for fs in prepared.splits.folds:
        t0 = time.perf_counter()
        X_tr_f, y_tr_f, _, X_va_f, y_va_f, _ = prepared.get_fold_training_data(fs.fold)
        cols_f = [
            c for c in valid_cols
            if c in X_tr_f.columns
            and np.all(np.isfinite(X_tr_f[c].to_numpy(dtype=float)))
            and float(np.std(X_tr_f[c].to_numpy(dtype=float), ddof=0)) > 1e-12
        ]
        yv_tr = y_tr_f.to_numpy(dtype=float)
        yv_va = y_va_f.to_numpy(dtype=float)
        if len(yv_tr) < 5 or float(np.std(yv_tr, ddof=0)) <= 1e-12 or not cols_f:
            t_fold_acc += (time.perf_counter() - t0) * 1000.0
            fold_evals.append({"fold": fs.fold, "applicable": False, "reason": "Alvo/preditores insuficientes no fold."})
            continue

        pipe_f = Pipeline([
            ("scaler", StandardScaler()),
            ("lasso", Lasso(alpha=best_alpha, max_iter=max_iter, tol=tol, random_state=seed)),
        ])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            pipe_f.fit(X_tr_f[cols_f], yv_tr)
        conv_warns_here = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))
        fold_conv_warnings += conv_warns_here

        sc_f = pipe_f.named_steps["scaler"]
        la_f = pipe_f.named_steps["lasso"]
        converged_f = (conv_warns_here == 0) and (int(la_f.n_iter_) < int(max_iter))

        tr_metrics = compute_regression_metrics(yv_tr, pipe_f.predict(X_tr_f[cols_f]))
        va_metrics = compute_regression_metrics(yv_va, pipe_f.predict(X_va_f[cols_f]))
        baselines = compute_temporal_baselines(yv_tr, yv_va)
        gaps = compare_train_val_gap(tr_metrics, va_metrics)

        n_nz_f = int(np.sum(np.abs(la_f.coef_) > coef_zero_tol))
        t_fold_acc += (time.perf_counter() - t0) * 1000.0

        fold_evals.append({
            "fold": fs.fold,
            "applicable": True,
            "n_train": int(len(yv_tr)),
            "n_val": int(len(yv_va)),
            "n_features": len(cols_f),
            "n_selected": n_nz_f,
            "n_zeroed": len(cols_f) - n_nz_f,
            "converged": bool(converged_f),
            "n_iter": int(la_f.n_iter_),
            "scaler_train_means": {c: float(m) for c, m in zip(cols_f, sc_f.mean_)},
            "scaler_train_scales": {c: float(s) for c, s in zip(cols_f, sc_f.scale_)},
            "train": tr_metrics,
            "val": va_metrics,
            "gaps": gaps,
            "baselines": baselines,
        })

    return fold_evals, t_fold_acc, fold_conv_warnings


def run_lasso_selection(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    alphas: Sequence[float] | None = None,
    max_iter: int = DEFAULT_LASSO_MAX_ITER,
    tol: float = DEFAULT_LASSO_TOL,
    coef_zero_tol: float = DEFAULT_LASSO_COEF_ZERO_TOL,
    random_state: int | None = None,
) -> MethodResult:
    """Executa regressão LASSO com Pipeline(StandardScaler, Lasso) sob GridSearchCV temporal."""
    t_total_start = time.perf_counter()
    if int(max_iter) < 10 or float(tol) <= 0.0 or float(coef_zero_tol) < 0.0:
        raise ValueError("Parâmetros numéricos inválidos para LASSO (max_iter >= 10, tol > 0, coef_zero_tol >= 0).")

    seed = int(prepared.effective_config.random_state if random_state is None else random_state)
    method = "lasso"
    method_label = P3_METHOD_LABELS[method]

    try:
        sl = extract_training_slice(prepared, data_split=data_split, fold=fold)
    except ValueError as exc:
        if str(data_split).strip().lower() == "test":
            raise
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared,
            scope_label=f"fold_{fold}" if data_split == "fold" and fold is not None else str(data_split),
            effective_extra={"data_split": data_split, "fold": fold, "random_state": seed},
            excluded_attributes=[dict(r) for r in prepared.excluded_features],
            criteria_table=_lasso_criteria_table(None, 0, float(coef_zero_tol), int(max_iter), seed),
            warnings=[], limitations=LASSO_LIMITATIONS, reason=str(exc),
        )

    n_obs = int(len(sl.y))
    y_vals = sl.y.to_numpy(dtype=float)
    y_finite = bool(n_obs > 0 and np.all(np.isfinite(y_vals)))
    y_std = float(np.std(y_vals, ddof=0)) if y_finite else 0.0
    valid_cols, exclusions, split_warnings = filter_valid_correlation_predictors(sl.X, sl.base_exclusions)

    if n_obs < 8 or not y_finite or y_std <= 1e-12 or not valid_cols:
        if n_obs < 8:
            reason = f"Amostra insuficiente (n={n_obs} < 8) para validação temporal GridSearchCV do LASSO."
        elif not y_finite or y_std <= 1e-12:
            reason = f"Alvo '{prepared.effective_config.target}' constante ou não finito no recorte '{sl.scope_label}'."
        else:
            reason = f"Nenhum atributo não constante disponível em '{sl.scope_label}'."
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={"data_split": data_split, "fold": fold, "n_obs": n_obs, "random_state": seed},
            excluded_attributes=exclusions,
            criteria_table=_lasso_criteria_table(None, 0, float(coef_zero_tol), int(max_iter), seed),
            warnings=split_warnings, limitations=LASSO_LIMITATIONS, reason=reason,
        )

    cv_splits = _resolve_cv_splits(prepared, y_vals, data_split)
    if not cv_splits:
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={"data_split": data_split, "fold": fold, "n_obs": n_obs, "random_state": seed},
            excluded_attributes=exclusions,
            criteria_table=_lasso_criteria_table(None, 0, float(coef_zero_tol), int(max_iter), seed),
            warnings=split_warnings, limitations=LASSO_LIMITATIONS,
            reason=f"Divisões temporais internas inviáveis em '{sl.scope_label}' para seleção de alpha via MAE.",
        )

    alpha_grid, grid_is_scale_adaptive = _build_training_alpha_grid(y_vals[cv_splits[0][0]], alphas)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", Lasso(max_iter=int(max_iter), tol=float(tol), random_state=seed)),
    ])
    grid_search = GridSearchCV(
        estimator=pipe,
        param_grid={"lasso__alpha": alpha_grid},
        cv=cv_splits,
        scoring="neg_mean_absolute_error",
        refit=False,
        n_jobs=1,
    )

    t_gs0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as gs_caught:
        warnings.simplefilter("always", ConvergenceWarning)
        grid_search.fit(sl.X[valid_cols], y_vals)
    grid_search_ms = (time.perf_counter() - t_gs0) * 1000.0
    gs_conv_warns = sum(1 for w in gs_caught if issubclass(w.category, ConvergenceWarning))

    best_alpha = float(grid_search.best_params_["lasso__alpha"])
    at_min_bound = bool(np.isclose(best_alpha, min(alpha_grid)))
    at_max_bound = bool(np.isclose(best_alpha, max(alpha_grid)))

    # Ajuste final separado sobre todo o recorte de treino correspondente (mantendo tempos medidos à parte)
    t_final0 = time.perf_counter()
    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", Lasso(alpha=best_alpha, max_iter=int(max_iter), tol=float(tol), random_state=seed)),
    ])
    with warnings.catch_warnings(record=True) as final_caught:
        warnings.simplefilter("always", ConvergenceWarning)
        final_pipe.fit(sl.X[valid_cols], y_vals)
    final_fit_ms = (time.perf_counter() - t_final0) * 1000.0

    final_conv_warns = sum(1 for w in final_caught if issubclass(w.category, ConvergenceWarning))
    scaler_final = final_pipe.named_steps["scaler"]
    lasso_final = final_pipe.named_steps["lasso"]
    converged_final = (final_conv_warns == 0) and (int(lasso_final.n_iter_) < int(max_iter))
    converged_all = converged_final and (gs_conv_warns == 0)

    in_sample_metrics = compute_regression_metrics(y_vals, final_pipe.predict(sl.X[valid_cols]))

    fold_evals: list[dict[str, Any]] = []
    fold_eval_ms = 0.0
    fold_conv_warns = 0
    if str(data_split).strip().lower() == "dev" and prepared.splits.folds:
        fold_evals, fold_eval_ms, fold_conv_warns = _evaluate_lasso_folds(
            prepared, valid_cols, best_alpha, int(max_iter), float(tol), seed, float(coef_zero_tol),
        )

    coefs_std_x = np.asarray(lasso_final.coef_, dtype=float)
    z_tol = float(coef_zero_tol)
    rows_raw: list[dict[str, Any]] = []
    for idx_j, feat in enumerate(valid_cols):
        raw_c = float(coefs_std_x[idx_j])
        is_zero = abs(raw_c) <= z_tol
        clean_c = 0.0 if is_zero else raw_c
        scale_j = float(scaler_final.scale_[idx_j]) if scaler_final.scale_[idx_j] > 1e-12 else 1.0
        rows_raw.append({
            "feature": feat,
            "coef_std_x": clean_c,
            "abs_coef_std_x": abs(clean_c),
            "coef_orig_x": clean_c / scale_j,
            "coef_xy_std": clean_c / y_std if y_std > 1e-12 else 0.0,
            "scaler_mean": float(scaler_final.mean_[idx_j]),
            "scaler_scale": scale_j,
            "is_zero": is_zero,
        })

    rows_raw.sort(key=lambda d: (-d["abs_coef_std_x"], d["feature"]))
    ranks = compute_average_ranks([d["abs_coef_std_x"] for d in rows_raw], descending=True)

    tf_name = prepared.effective_config.temporal_transform
    ranking_entries: list[MethodRankingEntry] = []
    original_scores: dict[str, float | None] = {}
    selected_features: list[str] = []
    zeroed_features: list[str] = []

    for pos, (item, rk) in enumerate(zip(rows_raw, ranks)):
        feat = item["feature"]
        coef_val = float(item["coef_std_x"])
        abs_val = float(item["abs_coef_std_x"])
        is_zero = bool(item["is_zero"])
        red_note = sl.redundancy_notes.get(feat)

        if is_zero:
            sel_status = "zeroed_lasso"
            dir_cls = "zerado_l1"
            zeroed_features.append(feat)
        else:
            sel_status = "selected"
            dir_cls = "positiva" if coef_val > 0 else "negativa"
            selected_features.append(feat)

        label, unit = feature_display_meta(feat, sl.funnel_by_name, tf_name)
        original_scores[feat] = coef_val

        ranking_entries.append(
            MethodRankingEntry(
                rank=rk, feature=feat, label=label, unit=unit,
                score=coef_val, signed_value=coef_val, abs_value=abs_val,
                p_raw=None, p_adj=None, p_adj_secondary=None,
                selection_status=sel_status,
                in_top_3=(not is_zero) and (pos < 3),
                in_top_5=(not is_zero) and (pos < 5),
                in_top_10=(not is_zero) and (pos < 10),
                direction_class=dir_cls, n_obs=n_obs,
                extra=deep_freeze_value({
                    "coef_std_x": coef_val,
                    "coef_orig_x": item["coef_orig_x"],
                    "coef_xy_std": item["coef_xy_std"],
                    "sign": (0 if is_zero else (1 if coef_val > 0 else -1)),
                    "is_zeroed": is_zero,
                    "alpha_selected": best_alpha,
                    "scaler_mean": item["scaler_mean"],
                    "scaler_scale": item["scaler_scale"],
                    "redundancy_note": red_note,
                }),
            )
        )

    all_zeroed = len(selected_features) == 0
    cv_curve = [
        {
            "alpha": float(grid_search.cv_results_["param_lasso__alpha"][i]),
            "mean_val_mae": float(-grid_search.cv_results_["mean_test_score"][i]),
            "std_val_mae": float(grid_search.cv_results_["std_test_score"][i]),
            "rank_test_score": int(grid_search.cv_results_["rank_test_score"][i]),
        }
        for i in range(len(alpha_grid))
    ]

    calc_warnings = list(split_warnings)
    if at_min_bound or at_max_bound:
        side = "inferior" if at_min_bound else "superior"
        calc_warnings.append(
            f"O alpha selecionado ({best_alpha:.6g}) situou-se na extremidade {side} da grade avaliada."
        )
    if all_zeroed:
        calc_warnings.append(
            f"LASSO zerou todos os {len(valid_cols)} coeficientes sob alpha={best_alpha:.6g} (resultado preservado sem ajuste manual)."
        )
    if not converged_final:
        calc_warnings.append(
            f"Alerta de convergência LASSO no ajuste final (n_iter={int(lasso_final.n_iter_)}, ConvergenceWarnings={final_conv_warns})."
        )
    elif gs_conv_warns > 0 or fold_conv_warns > 0:
        calc_warnings.append(
            f"ConvergenceWarning capturado durante o GridSearchCV ou avaliação por folds ({gs_conv_warns + fold_conv_warns} ocorrência(s))."
        )
    recon_warn, recon_info = check_contemporaneous_target_reconstruction_warning(prepared, sl.X, sl.y)
    if recon_warn:
        calc_warnings.append(recon_warn)

    dropped_in_split = [c for c in sl.X.columns if c not in set(valid_cols)]
    status = "partial" if (dropped_in_split or not converged_final or all_zeroed) else "ok"
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update({
        "method": method, "data_split": data_split, "fold": fold, "n_obs": n_obs,
        "p_evaluated": len(valid_cols), "pruned_in_split": dropped_in_split,
        "alpha_selected": best_alpha, "alpha_grid": alpha_grid,
        "alpha_grid_scale_adaptive_from_earliest_train": grid_is_scale_adaptive,
        "alpha_selection_metric": "neg_mean_absolute_error",
        "max_iter": int(max_iter), "tol": float(tol), "coef_zero_tol": z_tol,
        "random_state": seed, "scaler_fit_scope": sl.scope_label,
    })

    evidence = {
        "n_obs": n_obs,
        "p_evaluated": len(valid_cols),
        "alpha_selected": best_alpha,
        "alpha_at_min_boundary": at_min_bound,
        "alpha_at_max_boundary": at_max_bound,
        "alpha_grid": alpha_grid,
        "cv_curve": cv_curve,
        "intercept": float(lasso_final.intercept_),
        "target_std_train": y_std,
        "n_selected": len(selected_features),
        "n_zeroed": len(zeroed_features),
        "selected_features": selected_features,
        "zeroed_features": zeroed_features,
        "all_coefficients_zeroed": all_zeroed,
        "converged_final": bool(converged_final),
        "converged_all": bool(converged_all),
        "n_iter_final": int(lasso_final.n_iter_),
        "convergence_warnings_gs": gs_conv_warns,
        "convergence_warnings_final": final_conv_warns,
        "convergence_warnings_folds": fold_conv_warns,
        "scaler_fit_scope": sl.scope_label,
        "scaler_fitted_means": {c: float(m) for c, m in zip(valid_cols, scaler_final.mean_)},
        "scaler_fitted_scales": {c: float(s) for c, s in zip(valid_cols, scaler_final.scale_)},
        "in_sample_metrics": in_sample_metrics,
        "fold_evaluations": fold_evals,
        "tuning_leakage_note": (
            "As métricas nos mesmos folds do GridSearchCV servem apenas ao ajuste interno de alpha; "
            "não representam avaliação preditiva independente fora da amostra."
        ),
        "timings_ms": {
            "grid_search_ms": round(grid_search_ms, 3),
            "final_fit_ms": round(final_fit_ms, 3),
            "fold_eval_ms": round(fold_eval_ms, 3),
            "total_ms": round(total_ms, 3),
        },
        "contemporaneous_reconstruction": recon_info,
        "scope_notice": prepared.scope_notice,
    }

    return MethodResult(
        method=method, method_label=method_label, status=status, applicable=True,
        requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
        effective_config=deep_freeze_value(eff_cfg), data_scope_label=sl.scope_label,
        evaluated_universe=tuple(r.feature for r in ranking_entries),
        excluded_attributes=tuple(deep_freeze_value(r) for r in exclusions),
        full_ranking=tuple(ranking_entries), original_scores=deep_freeze_value(original_scores),
        criteria_table=_lasso_criteria_table(best_alpha, len(alpha_grid), z_tol, int(max_iter), seed),
        warnings=tuple(dict.fromkeys([*sl.base_warnings, *calc_warnings])),
        limitations=LASSO_LIMITATIONS, interpretation_evidence=deep_freeze_value(evidence),
        unavailability_reason=None,
    )
