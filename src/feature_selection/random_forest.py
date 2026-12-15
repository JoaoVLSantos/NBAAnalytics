"""
random_forest.py
================
Módulo independente de seleção de atributos por Random Forest Feature Importance
(MDI — Mean Decrease in Impurity) com hiperparâmetros conservadores para n ≈ 55–76
e análise complementar opcional de Permutation Importance em MAE sobre os folds
expansivos de validação temporal (nunca no teste reservado).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from ._method_common import (
    build_unavailable_method_result,
    compute_average_ranks,
    extract_training_slice,
    feature_display_meta,
    filter_valid_correlation_predictors,
)
from ._ml_eval import (
    compare_train_val_gap,
    compute_regression_metrics,
    compute_temporal_baselines,
)
from .config import (
    DEFAULT_PERMUTATION_N_REPEATS,
    DEFAULT_RF_MAX_DEPTH,
    DEFAULT_RF_MAX_FEATURES,
    DEFAULT_RF_MIN_SAMPLES_LEAF,
    DEFAULT_RF_MIN_SAMPLES_SPLIT,
    DEFAULT_RF_N_ESTIMATORS,
    DEFAULT_RF_N_JOBS,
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

RF_LIMITATIONS: tuple[str, ...] = (
    "Importância MDI mede redução média de impureza MSE nas árvores de treinamento; NÃO mede causalidade, probabilidade de acerto ou contribuição percentual para o valor previsto.",
    "Importâncias individuais MDI não identificam explicitamente quais pares de atributos interagem, e variáveis contínuas ou altamente correlacionadas dividem impureza entre si.",
    "Em amostras pequenas (n ≈ 28–60 por equipe), florestas rasas reduzem overfitting mas podem ter árvores degeneradas sem divisões (importâncias todas nulas) quando o sinal é fraco.",
    "Permutation Importance complementar em séries temporais quebra a dependência serial e correlações condicionais entre preditores; desvios padrão entre repetições NÃO são intervalos de confiança inferenciais.",
)


def _rf_criteria_table(
    n_estimators: int,
    max_depth: int | None,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: str | int | float,
    n_jobs: int,
    seed: int,
    n_features: int,
) -> tuple[MethodCriteriaEntry, ...]:
    """Tabela de critérios matemáticos e hiperparâmetros conservadores da Random Forest."""
    mean_thresh = 1.0 / max(1, n_features)
    return (
        MethodCriteriaEntry(
            criterion="Definição MDI e agregação entre árvores",
            rule="Imp_j = (1/B) Σ_b Σ_{t∈T_b: v(t)=j} (n_t/n_b)·ΔMSE_t, normalizada para soma Σ Imp_j = 1",
            detail="Cada árvore particiona o espaço ortogonalmente reduzindo MSE ponderado pela fração de amostras no nó.",
        ),
        MethodCriteriaEntry(
            criterion="Hiperparâmetros conservadores (n pequeno / Vercel)",
            rule=f"B={n_estimators}, max_depth={max_depth}, min_split={min_samples_split}, min_leaf={min_samples_leaf}, max_feat={max_features}, n_jobs={n_jobs}, seed={seed}",
            detail="Profundidade e folhas mínimas restringem variância em n ≈ 28–60; n_jobs=1 limita uso de CPU/memória.",
        ),
        MethodCriteriaEntry(
            criterion="Ordenação e seleção nominal",
            rule=f"Decrescente por MDI (empates: posto médio); selecionada se Imp_j > 1/p ({mean_thresh:.4f})",
            detail="Top 3/5/10 fatiados sem alterar o ranking completo; florestas sem divisões mantêm MDI=0,0.",
        ),
        MethodCriteriaEntry(
            criterion="Permutation Importance complementar (validação)",
            rule="Queda média de (−MAE) ao permutar X_j na validação dos folds (sem usar o teste reservado)",
            detail="Preserva importâncias negativas originais (nunca zeradas); analisa sensibilidade fora do treino.",
        ),
    )


def _evaluate_rf_folds_and_permutation(
    prepared: PreparedFeatureSelectionData,
    valid_cols: list[str],
    rf_params: dict[str, Any],
    *,
    compute_permutation: bool,
    n_repeats: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float | None]], float, float]:
    """Ajusta RF por fold de treino e mede erro + Permutation Importance na validação."""
    fold_evals: list[dict[str, Any]] = []
    perm_by_feat: dict[str, list[tuple[float, float]]] = {c: [] for c in valid_cols}
    t_fold_acc = 0.0
    t_perm_acc = 0.0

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

        rf_f = RandomForestRegressor(**rf_params)
        rf_f.fit(X_tr_f[cols_f], yv_tr)
        tr_metrics = compute_regression_metrics(yv_tr, rf_f.predict(X_tr_f[cols_f]))
        va_metrics = compute_regression_metrics(yv_va, rf_f.predict(X_va_f[cols_f]))
        baselines = compute_temporal_baselines(yv_tr, yv_va)
        gaps = compare_train_val_gap(tr_metrics, va_metrics)
        t_fold_acc += (time.perf_counter() - t0) * 1000.0

        perm_map: dict[str, dict[str, float]] = {}
        if compute_permutation and len(yv_va) >= 2:
            tp0 = time.perf_counter()
            perm_res = permutation_importance(
                rf_f,
                X_va_f[cols_f],
                yv_va,
                scoring="neg_mean_absolute_error",
                n_repeats=n_repeats,
                random_state=seed + fs.fold,
                n_jobs=1,
            )
            t_perm_acc += (time.perf_counter() - tp0) * 1000.0
            for idx_c, cname in enumerate(cols_f):
                pm = float(perm_res.importances_mean[idx_c])
                ps = float(perm_res.importances_std[idx_c])
                perm_map[cname] = {"mean": pm, "std": ps}
                perm_by_feat[cname].append((pm, ps))

        fold_evals.append({
            "fold": fs.fold,
            "applicable": True,
            "n_train": int(len(yv_tr)),
            "n_val": int(len(yv_va)),
            "n_features": len(cols_f),
            "train": tr_metrics,
            "val": va_metrics,
            "gaps": gaps,
            "baselines": baselines,
            "permutation_validation": perm_map,
        })

    perm_agg: dict[str, dict[str, float | None]] = {}
    for c in valid_cols:
        pairs = perm_by_feat[c]
        if not pairs:
            perm_agg[c] = {"mean": None, "std_across_folds": None, "mean_repeat_std": None, "n_folds": 0}
        else:
            means = np.asarray([p[0] for p in pairs], dtype=float)
            stds = np.asarray([p[1] for p in pairs], dtype=float)
            perm_agg[c] = {
                "mean": float(np.mean(means)),
                "std_across_folds": float(np.std(means, ddof=0)),
                "mean_repeat_std": float(np.mean(stds)),
                "n_folds": len(pairs),
            }
    return fold_evals, perm_agg, t_fold_acc, t_perm_acc


def run_random_forest_selection(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    n_estimators: int = DEFAULT_RF_N_ESTIMATORS,
    max_depth: int | None = DEFAULT_RF_MAX_DEPTH,
    min_samples_split: int = DEFAULT_RF_MIN_SAMPLES_SPLIT,
    min_samples_leaf: int = DEFAULT_RF_MIN_SAMPLES_LEAF,
    max_features: str | int | float = DEFAULT_RF_MAX_FEATURES,
    n_jobs: int = DEFAULT_RF_N_JOBS,
    random_state: int | None = None,
    compute_permutation: bool = True,
    permutation_n_repeats: int = DEFAULT_PERMUTATION_N_REPEATS,
) -> MethodResult:
    """Executa ranking completo por Random Forest (MDI) no desenvolvimento ou treino do fold."""
    t_total_start = time.perf_counter()
    if int(n_estimators) < 1 or int(min_samples_split) < 2 or int(min_samples_leaf) < 1:
        raise ValueError("Hiperparâmetros de Random Forest inválidos (n_estimators >= 1, split >= 2, leaf >= 1).")
    if max_depth is not None and int(max_depth) < 1:
        raise ValueError(f"max_depth inválido: {max_depth}.")
    if int(permutation_n_repeats) < 1:
        raise ValueError(f"permutation_n_repeats inválido: {permutation_n_repeats}.")

    seed = int(prepared.effective_config.random_state if random_state is None else random_state)
    method = "random_forest"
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
            criteria_table=_rf_criteria_table(
                n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, n_jobs, seed, 1,
            ),
            warnings=[], limitations=RF_LIMITATIONS, reason=str(exc),
        )

    n_obs = int(len(sl.y))
    y_vals = sl.y.to_numpy(dtype=float)
    y_finite = bool(n_obs > 0 and np.all(np.isfinite(y_vals)))
    y_std = float(np.std(y_vals, ddof=0)) if y_finite else 0.0
    valid_cols, exclusions, split_warnings = filter_valid_correlation_predictors(sl.X, sl.base_exclusions)
    criteria_table = _rf_criteria_table(
        int(n_estimators), max_depth, int(min_samples_split), int(min_samples_leaf),
        max_features, int(n_jobs), seed, max(1, len(valid_cols)),
    )

    if n_obs < 5 or not y_finite or y_std <= 1e-12 or not valid_cols:
        if n_obs < 5:
            reason = f"Amostra insuficiente (n={n_obs} < 5) para ajuste de árvores Random Forest."
        elif not y_finite or y_std <= 1e-12:
            reason = f"Alvo '{prepared.effective_config.target}' constante ou não finito no recorte '{sl.scope_label}'."
        else:
            reason = f"Nenhum atributo não constante disponível em '{sl.scope_label}'."
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={"data_split": data_split, "fold": fold, "n_obs": n_obs, "random_state": seed},
            excluded_attributes=exclusions, criteria_table=criteria_table, warnings=split_warnings,
            limitations=RF_LIMITATIONS, reason=reason,
        )

    rf_params: dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth) if max_depth is not None else None,
        "min_samples_split": int(min_samples_split),
        "min_samples_leaf": int(min_samples_leaf),
        "max_features": max_features,
        "random_state": seed,
        "n_jobs": int(n_jobs),
    }

    t_fit0 = time.perf_counter()
    rf_model = RandomForestRegressor(**rf_params)
    rf_model.fit(sl.X[valid_cols], y_vals)
    rf_fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    importances = np.asarray(rf_model.feature_importances_, dtype=float)
    imp_sum = float(np.sum(importances))
    has_splits = any(int(est.tree_.node_count) > 1 for est in rf_model.estimators_)
    degenerate_no_splits = bool((not has_splits) or imp_sum <= 1e-12)
    imp_unit_verified = bool(has_splits and abs(imp_sum - 1.0) <= 1e-8)

    in_sample_metrics = compute_regression_metrics(y_vals, rf_model.predict(sl.X[valid_cols]))

    fold_evals: list[dict[str, Any]] = []
    perm_agg: dict[str, dict[str, float | None]] = {
        c: {"mean": None, "std_across_folds": None, "mean_repeat_std": None, "n_folds": 0}
        for c in valid_cols
    }
    fold_eval_ms = 0.0
    perm_ms = 0.0
    if str(data_split).strip().lower() == "dev" and prepared.splits.folds:
        fold_evals, perm_agg, fold_eval_ms, perm_ms = _evaluate_rf_folds_and_permutation(
            prepared,
            valid_cols,
            rf_params,
            compute_permutation=bool(compute_permutation),
            n_repeats=int(permutation_n_repeats),
            seed=seed,
        )

    uniform_thresh = 1.0 / float(len(valid_cols))
    rows_raw = [
        {
            "feature": feat,
            "mdi": 0.0 if abs(float(imp_val)) <= 1e-15 else float(imp_val),
            "perm": perm_agg[feat],
        }
        for feat, imp_val in zip(valid_cols, importances)
    ]
    rows_raw.sort(key=lambda d: (-d["mdi"], d["feature"]))
    ranks = compute_average_ranks([d["mdi"] for d in rows_raw], descending=True)

    tf_name = prepared.effective_config.temporal_transform
    ranking_entries: list[MethodRankingEntry] = []
    original_scores: dict[str, float | None] = {}
    for pos, (item, rk) in enumerate(zip(rows_raw, ranks)):
        feat = item["feature"]
        mdi_val = float(item["mdi"])
        mdi_zero = bool(mdi_val <= 1e-12)
        above_mean = bool((not mdi_zero) and mdi_val > uniform_thresh)
        red_note = sl.redundancy_notes.get(feat)
        sel_status = "selected" if above_mean else ("flagged_redundant" if red_note else "not_selected")
        dir_cls = "mdi_nula" if mdi_zero else "importancia_nao_negativa"
        label, unit = feature_display_meta(feat, sl.funnel_by_name, tf_name)
        original_scores[feat] = mdi_val
        p_info = item["perm"]

        ranking_entries.append(
            MethodRankingEntry(
                rank=rk, feature=feat, label=label, unit=unit,
                score=mdi_val, signed_value=None, abs_value=mdi_val,
                p_raw=None, p_adj=None, p_adj_secondary=None,
                selection_status=sel_status,
                in_top_3=pos < 3, in_top_5=pos < 5, in_top_10=pos < 10,
                direction_class=dir_cls, n_obs=n_obs,
                extra=deep_freeze_value({
                    "mdi_importance": mdi_val,
                    "mdi_is_zero": mdi_zero,
                    "above_uniform_threshold": above_mean,
                    "uniform_threshold": uniform_thresh,
                    "perm_importance_mean": p_info["mean"],
                    "perm_importance_std_across_folds": p_info["std_across_folds"],
                    "perm_repeat_std_mean": p_info["mean_repeat_std"],
                    "perm_n_folds": p_info["n_folds"],
                    "redundancy_note": red_note,
                }),
            )
        )

    calc_warnings = list(split_warnings)
    if degenerate_no_splits:
        calc_warnings.append(
            "Floresta degenerada sem divisões válidas no recorte (todas as importâncias MDI são 0,0)."
        )
    recon_warn, recon_info = check_contemporaneous_target_reconstruction_warning(prepared, sl.X, sl.y)
    if recon_warn:
        calc_warnings.append(recon_warn)

    dropped_in_split = [c for c in sl.X.columns if c not in set(valid_cols)]
    status = "partial" if (dropped_in_split or degenerate_no_splits) else "ok"
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update({
        "method": method, "data_split": data_split, "fold": fold, "n_obs": n_obs,
        "p_evaluated": len(valid_cols), "pruned_in_split": dropped_in_split,
        "uniform_importance_threshold": uniform_thresh,
        "compute_permutation": bool(compute_permutation and bool(fold_evals)),
        "permutation_scoring": "neg_mean_absolute_error",
        "permutation_n_repeats": int(permutation_n_repeats),
        **rf_params,
    })

    evidence = {
        "n_obs": n_obs,
        "p_evaluated": len(valid_cols),
        "importance_sum": imp_sum,
        "importance_sum_is_unit": imp_unit_verified,
        "has_tree_splits": has_splits,
        "degenerate_no_splits": degenerate_no_splits,
        "in_sample_metrics": in_sample_metrics,
        "fold_evaluations": fold_evals,
        "permutation_summary": perm_agg,
        "timings_ms": {
            "rf_fit_ms": round(rf_fit_ms, 3),
            "fold_eval_ms": round(fold_eval_ms, 3),
            "permutation_importance_ms": round(perm_ms, 3),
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
        criteria_table=criteria_table, warnings=tuple(dict.fromkeys([*sl.base_warnings, *calc_warnings])),
        limitations=RF_LIMITATIONS, interpretation_evidence=deep_freeze_value(evidence),
        unavailability_reason=None,
    )
