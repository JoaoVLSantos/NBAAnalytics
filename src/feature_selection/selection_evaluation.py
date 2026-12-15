"""
selection_evaluation.py
=======================
Avaliação preditiva complementar enxuta dos subconjuntos selecionados usando um único
estimador consistente (`Pipeline(StandardScaler, Ridge(alpha=1.0))`), comparando:
- Baseline da média histórica do treinamento.
- Baseline do último valor observado causal (y_{t-1}).
- Conjunto completo elegível no treino.
- Top 3, Top 5 e Top 10 selecionados dentro de cada fold (jamais usando ranking do dev todo).

Mantém separação explícita entre validação temporal interativa e avaliação final travada no
teste reservado (proibido usar o teste para escolher métodos, transformações ou hiperparâmetros).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ._ml_eval import compute_regression_metrics, compute_temporal_baselines
from .contracts import PreparedFeatureSelectionData, deep_freeze_value
from .contracts_hybrid import SelectionEvaluationReport
from .hybrid_ranking import DEFAULT_HYBRID_METHODS, compute_hybrid_ranking
from .stability import _run_method_in_fold

EVAL_RIDGE_ALPHA: float = 1.0

EVALUATION_LIMITATIONS: tuple[str, ...] = (
    "Avaliação complementar usa estimador fixo comum (`Ridge alpha=1.0` com `StandardScaler` ajustado no treino) exclusivamente para comparar os conjuntos de atributos em igualdade de condições.",
    "No Escopo A (contemporâneo), ajustes sobre estatísticas da própria partida t representam reconstrução retrospectiva ou explicativa, NUNCA previsão do próximo jogo.",
    "Em amostras pequenas por fold (val=9, teste=14–15), diferenças métricas isoladas devem ser interpretadas com cautela junto à estabilidade temporal.",
)


def _fit_and_score_subset(
    X_tr,
    y_tr: np.ndarray,
    X_eval,
    y_eval: np.ndarray,
    selected_cols: list[str],
    mean_baseline_eval_mae: float | None,
) -> dict[str, Any]:
    """Ajusta Ridge(alpha=1.0) apenas nas colunas válidas no treino (ou modelo só intercepto se 0)."""
    valid_cols = [
        c for c in selected_cols
        if c in X_tr.columns
        and np.all(np.isfinite(X_tr[c].to_numpy(dtype=float)))
        and float(np.std(X_tr[c].to_numpy(dtype=float), ddof=0)) > 1e-12
    ]
    if not valid_cols:
        # Modelo somente com intercepto (média do treino): válido e explicitamente distinto de indisponível
        mean_val = float(np.mean(y_tr))
        pred_tr = np.full(y_tr.size, mean_val, dtype=float)
        pred_ev = np.full(y_eval.size, mean_val, dtype=float)
        tr_m = compute_regression_metrics(y_tr, pred_tr)
        ev_m = compute_regression_metrics(y_eval, pred_ev)
        rel_imp = (
            float((mean_baseline_eval_mae - ev_m["mae"]) / mean_baseline_eval_mae * 100.0)
            if (mean_baseline_eval_mae and mean_baseline_eval_mae > 1e-12 and ev_m["mae"] is not None)
            else 0.0
        )
        return {
            "applicable": True,
            "model_type": "intercept_only",
            "effective_n_features": 0,
            "features_used": [],
            "train": tr_m,
            "eval": ev_m,
            "relative_improvement_mae_pct": rel_imp,
        }

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=EVAL_RIDGE_ALPHA)),
    ])
    pipe.fit(X_tr[valid_cols], y_tr)
    tr_m = compute_regression_metrics(y_tr, pipe.predict(X_tr[valid_cols]))
    ev_m = compute_regression_metrics(y_eval, pipe.predict(X_eval[valid_cols]))
    rel_imp = (
        float((mean_baseline_eval_mae - ev_m["mae"]) / mean_baseline_eval_mae * 100.0)
        if (mean_baseline_eval_mae and mean_baseline_eval_mae > 1e-12 and ev_m["mae"] is not None)
        else None
    )
    return {
        "applicable": True,
        "model_type": "ridge_l2_standardized",
        "effective_n_features": len(valid_cols),
        "features_used": valid_cols,
        "train": tr_m,
        "eval": ev_m,
        "relative_improvement_mae_pct": rel_imp,
    }


def _select_sets_for_slice(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str,
    fold_id: int | None,
    methods: Sequence[str],
    include_vif: bool,
    weights: Mapping[str, float] | None,
    valid_train_cols: list[str],
) -> tuple[dict[str, list[str]], bool]:
    """Executa a seleção exclusivamente dentro do recorte informado para obter Completo e Top 3/5/10."""
    res_map = {
        m: (
            _run_method_in_fold(prepared, m, int(fold_id))
            if data_split == "fold"
            else _run_dev_method(prepared, m)
        )
        for m in methods
    }
    hyb = compute_hybrid_ranking(
        prepared, res_map, selected_methods=methods, include_vif=include_vif, weights=weights,
    )
    if not hyb.applicable:
        return {"full": valid_train_cols, "top_3": [], "top_5": [], "top_10": []}, False

    has_sig = hyb.has_discriminative_signal
    sets = {
        "full": list(valid_train_cols),
        "top_3": [e.feature for e in hyb.top_k(3)] if has_sig else [],
        "top_5": [e.feature for e in hyb.top_k(5)] if has_sig else [],
        "top_10": [e.feature for e in hyb.top_k(10)] if has_sig else [],
    }
    return sets, has_sig


def _run_dev_method(prepared: PreparedFeatureSelectionData, m: str):
    from .lasso import run_lasso_selection
    from .mutual_information import run_mutual_information_selection
    from .pearson import run_pearson_selection
    from .random_forest import run_random_forest_selection
    from .significance import run_significance_selection
    from .spearman import run_spearman_selection
    from .vif import run_vif_selection

    runners = {
        "pearson": run_pearson_selection,
        "spearman": run_spearman_selection,
        "significance": run_significance_selection,
        "vif": run_vif_selection,
        "mutual_information": run_mutual_information_selection,
        "random_forest": lambda p, data_split="dev": run_random_forest_selection(p, data_split=data_split, compute_permutation=False),
        "lasso": run_lasso_selection,
    }
    return runners[m](prepared, data_split="dev")


def _aggregate_subset_metrics(per_fold: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sumariza médias entre folds para Baselines, Full e Top 3/5/10 com ambas as métricas de melhoria."""
    agg: dict[str, Any] = {
        "baseline_mean_train": {},
        "baseline_last_observed": {},
        "full": {},
        "top_3": {},
        "top_5": {},
        "top_10": {},
    }
    for bl_key in ("mean_train", "last_observed"):
        maes = [float(f["baselines"][bl_key]["val"]["mae"]) for f in per_fold if f["baselines"][bl_key]["val"]["mae"] is not None]
        rmses = [float(f["baselines"][bl_key]["val"]["rmse"]) for f in per_fold if f["baselines"][bl_key]["val"]["rmse"] is not None]
        agg[f"baseline_{bl_key}"] = {
            "mean_eval_mae": float(np.mean(maes)) if maes else None,
            "mean_eval_rmse": float(np.mean(rmses)) if rmses else None,
        }

    bl_mean_mae = agg["baseline_mean_train"].get("mean_eval_mae")
    for key in ("full", "top_3", "top_5", "top_10"):
        maes = [float(f["models"][key]["eval"]["mae"]) for f in per_fold if f["models"][key]["eval"]["mae"] is not None]
        rmses = [float(f["models"][key]["eval"]["rmse"]) for f in per_fold if f["models"][key]["eval"]["rmse"] is not None]
        r2s = [float(f["models"][key]["eval"]["r2"]) for f in per_fold if f["models"][key]["eval"]["r2"] is not None]
        imps = [
            float(f["models"][key]["relative_improvement_mae_pct"])
            for f in per_fold
            if f["models"][key]["relative_improvement_mae_pct"] is not None
        ]
        n_effs = [int(f["models"][key]["effective_n_features"]) for f in per_fold]
        mean_mod_mae = float(np.mean(maes)) if maes else None
        rel_over_mean = (
            float(100.0 * (bl_mean_mae - mean_mod_mae) / bl_mean_mae)
            if (bl_mean_mae is not None and bl_mean_mae > 1e-12 and mean_mod_mae is not None)
            else None
        )
        agg[key] = {
            "mean_eval_mae": mean_mod_mae,
            "mean_eval_rmse": float(np.mean(rmses)) if rmses else None,
            "mean_eval_r2": float(np.mean(r2s)) if r2s else None,
            "rel_improvement_over_mean_mae_pct": rel_over_mean,
            "mean_rel_improvement_mae_pct": float(np.mean(imps)) if imps else None,
            "mean_effective_n_features": float(np.mean(n_effs)) if n_effs else 0.0,
        }
    return agg


def evaluate_temporal_selection_cv(
    prepared: PreparedFeatureSelectionData,
    *,
    methods: Sequence[str] | None = None,
    include_vif: bool = False,
    weights: Mapping[str, float] | None = None,
) -> SelectionEvaluationReport:
    """
    Compara Baseline, Conjunto Completo e Top 3/5/10 nos 3 folds expansivos temporais,
    executando a seleção separadamente dentro de cada treinamento de fold (sem usar teste).
    """
    req_methods = list(methods) if methods is not None else list(DEFAULT_HYBRID_METHODS)
    if include_vif and "vif" not in req_methods:
        req_methods.append("vif")

    per_fold: list[dict[str, Any]] = []
    warnings_out = list(prepared.warnings)

    for fs in prepared.splits.folds:
        X_tr_f, y_tr_f, _, X_va_f, y_va_f, _ = prepared.get_fold_training_data(fs.fold)
        yv_tr = y_tr_f.to_numpy(dtype=float)
        yv_va = y_va_f.to_numpy(dtype=float)
        valid_tr_cols = [
            str(c) for c in X_tr_f.columns
            if np.all(np.isfinite(X_tr_f[c].to_numpy(dtype=float)))
            and float(np.std(X_tr_f[c].to_numpy(dtype=float), ddof=0)) > 1e-12
        ]
        baselines = compute_temporal_baselines(yv_tr, yv_va)
        bl_mae = baselines["mean_train"]["val"]["mae"]
        subsets, has_sig = _select_sets_for_slice(
            prepared, data_split="fold", fold_id=fs.fold, methods=req_methods,
            include_vif=include_vif, weights=weights, valid_train_cols=valid_tr_cols,
        )
        models_out = {
            name: _fit_and_score_subset(X_tr_f, yv_tr, X_va_f, yv_va, cols, bl_mae)
            for name, cols in subsets.items()
        }
        for k_val in (3, 5, 10):
            eff_n = models_out[f"top_{k_val}"]["effective_n_features"]
            if eff_n < k_val and eff_n > 0:
                warnings_out.append(
                    f"Fold {fs.fold} Top {k_val}: apenas {eff_n} atributo(s) válido(s) disponível(is) (< {k_val})."
                )
        per_fold.append({
            "fold": fs.fold,
            "n_train": int(len(yv_tr)),
            "n_val": int(len(yv_va)),
            "has_discriminative_signal": has_sig,
            "baselines": baselines,
            "models": models_out,
        })

    if prepared.effective_config.scope == "contemporaneo":
        warnings_out.append(
            "Escopo A (contemporâneo): métricas sobre estatísticas da mesma partida refletem associação/reconstrução retrospectiva, NUNCA previsão do próximo jogo."
        )

    return SelectionEvaluationReport(
        evaluation_mode="internal_cv_validation",
        protocol_label="Validação temporal expansiva dentro do desenvolvimento (teste reservado intocado)",
        estimator_name="Pipeline(StandardScaler, Ridge)",
        estimator_params=deep_freeze_value({"ridge_alpha": EVAL_RIDGE_ALPHA, "scaler": "StandardScaler"}),
        selection_basis=f"Seleção independente intra-fold por Ranking Híbrido ({', '.join(req_methods)})",
        scope=prepared.effective_config.scope,
        comparable_summary=deep_freeze_value(_aggregate_subset_metrics(per_fold)),
        per_fold_details=tuple(deep_freeze_value(r) for r in per_fold),
        warnings=tuple(dict.fromkeys(warnings_out)),
        limitations=EVALUATION_LIMITATIONS,
        heldout_protocol_locked=False,
    )


def evaluate_locked_heldout_test(
    prepared: PreparedFeatureSelectionData,
    *,
    protocol_locked: bool = False,
    expected_config_key: tuple[Any, ...] | None = None,
    methods: Sequence[str] | None = None,
    include_vif: bool = False,
    weights: Mapping[str, float] | None = None,
) -> SelectionEvaluationReport:
    """
    Interface analítica reservada para avaliação final travada no conjunto de teste (20%).
    Exige `protocol_locked=True` explícito (não exposto em rotas web públicas) e registra
    que a trava em código não substitui o congelamento prévio imutável da configuração.
    """
    if not protocol_locked:
        raise ValueError(
            "O conjunto de teste reservado exige protocolo previamente travado (`protocol_locked=True`) e jamais deve ser usado em busca interativa de configurações."
        )
    if expected_config_key is not None:
        actual_key = prepared.effective_config.analytical_cache_key(
            prepared.dataset_signature, prepared.game_ids_signature
        )
        if tuple(expected_config_key) != tuple(actual_key):
            raise ValueError("Configuração atual diverge do registro imutável pré-definido para o teste reservado.")

    req_methods = list(methods) if methods is not None else list(DEFAULT_HYBRID_METHODS)
    if include_vif and "vif" not in req_methods:
        req_methods.append("vif")

    X_dev, y_dev, _ = prepared.get_exploratory_dev_data()
    X_te, y_te, _ = prepared.get_heldout_test_data()
    yv_dev = y_dev.to_numpy(dtype=float)
    yv_te = y_te.to_numpy(dtype=float)

    valid_dev_cols = [
        str(c) for c in X_dev.columns
        if np.all(np.isfinite(X_dev[c].to_numpy(dtype=float)))
        and float(np.std(X_dev[c].to_numpy(dtype=float), ddof=0)) > 1e-12
    ]
    baselines = compute_temporal_baselines(yv_dev, yv_te)
    bl_mae = baselines["mean_train"]["val"]["mae"]
    subsets, has_sig = _select_sets_for_slice(
        prepared, data_split="dev", fold_id=None, methods=req_methods,
        include_vif=include_vif, weights=weights, valid_train_cols=valid_dev_cols,
    )
    models_out = {
        name: _fit_and_score_subset(X_dev, yv_dev, X_te, yv_te, cols, bl_mae)
        for name, cols in subsets.items()
    }
    block = [{
        "fold": "heldout_test",
        "n_train": int(len(yv_dev)),
        "n_val": int(len(yv_te)),
        "has_discriminative_signal": has_sig,
        "baselines": baselines,
        "models": models_out,
    }]
    warnings_out = list(prepared.warnings)
    warnings_out.append(
        "Governança: o parâmetro `protocol_locked=True` é guarda programática e não substitui o registro imutável prévio das configurações finais antes do teste."
    )
    if prepared.effective_config.scope == "contemporaneo":
        warnings_out.append(
            "Escopo A (contemporâneo) no teste: ajusta relações contemporâneas retrospectivas, NÃO previsão do próximo jogo."
        )

    return SelectionEvaluationReport(
        evaluation_mode="locked_heldout_test",
        protocol_label="Avaliação independente final no teste reservado (protocolo travado sobre seleção em dev)",
        estimator_name="Pipeline(StandardScaler, Ridge)",
        estimator_params=deep_freeze_value({"ridge_alpha": EVAL_RIDGE_ALPHA, "scaler": "StandardScaler"}),
        selection_basis=f"Conjuntos fixados exclusivamente sobre dev ({', '.join(req_methods)})",
        scope=prepared.effective_config.scope,
        comparable_summary=deep_freeze_value(_aggregate_subset_metrics(block)),
        per_fold_details=tuple(deep_freeze_value(r) for r in block),
        warnings=tuple(dict.fromkeys(warnings_out)),
        limitations=EVALUATION_LIMITATIONS,
        heldout_protocol_locked=True,
    )
