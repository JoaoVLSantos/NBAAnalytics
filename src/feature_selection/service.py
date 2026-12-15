"""
service.py
==========
Fachada enxuta dos casos de uso do Projeto 3 com cache limitado em memória.
Reutiliza resultados individuais cacheados ao calcular Ranking Híbrido, Diagnósticos
e Interpretação Científica; mantém Top K fora das chaves de ajuste e não presume
persistência do cache entre invocações serverless na Vercel.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from typing import Any, Mapping, Sequence

import pandas as pd

from ._diagnostics_consolidation import audit_contemporaneous_target_relations, consolidate_twelve_diagnostics
from .config import DEFAULT_FEATURE_POOL, DEFAULT_SCOPE, P3_ALL_METHODS, build_analysis_config
from .contracts import AnalysisConfig, MethodResult, PreparedFeatureSelectionData, deep_freeze_value
from .contracts_hybrid import HybridRankingResult, SelectionEvaluationReport, TemporalStabilityReport
from .diagnostics import DiagnosticsBundle, run_feature_diagnostics
from .hybrid_ranking import DEFAULT_HYBRID_METHODS, compute_hybrid_ranking
from .interpretation import build_scientific_narrative
from .lasso import run_lasso_selection
from .mutual_information import run_mutual_information_selection
from .pearson import run_pearson_selection
from .preprocessing import prepare_feature_selection_data
from .random_forest import run_random_forest_selection
from .selection_evaluation import evaluate_locked_heldout_test, evaluate_temporal_selection_cv
from .significance import run_significance_selection
from .spearman import run_spearman_selection
from .stability import compute_temporal_stability
from .theory import get_theory_content
from .vif import run_vif_selection


def _ds():
    """Importação sob demanda de data_store para evitar ciclo na inicialização do pacote."""
    from src import data_store

    return data_store


def _normalize_optional_dict(mapping: Mapping[str, Any] | None) -> str:
    if not mapping:
        return "{}"
    return json.dumps({str(k): mapping[k] for k in sorted(mapping.keys())}, sort_keys=True, ensure_ascii=False, default=str)


def _method_runner(method: str):
    runners = {
        "pearson": run_pearson_selection, "spearman": run_spearman_selection,
        "significance": run_significance_selection, "vif": run_vif_selection,
        "mutual_information": run_mutual_information_selection,
        "random_forest": run_random_forest_selection, "lasso": run_lasso_selection,
    }
    m = str(method).strip().lower()
    if m not in runners:
        raise ValueError(f"Método desconhecido '{method}'. Opções: {P3_ALL_METHODS}.")
    return runners[m]


def _config_from_analytical_key(analytical_key: tuple[Any, ...]) -> AnalysisConfig:
    """Reconstrói AnalysisConfig a partir da chave analítica normalizada."""
    (
        _dsig, meth_ver, team, target, scope, tf, pool, align_common,
        test_ratio, n_splits, val_block, min_tr, min_ols, _m, hp_json, seed, _gids,
    ) = analytical_key
    cfg = build_analysis_config(
        team=team, target=target, scope=scope, temporal_transform=tf, feature_pool=pool,
        align_common_dates=align_common, available_teams=_ds().get_teams(),
        test_ratio=test_ratio, n_expanding_splits=n_splits, val_block_size=val_block,
        min_train_obs=min_tr, min_ols_df_res=min_ols,
        hyperparams=json.loads(hp_json) if hp_json else {}, random_state=seed,
    )
    if meth_ver != cfg.methodology_version:
        cfg = replace(cfg, methodology_version=meth_ver)
    return cfg


def _normalized_key(prep: PreparedFeatureSelectionData) -> tuple[Any, ...]:
    raw_key = prep.effective_config.analytical_cache_key(prep.dataset_signature, prep.game_ids_signature)
    return raw_key[:13] + (None,) + raw_key[14:]


def _resolve_prepared(
    config: AnalysisConfig | None = None, *, df: pd.DataFrame | None = None,
    team: str = "BOS", target: str = "PTS", scope: str = DEFAULT_SCOPE,
    temporal_transform: str | None = None, feature_pool: str = DEFAULT_FEATURE_POOL,
    align_common_dates: bool = False, display_top_k: int | None = None,
) -> tuple[PreparedFeatureSelectionData, bool]:
    if df is not None:
        cfg = config if config is not None else build_analysis_config(
            team=team, target=target, scope=scope, temporal_transform=temporal_transform,
            feature_pool=feature_pool, align_common_dates=align_common_dates,
            available_teams=sorted(df["TEAM_ABBREVIATION"].astype(str).unique().tolist()),
            display_top_k=display_top_k,
        )
        return prepare_feature_selection_data(df, cfg, dataset_signature="custom_df"), False
    resolved = config if config is not None else build_analysis_config(
        team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates,
        available_teams=_ds().get_teams(), display_top_k=display_top_k,
    )
    return _ds().get_cached_fs_prepared(resolved), True


def _apply_display_top_k(res: MethodResult, display_top_k: int | None) -> MethodResult:
    req = dict(res.requested_config)
    if req.get("display_top_k") == display_top_k:
        return res
    req["display_top_k"] = display_top_k
    return replace(res, requested_config=deep_freeze_value(req))


@lru_cache(maxsize=64)
def _cached_method_inner(
    analytical_key: tuple[Any, ...], method: str, data_split: str, fold: int | None, extra_params_json: str,
) -> MethodResult:
    prep = _ds().get_cached_fs_prepared(_config_from_analytical_key(analytical_key))
    extra = json.loads(extra_params_json) if extra_params_json else {}
    return _method_runner(method)(prep, data_split=data_split, fold=fold, **extra)


@lru_cache(maxsize=24)
def _cached_hybrid_inner(
    analytical_key: tuple[Any, ...], methods_key: tuple[str, ...], include_vif: bool,
    vif_stage: str, weights_json: str, data_split: str, fold: int | None, compute_permutation: bool,
) -> HybridRankingResult:
    prep = _ds().get_cached_fs_prepared(_config_from_analytical_key(analytical_key))
    methods_to_run = list(methods_key) + (["vif"] if include_vif and "vif" not in methods_key else [])
    results_map = {
        m: _cached_method_inner(
            analytical_key, m, data_split, fold,
            _normalize_optional_dict({"compute_permutation": compute_permutation} if m == "random_forest" else None),
        )
        for m in methods_to_run
    }
    w_dict = json.loads(weights_json) if weights_json else None
    return compute_hybrid_ranking(
        prep, results_map, selected_methods=methods_key,
        include_vif=include_vif, vif_stage=vif_stage, weights=w_dict,
    )


@lru_cache(maxsize=16)
def _cached_stability_inner(
    analytical_key: tuple[Any, ...], methods_key: tuple[str, ...], include_vif: bool, weights_json: str,
) -> TemporalStabilityReport:
    prep = _ds().get_cached_fs_prepared(_config_from_analytical_key(analytical_key))
    w_dict = json.loads(weights_json) if weights_json else None
    return compute_temporal_stability(prep, methods=methods_key, include_vif=include_vif, weights=w_dict)


@lru_cache(maxsize=16)
def _cached_selection_eval_inner(
    analytical_key: tuple[Any, ...], methods_key: tuple[str, ...], include_vif: bool, weights_json: str,
) -> SelectionEvaluationReport:
    """Cacheia exclusivamente avaliação nos folds temporais de desenvolvimento (nunca teste travado)."""
    prep = _ds().get_cached_fs_prepared(_config_from_analytical_key(analytical_key))
    w_dict = json.loads(weights_json) if weights_json else None
    return evaluate_temporal_selection_cv(prep, methods=methods_key, include_vif=include_vif, weights=w_dict)


@lru_cache(maxsize=16)
def _cached_diagnostics_inner(
    analytical_key: tuple[Any, ...], include_ml: bool, include_stability: bool,
    include_selection_eval: bool, compute_permutation: bool,
) -> DiagnosticsBundle:
    prep = _ds().get_cached_fs_prepared(_config_from_analytical_key(analytical_key))
    methods_run = P3_ALL_METHODS if include_ml else tuple(m for m in P3_ALL_METHODS if m not in ("random_forest", "lasso"))
    res_map = {
        m: _cached_method_inner(
            analytical_key, m, "dev", None,
            _normalize_optional_dict({"compute_permutation": compute_permutation} if m == "random_forest" else None),
        )
        for m in methods_run
    }
    base_diag = run_feature_diagnostics(
        prep, data_split="dev",
        vif_result=res_map["vif"], mi_result=res_map["mutual_information"],
        pearson_result=res_map["pearson"], spearman_result=res_map["spearman"],
        significance_result=res_map["significance"], rf_result=res_map.get("random_forest"),
        lasso_result=res_map.get("lasso"), include_ml=include_ml,
    )
    default_methods = _normalize_methods_tuple(None, False)
    stab = _cached_stability_inner(analytical_key, default_methods, False, "{}") if include_stability else None
    seval = _cached_selection_eval_inner(analytical_key, default_methods, False, "{}") if include_selection_eval else None
    X_dev, y_dev, _ = prep.get_exploratory_dev_data()
    return consolidate_twelve_diagnostics(
        prep, base_diag, stability_report=stab, selection_eval=seval,
        contemporaneous_audit=audit_contemporaneous_target_relations(prep, X_dev, y_dev),
    )


def prepare_analysis(
    config: AnalysisConfig | None = None, *, df: pd.DataFrame | None = None,
    team: str = "BOS", target: str = "PTS", scope: str = DEFAULT_SCOPE,
    temporal_transform: str | None = None, feature_pool: str = DEFAULT_FEATURE_POOL,
    align_common_dates: bool = False, display_top_k: int | None = None,
) -> PreparedFeatureSelectionData:
    """Prepara dados e divisões temporais sem vazar o teste reservado."""
    prep, _ = _resolve_prepared(
        config, df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates, display_top_k=display_top_k,
    )
    return prep


def run_method(
    method: str, *, prepared: PreparedFeatureSelectionData | None = None,
    config: AnalysisConfig | None = None, df: pd.DataFrame | None = None,
    team: str = "BOS", target: str = "PTS", scope: str = DEFAULT_SCOPE,
    temporal_transform: str | None = None, feature_pool: str = DEFAULT_FEATURE_POOL,
    align_common_dates: bool = False, display_top_k: int | None = None,
    data_split: str = "dev", fold: int | None = None, method_kwargs: Mapping[str, Any] | None = None,
) -> MethodResult:
    """Executa qualquer um dos 7 métodos com cache pela chave analítica completa (sem Top K)."""
    if str(data_split).strip().lower() == "test":
        raise ValueError("Proibido executar seleção ou ranking sobre o conjunto de teste reservado.")
    if prepared is not None:
        return _method_runner(method)(prepared, data_split=data_split, fold=fold, **(dict(method_kwargs or {})))
    prep, cacheable = _resolve_prepared(
        config, df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates, display_top_k=display_top_k,
    )
    if not cacheable:
        return _method_runner(method)(prep, data_split=data_split, fold=fold, **(dict(method_kwargs or {})))
    res = _cached_method_inner(
        _normalized_key(prep), str(method).strip().lower(), data_split, fold, _normalize_optional_dict(method_kwargs),
    )
    return _apply_display_top_k(res, prep.requested_config.display_top_k)


def _normalize_methods_tuple(selected_methods: Sequence[str] | None, include_vif: bool) -> tuple[str, ...]:
    base = tuple(
        list(DEFAULT_HYBRID_METHODS) + (["vif"] if include_vif else [])
        if selected_methods is None
        else [str(m).strip().lower() for m in selected_methods]
    )
    return base + ("vif",) if (include_vif and "vif" not in base) else base


def run_hybrid_analysis(
    *, prepared: PreparedFeatureSelectionData | None = None, config: AnalysisConfig | None = None,
    df: pd.DataFrame | None = None, team: str = "BOS", target: str = "PTS",
    scope: str = DEFAULT_SCOPE, temporal_transform: str | None = None,
    feature_pool: str = DEFAULT_FEATURE_POOL, align_common_dates: bool = False,
    display_top_k: int | None = None, selected_methods: Sequence[str] | None = None,
    include_vif: bool = False, vif_stage: str = "post_treatment", weights: Mapping[str, float] | None = None,
    data_split: str = "dev", fold: int | None = None, compute_permutation: bool = False,
) -> HybridRankingResult:
    """Executa o Ranking Híbrido reutilizando os resultados individuais cacheados."""
    if str(data_split).strip().lower() == "test":
        raise ValueError("Proibido calcular Ranking Híbrido sobre o teste reservado.")
    methods_norm = _normalize_methods_tuple(selected_methods, include_vif)

    if prepared is not None or df is not None:
        prep = prepared if prepared is not None else prepare_analysis(
            config, df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
            feature_pool=feature_pool, align_common_dates=align_common_dates, display_top_k=display_top_k,
        )
        res_map = {
            m: run_method(
                m, prepared=prep, data_split=data_split, fold=fold,
                method_kwargs=({"compute_permutation": compute_permutation} if m == "random_forest" else None),
            )
            for m in methods_norm
        }
        return compute_hybrid_ranking(
            prep, res_map, selected_methods=methods_norm,
            include_vif=include_vif, vif_stage=vif_stage, weights=weights,
        )

    prep, _ = _resolve_prepared(
        config, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates, display_top_k=display_top_k,
    )
    return _cached_hybrid_inner(
        _normalized_key(prep), methods_norm, bool(include_vif), vif_stage,
        _normalize_optional_dict(weights), data_split, fold, bool(compute_permutation),
    )


def run_agreement_analysis(**kwargs: Any) -> Mapping[str, Any]:
    """Atalho para matrizes de concordância (Spearman, Kendall tau-b e Jaccard Top K)."""
    return run_hybrid_analysis(**kwargs).agreement


def run_stability_analysis(
    *, prepared: PreparedFeatureSelectionData | None = None, config: AnalysisConfig | None = None,
    df: pd.DataFrame | None = None, team: str = "BOS", target: str = "PTS",
    scope: str = DEFAULT_SCOPE, temporal_transform: str | None = None,
    feature_pool: str = DEFAULT_FEATURE_POOL, align_common_dates: bool = False,
    methods: Sequence[str] | None = None, include_vif: bool = False, weights: Mapping[str, float] | None = None,
) -> TemporalStabilityReport:
    """Executa estabilidade temporal sob demanda nos 3 folds expansivos."""
    methods_norm = _normalize_methods_tuple(methods, include_vif)
    if prepared is not None or df is not None:
        prep = prepared if prepared is not None else prepare_analysis(
            config, df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
            feature_pool=feature_pool, align_common_dates=align_common_dates,
        )
        return compute_temporal_stability(prep, methods=methods_norm, include_vif=include_vif, weights=weights)
    prep, _ = _resolve_prepared(
        config, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates,
    )
    return _cached_stability_inner(_normalized_key(prep), methods_norm, bool(include_vif), _normalize_optional_dict(weights))


def run_selection_evaluation(
    *, prepared: PreparedFeatureSelectionData | None = None, config: AnalysisConfig | None = None,
    df: pd.DataFrame | None = None, team: str = "BOS", target: str = "PTS",
    scope: str = DEFAULT_SCOPE, temporal_transform: str | None = None,
    feature_pool: str = DEFAULT_FEATURE_POOL, align_common_dates: bool = False,
    methods: Sequence[str] | None = None, include_vif: bool = False, weights: Mapping[str, float] | None = None,
    mode: str = "temporal_cv", protocol_locked: bool = False, expected_config_key: tuple[Any, ...] | None = None,
) -> SelectionEvaluationReport:
    """Executa avaliação complementar sobre folds temporais ou teste travado (`protocol_locked=True`)."""
    if mode == "locked_heldout_test":
        prep = prepared if prepared is not None else prepare_analysis(
            config, df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
            feature_pool=feature_pool, align_common_dates=align_common_dates,
        )
        return evaluate_locked_heldout_test(
            prep, protocol_locked=protocol_locked, expected_config_key=expected_config_key,
            methods=methods, include_vif=include_vif, weights=weights,
        )
    if mode != "temporal_cv":
        raise ValueError(f"Modo de avaliação inválido: '{mode}'. Use 'temporal_cv' ou 'locked_heldout_test'.")
    methods_norm = _normalize_methods_tuple(methods, include_vif)
    if prepared is not None or df is not None:
        prep = prepared if prepared is not None else prepare_analysis(
            config, df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
            feature_pool=feature_pool, align_common_dates=align_common_dates,
        )
        return evaluate_temporal_selection_cv(prep, methods=methods_norm, include_vif=include_vif, weights=weights)
    prep, _ = _resolve_prepared(
        config, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates,
    )
    return _cached_selection_eval_inner(_normalized_key(prep), methods_norm, bool(include_vif), _normalize_optional_dict(weights))


def run_consolidated_diagnostics(
    *, prepared: PreparedFeatureSelectionData | None = None, config: AnalysisConfig | None = None,
    df: pd.DataFrame | None = None, team: str = "BOS", target: str = "PTS",
    scope: str = DEFAULT_SCOPE, temporal_transform: str | None = None,
    feature_pool: str = DEFAULT_FEATURE_POOL, align_common_dates: bool = False,
    include_ml: bool = True, include_stability: bool = False, include_selection_eval: bool = False,
    compute_permutation: bool = False,
) -> DiagnosticsBundle:
    """Consolida os 12 diagnósticos reutilizando resultados em cache quando disponíveis."""
    if prepared is None and df is None:
        prep, _ = _resolve_prepared(
            config, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
            feature_pool=feature_pool, align_common_dates=align_common_dates,
        )
        return _cached_diagnostics_inner(
            _normalized_key(prep), bool(include_ml), bool(include_stability),
            bool(include_selection_eval), bool(compute_permutation),
        )
    prep = prepared if prepared is not None else prepare_analysis(
        config, df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates,
    )
    kw_prep = {"prepared": prep}
    methods_run = P3_ALL_METHODS if include_ml else tuple(m for m in P3_ALL_METHODS if m not in ("random_forest", "lasso"))
    res_map = {
        m: run_method(
            m, **kw_prep, method_kwargs=({"compute_permutation": compute_permutation} if m == "random_forest" else None),
        )
        for m in methods_run
    }
    base_diag = run_feature_diagnostics(
        prep, data_split="dev",
        vif_result=res_map["vif"], mi_result=res_map["mutual_information"],
        pearson_result=res_map["pearson"], spearman_result=res_map["spearman"],
        significance_result=res_map["significance"], rf_result=res_map.get("random_forest"),
        lasso_result=res_map.get("lasso"), include_ml=include_ml,
    )
    stab = run_stability_analysis(**kw_prep) if include_stability else None
    seval = run_selection_evaluation(**kw_prep) if include_selection_eval else None
    X_dev, y_dev, _ = prep.get_exploratory_dev_data()
    return consolidate_twelve_diagnostics(
        prep, base_diag, stability_report=stab, selection_eval=seval,
        contemporaneous_audit=audit_contemporaneous_target_relations(prep, X_dev, y_dev),
    )


def build_scientific_interpretation(
    *, prepared: PreparedFeatureSelectionData | None = None, df: pd.DataFrame | None = None,
    team: str = "BOS", target: str = "PTS", scope: str = DEFAULT_SCOPE,
    temporal_transform: str | None = None, feature_pool: str = DEFAULT_FEATURE_POOL,
    align_common_dates: bool = False, selected_methods: Sequence[str] | None = None,
    include_vif: bool = False, weights: Mapping[str, float] | None = None,
    include_stability: bool = False, include_selection_eval: bool = False, compute_permutation: bool = False,
) -> dict[str, Any]:
    """Caso de uso completo combinando híbrido, diagnósticos, estabilidade opcional e narrativa."""
    prep = prepared if prepared is not None else prepare_analysis(
        df=df, team=team, target=target, scope=scope, temporal_transform=temporal_transform,
        feature_pool=feature_pool, align_common_dates=align_common_dates,
    )
    kw_prep = {"prepared": prep} if (prepared is not None or df is not None) else {
        "team": prep.effective_config.team, "target": prep.effective_config.target,
        "scope": prep.effective_config.scope, "temporal_transform": prep.effective_config.temporal_transform,
        "feature_pool": prep.effective_config.feature_pool, "align_common_dates": prep.effective_config.align_common_dates,
    }
    hybrid = run_hybrid_analysis(
        **kw_prep, selected_methods=selected_methods, include_vif=include_vif,
        weights=weights, compute_permutation=compute_permutation,
    )
    methods_used = list(hybrid.participating_methods)
    res_map = {
        m: run_method(
            m, **kw_prep, method_kwargs=({"compute_permutation": compute_permutation} if m == "random_forest" else None),
        )
        for m in methods_used
    }
    stab = run_stability_analysis(**kw_prep, methods=selected_methods, include_vif=include_vif, weights=weights) if include_stability else None
    seval = run_selection_evaluation(**kw_prep, methods=selected_methods, include_vif=include_vif, weights=weights) if include_selection_eval else None
    diag = run_consolidated_diagnostics(**kw_prep, include_stability=False, include_selection_eval=False, compute_permutation=compute_permutation)
    if stab or seval:
        diag = consolidate_twelve_diagnostics(prep, diag, stability_report=stab, selection_eval=seval)
    return build_scientific_narrative(prep, hybrid, res_map, stability=stab, selection_eval=seval, diagnostics=diag)


def get_theoretical_reference() -> dict[str, Any]:
    """Expõe conteúdo teórico e referências verificáveis compatíveis com KaTeX."""
    return get_theory_content()


def get_cache_stats() -> dict[str, Any]:
    """Inspeciona contadores dos caches em memória (efêmeros em ambiente serverless)."""
    return {
        "prepared_cache": _ds().get_cached_fs_prepared.cache_info()._asdict(),
        "method_cache": _cached_method_inner.cache_info()._asdict(),
        "hybrid_cache": _cached_hybrid_inner.cache_info()._asdict(),
        "stability_cache": _cached_stability_inner.cache_info()._asdict(),
        "selection_eval_cache": _cached_selection_eval_inner.cache_info()._asdict(),
        "diagnostics_cache": _cached_diagnostics_inner.cache_info()._asdict(),
        "serverless_note": "Cache limitado em memória local do processo; não assume persistência entre invocações na Vercel.",
    }


def clear_fs_caches() -> None:
    """Limpa todos os caches em memória do núcleo do Projeto 3."""
    _ds().get_cached_fs_prepared.cache_clear()
    _cached_method_inner.cache_clear()
    _cached_hybrid_inner.cache_clear()
    _cached_stability_inner.cache_clear()
    _cached_selection_eval_inner.cache_clear()
    _cached_diagnostics_inner.cache_clear()
