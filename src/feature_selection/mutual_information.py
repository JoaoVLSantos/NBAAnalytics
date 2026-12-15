"""
mutual_information.py
=====================
Módulo independente de seleção por Informação Mútua (`mutual_info_regression`),
capturando dependências não lineares sem exigir linearidade entre X_j e Y.

Documenta tipos empíricos de atributos e alvos, diferencia estimadores contínuo (KSG),
discreto-contínuo (Ross) e discreto-discreto em tabelas esparsas, além de avaliar
sensibilidade a `n_neighbors ∈ {2, 3, 5}` e `random_state` exclusivamente no treino.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mutual_info_score

from ._method_common import (
    build_unavailable_method_result,
    compute_average_ranks,
    extract_training_slice,
    feature_display_meta,
    filter_valid_correlation_predictors,
)
from .config import (
    DEFAULT_MI_N_NEIGHBORS,
    DEFAULT_RANDOM_STATE,
    MI_SENSITIVITY_NEIGHBORS,
    P3_METHOD_LABELS,
    classify_feature_estimation_type,
)
from .contracts import (
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    deep_freeze_value,
)

VALID_DISCRETE_STRATEGIES: tuple[str, ...] = ("type_aware", "all_continuous")

MI_LIMITATIONS: tuple[str, ...] = (
    "Não é direcional (+/−) e não mede causalidade ou porcentagem normalizada de importância (unidade em nats).",
    "`mutual_info_regression` usa `discrete_features` apenas para configurar os preditores X_j; o alvo Y é tratado como contínuo (com ruído mínimo para desempate), tratando contagens inteiras de Y como aproximações contínuas.",
    "Estimativas MI = 0,0 podem resultar do truncamento de estimadores k-NN (KSG/Ross) que arredondam valores negativos em amostra finita para zero (`max(0, I_hat)`); logo, MI = 0,0 não comprova independência estatística.",
    "`mutual_info_score` discreto-discreto jamais é aplicado a alvos contínuos/proporções sem discretização metodologicamente justificada, e possui forte viés positivo em tabelas esparsas (n ≈ 55–60).",
)


def _mi_criteria_table(n_neighbors: int, random_state: int, strategy: str) -> tuple[MethodCriteriaEntry, ...]:
    """Tabela de critérios matemáticos internos da Informação Mútua."""
    return (
        MethodCriteriaEntry(
            criterion="Formulação contínua e discreta",
            rule="Contínua: I(X;Y)=∬ p(x,y)log[p(x,y)/(p(x)p(y))]dxdy | Discreta: ΣΣ P(x,y)log[P(x,y)/(P(x)P(y))]",
            detail="Estimada em nats via k-NN (`mutual_info_regression`, KSG/Ross); valores I >= 0.",
        ),
        MethodCriteriaEntry(
            criterion="Configuração de estimador e reprodutibilidade",
            rule=f"n_neighbors = {n_neighbors}, random_state = {random_state}, estratégia = '{strategy}'",
            detail="`discrete_features=True` para binária/contagens discretas (sem configurar o tipo de Y); médias móveis e proporções usam `False`.",
        ),
        MethodCriteriaEntry(
            criterion="Ordenação e seleção nominal",
            rule="Decrescente por I(X_j; Y); selecionada se I > 0 (separando MI = 0 exata de indisponível)",
            detail="Top 3/5/10 fatiados sem alterar o ranking completo; MI = 0 mantém escore 0.0 (não `None`).",
        ),
        MethodCriteriaEntry(
            criterion="Sensibilidade local no treino",
            rule="Avalia k ∈ {2, 3, 5}, sementes aleatórias e alternativa contínua vs. discreta-discreta",
            detail="Nunca usa o conjunto de teste reservado para escolher k.",
        ),
    )


def _compute_discrete_plugin_comparison(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    feature_type: str,
    target_name: str,
) -> float | None:
    """
    Compara MI plug-in discreto-discreto em nats exclusivamente para pares
    genuinamente discretos/inteiros, jamais aplicando diretamente a alvos
    contínuos ou proporções sem discretização metodologicamente justificada.
    """
    if feature_type not in ("binary", "discrete_count"):
        return None
    if str(target_name).upper().endswith("_PCT"):
        return None
    if not (
        np.all(np.isclose(x_vals, np.round(x_vals), atol=1e-9))
        and np.all(np.isclose(y_vals, np.round(y_vals), atol=1e-9))
    ):
        return None
    x_int = np.round(x_vals).astype(int)
    y_int = np.round(y_vals).astype(int)
    return float(mutual_info_score(x_int, y_int))


def run_mutual_information_selection(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    n_neighbors: int = DEFAULT_MI_N_NEIGHBORS,
    random_state: int | None = None,
    discrete_strategy: str = "type_aware",
) -> MethodResult:
    """Executa ranking completo por Informação Mútua no desenvolvimento ou treino do fold."""
    k_nn = int(n_neighbors)
    if k_nn < 1:
        raise ValueError(f"n_neighbors inválido: {n_neighbors}. Deve ser >= 1.")
    strategy = str(discrete_strategy).strip().lower()
    if strategy not in VALID_DISCRETE_STRATEGIES:
        raise ValueError(f"discrete_strategy inválida: '{discrete_strategy}'. Use {VALID_DISCRETE_STRATEGIES}.")
    seed = int(prepared.effective_config.random_state if random_state is None else random_state)

    method = "mutual_information"
    method_label = P3_METHOD_LABELS[method]
    criteria_table = _mi_criteria_table(k_nn, seed, strategy)

    try:
        sl = extract_training_slice(prepared, data_split=data_split, fold=fold)
    except ValueError as exc:
        if str(data_split).strip().lower() == "test":
            raise
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared,
            scope_label=f"fold_{fold}" if data_split == "fold" and fold is not None else str(data_split),
            effective_extra={"data_split": data_split, "fold": fold, "n_neighbors": k_nn, "random_state": seed},
            excluded_attributes=[dict(r) for r in prepared.excluded_features],
            criteria_table=criteria_table, warnings=[], limitations=MI_LIMITATIONS, reason=str(exc),
        )

    n_obs = int(len(sl.y))
    y_vals = sl.y.to_numpy(dtype=float)
    y_finite = bool(n_obs > 0 and np.all(np.isfinite(y_vals)))
    y_std = float(np.std(y_vals, ddof=0)) if y_finite else 0.0
    valid_cols, exclusions, split_warnings = filter_valid_correlation_predictors(sl.X, sl.base_exclusions)

    min_samples_needed = max(5, k_nn + 2)
    if n_obs < min_samples_needed or not y_finite or y_std <= 1e-12 or not valid_cols:
        if n_obs < min_samples_needed:
            reason = f"Amostra insuficiente (n={n_obs} < {min_samples_needed}) para estimador k-NN de Informação Mútua (k={k_nn})."
        elif not y_finite or y_std <= 1e-12:
            reason = f"Alvo '{prepared.effective_config.target}' constante ou não finito no recorte '{sl.scope_label}'."
        else:
            reason = f"Nenhum atributo não constante disponível em '{sl.scope_label}'."
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={"data_split": data_split, "fold": fold, "n_obs": n_obs, "n_neighbors": k_nn, "random_state": seed},
            excluded_attributes=exclusions, criteria_table=criteria_table, warnings=split_warnings,
            limitations=MI_LIMITATIONS, reason=reason,
        )

    tf_name = prepared.effective_config.temporal_transform
    X_valid = sl.X[valid_cols].to_numpy(dtype=float)
    feat_types = {c: classify_feature_estimation_type(c, tf_name) for c in valid_cols}

    if strategy == "type_aware":
        discrete_mask = np.array([feat_types[c] in ("binary", "discrete_count") for c in valid_cols], dtype=bool)
    else:
        discrete_mask = np.zeros(len(valid_cols), dtype=bool)

    mi_scores = mutual_info_regression(
        X_valid, y_vals, discrete_features=discrete_mask, n_neighbors=k_nn, random_state=seed,
    )
    mi_scores = np.maximum(0.0, np.asarray(mi_scores, dtype=float))

    # Estimativa contínua pura para contrastar efeito do parâmetro discrete_features
    if np.any(discrete_mask):
        mi_all_cont = np.maximum(
            0.0,
            mutual_info_regression(X_valid, y_vals, discrete_features=False, n_neighbors=k_nn, random_state=seed),
        )
    else:
        mi_all_cont = mi_scores.copy()

    # Sensibilidade a n_neighbors ∈ {2, 3, 5} e seeds no recorte de treino
    neighbor_sens: dict[str, dict[str, float]] = {}
    for k_alt in MI_SENSITIVITY_NEIGHBORS:
        if n_obs > k_alt + 1:
            alt_vals = np.maximum(
                0.0,
                mutual_info_regression(X_valid, y_vals, discrete_features=discrete_mask, n_neighbors=k_alt, random_state=seed),
            )
            rho_vs_main = float(stats.spearmanr(mi_scores, alt_vals).statistic) if np.std(alt_vals) > 0 and np.std(mi_scores) > 0 else 1.0
            neighbor_sens[f"k={k_alt}"] = {
                "mean_mi": float(np.mean(alt_vals)),
                "max_mi": float(np.max(alt_vals)),
                "spearman_rank_corr_vs_primary": rho_vs_main if np.isfinite(rho_vs_main) else 1.0,
                "scores": {c: float(v) for c, v in zip(valid_cols, alt_vals)},
            }

    alt_seed = 7 if seed != 7 else 123
    mi_alt_seed = np.maximum(
        0.0,
        mutual_info_regression(X_valid, y_vals, discrete_features=discrete_mask, n_neighbors=k_nn, random_state=alt_seed),
    )
    seed_max_diff = float(np.max(np.abs(mi_scores - mi_alt_seed)))

    target_is_int_approx = bool(np.all(np.isclose(y_vals, np.round(y_vals))))
    rows_raw: list[dict[str, Any]] = []
    for idx_j, feat in enumerate(valid_cols):
        mi_val = float(mi_scores[idx_j])
        r_eq = float(stats.pearsonr(X_valid[:, idx_j], y_vals).statistic)
        plugin_disc = _compute_discrete_plugin_comparison(
            X_valid[:, idx_j], y_vals, feat_types[feat], prepared.effective_config.target,
        )
        rows_raw.append({
            "feature": feat,
            "mi": mi_val,
            "mi_all_continuous": float(mi_all_cont[idx_j]),
            "mi_plugin_discrete": plugin_disc,
            "feature_type": feat_types[feat],
            "is_discrete_estimator": bool(discrete_mask[idx_j]),
            "estimator_family": "Ross_2014_discrete_continuous_knn" if discrete_mask[idx_j] else "KSG_continuous_knn",
            "pearson_r_equivalent": r_eq if np.isfinite(r_eq) else None,
        })

    rows_raw.sort(key=lambda item: (-item["mi"], item["feature"]))
    ranks = compute_average_ranks([item["mi"] for item in rows_raw], descending=True)

    ranking_entries: list[MethodRankingEntry] = []
    original_scores: dict[str, float | None] = {}
    for pos, (item, rk) in enumerate(zip(rows_raw, ranks)):
        feat = item["feature"]
        mi_val = item["mi"]
        mi_zero = bool(mi_val <= 1e-12)
        red_note = sl.redundancy_notes.get(feat)
        sel_status = "selected" if not mi_zero else ("flagged_redundant" if red_note else "not_selected")
        dir_cls = "mi_nula" if mi_zero else "nao_direcional_positiva"
        label, unit = feature_display_meta(feat, sl.funnel_by_name, tf_name)
        original_scores[feat] = mi_val

        ranking_entries.append(
            MethodRankingEntry(
                rank=rk, feature=feat, label=label, unit=unit,
                score=mi_val, signed_value=None, abs_value=mi_val,
                p_raw=None, p_adj=None, p_adj_secondary=None,
                selection_status=sel_status,
                in_top_3=pos < 3, in_top_5=pos < 5, in_top_10=pos < 10,
                direction_class=dir_cls, n_obs=n_obs,
                extra=deep_freeze_value({
                    "mi": mi_val,
                    "mi_is_zero": mi_zero,
                    "mi_zero_interpretation": (
                        "MI=0,0 pode refletir ausência de relação ou truncamento negativo->0 do estimador k-NN (KSG/Ross); não comprova independência."
                        if mi_zero
                        else None
                    ),
                    "mi_all_continuous": item["mi_all_continuous"],
                    "mi_plugin_discrete": item["mi_plugin_discrete"],
                    "feature_type": item["feature_type"],
                    "is_discrete_estimator": item["is_discrete_estimator"],
                    "estimator_family": item["estimator_family"],
                    "pearson_r_equivalent": item["pearson_r_equivalent"],
                    "redundancy_note": red_note,
                }),
            )
        )

    evaluated_universe = tuple(e.feature for e in ranking_entries)
    dropped_in_split = [c for c in sl.X.columns if c not in set(evaluated_universe)]
    status = "partial" if dropped_in_split else "ok"

    calc_warnings = list(split_warnings)
    if target_is_int_approx:
        calc_warnings.append(
            f"O alvo '{prepared.effective_config.target}' possui valores inteiros tratados como aproximação contínua por `mutual_info_regression`."
        )
    if np.any(discrete_mask) and not np.all(discrete_mask):
        calc_warnings.append(
            "Universo combina estimador discreto-contínuo (Ross) e contínuo (KSG); comparar magnitudes mistas requer cautela."
        )

    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update({
        "method": method, "data_split": data_split, "fold": fold, "n_obs": n_obs,
        "n_neighbors": k_nn, "random_state": seed, "discrete_strategy": strategy,
        "n_discrete_features": int(np.sum(discrete_mask)),
        "target_treated_as_continuous": True,
        "target_has_integer_counts": target_is_int_approx,
        "pruned_in_split": dropped_in_split,
    })

    evidence = {
        "n_obs": n_obs,
        "n_neighbors": k_nn,
        "random_state": seed,
        "discrete_strategy": strategy,
        "target_treated_as_continuous": True,
        "target_has_integer_counts": target_is_int_approx,
        "discrete_features_list": [c for c, m in zip(valid_cols, discrete_mask) if m],
        "continuous_features_list": [c for c, m in zip(valid_cols, discrete_mask) if not m],
        "neighbor_sensitivity": neighbor_sens,
        "seed_max_abs_diff": seed_max_diff,
        "seed_compared": (seed, alt_seed),
        "n_nonzero_mi": sum(1 for r in rows_raw if r["mi"] > 1e-12),
        "n_zero_mi": sum(1 for r in rows_raw if r["mi"] <= 1e-12),
        "mi_zero_truncation_note": (
            "Valores estimados iguais a 0,0 podem resultar do truncamento de estimativas k-NN negativas para 0 (`max(0, I_hat)`); "
            "portanto, MI = 0,0 não comprova independência estatística."
        ),
        "plugin_discrete_policy": (
            "`mutual_info_score` discreto-discreto é calculado exclusivamente em comparações auxiliares quando atributo e alvo são contagens/binários inteiros, "
            "jamais sobre alvos contínuos ou proporções (*_PCT) sem discretização metodologicamente justificada."
        ),
        "scope_notice": prepared.scope_notice,
    }

    return MethodResult(
        method=method, method_label=method_label, status=status, applicable=True,
        requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
        effective_config=deep_freeze_value(eff_cfg), data_scope_label=sl.scope_label,
        evaluated_universe=evaluated_universe,
        excluded_attributes=tuple(deep_freeze_value(r) for r in exclusions),
        full_ranking=tuple(ranking_entries), original_scores=deep_freeze_value(original_scores),
        criteria_table=criteria_table, warnings=tuple(dict.fromkeys([*sl.base_warnings, *calc_warnings])),
        limitations=MI_LIMITATIONS, interpretation_evidence=deep_freeze_value(evidence),
        unavailability_reason=None,
    )
