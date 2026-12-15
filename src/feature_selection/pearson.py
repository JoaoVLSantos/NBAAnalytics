"""
pearson.py
==========
Módulo independente de seleção por Correlação de Pearson (`scipy.stats.pearsonr`).

Avalia relação linear com o alvo exclusivamente sobre o desenvolvimento ou recorte
de treino do fold, ordenando por `|r|` decrescente (preservando sinal e empates)
e registrando limitações de dependência temporal e multiplicidade.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from ._method_common import (
    build_unavailable_method_result,
    classify_correlation_direction,
    compute_average_ranks,
    decompose_correlation_metrics,
    extract_training_slice,
    feature_display_meta,
    filter_valid_correlation_predictors,
    validate_alpha,
)
from .config import (
    DEFAULT_ALPHA,
    P3_METHOD_LABELS,
    PEARSON_MODERATE_THRESHOLD,
    PEARSON_STRONG_THRESHOLD,
)
from .contracts import (
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    deep_freeze_value,
)

PEARSON_LIMITATIONS: tuple[str, ...] = (
    "Mede exclusivamente associação linear; relações curvilíneas ou interações não lineares podem apresentar |r| ≈ 0.",
    "Sensível a valores extremos (outliers), assimetria e diferenças na variância amostral em n pequeno.",
    "P-valores nominais assumem observações i.i.d.; sob dependência serial na temporada e múltiplos testes, funcionam apenas como referência aproximada.",
    "Correlação bivariada não implica causalidade, nem garante capacidade preditiva fora da amostra.",
)


def _pearson_criteria_table(alpha: float) -> tuple[MethodCriteriaEntry, ...]:
    """Tabela de critérios matemáticos internos da Correlação de Pearson."""
    return (
        MethodCriteriaEntry(
            criterion="Métrica principal e ordenação",
            rule="r_j = Pearson(X_j, Y); ranking decrescente por |r_j|",
            detail="Postos médios (`average`) em empates exatos, preservando o sinal de `r_j` na exibição.",
        ),
        MethodCriteriaEntry(
            criterion="Seleção estatística nominal",
            rule=f"p_nominal < {alpha:.2f}",
            detail="Distingue direção e magnitude (`forte >= 0,50`, `moderada >= 0,30`, `fraca < 0,30`); distinto dos recortes Top 3/5/10.",
        ),
        MethodCriteriaEntry(
            criterion="Recortes Top K (Top 3 / Top 5 / Top 10)",
            rule="Primeiros min(K, |U_eval|) do ranking por |r_j|",
            detail="Alterar K apenas fatia o ranking completo sem reestimar correlações e sem preenchimento artificial.",
        ),
        MethodCriteriaEntry(
            criterion="Tratamento estrutural prévio",
            rule="Remove apenas constantes (std == 0) e não finitos no treino",
            detail="Correlação bivariada não exige inversão de X'X; atributos redundantes entre si permanecem sinalizados para diagnóstico.",
        ),
    )


def run_pearson_selection(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> MethodResult:
    """Executa ranking completo por Correlação de Pearson no conjunto de treinamento indicado."""
    alpha_val = validate_alpha(alpha)
    method = "pearson"
    method_label = P3_METHOD_LABELS[method]
    criteria_table = _pearson_criteria_table(alpha_val)

    try:
        sl = extract_training_slice(prepared, data_split=data_split, fold=fold)
    except ValueError as exc:
        if str(data_split).strip().lower() == "test":
            raise
        return build_unavailable_method_result(
            method=method,
            method_label=method_label,
            prepared=prepared,
            scope_label=f"fold_{fold}" if data_split == "fold" and fold is not None else str(data_split),
            effective_extra={"alpha": alpha_val, "data_split": data_split, "fold": fold},
            excluded_attributes=[dict(r) for r in prepared.excluded_features],
            criteria_table=criteria_table,
            warnings=[],
            limitations=PEARSON_LIMITATIONS,
            reason=str(exc),
        )

    n_obs = int(len(sl.y))
    y_vals = sl.y.to_numpy(dtype=float)
    y_finite = bool(np.all(np.isfinite(y_vals)))
    y_std = float(np.std(y_vals, ddof=0)) if y_finite and n_obs > 0 else 0.0

    valid_cols, exclusions, split_warnings = filter_valid_correlation_predictors(sl.X, sl.base_exclusions)

    if n_obs < 3 or not y_finite or y_std <= 1e-12 or not valid_cols:
        if n_obs < 3:
            reason = f"Amostra insuficiente no recorte '{sl.scope_label}' (n={n_obs} < 3) para Pearson."
        elif not y_finite or y_std <= 1e-12:
            reason = f"Alvo '{prepared.effective_config.target}' constante ou não finito no recorte '{sl.scope_label}'."
        else:
            reason = f"Nenhum atributo não constante disponível em '{sl.scope_label}'."
        return build_unavailable_method_result(
            method=method,
            method_label=method_label,
            prepared=prepared,
            scope_label=sl.scope_label,
            effective_extra={"alpha": alpha_val, "data_split": data_split, "fold": fold, "n_obs": n_obs},
            excluded_attributes=exclusions,
            criteria_table=criteria_table,
            warnings=split_warnings,
            limitations=PEARSON_LIMITATIONS,
            reason=reason,
        )

    raw_rows: list[dict[str, Any]] = []
    calc_warnings = list(split_warnings)
    for col in valid_cols:
        x_vals = sl.X[col].to_numpy(dtype=float)
        res = stats.pearsonr(x_vals, y_vals, alternative="two-sided")
        r_val = float(res.statistic)
        p_val = float(res.pvalue)
        if not (np.isfinite(r_val) and np.isfinite(p_val)):
            msg = f"Resultado não finito de Pearson para '{col}' no recorte '{sl.scope_label}'."
            exclusions.append({"feature": col, "stage": "excluido_no_recorte", "reason": msg, "category": "nao_finito_calculo"})
            calc_warnings.append(msg)
            continue
        raw_rows.append({"feature": col, "r": r_val, "abs_r": abs(r_val), "p_raw": p_val})

    if not raw_rows:
        return build_unavailable_method_result(
            method=method,
            method_label=method_label,
            prepared=prepared,
            scope_label=sl.scope_label,
            effective_extra={"alpha": alpha_val, "data_split": data_split, "fold": fold, "n_obs": n_obs},
            excluded_attributes=exclusions,
            criteria_table=criteria_table,
            warnings=calc_warnings,
            limitations=PEARSON_LIMITATIONS,
            reason="Nenhuma correlação finita pôde ser estimada no recorte.",
        )

    # Ordena por |r| decrescente (empates por nome para determinismo preservando posto médio)
    raw_rows.sort(key=lambda item: (-item["abs_r"], item["feature"]))
    ranks = compute_average_ranks([item["abs_r"] for item in raw_rows], descending=True)

    ranking_entries: list[MethodRankingEntry] = []
    original_scores: dict[str, float | None] = {}
    tf_name = prepared.effective_config.temporal_transform

    for pos, (row, rk) in enumerate(zip(raw_rows, ranks)):
        feat = row["feature"]
        r_val = row["r"]
        abs_r = row["abs_r"]
        p_raw = row["p_raw"]
        direction = classify_correlation_direction(r_val, p_raw, alpha_val)
        decomposed = decompose_correlation_metrics(r_val, p_raw, alpha_val)
        is_sig = decomposed["nominal_significant"]
        red_note = sl.redundancy_notes.get(feat)
        sel_status = "selected" if is_sig else ("flagged_redundant" if red_note else "not_selected")
        label, unit = feature_display_meta(feat, sl.funnel_by_name, tf_name)
        original_scores[feat] = r_val
        ranking_entries.append(
            MethodRankingEntry(
                rank=rk,
                feature=feat,
                label=label,
                unit=unit,
                score=abs_r,
                signed_value=r_val,
                abs_value=abs_r,
                p_raw=p_raw,
                p_adj=None,
                p_adj_secondary=None,
                selection_status=sel_status,
                in_top_3=pos < 3,
                in_top_5=pos < 5,
                in_top_10=pos < 10,
                direction_class=direction,
                n_obs=n_obs,
                extra=deep_freeze_value(
                    {
                        "r": r_val,
                        "r_squared": r_val ** 2,
                        "p_nominal": p_raw,
                        "p_is_naive_iid": True,
                        "direction": decomposed["direction"],
                        "intensity": decomposed["intensity"],
                        "nominal_significant": is_sig,
                        "redundancy_note": red_note,
                    }
                ),
            )
        )

    evaluated_universe = tuple(entry.feature for entry in ranking_entries)
    dropped_in_split = [c for c in sl.X.columns if c not in set(evaluated_universe)]
    status = "partial" if dropped_in_split else "ok"

    all_warnings = list(dict.fromkeys([
        *sl.base_warnings,
        *calc_warnings,
        "P-valores nominais de Pearson assumem independência temporal (i.i.d.) e não corrigem comparações múltiplas.",
    ]))

    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update(
        {
            "method": method,
            "data_split": data_split,
            "fold": fold,
            "alpha": alpha_val,
            "n_obs": n_obs,
            "pruned_in_split": dropped_in_split,
        }
    )
    evidence = {
        "n_obs": n_obs,
        "alpha": alpha_val,
        "strong_threshold": PEARSON_STRONG_THRESHOLD,
        "moderate_threshold": PEARSON_MODERATE_THRESHOLD,
        "n_evaluated": len(evaluated_universe),
        "n_nominal_significant": sum(1 for e in ranking_entries if (e.p_raw is not None and e.p_raw < alpha_val)),
        "strong_positive_features": [e.feature for e in ranking_entries if e.direction_class == "positiva_forte"],
        "strong_negative_features": [e.feature for e in ranking_entries if e.direction_class == "negativa_forte"],
        "non_significant_features": [e.feature for e in ranking_entries if e.direction_class == "sem_relacao_significativa"],
        "scope_notice": prepared.scope_notice,
    }

    return MethodResult(
        method=method,
        method_label=method_label,
        status=status,
        applicable=True,
        requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
        effective_config=deep_freeze_value(eff_cfg),
        data_scope_label=sl.scope_label,
        evaluated_universe=evaluated_universe,
        excluded_attributes=tuple(deep_freeze_value(r) for r in exclusions),
        full_ranking=tuple(ranking_entries),
        original_scores=deep_freeze_value(original_scores),
        criteria_table=criteria_table,
        warnings=tuple(all_warnings),
        limitations=PEARSON_LIMITATIONS,
        interpretation_evidence=deep_freeze_value(evidence),
        unavailability_reason=None,
    )
