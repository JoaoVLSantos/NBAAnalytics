"""
spearman.py
===========
Módulo independente de seleção por Correlação de Spearman (`scipy.stats.spearmanr`).

Converte observações em postos médios com correção exata para empates (nunca usa a
aproximação simplificada sem ajuste de empates), preserva o sinal de `rho`, ranqueia
por `|rho|` decrescente e compara Pearson vs. Spearman nas mesmas observações válidas.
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
from .config import DEFAULT_ALPHA, P3_METHOD_LABELS
from .contracts import (
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    deep_freeze_value,
)

SPEARMAN_LIMITATIONS: tuple[str, ...] = (
    "Avalia apenas associações monotônicas; relações não monotônicas (ex.: formato em U) podem resultar em |ρ| próximo de zero.",
    "Atributos discretos ou com muitos empates (ex.: contagens baixas ou IS_HOME) reduzem a resolução dos postos.",
    "P-valores nominais de Spearman dependem de aproximações sob empates/amostra pequena e assumem independência temporal (i.i.d.).",
    "Diferenças entre |ρ| e |r| de Pearson NÃO devem ser interpretadas como prova definitiva de não linearidade ou de presença de outliers.",
)


def _spearman_criteria_table(alpha: float) -> tuple[MethodCriteriaEntry, ...]:
    """Tabela de critérios matemáticos internos da Correlação de Spearman."""
    return (
        MethodCriteriaEntry(
            criterion="Métrica principal e ordenação",
            rule="ρ_j = Pearson(rg(X_j), rg(Y)); ranking decrescente por |ρ_j|",
            detail="Conversão em postos médios (`average`) com correção exata para empates via `scipy.stats.spearmanr`.",
        ),
        MethodCriteriaEntry(
            criterion="Seleção estatística nominal",
            rule=f"p_nominal < {alpha:.2f}",
            detail="Indica associação monotônica estatisticamente significativa sob i.i.d. aproximado; distinta do Top K visual.",
        ),
        MethodCriteriaEntry(
            criterion="Recortes Top K (Top 3 / Top 5 / Top 10)",
            rule="Primeiros min(K, |U_eval|) do ranking por |ρ_j|",
            detail="Preserva o ranking completo ao trocar K; nunca preenche artificialmente Top 10 se |U_eval| < 10.",
        ),
        MethodCriteriaEntry(
            criterion="Comparação equivalente com Pearson",
            rule="Δ_j = |ρ_j| − |r_j| sobre pares idênticos (X_j, Y)",
            detail="Contrasta associação monotônica vs. linear nas mesmas observações sem impor causalidade nem prova única de não linearidade.",
        ),
    )


def _count_tied_observations(arr: np.ndarray) -> int:
    """Conta quantas observações pertencem a grupos empatados (>1 ocorrência)."""
    _, counts = np.unique(arr, return_counts=True)
    return int(np.sum(counts[counts > 1]))


def run_spearman_selection(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> MethodResult:
    """Executa ranking completo por Correlação de Spearman no recorte de treino."""
    alpha_val = validate_alpha(alpha)
    method = "spearman"
    method_label = P3_METHOD_LABELS[method]
    criteria_table = _spearman_criteria_table(alpha_val)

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
            limitations=SPEARMAN_LIMITATIONS,
            reason=str(exc),
        )

    n_obs = int(len(sl.y))
    y_vals = sl.y.to_numpy(dtype=float)
    y_finite = bool(np.all(np.isfinite(y_vals)))
    y_unique = int(len(np.unique(y_vals))) if y_finite and n_obs > 0 else 0

    valid_cols, exclusions, split_warnings = filter_valid_correlation_predictors(sl.X, sl.base_exclusions)

    if n_obs < 3 or not y_finite or y_unique < 2 or not valid_cols:
        if n_obs < 3:
            reason = f"Amostra insuficiente no recorte '{sl.scope_label}' (n={n_obs} < 3) para Spearman."
        elif not y_finite or y_unique < 2:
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
            limitations=SPEARMAN_LIMITATIONS,
            reason=reason,
        )

    y_ties = _count_tied_observations(y_vals)
    raw_rows: list[dict[str, Any]] = []
    calc_warnings = list(split_warnings)

    for col in valid_cols:
        x_vals = sl.X[col].to_numpy(dtype=float)
        if len(np.unique(x_vals)) < 2:
            msg = f"Menos de 2 valores distintos para '{col}' no recorte '{sl.scope_label}'."
            exclusions.append({"feature": col, "stage": "excluido_no_recorte", "reason": msg, "category": "variancia_nula_treino"})
            calc_warnings.append(msg)
            continue

        sp_res = stats.spearmanr(x_vals, y_vals, alternative="two-sided")
        rho_val = float(sp_res.statistic)
        p_val = float(sp_res.pvalue)
        if not (np.isfinite(rho_val) and np.isfinite(p_val)):
            msg = f"Resultado não finito de Spearman para '{col}' no recorte '{sl.scope_label}'."
            exclusions.append({"feature": col, "stage": "excluido_no_recorte", "reason": msg, "category": "nao_finito_calculo"})
            calc_warnings.append(msg)
            continue

        pe_res = stats.pearsonr(x_vals, y_vals, alternative="two-sided")
        r_eq = float(pe_res.statistic) if np.isfinite(pe_res.statistic) else None
        raw_rows.append(
            {
                "feature": col,
                "rho": rho_val,
                "abs_rho": abs(rho_val),
                "p_raw": p_val,
                "x_ties": _count_tied_observations(x_vals),
                "r_eq": r_eq,
                "delta_abs": (abs(rho_val) - abs(r_eq)) if r_eq is not None else None,
            }
        )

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
            limitations=SPEARMAN_LIMITATIONS,
            reason="Nenhuma correlação de Spearman finita pôde ser estimada no recorte.",
        )

    raw_rows.sort(key=lambda item: (-item["abs_rho"], item["feature"]))
    ranks = compute_average_ranks([item["abs_rho"] for item in raw_rows], descending=True)

    ranking_entries: list[MethodRankingEntry] = []
    original_scores: dict[str, float | None] = {}
    tf_name = prepared.effective_config.temporal_transform

    for pos, (row, rk) in enumerate(zip(raw_rows, ranks)):
        feat = row["feature"]
        rho_val = row["rho"]
        abs_rho = row["abs_rho"]
        p_raw = row["p_raw"]
        direction = classify_correlation_direction(rho_val, p_raw, alpha_val)
        decomposed = decompose_correlation_metrics(rho_val, p_raw, alpha_val)
        is_sig = decomposed["nominal_significant"]
        red_note = sl.redundancy_notes.get(feat)
        sel_status = "selected" if is_sig else ("flagged_redundant" if red_note else "not_selected")
        label, unit = feature_display_meta(feat, sl.funnel_by_name, tf_name)
        original_scores[feat] = rho_val
        ranking_entries.append(
            MethodRankingEntry(
                rank=rk,
                feature=feat,
                label=label,
                unit=unit,
                score=abs_rho,
                signed_value=rho_val,
                abs_value=abs_rho,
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
                        "rho": rho_val,
                        "p_nominal": p_raw,
                        "p_is_naive_iid": True,
                        "direction": decomposed["direction"],
                        "intensity": decomposed["intensity"],
                        "nominal_significant": is_sig,
                        "x_tied_obs": row["x_ties"],
                        "y_tied_obs": y_ties,
                        "pearson_r_equivalent": row["r_eq"],
                        "delta_abs_rho_minus_r": row["delta_abs"],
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
        "P-valores nominais de Spearman dependem de i.i.d. aproximado e sofrem influência de empates/dependência temporal.",
    ]))

    max_divergences = sorted(
        [
            {
                "feature": r["feature"],
                "rho": r["rho"],
                "pearson_r": r["r_eq"],
                "delta_abs_rho_minus_r": r["delta_abs"],
            }
            for r in raw_rows
            if r["delta_abs"] is not None
        ],
        key=lambda d: abs(float(d["delta_abs_rho_minus_r"])),
        reverse=True,
    )[:5]

    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update(
        {
            "method": method,
            "data_split": data_split,
            "fold": fold,
            "alpha": alpha_val,
            "n_obs": n_obs,
            "tie_method": "average_exact_correction",
            "pruned_in_split": dropped_in_split,
        }
    )
    evidence = {
        "n_obs": n_obs,
        "alpha": alpha_val,
        "y_tied_obs": y_ties,
        "n_evaluated": len(evaluated_universe),
        "n_nominal_significant": sum(1 for e in ranking_entries if (e.p_raw is not None and e.p_raw < alpha_val)),
        "pearson_comparison_note": (
            "Comparação calculada exatamente sobre as mesmas observações válidas; diferenças entre |ρ| e |r| "
            "não comprovam sozinhas não linearidade ou presença de outliers."
        ),
        "largest_pearson_spearman_gaps": max_divergences,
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
        limitations=SPEARMAN_LIMITATIONS,
        interpretation_evidence=deep_freeze_value(evidence),
        unavailability_reason=None,
    )
