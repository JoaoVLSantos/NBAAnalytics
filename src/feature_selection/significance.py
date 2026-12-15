"""
significance.py
===============
Módulo independente de seleção por Teste de Significância Estatística em Regressão
Linear Múltipla (OLS com intercepto via SVD estável em `_ols_engine.py`).

Procedimento principal: erros padrão robustos HC3 + ajuste Benjamini-Hochberg (FDR).
Comparativos paralelos: erros padrão Clássicos OLS, HAC (Newey-West Bartlett) e Holm.
Nunca substitui OLS singular por Ridge/LASSO e nunca utiliza o teste reservado.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._method_common import (
    build_unavailable_method_result,
    compute_average_ranks,
    extract_training_slice,
    feature_display_meta,
    validate_alpha,
)
from ._ols_engine import fit_ols_with_uncertainty
from .config import DEFAULT_ALPHA, P3_METHOD_LABELS, compute_hac_default_lags
from .contracts import (
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    deep_freeze_value,
)
from .eligibility import resolve_eligibility_plan
from .validation import assess_structural_viability

SIGNIFICANCE_LIMITATIONS: tuple[str, ...] = (
    "HC3 corrige heterocedasticidade e alavancagem elevada sob observações condicionalmente independentes, mas NÃO corrige autocorrelação serial.",
    "HAC (Newey-West) é um estimador assintótico para dependência temporal e NÃO garante inferência exata em amostras pequenas (n ≈ 28–60).",
    "Sob correlação entre preditoras e dependência serial, o controle de FDR via Benjamini-Hochberg torna-se aproximado; Holm controla FWER de forma mais conservadora.",
    "Ausência de significância estatística (p_BH >= 0,05) não comprova ausência de relevância preditiva — pode refletir colinearidade ou amostra reduzida.",
    "Inferência OLS executada após seleção prévia no mesmo recorte está sujeita a viés pós-seleção nos p-valores.",
)


def _significance_criteria_table(alpha: float, hac_lags: int, df_res: int | None) -> tuple[MethodCriteriaEntry, ...]:
    """Tabela de critérios matemáticos internos da inferência OLS."""
    df_txt = f"t(df_res={df_res})" if df_res is not None else "t(df_res = n − rank([1, X]))"
    return (
        MethodCriteriaEntry(
            criterion="Procedimento principal e ordenação",
            rule=f"HC3 com distribuição {df_txt}; ranking crescente por p_bruto_HC3",
            detail="Estima OLS por SVD sem inversão explícita de X'X; desempate por |t_HC3| decrescente (média em empates).",
        ),
        MethodCriteriaEntry(
            criterion="Critério principal de seleção",
            rule=f"p_BH(HC3) < {alpha:.2f} (família = preditoras, sem intercepto)",
            detail="Correção Benjamini-Hochberg (FDR) aplicada sobre os m atributos avaliados; Holm exibido em paralelo.",
        ),
        MethodCriteriaEntry(
            criterion="Sensibilidade de incerteza",
            rule=f"Clássico OLS vs. HC3 vs. HAC Newey-West (Bartlett, L={hac_lags}, ajuste n/df_res)",
            detail="Compara os três estimadores sobre exatamente o mesmo modelo e as mesmas observações cronológicas.",
        ),
        MethodCriteriaEntry(
            criterion="Política estrutural de posto e falhas",
            rule="Poda só constantes e identidades exatas no treino; 0 regularização oculta",
            detail="Se posto pós-poda < p + 1, df_res < mínimo ou R² ≈ 1, OLS é declarado indisponível explicitamente.",
        ),
    )


def _build_ols_ranking_entries(
    uncertainty_rows: list[dict[str, Any]],
    *,
    alpha_val: float,
    n_obs: int,
    redundancy_notes: dict[str, str],
    funnel_by_name: dict[str, Any],
    tf_name: str,
) -> tuple[tuple[MethodRankingEntry, ...], dict[str, float | None], int]:
    """Ordena p-valores HC3 válidos, aplica posto médio em empates e preserva inválidos."""
    valid_items = [
        r for r in uncertainty_rows
        if r["p_hc3_raw"] is not None and np.isfinite(r["p_hc3_raw"]) and r["se_hc3"] is not None
    ]
    invalid_items = [r for r in uncertainty_rows if r not in valid_items]

    valid_items.sort(key=lambda item: (float(item["p_hc3_raw"]), -abs(float(item["t_hc3"])), item["feature"]))
    ranks = compute_average_ranks([float(item["p_hc3_raw"]) for item in valid_items], descending=False)

    entries: list[MethodRankingEntry] = []
    original_scores: dict[str, float | None] = {}

    for pos, (item, rk) in enumerate(zip(valid_items, ranks)):
        feat = item["feature"]
        p_raw_val = float(item["p_hc3_raw"])
        p_bh_val = float(item["p_hc3_bh"]) if item["p_hc3_bh"] is not None else None
        p_hm_val = float(item["p_hc3_holm"]) if item["p_hc3_holm"] is not None else None
        beta_v = float(item["beta_raw"])
        red_note = redundancy_notes.get(feat)

        if p_bh_val is not None and p_bh_val < alpha_val:
            sel_status = "selected"
            dir_cls = "significativa_positiva" if beta_v > 0 else "significativa_negativa"
        else:
            sel_status = "flagged_redundant" if red_note else "not_selected"
            dir_cls = "apenas_nominal" if p_raw_val < alpha_val else "nao_significativa"

        label, unit = feature_display_meta(feat, funnel_by_name, tf_name)
        original_scores[feat] = beta_v
        entries.append(
            MethodRankingEntry(
                rank=rk, feature=feat, label=label, unit=unit, score=p_raw_val,
                signed_value=beta_v, abs_value=abs(float(item["t_hc3"])),
                p_raw=p_raw_val, p_adj=p_bh_val, p_adj_secondary=p_hm_val,
                selection_status=sel_status, in_top_3=pos < 3, in_top_5=pos < 5, in_top_10=pos < 10,
                direction_class=dir_cls, n_obs=n_obs,
                extra=deep_freeze_value({**item, "redundancy_note": red_note}),
            )
        )

    for item in invalid_items:
        feat = item["feature"]
        label, unit = feature_display_meta(feat, funnel_by_name, tf_name)
        original_scores[feat] = float(item["beta_raw"])
        entries.append(
            MethodRankingEntry(
                rank=None, feature=feat, label=label, unit=unit, score=None,
                signed_value=float(item["beta_raw"]), abs_value=None,
                p_raw=None, p_adj=None, p_adj_secondary=None,
                selection_status="unavailable", in_top_3=False, in_top_5=False, in_top_10=False,
                direction_class="indisponivel", n_obs=n_obs,
                extra=deep_freeze_value(item),
            )
        )

    return tuple(entries), original_scores, len(valid_items)


def run_significance_selection(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    alpha: float = DEFAULT_ALPHA,
    hac_maxlags: int | None = None,
) -> MethodResult:
    """Executa inferência OLS múltipla com intercepto, HC3 (principal), Clássico e HAC."""
    alpha_val = validate_alpha(alpha)
    method = "significance"
    method_label = P3_METHOD_LABELS[method]
    default_crit = _significance_criteria_table(alpha_val, 0, None)

    try:
        sl = extract_training_slice(prepared, data_split=data_split, fold=fold)
    except ValueError as exc:
        if str(data_split).strip().lower() == "test":
            raise
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared,
            scope_label=f"fold_{fold}" if data_split == "fold" and fold is not None else str(data_split),
            effective_extra={"alpha": alpha_val, "data_split": data_split, "fold": fold},
            excluded_attributes=[dict(r) for r in prepared.excluded_features],
            criteria_table=default_crit, warnings=[], limitations=SIGNIFICANCE_LIMITATIONS, reason=str(exc),
        )

    n_obs = int(len(sl.y))
    hac_lags = compute_hac_default_lags(n_obs) if hac_maxlags is None else int(hac_maxlags)
    if hac_lags < 0 or (n_obs > 2 and hac_lags >= n_obs - 1):
        raise ValueError(f"hac_maxlags inválido ({hac_lags}) para amostra n={n_obs}; esperado 0 <= L < n - 1.")

    viab = sl.viability
    if viab is None:
        elig = resolve_eligibility_plan(prepared.effective_config)
        viab = assess_structural_viability(
            sl.X, scope_label=sl.scope_label,
            min_ols_df_res=prepared.effective_config.min_ols_df_res,
            temporal_source_map=elig.temporal_source_map,
        )

    exclusions = list(sl.base_exclusions)
    const_set = set(viab.constant_features)
    post_cols = list(viab.post_pruning_features)
    post_set = set(post_cols)
    for col in sl.X.columns:
        if col not in post_set:
            if col in const_set:
                msg = "Variância nula no recorte de treino (colinear com o intercepto); podada antes de OLS."
                cat = "variancia_nula_treino"
            else:
                msg = "Agregado linear redundante de identidade exata no treino (`REB`/`PTS`); podada mantendo componentes."
                cat = "identidade_linear_exata"
            exclusions.append({"feature": str(col), "stage": "excluido_no_treino", "reason": msg, "category": cat})

    y_vals = sl.y.to_numpy(dtype=float)
    y_finite = bool(n_obs > 0 and np.all(np.isfinite(y_vals)))
    y_std = float(np.std(y_vals, ddof=0)) if y_finite else 0.0
    criteria_table = _significance_criteria_table(alpha_val, hac_lags, viab.post_pruning_df_res)

    if not y_finite or y_std <= 1e-12 or not viab.post_pruning_ols_viable:
        reason = (
            f"Alvo '{prepared.effective_config.target}' constante ou não finito no recorte '{sl.scope_label}'."
            if (not y_finite or y_std <= 1e-12)
            else str(viab.infeasibility_reason or f"OLS estruturalmente inviável em '{sl.scope_label}'.")
        )
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={
                "alpha": alpha_val, "data_split": data_split, "fold": fold, "n_obs": n_obs,
                "rank_post_pruning": viab.post_pruning_rank, "df_res": viab.post_pruning_df_res,
                "condition_number": viab.post_pruning_condition_number,
            },
            excluded_attributes=exclusions, criteria_table=criteria_table,
            warnings=list(viab.exact_singularities), limitations=SIGNIFICANCE_LIMITATIONS, reason=reason,
            evidence={
                "n_obs": n_obs, "rank_post_pruning": viab.post_pruning_rank,
                "df_res": viab.post_pruning_df_res, "condition_number": viab.post_pruning_condition_number,
            },
        )

    X_post = sl.X[post_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(X_post)):
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={"alpha": alpha_val, "data_split": data_split, "fold": fold, "n_obs": n_obs},
            excluded_attributes=exclusions, criteria_table=criteria_table, warnings=[],
            limitations=SIGNIFICANCE_LIMITATIONS, reason="Valores não finitos detectados na matriz X pós-poda.",
        )

    fit = fit_ols_with_uncertainty(
        X_post, y_vals, post_cols, alpha=alpha_val, hac_lags=hac_lags,
        min_ols_df_res=prepared.effective_config.min_ols_df_res,
        condition_number=viab.post_pruning_condition_number,
    )

    if fit.perfect_fit or fit.cov_classic is None:
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={
                "alpha": alpha_val, "data_split": data_split, "fold": fold, "n_obs": n_obs,
                "rank_post_pruning": fit.rank_svd, "df_res": fit.df_res, "r2": fit.r2,
            },
            excluded_attributes=exclusions, criteria_table=criteria_table, warnings=fit.warnings,
            limitations=SIGNIFICANCE_LIMITATIONS, reason=fit.warnings[0],
            evidence={
                "n_obs": n_obs, "p_predictors": fit.p_eval, "rank_post_pruning": fit.rank_svd,
                "df_res": fit.df_res, "r2": fit.r2, "rss": fit.rss,
                "betas_raw": {c: float(b) for c, b in zip(post_cols, fit.beta_raw[1:])} if fit.beta_raw.size else {},
                "max_leverage": fit.max_leverage,
            },
        )

    ranking_entries, original_scores, n_valid_hc3 = _build_ols_ranking_entries(
        fit.uncertainty_rows, alpha_val=alpha_val, n_obs=n_obs,
        redundancy_notes=sl.redundancy_notes, funnel_by_name=sl.funnel_by_name,
        tf_name=prepared.effective_config.temporal_transform,
    )

    dropped_in_split = [c for c in sl.X.columns if c not in post_set]
    if n_valid_hc3 == 0:
        status, applicable = "unavailable", False
        unavail_reason = (
            "Ajuste OLS, Clássico e HAC disponíveis; procedimento principal HC3 indisponível neste recorte "
            "(ex.: alavancagem unitária 1 - h_ii <= 1e-8)."
        )
    elif dropped_in_split or n_valid_hc3 < len(post_cols) or not fit.ha_ok:
        status, applicable, unavail_reason = "partial", True, None
    else:
        status, applicable, unavail_reason = "ok", True, None

    all_warnings = list(dict.fromkeys([*sl.base_warnings, *fit.warnings]))
    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update(
        {
            "method": method, "data_split": data_split, "fold": fold, "alpha": alpha_val,
            "se_primary": "hc3", "p_adjustment_primary": "bh", "p_adjustment_secondary": "holm",
            "hac_kernel": "bartlett", "hac_maxlags": hac_lags, "hac_use_correction": True,
            "reference_distribution": f"Student-t(df={fit.df_res})", "n_obs": n_obs,
            "p_evaluated": fit.p_eval, "df_res": fit.df_res, "pruned_in_split": dropped_in_split,
        }
    )

    reg_summary = {
        "n_obs": n_obs, "p_predictors": fit.p_eval, "k_params_with_intercept": fit.k_params,
        "rank_with_intercept": fit.rank_svd, "df_res": fit.df_res,
        "r2": fit.r2, "r2_adj": fit.r2_adj, "rss": fit.rss, "tss": fit.tss,
        "s2_classic": fit.s2_classic, "condition_number": viab.post_pruning_condition_number,
        "max_leverage": fit.max_leverage, "high_leverage_cutoff": fit.high_lev_cutoff,
        "high_leverage_count": fit.high_lev_count, "extreme_unit_leverage": fit.extreme_unit_lev,
        "hac_kernel": "bartlett", "hac_maxlags": hac_lags, "hac_use_correction": True,
        "reference_distribution": f"Student-t(df={fit.df_res})",
        "n_significant_hc3_bh": sum(1 for e in ranking_entries if e.selection_status == "selected"),
        "n_significant_hc3_holm": sum(1 for e in ranking_entries if e.p_adj_secondary is not None and e.p_adj_secondary < alpha_val),
        "n_significant_hc3_nominal": sum(1 for e in ranking_entries if e.p_raw is not None and e.p_raw < alpha_val),
    }

    evidence = {
        "regression_summary": reg_summary,
        "availability_breakdown": {
            "ols_fit": True,
            "classic_cov": bool(fit.cl_ok),
            "hc3_cov": bool(fit.h3_ok),
            "hac_cov": bool(fit.ha_ok),
            "hc3_primary_ranking": bool(n_valid_hc3 > 0),
        },
        "intercept": fit.intercept_info,
        "uncertainty_comparison": fit.uncertainty_rows,
        "cov_classic": fit.cov_classic.tolist(),
        "cov_hc3": fit.cov_hc3.tolist() if fit.cov_hc3 is not None else None,
        "cov_hac": fit.cov_hac.tolist() if fit.cov_hac is not None else None,
        "leverage_diag": fit.h_diag.tolist(),
        "h3_valid": fit.h3_ok, "cl_valid": fit.cl_ok, "hac_valid": fit.ha_ok,
        "scope_notice": prepared.scope_notice,
    }

    return MethodResult(
        method=method, method_label=method_label, status=status, applicable=applicable,
        requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
        effective_config=deep_freeze_value(eff_cfg), data_scope_label=sl.scope_label,
        evaluated_universe=tuple(post_cols),
        excluded_attributes=tuple(deep_freeze_value(r) for r in exclusions),
        full_ranking=ranking_entries, original_scores=deep_freeze_value(original_scores),
        criteria_table=criteria_table, warnings=tuple(all_warnings),
        limitations=SIGNIFICANCE_LIMITATIONS,
        interpretation_evidence=deep_freeze_value(evidence),
        unavailability_reason=unavail_reason,
    )
