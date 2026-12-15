"""
interpretation.py
=================
Geração de justificativas científicas e explicabilidade fundamentadas exclusivamente
nos resultados numéricos reais observados por equipe, alvo, escopo e janela.

Aplica guardas rigorosas contra falácias metodológicas (correlação != causalidade,
VIF != relevância, LASSO=0 != irrelevância universal, concordância != validade preditiva)
e jamais força recomendações positivas quando há pouco sinal ou ausência de seleção.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .config import P3_METHOD_LABELS
from .contracts import MethodResult, PreparedFeatureSelectionData
from .contracts_hybrid import (
    HybridRankingResult,
    SelectionEvaluationReport,
    TemporalStabilityReport,
)
from .diagnostics import DiagnosticsBundle

FALLACY_GUARDS: tuple[str, ...] = (
    "Correlação linear (Pearson) ou monotônica (Spearman) elevada não comprova relação causal.",
    "Significância estatística condicional (p-value) em amostra finita não garante utilidade preditiva fora da amostra.",
    "VIF mede exclusivamente multicolinearidade entre preditores X, nunca importância para o alvo Y.",
    "Importância MDI em Random Forest mede redução média de impureza no treino, não efeito causal ou contribuição percentual na previsão.",
    "Coeficiente LASSO igual a zero não comprova irrelevância universal (pode resultar de colinearidade ou penalização L1 sobre sinal fraco).",
    "Concordância elevada entre métodos no desenvolvimento não comprova validade científica ou capacidade preditiva futura.",
    "Posição elevada no Ranking Híbrido não garante desempenho superior fora da amostra sem validação independente.",
)


def _classify_favorable_vs_unfavorable(
    feature: str,
    participating_methods: Sequence[str],
    method_results: Mapping[str, MethodResult],
    hybrid_entry_ranks: Mapping[str, float],
    hybrid_states: Mapping[str, str],
    n_u: int,
) -> tuple[list[str], list[str], list[str]]:
    """Separa métodos favoráveis, desfavoráveis e critérios nominais atendidos para um atributo."""
    favorable: list[str] = []
    unfavorable: list[str] = []
    criteria_notes: list[str] = []
    top_cutoff = max(1, min(5, max(1, n_u // 3)))

    for m in participating_methods:
        res = method_results.get(m)
        if res is None or not res.applicable:
            continue
        label = P3_METHOD_LABELS.get(m, m)
        st = hybrid_states.get(m, "")
        rk_u = float(hybrid_entry_ranks.get(m, n_u))
        entry = next((e for e in res.full_ranking if e.feature == feature), None)

        if m == "vif":
            if "infinito" in st or st == "multicolinearidade_elevada":
                unfavorable.append(f"{label} (redundância linear elevada: {st})")
            else:
                favorable.append(f"{label} (baixa/moderada redundância: posto {rk_u:.1f})")
            criteria_notes.append(f"VIF: {st} (posto U={rk_u:.1f})")
            continue

        if m == "lasso":
            if st == "selected":
                favorable.append(f"{label} (coeficiente L1 não nulo; posto U={rk_u:.1f})")
                criteria_notes.append(f"LASSO: selecionado (escore={entry.score:+.4f})")
            else:
                unfavorable.append(f"{label} (coeficiente zerado pela penalização L1)")
                criteria_notes.append("LASSO: zeroed_lasso (0,0)")
            continue

        is_sel = entry is not None and entry.selection_status == "selected"
        if m == "significance":
            p_bh = entry.p_adj if entry else None
            if is_sel or rk_u <= top_cutoff:
                favorable.append(f"{label} (posto U={rk_u:.1f}, p_BH={p_bh:.4g})" if p_bh is not None else f"{label} (posto U={rk_u:.1f})")
            else:
                unfavorable.append(f"{label} (sem significância BH < 0,05; posto U={rk_u:.1f})")
            criteria_notes.append(f"OLS HC3: p_BH={p_bh:.4g}" if p_bh is not None else "OLS HC3: indisponível")
            continue

        if is_sel or rk_u <= top_cutoff:
            sc_txt = f"{entry.score:.4f}" if (entry and entry.score is not None) else "—"
            favorable.append(f"{label} (posto U={rk_u:.1f}, escore={sc_txt})")
        else:
            unfavorable.append(f"{label} (posto baixo/sem destaque U={rk_u:.1f})")
        sc_txt = f"{entry.score:.4f}" if (entry and entry.score is not None) else "—"
        criteria_notes.append(f"{m}: {entry.selection_status if entry else st} (escore={sc_txt})")

    return favorable, unfavorable, criteria_notes


def build_attribute_justifications(
    prepared: PreparedFeatureSelectionData,
    hybrid: HybridRankingResult,
    method_results: Mapping[str, MethodResult],
    *,
    stability: TemporalStabilityReport | None = None,
    diagnostics: DiagnosticsBundle | None = None,
) -> tuple[dict[str, Any], ...]:
    """Constrói dossiê explicativo individual por atributo ancorado em evidências numéricas."""
    if not hybrid.applicable or not hybrid.full_ranking:
        return ()

    n_u = len(hybrid.common_universe)
    vif_res = method_results.get("vif")
    vif_by_f = {e.feature: e for e in vif_res.full_ranking} if (vif_res and vif_res.applicable) else {}
    red_notes = {str(r["feature"]): str(r.get("note", "")) for r in prepared.redundancy_flagged_features}
    hyb_stab_stats = (
        dict(stability.hybrid_stability.get("feature_stats", {}))
        if (stability is not None and stability.applicable and stability.hybrid_stability.get("applicable"))
        else {}
    )
    lasso_stab_stats = (
        dict(stability.per_method.get("lasso", {}).get("feature_stats", {}))
        if (stability is not None and stability.applicable and stability.per_method.get("lasso", {}).get("applicable"))
        else {}
    )

    skew_flagged = set(diagnostics.get(9).observed_result.get("strong_skew_features", [])) if diagnostics else set()
    dossiers: list[dict[str, Any]] = []

    for entry in hybrid.full_ranking:
        feat = entry.feature
        fav, unfav, crit = _classify_favorable_vs_unfavorable(
            feat, hybrid.participating_methods, method_results,
            entry.individual_ranks, entry.special_states, n_u,
        )

        # Estabilidade temporal real do atributo (quando executada)
        if feat in hyb_stab_stats:
            hs = hyb_stab_stats[feat]
            ls = lasso_stab_stats.get(feat, {})
            stab_info = {
                "evaluated": True,
                "hybrid_top_5_freq": f"{hs['top_5_count']}/{stability.n_folds}",
                "hybrid_mean_rank_folds": hs.get("mean_rank"),
                "hybrid_rank_std_folds": hs.get("rank_std"),
                "lasso_effective_selection_freq": (
                    f"{ls['effective_selection_count']}/{stability.n_folds}"
                    if "effective_selection_count" in ls
                    else "não avaliado"
                ),
            }
        else:
            stab_info = {"evaluated": False, "note": "Estabilidade temporal ainda não executada neste recorte."}

        # Redundância e VIF observados
        vif_e = vif_by_f.get(feat)
        redundancy_info = {
            "vif": vif_e.score if vif_e else None,
            "vif_is_infinite": bool(vif_e.extra.get("vif_is_infinite")) if vif_e else False,
            "vif_status": vif_e.extra.get("vif_status") if vif_e else None,
            "redundancy_group_note": red_notes.get(feat),
        }

        feat_limits: list[str] = []
        if not hybrid.has_discriminative_signal:
            feat_limits.append("Sem discriminação efetiva entre atributos pelos métodos ativos neste recorte.")
        if entry.rank_dispersion > max(2.5, n_u * 0.25):
            feat_limits.append(f"Alta discordância entre métodos (desvio padrão dos postos = {entry.rank_dispersion:.2f}).")
        if feat in skew_flagged:
            feat_limits.append("Distribuição assimétrica forte (|G₁| >= 1,0): recomenda-se confrontar métricas lineares com postos/MI.")
        if entry.special_states.get("lasso") == "zeroed_lasso":
            feat_limits.append("Zerada pelo LASSO sob α ótimo em MAE.")
        if redundancy_info["vif"] is not None and float(redundancy_info["vif"]) > 10.0:
            feat_limits.append(f"Colinearidade linear severa entre preditores (VIF = {float(redundancy_info['vif']):.2f} > 10).")

        dossiers.append({
            "feature": feat,
            "label": entry.label,
            "aggregated_rank": entry.rank,
            "mean_rank": entry.mean_rank,
            "individual_ranks_in_u": dict(entry.individual_ranks),
            "raw_individual_ranks": dict(entry.raw_individual_ranks),
            "original_scores": dict(entry.original_scores),
            "criteria_summary": crit,
            "favorable_methods": fav,
            "unfavorable_methods": unfav,
            "stability": stab_info,
            "redundancy": redundancy_info,
            "limitations": feat_limits,
        })

    return tuple(dossiers)


def build_scientific_narrative(
    prepared: PreparedFeatureSelectionData,
    hybrid: HybridRankingResult,
    method_results: Mapping[str, MethodResult],
    *,
    stability: TemporalStabilityReport | None = None,
    selection_eval: SelectionEvaluationReport | None = None,
    diagnostics: DiagnosticsBundle | None = None,
) -> dict[str, Any]:
    """Produz interpretação técnica crítica ancorada nos resultados e sem falácias."""
    cfg = prepared.effective_config
    scope_desc = (
        "Escopo B (seleção preditiva temporal com variáveis históricas estritamente anteriores à partida t)"
        if cfg.scope == "temporal"
        else "Escopo A (associação explicativa contemporânea na mesma partida t — NÃO constitui previsão futura)"
    )

    key_findings: list[str] = []
    caution_flags: list[str] = []

    if not hybrid.applicable:
        caution_flags.append(hybrid.unavailability_reason or "Ranking híbrido indisponível neste recorte.")
        return {
            "team": cfg.team, "target": cfg.target, "scope": cfg.scope,
            "signal_strength_classification": "indisponivel",
            "headline": f"Análise indisponível para {cfg.team} / {cfg.target} ({scope_desc}).",
            "key_findings": key_findings,
            "caution_flags": caution_flags,
            "attribute_justifications": (),
            "fallacy_guards": FALLACY_GUARDS,
        }

    # Avalia força de sinal real sem forçar recomendação positiva
    lasso_res = method_results.get("lasso")
    sig_res = method_results.get("significance")
    rf_res = method_results.get("random_forest")

    lasso_all_zero = bool(lasso_res and lasso_res.applicable and lasso_res.interpretation_evidence.get("all_coefficients_zeroed"))
    n_sig_bh = int(sig_res.interpretation_evidence.get("regression_summary", {}).get("n_significant_hc3_bh", 0)) if (sig_res and sig_res.applicable) else 0
    ols_hc3_unavail = bool((sig_res and not sig_res.applicable) or any(u.get("method") == "significance" for u in hybrid.unavailable_methods))

    if cfg.scope == "contemporaneo":
        caution_flags.append("Escopo A (contemporâneo): analisa relações retrospectivas na mesma partida t e NÃO comprova capacidade preditiva futura.")
    if ols_hc3_unavail:
        caution_flags.append("Significância OLS-HC3 indisponível no recorte (ex.: alavancagem unitária por jogo único em prorrogação) e omitida sem substituição oculta.")
    if lasso_all_zero:
        caution_flags.append("LASSO Regression zerou todos os coeficientes por validação temporal MAE, indicando ausência de ganho linear parcimonioso sobre a média histórica.")
    if rf_res and rf_res.applicable and rf_res.interpretation_evidence.get("degenerate_no_splits"):
        caution_flags.append("Random Forest produziu árvores degeneradas sem divisões válidas no recorte.")

    mean_agree_rho = hybrid.agreement.get("summary", {}).get("mean_spearman")
    top3_names = [e.feature for e in hybrid.top_k(3)] if hybrid.has_discriminative_signal else []

    if not hybrid.has_discriminative_signal:
        signal_cls = "sem_sinal_discriminativo"
        headline = f"Ausência de consenso discriminativo em {cfg.team} / {cfg.target} ({cfg.scope}): nenhum atributo destacou-se de forma consistente."
    else:
        eval_improves = False
        if selection_eval is not None:
            cs = selection_eval.comparable_summary
            bl_mae = cs.get("baseline_mean_train", {}).get("mean_eval_mae")
            best_top_mae = min(
                [m for m in (cs.get("top_3", {}).get("mean_eval_mae"), cs.get("top_5", {}).get("mean_eval_mae")) if m is not None],
                default=None,
            )
            eval_improves = bool(bl_mae is not None and best_top_mae is not None and best_top_mae < bl_mae)
            key_findings.append(
                f"Avaliação temporal comparativa (Ridge fixo): MAE médio Baseline média={bl_mae:.3f} vs. Top K mínimo={best_top_mae:.3f} "
                "(concordância/estabilidade entre métodos não equivale automaticamente a utilidade preditiva nem piora de erro comprova causa única)."
                if (bl_mae is not None and best_top_mae is not None)
                else "Avaliação temporal comparativa executada sem ganho numérico consistente (piora ou ganho de MAE não isola causa única sem validação adicional)."
            )

        stab_txt = ""
        if stability is not None and stability.applicable and stability.hybrid_stability.get("applicable"):
            j5 = stability.hybrid_stability.get("mean_jaccard_top_5")
            sp_st = stability.hybrid_stability.get("mean_spearman")
            stab_txt = f"Estabilidade entre os 3 folds: Jaccard Top-5 médio = {j5:.3f}, Spearman médio = {sp_st:.3f}." if (j5 is not None and sp_st is not None) else ""
            if j5 is not None and j5 < 0.45:
                caution_flags.append(f"Baixa estabilidade temporal no Top 5 (Jaccard médio = {j5:.3f} < 0,45) devido a amostra curta e sobreposição dos folds.")

        if cfg.scope == "contemporaneo":
            signal_cls = "associacao_contemporanea"
            headline = (
                f"Escopo A — {cfg.team}/{cfg.target}: destaques explicativos na mesma partida ({', '.join(top3_names)}), "
                "refletindo relações contemporâneas do box score (não previsão futura)."
            )
        elif lasso_all_zero and n_sig_bh == 0 and not eval_improves:
            signal_cls = "sinal_fraco_ou_nulo"
            headline = (
                f"Sinal preditivo temporal fraco ou inconsistente em {cfg.team}/{cfg.target}: "
                f"LASSO=0 integral e 0 variáveis significativas após correção BH (Top 3 exploratório: {', '.join(top3_names)})."
            )
        else:
            signal_cls = "sinal_moderado_com_ressalvas"
            headline = f"Destaques relativos no Ranking Híbrido para {cfg.team}/{cfg.target}: {', '.join(top3_names)} (sujeito às ressalvas amostrais e temporais)."

        key_findings.append(
            f"Universo comum avaliado U possui {len(hybrid.common_universe)} atributos entre {len(hybrid.participating_methods)} métodos ativos; "
            + (f"concordância Spearman média = {mean_agree_rho:.3f}." if mean_agree_rho is not None else "concordância parcialmente indefinida.")
        )
        if stab_txt:
            key_findings.append(stab_txt)
        key_findings.append(
            f"Significância condicional OLS-HC3 (BH < 0,05): {n_sig_bh} atributo(s); LASSO não nulos: "
            f"{lasso_res.interpretation_evidence.get('n_selected', 0) if (lasso_res and lasso_res.applicable) else 'não selecionado/indisponível'}."
        )

    attr_dossiers = build_attribute_justifications(
        prepared, hybrid, method_results, stability=stability, diagnostics=diagnostics,
    )

    return {
        "team": cfg.team,
        "target": cfg.target,
        "scope": cfg.scope,
        "scope_description": scope_desc,
        "signal_strength_classification": signal_cls,
        "headline": headline,
        "key_findings": tuple(key_findings),
        "caution_flags": tuple(caution_flags),
        "attribute_justifications": attr_dossiers,
        "non_comparable_attributes": tuple(dict(r) for r in hybrid.non_comparable_attributes),
        "excluded_attributes": tuple(dict(r) for r in hybrid.excluded_attributes),
        "fallacy_guards": FALLACY_GUARDS,
    }
