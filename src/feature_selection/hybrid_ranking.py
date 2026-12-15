"""
hybrid_ranking.py
=================
Consolidação do Ranking Híbrido por média ponderada de postos (pesos iguais por padrão)
sobre o universo comum U entre os métodos selecionados pelo usuário.

Preserva integralmente os rankings individuais originais, recalcula postos apenas dentro de U,
mantém VIF opcional e desmarcado por padrão, diferencia ausência de consenso de indisponibilidade
e audita casos especiais (LASSO=0 parcial/integral, VIF infinito matemático vs. numérico).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ._agreement import compute_method_agreement
from ._method_common import compute_average_ranks, feature_display_meta
from .config import DEFAULT_LASSO_COEF_ZERO_TOL, P3_METHOD_LABELS
from .contracts import MethodCriteriaEntry, MethodResult, PreparedFeatureSelectionData, deep_freeze_value
from .contracts_hybrid import HybridRankingEntry, HybridRankingResult

DEFAULT_HYBRID_METHODS: tuple[str, ...] = (
    "pearson",
    "spearman",
    "significance",
    "mutual_information",
    "random_forest",
    "lasso",
)
VALID_HYBRID_METHODS: tuple[str, ...] = DEFAULT_HYBRID_METHODS + ("vif",)

HYBRID_LIMITATIONS: tuple[str, ...] = (
    "Ranking híbrido ordena consistência entre métodos ativos sobre o universo comum U; posição agregada alta NÃO equivale a seleção definitiva nem comprova ganho preditivo fora da amostra.",
    "Atributos excluídos de algum método participante (ex.: agregados lineares podados em OLS/VIF ou constantes no fold) ficam fora de U na comparação agregada e são listados em não comparáveis.",
    "Média de postos atribui o mesmo peso padrão a técnicas lineares, não lineares e multivariadas; LASSO=0 integral e estimativas degeneradas contribuem neutramente sem criar sinal inexistente.",
    "Quando VIF participa opcionalmente (ranking crescente), o híbrido passa a combinar relevância para o alvo com menor multicolinearidade linear (VIF nunca mede importância direta para Y).",
)


def _hybrid_criteria_table(include_vif: bool, vif_stage: str, weights: Mapping[str, float]) -> tuple[MethodCriteriaEntry, ...]:
    w_str = ", ".join(f"{m}:{w:.3g}" for m, w in weights.items())
    return (
        MethodCriteriaEntry(
            criterion="Fórmula agregadora híbrida",
            rule="R̄_j = (Σ w_m · r_{j,m}) / (Σ w_m) sobre o universo comum U; ordenação crescente por R̄_j",
            detail=f"Pesos ativos: [{w_str}]; empates em U recebem posto médio ('average').",
        ),
        MethodCriteriaEntry(
            criterion="Universo comum e não comparáveis",
            rule="U = ⋂_m atributos válidos nos métodos participantes (mesmos equipe, alvo, escopo, janela e n_obs)",
            detail="Rankings individuais originais permanecem intactos; postos são recalculados apenas dentro de U.",
        ),
        MethodCriteriaEntry(
            criterion="Casos especiais (LASSO=0, indisponível e empates totais)",
            rule="Indisponível omitido (sem posto artificial); LASSO=0 recebe cauda média; empates integrais recebem posto neutro (|U|+1)/2",
            detail="Diferencia 'no_consensus' (todos não discriminativos) de 'unavailable' (sem universo/métodos válidos).",
        ),
        MethodCriteriaEntry(
            criterion="Participação opcional do VIF",
            rule=f"include_vif={include_vif} (padrão False); recorte='{vif_stage}' em ordem crescente (menor multicolinearidade)",
            detail="Combina relevância + baixa multicolinearidade; VIF=∞ matemático e tratado numericamente como ∞ auditados separadamente.",
        ),
    )


def _validate_compatibility(prepared: PreparedFeatureSelectionData, results: Sequence[MethodResult]) -> None:
    """Impede agregar resultados de equipes, alvos, escopos, transformações ou recortes distintos."""
    ref_cfg = prepared.effective_config
    for res in results:
        ec = res.effective_config
        checks = (
            ("team", ref_cfg.team, ec.get("team")),
            ("target", ref_cfg.target, ec.get("target")),
            ("scope", ref_cfg.scope, ec.get("scope")),
            ("temporal_transform", ref_cfg.temporal_transform, ec.get("temporal_transform")),
            ("feature_pool", ref_cfg.feature_pool, ec.get("feature_pool")),
        )
        for field_name, exp_v, got_v in checks:
            if got_v is not None and exp_v != got_v:
                raise ValueError(
                    f"Resultados incompatíveis no Ranking Híbrido ({res.method}): '{field_name}' esperado='{exp_v}', obtido='{got_v}'."
                )


def _rerank_method_in_common_universe(
    res: MethodResult,
    common_universe: Sequence[str],
    *,
    vif_stage: str,
) -> tuple[dict[str, float], dict[str, str], dict[int, set[str]], bool, str | None]:
    """
    Recalcula postos de um método apenas dentro de `common_universe` preservando o ranking original.
    Retorna (ranks_u, special_states, effective_topk_sets, is_discriminative, non_discrim_reason).
    """
    method = res.method
    n_u = len(common_universe)
    neutral_rank = (n_u + 1) / 2.0
    by_f = {e.feature: e for e in res.full_ranking}
    states: dict[str, str] = {}

    if method == "vif" and vif_stage == "pre_treatment":
        pre_map = {r["feature"]: r for r in res.interpretation_evidence.get("pre_treatment", [])}
        finite_feats = [f for f in common_universe if f in pre_map and not pre_map[f].get("vif_is_infinite") and pre_map[f].get("vif") is not None]
        inf_feats = [f for f in common_universe if f not in finite_feats]
        if finite_feats:
            f_ranks = compute_average_ranks([float(pre_map[f]["vif"]) for f in finite_feats], descending=False)
        else:
            f_ranks = []
        ranks_u: dict[str, float] = {f: float(rk) for f, rk in zip(finite_feats, f_ranks)}
        if inf_feats:
            tail_rk = ((len(finite_feats) + 1) + n_u) / 2.0
            for f in inf_feats:
                ranks_u[f] = tail_rk
        for f in common_universe:
            rec = pre_map.get(f, {})
            if rec.get("vif_is_infinite"):
                nat = rec.get("vif_infinity_nature")
                states[f] = f"vif_{nat}" if nat else "vif_tratado_numericamente_como_infinito"
            else:
                states[f] = str(rec.get("status", "vif_finito"))
        is_disc = len({round(v, 12) for v in ranks_u.values()}) > 1
        eff_top = {k: set(sorted(common_universe, key=lambda fn: (ranks_u[fn], fn))[: min(k, n_u)]) for k in (3, 5, 10)}
        return ranks_u, states, eff_top, is_disc, (None if is_disc else "Todos os VIFs empatados em U.")

    if method == "vif":
        # Pós-tratamento
        finite_feats = [f for f in common_universe if not by_f[f].extra.get("vif_is_infinite") and by_f[f].score is not None]
        inf_feats = [f for f in common_universe if f not in finite_feats]
        f_ranks = compute_average_ranks([float(by_f[f].score) for f in finite_feats], descending=False) if finite_feats else []
        ranks_u = {f: float(rk) for f, rk in zip(finite_feats, f_ranks)}
        if inf_feats:
            tail_rk = ((len(finite_feats) + 1) + n_u) / 2.0
            for f in inf_feats:
                ranks_u[f] = tail_rk
        for f in common_universe:
            ex = by_f[f].extra
            if ex.get("vif_is_infinite"):
                tol_val = ex.get("tolerance")
                # Garante correção: tolerância > 1e-12 sem identidade exata não deve ser rotulada matematicamente infinita
                st_raw = ex.get("vif_status")
                nat = ex.get("vif_infinity_nature")
                if nat == "matematicamente_infinito" and st_raw != "identidade_matematica_exata" and (tol_val is None or float(tol_val) > 1e-12):
                    nat = "tratado_numericamente_como_infinito"
                states[f] = f"vif_{nat or 'tratado_numericamente_como_infinito'}"
            else:
                states[f] = str(ex.get("vif_status", by_f[f].selection_status))
        is_disc = len({round(v, 12) for v in ranks_u.values()}) > 1
        eff_top = {k: set(sorted(common_universe, key=lambda fn: (ranks_u[fn], fn))[: min(k, n_u)]) for k in (3, 5, 10)}
        return ranks_u, states, eff_top, is_disc, (None if is_disc else "Todos os VIFs empatados em U.")

    if method == "lasso":
        zero_tol = float(res.effective_config.get("coef_zero_tol", DEFAULT_LASSO_COEF_ZERO_TOL))
        nz_feats = [
            f for f in common_universe
            if by_f[f].selection_status != "zeroed_lasso" and abs(float(by_f[f].score or 0.0)) > zero_tol
        ]
        z_feats = [f for f in common_universe if f not in nz_feats]
        for f in nz_feats:
            states[f] = "selected"
        for f in z_feats:
            states[f] = "zeroed_lasso"

        if not nz_feats:
            ranks_u = {f: neutral_rank for f in common_universe}
            eff_top = {3: set(), 5: set(), 10: set()}
            return ranks_u, states, eff_top, False, "Todos os coeficientes LASSO foram zerados (contribuição neutra sem seleção efetiva)."

        nz_ranks = compute_average_ranks([abs(float(by_f[f].score)) for f in nz_feats], descending=True)
        ranks_u = {f: float(rk) for f, rk in zip(nz_feats, nz_ranks)}
        if z_feats:
            tail_rk = ((len(nz_feats) + 1) + n_u) / 2.0
            for f in z_feats:
                ranks_u[f] = tail_rk
        nz_sorted = sorted(nz_feats, key=lambda fn: (ranks_u[fn], fn))
        eff_top = {k: set(nz_sorted[: min(k, len(nz_sorted))]) for k in (3, 5, 10)}
        return ranks_u, states, eff_top, True, None

    # Pearson, Spearman (|coef| desc), Significance (p_raw asc), MI (score desc), RF (MDI desc)
    if method == "significance":
        keys = [float(by_f[f].p_raw if by_f[f].p_raw is not None else 1.0) for f in common_universe]
        raw_ranks = compute_average_ranks(keys, descending=False)
    elif method in ("pearson", "spearman"):
        keys = [abs(float(by_f[f].score or 0.0)) for f in common_universe]
        raw_ranks = compute_average_ranks(keys, descending=True)
    else:
        keys = [float(by_f[f].score or 0.0) for f in common_universe]
        raw_ranks = compute_average_ranks(keys, descending=True)

    ranks_u = {f: float(rk) for f, rk in zip(common_universe, raw_ranks)}
    for f in common_universe:
        states[f] = str(by_f[f].selection_status)

    is_disc = len({round(v, 12) for v in ranks_u.values()}) > 1
    if not is_disc:
        ranks_u = {f: neutral_rank for f in common_universe}
        eff_top = {3: set(), 5: set(), 10: set()}
        return ranks_u, states, eff_top, False, f"Escores integralmente empatados em '{method}' (contribuição neutra)."

    ordered_u = sorted(common_universe, key=lambda fn: (ranks_u[fn], fn))
    eff_top = {k: set(ordered_u[: min(k, n_u)]) for k in (3, 5, 10)}
    return ranks_u, states, eff_top, True, None


def compute_hybrid_ranking(
    prepared: PreparedFeatureSelectionData,
    method_results: Mapping[str, MethodResult],
    *,
    selected_methods: Sequence[str] | None = None,
    include_vif: bool = False,
    vif_stage: str = "post_treatment",
    weights: Mapping[str, float] | None = None,
) -> HybridRankingResult:
    """
    Agrega os rankings individuais selecionados em um Ranking Híbrido reprodutível
    exclusivamente sobre o universo comum U, sem alterar rankings originais.
    """
    if vif_stage not in ("post_treatment", "pre_treatment"):
        raise ValueError(f"vif_stage inválido: '{vif_stage}'. Use 'post_treatment' ou 'pre_treatment'.")

    if selected_methods is None:
        req = list(DEFAULT_HYBRID_METHODS) + (["vif"] if include_vif else [])
    else:
        req = []
        for m in selected_methods:
            m_norm = str(m).strip().lower()
            if m_norm not in VALID_HYBRID_METHODS:
                raise ValueError(f"Método inválido para o Ranking Híbrido: '{m}'.")
            if m_norm not in req:
                req.append(m_norm)
        if include_vif and "vif" not in req:
            req.append("vif")
        if "vif" in req and not include_vif:
            include_vif = True

    if not req:
        raise ValueError("Selecione ao menos um método para construir o Ranking Híbrido.")

    provided_results = [method_results[m] for m in req if m in method_results]
    _validate_compatibility(prepared, provided_results)

    unavailable_methods: list[dict[str, Any]] = []
    usable_results: list[MethodResult] = []
    for m in req:
        if m not in method_results:
            unavailable_methods.append({"method": m, "reason": "Resultado não fornecido ao consolidador."})
        elif not method_results[m].applicable:
            unavailable_methods.append({
                "method": m,
                "reason": method_results[m].unavailability_reason or "Método indisponível neste recorte.",
            })
        else:
            usable_results.append(method_results[m])

    # Pesos padrão iguais (validados estritamente positivos)
    resolved_weights: dict[str, float] = {}
    for res in usable_results:
        w = 1.0 if weights is None else float(weights.get(res.method, 1.0))
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError(f"Peso inválido para método '{res.method}': {w}. Use > 0.")
        resolved_weights[res.method] = w

    if not usable_results:
        return HybridRankingResult(
            status="unavailable", applicable=False, has_discriminative_signal=False,
            requested_methods=tuple(req), participating_methods=(),
            unavailable_methods=tuple(deep_freeze_value(r) for r in unavailable_methods),
            non_discriminative_methods=(), weights=deep_freeze_value({}),
            include_vif=bool(include_vif), vif_stage=vif_stage,
            common_universe=(), non_comparable_attributes=(), excluded_attributes=(),
            full_ranking=(), agreement=deep_freeze_value({}),
            requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
            effective_config=deep_freeze_value({**prepared.effective_config.to_dict(), "selected_methods": req, "include_vif": include_vif}),
            criteria_table=_hybrid_criteria_table(include_vif, vif_stage, {}),
            warnings=tuple(prepared.warnings), limitations=HYBRID_LIMITATIONS,
            unavailability_reason="Nenhum dos métodos solicitados está disponível neste recorte.",
        )

    # Identifica atributos com posto válido em cada método ativo e intersecção comum U
    valid_sets: dict[str, set[str]] = {}
    union_seen: list[str] = []
    for res in usable_results:
        if res.method == "vif" and vif_stage == "pre_treatment":
            feats = [r["feature"] for r in res.interpretation_evidence.get("pre_treatment", []) if r.get("status") not in ("constante", "nao_finito")]
        else:
            feats = [e.feature for e in res.full_ranking if e.rank is not None]
        valid_sets[res.method] = set(feats)
        for f in feats:
            if f not in union_seen:
                union_seen.append(f)

    common_set = set.intersection(*(valid_sets[r.method] for r in usable_results))
    common_universe = [f for f in prepared.X.columns if f in common_set]
    for f in union_seen:
        if f in common_set and f not in common_universe:
            common_universe.append(f)

    # Mapeia atributos não comparáveis e razões nominais por método
    excl_lookup: dict[str, dict[str, str]] = {}
    for res in usable_results:
        excl_lookup[res.method] = {str(ex["feature"]): str(ex.get("reason", "Excluído")) for ex in res.excluded_attributes}

    non_comparable: list[dict[str, Any]] = []
    for f in sorted(set(union_seen) - common_set):
        missing_in = [r.method for r in usable_results if f not in valid_sets[r.method]]
        reasons = {m: excl_lookup[m].get(f, "Ausente do subconjunto válido deste método no treino.") for m in missing_in}
        non_comparable.append({"feature": f, "missing_in_methods": missing_in, "reasons": reasons})

    all_excl = {ex["feature"]: dict(ex) for ex in prepared.excluded_features}
    for res in usable_results:
        for ex in res.excluded_attributes:
            all_excl.setdefault(str(ex["feature"]), dict(ex))

    if not common_universe:
        return HybridRankingResult(
            status="unavailable", applicable=False, has_discriminative_signal=False,
            requested_methods=tuple(req), participating_methods=tuple(r.method for r in usable_results),
            unavailable_methods=tuple(deep_freeze_value(r) for r in unavailable_methods),
            non_discriminative_methods=(), weights=deep_freeze_value(resolved_weights),
            include_vif=bool(include_vif), vif_stage=vif_stage, common_universe=(),
            non_comparable_attributes=tuple(deep_freeze_value(r) for r in non_comparable),
            excluded_attributes=tuple(deep_freeze_value(v) for v in all_excl.values()),
            full_ranking=(), agreement=deep_freeze_value({}),
            requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
            effective_config=deep_freeze_value({**prepared.effective_config.to_dict(), "selected_methods": req, "include_vif": include_vif}),
            criteria_table=_hybrid_criteria_table(include_vif, vif_stage, resolved_weights),
            warnings=tuple(prepared.warnings), limitations=HYBRID_LIMITATIONS,
            unavailability_reason="Interseção comum U vazia entre os métodos participantes neste recorte.",
        )

    # Recalcula postos por método dentro de U
    recalculated_ranks: dict[str, dict[str, float]] = {}
    eff_top_sets: dict[str, dict[int, set[str]]] = {}
    special_by_method: dict[str, dict[str, str]] = {}
    non_discriminative: list[dict[str, str]] = []
    disc_count = 0

    for res in usable_results:
        rks, sts, tops, is_disc, nd_reason = _rerank_method_in_common_universe(res, common_universe, vif_stage=vif_stage)
        recalculated_ranks[res.method] = rks
        special_by_method[res.method] = sts
        eff_top_sets[res.method] = tops
        if is_disc:
            disc_count += 1
        else:
            non_discriminative.append({"method": res.method, "reason": str(nd_reason)})

    agreement = compute_method_agreement(
        common_universe, [r.method for r in usable_results], recalculated_ranks, effective_top_k_sets=eff_top_sets,
    )
    pres_freq = agreement["top_k_presence_freq"]
    weight_sum = sum(resolved_weights[r.method] for r in usable_results)

    funnel_by_name = {rec.name: rec for rec in prepared.attribute_funnel}
    tf_name = prepared.effective_config.temporal_transform
    by_method_entry = {res.method: {e.feature: e for e in res.full_ranking} for res in usable_results}

    raw_rows: list[dict[str, Any]] = []
    for f in common_universe:
        ind_rks = {r.method: float(recalculated_ranks[r.method][f]) for r in usable_results}
        raw_rks = {
            r.method: float(by_method_entry[r.method][f].rank)
            for r in usable_results
            if f in by_method_entry[r.method] and by_method_entry[r.method][f].rank is not None
        }
        orig_sc = {r.method: by_method_entry[r.method][f].score if f in by_method_entry[r.method] else None for r in usable_results}
        sp_states = {r.method: special_by_method[r.method][f] for r in usable_results}
        w_sum = sum(resolved_weights[r.method] * ind_rks[r.method] for r in usable_results)
        mean_rk = float(w_sum / weight_sum)
        pf = pres_freq[f]
        label, unit = feature_display_meta(f, funnel_by_name, tf_name)
        raw_rows.append({
            "feature": f, "label": label, "unit": unit, "mean_rank": mean_rk,
            "weighted_rank_sum": w_sum, "methods_count": len(usable_results),
            "top_k_consensus": {"top_3": pf["top_3_count"], "top_5": pf["top_5_count"], "top_10": pf["top_10_count"]},
            "rank_dispersion": float(pf["rank_std"]), "individual_ranks": ind_rks,
            "raw_individual_ranks": raw_rks, "original_scores": orig_sc, "special_states": sp_states,
        })

    raw_rows.sort(key=lambda d: (round(d["mean_rank"], 12), -d["top_k_consensus"]["top_5"], -d["top_k_consensus"]["top_10"], d["rank_dispersion"], d["feature"]))
    agg_ranks = compute_average_ranks([round(d["mean_rank"], 12) for d in raw_rows], descending=False)
    has_signal = disc_count > 0

    ranking_entries = tuple(
        HybridRankingEntry(
            rank=rk, feature=d["feature"], label=d["label"], unit=d["unit"],
            mean_rank=d["mean_rank"], weighted_rank_sum=d["weighted_rank_sum"],
            methods_count=d["methods_count"], top_k_consensus=deep_freeze_value(d["top_k_consensus"]),
            rank_dispersion=d["rank_dispersion"], individual_ranks=deep_freeze_value(d["individual_ranks"]),
            raw_individual_ranks=deep_freeze_value(d["raw_individual_ranks"]),
            original_scores=deep_freeze_value(d["original_scores"]),
            special_states=deep_freeze_value(d["special_states"]),
            in_top_3=has_signal and (pos < 3), in_top_5=has_signal and (pos < 5), in_top_10=has_signal and (pos < 10),
        )
        for pos, (d, rk) in enumerate(zip(raw_rows, agg_ranks))
    )

    calc_warnings = list(prepared.warnings)
    if unavailable_methods:
        calc_warnings.append(
            "Método(s) solicitado(s) indisponível(is) neste recorte e omitido(s) sem posto artificial: "
            + ", ".join(u["method"] for u in unavailable_methods) + "."
        )
    if non_discriminative:
        calc_warnings.append(
            "Método(s) com contribuição neutra por ausência de discriminação (LASSO=0 ou empates totais): "
            + ", ".join(n["method"] for n in non_discriminative) + "."
        )
    if include_vif:
        calc_warnings.append(
            "VIF opcional ativo na consolidação: o ranking híbrido passa a combinar relevância para o alvo com menor multicolinearidade linear (VIF não mede importância para Y)."
        )
    if len(common_universe) < 10:
        calc_warnings.append(
            f"O universo comum U contém {len(common_universe)} atributo(s) (< 10); Top 10 exibe apenas os disponíveis sem preenchimento artificial."
        )
    if not has_signal:
        calc_warnings.append("Ausência de consenso: nenhum método participante discriminou atributos neste recorte.")
    for r in usable_results:
        calc_warnings.extend(r.warnings)

    status = "no_consensus" if not has_signal else ("partial" if (unavailable_methods or non_comparable or non_discriminative) else "ok")
    vif_ev_audit = dict(method_results["vif"].interpretation_evidence) if ("vif" in method_results and method_results["vif"].applicable) else {}
    evidence = {
        "method_labels": {r.method: P3_METHOD_LABELS.get(r.method, r.method) for r in usable_results},
        "n_discriminative_methods": disc_count,
        "n_non_discriminative_methods": len(non_discriminative),
        "n_common_universe": len(common_universe),
        "n_non_comparable": len(non_comparable),
        "vif_pre_treatment_audit": vif_ev_audit.get("pre_treatment") if vif_ev_audit else None,
        "scope_notice": prepared.scope_notice,
    }

    return HybridRankingResult(
        status=status, applicable=True, has_discriminative_signal=has_signal,
        requested_methods=tuple(req), participating_methods=tuple(r.method for r in usable_results),
        unavailable_methods=tuple(deep_freeze_value(r) for r in unavailable_methods),
        non_discriminative_methods=tuple(deep_freeze_value(r) for r in non_discriminative),
        weights=deep_freeze_value(resolved_weights), include_vif=bool(include_vif), vif_stage=vif_stage,
        common_universe=tuple(common_universe),
        non_comparable_attributes=tuple(deep_freeze_value(r) for r in non_comparable),
        excluded_attributes=tuple(deep_freeze_value(v) for v in all_excl.values()),
        full_ranking=ranking_entries, agreement=deep_freeze_value(agreement),
        requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
        effective_config=deep_freeze_value({**prepared.effective_config.to_dict(), "selected_methods": [r.method for r in usable_results], "include_vif": include_vif, "vif_stage": vif_stage}),
        criteria_table=_hybrid_criteria_table(include_vif, vif_stage, resolved_weights),
        warnings=tuple(dict.fromkeys(calc_warnings)), limitations=HYBRID_LIMITATIONS,
        interpretation_evidence=deep_freeze_value(evidence), unavailability_reason=None,
    )
