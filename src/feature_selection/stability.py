"""
stability.py
============
Estabilidade temporal dos 7 métodos e do Ranking Híbrido nos 3 treinamentos
expansivos de desenvolvimento (`data_split='fold'`), calculando frequência de seleção
efetiva (distinta de presença no Top K), Jaccard entre folds, correlação de
Spearman entre rankings, variabilidade de postos e mudanças de elegibilidade.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ._agreement import compute_jaccard, safe_rank_correlation
from .contracts import MethodResult, PreparedFeatureSelectionData, deep_freeze_value
from .contracts_hybrid import TemporalStabilityReport
from .hybrid_ranking import DEFAULT_HYBRID_METHODS, VALID_HYBRID_METHODS, compute_hybrid_ranking
from .lasso import run_lasso_selection
from .mutual_information import run_mutual_information_selection
from .pearson import run_pearson_selection
from .random_forest import run_random_forest_selection
from .significance import run_significance_selection
from .spearman import run_spearman_selection
from .vif import run_vif_selection

STABILITY_LIMITATIONS: tuple[str, ...] = (
    "Os 3 folds expansivos compartilham grande parte dos jogos iniciais (amostras sobrepostas F1 ⊂ F2 ⊂ F3), portanto NÃO constituem repetições estatisticamente independentes.",
    "Com apenas 3 folds expansivos e incrementos de 9 jogos por bloco, frequências de presença assumem valores discretos ({0, 1/3, 2/3, 1}).",
    "Instabilidade elevada entre folds reflete amostragem reduzida (n ≈ 28–52 no treino) e sinal preditivo moderado no basquete, não falha numérica isolada.",
)


def _run_method_in_fold(prepared: PreparedFeatureSelectionData, method: str, fold_id: int) -> MethodResult:
    """Executa um método estritamente dentro do conjunto de treinamento do fold indicado."""
    if method == "pearson":
        return run_pearson_selection(prepared, data_split="fold", fold=fold_id)
    if method == "spearman":
        return run_spearman_selection(prepared, data_split="fold", fold=fold_id)
    if method == "significance":
        return run_significance_selection(prepared, data_split="fold", fold=fold_id)
    if method == "vif":
        return run_vif_selection(prepared, data_split="fold", fold=fold_id)
    if method == "mutual_information":
        return run_mutual_information_selection(prepared, data_split="fold", fold=fold_id)
    if method == "random_forest":
        return run_random_forest_selection(prepared, data_split="fold", fold=fold_id, compute_permutation=False)
    if method == "lasso":
        return run_lasso_selection(prepared, data_split="fold", fold=fold_id)
    raise ValueError(f"Método desconhecido para estabilidade: '{method}'.")


def _summarize_fold_sequence(
    fold_ids: Sequence[int],
    fold_ranks: Mapping[int, dict[str, float]],
    fold_selected_sets: Mapping[int, set[str]],
    fold_topk_sets: Mapping[int, dict[int, set[str]]],
) -> dict[str, Any]:
    """Agrega frequências, média/desvio de postos, Jaccard e Spearman entre pares de folds."""
    k_folds = len(fold_ids)
    all_feats = sorted({f for rk_map in fold_ranks.values() for f in rk_map.keys()})

    feature_stats: dict[str, dict[str, Any]] = {}
    for feat in all_feats:
        rks = [float(fold_ranks[fid][feat]) for fid in fold_ids if feat in fold_ranks[fid]]
        sel_cnt = sum(1 for fid in fold_ids if feat in fold_selected_sets.get(fid, set()))
        t3_cnt = sum(1 for fid in fold_ids if feat in fold_topk_sets.get(fid, {}).get(3, set()))
        t5_cnt = sum(1 for fid in fold_ids if feat in fold_topk_sets.get(fid, {}).get(5, set()))
        t10_cnt = sum(1 for fid in fold_ids if feat in fold_topk_sets.get(fid, {}).get(10, set()))
        feature_stats[feat] = {
            "n_folds_evaluated": len(rks),
            "effective_selection_count": sel_cnt,
            "effective_selection_rate": (sel_cnt / k_folds) if k_folds else 0.0,
            "top_3_count": t3_cnt,
            "top_3_rate": (t3_cnt / k_folds) if k_folds else 0.0,
            "top_5_count": t5_cnt,
            "top_5_rate": (t5_cnt / k_folds) if k_folds else 0.0,
            "top_10_count": t10_cnt,
            "top_10_rate": (t10_cnt / k_folds) if k_folds else 0.0,
            "mean_rank": float(np.mean(rks)) if rks else None,
            "rank_std": float(np.std(rks, ddof=0)) if rks else None,
            "rank_min": float(np.min(rks)) if rks else None,
            "rank_max": float(np.max(rks)) if rks else None,
            "ranks_by_fold": {str(fid): (fold_ranks[fid].get(feat)) for fid in fold_ids},
        }

    pairwise_details: list[dict[str, Any]] = []
    jac_sel_vals: list[float] = []
    jac_k_vals: dict[int, list[float]] = {3: [], 5: [], 10: []}
    rho_vals: list[float] = []

    for i in range(k_folds):
        for j in range(i + 1, k_folds):
            fa, fb = fold_ids[i], fold_ids[j]
            common_ab = [f for f in fold_ranks[fa] if f in fold_ranks[fb]]
            if len(common_ab) >= 2:
                va = np.asarray([fold_ranks[fa][f] for f in common_ab], dtype=float)
                vb = np.asarray([fold_ranks[fb][f] for f in common_ab], dtype=float)
                rho, tau, st = safe_rank_correlation(va, vb)
            else:
                rho, tau, st = None, None, "amostra_comum_insuficiente"

            if rho is not None:
                rho_vals.append(rho)
            j_sel = compute_jaccard(fold_selected_sets.get(fa, set()), fold_selected_sets.get(fb, set()))
            if j_sel is not None:
                jac_sel_vals.append(j_sel)
            j_top = {}
            for k in (3, 5, 10):
                jk = compute_jaccard(fold_topk_sets[fa][k], fold_topk_sets[fb][k])
                j_top[f"top_{k}"] = jk
                if jk is not None:
                    jac_k_vals[k].append(jk)

            pairwise_details.append({
                "fold_a": fa,
                "fold_b": fb,
                "n_common_features": len(common_ab),
                "spearman": rho,
                "kendall_tau_b": tau,
                "corr_status": st,
                "jaccard_effective_selection": j_sel,
                "jaccard_top_k": j_top,
            })

    return {
        "feature_stats": feature_stats,
        "pairwise": pairwise_details,
        "mean_spearman": float(np.mean(rho_vals)) if rho_vals else None,
        "mean_jaccard_effective_selection": float(np.mean(jac_sel_vals)) if jac_sel_vals else None,
        "mean_jaccard_top_3": float(np.mean(jac_k_vals[3])) if jac_k_vals[3] else None,
        "mean_jaccard_top_5": float(np.mean(jac_k_vals[5])) if jac_k_vals[5] else None,
        "mean_jaccard_top_10": float(np.mean(jac_k_vals[10])) if jac_k_vals[10] else None,
    }


def compute_temporal_stability(
    prepared: PreparedFeatureSelectionData,
    *,
    methods: Sequence[str] | None = None,
    include_vif: bool = False,
    weights: Mapping[str, float] | None = None,
) -> TemporalStabilityReport:
    """
    Executa os métodos selecionados isoladamente dentro de cada treino expansivo (`fold 1..k`)
    e consolida estabilidade temporal dos rankings individuais e do Ranking Híbrido.
    """
    if methods is None:
        req_methods = list(DEFAULT_HYBRID_METHODS) + (["vif"] if include_vif else [])
    else:
        req_methods = [str(m).strip().lower() for m in methods if str(m).strip()]
        for m in req_methods:
            if m not in VALID_HYBRID_METHODS:
                raise ValueError(f"Método inválido em estabilidade: '{m}'.")
        if include_vif and "vif" not in req_methods:
            req_methods.append("vif")

    folds = list(prepared.splits.folds)
    if len(folds) < 2:
        return TemporalStabilityReport(
            status="unavailable",
            applicable=False,
            data_scope_label="development_folds",
            n_folds=len(folds),
            methods_analyzed=tuple(req_methods),
            fold_ids=tuple(fs.fold for fs in folds),
            overlap_disclaimer=STABILITY_LIMITATIONS[0],
            per_method=deep_freeze_value({}),
            hybrid_stability=deep_freeze_value({}),
            eligibility_changes=(),
            warnings=tuple(prepared.warnings),
            limitations=STABILITY_LIMITATIONS,
            unavailability_reason="São necessários ao menos 2 folds expansivos para avaliar estabilidade temporal.",
        )

    fold_ids = [fs.fold for fs in folds]
    results_by_fold: dict[int, dict[str, MethodResult]] = {fid: {} for fid in fold_ids}
    for fs in folds:
        for m in req_methods:
            results_by_fold[fs.fold][m] = _run_method_in_fold(prepared, m, fs.fold)

    per_method_summary: dict[str, Any] = {}
    eligibility_changes: list[dict[str, Any]] = []
    warnings_out = list(prepared.warnings)

    for m in req_methods:
        valid_fold_ids = [fid for fid in fold_ids if results_by_fold[fid][m].applicable]
        universes = {fid: set(results_by_fold[fid][m].evaluated_universe) for fid in fold_ids if results_by_fold[fid][m].applicable}
        if len(universes) >= 2:
            base_u = universes[valid_fold_ids[0]]
            diffs = [
                {
                    "fold": fid,
                    "added": sorted(universes[fid] - base_u),
                    "removed": sorted(base_u - universes[fid]),
                }
                for fid in valid_fold_ids[1:]
                if universes[fid] != base_u
            ]
            if diffs:
                eligibility_changes.append({"method": m, "changes_vs_fold_1": diffs})

        if len(valid_fold_ids) < 2:
            per_method_summary[m] = {
                "applicable": False,
                "n_valid_folds": len(valid_fold_ids),
                "unavailability_reason": f"Método '{m}' aplicável em menos de 2 folds ({len(valid_fold_ids)}/{len(fold_ids)}).",
            }
            continue

        f_ranks: dict[int, dict[str, float]] = {}
        f_sel: dict[int, set[str]] = {}
        f_top: dict[int, dict[int, set[str]]] = {}
        lasso_alphas: dict[str, float | None] = {}

        for fid in valid_fold_ids:
            res = results_by_fold[fid][m]
            f_ranks[fid] = {e.feature: float(e.rank) for e in res.full_ranking if e.rank is not None}
            f_sel[fid] = {e.feature for e in res.full_ranking if e.selection_status == "selected"}
            f_top[fid] = {k: {e.feature for e in res.top_k(k)} for k in (3, 5, 10)}
            if m == "lasso":
                lasso_alphas[f"fold_{fid}"] = res.interpretation_evidence.get("alpha_selected")

        summary_m = _summarize_fold_sequence(valid_fold_ids, f_ranks, f_sel, f_top)
        summary_m["applicable"] = True
        summary_m["n_valid_folds"] = len(valid_fold_ids)
        if m == "lasso":
            summary_m["alpha_by_fold"] = lasso_alphas
        per_method_summary[m] = summary_m

    # Estabilidade do Ranking Híbrido agregado dentro de cada fold
    hyb_by_fold = {
        fid: compute_hybrid_ranking(
            prepared,
            results_by_fold[fid],
            selected_methods=req_methods,
            include_vif=include_vif,
            weights=weights,
        )
        for fid in fold_ids
    }
    valid_hyb_fids = [fid for fid in fold_ids if hyb_by_fold[fid].applicable]
    if len(valid_hyb_fids) >= 2:
        h_ranks = {fid: {e.feature: float(e.rank) for e in hyb_by_fold[fid].full_ranking} for fid in valid_hyb_fids}
        h_sel = {
            fid: {e.feature for e in hyb_by_fold[fid].top_k(5)}
            if hyb_by_fold[fid].has_discriminative_signal
            else set()
            for fid in valid_hyb_fids
        }
        h_top = {
            fid: {
                k: ({e.feature for e in hyb_by_fold[fid].top_k(k)} if hyb_by_fold[fid].has_discriminative_signal else set())
                for k in (3, 5, 10)
            }
            for fid in valid_hyb_fids
        }
        hyb_summary = _summarize_fold_sequence(valid_hyb_fids, h_ranks, h_sel, h_top)
        hyb_summary["applicable"] = True
        hyb_summary["has_discriminative_signal_by_fold"] = {str(fid): hyb_by_fold[fid].has_discriminative_signal for fid in valid_hyb_fids}
    else:
        hyb_summary = {"applicable": False, "unavailability_reason": "Ranking híbrido indisponível em pelo menos 2 folds."}

    if eligibility_changes:
        warnings_out.append(
            "Mudanças de elegibilidade observadas entre folds (ex.: atributo constante em treino curto): "
            + ", ".join(c["method"] for c in eligibility_changes) + "."
        )

    any_ok = any(v.get("applicable") for v in per_method_summary.values())
    all_ok = all(v.get("applicable") for v in per_method_summary.values())
    status = "ok" if (all_ok and hyb_summary.get("applicable")) else ("partial" if any_ok else "unavailable")

    return TemporalStabilityReport(
        status=status,
        applicable=any_ok,
        data_scope_label="development_folds",
        n_folds=len(fold_ids),
        methods_analyzed=tuple(req_methods),
        fold_ids=tuple(fold_ids),
        overlap_disclaimer=STABILITY_LIMITATIONS[0],
        per_method=deep_freeze_value(per_method_summary),
        hybrid_stability=deep_freeze_value(hyb_summary),
        eligibility_changes=tuple(deep_freeze_value(c) for c in eligibility_changes),
        warnings=tuple(dict.fromkeys(warnings_out)),
        limitations=STABILITY_LIMITATIONS,
        unavailability_reason=None if any_ok else "Nenhum método apresentou ao menos 2 folds válidos.",
    )
