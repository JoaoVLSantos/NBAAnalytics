"""
_agreement.py
=============
Cálculo de concordância entre métodos sobre o universo comum U:
- Correlação de Spearman entre rankings.
- Kendall tau-b entre rankings.
- Índice de Jaccard entre conjuntos Top 3, Top 5 e Top 10.
- Matriz de concordância, frequência no Top K, dispersão de postos e auditoria
  explícita de empates nas fronteiras de corte (sem rotular correlação indefinida como 0).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats


def _ordered_topk_with_boundary_check(
    common_features: Sequence[str],
    ranks_map: Mapping[str, float],
    tie_scores_order: Mapping[str, int] | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """
    Ordena atributos pelo posto no universo comum (desempate determinístico alfabético)
    e identifica se há empates exatos cruzando as fronteiras Top 3, Top 5 e Top 10.
    """
    ordered = sorted(
        common_features,
        key=lambda f: (float(ranks_map[f]), (tie_scores_order or {}).get(f, 0), f),
    )
    boundary_notes: dict[str, dict[str, Any]] = {}
    n_u = len(ordered)
    for k in (3, 5, 10):
        if n_u <= k:
            boundary_notes[f"top_{k}"] = {"has_boundary_tie": False, "tied_features": []}
            continue
        cutoff_rank = float(ranks_map[ordered[k - 1]])
        next_rank = float(ranks_map[ordered[k]])
        if abs(cutoff_rank - next_rank) <= 1e-12:
            tied = [f for f in ordered if abs(float(ranks_map[f]) - cutoff_rank) <= 1e-12]
            boundary_notes[f"top_{k}"] = {
                "has_boundary_tie": True,
                "tied_rank": cutoff_rank,
                "tied_features": tied,
                "rule": "Ordem secundária determinística adotada para exibição visual; empates cruzam o ponto de corte.",
            }
        else:
            boundary_notes[f"top_{k}"] = {"has_boundary_tie": False, "tied_features": []}
    return ordered, boundary_notes


def compute_jaccard(set_a: set[str], set_b: set[str]) -> float | None:
    """Índice de Jaccard |A ∩ B| / |A ∪ B| (None se ambos os conjuntos forem vazios)."""
    union = set_a | set_b
    if not union:
        return None
    return float(len(set_a & set_b) / len(union))


def safe_rank_correlation(vec_a: np.ndarray, vec_b: np.ndarray) -> tuple[float | None, float | None, str]:
    """
    Calcula Spearman rho e Kendall tau-b entre dois vetores de postos no mesmo universo comum.
    Se qualquer vetor for constante (empate integral, ex.: LASSO todo zerado ou RF degenerada),
    retorna None com estado explícito 'indefinida_por_ranking_constante' (jamais 0.0 falso).
    """
    if vec_a.size < 2 or vec_b.size < 2:
        return None, None, "indefinida_por_amostra_menor_que_2"
    if len(np.unique(np.round(vec_a, 12))) < 2 or len(np.unique(np.round(vec_b, 12))) < 2:
        return None, None, "indefinida_por_ranking_constante"

    rho_res = stats.spearmanr(vec_a, vec_b)
    tau_res = stats.kendalltau(vec_a, vec_b, variant="b")
    rho = None if not np.isfinite(float(rho_res.statistic)) else float(rho_res.statistic)
    tau = None if not np.isfinite(float(tau_res.statistic)) else float(tau_res.statistic)
    if rho is None or tau is None:
        return rho, tau, "indefinida_numericamente"
    return rho, tau, "ok"


def compute_method_agreement(
    common_universe: Sequence[str],
    participating_methods: Sequence[str],
    recalculated_ranks: Mapping[str, Mapping[str, float]],
    effective_top_k_sets: Mapping[str, dict[int, set[str]]] | None = None,
) -> dict[str, Any]:
    """
    Calcula matrizes de concordância (Spearman, Kendall tau-b, Jaccard Top 3/5/10),
    frequências Top K por atributo e dispersão dos postos sobre `common_universe`.
    """
    n_u = len(common_universe)
    methods = list(participating_methods)
    n_m = len(methods)

    top_sets: dict[str, dict[int, set[str]]] = {}
    boundary_tie_warnings: dict[str, Any] = {}
    for m in methods:
        ordered, b_notes = _ordered_topk_with_boundary_check(common_universe, recalculated_ranks[m])
        any_tie = {k_lbl: info for k_lbl, info in b_notes.items() if info["has_boundary_tie"]}
        if any_tie:
            boundary_tie_warnings[m] = any_tie
        if effective_top_k_sets is not None and m in effective_top_k_sets:
            top_sets[m] = effective_top_k_sets[m]
        else:
            top_sets[m] = {k: set(ordered[: min(k, n_u)]) for k in (3, 5, 10)}

    spearman_mat: list[list[float | None]] = [[None for _ in range(n_m)] for _ in range(n_m)]
    kendall_mat: list[list[float | None]] = [[None for _ in range(n_m)] for _ in range(n_m)]
    jaccard_mats: dict[int, list[list[float | None]]] = {
        k: [[None for _ in range(n_m)] for _ in range(n_m)] for k in (3, 5, 10)
    }
    undefined_pairs: list[dict[str, Any]] = []

    vecs = {
        m: np.asarray([float(recalculated_ranks[m][f]) for f in common_universe], dtype=float)
        for m in methods
    }

    for i, mi in enumerate(methods):
        for j, mj in enumerate(methods):
            if i == j:
                is_const = len(np.unique(np.round(vecs[mi], 12))) < 2 if n_u >= 2 else True
                spearman_mat[i][j] = None if is_const else 1.0
                kendall_mat[i][j] = None if is_const else 1.0
                for k in (3, 5, 10):
                    jaccard_mats[k][i][j] = 1.0 if top_sets[mi][k] else None
                continue

            rho, tau, st = safe_rank_correlation(vecs[mi], vecs[mj])
            spearman_mat[i][j] = rho
            kendall_mat[i][j] = tau
            if i < j and st != "ok":
                undefined_pairs.append({"method_a": mi, "method_b": mj, "reason": st, "n_comparable": n_u})
            for k in (3, 5, 10):
                jaccard_mats[k][i][j] = compute_jaccard(top_sets[mi][k], top_sets[mj][k])

    # Frequência de presença no Top K e dispersão por atributo
    presence_freq: dict[str, dict[str, Any]] = {}
    dispersion_by_feature: dict[str, float] = {}
    for feat in common_universe:
        rk_list = [float(recalculated_ranks[m][feat]) for m in methods] if methods else []
        dispersion_by_feature[feat] = float(np.std(rk_list, ddof=0)) if len(rk_list) >= 2 else 0.0
        c3 = sum(1 for m in methods if feat in top_sets[m][3])
        c5 = sum(1 for m in methods if feat in top_sets[m][5])
        c10 = sum(1 for m in methods if feat in top_sets[m][10])
        presence_freq[feat] = {
            "top_3_count": c3,
            "top_5_count": c5,
            "top_10_count": c10,
            "top_3_rate": (c3 / n_m) if n_m else 0.0,
            "top_5_rate": (c5 / n_m) if n_m else 0.0,
            "top_10_rate": (c10 / n_m) if n_m else 0.0,
            "rank_std": dispersion_by_feature[feat],
        }

    # Médias globais entre pares válidos (excluindo pares com correlação indefinida)
    off_diag_rho = [spearman_mat[i][j] for i in range(n_m) for j in range(i + 1, n_m) if spearman_mat[i][j] is not None]
    off_diag_tau = [kendall_mat[i][j] for i in range(n_m) for j in range(i + 1, n_m) if kendall_mat[i][j] is not None]
    off_diag_j5 = [jaccard_mats[5][i][j] for i in range(n_m) for j in range(i + 1, n_m) if jaccard_mats[5][i][j] is not None]

    return {
        "n_comparable_attributes": n_u,
        "methods": methods,
        "spearman_matrix": {"columns": methods, "values": spearman_mat},
        "kendall_tau_b_matrix": {"columns": methods, "values": kendall_mat},
        "jaccard_matrices": {f"top_{k}": {"columns": methods, "values": jaccard_mats[k]} for k in (3, 5, 10)},
        "summary": {
            "mean_spearman": float(np.mean(off_diag_rho)) if off_diag_rho else None,
            "mean_kendall_tau_b": float(np.mean(off_diag_tau)) if off_diag_tau else None,
            "mean_jaccard_top_5": float(np.mean(off_diag_j5)) if off_diag_j5 else None,
            "n_valid_corr_pairs": len(off_diag_rho),
            "n_undefined_corr_pairs": len(undefined_pairs),
        },
        "undefined_constant_pairs": undefined_pairs,
        "boundary_tie_warnings": boundary_tie_warnings,
        "top_k_presence_freq": presence_freq,
        "rank_dispersion_by_feature": dispersion_by_feature,
        "interpretation_disclaimer": (
            "Concordância elevada entre métodos mede consistência estatística intra-recorte, "
            "NÃO comprova capacidade preditiva fora da amostra nem relação causal."
        ),
    }
