"""
vif.py
======
Módulo independente de diagnóstico de Multicolinearidade via VIF
(Variance Inflation Factor): VIF_j = 1 / (1 - R_j^2), com regressões auxiliares
com intercepto via SVD/mínimos quadrados (`np.linalg.lstsq`).

Produz diagnóstico pré-tratamento (preservando VIF = ∞ em identidades/singularidades)
e pós-tratamento (subconjunto estruturalmente válido), com serialização JSON
estritamente válida (nulo + flag `vif_is_infinite=True`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._method_common import (
    build_unavailable_method_result,
    compute_average_ranks,
    extract_training_slice,
    feature_display_meta,
)
from .config import (
    EXACT_R2_TOLERANCE,
    P3_METHOD_LABELS,
    VIF_MODERATE_THRESHOLD,
    VIF_SEVERE_THRESHOLD,
)
from .contracts import (
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    deep_freeze_value,
)
from .eligibility import resolve_eligibility_plan
from .leakage import KNOWN_LINEAR_IDENTITIES
from .validation import assess_structural_viability

VIF_LIMITATIONS: tuple[str, ...] = (
    "VIF mede exclusivamente dependência linear entre preditores X e NÃO mede relevância ou importância preditiva para o alvo Y.",
    "Os limiares VIF > 5 e VIF > 10 são referências heurísticas diagnósticas, NÃO critérios universais de exclusão automática.",
    "Valores elevados dependem do subconjunto exato de variáveis incluídas; R² próximo de 1 com tolerância > 1e-8 indica colinearidade severa, não identidade matemática exata.",
    "Com n <= p, regressões auxiliares possuem 0 graus de liberdade e retornam R² = 1 espúrio; o módulo reporta indisponibilidade nessas condições.",
)


def _vif_criteria_table() -> tuple[MethodCriteriaEntry, ...]:
    """Tabela de critérios matemáticos internos do VIF."""
    return (
        MethodCriteriaEntry(
            criterion="Fórmula e estimação auxiliar",
            rule="R_j² = 1 − RSS_j/TSS_j; Tolerância = 1 − R_j² = RSS_j/TSS_j; VIF_j = 1 / Tolerância_j",
            detail="Regressão auxiliar X_j ~ [1, X_-j] via SVD/lstsq sobre preditores padronizados no recorte de treino.",
        ),
        MethodCriteriaEntry(
            criterion="Ordenação dupla (menor redundância vs. diagnóstico)",
            rule="Principal: VIF crescente (Rank 1 = menor colinearidade); Diagnóstico: VIF decrescente (∞ primeiro)",
            detail="VIF = ∞ recebe valor nulo em JSON com `vif_is_infinite=True` e posição final na ordem crescente.",
        ),
        MethodCriteriaEntry(
            criterion="Distinção de estados de colinearidade e infinito",
            rule="Matematicamente ∞ (identidade exata ou queda de posto SVD) vs. Tratado numericamente como ∞ (corte 1 − R² <= 1e-8 sem queda de posto) vs. Finito elevado (>10)",
            detail="Evita classificar infinitude matemática apenas pela tolerância numérica; R² ≈ 1 acima de 1 − 1e-8 permanece VIF finito elevado.",
        ),
        MethodCriteriaEntry(
            criterion="Pré-tratamento vs. Pós-tratamento",
            rule="Pré-poda audita todo universo elegível (preservando ∞); Pós-poda remove só constantes e identidades exatas",
            detail="Nenhum atributo é excluído automaticamente apenas por superar VIF = 5 ou VIF = 10.",
        ),
    )


def _matched_identity_participants(
    X_df: pd.DataFrame,
    const_set: set[str],
    temporal_source_map: dict[str, str],
) -> set[str]:
    """Identifica todos os atributos participantes (agregado e componentes) de identidades exatas presentes em X."""
    reverse_map = {
        temporal_source_map.get(col, col): col
        for col in X_df.columns
        if col not in const_set
    }
    participants: set[str] = set()
    for rule in KNOWN_LINEAR_IDENTITIES:
        agg_base = str(rule["aggregate"])
        comp_bases = tuple(str(c) for c in rule["components"])
        if agg_base in reverse_map and all(cb in reverse_map for cb in comp_bases):
            agg_f = reverse_map[agg_base]
            comp_f = [reverse_map[cb] for cb in comp_bases]
            if agg_base == "REB":
                diff = np.abs(X_df[agg_f].to_numpy(dtype=float) - (X_df[comp_f[0]].to_numpy(dtype=float) + X_df[comp_f[1]].to_numpy(dtype=float)))
            elif agg_base == "PTS":
                diff = np.abs(
                    X_df[agg_f].to_numpy(dtype=float)
                    - (2.0 * X_df[comp_f[0]].to_numpy(dtype=float) + X_df[comp_f[1]].to_numpy(dtype=float) + X_df[comp_f[2]].to_numpy(dtype=float))
                )
            else:
                diff = np.array([1.0])
            if np.max(diff) <= EXACT_R2_TOLERANCE:
                participants.add(agg_f)
                participants.update(comp_f)
    return participants


def compute_vif_records(
    X_df: pd.DataFrame,
    *,
    temporal_source_map: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """
    Calcula R_j^2, tolerância e VIF_j em `X_df`, diferenciando constante, identidade
    matemática exata, singularidade numérica, multicolinearidade elevada e indisponível.
    """
    src_map = temporal_source_map or {str(c): str(c) for c in X_df.columns}
    n_rows, _ = X_df.shape
    cols = [str(c) for c in X_df.columns]

    const_cols: set[str] = set()
    nonfinite_cols: set[str] = set()
    stds: dict[str, float] = {}
    means: dict[str, float] = {}
    for c in cols:
        arr = X_df[c].to_numpy(dtype=float)
        if not np.all(np.isfinite(arr)):
            nonfinite_cols.add(c)
            continue
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=0))
        if sd <= 1e-12:
            const_cols.add(c)
        else:
            means[c] = mu
            stds[c] = sd

    valid_cols = [c for c in cols if c not in const_cols and c not in nonfinite_cols]
    p_valid = len(valid_cols)

    if p_valid == 0:
        records = [
            {
                "feature": c,
                "r2_aux": None,
                "tolerance": None,
                "vif": None,
                "vif_is_infinite": False,
                "vif_display": "Indisponível",
                "status": "nao_finito" if c in nonfinite_cols else "constante",
                "justification": "Valores não finitos." if c in nonfinite_cols else "Variância nula no treino (constante).",
            }
            for c in cols
        ]
        return records, False, "Nenhum atributo não constante disponível para cálculo de VIF."

    # Sem graus de liberdade auxiliares suficientes quando n <= p_valid
    if n_rows <= p_valid:
        records = [
            {
                "feature": c,
                "r2_aux": None,
                "tolerance": None,
                "vif": None,
                "vif_is_infinite": False,
                "vif_display": "Indisponível",
                "status": "constante" if c in const_cols else ("nao_finito" if c in nonfinite_cols else "indisponivel"),
                "justification": (
                    "Variância nula no treino."
                    if c in const_cols
                    else f"Amostra insuficiente (n={n_rows} <= p={p_valid}): regressão auxiliar teria 0 gl."
                ),
            }
            for c in cols
        ]
        return records, False, f"Amostra insuficiente (n={n_rows} <= p={p_valid}) para regressões auxiliares de VIF."

    identity_participants = _matched_identity_participants(X_df[valid_cols], set(), src_map)

    if p_valid == 1:
        records: list[dict[str, Any]] = []
        for c in cols:
            if c in const_cols or c in nonfinite_cols:
                records.append({
                    "feature": c, "r2_aux": None, "tolerance": None, "vif": None,
                    "vif_is_infinite": False, "vif_display": "Indisponível",
                    "status": "constante" if c in const_cols else "nao_finito",
                    "justification": "Variância nula ou não finita no treino.",
                })
            else:
                records.append({
                    "feature": c, "r2_aux": 0.0, "tolerance": 1.0, "vif": 1.0,
                    "vif_is_infinite": False, "vif_display": "1.0000",
                    "status": "baixo", "justification": "Preditor único no recorte (sem colinearidade linear com demais X).",
                })
        return records, True, None

    Z = np.column_stack([(X_df[c].to_numpy(dtype=float) - means[c]) / stds[c] for c in valid_cols])
    ones_col = np.ones((n_rows, 1), dtype=float)
    rank_all = int(np.linalg.matrix_rank(np.hstack([ones_col, Z])))
    z_results: dict[str, dict[str, Any]] = {}

    for j, c in enumerate(valid_cols):
        y_j = Z[:, j]
        X_minus_j = np.delete(Z, j, axis=1)
        design_j = np.hstack([ones_col, X_minus_j])
        coef_j, _, _, _ = np.linalg.lstsq(design_j, y_j, rcond=None)
        resid_j = y_j - (design_j @ coef_j)
        rss_j = float(resid_j @ resid_j)
        tss_j = float(y_j @ y_j)
        r2_j = max(0.0, min(1.0, 1.0 - (rss_j / tss_j))) if tss_j > 0 else 1.0
        tol_j = max(0.0, 1.0 - r2_j)

        if tol_j <= EXACT_R2_TOLERANCE:
            is_known_id = c in identity_participants
            rank_minus_j = int(np.linalg.matrix_rank(design_j))
            exact_rank_drop = bool(rank_all == rank_minus_j)
            is_math_exact = bool(is_known_id or (exact_rank_drop and tol_j <= 1e-12))
            inf_nature = "matematicamente_infinito" if is_math_exact else "tratado_numericamente_como_infinito"
            status = "identidade_matematica_exata" if is_known_id else "singularidade_numerica"
            if is_known_id:
                just = "VIF matematicamente infinito: identidade matemática exata comprovada entre preditores (1 − R² <= 1e-8)."
            elif is_math_exact:
                just = "VIF matematicamente infinito: dependência linear exata comprovada por queda de posto SVD (rank([1, X]) == rank([1, X_-j]))."
            elif tol_j <= 1e-12:
                just = "Tratado numericamente como VIF = ∞: tolerância extrema (1 − R² <= 1e-12), porém posto SVD completo sem identidade exata comprovada."
            else:
                just = "Tratado numericamente como VIF = ∞: colinearidade extrema no corte numérico (1e-12 < 1 − R² <= 1e-8)."
            z_results[c] = {
                "feature": c, "r2_aux": float(r2_j), "tolerance": float(tol_j),
                "vif": None, "vif_is_infinite": True, "vif_infinity_nature": inf_nature,
                "vif_display": "∞", "status": status, "justification": just,
            }
        else:
            vif_j = float(1.0 / tol_j)
            if vif_j > VIF_SEVERE_THRESHOLD:
                status = "multicolinearidade_elevada"
                extra_near1 = " (R² próximo de 1, porém 1 − R² > 1e-8: não é identidade exata)" if r2_j >= 0.99 else ""
                just = f"Multicolinearidade severa segundo referência heurística (> 10){extra_near1}; mantida sem corte cego."
            elif vif_j > VIF_MODERATE_THRESHOLD:
                status = "multicolinearidade_moderada"
                just = "Multicolinearidade moderada segundo referência heurística (5 < VIF <= 10)."
            else:
                status = "baixo"
                just = "Baixa multicolinearidade linear (VIF <= 5)."
            z_results[c] = {
                "feature": c, "r2_aux": float(r2_j), "tolerance": float(tol_j),
                "vif": vif_j, "vif_is_infinite": False, "vif_infinity_nature": None,
                "vif_display": f"{vif_j:.4f}", "status": status, "justification": just,
            }

    all_records: list[dict[str, Any]] = []
    for c in cols:
        if c in z_results:
            all_records.append(z_results[c])
        else:
            all_records.append({
                "feature": c, "r2_aux": None, "tolerance": None, "vif": None,
                "vif_is_infinite": False, "vif_infinity_nature": None, "vif_display": "Indisponível",
                "status": "constante" if c in const_cols else "nao_finito",
                "justification": "Variância nula no recorte de treino (constante; excluída da regressão auxiliar).",
            })
    return all_records, True, None


def run_vif_selection(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
) -> MethodResult:
    """Executa diagnóstico VIF pré-tratamento e pós-tratamento no recorte de treino."""
    method = "vif"
    method_label = P3_METHOD_LABELS[method]
    criteria_table = _vif_criteria_table()

    try:
        sl = extract_training_slice(prepared, data_split=data_split, fold=fold)
    except ValueError as exc:
        if str(data_split).strip().lower() == "test":
            raise
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared,
            scope_label=f"fold_{fold}" if data_split == "fold" and fold is not None else str(data_split),
            effective_extra={"data_split": data_split, "fold": fold},
            excluded_attributes=[dict(r) for r in prepared.excluded_features],
            criteria_table=criteria_table, warnings=[], limitations=VIF_LIMITATIONS, reason=str(exc),
        )

    elig = resolve_eligibility_plan(prepared.effective_config)
    src_map = elig.temporal_source_map
    viab = sl.viability or assess_structural_viability(
        sl.X, scope_label=sl.scope_label,
        min_ols_df_res=prepared.effective_config.min_ols_df_res,
        temporal_source_map=src_map,
    )

    n_obs = int(len(sl.X))
    pre_records, pre_ok, pre_err = compute_vif_records(sl.X, temporal_source_map=src_map)

    exclusions = list(sl.base_exclusions)
    const_set = set(viab.constant_features)
    post_cols = list(viab.post_pruning_features)
    post_set = set(post_cols)
    for col in sl.X.columns:
        if col not in post_set:
            if col in const_set:
                msg = "Variância nula no recorte de treino; excluída antes do VIF pós-tratamento."
                cat = "variancia_nula_treino"
            else:
                msg = "Agregado linear exato (`REB`/`PTS`) removido apenas na camada pós-tratamento mantendo componentes."
                cat = "identidade_linear_exata"
            exclusions.append({"feature": str(col), "stage": "excluido_no_pos_tratamento", "reason": msg, "category": cat})

    if not post_cols:
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={"data_split": data_split, "fold": fold, "n_obs": n_obs},
            excluded_attributes=exclusions, criteria_table=criteria_table, warnings=[],
            limitations=VIF_LIMITATIONS, reason="Nenhum atributo não constante disponível após poda estrutural.",
            evidence={"pre_treatment": pre_records, "pre_treatment_applicable": pre_ok},
        )

    post_records, post_ok, post_err = compute_vif_records(sl.X[post_cols], temporal_source_map=src_map)
    if not post_ok:
        return build_unavailable_method_result(
            method=method, method_label=method_label, prepared=prepared, scope_label=sl.scope_label,
            effective_extra={"data_split": data_split, "fold": fold, "n_obs": n_obs},
            excluded_attributes=exclusions, criteria_table=criteria_table,
            warnings=[w for w in (pre_err, post_err) if w], limitations=VIF_LIMITATIONS,
            reason=str(post_err),
            evidence={"pre_treatment": pre_records, "pre_treatment_applicable": pre_ok, "post_treatment": post_records},
        )

    # Ordenação crescente (Rank 1 = menor multicolinearidade linear; ∞ na cauda se persistir singularidade)
    finite_rows = [r for r in post_records if not r["vif_is_infinite"] and r["vif"] is not None]
    inf_rows = [r for r in post_records if r["vif_is_infinite"]]

    finite_rows.sort(key=lambda r: (float(r["vif"]), r["feature"]))
    inf_rows.sort(key=lambda r: r["feature"])

    ordered_post = finite_rows + inf_rows
    sort_keys = [float(r["vif"]) if r["vif"] is not None else float("inf") for r in ordered_post]
    ranks = compute_average_ranks(sort_keys, descending=False)

    tf_name = prepared.effective_config.temporal_transform
    ranking_entries: list[MethodRankingEntry] = []
    original_scores: dict[str, float | None] = {}

    for pos, (rec, rk) in enumerate(zip(ordered_post, ranks)):
        feat = rec["feature"]
        is_inf = bool(rec["vif_is_infinite"])
        vif_val = None if is_inf else float(rec["vif"])
        original_scores[feat] = vif_val
        is_high = is_inf or (vif_val is not None and vif_val > VIF_MODERATE_THRESHOLD)
        sel_status = "flagged_redundant" if is_high else "not_selected"
        label, unit = feature_display_meta(feat, sl.funnel_by_name, tf_name)

        ranking_entries.append(
            MethodRankingEntry(
                rank=rk, feature=feat, label=label, unit=unit,
                score=vif_val, signed_value=vif_val, abs_value=vif_val,
                p_raw=None, p_adj=None, p_adj_secondary=None,
                selection_status=sel_status,
                in_top_3=pos < 3, in_top_5=pos < 5, in_top_10=pos < 10,
                direction_class=rec["status"], n_obs=n_obs,
                extra=deep_freeze_value(
                    {
                        "vif": vif_val,
                        "vif_is_infinite": is_inf,
                        "vif_infinity_nature": rec.get("vif_infinity_nature"),
                        "vif_display": rec["vif_display"],
                        "r2_aux": rec["r2_aux"],
                        "tolerance": rec["tolerance"],
                        "vif_status": rec["status"],
                        "justification": rec["justification"],
                        "redundancy_note": sl.redundancy_notes.get(feat),
                    }
                ),
            )
        )

    diagnostic_desc = sorted(
        post_records,
        key=lambda r: (0 if r["vif_is_infinite"] else 1, -(float(r["vif"]) if r["vif"] is not None else -1.0), r["feature"]),
    )
    pre_inf_features = [r["feature"] for r in pre_records if r["vif_is_infinite"]]
    dropped_in_split = [c for c in sl.X.columns if c not in post_set]
    status = "partial" if (dropped_in_split or inf_rows) else "ok"

    calc_warnings: list[str] = []
    if pre_inf_features:
        calc_warnings.append(
            f"Pré-tratamento identificou VIF = ∞ (dependência exata) em: {', '.join(pre_inf_features)}."
        )
    if inf_rows:
        calc_warnings.append(
            f"Pós-tratamento manteve VIF = ∞ em: {', '.join(r['feature'] for r in inf_rows)}."
        )
    severe_post = [r["feature"] for r in finite_rows if float(r["vif"]) > VIF_SEVERE_THRESHOLD]
    if severe_post:
        calc_warnings.append(
            f"Multicolinearidade severa (VIF > 10) após poda mínima em: {', '.join(severe_post)} (sinalizado sem remoção automática)."
        )

    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update({
        "method": method, "data_split": data_split, "fold": fold, "n_obs": n_obs,
        "moderate_threshold": VIF_MODERATE_THRESHOLD, "severe_threshold": VIF_SEVERE_THRESHOLD,
        "pruned_in_post": dropped_in_split, "infinite_vif_json_policy": "null_with_vif_is_infinite_flag",
    })

    evidence = {
        "n_obs": n_obs,
        "pre_treatment": pre_records,
        "pre_treatment_applicable": pre_ok,
        "pre_treatment_infinite_features": pre_inf_features,
        "post_treatment": post_records,
        "diagnostic_order_descending": diagnostic_desc,
        "n_vif_gt_5": sum(1 for r in finite_rows if float(r["vif"]) > VIF_MODERATE_THRESHOLD),
        "n_vif_gt_10": len(severe_post),
        "n_vif_infinite_post": len(inf_rows),
        "n_vif_infinite_pre": len(pre_inf_features),
        "n_vif_math_infinite_pre": sum(1 for r in pre_records if r.get("vif_infinity_nature") == "matematicamente_infinito"),
        "n_vif_num_infinite_pre": sum(1 for r in pre_records if r.get("vif_infinity_nature") == "tratado_numericamente_como_infinito"),
        "n_vif_math_infinite_post": sum(1 for r in inf_rows if r.get("vif_infinity_nature") == "matematicamente_infinito"),
        "n_vif_num_infinite_post": sum(1 for r in inf_rows if r.get("vif_infinity_nature") == "tratado_numericamente_como_infinito"),
        "scope_notice": prepared.scope_notice,
    }

    return MethodResult(
        method=method, method_label=method_label, status=status, applicable=True,
        requested_config=deep_freeze_value(prepared.requested_config.to_dict()),
        effective_config=deep_freeze_value(eff_cfg), data_scope_label=sl.scope_label,
        evaluated_universe=tuple(r.feature for r in ranking_entries),
        excluded_attributes=tuple(deep_freeze_value(r) for r in exclusions),
        full_ranking=tuple(ranking_entries), original_scores=deep_freeze_value(original_scores),
        criteria_table=criteria_table, warnings=tuple(dict.fromkeys([*sl.base_warnings, *calc_warnings])),
        limitations=VIF_LIMITATIONS, interpretation_evidence=deep_freeze_value(evidence),
        unavailability_reason=None,
    )
