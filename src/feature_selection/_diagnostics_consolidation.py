"""
_diagnostics_consolidation.py
=============================
Consolidação final dos 12 diagnósticos obrigatórios na etapa P3-E06 (sem aumentar
`diagnostics.py` acima de 500 linhas):
- Completa #4 (Overfitting), #10 (Instabilidade das Variáveis) e #12 (Viés de Seleção).
- Amplia a auditoria de relações matemáticas contemporâneas aos demais alvos relevantes além de PTS.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .contracts import PreparedFeatureSelectionData, deep_freeze_value
from .contracts_hybrid import SelectionEvaluationReport, TemporalStabilityReport
from .diagnostics import DiagnosticItem, DiagnosticsBundle
from .leakage import get_scope_a_exclusions


def audit_contemporaneous_target_relations(
    prepared: PreparedFeatureSelectionData,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
) -> dict[str, Any]:
    """
    Amplia a auditoria de relações matemáticas contemporâneas além de PTS para todos os
    alvos quantitativos relevantes (FGM/FG3M/FTM, FGA/FG3A/FTA, OREB/DREB/REB e *_PCT).
    """
    cfg = prepared.effective_config
    target = cfg.target
    if cfg.scope != "contemporaneo":
        return {
            "scope": cfg.scope,
            "target": target,
            "applicable": False,
            "reason": "Escopo temporal: preditores provêm de partidas passadas (s < t), não há reconstrução contemporânea de Y_t.",
        }

    exclusions_a = get_scope_a_exclusions(target)
    blocked_reconstructors = sorted(c for c in exclusions_a if c not in ("TEAM_ID", "GAME_ID", "GAME_DATE", "MATCHUP", "TEAM_NAME", "TEAM_ABBREVIATION", "WL", "W", "L", "W_PCT", target))
    cols_in_x = set(X_tr.columns)
    remaining_risks: list[dict[str, Any]] = []

    if target == "PTS":
        req = ("FGA", "FG_PCT", "FG3A", "FG3_PCT", "FTA", "FT_PCT")
        if all(c in cols_in_x for c in req):
            approx = 2.0 * X_tr["FGA"] * X_tr["FG_PCT"] + X_tr["FG3A"] * X_tr["FG3_PCT"] + X_tr["FTA"] * X_tr["FT_PCT"]
            err = np.abs(y_tr.to_numpy(dtype=float) - approx.to_numpy(dtype=float))
            remaining_risks.append({
                "relation": "PTS ≈ 2·FGA·FG_PCT + FG3A·FG3_PCT + FTA·FT_PCT",
                "type": "reconstrucao_multiplicativa_quase_exata",
                "max_abs_error": float(np.max(err)),
                "mean_abs_error": float(np.mean(err)),
            })
    elif target == "FGM" and "FG3M" in cols_in_x:
        ratio = float(np.mean(X_tr["FG3M"].to_numpy(dtype=float) <= y_tr.to_numpy(dtype=float) + 1e-9))
        remaining_risks.append({
            "relation": "FGM = 2PM + FG3M (FG3M <= FGM)",
            "type": "subconjunto_aditivo_estrutural",
            "share_satisfying_bound": ratio,
        })
    elif target == "FG3M" and "FGM" in cols_in_x:
        ratio = float(np.mean(y_tr.to_numpy(dtype=float) <= X_tr["FGM"].to_numpy(dtype=float) + 1e-9))
        remaining_risks.append({
            "relation": "FG3M é componente direto de FGM = 2PM + FG3M (FG3M <= FGM)",
            "type": "agregado_parcial_remanescente",
            "share_satisfying_bound": ratio,
        })
    elif target == "FGA" and ("FG3A" in cols_in_x or "FGM" in cols_in_x):
        remaining_risks.append({
            "relation": "FGA = 2PA + FG3A e FGA >= FGM",
            "type": "cota_estrutural_arremessos",
            "present_in_x": [c for c in ("FG3A", "FGM") if c in cols_in_x],
        })
    elif target == "FG3A" and ("FGA" in cols_in_x or "FG3M" in cols_in_x):
        remaining_risks.append({
            "relation": "FG3A <= FGA e FG3A >= FG3M",
            "type": "cota_estrutural_3_pontos",
            "present_in_x": [c for c in ("FGA", "FG3M") if c in cols_in_x],
        })
    elif target == "FTA" and "FTM" in cols_in_x:
        ratio = float(np.mean(X_tr["FTM"].to_numpy(dtype=float) <= y_tr.to_numpy(dtype=float) + 1e-9))
        remaining_risks.append({
            "relation": "FTM <= FTA",
            "type": "cota_estrutural_lances_livres",
            "share_satisfying_bound": ratio,
        })
    elif target == "FTM" and "FTA" in cols_in_x:
        ratio = float(np.mean(y_tr.to_numpy(dtype=float) <= X_tr["FTA"].to_numpy(dtype=float) + 1e-9))
        remaining_risks.append({
            "relation": "FTM <= FTA",
            "type": "cota_estrutural_lances_livres",
            "share_satisfying_bound": ratio,
        })
    elif target in ("FG_PCT", "FG3_PCT", "FT_PCT"):
        pct_peers = [c for c in ("FG_PCT", "FG3_PCT", "FT_PCT") if c != target and c in cols_in_x]
        if pct_peers:
            remaining_risks.append({
                "relation": f"Sobreposição parcial entre aproveitamentos ({target} vs. {', '.join(pct_peers)})",
                "type": "acoplamento_arremessos_mesma_partida",
                "present_in_x": pct_peers,
            })
    elif target in ("REB", "OREB", "DREB"):
        miss_proxy = [c for c in ("FGA", "FGM") if c in cols_in_x]
        if miss_proxy:
            remaining_risks.append({
                "relation": "Rebotes correlacionados a volume de arremessos errados (FGA − FGM) na partida t",
                "type": "dependencia_estrutural_mesma_partida",
                "present_in_x": miss_proxy,
            })

    return {
        "scope": cfg.scope,
        "target": target,
        "applicable": True,
        "blocked_reconstructors": blocked_reconstructors,
        "remaining_contemporaneous_relations": remaining_risks,
        "scope_a_disclaimer": "Nenhuma relação em Escopo A constitui evidência de capacidade preditiva para jogos futuros.",
    }


def consolidate_twelve_diagnostics(
    prepared: PreparedFeatureSelectionData,
    base_bundle: DiagnosticsBundle,
    *,
    stability_report: TemporalStabilityReport | None = None,
    selection_eval: SelectionEvaluationReport | None = None,
    contemporaneous_audit: Mapping[str, Any] | None = None,
) -> DiagnosticsBundle:
    """
    Consolida os 12 diagnósticos integrando estabilidade temporal (#10), avaliação
    comparativa (#4), auditoria de viés (#12) e relações matemáticas estendidas (#2/#3).
    """
    updated_items: list[DiagnosticItem] = []
    extra_warnings = list(base_bundle.overall_warnings)
    if contemporaneous_audit is None:
        X_dev, y_dev, _ = prepared.get_exploratory_dev_data()
        contemporaneous_audit = audit_contemporaneous_target_relations(prepared, X_dev, y_dev)

    for item in base_bundle.items:
        if item.number == 2:
            obs = dict(item.observed_result)
            obs["contemporaneous_target_audit"] = contemporaneous_audit
            updated_items.append(replace(item, observed_result=deep_freeze_value(obs)))

        elif item.number == 4:
            obs = dict(item.observed_result)
            obs["selection_cv_evaluation"] = (
                selection_eval.comparable_summary if selection_eval is not None else None
            )
            has_eval = selection_eval is not None
            updated_items.append(
                replace(
                    item,
                    status="disponivel" if has_eval else item.status,
                    observed_result=deep_freeze_value(obs),
                    treatment=(
                        "Compara n/p, df_res, treino vs. validação por fold em RF/LASSO e Ridge comparativo "
                        "(Baseline vs. Completo vs. Top 3/5/10), mantendo teste reservado isolado de decisões."
                        if has_eval
                        else (
                            "Monitora n/p e df_res; métricas RF/LASSO por fold e comparação Ridge comparativa "
                            "(Baseline vs. Completo vs. Top 3/5/10) disponíveis sob demanda no Modo Avançado."
                        )
                    ),
                    limitations=(
                        (
                            "Avaliação interativa ocorre sobre os 3 folds internos do desenvolvimento; teste final exige protocolo travado.",
                        )
                        if has_eval
                        else (
                            "No Modo Básico rápido, métricas de ML por fold e avaliação Ridge comparativa ficam sob demanda no Modo Avançado.",
                        )
                    ),
                    responsible_stage="P3-E06 (concluído no núcleo)" if has_eval else "P3-E06 (sob demanda na UI)",
                )
            )

        elif item.number == 5 and item.status == "parcialmente_disponivel":
            updated_items.append(
                replace(
                    item,
                    limitations=(
                        "No Modo Básico rápido, sinais de ML (LASSO=0, MDI=0 e Permutation <= 0) permanecem sob demanda no Modo Avançado.",
                    ),
                    responsible_stage="P3-E05/E06 (sob demanda na UI)",
                )
            )

        elif item.number == 10:
            obs = dict(item.observed_result)
            if stability_report is not None and stability_report.applicable:
                hyb_st = dict(stability_report.hybrid_stability)
                obs.update({
                    "stability_computed": True,
                    "on_demand_available": True,
                    "n_folds": stability_report.n_folds,
                    "overlap_disclaimer": stability_report.overlap_disclaimer,
                    "hybrid_mean_jaccard_top_5": hyb_st.get("mean_jaccard_top_5"),
                    "hybrid_mean_spearman": hyb_st.get("mean_spearman"),
                    "eligibility_changes": list(stability_report.eligibility_changes),
                    "methods_analyzed": list(stability_report.methods_analyzed),
                })
                updated_items.append(
                    replace(
                        item,
                        status="disponivel",
                        observed_result=deep_freeze_value(obs),
                        treatment=(
                            "Calcula frequência de seleção efetiva, presença Top K, Jaccard e Spearman entre os "
                            "3 folds expansivos sem reutilizar informações de folds futuros nem do teste reservado."
                        ),
                        limitations=tuple(stability_report.limitations),
                        responsible_stage="P3-E06 (concluído no núcleo)",
                    )
                )
            elif stability_report is not None and not stability_report.applicable:
                obs.update({"stability_computed": False, "on_demand_available": False})
                updated_items.append(
                    replace(
                        item,
                        status="indisponivel",
                        observed_result=deep_freeze_value(obs),
                        limitations=(stability_report.unavailability_reason or "Estabilidade indisponível neste recorte.",),
                        responsible_stage="P3-E06 (indisponível no recorte)",
                    )
                )
            else:
                obs.update({"stability_computed": False, "on_demand_available": True})
                updated_items.append(
                    replace(
                        item,
                        status="parcialmente_disponivel",
                        observed_result=deep_freeze_value(obs),
                        treatment=(
                            "Estabilidade temporal multi-fold (frequência efetiva, Jaccard Top K e Spearman entre os "
                            "3 folds expansivos) disponível sob demanda no Modo Avançado ou no Ranking Híbrido."
                        ),
                        limitations=(
                            "No Modo Básico rápido, métricas consolidadas entre os 3 folds permanecem sob demanda para preservar tempo de resposta.",
                        ),
                        responsible_stage="P3-E06 (sob demanda na UI)",
                    )
                )

        elif item.number == 12:
            obs = dict(item.observed_result)
            obs.update({
                "partial_season_window": "2025-10-21 a 2026-03-29 (sem playoffs e sem temporadas anteriores)",
                "structural_exclusions_count": len(prepared.excluded_features),
                "hyperparameter_selection_scope": "Apenas dentro de desenvolvimento/treino",
                "repeated_model_selection_count": 7,
                "multi_season_validation_present": False,
                "selection_bias_eliminated": False,
                "representativeness_limit": "Recorte por equipe única (~74–76 jogos; ~55–60 no desenvolvimento) e apenas temporada regular parcial.",
                "temporal_validation_note": "Validação temporal reduz vazamento e otimismo de ajuste, mas NÃO elimina o viés de seleção amostral.",
            })
            updated_items.append(
                replace(
                    item,
                    status="disponivel",
                    observed_result=deep_freeze_value(obs),
                    mathematical_criterion=(
                        "Auditoria de recorte parcial, exclusões estruturais, tuning intra-treino, "
                        "múltiplos modelos (7 técnicas), ausência multi-temporada e trava do teste reservado."
                    ),
                    treatment=(
                        "Documenta explicitamente todas as fontes de viés de seleção; não afirma eliminação "
                        "do viés pela validação temporal e trava busca sobre o teste reservado."
                    ),
                    limitations=(
                        "Dados de temporada única em andamento; seleção repetida entre 7 métodos e 18 alvos preserva risco de multiplicidade inferencial.",
                    ),
                    responsible_stage="P3-E06 (concluído no núcleo)",
                )
            )

        else:
            updated_items.append(item)

    return DiagnosticsBundle(
        data_scope_label=base_bundle.data_scope_label,
        n_obs=base_bundle.n_obs,
        p_eligible=base_bundle.p_eligible,
        items=tuple(updated_items),
        univariate_profile=base_bundle.univariate_profile,
        redundancy_summary=base_bundle.redundancy_summary,
        overall_warnings=tuple(dict.fromkeys(extra_warnings)),
    )
