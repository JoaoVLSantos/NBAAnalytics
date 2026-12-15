"""
eligibility.py
==============
Implementa o funil de atributos (Candidatos → Elegíveis → Excluídos) e a
construção dos universos amplo e parcimonioso para os Escopos A e B.

Nesta etapa de preparação (P3-E02), não marca atributos como 'selecionado'.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import (
    P3_ALL_GAME_METRICS,
    P3_CONTEMPORARY_PARSIMONIOUS_METRICS,
    P3_PARSIMONIOUS_BASE_METRICS,
    P3_PREGAME_CONTEMPORARY_CONTEXT,
    P3_PREGAME_CONTEXT_FEATURES,
    TEMPORAL_TRANSFORM_SPECS,
    get_feature_metadata,
)
from .contracts import AnalysisConfig, AttributeFunnelRecord
from .leakage import (
    ALWAYS_EXCLUDED_IDENTIFIERS,
    POST_GAME_RECORD_COLS,
    REDUNDANCY_GROUPS,
    get_scope_a_exclusions,
)


@dataclass(frozen=True)
class EligibilityPlan:
    """Resultado determinístico do funil de elegibilidade antes do ajuste em dados de treino."""

    candidate_features: tuple[str, ...]
    eligible_features: tuple[str, ...]
    excluded_features: tuple[dict[str, str], ...]
    redundancy_flagged_features: tuple[dict[str, str], ...]
    attribute_funnel: tuple[AttributeFunnelRecord, ...]
    temporal_source_map: dict[str, str]


def _find_redundancy_note(base_col: str, eligible_bases: set[str]) -> str | None:
    """Verifica se um atributo elegível participa de grupo redundante com outros elegíveis presentes."""
    for grp in REDUNDANCY_GROUPS:
        cols = tuple(grp["columns"])
        if base_col in cols:
            peers = [c for c in cols if c != base_col and c in eligible_bases]
            if peers:
                return f"{grp['group']}: coexiste com {', '.join(peers)} ({grp['note']})"
    return None


def _build_temporal_eligibility(config: AnalysisConfig) -> EligibilityPlan:
    """Resolve elegibilidade para o Escopo B (histórico estritamente anterior + contexto pré-jogo)."""
    tf = config.temporal_transform
    suffix = TEMPORAL_TRANSFORM_SPECS[tf]["suffix"]
    target = config.target

    funnel: list[AttributeFunnelRecord] = []
    candidates: list[str] = []
    eligible: list[str] = []
    excluded: list[dict[str, str]] = []
    redundancy_flagged: list[dict[str, str]] = []
    source_map: dict[str, str] = {}

    # 1. Metadados/identificadores e registros contemporâneos da partida t nunca são elegíveis em Escopo B
    for col, reason in ALWAYS_EXCLUDED_IDENTIFIERS.items():
        candidates.append(col)
        excluded.append({"feature": col, "stage": "excluido", "reason": reason, "category": "identificador_metadado"})
        meta = get_feature_metadata(col)
        funnel.append(
            AttributeFunnelRecord(
                name=col,
                source_column=col,
                label=meta["label"],
                unit=meta["unit"],
                stat_type=meta["stat_type"],
                temporal_availability="excluded_id",
                funnel_stage="excluido",
                excluded_structurally=True,
                redundancy_flagged=False,
                reason=reason,
            )
        )

    for col, reason in POST_GAME_RECORD_COLS.items():
        raw_t_name = f"{col}_CONTEMPORANEO(t)"
        candidates.append(raw_t_name)
        msg = f"Proibido no Escopo B (disponível apenas durante/após a partida t): {reason}"
        excluded.append({"feature": raw_t_name, "stage": "excluido", "reason": msg, "category": "data_leakage"})
        meta = get_feature_metadata(col)
        funnel.append(
            AttributeFunnelRecord(
                name=raw_t_name,
                source_column=col,
                label=f"{meta['label']} (contemporâneo t)",
                unit=meta["unit"],
                stat_type=meta["stat_type"],
                temporal_availability="post_game",
                funnel_stage="excluido",
                excluded_structurally=True,
                redundancy_flagged=False,
                reason=msg,
            )
        )

    # 2. Contexto pré-jogo comprovado (IS_HOME, REST_DAYS, W_PCT_HIST)
    for feat in P3_PREGAME_CONTEXT_FEATURES:
        candidates.append(feat)
        eligible.append(feat)
        meta = get_feature_metadata(feat)
        source_map[feat] = meta["source_column"]
        funnel.append(
            AttributeFunnelRecord(
                name=feat,
                source_column=meta["source_column"],
                label=meta["label"],
                unit=meta["unit"],
                stat_type=meta["stat_type"],
                temporal_availability=meta["temporal_availability"],
                funnel_stage="elegivel",
                excluded_structurally=False,
                redundancy_flagged=False,
                reason="Contexto pré-jogo / histórico anterior disponível antes da partida-alvo.",
            )
        )

    # 3. Métricas históricas de partida (sem duplicar o histórico do próprio alvo!)
    if config.feature_pool == "broad":
        selected_bases = list(P3_ALL_GAME_METRICS)
    else:
        selected_bases = list(P3_PARSIMONIOUS_BASE_METRICS)
        if target not in selected_bases:
            selected_bases.append(target)

    eligible_base_set = set(selected_bases)
    for base_col in P3_ALL_GAME_METRICS:
        feat_name = f"{base_col}{suffix}"
        candidates.append(feat_name)
        meta = get_feature_metadata(feat_name, base_col=base_col, transform=tf)

        if base_col not in eligible_base_set:
            if base_col == "MIN":
                reason = "Excluída no conjunto parcimonioso: IQR = 0 em 30/30 equipes e risco de variância nula em recortes."
            else:
                reason = "Excluída no conjunto parcimonioso para evitar identidade linear/redundância estrutural com métricas-base."
            excluded.append({"feature": feat_name, "stage": "excluido", "reason": reason, "category": "parcimonioso_redundancia"})
            funnel.append(
                AttributeFunnelRecord(
                    name=feat_name,
                    source_column=base_col,
                    label=meta["label"],
                    unit=meta["unit"],
                    stat_type=meta["stat_type"],
                    temporal_availability="historical",
                    funnel_stage="excluido",
                    excluded_structurally=True,
                    redundancy_flagged=True,
                    reason=reason,
                )
            )
            continue

        red_note = _find_redundancy_note(base_col, eligible_base_set)
        if red_note:
            redundancy_flagged.append({"feature": feat_name, "note": red_note})
        eligible.append(feat_name)
        source_map[feat_name] = base_col
        is_target_hist = base_col == target
        reason = (
            f"Histórico do próprio alvo ({base_col}) estritamente anterior à partida t, sem duplicação."
            if is_target_hist
            else f"Estatística histórica ({base_col}) estritamente anterior à partida-alvo t."
        )
        funnel.append(
            AttributeFunnelRecord(
                name=feat_name,
                source_column=base_col,
                label=meta["label"],
                unit=meta["unit"],
                stat_type=meta["stat_type"],
                temporal_availability="historical",
                funnel_stage="elegivel",
                excluded_structurally=False,
                redundancy_flagged=bool(red_note),
                reason=reason,
            )
        )

    return EligibilityPlan(
        candidate_features=tuple(candidates),
        eligible_features=tuple(eligible),
        excluded_features=tuple(excluded),
        redundancy_flagged_features=tuple(redundancy_flagged),
        attribute_funnel=tuple(funnel),
        temporal_source_map=source_map,
    )


def _build_contemporary_eligibility(config: AnalysisConfig) -> EligibilityPlan:
    """Resolve elegibilidade para o Escopo A (associação contemporânea na mesma partida)."""
    target = config.target
    exclusions = get_scope_a_exclusions(target)

    funnel: list[AttributeFunnelRecord] = []
    candidates: list[str] = []
    eligible: list[str] = []
    excluded: list[dict[str, str]] = []
    redundancy_flagged: list[dict[str, str]] = []
    source_map: dict[str, str] = {}

    parsimonious_set = set(P3_CONTEMPORARY_PARSIMONIOUS_METRICS)

    # Identificadores, metadados e registros pós-jogo acumulados
    for col in (*ALWAYS_EXCLUDED_IDENTIFIERS.keys(), *POST_GAME_RECORD_COLS.keys()):
        candidates.append(col)
        reason = exclusions[col]
        excluded.append({"feature": col, "stage": "excluido", "reason": reason, "category": "identificador_ou_acumulado"})
        meta = get_feature_metadata(col)
        funnel.append(
            AttributeFunnelRecord(
                name=col,
                source_column=col,
                label=meta["label"],
                unit=meta["unit"],
                stat_type=meta["stat_type"],
                temporal_availability=meta["temporal_availability"],
                funnel_stage="excluido",
                excluded_structurally=True,
                redundancy_flagged=False,
                reason=reason,
            )
        )

    # Contexto pré-jogo permitido também como covariável no Escopo A
    for feat in P3_PREGAME_CONTEMPORARY_CONTEXT:
        candidates.append(feat)
        eligible.append(feat)
        meta = get_feature_metadata(feat)
        source_map[feat] = meta["source_column"]
        funnel.append(
            AttributeFunnelRecord(
                name=feat,
                source_column=meta["source_column"],
                label=meta["label"],
                unit=meta["unit"],
                stat_type=meta["stat_type"],
                temporal_availability="pre_game",
                funnel_stage="elegivel",
                excluded_structurally=False,
                redundancy_flagged=False,
                reason="Contexto pré-jogo da partida (disponível antes do início).",
            )
        )

    # Primeiro determina quais métricas contemporâneas passam nas regras de leakage e pool
    surviving_bases: list[str] = []
    for col in P3_ALL_GAME_METRICS:
        if col in exclusions:
            continue
        if config.feature_pool == "parsimonious" and col not in parsimonious_set:
            continue
        surviving_bases.append(col)
    surviving_set = set(surviving_bases)

    for col in P3_ALL_GAME_METRICS:
        candidates.append(col)
        meta = get_feature_metadata(col)
        if col in exclusions:
            reason = exclusions[col]
            excluded.append({"feature": col, "stage": "excluido", "reason": reason, "category": "alvo_ou_reconstrucao"})
            funnel.append(
                AttributeFunnelRecord(
                    name=col,
                    source_column=col,
                    label=meta["label"],
                    unit=meta["unit"],
                    stat_type=meta["stat_type"],
                    temporal_availability="post_game",
                    funnel_stage="excluido",
                    excluded_structurally=True,
                    redundancy_flagged=True,
                    reason=reason,
                )
            )
            continue

        if config.feature_pool == "parsimonious" and col not in parsimonious_set:
            reason = "Excluída no conjunto parcimonioso contemporâneo por compor identidade ou razão redundante."
            excluded.append({"feature": col, "stage": "excluido", "reason": reason, "category": "parcimonioso_redundancia"})
            funnel.append(
                AttributeFunnelRecord(
                    name=col,
                    source_column=col,
                    label=meta["label"],
                    unit=meta["unit"],
                    stat_type=meta["stat_type"],
                    temporal_availability="post_game",
                    funnel_stage="excluido",
                    excluded_structurally=True,
                    redundancy_flagged=True,
                    reason=reason,
                )
            )
            continue

        red_note = _find_redundancy_note(col, surviving_set)
        if red_note:
            redundancy_flagged.append({"feature": col, "note": red_note})
        eligible.append(col)
        source_map[col] = col
        funnel.append(
            AttributeFunnelRecord(
                name=col,
                source_column=col,
                label=meta["label"],
                unit=meta["unit"],
                stat_type=meta["stat_type"],
                temporal_availability="post_game",
                funnel_stage="elegivel",
                excluded_structurally=False,
                redundancy_flagged=bool(red_note),
                reason="Métrica contemporânea elegível para associação retrospectiva na mesma partida.",
            )
        )

    return EligibilityPlan(
        candidate_features=tuple(candidates),
        eligible_features=tuple(eligible),
        excluded_features=tuple(excluded),
        redundancy_flagged_features=tuple(redundancy_flagged),
        attribute_funnel=tuple(funnel),
        temporal_source_map=source_map,
    )


def resolve_eligibility_plan(config: AnalysisConfig) -> EligibilityPlan:
    """Resolve o funil de elegibilidade conforme escopo, alvo, transformação e universo escolhidos."""
    if config.scope == "temporal":
        return _build_temporal_eligibility(config)
    if config.scope == "contemporaneo":
        return _build_contemporary_eligibility(config)
    raise ValueError(f"Escopo desconhecido: '{config.scope}'.")
