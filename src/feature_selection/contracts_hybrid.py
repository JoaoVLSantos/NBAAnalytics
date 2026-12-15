"""
contracts_hybrid.py
===================
Contratos imutáveis da etapa P3-E06 (Ranking Híbrido, Concordância entre Métodos,
Estabilidade Temporal, Avaliação Complementar, Interpretação Científica e Diagnósticos
Consolidados), preservando encapsulamento contra mutação compartilhada e JSON estrito.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from .contracts import MethodCriteriaEntry, deep_freeze_value


def _to_plain(obj: Any) -> Any:
    """Converte MappingProxyType e tuplas imutáveis para dicionários/listas JSON-compatíveis."""
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_plain(obj.to_dict())
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


@dataclass(frozen=True)
class HybridRankingEntry:
    """Entrada consolidada do Ranking Híbrido para um atributo no universo comum U."""

    rank: float
    feature: str
    label: str
    unit: str
    mean_rank: float
    weighted_rank_sum: float
    methods_count: int
    top_k_consensus: Mapping[str, int]
    rank_dispersion: float
    individual_ranks: Mapping[str, float]
    raw_individual_ranks: Mapping[str, float]
    original_scores: Mapping[str, float | None]
    special_states: Mapping[str, str]
    in_top_3: bool
    in_top_5: bool
    in_top_10: bool

    def to_dict(self) -> dict[str, Any]:
        return _to_plain({
            "rank": self.rank,
            "feature": self.feature,
            "label": self.label,
            "unit": self.unit,
            "mean_rank": self.mean_rank,
            "weighted_rank_sum": self.weighted_rank_sum,
            "methods_count": self.methods_count,
            "top_k_consensus": self.top_k_consensus,
            "rank_dispersion": self.rank_dispersion,
            "individual_ranks": self.individual_ranks,
            "raw_individual_ranks": self.raw_individual_ranks,
            "original_scores": self.original_scores,
            "special_states": self.special_states,
            "in_top_3": self.in_top_3,
            "in_top_5": self.in_top_5,
            "in_top_10": self.in_top_10,
        })


@dataclass(frozen=True)
class HybridRankingResult:
    """Contrato imutável da consolidação híbrida por média ponderada de postos."""

    status: str
    applicable: bool
    has_discriminative_signal: bool
    requested_methods: tuple[str, ...]
    participating_methods: tuple[str, ...]
    unavailable_methods: tuple[Mapping[str, Any], ...]
    non_discriminative_methods: tuple[Mapping[str, Any], ...]
    weights: Mapping[str, float]
    include_vif: bool
    vif_stage: str
    common_universe: tuple[str, ...]
    non_comparable_attributes: tuple[Mapping[str, Any], ...]
    excluded_attributes: tuple[Mapping[str, Any], ...]
    full_ranking: tuple[HybridRankingEntry, ...]
    agreement: Mapping[str, Any]
    requested_config: Mapping[str, Any]
    effective_config: Mapping[str, Any]
    criteria_table: tuple[MethodCriteriaEntry, ...]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    interpretation_evidence: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    unavailability_reason: str | None = None

    def top_k(self, k: int | None = None) -> tuple[HybridRankingEntry, ...]:
        """Fatia Top K sem alterar `full_ranking` e sem preencher artificialmente se |U| < K."""
        if k is None:
            return self.full_ranking
        if int(k) < 1:
            raise ValueError(f"Valor de Top K deve ser positivo ou None: {k}.")
        if not self.has_discriminative_signal:
            return ()
        return self.full_ranking[: int(k)]

    def to_display_rows(self, k: int | None = None) -> tuple[dict[str, Any], ...]:
        return tuple(e.to_dict() for e in self.top_k(k))

    def to_dict(self) -> dict[str, Any]:
        return _to_plain({
            "status": self.status,
            "applicable": self.applicable,
            "has_discriminative_signal": self.has_discriminative_signal,
            "requested_methods": self.requested_methods,
            "participating_methods": self.participating_methods,
            "unavailable_methods": self.unavailable_methods,
            "non_discriminative_methods": self.non_discriminative_methods,
            "weights": self.weights,
            "include_vif": self.include_vif,
            "vif_stage": self.vif_stage,
            "common_universe": self.common_universe,
            "non_comparable_attributes": self.non_comparable_attributes,
            "excluded_attributes": self.excluded_attributes,
            "full_ranking": [e.to_dict() for e in self.full_ranking],
            "agreement": self.agreement,
            "requested_config": self.requested_config,
            "effective_config": self.effective_config,
            "criteria_table": [
                {"criterion": c.criterion, "rule": c.rule, "detail": c.detail}
                for c in self.criteria_table
            ],
            "warnings": self.warnings,
            "limitations": self.limitations,
            "interpretation_evidence": self.interpretation_evidence,
            "unavailability_reason": self.unavailability_reason,
        })


@dataclass(frozen=True)
class TemporalStabilityReport:
    """Contrato imutável da análise de estabilidade temporal entre folds expansivos."""

    status: str
    applicable: bool
    data_scope_label: str
    n_folds: int
    methods_analyzed: tuple[str, ...]
    fold_ids: tuple[int, ...]
    overlap_disclaimer: str
    per_method: Mapping[str, Any]
    hybrid_stability: Mapping[str, Any]
    eligibility_changes: tuple[Mapping[str, Any], ...]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    unavailability_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _to_plain({
            "status": self.status,
            "applicable": self.applicable,
            "data_scope_label": self.data_scope_label,
            "n_folds": self.n_folds,
            "methods_analyzed": self.methods_analyzed,
            "fold_ids": self.fold_ids,
            "overlap_disclaimer": self.overlap_disclaimer,
            "per_method": self.per_method,
            "hybrid_stability": self.hybrid_stability,
            "eligibility_changes": self.eligibility_changes,
            "warnings": self.warnings,
            "limitations": self.limitations,
            "unavailability_reason": self.unavailability_reason,
        })


@dataclass(frozen=True)
class SelectionEvaluationReport:
    """Contrato da avaliação complementar (Baseline vs. Completo vs. Top 3/5/10)."""

    evaluation_mode: str
    protocol_label: str
    estimator_name: str
    estimator_params: Mapping[str, Any]
    selection_basis: str
    scope: str
    comparable_summary: Mapping[str, Any]
    per_fold_details: tuple[Mapping[str, Any], ...]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    heldout_protocol_locked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _to_plain({
            "evaluation_mode": self.evaluation_mode,
            "protocol_label": self.protocol_label,
            "estimator_name": self.estimator_name,
            "estimator_params": self.estimator_params,
            "selection_basis": self.selection_basis,
            "scope": self.scope,
            "comparable_summary": self.comparable_summary,
            "per_fold_details": self.per_fold_details,
            "warnings": self.warnings,
            "limitations": self.limitations,
            "heldout_protocol_locked": self.heldout_protocol_locked,
        })


def freeze_result(obj: Any) -> Any:
    """Atalho para congelar dicionários/listas mutáveis antes de cachear contratos."""
    return deep_freeze_value(obj)
