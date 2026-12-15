"""
contracts.py
============
Estruturas imutáveis compartilhadas e proteção contra mutação de DataFrames e metadados
para o núcleo analítico de Feature Selection do Projeto 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from types import MappingProxyType
from typing import Any, Mapping

import pandas as pd


def _canonical_json(obj: Mapping[str, Any]) -> str:
    """Serializa mapeamentos de configuração de forma determinística para chaves de cache."""
    return json.dumps(dict(obj), sort_keys=True, ensure_ascii=False, default=str)


def _freeze_records(records: tuple[dict[str, str], ...] | list[dict[str, str]]) -> tuple[Mapping[str, str], ...]:
    """Envolve dicionários em MappingProxyType para evitar mutação externa após criação."""
    return tuple(MappingProxyType(dict(rec)) for rec in records)


def deep_freeze_value(value: Any) -> Any:
    """Converte estruturas aninhadas mutáveis (dict/list) em variantes somente leitura."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): deep_freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(deep_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(deep_freeze_value(item) for item in value)
    return value


@dataclass(frozen=True)
class AnalysisConfig:
    """Configuração validada e imutável de uma execução do Projeto 3."""

    team: str
    target: str
    scope: str
    temporal_transform: str
    feature_pool: str
    align_common_dates: bool = False
    test_ratio: float = 0.20
    n_expanding_splits: int = 3
    val_block_size: int = 9
    min_train_obs: int = 10
    min_ols_df_res: int = 5
    display_top_k: int | None = None
    method: str | None = None
    hyperparams: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    methodology_version: str = "p3-e02-v1.0"
    random_state: int = 42

    def analytical_cache_key(self, dataset_signature: str, game_ids_signature: str) -> tuple[Any, ...]:
        """Chave analítica completa excluindo parâmetros puramente visuais como `display_top_k`."""
        return (
            dataset_signature,
            self.methodology_version,
            self.team,
            self.target,
            self.scope,
            self.temporal_transform,
            self.feature_pool,
            self.align_common_dates,
            round(self.test_ratio, 6),
            self.n_expanding_splits,
            self.val_block_size,
            self.min_train_obs,
            self.min_ols_df_res,
            self.method,
            _canonical_json(self.hyperparams),
            self.random_state,
            game_ids_signature,
        )

    def to_dict(self) -> dict[str, Any]:
        """Devolve cópia serializável da configuração para auditoria e relatórios."""
        return {
            "team": self.team,
            "target": self.target,
            "scope": self.scope,
            "temporal_transform": self.temporal_transform,
            "feature_pool": self.feature_pool,
            "align_common_dates": self.align_common_dates,
            "test_ratio": self.test_ratio,
            "n_expanding_splits": self.n_expanding_splits,
            "val_block_size": self.val_block_size,
            "min_train_obs": self.min_train_obs,
            "min_ols_df_res": self.min_ols_df_res,
            "display_top_k": self.display_top_k,
            "method": self.method,
            "hyperparams": dict(self.hyperparams),
            "methodology_version": self.methodology_version,
            "random_state": self.random_state,
        }


@dataclass(frozen=True)
class AttributeFunnelRecord:
    """Registro individual do funil Candidato → Elegível → Excluído → Avaliado."""

    name: str
    source_column: str
    label: str
    unit: str
    stat_type: str
    temporal_availability: str
    funnel_stage: str
    excluded_structurally: bool
    redundancy_flagged: bool
    reason: str


@dataclass(frozen=True)
class StructuralViabilityReport:
    """Diagnóstico estrutural (sem OLS/VIF inferenciais completos) em um recorte de treinamento."""

    scope_label: str
    n_rows: int
    p_features: int
    constant_features: tuple[str, ...]
    known_linear_identities: tuple[str, ...]
    exact_singularities: tuple[str, ...]
    high_multicollinearity_flags: tuple[str, ...]
    rank_with_intercept: int
    expected_full_rank: int
    is_full_rank: bool
    df_res: int
    ols_viable: bool
    condition_number: float | None
    condition_number_is_infinite: bool
    infeasibility_reason: str | None
    post_pruning_features: tuple[str, ...]
    post_pruning_rank: int
    post_pruning_df_res: int
    post_pruning_ols_viable: bool
    post_pruning_condition_number: float | None


@dataclass(frozen=True)
class FoldSplit:
    """Definição imutável de uma divisão expansiva cronológica dentro do desenvolvimento."""

    fold: int
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]
    train_game_ids: tuple[int, ...]
    val_game_ids: tuple[int, ...]
    train_date_range: tuple[str, str]
    val_date_range: tuple[str, str]
    n_train: int
    n_val: int
    viability: StructuralViabilityReport | None = None


@dataclass(frozen=True)
class TemporalSplitPlan:
    """Plano completo de partição cronológica (Desenvolvimento 80% + Folds + Teste Reservado 20%)."""

    n_raw: int
    n_dropped_structural: int
    n_usable: int
    rounding_rule: str
    test_ratio: float
    val_block_size: int
    n_splits_requested: int
    n_splits_effective: int
    dev_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    dev_game_ids: tuple[int, ...]
    test_game_ids: tuple[int, ...]
    dev_date_range: tuple[str, str] | None
    test_date_range: tuple[str, str] | None
    folds: tuple[FoldSplit, ...]
    available: bool
    unavailability_reason: str | None
    dev_viability: StructuralViabilityReport | None = None


@dataclass(frozen=True)
class PreparedFeatureSelectionData:
    """Contrato completo e protegido contra mutação do dataset preparado para o Projeto 3."""

    requested_config: AnalysisConfig
    effective_config: AnalysisConfig
    scope_notice: str
    X: pd.DataFrame
    y: pd.Series
    stable_ids: pd.DataFrame
    target_dates: pd.Series
    feature_source_dates: pd.DataFrame
    attribute_funnel: tuple[AttributeFunnelRecord, ...]
    candidate_features: tuple[str, ...]
    eligible_features: tuple[str, ...]
    excluded_features: tuple[Mapping[str, str], ...]
    redundancy_flagged_features: tuple[Mapping[str, str], ...]
    evaluated_features: tuple[str, ...]
    splits: TemporalSplitPlan
    warnings: tuple[str, ...]
    available: bool
    unavailability_reason: str | None
    dataset_signature: str
    game_ids_signature: str
    ambiguous_intraday_dropped: int = 0

    def copy(self) -> PreparedFeatureSelectionData:
        """Cria cópia profunda independente de DataFrames/Series para blindar cache contra mutação."""
        return PreparedFeatureSelectionData(
            requested_config=self.requested_config,
            effective_config=self.effective_config,
            scope_notice=self.scope_notice,
            X=self.X.copy(deep=True),
            y=self.y.copy(deep=True),
            stable_ids=self.stable_ids.copy(deep=True),
            target_dates=self.target_dates.copy(deep=True),
            feature_source_dates=self.feature_source_dates.copy(deep=True),
            attribute_funnel=self.attribute_funnel,
            candidate_features=self.candidate_features,
            eligible_features=self.eligible_features,
            excluded_features=_freeze_records(
                [dict(r) for r in self.excluded_features]
            ),
            redundancy_flagged_features=_freeze_records(
                [dict(r) for r in self.redundancy_flagged_features]
            ),
            evaluated_features=self.evaluated_features,
            splits=self.splits,
            warnings=self.warnings,
            available=self.available,
            unavailability_reason=self.unavailability_reason,
            dataset_signature=self.dataset_signature,
            game_ids_signature=self.game_ids_signature,
            ambiguous_intraday_dropped=self.ambiguous_intraday_dropped,
        )

    def get_exploratory_dev_data(self) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Devolve cópias profundas apenas das observações de desenvolvimento (sem o teste reservado)."""
        idx = list(self.splits.dev_indices)
        return (
            self.X.iloc[idx].copy(deep=True),
            self.y.iloc[idx].copy(deep=True),
            self.stable_ids.iloc[idx].copy(deep=True),
        )

    def get_fold_training_data(
        self, fold: int
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
        """Devolve cópias profundas de treino e validação para um fold específico (1..k)."""
        match = [f for f in self.splits.folds if f.fold == fold]
        if not match:
            raise ValueError(f"Fold {fold} não disponível neste plano de divisão.")
        fs = match[0]
        tr = list(fs.train_indices)
        va = list(fs.val_indices)
        return (
            self.X.iloc[tr].copy(deep=True),
            self.y.iloc[tr].copy(deep=True),
            self.stable_ids.iloc[tr].copy(deep=True),
            self.X.iloc[va].copy(deep=True),
            self.y.iloc[va].copy(deep=True),
            self.stable_ids.iloc[va].copy(deep=True),
        )

    def get_heldout_test_data(self) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Devolve cópias profundas exclusivas do conjunto de teste reservado (avaliação final)."""
        idx = list(self.splits.test_indices)
        return (
            self.X.iloc[idx].copy(deep=True),
            self.y.iloc[idx].copy(deep=True),
            self.stable_ids.iloc[idx].copy(deep=True),
        )


@dataclass(frozen=True)
class MethodCriteriaEntry:
    """Linha da tabela explicativa de critérios matemáticos internos de cada método."""

    criterion: str
    rule: str
    detail: str


@dataclass(frozen=True)
class MethodRankingEntry:
    """Entrada individual do ranking completo retornado pelos módulos de Feature Selection."""

    rank: float | None
    feature: str
    label: str
    unit: str
    score: float | None
    signed_value: float | None
    abs_value: float | None
    p_raw: float | None
    p_adj: float | None
    p_adj_secondary: float | None
    selection_status: str
    in_top_3: bool
    in_top_5: bool
    in_top_10: bool
    direction_class: str
    n_obs: int
    extra: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        """Devolve dicionário serializável com dados do atributo sem expor mutação interna."""
        payload: dict[str, Any] = {
            "rank": self.rank,
            "feature": self.feature,
            "label": self.label,
            "unit": self.unit,
            "score": self.score,
            "signed_value": self.signed_value,
            "abs_value": self.abs_value,
            "p_raw": self.p_raw,
            "p_adj": self.p_adj,
            "p_adj_secondary": self.p_adj_secondary,
            "selection_status": self.selection_status,
            "in_top_3": self.in_top_3,
            "in_top_5": self.in_top_5,
            "in_top_10": self.in_top_10,
            "direction_class": self.direction_class,
            "n_obs": self.n_obs,
        }
        payload["extra"] = {k: v for k, v in self.extra.items()}
        return payload


@dataclass(frozen=True)
class MethodResult:
    """Contrato padronizado imutável de saída para cada método independente de seleção."""

    method: str
    method_label: str
    status: str
    applicable: bool
    requested_config: Mapping[str, Any]
    effective_config: Mapping[str, Any]
    data_scope_label: str
    evaluated_universe: tuple[str, ...]
    excluded_attributes: tuple[Mapping[str, str], ...]
    full_ranking: tuple[MethodRankingEntry, ...]
    original_scores: Mapping[str, float | None]
    criteria_table: tuple[MethodCriteriaEntry, ...]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    interpretation_evidence: Mapping[str, Any]
    unavailability_reason: str | None = None

    def top_k(self, k: int | None = None) -> tuple[MethodRankingEntry, ...]:
        """Recorta Top K válido sem alterar `full_ranking` e sem preenchimento artificial."""
        if k is None:
            return self.full_ranking
        if int(k) < 1:
            raise ValueError(f"Valor de Top K deve ser positivo ou None: {k}.")
        if self.method == "lasso":
            valid = tuple(
                entry
                for entry in self.full_ranking
                if entry.rank is not None and entry.selection_status != "zeroed_lasso"
            )
        else:
            valid = tuple(entry for entry in self.full_ranking if entry.rank is not None)
        return valid[: int(k)]

    def to_display_rows(self, k: int | None = None) -> tuple[dict[str, Any], ...]:
        """Converte o ranking completo ou Top K em tupla de dicionários independentes."""
        return tuple(entry.to_dict() for entry in self.top_k(k))
