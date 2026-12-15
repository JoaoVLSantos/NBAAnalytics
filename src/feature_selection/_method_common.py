"""
_method_common.py
=================
Utilitários compartilhados internos para os módulos estatísticos da etapa P3-E03
(extração segura do recorte de treino, empates por posto médio, correções BH/Holm
e construção padronizada de resultados indisponíveis).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    DEFAULT_ALPHA,
    PEARSON_MODERATE_THRESHOLD,
    PEARSON_STRONG_THRESHOLD,
    get_feature_metadata,
)
from .contracts import (
    AttributeFunnelRecord,
    MethodCriteriaEntry,
    MethodRankingEntry,
    MethodResult,
    PreparedFeatureSelectionData,
    StructuralViabilityReport,
    deep_freeze_value,
)


@dataclass(frozen=True)
class TrainingSlice:
    """Recorte isolado de treinamento (desenvolvimento ou fold específico), jamais teste."""

    X: pd.DataFrame
    y: pd.Series
    stable_ids: pd.DataFrame
    scope_label: str
    viability: StructuralViabilityReport | None
    redundancy_notes: dict[str, str]
    funnel_by_name: dict[str, AttributeFunnelRecord]
    base_exclusions: list[dict[str, str]]
    base_warnings: tuple[str, ...]


def validate_alpha(alpha: float) -> float:
    """Valida nível de significância nominal no intervalo aberto (0, 1)."""
    val = float(alpha)
    if not np.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"Nível de significância alpha inválido: {alpha}. Use valor em (0, 1).")
    return val


def extract_training_slice(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
) -> TrainingSlice:
    """Extrai exclusivamente desenvolvimento ou treino de fold; bloqueia uso do teste reservado."""
    split_norm = str(data_split).strip().lower()
    if split_norm == "test":
        raise ValueError(
            "Violação de protocolo: é estritamente proibido executar seleção ou ranking sobre o conjunto de teste reservado."
        )
    if split_norm == "dev":
        if not prepared.splits.dev_indices:
            raise ValueError("Conjunto de desenvolvimento vazio neste recorte.")
        X_tr, y_tr, ids_tr = prepared.get_exploratory_dev_data()
        viability = prepared.splits.dev_viability
        scope_label = "dev"
    elif split_norm == "fold":
        if fold is None:
            raise ValueError("Informe o número do fold (`fold=1..k`) quando `data_split='fold'`.")
        X_tr, y_tr, ids_tr, _, _, _ = prepared.get_fold_training_data(int(fold))
        match = [f for f in prepared.splits.folds if f.fold == int(fold)]
        viability = match[0].viability if match else None
        scope_label = f"fold_{int(fold)}"
    else:
        raise ValueError(f"Recorte inválido '{data_split}'. Use 'dev' ou 'fold'.")

    redundancy_notes = {
        str(rec["feature"]): str(rec.get("note", "Redundância sinalizada"))
        for rec in prepared.redundancy_flagged_features
    }
    funnel_by_name = {rec.name: rec for rec in prepared.attribute_funnel}
    base_exclusions = [dict(rec) for rec in prepared.excluded_features]

    return TrainingSlice(
        X=X_tr,
        y=y_tr,
        stable_ids=ids_tr,
        scope_label=scope_label,
        viability=viability,
        redundancy_notes=redundancy_notes,
        funnel_by_name=funnel_by_name,
        base_exclusions=base_exclusions,
        base_warnings=prepared.warnings,
    )


def feature_display_meta(
    feature: str,
    funnel_by_name: dict[str, AttributeFunnelRecord],
    config_transform: str,
) -> tuple[str, str]:
    """Obtém rótulo legível PT-BR e unidade para o atributo."""
    if feature in funnel_by_name:
        rec = funnel_by_name[feature]
        return rec.label, rec.unit
    meta = get_feature_metadata(feature, transform=config_transform)
    return meta["label"], meta["unit"]


def compute_average_ranks(scores: Sequence[float], *, descending: bool = True) -> list[float]:
    """Calcula postos com tratamento de empates por posto médio (`average`)."""
    if not scores:
        return []
    arr = np.asarray(scores, dtype=float)
    ordered = -arr if descending else arr
    ranks = stats.rankdata(ordered, method="average")
    return [float(r) for r in ranks]


def compute_bh_and_holm(p_values: Sequence[float | None]) -> tuple[list[float | None], list[float | None]]:
    """
    Aplica correções de Benjamini-Hochberg (FDR) e Holm (FWER) sobre os p-valores
    válidos da família de preditores (excluindo o intercepto).
    """
    m_total = len(p_values)
    bh_out: list[float | None] = [None] * m_total
    holm_out: list[float | None] = [None] * m_total

    valid_indices = [
        i for i, p in enumerate(p_values) if p is not None and np.isfinite(float(p))
    ]
    m = len(valid_indices)
    if m == 0:
        return bh_out, holm_out

    p_valid = np.clip(np.asarray([float(p_values[i]) for i in valid_indices], dtype=float), 0.0, 1.0)

    bh_adj = np.clip(stats.false_discovery_control(p_valid, method="bh"), 0.0, 1.0)

    order = np.argsort(p_valid, kind="mergesort")
    p_sorted = p_valid[order]
    holm_sorted = np.minimum(
        1.0,
        np.maximum.accumulate((m - np.arange(m, dtype=float)) * p_sorted),
    )
    holm_adj = np.empty(m, dtype=float)
    holm_adj[order] = np.clip(holm_sorted, 0.0, 1.0)

    for idx_pos, orig_idx in enumerate(valid_indices):
        bh_out[orig_idx] = float(bh_adj[idx_pos])
        holm_out[orig_idx] = float(holm_adj[idx_pos])

    return bh_out, holm_out


def decompose_correlation_metrics(
    coef: float | None,
    p_raw: float | None,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Separa formalmente direção (+/-), intensidade absoluta e significância nominal."""
    if coef is None or not np.isfinite(coef):
        return {"direction": "indisponivel", "intensity": "indisponivel", "nominal_significant": False}
    direction = "nula" if abs(coef) == 0.0 else ("positiva" if coef > 0.0 else "negativa")
    mag = abs(coef)
    if mag == 0.0:
        intensity = "ausente"
    elif mag >= PEARSON_STRONG_THRESHOLD:
        intensity = "forte"
    elif mag >= PEARSON_MODERATE_THRESHOLD:
        intensity = "moderada"
    else:
        intensity = "fraca"
    sig = bool(p_raw is not None and np.isfinite(p_raw) and p_raw < alpha)
    return {"direction": direction, "intensity": intensity, "nominal_significant": sig}


def format_p_value(p_val: float | None) -> str:
    """Formata p-valor preservando valores muito pequenos em notação científica (nunca 0,0000 falso)."""
    if p_val is None or not np.isfinite(float(p_val)):
        return "—"
    v = float(p_val)
    if v == 0.0:
        return "< 1e-308"
    if v < 1e-4:
        return f"{v:.3e}".replace(".", ",")
    return f"{v:.4f}".replace(".", ",")


def classify_correlation_direction(
    coef: float | None,
    p_raw: float | None,
    alpha: float = DEFAULT_ALPHA,
) -> str:
    """Classifica direção, magnitude e evidência nominal de correlação."""
    parts = decompose_correlation_metrics(coef, p_raw, alpha)
    if parts["direction"] == "indisponivel":
        return "indisponivel"
    if not parts["nominal_significant"] or parts["intensity"] == "ausente":
        return "sem_relacao_significativa"
    return f"{parts['direction']}_{parts['intensity']}"


def filter_valid_correlation_predictors(
    X_tr: pd.DataFrame,
    base_exclusions: list[dict[str, str]],
) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """
    Filtra atributos constantes ou com valores não finitos exclusivamente dentro de
    `X_tr`, preservando identidades lineares entre preditores (não exigidas em correlação).
    """
    exclusions = list(base_exclusions)
    valid_cols: list[str] = []
    warnings: list[str] = []

    for col in X_tr.columns:
        vals = X_tr[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            msg = f"Valores não finitos detectados no recorte de treino para '{col}'."
            exclusions.append(
                {
                    "feature": str(col),
                    "stage": "excluido_no_recorte",
                    "reason": msg,
                    "category": "nao_finito_treino",
                }
            )
            warnings.append(msg)
            continue
        if float(np.std(vals, ddof=0)) <= 1e-12:
            msg = f"Variância nula no recorte de treino para '{col}' (std == 0); correlação indefinida."
            exclusions.append(
                {
                    "feature": str(col),
                    "stage": "excluido_no_recorte",
                    "reason": msg,
                    "category": "variancia_nula_treino",
                }
            )
            warnings.append(msg)
            continue
        valid_cols.append(str(col))

    return valid_cols, exclusions, warnings


def build_unavailable_method_result(
    *,
    method: str,
    method_label: str,
    prepared: PreparedFeatureSelectionData,
    scope_label: str,
    effective_extra: dict[str, Any],
    excluded_attributes: list[dict[str, str]],
    criteria_table: tuple[MethodCriteriaEntry, ...],
    warnings: list[str],
    limitations: tuple[str, ...],
    reason: str,
    evidence: dict[str, Any] | None = None,
) -> MethodResult:
    """Constrói contrato uniforme de indisponibilidade sem mascarar causas."""
    req_cfg = prepared.requested_config.to_dict()
    eff_cfg = prepared.effective_config.to_dict()
    eff_cfg.update(effective_extra)
    eff_cfg["method"] = method

    ev_payload: dict[str, Any] = {
        "n_obs": 0 if not prepared.splits.dev_indices else len(prepared.splits.dev_indices),
        "n_valid_features": 0,
        "scope_notice": prepared.scope_notice,
    }
    if evidence:
        ev_payload.update(evidence)

    all_warnings = list(dict.fromkeys([*prepared.warnings, *warnings, reason]))
    return MethodResult(
        method=method,
        method_label=method_label,
        status="unavailable",
        applicable=False,
        requested_config=deep_freeze_value(req_cfg),
        effective_config=deep_freeze_value(eff_cfg),
        data_scope_label=scope_label,
        evaluated_universe=(),
        excluded_attributes=tuple(deep_freeze_value(r) for r in excluded_attributes),
        full_ranking=(),
        original_scores=deep_freeze_value({}),
        criteria_table=criteria_table,
        warnings=tuple(all_warnings),
        limitations=limitations,
        interpretation_evidence=deep_freeze_value(ev_payload),
        unavailability_reason=reason,
    )
