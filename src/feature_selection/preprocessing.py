"""
preprocessing.py
================
Orquestra a preparação completa de `PreparedFeatureSelectionData` para o Projeto 3:
elegibilidade + prevenção de leakage + engenharia temporal + alinhamento X/y +
particionamento cronológico 80/20 + viabilidade estrutural por divisão de treino.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd

from src.data_schema import TEAM_COL

from .config import TEMPORAL_TRANSFORM_SPECS, build_analysis_config
from .contracts import (
    AnalysisConfig,
    PreparedFeatureSelectionData,
    _freeze_records,
)
from .eligibility import resolve_eligibility_plan
from .leakage import get_scope_notice
from .temporal_features import build_temporal_feature_frame
from .validation import build_temporal_split_plan


def _compute_game_ids_signature(game_ids: pd.Series) -> str:
    """Hash curto determinístico da sequência ordenada de GAME_IDs utilizáveis."""
    payload = ",".join(str(int(g)) for g in game_ids.tolist())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def prepare_feature_selection_data(
    df: pd.DataFrame,
    config: AnalysisConfig,
    *,
    dataset_signature: str = "custom",
) -> PreparedFeatureSelectionData:
    """
    Executa o pipeline causal e estrutural da etapa P3-E02 sem ajustar scaler,
    seleção de atributos ou poda por variância sobre o dataset completo/teste.
    """
    available_teams = sorted(df[TEAM_COL].astype(str).unique().tolist()) if TEAM_COL in df.columns else None
    validated = build_analysis_config(
        team=config.team,
        target=config.target,
        scope=config.scope,
        temporal_transform=config.temporal_transform,
        feature_pool=config.feature_pool,
        align_common_dates=config.align_common_dates,
        available_teams=available_teams,
        test_ratio=config.test_ratio,
        n_expanding_splits=config.n_expanding_splits,
        val_block_size=config.val_block_size,
        min_train_obs=config.min_train_obs,
        min_ols_df_res=config.min_ols_df_res,
        display_top_k=config.display_top_k,
        hyperparams=dict(config.hyperparams),
        random_state=config.random_state,
    )
    if config.method is not None or config.methodology_version != validated.methodology_version:
        validated = replace(
            validated,
            method=config.method,
            methodology_version=config.methodology_version,
        )
    config = validated

    eligibility = resolve_eligibility_plan(config)
    bundle = build_temporal_feature_frame(df, config, eligibility.eligible_features)
    usable = bundle.frame

    eligible_cols = list(eligibility.eligible_features)
    if len(eligible_cols) != len(set(eligible_cols)):
        raise ValueError("Duplicidade detectada na lista de atributos elegíveis.")

    X = usable[eligible_cols].apply(pd.to_numeric, errors="raise").astype(float).copy(deep=True)
    y = pd.to_numeric(usable[config.target], errors="raise").astype(float).copy(deep=True)
    y.name = config.target

    if not X.index.equals(y.index) or not X.index.equals(bundle.feature_source_dates.index):
        raise AssertionError("Desalinhamento de índice detectado entre X, y e origens temporais.")

    if not np.all(np.isfinite(X.to_numpy(dtype=float))) or not np.all(np.isfinite(y.to_numpy(dtype=float))):
        raise ValueError("Valores não finitos permaneceram após filtragem estrutural.")

    if config.scope == "temporal" and not usable.empty:
        end_dates = bundle.feature_source_dates["HIST_WINDOW_END_DATE"]
        tgt_dates = bundle.feature_source_dates["TARGET_GAME_DATE"]
        if not bool((end_dates < tgt_dates).all()):
            raise AssertionError("Violação de causalidade temporal: data histórica >= data-alvo.")

    stable_ids = pd.DataFrame(
        {
            "GAME_ID": pd.to_numeric(usable["GAME_ID"], errors="raise").astype(int),
            "TEAM_ID": pd.to_numeric(usable["TEAM_ID"], errors="raise").astype(int),
            TEAM_COL: usable[TEAM_COL].astype(str),
        },
        index=usable.index,
    )
    target_dates = usable["GAME_DATE"].astype(str).copy(deep=True)
    feature_source_dates = bundle.feature_source_dates.copy(deep=True)
    game_ids_sig = _compute_game_ids_signature(stable_ids["GAME_ID"]) if not stable_ids.empty else "empty"

    total_dropped = bundle.n_dropped_structural + bundle.ambiguous_intraday_dropped
    splits = build_temporal_split_plan(
        X,
        stable_ids,
        target_dates,
        config=config,
        n_raw=bundle.raw_team_rows,
        n_dropped_structural=total_dropped,
        temporal_source_map=eligibility.temporal_source_map,
    )

    warnings: list[str] = list(bundle.warnings)
    if bundle.n_dropped_structural > 0:
        tf_label = TEMPORAL_TRANSFORM_SPECS[config.temporal_transform]["label"]
        warnings.append(
            f"Descarte estrutural inicial sem imputação: {bundle.n_dropped_structural} "
            f"observação(ões) removida(s) por histórico/descanso indisponível ({tf_label})."
        )

    available = splits.available
    unavail_reason = splits.unavailability_reason

    # Verificação de alvo constante feita EXCLUSIVAMENTE no conjunto de desenvolvimento (sem olhar o teste)
    if available and splits.dev_indices:
        y_dev = y.iloc[list(splits.dev_indices)].to_numpy(dtype=float)
        if np.std(y_dev, ddof=0) <= 1e-12:
            available = False
            unavail_reason = (
                f"Variável-alvo '{config.target}' possui variância nula no conjunto de desenvolvimento "
                f"de {config.team}; seleção estatística/preditiva indisponível."
            )

    if splits.dev_viability is not None:
        dv = splits.dev_viability
        if dv.constant_features:
            warnings.append(
                f"Atributo(s) constante(s) no desenvolvimento (requer poda só no treino): {', '.join(dv.constant_features)}."
            )
        if dv.known_linear_identities:
            warnings.append(
                f"Identidade(s) matemática(s) exata(s) no universo '{config.feature_pool}': "
                f"{'; '.join(dv.known_linear_identities)}."
            )
        if not dv.post_pruning_ols_viable:
            warnings.append(
                f"OLS multivariado inviável no desenvolvimento completo: {dv.infeasibility_reason}"
            )
        elif dv.high_multicollinearity_flags:
            warnings.extend(dv.high_multicollinearity_flags)

    fold_infeasible = [
        f"Fold {fs.fold} ({fs.viability.infeasibility_reason})"
        for fs in splits.folds
        if fs.viability is not None and not fs.viability.post_pruning_ols_viable
    ]
    if fold_infeasible:
        warnings.append(
            "Inviabilidade estrutural de OLS em fold(s) expansivo(s): " + "; ".join(fold_infeasible)
        )

    effective_config = replace(config)

    prepared = PreparedFeatureSelectionData(
        requested_config=config,
        effective_config=effective_config,
        scope_notice=get_scope_notice(config.scope),
        X=X,
        y=y,
        stable_ids=stable_ids,
        target_dates=target_dates,
        feature_source_dates=feature_source_dates,
        attribute_funnel=eligibility.attribute_funnel,
        candidate_features=eligibility.candidate_features,
        eligible_features=eligibility.eligible_features,
        excluded_features=_freeze_records(list(eligibility.excluded_features)),
        redundancy_flagged_features=_freeze_records(list(eligibility.redundancy_flagged_features)),
        evaluated_features=eligibility.eligible_features,
        splits=splits,
        warnings=tuple(warnings),
        available=available,
        unavailability_reason=unavail_reason,
        dataset_signature=dataset_signature,
        game_ids_signature=game_ids_sig,
        ambiguous_intraday_dropped=bundle.ambiguous_intraday_dropped,
    )
    return prepared.copy()


def build_prepared_data(
    df: pd.DataFrame,
    *,
    team: str,
    target: str = "PTS",
    scope: str = "temporal",
    temporal_transform: str | None = None,
    feature_pool: str = "parsimonious",
    align_common_dates: bool = False,
    display_top_k: int | None = None,
    dataset_signature: str = "custom",
) -> PreparedFeatureSelectionData:
    """Atalho que valida parâmetros via `build_analysis_config` e prepara os dados."""
    available_teams = sorted(df[TEAM_COL].astype(str).unique().tolist()) if TEAM_COL in df.columns else None
    cfg = build_analysis_config(
        team=team,
        target=target,
        scope=scope,
        temporal_transform=temporal_transform,
        feature_pool=feature_pool,
        align_common_dates=align_common_dates,
        available_teams=available_teams,
        display_top_k=display_top_k,
    )
    return prepare_feature_selection_data(df, cfg, dataset_signature=dataset_signature)
