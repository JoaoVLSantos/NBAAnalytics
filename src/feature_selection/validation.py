"""
validation.py
=============
Particionamento cronológico (80/20 via ROUND_HALF_UP + folds expansivos com val=9)
e diagnóstico estrutural por subconjunto de treinamento (variância nula, identidades
lineares exatas, posto com intercepto, graus de liberdade residuais e número de condição).

Não executa inferência OLS nem calcula VIF nesta etapa (P3-E02).
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

from .config import HIGH_CONDITION_THRESHOLD
from .contracts import (
    AnalysisConfig,
    FoldSplit,
    StructuralViabilityReport,
    TemporalSplitPlan,
)
from .leakage import KNOWN_LINEAR_IDENTITIES


def round_half_up(value: float | Decimal) -> int:
    """Arredonda usando ROUND_HALF_UP explícito (ex.: 13.8 -> 14, 14.5 -> 15)."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return int(dec.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _design_rank_and_condition(X_df: pd.DataFrame) -> tuple[int, float | None, bool, tuple[str, ...]]:
    """
    Calcula posto de `[1, X]` por invariância de escala (padronizando colunas não
    constantes), número de condição de `X_std` via SVD e lista colunas constantes.
    """
    n_rows, p_cols = X_df.shape
    if n_rows == 0:
        return 0, None, True, tuple(X_df.columns)
    if p_cols == 0:
        return 1, None, False, ()

    arr = X_df.to_numpy(dtype=float)
    means = np.mean(arr, axis=0)
    stds = np.std(arr, axis=0, ddof=0)

    const_mask = stds <= 1e-12
    const_cols = tuple(str(col) for col, is_c in zip(X_df.columns, const_mask) if is_c)

    nonconst_idx = np.where(~const_mask)[0]
    if nonconst_idx.size == 0:
        return 1, None, True, const_cols

    X_std = (arr[:, nonconst_idx] - means[nonconst_idx]) / stds[nonconst_idx]
    design = np.column_stack([np.ones(n_rows, dtype=float), X_std])
    rank_with_intercept = int(np.linalg.matrix_rank(design))

    svals = np.linalg.svd(X_std, compute_uv=False)
    if svals.size == 0 or svals[-1] <= 1e-10 * svals[0]:
        return rank_with_intercept, None, True, const_cols

    cond = float(svals[0] / svals[-1])
    if not np.isfinite(cond):
        return rank_with_intercept, None, True, const_cols
    return rank_with_intercept, cond, False, const_cols


def _detect_matched_linear_identities(
    X_df: pd.DataFrame,
    const_set: set[str],
    temporal_source_map: dict[str, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Identifica identidades lineares matemáticas exatas presentes simultaneamente em X."""
    reverse_map: dict[str, str] = {}
    for feat in X_df.columns:
        if feat in const_set:
            continue
        base_col = temporal_source_map.get(feat, feat)
        reverse_map[base_col] = feat

    matched_descriptions: list[str] = []
    prunable_aggregates: list[str] = []

    for rule in KNOWN_LINEAR_IDENTITIES:
        agg_base = str(rule["aggregate"])
        comp_bases = tuple(str(c) for c in rule["components"])
        if agg_base in reverse_map and all(cb in reverse_map for cb in comp_bases):
            agg_feat = reverse_map[agg_base]
            comp_feats = [reverse_map[cb] for cb in comp_bases]
            if agg_base == "REB":
                diff = np.abs(
                    X_df[agg_feat].to_numpy(dtype=float)
                    - (X_df[comp_feats[0]].to_numpy(dtype=float) + X_df[comp_feats[1]].to_numpy(dtype=float))
                )
            elif agg_base == "PTS":
                diff = np.abs(
                    X_df[agg_feat].to_numpy(dtype=float)
                    - (
                        2.0 * X_df[comp_feats[0]].to_numpy(dtype=float)
                        + X_df[comp_feats[1]].to_numpy(dtype=float)
                        + X_df[comp_feats[2]].to_numpy(dtype=float)
                    )
                )
            else:
                diff = np.array([1.0])

            if np.max(diff) <= 1e-8:
                matched_descriptions.append(f"{rule['name']} ({agg_feat})")
                prunable_aggregates.append(agg_feat)

    return tuple(matched_descriptions), tuple(prunable_aggregates)


def _find_unexpected_singular_cols(X_df: pd.DataFrame, excluded: set[str]) -> tuple[str, ...]:
    """Detecta colunas que não aumentam o posto de `[1, X]` por dependência linear numérica."""
    kept: list[str] = []
    singulars: list[str] = []
    n_rows = len(X_df)
    if n_rows == 0:
        return ()

    current_rank = 1
    for col in X_df.columns:
        if col in excluded:
            continue
        trial_cols = kept + [str(col)]
        arr = X_df[trial_cols].to_numpy(dtype=float)
        stds = np.std(arr, axis=0, ddof=0)
        if stds[-1] <= 1e-12:
            singulars.append(str(col))
            continue
        means = np.mean(arr, axis=0)
        X_std = (arr - means) / np.where(stds <= 1e-12, 1.0, stds)
        trial_rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(n_rows), X_std])))
        if trial_rank > current_rank:
            kept.append(str(col))
            current_rank = trial_rank
        else:
            singulars.append(str(col))
    return tuple(singulars)


def assess_structural_viability(
    X_tr: pd.DataFrame,
    *,
    scope_label: str,
    min_ols_df_res: int,
    temporal_source_map: dict[str, str],
) -> StructuralViabilityReport:
    """
    Audita a viabilidade estrutural de `[1, X_tr]` exclusivamente em um subconjunto
    de treinamento, distinguindo identidade matemática, singularidade numérica e
    multicolinearidade elevada sem descartar atributos por VIF alto.
    """
    n_rows, p_features = X_tr.shape
    rank_pre, cond_pre, cond_inf_pre, const_cols = _design_rank_and_condition(X_tr)
    const_set = set(const_cols)
    expected_full_rank = p_features + 1
    is_full_rank = bool(n_rows > 0 and p_features > 0 and rank_pre == expected_full_rank)
    df_res = int(n_rows - rank_pre)

    identity_notes, identity_prunable = _detect_matched_linear_identities(
        X_tr, const_set, temporal_source_map
    )
    known_prunable = const_set | set(identity_prunable)

    unexpected_singular = ()
    if rank_pre < expected_full_rank:
        unexpected_singular = _find_unexpected_singular_cols(X_tr, known_prunable)

    exact_singularities: list[str] = []
    if const_cols:
        exact_singularities.extend(f"Variância nula no treino: {c}" for c in const_cols)
    if identity_notes:
        exact_singularities.extend(f"Identidade matemática exata: {desc}" for desc in identity_notes)
    if unexpected_singular:
        exact_singularities.extend(
            f"Dependência linear numérica exata no recorte: {c}" for c in unexpected_singular
        )

    post_cols = tuple(str(c) for c in X_tr.columns if c not in known_prunable)
    if post_cols and n_rows > 0:
        post_rank, post_cond, _, _ = _design_rank_and_condition(X_tr[list(post_cols)])
    else:
        post_rank, post_cond = (1 if n_rows > 0 else 0), None

    post_df_res = int(n_rows - post_rank)
    post_is_full_rank = bool(post_cols and n_rows > 0 and post_rank == len(post_cols) + 1)
    post_ols_viable = bool(post_is_full_rank and post_df_res >= min_ols_df_res)
    ols_viable = bool(is_full_rank and df_res >= min_ols_df_res)

    mc_flags: list[str] = []
    if is_full_rank and cond_pre is not None and cond_pre > HIGH_CONDITION_THRESHOLD:
        mc_flags.append(
            f"Posto completo preservado, porém número de condição elevado (κ = {cond_pre:.2f} > {HIGH_CONDITION_THRESHOLD:.0f})."
        )
    elif post_is_full_rank and post_cond is not None and post_cond > HIGH_CONDITION_THRESHOLD:
        mc_flags.append(
            f"Após poda estrutural mínima, posto completo com κ = {post_cond:.2f} > {HIGH_CONDITION_THRESHOLD:.0f}."
        )

    infeas_reasons: list[str] = []
    if p_features == 0:
        infeas_reasons.append("Nenhum atributo elegível disponível.")
    elif not post_cols:
        infeas_reasons.append("Nenhum atributo restante após poda de variância nula e identidades lineares.")
    elif not post_is_full_rank:
        infeas_reasons.append(
            f"Singularidade numérica persistente após poda mínima (rank={post_rank} < {len(post_cols) + 1})."
        )
    elif post_df_res < min_ols_df_res:
        infeas_reasons.append(
            f"Graus de liberdade residuais insuficientes pós-poda (df_res={post_df_res} < {min_ols_df_res})."
        )

    return StructuralViabilityReport(
        scope_label=scope_label,
        n_rows=n_rows,
        p_features=p_features,
        constant_features=const_cols,
        known_linear_identities=identity_notes,
        exact_singularities=tuple(exact_singularities),
        high_multicollinearity_flags=tuple(mc_flags),
        rank_with_intercept=rank_pre,
        expected_full_rank=expected_full_rank,
        is_full_rank=is_full_rank,
        df_res=df_res,
        ols_viable=ols_viable,
        condition_number=cond_pre,
        condition_number_is_infinite=cond_inf_pre,
        infeasibility_reason=" ".join(infeas_reasons) if infeas_reasons else None,
        post_pruning_features=post_cols,
        post_pruning_rank=post_rank,
        post_pruning_df_res=post_df_res,
        post_pruning_ols_viable=post_ols_viable,
        post_pruning_condition_number=post_cond,
    )


def build_temporal_split_plan(
    X: pd.DataFrame,
    stable_ids: pd.DataFrame,
    target_dates: pd.Series,
    *,
    config: AnalysisConfig,
    n_raw: int,
    n_dropped_structural: int,
    temporal_source_map: dict[str, str],
) -> TemporalSplitPlan:
    """
    Constrói o particionamento cronológico 80/20 (ROUND_HALF_UP) e os 3 folds
    expansivos de desenvolvimento (bloco de validação = 9), avaliando a viabilidade
    estrutural estritamente dentro de cada subconjunto de treinamento.
    """
    n_usable = int(len(X))
    if n_usable < 2:
        return TemporalSplitPlan(
            n_raw=n_raw,
            n_dropped_structural=n_dropped_structural,
            n_usable=n_usable,
            rounding_rule="ROUND_HALF_UP",
            test_ratio=config.test_ratio,
            val_block_size=config.val_block_size,
            n_splits_requested=config.n_expanding_splits,
            n_splits_effective=0,
            dev_indices=(),
            test_indices=(),
            dev_game_ids=(),
            test_game_ids=(),
            dev_date_range=None,
            test_date_range=None,
            folds=(),
            available=False,
            unavailability_reason=f"Amostra útil insuficiente ({n_usable}) para divisão temporal.",
            dev_viability=None,
        )

    raw_test = Decimal(str(n_usable)) * Decimal(str(config.test_ratio))
    n_test = max(1, round_half_up(raw_test))
    n_dev = n_usable - n_test

    dev_idx = tuple(range(0, n_dev))
    test_idx = tuple(range(n_dev, n_usable))

    game_ids = [int(g) for g in stable_ids["GAME_ID"].tolist()]
    dates = [str(d) for d in target_dates.tolist()]

    dev_gids = tuple(game_ids[i] for i in dev_idx)
    test_gids = tuple(game_ids[i] for i in test_idx)
    dev_range = (dates[dev_idx[0]], dates[dev_idx[-1]]) if dev_idx else None
    test_range = (dates[test_idx[0]], dates[test_idx[-1]]) if test_idx else None

    k = config.n_expanding_splits
    b = config.val_block_size
    min_needed_dev = config.min_train_obs + k * b

    if n_dev < min_needed_dev:
        dev_viability = (
            assess_structural_viability(
                X.iloc[list(dev_idx)],
                scope_label="development_full",
                min_ols_df_res=config.min_ols_df_res,
                temporal_source_map=temporal_source_map,
            )
            if n_dev > 0
            else None
        )
        return TemporalSplitPlan(
            n_raw=n_raw,
            n_dropped_structural=n_dropped_structural,
            n_usable=n_usable,
            rounding_rule="ROUND_HALF_UP",
            test_ratio=config.test_ratio,
            val_block_size=b,
            n_splits_requested=k,
            n_splits_effective=0,
            dev_indices=dev_idx,
            test_indices=test_idx,
            dev_game_ids=dev_gids,
            test_game_ids=test_gids,
            dev_date_range=dev_range,
            test_date_range=test_range,
            folds=(),
            available=False,
            unavailability_reason=(
                f"Desenvolvimento insuficiente ({n_dev} jogos) para {k} folds com bloco val={b} "
                f"e treino mínimo de {config.min_train_obs} jogos (necessário >= {min_needed_dev})."
            ),
            dev_viability=dev_viability,
        )

    dev_viability = assess_structural_viability(
        X.iloc[list(dev_idx)],
        scope_label="development_full",
        min_ols_df_res=config.min_ols_df_res,
        temporal_source_map=temporal_source_map,
    )

    folds: list[FoldSplit] = []
    for fold_num in range(1, k + 1):
        val_start = n_dev - (k - fold_num + 1) * b
        val_end = val_start + b
        tr_idx = tuple(range(0, val_start))
        va_idx = tuple(range(val_start, val_end))
        fold_viab = assess_structural_viability(
            X.iloc[list(tr_idx)],
            scope_label=f"fold_{fold_num}_train",
            min_ols_df_res=config.min_ols_df_res,
            temporal_source_map=temporal_source_map,
        )
        folds.append(
            FoldSplit(
                fold=fold_num,
                train_indices=tr_idx,
                val_indices=va_idx,
                train_game_ids=tuple(game_ids[i] for i in tr_idx),
                val_game_ids=tuple(game_ids[i] for i in va_idx),
                train_date_range=(dates[tr_idx[0]], dates[tr_idx[-1]]),
                val_date_range=(dates[va_idx[0]], dates[va_idx[-1]]),
                n_train=len(tr_idx),
                n_val=len(va_idx),
                viability=fold_viab,
            )
        )

    return TemporalSplitPlan(
        n_raw=n_raw,
        n_dropped_structural=n_dropped_structural,
        n_usable=n_usable,
        rounding_rule="ROUND_HALF_UP",
        test_ratio=config.test_ratio,
        val_block_size=b,
        n_splits_requested=k,
        n_splits_effective=len(folds),
        dev_indices=dev_idx,
        test_indices=test_idx,
        dev_game_ids=dev_gids,
        test_game_ids=test_gids,
        dev_date_range=dev_range,
        test_date_range=test_range,
        folds=tuple(folds),
        available=True,
        unavailability_reason=None,
        dev_viability=dev_viability,
    )
