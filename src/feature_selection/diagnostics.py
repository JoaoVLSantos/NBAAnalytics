"""
diagnostics.py
==============
Infraestrutura compartilhada dos 12 diagnósticos obrigatórios do Projeto 3,
reutilizando serviços estatísticos dos Projetos 1 e 2 (`stats_metrics`,
`outlier_detection` e `missing_analysis`) exclusivamente no desenvolvimento ou treino
do fold (nunca na base inteira nem no teste reservado).

Diferencia explicitamente diagnósticos já disponíveis nesta etapa (`P3-E04`) de
diagnósticos dependentes de Random Forest / LASSO / estabilidade (`P3-E05`/`P3-E06`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.missing_analysis import missing_summary
from src.outlier_detection import analyze_ecod, analyze_iqr, analyze_modified_zscore, analyze_zscore
from src.stats_metrics import (
    calculate_univariate_stats,
    describe_skewness_direction_and_intensity,
    interpret_cv,
)

from ._method_common import extract_training_slice
from ._diagnostics_ml import build_ml_extended_payload
from .config import HIGH_CONDITION_THRESHOLD, VIF_MODERATE_THRESHOLD, VIF_SEVERE_THRESHOLD
from .contracts import MethodResult, PreparedFeatureSelectionData, deep_freeze_value
from .lasso import run_lasso_selection
from .mutual_information import run_mutual_information_selection
from .pearson import run_pearson_selection
from .random_forest import run_random_forest_selection
from .redundancy import analyze_predictor_redundancy
from .significance import run_significance_selection
from .spearman import run_spearman_selection
from .vif import run_vif_selection

VALID_DIAGNOSTIC_STATUSES: tuple[str, ...] = (
    "disponivel",
    "parcialmente_disponivel",
    "indisponivel",
    "pendente_etapa_posterior",
    "nao_aplicavel",
)


def _to_plain_json(obj: Any) -> Any:
    """Converte estruturas imutáveis e tipos NumPy para representação JSON-válida."""
    if isinstance(obj, Mapping):
        return {str(k): _to_plain_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_json(x) for x in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


@dataclass(frozen=True)
class DiagnosticItem:
    """Contrato individual de um dos 12 problemas obrigatórios do Projeto 3."""

    diagnostic_id: str
    number: int
    name: str
    description: str
    status: str
    affected_attributes: tuple[str, ...]
    mathematical_criterion: str
    observed_result: Mapping[str, Any]
    treatment: str
    justification: str
    limitations: tuple[str, ...]
    responsible_stage: str

    def to_dict(self) -> dict[str, Any]:
        return _to_plain_json(
            {
                "diagnostic_id": self.diagnostic_id,
                "number": self.number,
                "name": self.name,
                "description": self.description,
                "status": self.status,
                "affected_attributes": list(self.affected_attributes),
                "mathematical_criterion": self.mathematical_criterion,
                "observed_result": self.observed_result,
                "treatment": self.treatment,
                "justification": self.justification,
                "limitations": list(self.limitations),
                "responsible_stage": self.responsible_stage,
            }
        )


@dataclass(frozen=True)
class DiagnosticsBundle:
    """Pacote completo imutável dos 12 diagnósticos e auditoria univariada no recorte."""

    data_scope_label: str
    n_obs: int
    p_eligible: int
    items: tuple[DiagnosticItem, ...]
    univariate_profile: tuple[Mapping[str, Any], ...]
    redundancy_summary: Mapping[str, Any]
    overall_warnings: tuple[str, ...]

    def get(self, number_or_id: int | str) -> DiagnosticItem:
        for item in self.items:
            if item.number == number_or_id or item.diagnostic_id == number_or_id:
                return item
        raise KeyError(f"Diagnóstico não encontrado: {number_or_id}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_scope_label": self.data_scope_label,
            "n_obs": self.n_obs,
            "p_eligible": self.p_eligible,
            "items": [it.to_dict() for it in self.items],
            "univariate_profile": _to_plain_json(self.univariate_profile),
            "redundancy_summary": _to_plain_json(self.redundancy_summary),
            "overall_warnings": list(self.overall_warnings),
        }


def run_feature_diagnostics(
    prepared: PreparedFeatureSelectionData,
    *,
    data_split: str = "dev",
    fold: int | None = None,
    vif_result: MethodResult | None = None,
    mi_result: MethodResult | None = None,
    pearson_result: MethodResult | None = None,
    spearman_result: MethodResult | None = None,
    significance_result: MethodResult | None = None,
    rf_result: MethodResult | None = None,
    lasso_result: MethodResult | None = None,
    include_ml: bool = False,
) -> DiagnosticsBundle:
    """Executa os 12 diagnósticos obrigatórios exclusivamente sobre dev ou fold de treino."""
    sl = extract_training_slice(prepared, data_split=data_split, fold=fold)

    vif_res = vif_result or run_vif_selection(prepared, data_split=data_split, fold=fold)
    mi_res = mi_result or run_mutual_information_selection(prepared, data_split=data_split, fold=fold)
    p_res = pearson_result or run_pearson_selection(prepared, data_split=data_split, fold=fold)
    s_res = spearman_result or run_spearman_selection(prepared, data_split=data_split, fold=fold)
    ols_res = significance_result or run_significance_selection(prepared, data_split=data_split, fold=fold)

    use_ml = bool(include_ml or rf_result is not None or lasso_result is not None)
    rf_res = rf_result if rf_result is not None else (run_random_forest_selection(prepared, data_split=data_split, fold=fold) if use_ml else None)
    lasso_res = lasso_result if lasso_result is not None else (run_lasso_selection(prepared, data_split=data_split, fold=fold) if use_ml else None)

    redundancy = analyze_predictor_redundancy(
        prepared, data_split=data_split, fold=fold, vif_result=vif_res
    )

    n_obs, p_elig = sl.X.shape
    target_name = prepared.effective_config.target
    train_df = pd.concat([sl.X, sl.y.rename(target_name)], axis=1)

    # Reutiliza Serviços P1/P2 exclusivamente no recorte de treino
    miss_df = missing_summary(train_df)
    n_missing_cells = int(miss_df["missing"].sum())

    uni_profiles: list[dict[str, Any]] = []
    zero_var_cols: list[str] = []
    iqr_zero_nonconst_cols: list[str] = []
    skewed_cols: list[str] = []
    scale_stds: list[tuple[str, float]] = []
    outlier_cols: list[str] = []
    zero_rate_high: list[str] = []

    for col in sl.X.columns:
        s_col = sl.X[col]
        u = calculate_univariate_stats(s_col, iqr_k=1.5)
        raw_u = u.get("raw", {})
        std_val = raw_u.get("std")
        iqr_val = raw_u.get("iqr")
        skew_val = raw_u.get("skewness")
        cv_val = raw_u.get("cv_pct")
        iqr_out = analyze_iqr(train_df, str(col), k=1.5)
        z_out = analyze_zscore(train_df, str(col))
        mz_out = analyze_modified_zscore(train_df, str(col))

        zero_frac = float((s_col.to_numpy(dtype=float) == 0.0).mean()) if n_obs > 0 else 0.0
        is_const = bool(std_val is None or std_val <= 1e-12)
        is_iqr_zero_nonconst = bool((not is_const) and iqr_val is not None and float(iqr_val) <= 1e-12)

        if is_const:
            zero_var_cols.append(str(col))
        else:
            scale_stds.append((str(col), float(std_val)))
        if is_iqr_zero_nonconst:
            iqr_zero_nonconst_cols.append(str(col))
        if skew_val is not None and abs(float(skew_val)) >= 1.0:
            skewed_cols.append(str(col))
        if (iqr_out.get("n_outliers") or 0) > 0 or (z_out.get("n_outliers") or 0) > 0:
            outlier_cols.append(str(col))
        if zero_frac >= 0.50:
            zero_rate_high.append(str(col))

        skew_info = describe_skewness_direction_and_intensity(skew_val)
        uni_profiles.append({
            "feature": str(col),
            "n": u.get("n", 0),
            "std": std_val,
            "variance": raw_u.get("variance"),
            "cv_pct": cv_val,
            "cv_label": interpret_cv(cv_val),
            "iqr": iqr_val,
            "iqr_zero": bool(u.get("iqr_zero", False)),
            "is_constant": is_const,
            "is_iqr_zero_nonconst": is_iqr_zero_nonconst,
            "zero_fraction": zero_frac,
            "skewness": skew_val,
            "skew_direction": skew_info["direction"],
            "skew_intensity": skew_info["intensity"],
            "n_outliers_iqr": int(iqr_out.get("n_outliers", 0) or 0),
            "n_outliers_zscore": int(z_out.get("n_outliers", 0) or 0),
            "n_outliers_mad": int(mz_out.get("n_outliers", 0) or 0) if mz_out.get("applicable") else None,
        })

    nonconst_cols = [c for c, _ in scale_stds]
    ecod_out = analyze_ecod(sl.X, nonconst_cols, contamination=0.05) if len(nonconst_cols) >= 1 and n_obs >= 3 else {"applicable": False}

    vif_ev = dict(vif_res.interpretation_evidence)
    ba = redundancy["structural_before_after"]
    vif_post_rows = vif_ev.get("post_treatment", []) if vif_res.applicable else []
    mc_affected = tuple(
        r["feature"] for r in vif_post_rows
        if r.get("vif_is_infinite") or (r.get("vif") is not None and float(r["vif"]) > VIF_MODERATE_THRESHOLD)
    )
    red_affected = tuple(sorted({
        *ba.get("pruned_features", []),
        *(p["feature_a"] for p in redundancy["high_corr_pairs"]),
        *(p["feature_b"] for p in redundancy["high_corr_pairs"]),
        *(r["feature"] for r in prepared.redundancy_flagged_features),
    }))

    std_vals = [s for _, s in scale_stds]
    scale_ratio = float(max(std_vals) / min(std_vals)) if std_vals and min(std_vals) > 1e-12 else None

    reg_sum = dict(ols_res.interpretation_evidence.get("regression_summary", {}))
    n_over_p = float(n_obs) / float(max(p_elig, 1))
    dates_span = prepared.splits.dev_date_range if data_split == "dev" else (
        prepared.splits.folds[int(fold) - 1].train_date_range if fold else None
    )

    p_scores = dict(p_res.original_scores) if p_res.applicable else {}
    s_scores = dict(s_res.original_scores) if s_res.applicable else {}
    top_gap_ps = [
        {"feature": f, "r": p_scores[f], "rho": s_scores[f], "abs_diff": abs(abs(p_scores[f]) - abs(s_scores[f]))}
        for f in p_scores if f in s_scores and p_scores[f] is not None and s_scores[f] is not None
    ]
    top_gap_ps.sort(key=lambda d: d["abs_diff"], reverse=True)

    bh_sig = {e.feature for e in ols_res.full_ranking if e.selection_status == "selected"} if ols_res.applicable else set()
    p_nom_sig = {e.feature for e in p_res.full_ranking if e.p_raw is not None and e.p_raw < 0.05} if p_res.applicable else set()
    mi_zero_cols = [e.feature for e in mi_res.full_ranking if e.extra.get("mi_is_zero")] if mi_res.applicable else []
    weak_cols = tuple(c for c in sl.X.columns if c not in bh_sig and c not in p_nom_sig)
    ml_ext = build_ml_extended_payload(
        prepared, data_split=data_split, rf_res=rf_res, lasso_res=lasso_res,
        base_weak_cols=weak_cols, collect_fold_snapshot=use_ml,
    )

    items = (
        DiagnosticItem(
            diagnostic_id="P3-DIAG-001", number=1, name="Multicolinearidade",
            description="Dependência linear múltipla entre preditores avaliada antes e depois da poda estrutural mínima.",
            status="disponivel" if vif_res.applicable else "indisponivel",
            affected_attributes=mc_affected,
            mathematical_criterion=f"VIF > {VIF_MODERATE_THRESHOLD:.0f} (moderado), VIF > {VIF_SEVERE_THRESHOLD:.0f} (severo), VIF = ∞ (1 − R² <= 1e-8) e κ > {HIGH_CONDITION_THRESHOLD:.0f}.",
            observed_result={
                "vif_infinite_pre": vif_ev.get("pre_treatment_infinite_features", []),
                "vif_infinite_post": vif_ev.get("n_vif_infinite_post"),
                "n_vif_gt_5": vif_ev.get("n_vif_gt_5"),
                "n_vif_gt_10": vif_ev.get("n_vif_gt_10"),
                "condition_number_pre": ba.get("condition_number_pre"),
                "condition_number_post": ba.get("condition_number_post"),
                "rank_pre": ba.get("rank_pre"), "rank_post": ba.get("rank_post"),
            },
            treatment="Preserva diagnóstico pré-tratamento com VIF=∞; remove em modelos lineares apenas constantes e identidades exatas (sem corte cego por VIF=5 ou 10).",
            justification="Evita singularidade em OLS/VIF preservando atributos informativos ainda que colineares.",
            limitations=("VIF mede apenas relação linear entre X e depende do subconjunto incluído.",),
            responsible_stage="P3-E04 (concluído no núcleo)",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-002", number=2, name="Redundância de Variáveis",
            description="Pares altamente correlacionados, identidades lineares exatas, razões volume×eficiência e reconstruções aproximadas.",
            status="disponivel",
            affected_attributes=red_affected,
            mathematical_criterion="|r| >= 0,85 ou |ρ| >= 0,85 entre preditores, identidades REB/PTS e erro de reconstrução PTS ≈ 2·FGA·FG_PCT + ...",
            observed_result={
                "high_corr_pairs_count": len(redundancy["high_corr_pairs"]),
                "top_high_corr_pairs": redundancy["high_corr_pairs"][:5],
                "exact_linear_checks": redundancy["exact_linear_checks"],
                "approx_pts_reconstruction": redundancy["approx_pts_reconstruction"],
            },
            treatment="Sinaliza grupos redundantes; separa explicitamente redundância histórica em Escopo B de vazamento contemporâneo no Escopo A.",
            justification="Evita remoção indevida de histórico legítimo e esclarece dupla contagem em OLS/LASSO/RF.",
            limitations=("Correlação pareada não esgota combinações lineares de 3+ colunas, complementadas pelo VIF.",),
            responsible_stage="P3-E04 (concluído no núcleo)",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-003", number=3, name="Data Leakage",
            description="Auditoria causal por escopo/alvo, bloqueio pós-jogo, causalidade temporal s < t e sensibilidade a MIN.",
            status="disponivel",
            affected_attributes=tuple(r["feature"] for r in prepared.excluded_features if r.get("category") in ("data_leakage", "alvo_ou_reconstrucao")),
            mathematical_criterion="Escopo B: s < t estrito por equipe; Escopo A: exclusão de Y_t e reconstrutores; bloco intra-dia em datas iguais.",
            observed_result={
                "scope": prepared.effective_config.scope,
                "n_excluded_rules": len(prepared.excluded_features),
                "ambiguous_intraday_dropped": prepared.ambiguous_intraday_dropped,
                "heldout_test_isolated": True,
                "min_unit_leverage_sensitivity": redundancy["min_unit_leverage_sensitivity"],
            },
            treatment="Exclusão estrutural prévia conforme escopo e alvo; teste reservado bloqueado em todas as funções de seleção/diagnóstico.",
            justification="Impede métricas artificialmente infladas por informação do futuro ou reconstrução do alvo na mesma partida.",
            limitations=("Não há dados externos de lesões/titulares pré-jogo no dataset atual.",),
            responsible_stage="P3-E02 / P3-E04 (concluído no núcleo)",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-004", number=4, name="Overfitting",
            description="Risco de sobreajuste (n/p, df_res e diferença de erros treino vs. validação por fold).",
            status="parcialmente_disponivel",
            affected_attributes=(),
            mathematical_criterion="Alerta se n/p < 3,0; compara MAE/RMSE/R² treino vs. validação e baselines temporais (sem teste reservado).",
            observed_result={
                "n_obs": n_obs, "p_eligible": p_elig, "n_over_p": round(n_over_p, 3),
                "low_n_over_p_alert": bool(n_over_p < 3.0),
                "df_res_ols": reg_sum.get("df_res"),
                "r2_ols": reg_sum.get("r2"), "r2_adj_ols": reg_sum.get("r2_adj"),
                "ml_overfitting_summary": ml_ext["overfit"],
            },
            treatment="Monitora n/p, df_res e diferenças treino/validação em RF e LASSO; validação no teste reservado ocorre em P3-E06.",
            justification="R² alto no treino não comprova capacidade preditiva e nem toda diferença de erro implica overfitting sem baseline causal.",
            limitations=("Métricas nos folds de ajuste são exploratórias; comparação out-of-sample independente pertence à P3-E06.",),
            responsible_stage="P3-E05 / P3-E06",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-005", number=5, name="Variáveis Irrelevantes",
            description="Exclusão de IDs/textos e sinalização por significância, MI = 0, LASSO = 0, MDI = 0 e Permutation <= 0.",
            status="disponivel" if (rf_res is not None and lasso_res is not None) else "parcialmente_disponivel",
            affected_attributes=ml_ext["merged_weak_cols"] if ml_ext["ml_active"] else weak_cols,
            mathematical_criterion="IDs removidos; sinaliza BH p >= 0,05, MI = 0, |β_LASSO| = 0, MDI = 0 ou Permutation MAE <= 0.",
            observed_result={
                "excluded_identifiers_count": sum(1 for r in prepared.excluded_features if "identificador" in str(r.get("category", ""))),
                "weak_linear_and_bh_cols": list(weak_cols),
                "mi_zero_features": mi_zero_cols,
                **ml_ext["irrel"],
            },
            treatment="Mantém sinalização multi-critério sem excluir atributos por critério isolado; coef=0 no LASSO ou Perm<=0 não prova irrelevância universal.",
            justification="Previsores não lineares ou colineares podem zerar em um método específico (ex.: LASSO/MDI) e ainda importar em outro.",
            limitations=("Consolidação em ranking híbrido e estabilidade entre folds ocorrerá em P3-E06.",),
            responsible_stage="P3-E05 (núcleo) / P3-E06",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-006", number=6, name="Baixa Variabilidade",
            description="Separação rigorosa entre atributo constante (std == 0) e mediana concentrada com IQR == 0 (ex.: MIN com jogos OT).",
            status="disponivel",
            affected_attributes=tuple(sorted(set([*zero_var_cols, *iqr_zero_nonconst_cols, *zero_rate_high]))),
            mathematical_criterion="std <= 1e-12 (constante); IQR == 0 com std > 0; fração de zeros >= 50% (reutilizando `calculate_univariate_stats`).",
            observed_result={
                "constant_features": zero_var_cols,
                "iqr_zero_but_nonconstant": iqr_zero_nonconst_cols,
                "high_zero_fraction_features": zero_rate_high,
            },
            treatment="Poda exclusivamente colunas constantes no treino correspondente; preserva IQR == 0 não constante com alerta.",
            justification="Constantes geram divisão por zero e singularidade com o intercepto; IQR == 0 em MIN não implica variância nula.",
            limitations=("Atributo quase constante com 1 único jogo OT pode induzir alavancagem unitária h_ii = 1 em HC3.",),
            responsible_stage="P3-E02 / P3-E04 (concluído no núcleo)",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-007", number=7, name="Outliers",
            description="Detecção univariada (IQR, Z-Score, MAD) e multivariada (ECOD) preservando desempenhos esportivos legítimos.",
            status="disponivel",
            affected_attributes=tuple(outlier_cols),
            mathematical_criterion="IQR (k=1,5), |Z| > 3,0, |M_MAD| > 3,5 e ECOD 5%; confronto descritivo Pearson vs. Spearman no mesmo treino.",
            observed_result={
                "features_with_iqr_or_z_outliers": outlier_cols,
                "ecod_applicable": bool(ecod_out.get("applicable")),
                "ecod_n_outliers": int(ecod_out.get("n_outliers", 0) or 0) if ecod_out.get("applicable") else None,
                "largest_pearson_vs_spearman_gaps": top_gap_ps[:5],
                "auto_removed_outliers": 0,
            },
            treatment="Nenhum outlier esportivo legítimo (ex.: prorrogações ou atuações atípicas) é removido automaticamente; compara métodos lineares vs. robustos por postos.",
            justification="Descartar jogos extremos válidos enviesaria a variabilidade real da equipe na NBA.",
            limitations=("Amostras pequenas mantêm sensibilidade de OLS clássico e Pearson a pontos extremos.",),
            responsible_stage="P3-E04 (concluído no núcleo)",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-008", number=8, name="Dados Ausentes",
            description="Auditoria de completude no recorte de treino (`missing_summary`) e registro de perdas estruturais de janelas/bloqueio intra-dia.",
            status="disponivel",
            affected_attributes=tuple(miss_df.index[miss_df["missing"] > 0].tolist()),
            mathematical_criterion="Contagem de NaNs na matriz pronta + contabilização explícita de descartes estruturais iniciais sem imputação.",
            observed_result={
                "missing_cells_in_prepared_split": n_missing_cells,
                "n_raw_team": prepared.splits.n_raw,
                "n_dropped_structural": prepared.splits.n_dropped_structural,
                "ambiguous_intraday_dropped": prepared.ambiguous_intraday_dropped,
            },
            treatment="Exclusão apenas das perdas estruturais de lag/janela ou ordem intra-dia desconhecida, sem imputação artificial por zero ou média.",
            justification="Imputar janelas iniciais contaminaria covariâncias, médias móveis e correlações seriais.",
            limitations=("Reduz a amostra útil inicial em 1, 3 ou 5 partidas por equipe.",),
            responsible_stage="P3-E02 / P3-E04 (concluído no núcleo)",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-009", number=9, name="Distribuições Assimétricas",
            description="Assimetria amostral G₁ (Fisher-Pearson ajustada via `calculate_univariate_stats`) das preditoras e do alvo.",
            status="disponivel",
            affected_attributes=tuple(skewed_cols),
            mathematical_criterion="Critério de Bulmer: |G₁| < 0,5 (simétrica), 0,5 <= |G₁| < 1,0 (moderada), |G₁| >= 1,0 (assimetria forte).",
            observed_result={
                "strong_skew_features": skewed_cols,
                "target_skewness": calculate_univariate_stats(sl.y).get("skewness"),
            },
            treatment="Reporta assimetria forte e orienta confrontar Pearson/OLS vs. Spearman/MI sem transformar escalas arbitrariamente.",
            justification="Variáveis de baixa contagem (BLK, STL) e minutos OT (MIN) têm caudas assimétricas que distorcem correlações paramétricas.",
            limitations=("G₁ é sensível a pontos extremos em n ≈ 30–60.",),
            responsible_stage="P3-E04 (concluído no núcleo)",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-010", number=10, name="Instabilidade das Variáveis",
            description="Sensibilidade da seleção entre folds expansivos (rankings individuais por fold preparados para P3-E06).",
            status="pendente_etapa_posterior",
            affected_attributes=(),
            mathematical_criterion="Frequência Top-K, Jaccard e Spearman entre postos dos 3 folds expansivos (cálculo consolidado na P3-E06).",
            observed_result={
                "n_expanding_folds_available": prepared.splits.n_splits_effective,
                "stability_computed": False,
                "fold_rankings_snapshot": ml_ext["fold_rankings_snapshot"],
            },
            treatment="Disponibiliza os rankings de cada treinamento temporal nesta etapa; agregação Jaccard/Spearman fica para stability.py (P3-E06).",
            justification="Evita antecipar a consolidação de estabilidade antes de construir o módulo dedicado na P3-E06.",
            limitations=("Métricas consolidadas de estabilidade aguardam a etapa P3-E06.",),
            responsible_stage="P3-E06",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-011", number=11, name="Variáveis com Escalas Diferentes",
            description="Heterogeneidade de desvios padrão e isolamento do StandardScaler no LASSO por fold.",
            status="disponivel" if ml_ext["scaler_ev"].get("available") else "parcialmente_disponivel",
            affected_attributes=tuple(nonconst_cols) if (scale_ratio is not None and scale_ratio > 10.0) else (),
            mathematical_criterion="Alerta se max(s_j)/min(s_j) > 10 no treino; StandardScaler ajustado exclusivamente em cada fold no LASSO.",
            observed_result={
                "std_min": min(std_vals) if std_vals else None,
                "std_max": max(std_vals) if std_vals else None,
                "scale_ratio_max_min": scale_ratio,
                "heterogeneous_scales_flag": bool(scale_ratio is not None and scale_ratio > 10.0),
                "ols_beta_std_x_active": bool(ols_res.applicable),
                "lasso_scaler_evidence": ml_ext["scaler_ev"],
            },
            treatment="OLS expõe `beta_std_x`; LASSO executa `Pipeline(StandardScaler, Lasso)` com scaler ajustado apenas no treino de cada divisão.",
            justification="Previne viés de penalidade L1 e vazamento de médias/desvios futuros durante o GridSearchCV temporal.",
            limitations=("Escalonamento não elimina diferenças conceituais de unidade na interpretação original.",),
            responsible_stage="P3-E05 (concluído no núcleo)" if ml_ext["scaler_ev"].get("available") else "P3-E05",
        ),
        DiagnosticItem(
            diagnostic_id="P3-DIAG-012", number=12, name="Viés de Seleção",
            description="Auditoria da janela parcial, n reduzido, seleção de hiperparâmetros e ausência multi-temporada.",
            status="parcialmente_disponivel",
            affected_attributes=(),
            mathematical_criterion="Isolamento de `test_indices`, tuning interno no dev e registro de limitações de temporada única.",
            observed_result={
                "train_date_range": dates_span, "heldout_test_isolated": True,
                "n_usable_vs_raw": f"{prepared.splits.n_usable}/{prepared.splits.n_raw}",
                "alpha_tuned_in_dev": bool(lasso_res is not None and lasso_res.applicable),
                "selection_bias_eliminated": False,
                "out_of_sample_protocol_pending": True,
            },
            treatment="Bloqueia o teste reservado em toda seleção/tuning (alpha, RF); jamais declara eliminação do viés em temporada única.",
            justification="Reduz otimismo de ajuste sem substituir validação externa em múltiplas temporadas e jogos futuros.",
            limitations=("Cobre temporada regular parcial (out/2025–mar/2026) com amostragem reduzida por time e seleção de HPs intra-dev.",),
            responsible_stage="P3-E06 / P3-E08",
        ),
    )

    warnings_all = list(dict.fromkeys([
        *sl.base_warnings, *vif_res.warnings, *mi_res.warnings,
        *(rf_res.warnings if rf_res is not None else ()),
        *(lasso_res.warnings if lasso_res is not None else ()),
    ]))

    return DiagnosticsBundle(
        data_scope_label=sl.scope_label,
        n_obs=int(n_obs),
        p_eligible=int(p_elig),
        items=items,
        univariate_profile=tuple(deep_freeze_value(r) for r in uni_profiles),
        redundancy_summary=deep_freeze_value(redundancy),
        overall_warnings=tuple(warnings_all),
    )
