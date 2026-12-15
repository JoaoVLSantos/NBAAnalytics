"""
routes/p3_helpers.py
====================
Utilitários de roteamento, metadados dos 12 submenus, validação de parâmetros
e formatação PT-BR para o Projeto 3 (sem lógica estatística nas rotas).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlencode

import numpy as np

from src.data_prep import DATA_DICTIONARY
from src.feature_selection.config import (
    DEFAULT_FEATURE_POOL,
    DEFAULT_SCOPE,
    P3_ALL_METHODS,
    P3_COMPLEMENTARY_TARGETS,
    P3_HIGHLIGHT_TARGETS,
    P3_METHOD_LABELS,
    P3_QUANTITATIVE_TARGETS,
    TEMPORAL_TRANSFORM_SPECS,
    VALID_FEATURE_POOLS,
    VALID_SCOPES,
    VALID_TEMPORAL_TRANSFORMS_BY_SCOPE,
    build_analysis_config,
)

P3_METHOD_META: dict[str, dict[str, Any]] = {
    "pearson": {
        "method": "pearson",
        "slug": "pearson",
        "title": "Correlação de Pearson",
        "eyebrow": "Técnica 1 de 7 · Filtro Linear",
        "formula": r"\[r_j = \frac{\sum_{i=1}^{n}(x_{ij}-\bar{x}_j)(y_i-\bar{y})}{\sqrt{\sum_{i=1}^{n}(x_{ij}-\bar{x}_j)^2\sum_{i=1}^{n}(y_i-\bar{y})^2}}\]",
        "objective": "Mede direção (+/−) e intensidade da relação linear na média entre cada atributo e o alvo Y; ordenação por |r_j| decrescente.",
        "metric_header": "Pearson r",
        "companion_title": "Dispersão no Desenvolvimento (Top Atributos vs. Alvo)",
    },
    "spearman": {
        "method": "spearman",
        "slug": "spearman",
        "title": "Correlação de Spearman",
        "eyebrow": "Técnica 2 de 7 · Filtro Não Paramétrico Monotônico",
        "formula": r"\[\rho_j = \operatorname{Pearson}\bigl(\operatorname{rg}(X_j),\,\operatorname{rg}(Y)\bigr) \quad \text{(empates por posto médio)}\]",
        "objective": "Avalia associações monotônicas sobre postos sem exigir linearidade, contrastada com Pearson nas mesmas observações.",
        "metric_header": "Spearman ρ",
        "companion_title": "Comparação Pareada: |ρ| Spearman vs. |r| Pearson",
    },
    "significancia": {
        "method": "significance",
        "slug": "significancia",
        "title": "Significância Estatística (OLS)",
        "eyebrow": "Técnica 3 de 7 · Inferência Condicional Multivariada",
        "formula": r"\[t_j = \frac{\hat{\beta}_j}{\operatorname{EP}_{\text{HC3}}(\hat{\beta}_j)}, \quad \hat{\Omega}_{\text{HC3}} = \operatorname{diag}\!\left(\frac{e_i^2}{(1-h_{ii})^2}\right), \quad df_{\text{res}} = n - \operatorname{rank}([\mathbf{1},\mathbf{X}])\]",
        "objective": "Infere a contribuição condicional de cada atributo mantendo os demais no modelo OLS via HC3 + correção Benjamini-Hochberg (FDR) e Holm (FWER).",
        "metric_header": "β (X std)",
        "companion_title": "Incerteza OLS: EP Clássico vs. HC3 (Principal) vs. HAC (Sensibilidade)",
    },
    "vif": {
        "method": "vif",
        "slug": "vif",
        "title": "VIF (Multicolinearidade)",
        "eyebrow": "Técnica 4 de 7 · Diagnóstico Estrutural entre Preditores",
        "formula": r"\[R_j^2 = 1 - \frac{\text{RSS}_j}{\text{TSS}_j}, \quad \text{Tolerância}_j = 1 - R_j^2, \quad \text{VIF}_j = \frac{1}{1 - R_j^2}\]",
        "objective": "Quantifica inflação da variância causada por dependência linear entre preditores X (ordem principal crescente = menor redundância; diagnóstico decrescente = ∞ primeiro).",
        "metric_header": "VIF pós-poda",
        "companion_title": "VIF Pré-Tratamento vs. Pós-Poda Mínima (Preservando ∞)",
    },
    "mutual-information": {
        "method": "mutual_information",
        "slug": "mutual-information",
        "title": "Mutual Information",
        "eyebrow": "Técnica 5 de 7 · Teoria da Informação Não Linear",
        "formula": r"\[I(X_j;Y) = \iint p(x_j,y)\log\frac{p(x_j,y)}{p(x_j)p(y)}\,dx_j\,dy \quad (\text{nats } \ge 0)\]",
        "objective": "Detecta dependências lineares e não lineares (ex.: relações quadráticas ou de limiar) em nats por estimadores k-NN (KSG/Ross).",
        "metric_header": "MI (nats)",
        "companion_title": "Informação Mútua (nats) vs. Correlação Linear |r| (Pearson)",
    },
    "random-forest": {
        "method": "random_forest",
        "slug": "random-forest",
        "title": "Random Forest Feature Importance",
        "eyebrow": "Técnica 6 de 7 · Embutido em Árvores de Regressão",
        "formula": r"\[\operatorname{Imp}_j = \frac{1}{B}\sum_{b=1}^{B}\sum_{t \in T_b:\,v(t)=j}\frac{n_t}{n_b}\Delta\operatorname{MSE}_t, \quad \sum_{j=1}^{p}\operatorname{Imp}_j = 1\]",
        "objective": "Captura não linearidades e interações ortogonais via MDI conservador (B=200, max_depth=4, min_samples_leaf=5), com Permutation Importance complementar sob demanda.",
        "metric_header": "MDI (soma = 1)",
        "companion_title": "Desempenho nos Folds de Desenvolvimento / Permutation Importance",
    },
    "lasso": {
        "method": "lasso",
        "slug": "lasso",
        "title": "Regressão LASSO (L1)",
        "eyebrow": "Técnica 7 de 7 · Seleção Linear Esparsa L1",
        "formula": r"\[\min_{\beta_0,\beta}\left[\frac{1}{2n}\sum_{i=1}^{n}\left(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij}^{\text{std}}\right)^2 + \alpha\sum_{j=1}^{p}|\beta_j|\right]\]",
        "objective": "Encolhe coeficientes irrelevantes ou redundantes exatamente a zero ajustando StandardScaler e α por MAE em GridSearchCV temporal intra-fold.",
        "metric_header": "Coef. L1 β(X_std)",
        "companion_title": "Curva de Validação Temporal (MAE ± DP vs. log₁₀(α))",
    },
}

P3_SUBMENU_ITEMS: tuple[dict[str, Any], ...] = (
    {"id": "overview", "endpoint": "projeto3_overview", "kwargs": {}, "label": "Visão Geral", "icon": "bi-grid-1x2"},
    {"id": "prep", "endpoint": "projeto3_preparacao", "kwargs": {}, "label": "Preparação dos Atributos", "icon": "bi-sliders"},
    {"id": "pearson", "endpoint": "projeto3_metodo", "kwargs": {"method_slug": "pearson"}, "label": "Correlação de Pearson", "icon": "bi-graph-up-arrow", "divider_before": True},
    {"id": "spearman", "endpoint": "projeto3_metodo", "kwargs": {"method_slug": "spearman"}, "label": "Correlação de Spearman", "icon": "bi-sort-numeric-down"},
    {"id": "significancia", "endpoint": "projeto3_metodo", "kwargs": {"method_slug": "significancia"}, "label": "Significância Estatística", "icon": "bi-calculator"},
    {"id": "vif", "endpoint": "projeto3_metodo", "kwargs": {"method_slug": "vif"}, "label": "VIF (Multicolinearidade)", "icon": "bi-diagram-2"},
    {"id": "mutual-information", "endpoint": "projeto3_metodo", "kwargs": {"method_slug": "mutual-information"}, "label": "Mutual Information", "icon": "bi-bezier2"},
    {"id": "random-forest", "endpoint": "projeto3_metodo", "kwargs": {"method_slug": "random-forest"}, "label": "Random Forest", "icon": "bi-tree"},
    {"id": "lasso", "endpoint": "projeto3_metodo", "kwargs": {"method_slug": "lasso"}, "label": "LASSO Regression", "icon": "bi-funnel"},
    {"id": "hybrid", "endpoint": "projeto3_hibrido", "kwargs": {}, "label": "Ranking Híbrido & Comparação", "icon": "bi-trophy", "divider_before": True},
    {"id": "diagnostics", "endpoint": "projeto3_diagnosticos", "kwargs": {}, "label": "Diagnósticos & Estabilidade", "icon": "bi-shield-check"},
    {"id": "theory", "endpoint": "projeto3_teoria", "kwargs": {}, "label": "Fundamentação Teórica", "icon": "bi-journal-richtext"},
)


@dataclass(frozen=True)
class FSRequestState:
    """Parâmetros validados compartilhados pelas páginas do Projeto 3."""

    team: str
    target: str
    scope: str
    temporal_transform: str
    feature_pool: str
    align_common_dates: bool
    display_top_k: int | None
    selected_methods: tuple[str, ...]
    include_vif: bool
    compute_permutation: bool
    run_stability: bool
    run_selection_eval: bool
    diag_mode: str
    mi_k: int
    mi_strategy: str
    param_warnings: tuple[str, ...]

    @property
    def top_k_str(self) -> str:
        return str(self.display_top_k) if self.display_top_k in (3, 5, 10) else "all"

    @property
    def query_string(self) -> str:
        params: dict[str, Any] = {
            "team": self.team,
            "target": self.target,
            "scope": self.scope,
            "tf": self.temporal_transform,
            "pool": self.feature_pool,
            "top_k": self.top_k_str,
        }
        if self.align_common_dates:
            params["align_common"] = "1"
        return "?" + urlencode(params)


def parse_fs_params(raw_params: Mapping[str, Any], all_teams: list[str]) -> FSRequestState:
    """Valida parâmetros HTTP (GET/POST) com fallbacks defensivos sem lógica estatística."""
    warnings_out: list[str] = []
    team_in = str(raw_params.get("team", "BOS")).strip().upper()
    team = team_in if team_in in all_teams else ("BOS" if "BOS" in all_teams else all_teams[0])
    if team_in and team_in not in all_teams:
        warnings_out.append(f"Equipe solicitada '{team_in}' inválida; exibindo '{team}'.")

    target_in = str(raw_params.get("target", "PTS")).strip().upper()
    target = target_in if target_in in P3_QUANTITATIVE_TARGETS else "PTS"
    if target_in and target_in not in P3_QUANTITATIVE_TARGETS:
        warnings_out.append(f"Alvo '{target_in}' inválido; exibindo 'PTS'.")

    scope_in = str(raw_params.get("scope", DEFAULT_SCOPE)).strip().lower()
    scope = scope_in if scope_in in VALID_SCOPES else DEFAULT_SCOPE
    if scope_in and scope_in not in VALID_SCOPES:
        warnings_out.append(f"Escopo '{scope_in}' inválido; revertido para '{DEFAULT_SCOPE}'.")

    tf_raw = str(raw_params.get("tf") or raw_params.get("temporal_transform") or "").strip().lower()
    if scope == "contemporaneo":
        if tf_raw and tf_raw not in ("none", ""):
            warnings_out.append("No Escopo Contemporâneo (mesma partida), defasagens MA/Lag são desabilitadas ('none').")
        tf = "none"
    else:
        allowed_tfs = VALID_TEMPORAL_TRANSFORMS_BY_SCOPE["temporal"]
        if tf_raw in allowed_tfs:
            tf = tf_raw
        else:
            if tf_raw and tf_raw != "none":
                warnings_out.append(f"Transformação '{tf_raw}' inválida para Escopo Temporal; usando 'ma5'.")
            tf = "ma5"

    pool_in = str(raw_params.get("pool") or raw_params.get("feature_pool") or DEFAULT_FEATURE_POOL).strip().lower()
    pool = pool_in if pool_in in VALID_FEATURE_POOLS else DEFAULT_FEATURE_POOL
    if pool_in and pool_in not in VALID_FEATURE_POOLS:
        warnings_out.append(f"Conjunto '{pool_in}' inválido; revertido para '{DEFAULT_FEATURE_POOL}'.")

    align_common = str(raw_params.get("align_common", "0")).strip().lower() in ("1", "true", "on", "sim")
    top_k_raw = str(raw_params.get("top_k", "all")).strip().lower()
    display_top_k = int(top_k_raw) if top_k_raw in ("3", "5", "10") else None

    # Métodos selecionados no Híbrido (VIF opcional desligado por padrão)
    if hasattr(raw_params, "getlist"):
        raw_methods = [str(m).strip().lower() for m in raw_params.getlist("methods") if str(m).strip()]
    else:
        raw_m = raw_params.get("methods")
        raw_methods = [str(m).strip().lower() for m in (raw_m.split(",") if isinstance(raw_m, str) else (raw_m or [])) if str(m).strip()]

    default_non_vif = tuple(m for m in P3_ALL_METHODS if m != "vif")
    include_vif = str(raw_params.get("include_vif", "0")).strip().lower() in ("1", "true", "on", "sim")
    if raw_methods:
        valid_sel = tuple(m for m in raw_methods if m in P3_ALL_METHODS)
        selected_methods = valid_sel if valid_sel else default_non_vif
        if "vif" in selected_methods:
            include_vif = True
    else:
        selected_methods = default_non_vif

    compute_perm = str(raw_params.get("compute_permutation", "0")).strip().lower() in ("1", "true", "on")
    run_stab = str(raw_params.get("run_stability", "0")).strip().lower() in ("1", "true", "on")
    run_seval = str(raw_params.get("run_selection_eval", "0")).strip().lower() in ("1", "true", "on")
    diag_mode = "advanced" if str(raw_params.get("diag_mode", "basic")).strip().lower() == "advanced" else "basic"

    try:
        mi_k = int(raw_params.get("mi_k", 3))
        if mi_k not in (2, 3, 5):
            mi_k = 3
    except (TypeError, ValueError):
        mi_k = 3
    mi_strat_in = str(raw_params.get("mi_strategy", "type_aware")).strip().lower()
    mi_strategy = mi_strat_in if mi_strat_in in ("type_aware", "all_continuous") else "type_aware"

    # Validação formal delegada a build_analysis_config
    _ = build_analysis_config(
        team=team, target=target, scope=scope, temporal_transform=tf,
        feature_pool=pool, align_common_dates=align_common,
        available_teams=all_teams, display_top_k=display_top_k,
    )

    return FSRequestState(
        team=team, target=target, scope=scope, temporal_transform=tf, feature_pool=pool,
        align_common_dates=align_common, display_top_k=display_top_k,
        selected_methods=selected_methods, include_vif=include_vif,
        compute_permutation=compute_perm, run_stability=run_stab,
        run_selection_eval=run_seval, diag_mode=diag_mode,
        mi_k=mi_k, mi_strategy=mi_strategy, param_warnings=tuple(warnings_out),
    )


def format_ptbr(value: Any, decimals: int = 4) -> str:
    """Formata valores em PT-BR com '∞', 'Indisponível' ou '—', sem nunca exibir NaN/Infinity."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Sim" if value else "Não"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", " ")
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(fval):
        return "—"
    if np.isinf(fval):
        return "∞" if fval > 0 else "−∞"
    return f"{fval:,.{decimals}f}".replace(",", " ").replace(".", ",")


def format_pval(value: Any) -> str:
    """Formata p-valor evitando falsos zeros (exibe notação científica ou '< 1,0×10⁻¹⁶')."""
    if value is None:
        return "—"
    try:
        pv = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(pv):
        return "Indisponível"
    if pv == 0.0 or pv < 1e-16:
        return "< 1,0×10⁻¹⁶"
    if pv < 1e-4:
        return f"{pv:.2e}".replace(".", ",")
    return f"{pv:.4f}".replace(".", ",")


def build_shared_context(state: FSRequestState, all_teams: list[str], active_id: str) -> dict[str, Any]:
    """Contexto compartilhado entre controles, submenus e rótulos PT-BR das 12 páginas."""
    targets_meta = [
        {
            "code": t,
            "label": DATA_DICTIONARY.get(t, {}).get("label", t),
            "unit": DATA_DICTIONARY.get(t, {}).get("unit", "unid."),
            "is_highlight": t in P3_HIGHLIGHT_TARGETS,
        }
        for t in P3_QUANTITATIVE_TARGETS
    ]
    return {
        "fs_state": state,
        "fs_qs": state.query_string,
        "p3_active": active_id,
        "p3_submenus": P3_SUBMENU_ITEMS,
        "all_teams": all_teams,
        "targets_meta": targets_meta,
        "highlight_targets": P3_HIGHLIGHT_TARGETS,
        "complementary_targets": P3_COMPLEMENTARY_TARGETS,
        "tf_specs": TEMPORAL_TRANSFORM_SPECS,
        "method_labels": P3_METHOD_LABELS,
        "method_slugs": {v["method"]: v["slug"] for v in P3_METHOD_META.values()},
    }
