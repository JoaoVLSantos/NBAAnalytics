"""
descriptive_service.py
======================
Camada de serviço centralizada para os 6 módulos da rota `/descritiva`,
reutilizando `stats_metrics`, `stats_comparative`, `stats_synthesis`,
detectores da Etapa 3 (`iqr_boxplot`) e gráficos em `descriptive_charts`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import ALL_TEAMS
from src.data_prep import DATA_DICTIONARY, TEAM_COL
from src.stats_comparative import (
    METRIC_LABELS,
    build_summary_matrices,
    compute_team_variable_grid,
    compute_univariate_outlier_integration,
    compute_zscore_reference_comparison,
)
from src.stats_metrics import calculate_univariate_stats, interpret_cv, interpret_skewness
from src.stats_synthesis import (
    analyze_cv_validity,
    analyze_iqr_module,
    analyze_skewness_module,
    build_integrated_synthesis,
    compute_kde_curve,
)
from src.visualization.descriptive_charts import (
    build_complete_boxplot_figure,
    build_kde_histogram_figure,
    build_multi_var_profile_bar_figure,
    build_team_comparison_bar_figure,
)

DESCRIPTIVE_TABS: list[dict[str, str]] = [
    {"id": "univariada", "title": "1. Univariada & Boxplot", "icon": "bi-box-seam"},
    {"id": "comparacao", "title": "2. Comparação & Z-Score", "icon": "bi-bar-chart"},
    {"id": "assimetria", "title": "3. Assimetria & KDE", "icon": "bi-graph-up"},
    {"id": "cv", "title": "4. Coeficiente de Variação", "icon": "bi-percent"},
    {"id": "iqr", "title": "5. Intervalo Interquartil", "icon": "bi-distribute-vertical"},
    {"id": "sintese", "title": "6. Síntese Analítica", "icon": "bi-journal-check"},
]

DESCRIPTIVE_FORMULAS: list[dict[str, str]] = [
    {"title": "Média Aritmética", "formula": r"\[\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i\]", "unit": "Unidade original da variável"},
    {"title": "Mediana e Quartis (Tipo 7)", "formula": r"\[Q_p = \text{interpolação linear (Hyndman--Fan tipo 7) em ordem crescente}\]", "unit": "Unidade original (robusta)"},
    {"title": "Moda(s)", "formula": r"\[\text{Mo} = \{x : \text{freq}(x) = \max \text{freq}\}\]", "unit": "Unidade original (amodal se todas iguais)"},
    {"title": "Variância Amostral", "formula": r"\[s^2 = \frac{1}{n - 1}\sum_{i=1}^{n}(x_i - \bar{x})^2 \quad (\text{ddof} = 1)\]", "unit": "Unidade ao quadrado (u²)"},
    {"title": "Desvio Padrão & Amplitude", "formula": r"\[s = \sqrt{s^2}, \qquad A = x_{\max} - x_{\min}\]", "unit": "Unidade original"},
    {"title": "Assimetria (Fisher-Pearson)", "formula": r"\[G_1 = \frac{\sqrt{n(n - 1)}}{n - 2}\cdot \frac{m_3}{m_2^{3/2}}\]", "unit": "Adimensional (Bulmer, 1979)"},
    {"title": "Coeficiente de Variação", "formula": r"\[\text{CV} = \frac{s}{\bar{x}} \times 100\%, \qquad D_R = \frac{\text{IQR}}{\text{Md}} \times 100\%\]", "unit": "Percentual (%)"},
    {"title": "Intervalo Interquartil & Cercas", "formula": r"\[\text{IQR} = Q_3 - Q_1, \quad \text{LI} = Q_1 - k\cdot\text{IQR}, \quad \text{LS} = Q_3 + k\cdot\text{IQR}\]", "unit": "Unidade original"},
]


def build_descriptive_bundle(
    df: pd.DataFrame,
    *,
    team: str,
    variable: str,
    comp_teams: list[str],
    target_vars: list[str],
    bar_metric: str = "mean",
    z_ref: str = "league",
    zscore_mode: bool = True,
    iqr_k: float = 1.5,
) -> dict[str, Any]:
    """Constrói todos os cálculos, matrizes, interpretações e gráficos da análise descritiva."""
    subset = df if team == ALL_TEAMS else df[df[TEAM_COL] == team]
    scope_label = f"Liga completa (30 times, n={len(subset)})" if team == ALL_TEAMS else f"{team} (n={len(subset)})"
    series = subset[variable] if variable in subset.columns else pd.Series([], dtype=float)

    stats = calculate_univariate_stats(series, iqr_k=iqr_k)
    outlier_bundle = compute_univariate_outlier_integration(subset, variable, stats, iqr_k=iqr_k)

    # Cálculos comparativos das 7 variáveis sobre comp_teams
    grid = compute_team_variable_grid(df, comp_teams, target_vars, iqr_k=iqr_k)
    zscore_data = compute_zscore_reference_comparison(
        df, grid, comp_teams, target_vars, metric=bar_metric, ref_mode=z_ref
    )
    matrices = build_summary_matrices(grid, comp_teams, target_vars)

    # Tabela obrigatória de IQR (Seção 31): todas as comp_teams na variável ativa (+ liga/individual)
    iqr_table_rows: list[dict[str, Any]] = []
    if team == ALL_TEAMS:
        iqr_table_rows.append({"team": "LIGA (ALL)", **stats})
    elif team not in comp_teams:
        iqr_table_rows.append({"team": team, **stats})
    for t in comp_teams:
        iqr_table_rows.append({"team": t, **grid[variable][t]})

    kde_info = compute_kde_curve(series)
    skew_analysis = analyze_skewness_module(stats, variable, scope_label, kde_info)
    cv_analysis = analyze_cv_validity(stats, variable, scope_label)
    iqr_analysis = analyze_iqr_module(stats, variable, scope_label, outlier_bundle)
    synthesis = build_integrated_synthesis(grid, matrices, comp_teams, target_vars)

    # Gráficos Plotly estruturados e consistentes com Etapa 3
    boxplot_json = build_complete_boxplot_figure(
        subset, variable, stats, outlier_bundle["mask"], scope_label=scope_label
    )
    kde_hist_json = build_kde_histogram_figure(
        series, variable, stats, kde_info, scope_label=scope_label
    )
    bar_single_json = build_team_comparison_bar_figure(
        grid, zscore_data, comp_teams, variable, bar_metric, zscore_mode=zscore_mode
    )
    bar_profile_json = build_multi_var_profile_bar_figure(
        grid, zscore_data, comp_teams, target_vars, zscore_mode=zscore_mode
    )

    var_meta = DATA_DICTIONARY.get(variable, {})
    unit_str = var_meta.get("unit", "unidades")

    return {
        "scope_label": scope_label,
        "unit": unit_str,
        "stats": stats,
        "skew_text": interpret_skewness(stats["skewness"]),
        "cv_text": interpret_cv(stats["cv_pct"]),
        "outlier_records": outlier_bundle["records"],
        "on_fences_count": outlier_bundle["on_fences_count"],
        "sensitivity": outlier_bundle["sensitivity"],
        "grid": grid,
        "zscore_data": zscore_data,
        "matrices": matrices,
        "iqr_table_rows": iqr_table_rows,
        "kde_info": kde_info,
        "skew_analysis": skew_analysis,
        "cv_analysis": cv_analysis,
        "iqr_analysis": iqr_analysis,
        "synthesis": synthesis,
        "metric_labels": METRIC_LABELS,
        "charts": {
            "boxplot": boxplot_json,
            "kde_hist": kde_hist_json,
            "bar_single": bar_single_json,
            "bar_profile": bar_profile_json,
        },
    }
