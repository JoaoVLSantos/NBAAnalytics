"""
descriptive_charts.py
=====================
Construtores Plotly científicos para a Etapa 4 (`/descritiva`):
    1. Boxplot completo (Outliers sup./inf., LS, Q3, Média, Mediana, Moda(s), Q1, LI e bigodes).
    2. Histograma em densidade com curva KDE (Scott) sobreposta + marcadores centrais.
    3. Gráficos de barras comparativos entre equipes (medida única e perfis 7D, Original vs Z-Score).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src.config import ACCENT_COLOR, CLUSTER_PALETTE, NOISE_COLOR
from src.data_prep import DATA_DICTIONARY, TEAM_COL, format_df_for_display
from src.stats_comparative import METRIC_LABELS

from .plotly_theme import apply_standard_layout, format_axis_label


def build_complete_boxplot_figure(
    subset: pd.DataFrame,
    variable: str,
    stats_dict: dict[str, Any],
    outlier_mask: pd.Series,
    *,
    scope_label: str,
) -> str | None:
    """Boxplot completo de Tukey com todos os 9 elementos obrigatórios e bigodes explícitos."""
    if not stats_dict.get("applicable") or subset.empty or variable not in subset.columns:
        return None

    raw = stats_dict["raw"]
    q1, q3, md, mean_v = raw["q1"], raw["q3"], raw["median"], raw["mean"]
    li, ls = raw["lower_fence"], raw["upper_fence"]
    lw = raw["lower_whisker"] if raw["lower_whisker"] is not None else li
    uw = raw["upper_whisker"] if raw["upper_whisker"] is not None else ls
    modes = raw.get("modes") or []
    axis_label = format_axis_label(variable)
    y_cat = variable

    fig = go.Figure()

    # 1. Caixa + bigodes observados sincronizados exatamente com Hyndman-Fan tipo 7
    fig.add_trace(go.Box(
        y=[y_cat],
        q1=[q1],
        median=[md],
        q3=[q3],
        lowerfence=[lw],
        upperfence=[uw],
        mean=[mean_v],
        boxpoints=False,
        orientation="h",
        name="Caixa (Q₁–Q₃) e Bigodes",
        marker_color=ACCENT_COLOR,
        line={"color": ACCENT_COLOR, "width": 2},
        fillcolor="rgba(249, 115, 22, 0.25)",
        hoverinfo="y+name",
    ))

    # 2. Cercas teóricas LI e LS (distintas dos bigodes observados)
    for label, fence_x, color in (
        (f"Cerca Inferior LI ({li:.2f})", li, "#34d399"),
        (f"Cerca Superior LS ({ls:.2f})", ls, "#f87171"),
    ):
        fig.add_trace(go.Scatter(
            x=[fence_x, fence_x],
            y=[-0.42, 0.42],
            mode="lines",
            name=label,
            line={"color": color, "width": 2, "dash": "dash"},
            hovertemplate=f"{label}: %{{x:.2f}}<extra></extra>",
        ))

    # 3. Marcadores explícitos de Q1, Q3, Mediana, Média e Moda(s)
    fig.add_trace(go.Scatter(
        x=[q1, q3],
        y=[y_cat, y_cat],
        mode="markers",
        name=f"Quartis Q₁={q1:.2f} / Q₃={q3:.2f}",
        marker={"symbol": "square", "size": 9, "color": "#cbd5e1", "line": {"color": "#0f172a", "width": 1}},
        hovertemplate="Quartil: %{x:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[mean_v],
        y=[y_cat],
        mode="markers",
        name=f"Média (x̄ = {mean_v:.2f})",
        marker={"symbol": "diamond", "size": 12, "color": "#38bdf8", "line": {"color": "#0f172a", "width": 1}},
        hovertemplate=f"Média x̄: {mean_v:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[md],
        y=[y_cat],
        mode="markers",
        name=f"Mediana (Md = {md:.2f})",
        marker={"symbol": "circle", "size": 11, "color": "#a3e635", "line": {"color": "#0f172a", "width": 1}},
        hovertemplate=f"Mediana Md: {md:.2f}<extra></extra>",
    ))
    if modes:
        modes_lbl = ", ".join(f"{m:g}" for m in modes)
        fig.add_trace(go.Scatter(
            x=modes,
            y=[y_cat] * len(modes),
            mode="markers",
            name=f"Moda(s) ({modes_lbl})",
            marker={"symbol": "star", "size": 13, "color": "#facc15", "line": {"color": "#0f172a", "width": 1}},
            hovertemplate="Moda Empírica: %{x:.2f}<extra></extra>",
        ))

    # 4. Outliers inferiores e superiores com chave estável no tooltip
    num_s = pd.to_numeric(subset[variable], errors="coerce")
    mask_aligned = outlier_mask.reindex(subset.index, fill_value=False)
    for title, cond, sym, col_hex in (
        ("Outliers Inferiores (< LI)", mask_aligned & (num_s < li), "triangle-down", "#fb923c"),
        ("Outliers Superiores (> LS)", mask_aligned & (num_s > ls), "triangle-up", "#f43f5e"),
    ):
        pts = subset.loc[cond]
        if pts.empty:
            continue
        disp = format_df_for_display(pts)
        custom = [
            f"{r.get(TEAM_COL, '—')} · {r.get('GAME_DATE', '—')} · GAME_ID={r.get('GAME_ID', '—')}"
            for _, r in disp.iterrows()
        ]
        fig.add_trace(go.Scatter(
            x=pd.to_numeric(pts[variable], errors="coerce").tolist(),
            y=[y_cat] * len(pts),
            mode="markers",
            name=f"{title} ({len(pts)})",
            marker={"symbol": sym, "size": 11, "color": col_hex, "line": {"color": "#ffffff", "width": 1}},
            customdata=custom,
            hovertemplate=f"{title}<br>{variable}: %{{x:.2f}}<br>%{{customdata}}<extra></extra>",
        ))

    k_val = stats_dict.get("iqr_k", 1.5)
    apply_standard_layout(
        fig,
        title=f"Boxplot Completo ({scope_label}) · {variable} (k = {k_val:.1f}, n = {stats_dict['n']})",
        x_title=axis_label,
        y_title="Variável Analisada",
        legend_title="Elementos do Boxplot",
        height=390,
    )
    fig.update_layout(
        margin={"l": 70, "r": 24, "t": 86, "b": 58},
        legend={"orientation": "h", "y": -0.28, "yanchor": "top", "x": 0.5, "xanchor": "center"},
        yaxis={"showticklabels": True},
    )
    return pio.to_json(fig)


def build_kde_histogram_figure(
    series: pd.Series,
    variable: str,
    stats_dict: dict[str, Any],
    kde_info: dict[str, Any],
    *,
    scope_label: str,
) -> str | None:
    """Histograma em densidade + curva KDE (Scott) + linhas de Média, Mediana e Modas."""
    if not stats_dict.get("applicable"):
        return None
    clean = pd.to_numeric(series, errors="coerce").dropna()
    clean = clean[~np.isinf(clean)]
    if clean.empty:
        return None

    raw = stats_dict["raw"]
    axis_label = format_axis_label(variable)
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=clean.to_numpy(dtype=float),
        histnorm="probability density",
        nbinsx=min(30, max(8, int(clean.nunique()))),
        name="Histograma (Densidade)",
        marker_color=ACCENT_COLOR,
        opacity=0.68,
        hovertemplate=f"{variable}: %{{x:.2f}}<br>Densidade: %{{y:.4f}}<extra></extra>",
    ))

    max_y_est = float(max(kde_info["y"])) if kde_info.get("applicable") and kde_info["y"] else 0.05
    if kde_info.get("applicable"):
        fig.add_trace(go.Scatter(
            x=kde_info["x"],
            y=kde_info["y"],
            mode="lines",
            name=f"KDE Gaussiana (Scott, h={kde_info['bw_value']})",
            line={"color": "#38bdf8", "width": 2.6},
            hovertemplate=f"{variable}: %{{x:.2f}}<br>Densidade KDE: %{{y:.4f}}<extra></extra>",
        ))

    mean_v, md_v = raw["mean"], raw["median"]
    y_top = max(max_y_est * 1.05, 0.02)
    fig.add_trace(go.Scatter(
        x=[mean_v, mean_v], y=[0, y_top], mode="lines",
        name=f"Média (x̄ = {mean_v:.2f})",
        line={"color": "#facc15", "width": 2.2, "dash": "dash"},
    ))
    fig.add_trace(go.Scatter(
        x=[md_v, md_v], y=[0, y_top], mode="lines",
        name=f"Mediana (Md = {md_v:.2f})",
        line={"color": "#a3e635", "width": 2.2, "dash": "dot"},
    ))
    modes = raw.get("modes") or []
    if modes:
        fig.add_trace(go.Scatter(
            x=modes, y=[0.0] * len(modes), mode="markers",
            name=f"Moda(s) ({', '.join(f'{m:g}' for m in modes)})",
            marker={"symbol": "triangle-up", "size": 12, "color": "#f43f5e", "line": {"color": "#ffffff", "width": 1}},
        ))

    skew_txt = f"{stats_dict['skewness']:.3f}" if stats_dict.get("skewness") is not None else "Indefinido"
    apply_standard_layout(
        fig,
        title=f"Histograma & Curva KDE ({scope_label}) · {variable} (G₁ = {skew_txt})",
        x_title=axis_label,
        y_title="Densidade de Probabilidade",
        legend_title="Distribuição & Centro",
        height=410,
    )
    fig.update_layout(bargap=0.05)
    return pio.to_json(fig)


def build_team_comparison_bar_figure(
    grid: dict[str, dict[str, dict[str, Any]]],
    zscore_data: dict[str, Any],
    teams: list[str],
    variable: str,
    metric_key: str,
    *,
    zscore_mode: bool = False,
) -> str | None:
    """Gráfico de barras comparando uma medida entre equipes em escala original ou Z-Score."""
    if not teams:
        return None
    m_meta = METRIC_LABELS.get(metric_key, {"label": metric_key, "symbol": metric_key, "scale": "unit"})
    var_meta = DATA_DICTIONARY.get(variable, {})
    base_unit = var_meta.get("unit", "unidades")
    unit_map = {"unit": base_unit, "squared": f"({base_unit})²", "percent": "%", "dimensionless": "adimensional"}
    unit_txt = "desvios-padrão (z)" if zscore_mode else unit_map.get(m_meta["scale"], base_unit)

    y_vals: list[float] = []
    valid_teams: list[str] = []
    for t in teams:
        if zscore_mode:
            v = (
                zscore_data["z_profiles"][variable].get(t)
                if metric_key == "mean"
                else zscore_data["metric_z_between_teams"][variable].get(t)
            )
        else:
            v = grid[variable][t].get(metric_key)
        if v is not None:
            valid_teams.append(t)
            y_vals.append(float(v))

    if not valid_teams:
        return None

    colors = [CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i in range(len(valid_teams))]
    fig = go.Figure(go.Bar(
        x=valid_teams,
        y=y_vals,
        marker_color=colors,
        text=[f"{v:.2f}" if metric_key != "skewness" else f"{v:.3f}" for v in y_vals],
        textposition="outside",
        cliponaxis=False,
        name=m_meta["label"],
        hovertemplate="Equipe: %{x}<br>Valor: %{y:.3f} " + unit_txt + "<extra></extra>",
    ))
    if zscore_mode:
        fig.add_hline(y=0.0, line_dash="dash", line_color=NOISE_COLOR, line_width=1.6)

    mode_str = f"Padronizado Z-Score (Ref.: {zscore_data['ref_label']})" if zscore_mode else f"Escala Original [{unit_txt}]"
    apply_standard_layout(
        fig,
        title=f"Comparação de {m_meta['label']} ({m_meta['symbol']}) · {variable} — {mode_str}",
        x_title="Equipes (sigla NBA)",
        y_title=f"{m_meta['label']} [{unit_txt}]",
        show_legend=False,
        height=380,
    )
    return pio.to_json(fig)


def build_multi_var_profile_bar_figure(
    grid: dict[str, dict[str, dict[str, Any]]],
    zscore_data: dict[str, Any],
    teams: list[str],
    variables: list[str],
    *,
    zscore_mode: bool = True,
) -> str | None:
    """Gráfico de barras agrupadas dos perfis médios das equipes nas 7 variáveis obrigatórias."""
    if not teams or not variables:
        return None

    fig = go.Figure()
    for idx, team in enumerate(teams):
        y_vals = [
            zscore_data["z_profiles"][v].get(team) if zscore_mode else grid[v][team].get("mean")
            for v in variables
        ]
        fig.add_trace(go.Bar(
            x=variables,
            y=[None if y is None else y for y in y_vals],
            name=team,
            marker_color=CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)],
            hovertemplate="Variável: %{x}<br>Equipe: " + team + "<br>Valor: %{y:.3f}<extra></extra>",
        ))

    if zscore_mode:
        fig.add_hline(y=0.0, line_dash="dash", line_color=NOISE_COLOR, line_width=1.5)
        y_title = "Z-Score da Média: (x̄_equipe − μ_ref) / σ_ref"
        mode_lbl = f"Padronizado (Ref.: {zscore_data['ref_label']})"
    else:
        y_title = "Média na Unidade Original de Cada Métrica (escalas heterogêneas)"
        mode_lbl = "Escala Original (Atenção: unidades distintas)"

    apply_standard_layout(
        fig,
        title=f"Perfis Médios nas 7 Métricas NBA ({', '.join(teams)}) — {mode_lbl}",
        x_title="Variáveis Obrigatórias do Box Score",
        y_title=y_title,
        legend_title="Equipes",
        height=410,
    )
    fig.update_layout(barmode="group")
    return pio.to_json(fig)
