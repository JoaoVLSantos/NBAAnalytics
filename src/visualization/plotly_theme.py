"""
plotly_theme.py
===============
Tema escuro padronizado e construtores de gráficos do Projeto 1.

Garante que TODOS os gráficos possuam:
    * Título claro
    * Eixos rotulados com unidades
    * Legenda visível e consistente
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from src.config import ACCENT_COLOR
from src.data_prep import DATA_DICTIONARY
from src.outlier_detection import iqr_bounds


def format_axis_label(variable: str) -> str:
    """Formata rótulo de eixo com nome amigável, sigla e unidade do dicionário."""
    meta = DATA_DICTIONARY.get(variable, {})
    label = meta.get("label", variable)
    unit = meta.get("unit", "")
    if unit and unit != "—":
        return f"{label} ({variable}) [{unit}]"
    return f"{label} ({variable})"


def apply_standard_layout(
    fig: go.Figure,
    *,
    title: str,
    x_title: str | None = None,
    y_title: str | None = None,
    legend_title: str | None = None,
    show_legend: bool = True,
    height: int = 440,
) -> go.Figure:
    """Aplica identidade visual, título, rótulos de eixos e legenda padronizados."""
    layout_kwargs: dict = {
        "title": {"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 16, "color": "#f8fafc"}},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, sans-serif", "color": "#f1f5f9", "size": 12},
        "margin": {"l": 58, "r": 24, "t": 68, "b": 58},
        "height": height,
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#f8fafc", "size": 12},
            "bgcolor": "rgba(15, 23, 42, 0.65)",
            "bordercolor": "rgba(255, 255, 255, 0.12)",
            "borderwidth": 1,
            "title": {"text": legend_title, "font": {"color": "#cbd5e1"}} if legend_title else None,
        },
        "hoverlabel": {"font_family": "Inter, sans-serif"},
    }
    if x_title is not None:
        layout_kwargs["xaxis_title"] = x_title
    if y_title is not None:
        layout_kwargs["yaxis_title"] = y_title

    fig.update_layout(**layout_kwargs)
    return fig


def build_distribution_figure(data: pd.Series, variable: str, stats: dict) -> str:
    """Histograma + Boxplot marginal interativos, devolvidos em JSON."""
    axis_label = format_axis_label(variable)
    frame = data.dropna().to_frame(name=variable)

    fig = px.histogram(
        frame,
        x=variable,
        marginal="box",
        nbins=30,
        color_discrete_sequence=[ACCENT_COLOR],
        labels={variable: axis_label},
        template="plotly_dark",
        opacity=0.85,
    )

    if stats.get("mean") is not None:
        fig.add_vline(x=stats["mean"], line_dash="dash", line_color="#38bdf8", line_width=2.2)
    if stats.get("median") is not None:
        fig.add_vline(x=stats["median"], line_dash="dot", line_color="#a3e635", line_width=2.2)

    apply_standard_layout(
        fig,
        title=f"Distribuição de {DATA_DICTIONARY.get(variable, {}).get('label', variable)} ({variable})",
        x_title=axis_label,
        y_title="Frequência absoluta (n.º de jogos)",
        show_legend=False,
        height=420,
    )
    fig.update_layout(bargap=0.06)
    return pio.to_json(fig)


def build_quality_figure(scale_fixes: list[dict]) -> str:
    """Gráfico de barras comparando registos intactos vs. corrigidos nas colunas de proporção."""
    frame = pd.DataFrame(scale_fixes)
    fig = px.bar(
        frame,
        x="column",
        y=["valid_original", "fixed_count"],
        barmode="stack",
        labels={
            "column": "Coluna de Proporção",
            "value": "Número de Registos (partidas)",
            "variable": "Estado no CSV Bruto",
        },
        color_discrete_map={"valid_original": "#38bdf8", "fixed_count": ACCENT_COLOR},
        template="plotly_dark",
    )
    newnames = {
        "valid_original": "Escala original correta (0–1)",
        "fixed_count": "Corrigidos na limpeza (÷ 1 000)",
    }
    fig.for_each_trace(lambda t: t.update(name=newnames.get(t.name, t.name)))
    apply_standard_layout(
        fig,
        title="Auditoria de Escala nas Colunas de Proporção (CSV Bruto vs. Limpo)",
        x_title="Variável de Proporção",
        y_title="Quantidade de Registos (jogos)",
        legend_title="Estado",
        height=400,
    )
    return pio.to_json(fig)


def build_outliers_figure(subset: pd.DataFrame, variable: str, mask: pd.Series, method: str) -> str:
    """Gráfico de dispersão temporal + boxplot lateral destacando os outliers detetados."""
    axis_label = format_axis_label(variable)
    plot_df = subset.copy()
    plot_df["Status"] = np.where(mask, "Outlier", "Normal")
    x_col = "GAME_DATE" if "GAME_DATE" in plot_df.columns else plot_df.index

    fig = px.scatter(
        plot_df,
        x=x_col,
        y=variable,
        color="Status",
        marginal_y="box",
        color_discrete_map={"Normal": "#38bdf8", "Outlier": ACCENT_COLOR},
        hover_data=[c for c in ["TEAM_ABBREVIATION", "MATCHUP", "PTS", "REB", "AST"] if c in plot_df.columns],
        labels={variable: axis_label, "GAME_DATE": "Data do Jogo (AAAA-MM-DD)", "Status": "Classificação"},
        template="plotly_dark",
        opacity=0.85,
    )

    if method in ("iqr", "iqr_ext"):
        lower_mod, upper_mod = iqr_bounds(subset[variable].dropna(), k=1.5)
        lower_ext, upper_ext = iqr_bounds(subset[variable].dropna(), k=3.0)
        fig.add_hline(y=lower_mod, line_dash="dash", line_color="#a3e635", line_width=1.5, row=1, col=1)
        fig.add_hline(y=upper_mod, line_dash="dash", line_color="#f87171", line_width=1.5, row=1, col=1)
        fig.add_hline(y=lower_ext, line_dash="dot", line_color="#facc15", line_width=1.2, row=1, col=1)
        fig.add_hline(y=upper_ext, line_dash="dot", line_color="#facc15", line_width=1.2, row=1, col=1)
    elif method == "zscore":
        s_clean = subset[variable].dropna()
        if len(s_clean) > 1:
            m_val, std_val = float(s_clean.mean()), float(s_clean.std(ddof=1))
            fig.add_hline(y=m_val - 3 * std_val, line_dash="dash", line_color="#a3e635", line_width=1.5, row=1, col=1)
            fig.add_hline(y=m_val + 3 * std_val, line_dash="dash", line_color="#f87171", line_width=1.5, row=1, col=1)

    apply_standard_layout(
        fig,
        title=f"Detecção de Outliers — {DATA_DICTIONARY.get(variable, {}).get('label', variable)} ({method.upper()})",
        x_title="Data do Jogo (AAAA-MM-DD)" if x_col == "GAME_DATE" else "Índice da Partida",
        y_title=axis_label,
        legend_title="Classificação",
        height=440,
    )
    return pio.to_json(fig)

