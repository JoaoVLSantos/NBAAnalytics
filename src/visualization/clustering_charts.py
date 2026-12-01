"""
clustering_charts.py
====================
Construtores dos 7 gráficos obrigatórios + Dendrograma e Comparativo dos 5 Algoritmos
para a aba Projeto 2, todos padronizados com título, eixos, unidades e legendas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from scipy.cluster.hierarchy import dendrogram

from src.clustering.algorithms import ClusteringResult, compute_hierarchical_linkage
from src.clustering.preprocessing import PreparedClusteringData
from src.config import ACCENT_COLOR, CLUSTER_PALETTE, NOISE_COLOR
from src.data_prep import DATA_DICTIONARY, TEAM_COL

from .plotly_theme import apply_standard_layout, format_axis_label


def _cluster_label_map(labels: np.ndarray) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for cid in sorted(int(c) for c in np.unique(labels)):
        mapping[cid] = "Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}"
    return mapping


def _cluster_color_map(labels: np.ndarray) -> dict[str, str]:
    cmap: dict[str, str] = {}
    for cid in sorted(int(c) for c in np.unique(labels)):
        name = "Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}"
        cmap[name] = NOISE_COLOR if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
    return cmap


def build_cluster_scatter_figure(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    x_var: str,
    y_var: str,
) -> str:
    """1. Scatter Plot colorido por cluster + centroides."""
    df_plot = prepared.work_df.copy()
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)
    df_plot["Cluster"] = [label_map[int(c)] for c in result.labels]

    hover_cols = [c for c in [TEAM_COL, "TEAM_NAME", "GAME_DATE", "MATCHUP"] if c in df_plot.columns]
    fig = px.scatter(
        df_plot,
        x=x_var,
        y=y_var,
        color="Cluster",
        color_discrete_map=color_map,
        hover_data=hover_cols,
        labels={x_var: format_axis_label(x_var), y_var: format_axis_label(y_var)},
        template="plotly_dark",
        opacity=0.85,
    )

    if result.centers_raw is not None and x_var in prepared.features and y_var in prepared.features:
        xi = prepared.features.index(x_var)
        yi = prepared.features.index(y_var)
        fig.add_trace(
            go.Scatter(
                x=result.centers_raw[:, xi],
                y=result.centers_raw[:, yi],
                mode="markers+text",
                marker={"symbol": "x", "size": 14, "color": "#f8fafc", "line": {"width": 2, "color": "#0f172a"}},
                text=[f"C{i + 1}" for i in range(len(result.centers_raw))],
                textposition="top center",
                name="Centroides",
            )
        )

    apply_standard_layout(
        fig,
        title=f"Dispersão (Scatter Plot): {x_var} vs. {y_var} por Cluster",
        x_title=format_axis_label(x_var),
        y_title=format_axis_label(y_var),
        legend_title="Grupo",
        height=440,
    )
    return pio.to_json(fig)


def build_cluster_boxplot_figure(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    variable: str,
) -> str:
    """2. BoxPlot por cluster para a variável selecionada."""
    df_plot = prepared.work_df.copy()
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)
    df_plot["Cluster"] = [label_map[int(c)] for c in result.labels]

    fig = px.box(
        df_plot,
        x="Cluster",
        y=variable,
        color="Cluster",
        color_discrete_map=color_map,
        points="outliers",
        labels={"Cluster": "Cluster Identificado", variable: format_axis_label(variable)},
        template="plotly_dark",
    )

    var_label = DATA_DICTIONARY.get(variable, {}).get("label", variable)
    apply_standard_layout(
        fig,
        title=f"BoxPlot por Cluster — {var_label} ({variable})",
        x_title="Cluster",
        y_title=format_axis_label(variable),
        legend_title="Grupo",
        height=420,
    )
    return pio.to_json(fig)


def build_cluster_radar_figure(profiles: list[dict], features: list[str]) -> str:
    """3. Radar Chart — perfil estatístico padronizado (Z-score médio) dos clusters."""
    fig = go.Figure()
    theta = features + [features[0]]

    for prof in profiles:
        vals = [prof["z_means"].get(f, 0.0) for f in features]
        vals.append(vals[0])
        fig.add_trace(
            go.Scatterpolar(
                r=vals,
                theta=theta,
                fill="toself",
                name=f"{prof['display_name']} (n={prof['count']})",
                line={"color": prof["color"], "width": 2},
                opacity=0.72,
            )
        )

    apply_standard_layout(
        fig,
        title="Radar Chart — Perfil Estatístico Padronizado (Z-Score) dos Clusters",
        legend_title="Grupos",
        height=450,
    )
    fig.update_layout(
        polar={
            "bgcolor": "rgba(15, 23, 42, 0.35)",
            "radialaxis": {"visible": True, "title": "Z-Score (σ)", "gridcolor": "rgba(148,163,184,0.25)"},
            "angularaxis": {"gridcolor": "rgba(148,163,184,0.25)"},
        }
    )
    return pio.to_json(fig)


def build_cluster_histogram_figure(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    variable: str,
) -> str:
    """4. Histograma — distribuição das partidas/franquias por variável e cluster."""
    df_plot = prepared.work_df.copy()
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)
    df_plot["Cluster"] = [label_map[int(c)] for c in result.labels]

    fig = px.histogram(
        df_plot,
        x=variable,
        color="Cluster",
        color_discrete_map=color_map,
        barmode="overlay",
        nbins=24,
        opacity=0.72,
        labels={variable: format_axis_label(variable), "Cluster": "Cluster"},
        template="plotly_dark",
    )

    var_label = DATA_DICTIONARY.get(variable, {}).get("label", variable)
    unit_y = "Franquias (n.º de times)" if prepared.scope == "all_teams" else "Frequência (n.º de jogos)"
    apply_standard_layout(
        fig,
        title=f"Histograma por Cluster — Distribuição de {var_label} ({variable})",
        x_title=format_axis_label(variable),
        y_title=unit_y,
        legend_title="Grupo",
        height=420,
    )
    return pio.to_json(fig)


def build_cluster_timeline_figure(
    full_df: pd.DataFrame,
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    variable: str,
) -> str:
    """5. Gráfico de Linha — evolução dos clusters ao longo da temporada."""
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)

    if prepared.scope == "all_teams":
        # Mapeia o cluster de cada franquia para as suas partidas na temporada
        team_cluster_map = {
            team: label_map[int(cid)]
            for team, cid in zip(prepared.work_df[TEAM_COL], result.labels)
        }
        timeline_df = full_df.copy()
        timeline_df["Cluster"] = timeline_df[TEAM_COL].map(team_cluster_map)
        timeline_df = timeline_df.dropna(subset=["Cluster"])
    else:
        timeline_df = prepared.work_df.copy()
        timeline_df["Cluster"] = [label_map[int(c)] for c in result.labels]

    if "GAME_DATE" in timeline_df.columns:
        timeline_df["MONTH"] = pd.to_datetime(timeline_df["GAME_DATE"], errors="coerce").dt.to_period("M").astype(str)
        agg = (
            timeline_df.groupby(["MONTH", "Cluster"], as_index=False)[variable]
            .mean()
            .sort_values("MONTH")
        )
        x_col = "MONTH"
        x_title = "Mês da Temporada (AAAA-MM)"
    else:
        timeline_df["IDX"] = np.arange(len(timeline_df))
        agg = timeline_df
        x_col = "IDX"
        x_title = "Sequência de Jogos (índice)"

    fig = px.line(
        agg,
        x=x_col,
        y=variable,
        color="Cluster",
        color_discrete_map=color_map,
        markers=True,
        labels={x_col: x_title, variable: f"Média de {format_axis_label(variable)}"},
        template="plotly_dark",
    )

    var_label = DATA_DICTIONARY.get(variable, {}).get("label", variable)
    apply_standard_layout(
        fig,
        title=f"Evolução Temporal dos Clusters ao Longo da Temporada — {var_label} ({variable})",
        x_title=x_title,
        y_title=f"Média de {format_axis_label(variable)}",
        legend_title="Grupo",
        height=420,
    )
    return pio.to_json(fig)


def build_cluster_counts_figure(profiles: list[dict], scope: str) -> str:
    """6. Gráfico de Barras — quantidade de jogos (ou franquias) por cluster."""
    frame = pd.DataFrame([
        {
            "Cluster": p["display_name"],
            "Quantidade": p["count"],
            "Percentual": p["pct"],
            "Cor": p["color"],
        }
        for p in profiles
    ])
    unit_label = "Franquias (times)" if scope == "all_teams" else "Partidas (jogos)"

    fig = go.Figure(
        data=[
            go.Bar(
                x=frame["Cluster"],
                y=frame["Quantidade"],
                marker_color=frame["Cor"],
                text=[f"{int(q)} ({pct:.1f}%)" for q, pct in zip(frame["Quantidade"], frame["Percentual"])],
                textposition="auto",
                name=unit_label,
            )
        ]
    )
    apply_standard_layout(
        fig,
        title=f"Quantidade de {unit_label} por Cluster",
        x_title="Cluster Identificado",
        y_title=f"Quantidade ({unit_label.lower()})",
        legend_title="Contagem",
        show_legend=True,
        height=400,
    )
    return pio.to_json(fig)


def build_k_comparison_figure(k_comp: dict) -> str:
    """7. Gráfico de Comparação entre K = 2, K = 3 e K = 4 (Silhouette Score)."""
    rows = k_comp.get("rows", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pio.to_json(go.Figure())

    best_k = k_comp.get("best_k")
    colors = [ACCENT_COLOR if k == best_k else "#38bdf8" for k in frame["k"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=[f"K = {k}" for k in frame["k"]],
                y=frame["silhouette"],
                marker_color=colors,
                text=[f"{v:.4f}" if v is not None else "N/D" for v in frame["silhouette"]],
                textposition="auto",
                name="Silhouette Score",
            )
        ]
    )
    apply_standard_layout(
        fig,
        title=f"Comparação K = 2, 3 e 4 ({k_comp.get('algorithm_used', 'K-Means')}) — Silhouette Score",
        x_title="Número de Clusters (K)",
        y_title="Silhouette Score (adimensional, [-1, +1])",
        legend_title="Métrica",
        show_legend=True,
        height=400,
    )
    fig.update_yaxes(range=[0, max(0.5, float(frame["silhouette"].fillna(0).max()) * 1.25)])
    return pio.to_json(fig)


def build_algorithms_comparison_figure(algo_comp: dict) -> str:
    """Comparação visual dos 5 algoritmos implementados (Silhouette Score)."""
    rows = algo_comp.get("rows", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pio.to_json(go.Figure())

    best_algo = algo_comp.get("best_algorithm")
    colors = [ACCENT_COLOR if k == best_algo else "#38bdf8" for k in frame["key"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=frame["name"],
                y=frame["silhouette"].fillna(0.0),
                marker_color=colors,
                text=[f"{v:.4f}" if v is not None else "N/D (<2 grupos)" for v in frame["silhouette"]],
                textposition="auto",
                name="Silhouette Score",
            )
        ]
    )
    apply_standard_layout(
        fig,
        title="Comparação entre os 5 Algoritmos de Clustering — Tomada de Decisão",
        x_title="Algoritmo de Clustering",
        y_title="Silhouette Score (adimensional, [-1, +1])",
        legend_title="Métrica",
        show_legend=True,
        height=400,
    )
    return pio.to_json(fig)


def build_dendrogram_figure(prepared: PreparedClusteringData) -> str:
    """Dendrograma (Ward) para o Hierarchical Clustering sem depender de figure_factory."""
    Z = compute_hierarchical_linkage(prepared)
    labels = (
        prepared.work_df[TEAM_COL].tolist()
        if prepared.scope == "all_teams"
        else [f"J{i + 1}" for i in range(len(prepared.work_df))]
    )
    truncate_mode = "lastp" if len(labels) > 40 else None
    dendro_kwargs = {"p": 30, "truncate_mode": truncate_mode} if truncate_mode else {"labels": labels}
    dend = dendrogram(Z, no_plot=True, **dendro_kwargs)

    fig = go.Figure()
    for xs, ys in zip(dend["icoord"], dend["dcoord"]):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": "#38bdf8", "width": 1.6},
                hoverinfo="y",
                showlegend=False,
            )
        )
    # Trace dummy para manter legenda padronizada
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line={"color": "#38bdf8", "width": 2},
            name="Ligação Hierárquica (Ward)",
        )
    )

    tick_vals = [5 + 10 * i for i in range(len(dend["ivl"]))]
    fig.update_xaxes(tickvals=tick_vals, ticktext=dend["ivl"], tickangle=-45)

    apply_standard_layout(
        fig,
        title="Dendrograma Hierárquico (Método de Ward · Distância Euclidiana Padronizada)",
        x_title="Franquia (NBA)" if prepared.scope == "all_teams" else "Grupos / Partidas (ramos truncados)",
        y_title="Distância de Fusão (Ward · σ)",
        legend_title="Hierarquia",
        height=420,
    )
    return pio.to_json(fig)

