"""
clustering_charts.py
====================
Construtores dos gráficos padronizados dos clusters do Projeto 2:
    1. Scatter Plot (Variáveis X vs Y ou Projeção Visual PCA 2D)
    2. BoxPlot por cluster (com alerta para Parte 3 e clusters diminutos)
    3. Radar Chart em escala Z-score deslocada linearmente (preserva zeros e negativos sem distorção)
    4. Histograma com bins idênticos entre clusters
    5. Evolução Temporal Cronológica sobre GAME_DATE (nunca ID ordinal contínuo)
    6. Quantidade de observações equipe-partida ou equipes por cluster
    + Reexportações de comparação K=2..4, 5 Algoritmos e Dendrograma.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.decomposition import PCA

from src.clustering.algorithms import ClusteringResult
from src.clustering.config import UNIT_LABELS_BY_SCOPE
from src.clustering.preprocessing import PreparedClusteringData
from src.config import CLUSTER_PALETTE, NOISE_COLOR
from src.data_prep import DATA_DICTIONARY, TEAM_COL

from .clustering_comparison_charts import (
    build_algorithms_comparison_figure,
    build_dbscan_sensitivity_figure,
    build_dendrogram_figure,
    build_gmm_covariance_figure,
    build_k_comparison_figure,
    build_pts_ast_correlation_figure,
    build_reb_pts_quadrants_figure,
    build_team_cluster_distribution_figure,
)
from .plotly_theme import apply_standard_layout, format_axis_label


def _cluster_label_map(labels: np.ndarray) -> dict[int, str]:
    return {
        cid: ("Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}")
        for cid in sorted(int(c) for c in np.unique(labels))
    }


def _cluster_color_map(labels: np.ndarray) -> dict[str, str]:
    return {
        ("Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}"): (
            NOISE_COLOR if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
        )
        for cid in sorted(int(c) for c in np.unique(labels))
    }


def _format_work_dates(df_plot: pd.DataFrame) -> pd.DataFrame:
    if "GAME_DATE" in df_plot.columns and pd.api.types.is_datetime64_any_dtype(df_plot["GAME_DATE"]):
        df_plot["GAME_DATE"] = df_plot["GAME_DATE"].dt.strftime("%Y-%m-%d")
    return df_plot


def build_cluster_scatter_figure(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    x_var: str,
    y_var: str,
    *,
    scatter_mode: str = "vars",
) -> str:
    """1. Scatter Plot por Cluster (variáveis X vs Y ou projeção visual PCA 2D)."""
    df_plot = _format_work_dates(prepared.work_df.copy())
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)
    df_plot["Cluster"] = [label_map[int(c)] for c in result.labels]
    df_plot["Ponto"] = np.where(result.labels == -1, "Ruído (-1)", "Agrupado")

    hover_cols = [c for c in ("TEAM_ABBREVIATION", "GAME_DATE", "GAME_ID", "N_GAMES", "PTS", "REB", "AST") if c in df_plot.columns]
    use_pca = scatter_mode == "pca" and prepared.X_scaled.shape[1] >= 2 and len(prepared.X_scaled) >= 2

    if use_pca:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(prepared.X_scaled)
        ev = pca.explained_variance_ratio_ * 100.0
        df_plot["PC1"] = coords[:, 0]
        df_plot["PC2"] = coords[:, 1]
        x_col, y_col = "PC1", "PC2"
        x_title = f"Componente Principal 1 (PC1 · {ev[0]:.1f}% da variância)"
        y_title = f"Componente Principal 2 (PC2 · {ev[1]:.1f}% da variância)"
        title = (
            f"Projeção Visual PCA 2D ({ev.sum():.1f}% variância acumulada · clusters ajustados em 7D)"
        )
    else:
        x_col, y_col = x_var, y_var
        x_title = format_axis_label(x_var)
        y_title = format_axis_label(y_var)
        title = f"Dispersão por Cluster: {x_var} vs. {y_var}"

    fig = px.scatter(
        df_plot,
        x=x_col,
        y=y_col,
        color="Cluster",
        symbol="Ponto",
        symbol_map={"Agrupado": "circle", "Ruído (-1)": "x"},
        color_discrete_map=color_map,
        hover_data=hover_cols,
        opacity=0.84,
        template="plotly_dark",
    )

    if result.centers_raw is not None:
        if use_pca and result.centers_scaled is not None:
            c_coords = pca.transform(result.centers_scaled)
            cx, cy = c_coords[:, 0], c_coords[:, 1]
            c_label = "Perfis Médios (projetados)"
        elif not use_pca and x_var in prepared.features and y_var in prepared.features:
            xi, yi = prepared.features.index(x_var), prepared.features.index(y_var)
            cx, cy = result.centers_raw[:, xi], result.centers_raw[:, yi]
            c_label = "Perfis Médios / Centroides"
        else:
            cx, cy, c_label = None, None, ""
        if cx is not None:
            fig.add_trace(
                go.Scatter(
                    x=cx,
                    y=cy,
                    mode="markers+text",
                    marker={"symbol": "diamond", "size": 13, "color": "#f8fafc", "line": {"width": 2, "color": "#0f172a"}},
                    text=[f"C{i + 1}" for i in range(len(cx))],
                    textposition="top center",
                    name=c_label,
                )
            )

    apply_standard_layout(
        fig,
        title=title,
        x_title=x_title,
        y_title=y_title,
        legend_title="Grupo",
        height=440,
    )
    return pio.to_json(fig)


def build_cluster_boxplot_figure(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    variable: str,
) -> str:
    """2. BoxPlot por cluster para a variável selecionada com nota sobre N reduzido."""
    df_plot = _format_work_dates(prepared.work_df.copy())
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)
    df_plot["Cluster"] = [label_map[int(c)] for c in result.labels]
    ordered_cats = [label_map[cid] for cid in sorted(label_map.keys(), key=lambda c: (c == -1, c))]

    fig = px.box(
        df_plot,
        x="Cluster",
        y=variable,
        color="Cluster",
        category_orders={"Cluster": ordered_cats},
        color_discrete_map=color_map,
        points="all" if prepared.scope == "all_teams" else "outliers",
        labels={"Cluster": "Grupo", variable: format_axis_label(variable)},
        template="plotly_dark",
    )

    var_label = DATA_DICTIONARY.get(variable, {}).get("label", variable)
    scope_suffix = " (30 médias de franquias)" if prepared.scope == "all_teams" else ""
    apply_standard_layout(
        fig,
        title=f"BoxPlot por Cluster — {var_label} ({variable}){scope_suffix}",
        x_title="Grupo / Cluster",
        y_title=format_axis_label(variable),
        legend_title="Grupo",
        height=420,
    )
    return pio.to_json(fig)


def build_cluster_radar_figure(profiles: list[dict], features: list[str]) -> str:
    """3. Radar Chart em Z-score deslocado linearmente (preserva ordem e sinal de Z sem clipping)."""
    fig = go.Figure()
    if not profiles or not features:
        apply_standard_layout(fig, title="Radar Chart — Sem Clusters Válidos", legend_title="Grupos")
        return pio.to_json(fig)

    all_z = [float(p["z_means"].get(f, 0.0)) for p in profiles for f in features]
    min_z = min(all_z) if all_z else -2.0
    max_z = max(all_z) if all_z else 2.0
    z_floor = min(-1.5, math.floor(min_z * 2.0) / 2.0 - 0.5)
    z_ceil = max(1.5, math.ceil(max_z * 2.0) / 2.0 + 0.5)

    theta = features + [features[0]]
    for prof in profiles:
        z_vals = [float(prof["z_means"].get(f, 0.0)) for f in features]
        m_vals = [float(prof["means"].get(f, 0.0)) for f in features]
        r_vals = [round(z - z_floor, 4) for z in z_vals]
        r_vals.append(r_vals[0])
        z_loop = z_vals + [z_vals[0]]
        m_loop = m_vals + [m_vals[0]]

        fig.add_trace(
            go.Scatterpolar(
                r=r_vals,
                theta=theta,
                fill="toself",
                name=f"{prof['display_name']} (n={prof['count']})",
                line={"color": prof["color"], "width": 2},
                opacity=0.70,
                customdata=list(zip(z_loop, m_loop)),
                hovertemplate="%{theta}<br>Z-Score: %{customdata[0]:+.3f}σ<br>Média: %{customdata[1]:.2f}<extra>%{fullData.name}</extra>",
            )
        )

    tick_zs = [round(z, 1) for z in np.arange(math.ceil(z_floor), math.floor(z_ceil) + 0.01, 1.0)]
    if 0.0 not in tick_zs:
        tick_zs.append(0.0)
        tick_zs.sort()
    tick_vals = [round(z - z_floor, 4) for z in tick_zs]
    tick_text = ["0σ (média)" if abs(z) < 1e-9 else f"{z:+.0f}σ" for z in tick_zs]

    apply_standard_layout(
        fig,
        title="Radar Chart — Perfil Z-Score Linear (Origem 0σ)",
        legend_title="Grupos",
        height=460,
    )
    fig.update_layout(
        margin={"l": 54, "r": 54, "t": 62, "b": 92},
        polar={
            "bgcolor": "rgba(15, 23, 42, 0.35)",
            "radialaxis": {
                "visible": True,
                "range": [0, z_ceil - z_floor],
                "tickvals": tick_vals,
                "ticktext": tick_text,
                "gridcolor": "rgba(148,163,184,0.25)",
            },
            "angularaxis": {"gridcolor": "rgba(148,163,184,0.25)"},
        }
    )
    return pio.to_json(fig)


def build_cluster_histogram_figure(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    variable: str,
) -> str:
    """4. Histograma comparável entre clusters usando mesma largura e limites de bins."""
    df_plot = _format_work_dates(prepared.work_df.copy())
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)

    vals = df_plot[variable].to_numpy(dtype=float)
    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    nbins = 12 if prepared.scope == "all_teams" else 20
    bin_size = max((vmax - vmin) / nbins, 0.1) if vmax > vmin else 1.0

    fig = go.Figure()
    for cid in sorted(label_map.keys(), key=lambda c: (c == -1, c)):
        sub_vals = vals[result.labels == cid]
        cname = label_map[cid]
        fig.add_trace(
            go.Histogram(
                x=sub_vals,
                name=cname,
                marker_color=color_map[cname],
                opacity=0.68,
                xbins={"start": vmin, "end": vmax + bin_size * 0.5, "size": bin_size},
            )
        )

    var_label = DATA_DICTIONARY.get(variable, {}).get("label", variable)
    unit_y = UNIT_LABELS_BY_SCOPE.get(prepared.scope, UNIT_LABELS_BY_SCOPE["selected_teams"])["plural"]
    apply_standard_layout(
        fig,
        title=f"Histograma Comparável por Cluster — {var_label} ({variable})",
        x_title=format_axis_label(variable),
        y_title=f"Frequência ({unit_y})",
        legend_title="Grupo",
        height=420,
    )
    fig.update_layout(barmode="overlay")
    return pio.to_json(fig)


def build_cluster_timeline_figure(
    df: pd.DataFrame,
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    variable: str,
) -> str:
    """5. Evolução cronológica mensal por cluster (GAME_DATE ordenado, nunca ID ordinal)."""
    label_map = _cluster_label_map(result.labels)
    color_map = _cluster_color_map(result.labels)

    if prepared.scope == "all_teams":
        team_to_cluster = {
            row[TEAM_COL]: label_map[int(lbl)]
            for (_, row), lbl in zip(prepared.work_df.iterrows(), result.labels)
        }
        src = df.copy()
        src["Cluster"] = src[TEAM_COL].map(team_to_cluster)
        src = src.dropna(subset=["Cluster"])
        title_prefix = f"Trajetória Mensal Ponderada nos Clusters Fixos (Período Observado · Parte 3) — {variable}"
        x_title = "Mês do Período Observado (GAME_DATE · clusters globais fixos)"
    else:
        src = prepared.work_df.copy()
        src["Cluster"] = [label_map[int(c)] for c in result.labels]
        title_prefix = f"Evolução Cronológica da Média de {variable} por Cluster (não ordinal)"
        x_title = "Mês do Período Observado (GAME_DATE · ordem cronológica)"

    if "GAME_DATE" in src.columns:
        dates = pd.to_datetime(src["GAME_DATE"], errors="coerce")
        src = src.loc[dates.notna()].copy()
        src["MONTH_KEY"] = dates.loc[dates.notna()].dt.to_period("M").astype(str)
    else:
        src["MONTH_KEY"] = "Período único"

    grouped = (
        src.groupby(["MONTH_KEY", "Cluster"], as_index=False)
        .agg(
            mean_val=(variable, "mean"),
            n_obs=(variable, "size"),
            n_teams=(TEAM_COL, "nunique") if TEAM_COL in src.columns else (variable, "size"),
        )
        .sort_values("MONTH_KEY")
    )
    ordered_months = sorted(grouped["MONTH_KEY"].unique().tolist())

    fig = go.Figure()
    for cid in sorted(label_map.keys(), key=lambda c: (c == -1, c)):
        cname = label_map[cid]
        sub = grouped[grouped["Cluster"] == cname].copy()
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["MONTH_KEY"],
                y=sub["mean_val"].round(2),
                mode="lines+markers",
                name=cname,
                line={"color": color_map[cname], "width": 2.4},
                marker={"size": 7},
                customdata=list(zip(sub["n_obs"], sub["n_teams"])),
                hovertemplate=(
                    "%{x}<br>" + cname + ": %{y:.2f}"
                    "<br>Observações equipe-partida: %{customdata[0]} (equipes: %{customdata[1]})<extra></extra>"
                ),
            )
        )

    apply_standard_layout(
        fig,
        title=title_prefix,
        x_title=x_title,
        y_title=f"Média de {format_axis_label(variable)}",
        legend_title="Grupo",
        height=420,
    )
    fig.update_xaxes(categoryorder="array", categoryarray=ordered_months)
    return pio.to_json(fig)


def build_cluster_counts_figure(profiles: list[dict], scope: str) -> str:
    """6. Quantidade de observações equipe-partida ou equipes (franquias) por cluster."""
    if not profiles:
        fig = go.Figure()
        apply_standard_layout(fig, title="Distribuição por Cluster — Sem Dados", x_title="Grupo", y_title="Contagem")
        return pio.to_json(fig)

    unit_info = UNIT_LABELS_BY_SCOPE.get(scope, UNIT_LABELS_BY_SCOPE["selected_teams"])
    fig = go.Figure(
        data=[
            go.Bar(
                x=[p["display_name"] for p in profiles],
                y=[p["count"] for p in profiles],
                marker_color=[p["color"] for p in profiles],
                text=[f"{int(p['count'])} ({p['pct']:.1f}%)" for p in profiles],
                textposition="auto",
                name=unit_info["plural"].capitalize(),
            )
        ]
    )
    apply_standard_layout(
        fig,
        title=f"Quantidade de {unit_info['plural']} por Grupo",
        x_title="Cluster / Categoria",
        y_title=f"Quantidade ({unit_info['plural']})",
        legend_title="Unidade",
        show_legend=True,
        height=400,
    )
    return pio.to_json(fig)


__all__ = [
    "build_algorithms_comparison_figure",
    "build_cluster_boxplot_figure",
    "build_cluster_counts_figure",
    "build_cluster_histogram_figure",
    "build_cluster_radar_figure",
    "build_cluster_scatter_figure",
    "build_cluster_timeline_figure",
    "build_dbscan_sensitivity_figure",
    "build_dendrogram_figure",
    "build_gmm_covariance_figure",
    "build_k_comparison_figure",
    "build_pts_ast_correlation_figure",
    "build_reb_pts_quadrants_figure",
    "build_team_cluster_distribution_figure",
]
