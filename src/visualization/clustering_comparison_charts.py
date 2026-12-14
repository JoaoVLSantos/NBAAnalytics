"""
clustering_comparison_charts.py
===============================
Gráficos comparativos e diagnósticos do Projeto 2:
    * Comparação K = 2, 3, 4 (Silhouette + Inércia/BIC)
    * Comparação dos 5 Algoritmos (Silhouette com universo explícito + Cobertura %)
    * Distribuição Empilhada Equipe × Cluster (%)
    * Sensibilidade DBSCAN (ε × minPts: Silhouette agrupados vs. Cobertura %)
    * Comparação de Covariâncias GMM (AIC / BIC / parâmetros livres)
    * Dendrograma Hierárquico
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram

from src.clustering.algorithms import compute_hierarchical_linkage
from src.clustering.preprocessing import PreparedClusteringData
from src.config import ACCENT_COLOR
from src.data_prep import TEAM_COL

from .plotly_theme import apply_standard_layout


def build_k_comparison_figure(k_comp: dict) -> str:
    """Gráfico K = 2, 3 e 4 exibindo Silhouette Score e métrica auxiliar (Inércia ou BIC)."""
    rows = k_comp.get("rows", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        fig = go.Figure()
        apply_standard_layout(fig, title="Comparação K = 2, 3 e 4 — Dados Insuficientes", x_title="K", y_title="Silhouette")
        return pio.to_json(fig)

    best_k = k_comp.get("best_k")
    colors = [ACCENT_COLOR if k == best_k else "#38bdf8" for k in frame["k"]]
    x_labels = [f"K = {k}" for k in frame["k"]]

    has_inertia = "inertia" in frame.columns and frame["inertia"].notna().any()
    has_bic = "bic" in frame.columns and frame["bic"].notna().any()
    fig = make_subplots(specs=[[{"secondary_y": bool(has_inertia or has_bic)}]])

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=frame["silhouette"].fillna(0.0),
            marker_color=colors,
            text=[f"{v:.4f}" if v is not None else "Indefinido" for v in frame["silhouette"]],
            textposition="auto",
            name="Silhouette Score [-1, +1]",
        ),
        secondary_y=False,
    )

    aux_title = ""
    if has_inertia:
        aux_title = "Inércia (WCSS)"
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=frame["inertia"],
                mode="lines+markers",
                line={"color": "#22c55e", "width": 2.5},
                marker={"size": 8},
                name="Inércia (WCSS)",
            ),
            secondary_y=True,
        )
    elif has_bic:
        aux_title = "BIC (menor melhor)"
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=frame["bic"],
                mode="lines+markers",
                line={"color": "#a855f7", "width": 2.5},
                marker={"size": 8},
                name="BIC",
            ),
            secondary_y=True,
        )

    apply_standard_layout(
        fig,
        title=f"Comparação K = 2, 3 e 4 ({k_comp.get('algorithm_used', 'Algoritmo')})",
        x_title="Número de Clusters (K)",
        y_title="Silhouette Score [-1, +1]",
        legend_title="Métricas",
        show_legend=True,
        height=400,
    )
    if aux_title:
        fig.update_yaxes(title_text=aux_title, secondary_y=True, showgrid=False)
    fig.update_yaxes(range=[0, max(0.45, float(frame["silhouette"].fillna(0).max()) * 1.28)], secondary_y=False)
    return pio.to_json(fig)


def build_algorithms_comparison_figure(algo_comp: dict) -> str:
    """Painel duplo comparando Silhouette Score (esquerda) e Cobertura % (direita)."""
    rows = algo_comp.get("rows", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        fig = go.Figure()
        apply_standard_layout(fig, title="Comparação dos 5 Algoritmos — Sem Dados", x_title="Algoritmo", y_title="Score")
        return pio.to_json(fig)

    best_algo = algo_comp.get("best_algorithm")
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Silhouette Score (atenção ao universo avaliado)",
            "Cobertura Efetiva dos Registros (%)",
        ),
        horizontal_spacing=0.12,
    )

    sil_colors = [
        "#64748b" if row.get("silhouette") is None
        else (ACCENT_COLOR if row["key"] == best_algo else ("#f59e0b" if row.get("partial_coverage") else "#38bdf8"))
        for row in rows
    ]
    cov_colors = ["#22c55e" if float(row["coverage_pct"]) == 100.0 else "#f59e0b" for row in rows]

    fig.add_trace(
        go.Bar(
            x=frame["name"],
            y=frame["silhouette"].fillna(0.0),
            marker_color=sil_colors,
            text=[
                f"{r['silhouette']:.4f}*" if (r["silhouette"] is not None and r.get("partial_coverage"))
                else (f"{r['silhouette']:.4f}" if r["silhouette"] is not None else "Indefinido")
                for r in rows
            ],
            textposition="auto",
            customdata=frame["eval_note"],
            hovertemplate="%{x}<br>Silhouette: %{text}<br>Universo: %{customdata}<extra></extra>",
            name="Silhouette Score",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=frame["name"],
            y=frame["coverage_pct"],
            marker_color=cov_colors,
            text=[f"{float(c):.1f}%" for c in frame["coverage_pct"]],
            textposition="auto",
            customdata=[f"{r['grouped_count']}/{r['total_count']}" for r in rows],
            hovertemplate="%{x}<br>Cobertura: %{y:.1f}% (%{customdata})<extra></extra>",
            name="Cobertura (%)",
        ),
        row=1,
        col=2,
    )

    apply_standard_layout(
        fig,
        title="Comparação dos 5 Algoritmos (* = somente agrupados, sem ruído)",
        x_title="Algoritmo de Clustering",
        y_title="Valor da Métrica",
        legend_title="Dimensão",
        show_legend=True,
        height=440,
    )
    fig.update_layout(margin={"t": 78, "b": 88})
    fig.update_xaxes(title_text="Algoritmo", row=1, col=2)
    fig.update_yaxes(title_text="Silhouette Score [-1, +1]", row=1, col=1)
    fig.update_yaxes(title_text="Cobertura (%)", range=[0, 112], row=1, col=2)
    return pio.to_json(fig)


def build_team_cluster_distribution_figure(team_matrix: dict) -> str:
    """Barras empilhadas 100% da composição Equipe × Cluster (incluindo Ruído quando aplicável)."""
    cols = team_matrix.get("columns", [])
    rows = team_matrix.get("rows", [])
    if not rows or not cols:
        fig = go.Figure()
        apply_standard_layout(fig, title="Distribuição Equipe × Cluster — Indisponível", x_title="Equipe", y_title="%")
        return pio.to_json(fig)

    teams = [r["team"] for r in rows]
    fig = go.Figure()
    for col in cols:
        cid = col["cluster_id"]
        y_vals = [r["pcts"].get(cid, 0.0) for r in rows]
        c_vals = [r["counts"].get(cid, 0) for r in rows]
        totals = [r["total"] for r in rows]
        fig.add_trace(
            go.Bar(
                x=teams,
                y=y_vals,
                name=col["name"],
                marker_color=col["color"],
                customdata=list(zip(c_vals, totals)),
                hovertemplate="%{x} · " + col["name"] + ": %{y:.1f}% (%{customdata[0]}/%{customdata[1]})<extra></extra>",
            )
        )

    apply_standard_layout(
        fig,
        title="Distribuição Percentual por Equipe e Cluster (% sobre o total de observações da equipe)",
        x_title="Equipe (NBA)",
        y_title="Proporção das Partidas (%)",
        legend_title="Cluster",
        height=420,
    )
    fig.update_layout(barmode="stack", yaxis={"range": [0, 102]})
    return pio.to_json(fig)


def build_dbscan_sensitivity_figure(dbscan_grid: dict) -> str:
    """Sensibilidade do DBSCAN a ε e minPts separando Silhouette (agrupados) vs. Cobertura (%)."""
    rows = dbscan_grid.get("rows", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        fig = go.Figure()
        apply_standard_layout(fig, title="Sensibilidade do DBSCAN — Sem Dados", x_title="ε", y_title="Métrica")
        return pio.to_json(fig)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Silhouette (somente agrupados; ausente se K<2)", "Cobertura dos Dados Agrupados (%)"),
        horizontal_spacing=0.12,
    )
    colors = {2: "#38bdf8", 3: ACCENT_COLOR, 4: "#22c55e", 5: "#a855f7"}
    for ms_val, sub in frame.groupby("min_samples"):
        col_hex = colors.get(int(ms_val), "#94a3b8")
        sub_sorted = sub.sort_values("eps")
        fig.add_trace(
            go.Scatter(
                x=sub_sorted["eps"],
                y=sub_sorted["silhouette"],
                mode="lines+markers",
                name=f"minPts={int(ms_val)}",
                line={"color": col_hex, "width": 2},
                connectgaps=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub_sorted["eps"],
                y=sub_sorted["coverage_pct"],
                mode="lines+markers",
                name=f"minPts={int(ms_val)} (cob.)",
                line={"color": col_hex, "width": 2, "dash": "dot"},
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    apply_standard_layout(
        fig,
        title="Sensibilidade do DBSCAN — Raio ε vs. Mínimo de Vizinhos (minPts)",
        x_title="Raio de Vizinhança (ε · unidades Z-score)",
        y_title="Indicador",
        legend_title="Configuração",
        height=400,
    )
    fig.update_yaxes(title_text="Silhouette [-1, +1]", row=1, col=1)
    fig.update_yaxes(title_text="Cobertura (%)", range=[0, 105], row=1, col=2)
    return pio.to_json(fig)


def build_gmm_covariance_figure(gmm_comp: dict) -> str:
    """Compara AIC e BIC entre estruturas de covariância do GMM anotando parâmetros livres p."""
    rows = gmm_comp.get("rows", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        fig = go.Figure()
        apply_standard_layout(fig, title="Covariâncias GMM — Sem Dados", x_title="Covariância", y_title="BIC / AIC")
        return pio.to_json(fig)

    labels = [f"{r['covariance_type']} (p={r['n_free_params']})" for r in rows]
    fig = go.Figure(
        data=[
            go.Bar(x=labels, y=frame["bic"], name="BIC (menor preferível)", marker_color=ACCENT_COLOR),
            go.Bar(x=labels, y=frame["aic"], name="AIC (menor preferível)", marker_color="#38bdf8"),
        ]
    )
    apply_standard_layout(
        fig,
        title="GMM — Critérios de Informação (BIC / AIC) e Parâmetros Livres por Covariância",
        x_title="Tipo de Covariância (p = parâmetros livres)",
        y_title="Critério de Informação (menor = maior parcimônia)",
        legend_title="Critério",
        height=390,
    )
    fig.update_layout(barmode="group")
    return pio.to_json(fig)


def build_pts_ast_correlation_figure(prepared: PreparedClusteringData, result, pts_ast_info: dict) -> str:
    """Gráfico complementar PTS × AST com associação descritiva (Pearson r e Spearman rho)."""
    df_w = prepared.work_df.copy()
    if "PTS" not in df_w.columns or "AST" not in df_w.columns or df_w.empty:
        fig = go.Figure()
        apply_standard_layout(fig, title="PTS × AST — Dados Indisponíveis", x_title="AST", y_title="PTS")
        return pio.to_json(fig)

    from src.config import CLUSTER_PALETTE, NOISE_COLOR

    fig = go.Figure()
    for cid in sorted(int(c) for c in set(result.labels)):
        mask = result.labels == cid
        cname = "Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}"
        color = NOISE_COLOR if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=df_w.loc[mask, "AST"],
                y=df_w.loc[mask, "PTS"],
                mode="markers",
                name=cname,
                marker={"color": color, "size": 8, "opacity": 0.78},
            )
        )
    r_v = pts_ast_info.get("pearson_scope")
    rho_v = pts_ast_info.get("spearman_scope")
    stat_str = f"r = {r_v:.4f} | rho = {rho_v:.4f}" if (r_v is not None and rho_v is not None) else "Correlação indisponível"
    apply_standard_layout(
        fig,
        title=f"Associação Descritiva PTS × AST ({stat_str} · N={len(df_w)})",
        x_title="Assistências por jogo (AST · unid.)",
        y_title="Pontos por jogo (PTS · pts)",
        legend_title="Grupo",
        height=390,
    )
    return pio.to_json(fig)


def build_reb_pts_quadrants_figure(prepared: PreparedClusteringData, result, pts_ast_info: dict) -> str:
    """Gráfico complementar REB × PTS com linhas de referência média demarcando 4 quadrantes."""
    df_w = prepared.work_df.copy()
    if "REB" not in df_w.columns or "PTS" not in df_w.columns or df_w.empty:
        fig = go.Figure()
        apply_standard_layout(fig, title="REB × PTS — Dados Indisponíveis", x_title="REB", y_title="PTS")
        return pio.to_json(fig)

    from src.config import CLUSTER_PALETTE, NOISE_COLOR

    fig = go.Figure()
    for cid in sorted(int(c) for c in set(result.labels)):
        mask = result.labels == cid
        cname = "Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}"
        color = NOISE_COLOR if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
        texts = df_w.loc[mask, TEAM_COL].tolist() if TEAM_COL in df_w.columns else None
        fig.add_trace(
            go.Scatter(
                x=df_w.loc[mask, "REB"],
                y=df_w.loc[mask, "PTS"],
                mode="markers+text" if prepared.scope == "all_teams" else "markers",
                text=texts if prepared.scope == "all_teams" else None,
                textposition="top center",
                name=cname,
                marker={"color": color, "size": 9, "opacity": 0.80},
            )
        )
    reb_ref = float(pts_ast_info.get("reb_ref_mean", df_w["REB"].mean()))
    pts_ref = float(pts_ast_info.get("pts_ref_mean", df_w["PTS"].mean()))
    fig.add_vline(x=reb_ref, line_dash="dash", line_color="#94a3b8", annotation_text=f"Média REB={reb_ref:.1f}")
    fig.add_hline(y=pts_ref, line_dash="dash", line_color="#94a3b8", annotation_text=f"Média PTS={pts_ref:.1f}")
    apply_standard_layout(
        fig,
        title=f"Quadrantes REB × PTS frente à Média do Recorte (N={len(df_w)})",
        x_title="Rebotes Totais por jogo (REB · unid.)",
        y_title="Pontos por jogo (PTS · pts)",
        legend_title="Grupo",
        height=400,
    )
    return pio.to_json(fig)


def build_dendrogram_figure(
    prepared: PreparedClusteringData,
    *,
    linkage_method: str = "ward",
    metric: str = "euclidean",
) -> str:
    """Dendrograma hierárquico compatível com todos os critérios de linkage."""
    if len(prepared.X_scaled) < 2:
        fig = go.Figure()
        apply_standard_layout(fig, title="Dendrograma — Amostra Insuficiente", x_title="Observações", y_title="Distância")
        return pio.to_json(fig)

    Z = compute_hierarchical_linkage(prepared, linkage_method=linkage_method, metric=metric)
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
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line={"color": "#38bdf8", "width": 2},
            name=f"Ligação Hierárquica ({linkage_method})",
        )
    )
    tick_vals = [5 + 10 * i for i in range(len(dend["ivl"]))]
    fig.update_xaxes(tickvals=tick_vals, ticktext=dend["ivl"], tickangle=-45)
    apply_standard_layout(
        fig,
        title=f"Dendrograma Hierárquico (Linkage: {linkage_method} · Métrica: {metric})",
        x_title="Franquia (NBA)" if prepared.scope == "all_teams" else "Grupos / Observações (ramos truncados)",
        y_title="Distância de Fusão (espaço padronizado σ)",
        legend_title="Hierarquia",
        height=420,
    )
    return pio.to_json(fig)
