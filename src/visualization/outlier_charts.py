"""
outlier_charts.py
=================
Construtores de gráficos Plotly específicos para a análise de outliers
(escopo univariado 1D, projeção visual multivariada 7D, histograma de escores
e comparativo entre métodos).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import ACCENT_COLOR, NOISE_COLOR
from src.data_prep import DATA_DICTIONARY, TEAM_COL
from src.outlier_detection import iqr_bounds

from .plotly_theme import apply_standard_layout, format_axis_label


def build_univariate_outlier_figure(
    subset: pd.DataFrame,
    variable: str,
    active_result: dict[str, Any],
) -> str | None:
    """Dispersão temporal + boxplot marginal 1D sincronizado com a máscara do detector ativo."""
    if subset.empty or variable not in subset.columns:
        return None

    axis_label = format_axis_label(variable)
    mask = active_result["mask"].reindex(subset.index, fill_value=False)
    plot_df = subset.copy()
    is_noise = active_result.get("method") == "dbscan"
    pos_label = "Ruído (-1)" if is_noise else "Outlier"
    if not active_result.get("applicable", True):
        plot_df["Status"] = "Indisponível (Não aplicável)"
    else:
        plot_df["Status"] = np.where(mask, pos_label, "Normal")

    x_col = "GAME_DATE" if "GAME_DATE" in plot_df.columns else plot_df.index
    fig = px.scatter(
        plot_df,
        x=x_col,
        y=variable,
        color="Status",
        marginal_y="box",
        color_discrete_map={
            "Normal": "#38bdf8",
            "Outlier": ACCENT_COLOR,
            "Ruído (-1)": ACCENT_COLOR,
            "Indisponível (Não aplicável)": NOISE_COLOR,
        },
        hover_data=[c for c in [TEAM_COL, "MATCHUP", "PTS", "REB", "AST"] if c in plot_df.columns],
        labels={variable: axis_label, "GAME_DATE": "Data do Jogo (AAAA-MM-DD)", "Status": "Classificação"},
        template="plotly_dark",
        opacity=0.85,
    )

    method = active_result.get("method", "iqr")
    clean_s = pd.to_numeric(subset[variable], errors="coerce").dropna()
    if method in ("iqr", "iqr_ext") and not clean_s.empty:
        lower_mod, upper_mod = iqr_bounds(clean_s, k=1.5)
        lower_ext, upper_ext = iqr_bounds(clean_s, k=3.0)
        fig.add_hline(y=lower_mod, line_dash="dash", line_color="#a3e635", line_width=1.4, row=1, col=1)
        fig.add_hline(y=upper_mod, line_dash="dash", line_color="#f87171", line_width=1.4, row=1, col=1)
        fig.add_hline(y=lower_ext, line_dash="dot", line_color="#facc15", line_width=1.1, row=1, col=1)
        fig.add_hline(y=upper_ext, line_dash="dot", line_color="#facc15", line_width=1.1, row=1, col=1)
    elif method == "zscore" and len(clean_s) > 1 and float(clean_s.std(ddof=1)) > 0:
        m_val, std_val = float(clean_s.mean()), float(clean_s.std(ddof=1))
        fig.add_hline(y=m_val - 3.0 * std_val, line_dash="dash", line_color="#a3e635", line_width=1.4, row=1, col=1)
        fig.add_hline(y=m_val + 3.0 * std_val, line_dash="dash", line_color="#f87171", line_width=1.4, row=1, col=1)
    elif method == "mod_zscore" and active_result.get("applicable"):
        det = active_result.get("details", {})
        md_val, mad_val = det.get("median"), det.get("mad")
        if md_val is not None and mad_val:
            delta = (3.5 * mad_val) / 0.6745
            fig.add_hline(y=md_val - delta, line_dash="dash", line_color="#a3e635", line_width=1.4, row=1, col=1)
            fig.add_hline(y=md_val + delta, line_dash="dash", line_color="#f87171", line_width=1.4, row=1, col=1)

    apply_standard_layout(
        fig,
        title=f"Escopo Univariado (1D) — {DATA_DICTIONARY.get(variable, {}).get('label', variable)} · {active_result.get('method_label', method)}",
        x_title="Data do Jogo (AAAA-MM-DD)" if x_col == "GAME_DATE" else "Índice da Partida",
        y_title=axis_label,
        legend_title="Classificação (1D)",
        height=440,
    )
    return pio.to_json(fig)


def build_multivariate_outlier_figure(
    subset: pd.DataFrame,
    target_vars: list[str],
    active_result: dict[str, Any],
    *,
    vis_mode: str = "pca",
    vis_x: str = "PTS",
    vis_y: str = "AST",
) -> dict[str, Any] | None:
    """Projeta anomalias calculadas em 7D sobre PCA 2D ou par X×Y escolhidos apenas para visualização."""
    clean_df = subset.dropna(subset=target_vars).copy()
    if len(clean_df) < 3:
        return None

    mask = active_result["mask"].reindex(clean_df.index, fill_value=False)
    pos_label = "Ruído DBSCAN (7D)" if active_result.get("method") == "dbscan" else "Anomalia (7D)"
    clean_df["Status"] = np.where(mask, pos_label, "Normal") if active_result.get("applicable", True) else "Indisponível (Não aplicável)"
    if "GAME_DATE" in clean_df.columns and pd.api.types.is_datetime64_any_dtype(clean_df["GAME_DATE"]):
        clean_df["GAME_DATE"] = clean_df["GAME_DATE"].dt.strftime("%Y-%m-%d")

    hover_cols = [c for c in [TEAM_COL, "GAME_DATE", "MATCHUP", *target_vars] if c in clean_df.columns]

    explained_total = None
    if vis_mode == "pca":
        X_scaled = StandardScaler().fit_transform(clean_df[target_vars].to_numpy(dtype=float))
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        var_ratios = [round(float(v * 100.0), 1) for v in pca.explained_variance_ratio_]
        explained_total = round(sum(var_ratios), 1)
        clean_df["PC1"] = coords[:, 0]
        clean_df["PC2"] = coords[:, 1]
        x_col, y_col = "PC1", "PC2"
        x_title = f"Componente Principal 1 — PC1 ({var_ratios[0]:.1f}% var.)"
        y_title = f"Componente Principal 2 — PC2 ({var_ratios[1]:.1f}% var.)"
        title = (
            f"Detecção 7D ({active_result.get('method', '').upper()}) projetada em PCA 2D "
            f"({explained_total:.1f}% da variância explicada)"
        )
        note = (
            f"Projeção linear PCA 2D (retém {explained_total:.1f}% da variância das 7 variáveis). "
            "A classificação de anomalias foi calculada no espaço completo de 7 dimensões; pontos anômalos "
            "em 7D podem não parecer isolados em apenas 2 componentes."
        )
    else:
        x_col = vis_x if vis_x in clean_df.columns else target_vars[0]
        y_col = vis_y if vis_y in clean_df.columns else target_vars[min(2, len(target_vars) - 1)]
        x_title = format_axis_label(x_col)
        y_title = format_axis_label(y_col)
        title = f"Detecção 7D ({active_result.get('method', '').upper()}) exibida em {x_col} × {y_col}"
        note = (
            f"Os eixos ({x_col} × {y_col}) servem apenas para inspeção visual; o algoritmo avaliou "
            f"simultaneamente todas as {len(target_vars)} variáveis ({', '.join(target_vars)})."
        )

    fig = px.scatter(
        clean_df,
        x=x_col,
        y=y_col,
        color="Status",
        color_discrete_map={
            "Normal": "#38bdf8",
            "Anomalia (7D)": ACCENT_COLOR,
            "Ruído DBSCAN (7D)": ACCENT_COLOR,
            "Indisponível (Não aplicável)": NOISE_COLOR,
        },
        hover_data=hover_cols,
        template="plotly_dark",
        opacity=0.85,
    )
    apply_standard_layout(
        fig,
        title=title,
        x_title=x_title,
        y_title=y_title,
        legend_title="Classificação (7D)",
        height=440,
    )
    return {"graph_json": pio.to_json(fig), "note": note, "explained_total": explained_total}


def build_score_or_comparison_figure(
    method_cards: list[dict[str, Any]],
    active_result: dict[str, Any],
) -> str:
    """Distribuição de escores do método ativo (quando aplicável) ou barras comparativas do escopo."""
    scores = active_result.get("scores")
    threshold = active_result.get("threshold")
    if active_result.get("applicable") and scores is not None and isinstance(threshold, (int, float)):
        mask = active_result["mask"].reindex(scores.index, fill_value=False)
        frame = pd.DataFrame({
            "score": scores.to_numpy(dtype=float),
            "Status": np.where(mask, "Classificado", "Normal"),
        })
        fig = px.histogram(
            frame,
            x="score",
            color="Status",
            nbins=35,
            color_discrete_map={"Normal": "#38bdf8", "Classificado": ACCENT_COLOR},
            template="plotly_dark",
            opacity=0.85,
        )
        fig.add_vline(x=float(threshold), line_dash="dash", line_color="#facc15", line_width=2.0)
        apply_standard_layout(
            fig,
            title=f"Distribuição de Escores · {active_result.get('method_label', '')}",
            x_title=active_result.get("score_label", "Escore"),
            y_title="Frequência absoluta (partidas)",
            legend_title="Classificação",
            height=340,
        )
        return pio.to_json(fig)

    labels = [c["label"] for c in method_cards]
    counts = [c["count"] if c["applicable"] and c["count"] is not None else 0 for c in method_cards]
    texts = [str(c["count"]) if c["applicable"] and c["count"] is not None else "Não aplicável" for c in method_cards]
    colors = [
        ACCENT_COLOR if c["key"] == active_result.get("method") else ("#38bdf8" if c["applicable"] else NOISE_COLOR)
        for c in method_cards
    ]
    fig = go.Figure(go.Bar(x=counts, y=labels, orientation="h", marker_color=colors, text=texts, textposition="outside", cliponaxis=False))
    apply_standard_layout(
        fig,
        title="Comparativo de Detecções no Escopo Ativo",
        x_title="Quantidade detectada (n.º de partidas)",
        y_title="Método",
        show_legend=False,
        height=340,
    )
    fig.update_layout(margin={"l": 190, "r": 36, "t": 64, "b": 52})
    return pio.to_json(fig)
