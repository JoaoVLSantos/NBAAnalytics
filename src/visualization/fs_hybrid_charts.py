"""
fs_hybrid_charts.py
===================
Gráficos Plotly para consolidação híbrida, concordância, estabilidade temporal,
avaliação complementar Ridge e diagnósticos estruturais do Projeto 3.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from src.feature_selection.contracts_hybrid import (
    HybridRankingResult,
    SelectionEvaluationReport,
    TemporalStabilityReport,
)
from src.feature_selection.diagnostics import DiagnosticsBundle
from src.visualization.plotly_theme import apply_standard_layout


def _json_fig(fig: go.Figure) -> str:
    return pio.to_json(fig, validate=False)


def _fmt_pt(val: float | None, dec: int = 3) -> str:
    if val is None or not np.isfinite(float(val)):
        return "Indisponível"
    return f"{float(val):,.{dec}f}".replace(",", " ").replace(".", ",")


def build_hybrid_ranking_figure(hybrid: HybridRankingResult, *, top_k: int | None = None) -> str | None:
    """Barras horizontais dos postos médios agregados (menor posto médio = melhor consenso)."""
    if not hybrid.applicable or not hybrid.full_ranking:
        return None
    entries = hybrid.top_k(top_k) if (top_k and hybrid.has_discriminative_signal) else hybrid.full_ranking
    if not entries:
        return None
    ordered = list(reversed(entries))
    feats = [e.feature for e in ordered]
    means = [float(e.mean_rank) for e in ordered]
    colors = ["#f97316" if e.in_top_3 else ("#38bdf8" if e.in_top_5 else "#64748b") for e in ordered]
    hovers = [
        (
            f"<b>{e.feature}</b> (#{_fmt_pt(e.rank, 1)})<br>"
            f"Posto médio R̄ = {_fmt_pt(e.mean_rank, 3)} | DP entre métodos = {_fmt_pt(e.rank_dispersion, 2)}<br>"
            f"Presença Top 5: {e.top_k_consensus.get('top_5', 0)}/{e.methods_count} métodos"
        )
        for e in ordered
    ]
    cfg = hybrid.effective_config
    fig = go.Figure(
        go.Bar(
            x=means, y=feats, orientation="h", marker_color=colors,
            text=[f"#{_fmt_pt(e.rank, 1)} (R̄={_fmt_pt(e.mean_rank, 2)})" for e in ordered],
            textposition="outside", hovertext=hovers, hoverinfo="text",
        )
    )
    apply_standard_layout(
        fig,
        title=f"Ranking Híbrido Consolidado (Menor R̄ = Topo) — {cfg.get('team')} / {cfg.get('target')}",
        x_title=f"Posto médio ponderado R̄ em U (escala 1 a {len(hybrid.common_universe)})",
        y_title="Atributo no Universo Comum U",
        show_legend=False,
        height=max(390, min(700, 120 + 26 * len(feats))),
    )
    return _json_fig(fig)


def build_hybrid_heatmap_figure(hybrid: HybridRankingResult, *, top_k: int | None = None) -> str | None:
    """Heatmap interativo de postos individuais dentro de U por método participante."""
    if not hybrid.applicable or not hybrid.full_ranking or not hybrid.participating_methods:
        return None
    entries = hybrid.top_k(top_k) if (top_k and hybrid.has_discriminative_signal) else hybrid.full_ranking
    if not entries:
        return None
    ordered = list(reversed(entries))
    methods = list(hybrid.participating_methods)
    method_labels = dict(hybrid.interpretation_evidence.get("method_labels", {}))
    x_cols = [method_labels.get(m, m) for m in methods]
    y_rows = [e.feature for e in ordered]
    z_vals = [[float(e.individual_ranks.get(m, len(hybrid.common_universe))) for m in methods] for e in ordered]
    txt_mat = [[_fmt_pt(e.individual_ranks.get(m), 1) for m in methods] for e in ordered]

    fig = go.Figure(
        go.Heatmap(
            z=z_vals, x=x_cols, y=y_rows, text=txt_mat, texttemplate="%{text}",
            colorscale="YlOrRd_r", colorbar={"title": "Posto em U (1=melhor)"},
            hovertemplate="Atributo: %{y}<br>Método: %{x}<br>Posto em U: %{text}<extra></extra>",
        )
    )
    cfg = hybrid.effective_config
    apply_standard_layout(
        fig,
        title=f"Mapa de Postos Individuais no Universo Comum U — {cfg.get('team')} / {cfg.get('target')}",
        x_title="Técnica Participante",
        y_title="Atributo Comparável",
        show_legend=False,
        height=max(410, min(720, 130 + 25 * len(y_rows))),
    )
    return _json_fig(fig)


def build_agreement_heatmap_figure(
    agreement: Mapping[str, Any],
    *,
    matrix_key: str = "spearman_matrix",
    title_suffix: str = "Correlação de Spearman entre Rankings",
) -> str | None:
    """Heatmap de concordância entre métodos (trata pares constantes como 'Indef.' sem 0 falso)."""
    if matrix_key == "jaccard_top5":
        mat = dict(agreement.get("jaccard_matrices", {}).get("top_5", {}))
        zmin, zmax, ctitle = 0.0, 1.0, "Jaccard Top 5"
    else:
        mat = dict(agreement.get(matrix_key, {}))
        zmin, zmax, ctitle = -1.0, 1.0, "Correlação"

    cols = list(mat.get("columns", []))
    vals = mat.get("values", [])
    if not cols or not vals:
        return None
    z_clean = [[(None if v is None or not np.isfinite(float(v)) else float(v)) for v in row] for row in vals]
    text_mat = [["Indef." if v is None else _fmt_pt(v, 3) for v in row] for row in z_clean]

    fig = go.Figure(
        go.Heatmap(
            z=z_clean, x=cols, y=cols, text=text_mat, texttemplate="%{text}",
            zmin=zmin, zmax=zmax, colorscale="RdBu" if zmin < 0 else "Blues",
            colorbar={"title": ctitle},
            hovertemplate="%{y} × %{x}: %{text}<extra></extra>",
        )
    )
    apply_standard_layout(
        fig,
        title=f"Matriz de Concordância — {title_suffix} (U = {agreement.get('n_comparable_attributes', 0)} atributos)",
        x_title="Método",
        y_title="Método",
        show_legend=False,
        height=400,
    )
    return _json_fig(fig)


def build_stability_folds_figure(stability: TemporalStabilityReport) -> str | None:
    """Visualiza dispersão de postos (mín–máx e média) e frequência no Top 5 nos 3 folds."""
    if not stability.applicable or not stability.hybrid_stability.get("applicable"):
        return None
    f_stats = dict(stability.hybrid_stability.get("feature_stats", {}))
    if not f_stats:
        return None
    sorted_feats = sorted(
        f_stats.keys(),
        key=lambda f: (float(f_stats[f].get("mean_rank") or 999.0), -int(f_stats[f].get("top_5_count", 0)), f),
    )[:12]
    ordered = list(reversed(sorted_feats))
    means = [float(f_stats[f]["mean_rank"]) for f in ordered]
    err_plus = [float(f_stats[f]["rank_max"]) - float(f_stats[f]["mean_rank"]) for f in ordered]
    err_minus = [float(f_stats[f]["mean_rank"]) - float(f_stats[f]["rank_min"]) for f in ordered]
    freq_labels = [f"{int(f_stats[f]['top_5_count'])}/{stability.n_folds} no Top 5" for f in ordered]

    fig = go.Figure(
        go.Scatter(
            x=means, y=ordered, mode="markers+text", text=freq_labels, textposition="middle right",
            marker={"color": "#f97316", "size": 10},
            error_x={"type": "data", "symmetric": False, "array": err_plus, "arrayminus": err_minus, "color": "#38bdf8"},
            hovertemplate="<b>%{y}</b><br>Posto médio nos folds: %{x:.2f}<br>%{text}<extra></extra>",
        )
    )
    apply_standard_layout(
        fig,
        title="Estabilidade Temporal do Ranking Híbrido nos 3 Treinos Expansivos (Folds Sobrepostos)",
        x_title="Posto médio nos folds (barras = amplitude mín–máx; menor = topo)",
        y_title="Atributo (Top 12)",
        show_legend=False,
        height=max(410, 120 + 28 * len(ordered)),
    )
    return _json_fig(fig)


def build_selection_eval_figure(report: SelectionEvaluationReport, target: str) -> str | None:
    """Compara MAE de validação entre baselines, conjunto completo e Top 3/5/10 (Pipeline Ridge)."""
    cs = report.comparable_summary
    labels = ["Baseline Média", "Baseline Último", "Completo Elegível", "Top 3", "Top 5", "Top 10"]
    keys = [
        ("baseline_mean_train", "#94a3b8"),
        ("baseline_last_observed", "#64748b"),
        ("full", "#f43f5e"),
        ("top_3", "#38bdf8"),
        ("top_5", "#f97316"),
        ("top_10", "#a3e635"),
    ]
    maes = [cs.get(k, {}).get("mean_eval_mae") for k, _ in keys]
    colors = [col for _, col in keys]
    if all(v is None for v in maes):
        return None
    fig = go.Figure(
        go.Bar(
            x=labels, y=[float(v or 0.0) for v in maes], marker_color=colors,
            text=[_fmt_pt(v, 3) for v in maes], textposition="outside",
            hovertemplate="Conjunto: %{x}<br>MAE médio validação = %{y:.4f}<extra></extra>",
        )
    )
    scope_tag = "Escopo A (Reconstrução — NÃO Previsão)" if report.scope == "contemporaneo" else "Escopo B (Temporal — Folds Dev)"
    apply_standard_layout(
        fig,
        title=f"Avaliação Comparativa ({report.estimator_name} · {scope_tag})",
        x_title="Conjunto de Preditores Selecionado Intra-Fold",
        y_title=f"MAE médio na validação ({target})",
        show_legend=False,
        height=400,
    )
    return _json_fig(fig)


def build_diagnostics_corr_figure(bundle: DiagnosticsBundle) -> str | None:
    """Heatmap de correlação de Pearson entre preditores avaliados em Diagnósticos."""
    red = dict(bundle.redundancy_summary)
    pmat = dict(red.get("pearson_matrix", {}))
    cols = list(pmat.get("columns", []))
    vals = pmat.get("values", [])
    if not cols or not vals:
        return None
    z_clean = [[(None if v is None or not np.isfinite(float(v)) else float(v)) for v in row] for row in vals]
    fig = go.Figure(
        go.Heatmap(
            z=z_clean, x=cols, y=cols, zmin=-1.0, zmax=1.0, colorscale="RdBu_r",
            colorbar={"title": "Pearson r"},
            hovertemplate="%{y} × %{x}: r = %{z:.3f}<extra></extra>",
        )
    )
    apply_standard_layout(
        fig,
        title=f"Matriz de Redundância Linear entre Preditores X ({bundle.p_eligible} atributos)",
        x_title="Preditor",
        y_title="Preditor",
        show_legend=False,
        height=max(420, min(680, 140 + 20 * len(cols))),
    )
    return _json_fig(fig)


def build_diagnostics_skew_figure(bundle: DiagnosticsBundle) -> str | None:
    """Barras de assimetria G1 dos preditores no recorte (sinalizando |G1| >= 1,0)."""
    rows = [r for r in bundle.univariate_profile if r.get("skewness") is not None and np.isfinite(float(r["skewness"]))]
    if not rows:
        return None
    rows_sorted = sorted(rows, key=lambda r: abs(float(r["skewness"])))[-14:]
    feats = [str(r["feature"]) for r in rows_sorted]
    skews = [float(r["skewness"]) for r in rows_sorted]
    colors = ["#f43f5e" if abs(v) >= 1.0 else "#38bdf8" for v in skews]
    fig = go.Figure(
        go.Bar(
            y=feats, x=skews, orientation="h", marker_color=colors,
            text=[_fmt_pt(v, 2) for v in skews], textposition="outside",
            hovertemplate="<b>%{y}</b><br>Assimetria G₁ = %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=1.0, line_dash="dash", line_color="#fbbf24", line_width=1.4)
    fig.add_vline(x=-1.0, line_dash="dash", line_color="#fbbf24", line_width=1.4)
    apply_standard_layout(
        fig,
        title=f"Assimetria (G₁) dos Preditores no Recorte ({bundle.data_scope_label})",
        x_title="Coeficiente de Assimetria G₁ (adimensional; linhas em ±1,0)",
        y_title="Preditor Avaliado",
        show_legend=False,
        height=max(390, 120 + 26 * len(feats)),
    )
    return _json_fig(fig)
