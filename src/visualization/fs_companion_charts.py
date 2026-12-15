"""
fs_companion_charts.py
======================
Gráficos complementares específicos de cada um dos 7 métodos do Projeto 3:
- Pearson: dispersão dos atributos principais vs. alvo na série de desenvolvimento.
- Spearman: comparação pareada |ρ| Spearman vs. |r| Pearson nas mesmas observações.
- Significância OLS: comparação de erros padrão Clássico vs. HC3 vs. HAC (Newey-West).
- VIF: comparação pré-tratamento vs. pós-tratamento preservando "∞".
- Mutual Information: dispersão MI (nats) vs. |r| Pearson e sensibilidade k ∈ {2, 3, 5}.
- Random Forest: Permutation Importance (ΔMAE) com barras de erro ou MAE por fold vs. baseline.
- LASSO: curva de validação temporal MAE vs. log10(α) marcando α escolhido.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from src.config import CLUSTER_PALETTE
from src.feature_selection.contracts import MethodResult, PreparedFeatureSelectionData
from src.visualization.plotly_theme import apply_standard_layout


def _json_fig(fig: go.Figure) -> str:
    return pio.to_json(fig, validate=False)


def _fmt_pt(val: float | None, dec: int = 3) -> str:
    if val is None or not np.isfinite(float(val)):
        return "Indisponível"
    return f"{float(val):,.{dec}f}".replace(",", " ").replace(".", ",")


def build_pearson_scatter_figure(
    result: MethodResult,
    prepared: PreparedFeatureSelectionData,
    *,
    max_panels: int = 3,
) -> str | None:
    """Gráficos de dispersão dos atributos líderes no desenvolvimento frente ao alvo Y."""
    if not result.applicable or not result.full_ranking:
        return None
    top_entries = result.full_ranking[:max_panels]
    X_dev, y_dev, _ = prepared.get_exploratory_dev_data()
    cols = [e.feature for e in top_entries if e.feature in X_dev.columns]
    if not cols:
        return None

    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=[f"{c} (r={_fmt_pt(top_entries[i].signed_value, 3)})" for i, c in enumerate(cols)])
    y_vals = y_dev.to_numpy(dtype=float)
    cfg = prepared.effective_config

    for idx, col in enumerate(cols, start=1):
        x_vals = X_dev[col].to_numpy(dtype=float)
        color = CLUSTER_PALETTE[(idx - 1) % len(CLUSTER_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=x_vals.tolist(), y=y_vals.tolist(), mode="markers", name=col,
                marker={"color": color, "size": 7, "opacity": 0.8},
                hovertemplate=f"{col}: %{{x:.3f}}<br>{cfg.target}: %{{y:.2f}}<extra></extra>",
            ),
            row=1, col=idx,
        )
        if np.std(x_vals) > 1e-12:
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            xs = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 30)
            fig.add_trace(
                go.Scatter(
                    x=xs.tolist(), y=(slope * xs + intercept).tolist(), mode="lines",
                    name=f"Tendência {col}", line={"color": "#f8fafc", "dash": "dash", "width": 1.6},
                    showlegend=False,
                ),
                row=1, col=idx,
            )
        fig.update_xaxes(title_text=f"{col}", row=1, col=idx, automargin=True, gridcolor="rgba(148,163,184,0.14)")
        if idx == 1:
            fig.update_yaxes(title_text=f"Alvo {cfg.target}", row=1, col=idx, automargin=True, gridcolor="rgba(148,163,184,0.14)")
        else:
            fig.update_yaxes(automargin=True, gridcolor="rgba(148,163,184,0.14)", row=1, col=idx)

    apply_standard_layout(
        fig,
        title=f"Dispersão no Desenvolvimento (Top {len(cols)} Pearson vs. {cfg.target}) — {cfg.team}",
        legend_title="Atributo",
        height=400,
    )
    return _json_fig(fig)


def build_spearman_vs_pearson_figure(result: MethodResult, prepared: PreparedFeatureSelectionData) -> str | None:
    """Compara |ρ| (Spearman) vs. |r| (Pearson) sobre exatamente as mesmas observações."""
    if not result.applicable or not result.full_ranking:
        return None
    entries = [e for e in result.full_ranking if e.abs_value is not None and e.extra.get("pearson_r_equivalent") is not None]
    if not entries:
        return None
    ordered = list(reversed(entries[:12]))
    feats = [e.feature for e in ordered]
    sp_vals = [float(e.abs_value) for e in ordered]
    pe_vals = [abs(float(e.extra["pearson_r_equivalent"])) for e in ordered]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="|ρ| Spearman (postos)", y=feats, x=sp_vals, orientation="h", marker_color="#f97316"))
    fig.add_trace(go.Bar(name="|r| Pearson (linear)", y=feats, x=pe_vals, orientation="h", marker_color="#38bdf8"))
    fig.update_layout(barmode="group")
    cfg = prepared.effective_config
    apply_standard_layout(
        fig,
        title=f"Spearman vs. Pearson (Observações Equivalentes em dev) — {cfg.team} / {cfg.target}",
        x_title="Magnitude da correlação (adimensional, [0, 1])",
        y_title="Atributo (Top 12)",
        legend_title="Coeficiente",
        height=max(400, 130 + 30 * len(feats)),
    )
    return _json_fig(fig)


def build_uncertainty_comparison_figure(result: MethodResult, prepared: PreparedFeatureSelectionData) -> str | None:
    """Compara erros padrão Clássico, HC3 e HAC (Newey-West) sem substituir estimador indisponível."""
    unc_rows = list(result.interpretation_evidence.get("uncertainty_comparison", []))
    if not unc_rows:
        return None
    top_rows = unc_rows[:10]
    feats = [str(r["feature"]) for r in reversed(top_rows)]
    rev = list(reversed(top_rows))
    se_cl = [float(r["se_classic"]) if r.get("se_classic") is not None else None for r in rev]
    se_h3 = [float(r["se_hc3"]) if r.get("se_hc3") is not None else None for r in rev]
    se_ha = [float(r["se_hac"]) if r.get("se_hac") is not None else None for r in rev]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="EP Clássico OLS", y=feats, x=se_cl, orientation="h", marker_color="#64748b"))
    if any(v is not None for v in se_h3):
        fig.add_trace(go.Bar(name="EP HC3 (Principal)", y=feats, x=se_h3, orientation="h", marker_color="#f97316"))
    if any(v is not None for v in se_ha):
        fig.add_trace(go.Bar(name="EP HAC Newey-West (Sensib.)", y=feats, x=se_ha, orientation="h", marker_color="#38bdf8"))
    fig.update_layout(barmode="group")
    cfg = prepared.effective_config
    apply_standard_layout(
        fig,
        title=f"Comparação de Incerteza OLS (EP Clássico vs. HC3 vs. HAC) — {cfg.team} / {cfg.target}",
        x_title=f"Erro padrão estimado do coeficiente bruto β_j (unidade de {cfg.target} / unid. de X)",
        y_title="Preditor (Top 10)",
        legend_title="Estimador de Covariância",
        height=max(400, 130 + 32 * len(feats)),
    )
    return _json_fig(fig)


def build_vif_before_after_figure(result: MethodResult, prepared: PreparedFeatureSelectionData) -> str | None:
    """Contrasta VIF pré-tratamento vs. pós-tratamento preservando registro explícito de ∞."""
    if not result.applicable:
        return None
    pre_rows = list(result.interpretation_evidence.get("pre_treatment", []))
    post_map = {str(r["feature"]): r for r in result.interpretation_evidence.get("post_treatment", [])}
    if not pre_rows:
        return None

    sorted_pre = sorted(
        pre_rows,
        key=lambda r: (0 if r.get("vif_is_infinite") else 1, -(float(r["vif"]) if r.get("vif") is not None else -1.0)),
    )[:14]
    ordered = list(reversed(sorted_pre))
    finite_all = [
        float(r["vif"])
        for r in [*pre_rows, *post_map.values()]
        if r.get("vif") is not None and np.isfinite(float(r["vif"]))
    ]
    cap = max([20.0, *(1.15 * v for v in finite_all)]) if finite_all else 25.0

    feats = [str(r["feature"]) for r in ordered]
    pre_x = [cap if r.get("vif_is_infinite") else float(r.get("vif") or 0.0) for r in ordered]
    pre_txt = ["∞" if r.get("vif_is_infinite") else _fmt_pt(r.get("vif"), 1) for r in ordered]

    post_x = []
    post_txt = []
    for f in feats:
        pr = post_map.get(f)
        if pr is None:
            post_x.append(None)
            post_txt.append("Podada (identidade)")
        elif pr.get("vif_is_infinite"):
            post_x.append(cap)
            post_txt.append("∞")
        else:
            post_x.append(float(pr.get("vif") or 0.0))
            post_txt.append(_fmt_pt(pr.get("vif"), 1))

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Pré-tratamento", y=feats, x=pre_x, orientation="h", marker_color="#f43f5e", text=pre_txt, textposition="auto"))
    fig.add_trace(go.Bar(name="Pós-poda mínima", y=feats, x=post_x, orientation="h", marker_color="#38bdf8", text=post_txt, textposition="auto"))
    fig.add_vline(x=10.0, line_dash="dash", line_color="#fbbf24", line_width=1.5)
    fig.update_layout(barmode="group")
    apply_standard_layout(
        fig,
        title=f"Diagnóstico VIF Antes vs. Depois da Poda Estrutural — {prepared.effective_config.team}",
        x_title="VIF (adimensional; ∞ limitado visualmente com rótulo explícito)",
        y_title="Atributo (Top críticos)",
        legend_title="Etapa",
        height=max(420, 130 + 30 * len(feats)),
    )
    return _json_fig(fig)


def build_mi_vs_pearson_figure(result: MethodResult, prepared: PreparedFeatureSelectionData) -> str | None:
    """Dispersão MI (nats) vs. |r| Pearson para evidenciar possíveis padrões não lineares."""
    if not result.applicable or not result.full_ranking:
        return None
    pts = [e for e in result.full_ranking if e.score is not None and e.extra.get("pearson_r_equivalent") is not None]
    if not pts:
        return None
    x_abs_r = [abs(float(e.extra["pearson_r_equivalent"])) for e in pts]
    y_mi = [float(e.score) for e in pts]
    labels = [e.feature for e in pts]
    colors = ["#a3e635" if bool(e.extra.get("is_discrete_estimator")) else "#f97316" for e in pts]

    fig = go.Figure(
        go.Scatter(
            x=x_abs_r, y=y_mi, mode="markers+text", text=labels, textposition="top center",
            marker={"color": colors, "size": 10, "line": {"width": 1, "color": "#0f172a"}},
            hovertemplate="<b>%{text}</b><br>|r| Pearson = %{x:.3f}<br>MI = %{y:.4f} nats<extra></extra>",
        )
    )
    cfg = prepared.effective_config
    apply_standard_layout(
        fig,
        title=f"Informação Mútua vs. Correlação Linear |r| — {cfg.team} / {cfg.target}",
        x_title="|r| de Pearson (adimensional, dependência linear)",
        y_title="Informação Mútua I(X; Y) (nats, dependência geral)",
        show_legend=False,
        height=420,
    )
    return _json_fig(fig)


def build_rf_companion_figure(result: MethodResult, prepared: PreparedFeatureSelectionData) -> str | None:
    """Exibe Permutation Importance (ΔMAE com negativos) se calculada, ou MAE treino vs. validação por fold."""
    if not result.applicable:
        return None
    cfg = prepared.effective_config
    perm_on = bool(result.effective_config.get("compute_permutation"))
    if perm_on and result.full_ranking:
        ordered = sorted(
            result.full_ranking,
            key=lambda e: float(e.extra.get("perm_importance_mean") or -999.0),
        )[-12:]
        feats = [e.feature for e in ordered]
        means = [float(e.extra.get("perm_importance_mean") or 0.0) for e in ordered]
        stds = [float(e.extra.get("perm_importance_std_across_folds") or 0.0) for e in ordered]
        colors = ["#38bdf8" if v > 0 else "#f43f5e" for v in means]
        fig = go.Figure(
            go.Bar(
                y=feats, x=means, orientation="h", marker_color=colors,
                error_x={"type": "data", "array": stds, "visible": True, "color": "#cbd5e1"},
                hovertemplate="<b>%{y}</b><br>Queda média (−ΔMAE): %{x:.4f}<br>DP entre folds: ±%{error_x.array:.4f}<extra></extra>",
            )
        )
        fig.add_vline(x=0.0, line_color="#94a3b8", line_width=1.2)
        apply_standard_layout(
            fig,
            title=f"Permutation Importance Complementar (Validação dos Folds) — {cfg.team} / {cfg.target}",
            x_title=f"Impacto médio na perda ΔMAE ({cfg.target}; valores negativos preservados)",
            y_title="Atributo Avaliado",
            show_legend=False,
            height=max(390, 120 + 28 * len(feats)),
        )
        return _json_fig(fig)

    fold_evals = [
        f for f in result.interpretation_evidence.get("fold_evaluations", [])
        if f.get("applicable") and f.get("train") and f.get("val")
    ]
    if not fold_evals:
        return None
    f_labels = [f"Fold {f['fold']} (n_tr={f['n_train']})" for f in fold_evals]
    tr_maes = [float(f["train"]["mae"]) for f in fold_evals]
    va_maes = [float(f["val"]["mae"]) for f in fold_evals]
    bl_maes = [float(f["baselines"]["mean_train"]["val"]["mae"]) for f in fold_evals]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="RF Treino (in-sample)", x=f_labels, y=tr_maes, marker_color="#38bdf8"))
    fig.add_trace(go.Bar(name="RF Validação (temporal)", x=f_labels, y=va_maes, marker_color="#f97316"))
    fig.add_trace(go.Bar(name="Baseline Média Histórica", x=f_labels, y=bl_maes, marker_color="#94a3b8"))
    fig.update_layout(barmode="group")
    apply_standard_layout(
        fig,
        title=f"Random Forest: Erro MAE por Fold vs. Baseline Histórica — {cfg.team} / {cfg.target}",
        x_title="Divisão Expansiva de Desenvolvimento",
        y_title=f"Erro Absoluto Médio MAE ({cfg.target})",
        legend_title="Série",
        height=400,
    )
    return _json_fig(fig)


def build_lasso_cv_figure(result: MethodResult, prepared: PreparedFeatureSelectionData) -> str | None:
    """Curva de GridSearchCV temporal (MAE ± DP vs. log10(alpha)) marcando alpha selecionado."""
    if not result.applicable:
        return None
    curve = list(result.interpretation_evidence.get("cv_curve", []))
    if not curve:
        return None
    curve_sorted = sorted(curve, key=lambda r: float(r["alpha"]))
    log_a = [math.log10(float(r["alpha"])) for r in curve_sorted]
    alphas = [float(r["alpha"]) for r in curve_sorted]
    maes = [float(r["mean_val_mae"]) for r in curve_sorted]
    stds = [float(r["std_val_mae"]) for r in curve_sorted]
    best_alpha = float(result.interpretation_evidence.get("alpha_selected") or alphas[0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=log_a, y=maes, mode="lines+markers", name="MAE médio CV temporal",
            line={"color": "#38bdf8", "width": 2.4},
            error_y={"type": "data", "array": stds, "visible": True, "color": "rgba(148,163,184,0.45)"},
            customdata=alphas,
            hovertemplate="α = %{customdata:.4g} (log10=%{x:.2f})<br>MAE médio validação = %{y:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=math.log10(best_alpha), line_dash="dash", line_color="#f97316", line_width=2.0)
    cfg = prepared.effective_config
    apply_standard_layout(
        fig,
        title=f"Seleção Temporal de α no LASSO (GridSearchCV Pipeline) — α = {_fmt_pt(best_alpha, 4)}",
        x_title="log₁₀(α) da penalização L1",
        y_title=f"MAE médio na validação expansiva ({cfg.target})",
        legend_title="Ajuste Interno",
        height=400,
    )
    return _json_fig(fig)


def build_method_companion_figure(result: MethodResult, prepared: PreparedFeatureSelectionData) -> str | None:
    """Despacha o gráfico analítico complementar apropriado para o método selecionado."""
    builders = {
        "pearson": build_pearson_scatter_figure,
        "spearman": build_spearman_vs_pearson_figure,
        "significance": build_uncertainty_comparison_figure,
        "vif": build_vif_before_after_figure,
        "mutual_information": build_mi_vs_pearson_figure,
        "random_forest": build_rf_companion_figure,
        "lasso": build_lasso_cv_figure,
    }
    fn = builders.get(result.method)
    return fn(result, prepared) if fn else None
