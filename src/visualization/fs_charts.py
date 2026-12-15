"""
fs_charts.py
============
Gráficos Plotly padronizados do Projeto 3 (Feature Selection):
- Linha do tempo cronológica das partições (Desenvolvimento 80%, Folds 1–3, Teste Travado 20%).
- Gráfico principal de ranking por método (Pearson, Spearman, OLS HC3, VIF, MI, RF MDI, LASSO).

Reutiliza integralmente `apply_standard_layout` de `plotly_theme.py`, nunca gera `Infinity`/`NaN`
em JSON e jamais utiliza percentual para métricas que não representam proporções.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from src.feature_selection.contracts import MethodResult, PreparedFeatureSelectionData
from src.visualization.plotly_theme import apply_standard_layout


def _fmt_pt_float(val: float | None, decimals: int = 4) -> str:
    if val is None or not np.isfinite(float(val)):
        return "Indisponível"
    txt = f"{float(val):,.{decimals}f}"
    return txt.replace(",", " ").replace(".", ",")


def _fmt_pval(p: float | None) -> str:
    if p is None or not np.isfinite(float(p)):
        return "Indisponível"
    pv = float(p)
    if pv == 0.0 or pv < 1e-16:
        return "< 1,0×10⁻¹⁶"
    if pv < 1e-4:
        return f"{pv:.2e}".replace(".", ",")
    return f"{pv:.4f}".replace(".", ",")


def _json_fig(fig: go.Figure) -> str:
    return pio.to_json(fig, validate=False)


def build_temporal_splits_figure(prepared: PreparedFeatureSelectionData) -> str | None:
    """
    Linha do tempo cronológica das partições da equipe sem vazar métricas do teste reservado.
    Mostra perdas estruturais de aquecimento, Treino base Fold 1, Blocos de Validação 1–3
    e o bloco de Teste Reservado (~20%, travado).
    """
    sp = prepared.splits
    if not sp.available and sp.n_usable == 0:
        return None

    dates_usable = [str(d)[:10] for d in prepared.target_dates.tolist()]
    n_usable = len(dates_usable)
    fig = go.Figure()

    if sp.n_dropped_structural > 0:
        fig.add_trace(
            go.Bar(
                name=f"Aquecimento descartado ({sp.n_dropped_structural} j)",
                y=["Linha do Tempo"],
                x=[sp.n_dropped_structural],
                orientation="h",
                marker_color="#475569",
                text=[f"-{sp.n_dropped_structural} orig."],
                textposition="inside",
                hovertemplate=(
                    "Observações iniciais sem histórico completo para a janela temporal<br>"
                    f"Descartadas estruturalmente: {sp.n_dropped_structural}<extra></extra>"
                ),
            )
        )

    folds = sp.folds
    if folds:
        n_tr1 = folds[0].n_train
        tr1_dates = f"{folds[0].train_date_range[0]} a {folds[0].train_date_range[1]}"
        fig.add_trace(
            go.Bar(
                name=f"Treino Inicial Fold 1 ({n_tr1} j)",
                y=["Linha do Tempo"],
                x=[n_tr1],
                orientation="h",
                marker_color="#0ea5e9",
                text=[f"F1 Treino ({n_tr1})"],
                textposition="inside",
                hovertemplate=f"Base inicial do Fold 1: {n_tr1} jogos<br>Período: {tr1_dates}<extra></extra>",
            )
        )
        val_colors = ("#f59e0b", "#fb923c", "#f97316")
        for idx, fs in enumerate(folds):
            v_dates = f"{fs.val_date_range[0]} a {fs.val_date_range[1]}"
            fig.add_trace(
                go.Bar(
                    name=f"Validação Fold {fs.fold} ({fs.n_val} j)",
                    y=["Linha do Tempo"],
                    x=[fs.n_val],
                    orientation="h",
                    marker_color=val_colors[idx % len(val_colors)],
                    text=[f"Val {fs.fold} ({fs.n_val})"],
                    textposition="inside",
                    hovertemplate=(
                        f"Bloco de validação expansivo do Fold {fs.fold}: {fs.n_val} jogos<br>"
                        f"Treino anterior acumulado: {fs.n_train} jogos<br>"
                        f"Datas da validação: {v_dates}<extra></extra>"
                    ),
                )
            )
    elif sp.dev_indices:
        n_dev = len(sp.dev_indices)
        d_rng = f"{sp.dev_date_range[0]} a {sp.dev_date_range[1]}" if sp.dev_date_range else "—"
        fig.add_trace(
            go.Bar(
                name=f"Desenvolvimento ({n_dev} j)",
                y=["Linha do Tempo"],
                x=[n_dev],
                orientation="h",
                marker_color="#0ea5e9",
                text=[f"Dev ({n_dev})"],
                textposition="inside",
                hovertemplate=f"Desenvolvimento: {n_dev} jogos ({d_rng})<extra></extra>",
            )
        )

    n_test = len(sp.test_indices)
    if n_test > 0:
        t_rng = f"{sp.test_date_range[0]} a {sp.test_date_range[1]}" if sp.test_date_range else "—"
        fig.add_trace(
            go.Bar(
                name=f"Teste Reservado ~20% ({n_test} j · Travado)",
                y=["Linha do Tempo"],
                x=[n_test],
                orientation="h",
                marker_color="#a855f7",
                text=[f"Teste Travado ({n_test})"],
                textposition="inside",
                hovertemplate=(
                    f"Conjunto de teste reservado ({n_test} jogos): {t_rng}<br>"
                    "Uso estritamente bloqueado na exploração interativa.<extra></extra>"
                ),
            )
        )

    cfg = prepared.effective_config
    fig.update_layout(barmode="stack")
    apply_standard_layout(
        fig,
        title=(
            f"Particionamento Cronológico Sem Vazamento — {cfg.team} / {cfg.target} "
            f"({n_usable} úteis + {sp.n_dropped_structural} descartadas)"
        ),
        x_title="Quantidade sequencial de jogos da equipe em ordem cronológica (partidas)",
        y_title="Série da Equipe",
        legend_title="Segmento Temporal",
        height=310,
    )
    return _json_fig(fig)


def build_method_ranking_figure(
    result: MethodResult,
    prepared: PreparedFeatureSelectionData,
    *,
    top_k: int | None = None,
) -> str | None:
    """Constroi gráfico principal específico para qualquer um dos 7 métodos sem recomputar modelos."""
    cfg = prepared.effective_config
    method = result.method
    if not result.applicable and method != "significance":
        return None

    # Caso especial OLS: HC3 indisponível mas ajuste OLS/Clássico disponível -> gráfico diagnóstico OLS
    if method == "significance" and not result.applicable:
        unc_rows = list(result.interpretation_evidence.get("uncertainty_comparison", []))
        if not unc_rows:
            return None
        sliced = unc_rows[: int(top_k)] if top_k else unc_rows
        ordered = list(reversed(sliced))
        feats = [str(r["feature"]) for r in ordered]
        betas = [float(r.get("beta_std_x") or 0.0) for r in ordered]
        colors = ["#64748b" for _ in betas]
        fig = go.Figure(
            go.Bar(
                x=betas,
                y=feats,
                orientation="h",
                marker_color=colors,
                text=[_fmt_pt_float(b, 3) for b in betas],
                textposition="outside",
                hovertemplate="Atributo: %{y}<br>β padronizado OLS: %{x:.4f}<br>HC3 indisponível (1 − h_ii ≤ 1e-8)<extra></extra>",
            )
        )
        apply_standard_layout(
            fig,
            title=f"OLS Padrão (HC3 Indisponível por h_ii = 1) — {cfg.team} / {cfg.target}",
            x_title=f"Coeficiente padronizado em X (unidade de {cfg.target} por DP de X)",
            y_title="Atributo Avaliado",
            show_legend=False,
            height=max(380, min(680, 120 + 26 * len(feats))),
        )
        return _json_fig(fig)

    entries = result.top_k(top_k) if top_k else result.full_ranking
    if not entries:
        return None

    ordered = list(reversed(entries))
    feats = [e.feature for e in ordered]
    h_px = max(380, min(700, 120 + 25 * len(ordered)))

    if method in ("pearson", "spearman"):
        sym = "r" if method == "pearson" else "ρ"
        vals = [float(e.signed_value if e.signed_value is not None else 0.0) for e in ordered]
        colors = ["#38bdf8" if v >= 0 else "#f43f5e" for v in vals]
        hovers = [
            (
                f"<b>{e.feature}</b> ({e.label})<br>Posto: #{_fmt_pt_float(e.rank, 1)}<br>"
                f"{sym} = {_fmt_pt_float(e.signed_value, 4)} | |{sym}| = {_fmt_pt_float(e.abs_value, 4)}<br>"
                f"p nominal (ressalva i.i.d.) = {_fmt_pval(e.p_raw)}<br>Status: {e.selection_status}"
            )
            for e in ordered
        ]
        fig = go.Figure(
            go.Bar(
                x=vals, y=feats, orientation="h", marker_color=colors,
                name=f"Correlação ({sym})", hovertext=hovers, hoverinfo="text",
                text=[_fmt_pt_float(v, 3) for v in vals], textposition="outside",
            )
        )
        fig.add_vline(x=0.0, line_color="#94a3b8", line_width=1)
        apply_standard_layout(
            fig,
            title=f"Ranking por Correlação de {'Pearson' if method == 'pearson' else 'Spearman'} — {cfg.team} / {cfg.target}",
            x_title=f"Coeficiente com sinal {sym} (adimensional, [-1, +1])",
            y_title="Atributo Avaliado",
            show_legend=False,
            height=h_px,
        )
        fig.update_xaxes(range=[-1.15, 1.15])
        return _json_fig(fig)

    if method == "significance":
        vals = [float(e.extra.get("beta_std_x") if e.extra.get("beta_std_x") is not None else 0.0) for e in ordered]
        colors = [
            "#a3e635" if e.selection_status == "selected" else ("#f97316" if (e.p_raw is not None and e.p_raw < 0.05) else "#64748b")
            for e in ordered
        ]
        hovers = [
            (
                f"<b>{e.feature}</b> (Posto p_HC3 #{_fmt_pt_float(e.rank, 1)})<br>"
                f"β (X std): {_fmt_pt_float(e.extra.get('beta_std_x'), 4)}<br>"
                f"t_HC3: {_fmt_pt_float(e.extra.get('t_hc3'), 3)}<br>"
                f"p bruto: {_fmt_pval(e.p_raw)} | p_BH: {_fmt_pval(e.p_adj)} | p_Holm: {_fmt_pval(e.p_adj_secondary)}"
            )
            for e in ordered
        ]
        fig = go.Figure(
            go.Bar(
                x=vals, y=feats, orientation="h", marker_color=colors,
                hovertext=hovers, hoverinfo="text",
                text=[f"p_BH={_fmt_pval(e.p_adj)}" for e in ordered], textposition="outside",
            )
        )
        fig.add_vline(x=0.0, line_color="#94a3b8", line_width=1)
        apply_standard_layout(
            fig,
            title=f"Significância Condicional OLS HC3 (Ordenada por p_bruto) — {cfg.team} / {cfg.target}",
            x_title=f"Efeito condicional padronizado β_std (unidade de {cfg.target} / DP de X)",
            y_title="Atributo Avaliado (p_BH < 0,05 em verde)",
            show_legend=False,
            height=h_px,
        )
        return _json_fig(fig)

    if method == "vif":
        finite_vifs = [float(e.score) for e in ordered if e.score is not None and np.isfinite(float(e.score))]
        cap = max([15.0, *(1.2 * v for v in finite_vifs)]) if finite_vifs else 20.0
        vals = [cap if e.extra.get("vif_is_infinite") else float(e.score or 0.0) for e in ordered]
        colors = [
            "#f43f5e" if (e.extra.get("vif_is_infinite") or float(e.score or 0.0) > 10.0)
            else ("#f59e0b" if float(e.score or 0.0) > 5.0 else "#38bdf8")
            for e in ordered
        ]
        labels = ["∞ (cap visual)" if e.extra.get("vif_is_infinite") else _fmt_pt_float(e.score, 2) for e in ordered]
        hovers = [
            (
                f"<b>{e.feature}</b> (Posto crescente #{_fmt_pt_float(e.rank, 1)})<br>"
                f"VIF: {'∞ (' + str(e.extra.get('vif_infinity_nature', '')) + ')' if e.extra.get('vif_is_infinite') else _fmt_pt_float(e.score, 3)}<br>"
                f"R² auxiliar: {_fmt_pt_float(e.extra.get('r2_aux'), 4)} | Tolerância: {_fmt_pt_float(e.extra.get('tolerance'), 4)}"
            )
            for e in ordered
        ]
        fig = go.Figure(
            go.Bar(
                x=vals, y=feats, orientation="h", marker_color=colors,
                text=labels, textposition="outside", hovertext=hovers, hoverinfo="text",
            )
        )
        fig.add_vline(x=5.0, line_dash="dot", line_color="#f59e0b", line_width=1.5)
        fig.add_vline(x=10.0, line_dash="dash", line_color="#f43f5e", line_width=1.8)
        apply_standard_layout(
            fig,
            title=f"VIF Pós-Tratamento (Ordem Crescente: Menor Colinearidade em Cima) — {cfg.team}",
            x_title="Variance Inflation Factor — VIF (fator adimensional; referência 5 e 10)",
            y_title="Preditor Avaliado",
            show_legend=False,
            height=h_px,
        )
        return _json_fig(fig)

    if method == "mutual_information":
        vals = [float(e.score or 0.0) for e in ordered]
        colors = ["#a3e635" if bool(e.extra.get("is_discrete_estimator")) else "#38bdf8" for e in ordered]
        hovers = [
            (
                f"<b>{e.feature}</b> (Posto #{_fmt_pt_float(e.rank, 1)})<br>"
                f"MI = {_fmt_pt_float(e.score, 4)} nats | Tipo: {e.extra.get('feature_type')}<br>"
                f"Estimador: {e.extra.get('estimator_family')}<br>"
                f"Pearson equivalente |r|: {_fmt_pt_float(abs(e.extra['pearson_r_equivalent']) if e.extra.get('pearson_r_equivalent') is not None else None, 3)}"
            )
            for e in ordered
        ]
        fig = go.Figure(
            go.Bar(
                x=vals, y=feats, orientation="h", marker_color=colors,
                text=[_fmt_pt_float(v, 3) for v in vals], textposition="outside",
                hovertext=hovers, hoverinfo="text",
            )
        )
        apply_standard_layout(
            fig,
            title=f"Mutual Information (KSG/Ross) em Nats — {cfg.team} / {cfg.target}",
            x_title="Informação Mútua I(X; Y) (nats ≥ 0; verde = estimador discreto-contínuo)",
            y_title="Atributo Avaliado",
            show_legend=False,
            height=h_px,
        )
        return _json_fig(fig)

    if method == "random_forest":
        vals = [float(e.score or 0.0) for e in ordered]
        thresh = 1.0 / max(1, len(result.evaluated_universe))
        colors = ["#f97316" if v > thresh else "#64748b" for v in vals]
        hovers = [
            (
                f"<b>{e.feature}</b> (Posto #{_fmt_pt_float(e.rank, 1)})<br>"
                f"Importância MDI = {_fmt_pt_float(e.score, 4)} (soma normalizada = 1,0)<br>"
                f"Limiar uniforme 1/p = {_fmt_pt_float(thresh, 4)}"
            )
            for e in ordered
        ]
        fig = go.Figure(
            go.Bar(
                x=vals, y=feats, orientation="h", marker_color=colors,
                text=[_fmt_pt_float(v, 3) for v in vals], textposition="outside",
                hovertext=hovers, hoverinfo="text",
            )
        )
        fig.add_vline(x=thresh, line_dash="dash", line_color="#38bdf8", line_width=1.6)
        apply_standard_layout(
            fig,
            title=f"Random Forest Feature Importance (MDI) — {cfg.team} / {cfg.target}",
            x_title="Importância MDI média entre árvores (adimensional, soma = 1,0)",
            y_title="Atributo Avaliado",
            show_legend=False,
            height=h_px,
        )
        return _json_fig(fig)

    # LASSO
    vals = [float(e.signed_value if e.signed_value is not None else 0.0) for e in ordered]
    colors = [
        "#64748b" if e.selection_status == "zeroed_lasso" else ("#38bdf8" if v >= 0 else "#f43f5e")
        for e, v in zip(ordered, vals)
    ]
    alpha_sel = result.interpretation_evidence.get("alpha_selected")
    all_zero = bool(result.interpretation_evidence.get("all_coefficients_zeroed"))
    hovers = [
        (
            f"<b>{e.feature}</b> (Posto #{_fmt_pt_float(e.rank, 1)})<br>"
            f"Coeficiente β(X_std): {_fmt_pt_float(e.signed_value, 4)}<br>"
            f"Status L1: {e.selection_status} (α = {_fmt_pt_float(alpha_sel, 4)})"
        )
        for e in ordered
    ]
    fig = go.Figure(
        go.Bar(
            x=vals, y=feats, orientation="h", marker_color=colors,
            text=["0,0 (zerado)" if e.selection_status == "zeroed_lasso" else _fmt_pt_float(v, 3) for e, v in zip(ordered, vals)],
            textposition="outside", hovertext=hovers, hoverinfo="text",
        )
    )
    fig.add_vline(x=0.0, line_color="#94a3b8", line_width=1)
    if all_zero:
        fig.add_annotation(
            text=f"Todos os coeficientes L1 zerados sob α ótimo = {_fmt_pt_float(alpha_sel, 3)}",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font={"size": 13, "color": "#fbbf24"}, bgcolor="rgba(15, 23, 42, 0.85)",
        )
    apply_standard_layout(
        fig,
        title=f"Regressão LASSO (Coeficientes com X Padronizado) — {cfg.team} / {cfg.target}",
        x_title=f"Coeficiente L1 β_j(X_std) (unidade de {cfg.target} por DP de X)",
        y_title="Atributo Avaliado",
        show_legend=False,
        height=h_px,
    )
    return _json_fig(fig)
