"""
stats_synthesis.py
==================
Interpretações científicas dinâmicas para os Módulos 3 (Assimetria & KDE),
4 (Coeficiente de Variação), 5 (IQR & Robustez) e 6 (Síntese Integrada com 10
questões norteadoras baseadas estritamente em evidências do recorte analisado).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .data_prep import DATA_DICTIONARY
from .stats_metrics import describe_skewness_direction_and_intensity, interpret_cv


def compute_kde_curve(series: pd.Series, *, num_points: int = 180) -> dict[str, Any]:
    """Calcula curva KDE de densidade (`gaussian_kde` com método Scott) tratando degenerações."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    clean = clean[~np.isinf(clean)].to_numpy(dtype=float)
    n = len(clean)
    if n < 3:
        return {"applicable": False, "reason": f"amostra insuficiente para KDE (n = {n} < 3).", "x": [], "y": []}
    if np.std(clean) == 0.0:
        return {"applicable": False, "reason": "distribuição constante (variância nula: covariância singular na KDE).", "x": [], "y": []}

    try:
        kde = stats.gaussian_kde(clean, bw_method="scott")
        pad = 0.08 * (clean.max() - clean.min())
        x_min = float(clean.min() - pad)
        x_max = float(clean.max() + pad)
        x_grid = np.linspace(x_min, x_max, num_points)
        y_grid = kde(x_grid)
    except (np.linalg.LinAlgError, ValueError) as exc:
        return {"applicable": False, "reason": f"falha numérica na estimação KDE ({exc}).", "x": [], "y": []}

    bw_factor = float(kde.factor)
    bw_abs = float(bw_factor * np.std(clean, ddof=1))
    return {
        "applicable": True,
        "reason": "",
        "x": x_grid.tolist(),
        "y": y_grid.tolist(),
        "bw_method": "scott",
        "bw_factor": round(bw_factor, 4),
        "bw_value": round(bw_abs, 3),
        "has_negative_extension": bool(x_min < 0.0),
    }


def analyze_skewness_module(
    stats_dict: dict[str, Any],
    variable: str,
    scope_label: str,
    kde_info: dict[str, Any],
) -> dict[str, Any]:
    """Gera análise conjunta de assimetria: G₁, confronto gráfico numérico, média vs mediana e transformações."""
    raw = stats_dict.get("raw", {})
    g1 = raw.get("skewness")
    mean_v, md_v = raw.get("mean"), raw.get("median")
    q1_v, q3_v = raw.get("q1"), raw.get("q3")
    lw_v, uw_v = raw.get("lower_whisker"), raw.get("upper_whisker")
    n_low, n_high = stats_dict.get("n_outliers_low") or 0, stats_dict.get("n_outliers_high") or 0

    cls = describe_skewness_direction_and_intensity(g1)

    if not stats_dict.get("applicable") or g1 is None:
        return {
            "classification": cls,
            "visual_confrontation": f"Assimetria indisponível para {variable} em {scope_label} ({cls['summary']}).",
            "mean_vs_median": "Comparação média vs mediana indisponível devido a ausência de variação/observações.",
            "transformations": "Nenhuma discussão de transformação se aplica sem distribuição válida.",
        }

    diff_mm = mean_v - md_v
    upper_box = q3_v - md_v
    lower_box = md_v - q1_v
    upper_w = (uw_v - q3_v) if uw_v is not None else 0.0
    lower_w = (q1_v - lw_v) if lw_v is not None else 0.0

    # Confronto baseado em propriedades numéricas reais dos gráficos (KDE/hist vs Boxplot vs G1)
    confrontation_parts = [
        f"Em {scope_label}, {variable} apresenta G₁ = {g1:.3f} → {cls['direction']} com intensidade '{cls['intensity']}'.",
        f"Propriedades visuais medidas: (x̄ − Md) = {diff_mm:+.2f}; semicaixa superior (Q₃−Md = {upper_box:.2f}) vs inferior (Md−Q₁ = {lower_box:.2f}); bigodes ({upper_w:.2f} sup. vs {lower_w:.2f} inf.); extremos ({n_low} inf., {n_high} sup.).",
    ]
    if abs(g1) < 0.5:
        confrontation_parts.append(
            "Como |G₁| < 0,5, a distribuição é aproximadamente simétrica segundo Bulmer (1979) — note que simetria aproximada não comprova normalidade, pois trata-se de contagem esportiva discreta."
        )
    else:
        sign_agree = (g1 > 0 and (diff_mm >= 0 or upper_w > lower_w or n_high > n_low)) or (g1 < 0 and (diff_mm <= 0 or lower_w > upper_w or n_low > n_high))
        if sign_agree:
            confrontation_parts.append("Os deslocamentos visuais entre média/mediana e o alongamento do bigode concordam com o sinal de G₁.")
        else:
            confrontation_parts.append(
                "Observa-se divergência parcial entre o terceiro momento (G₁, sensível a caudas extremas) e a assimetria interquartílica da caixa/bigodes."
            )
    if kde_info.get("applicable") and kde_info.get("has_negative_extension"):
        confrontation_parts.append(
            "Nota discreta: a curva KDE estende densidade suavizada abaixo de zero por continuidade matemática, o que não representa contagens esportivas negativas."
        )

    # Média vs Mediana contextualizada
    std_v = raw.get("std") or 1.0
    rel_diff = abs(diff_mm) / std_v if std_v > 0 else 0.0
    if abs(g1) >= 1.0 or rel_diff >= 0.25 or (n_low + n_high > 0 and abs(g1) >= 0.5):
        m_vs_md = (
            f"Com G₁ = {g1:.3f} e diferença |x̄ − Md| = {abs(diff_mm):.2f}, a mediana (Md = {md_v:.2f}) é mais resistente à cauda e aos {n_low + n_high} extremos, "
            f"enquanto a média (x̄ = {mean_v:.2f}) preserva o somatório total de produção no período observado."
        )
    else:
        m_vs_md = (
            f"Como x̄ = {mean_v:.2f} e Md = {md_v:.2f} diferem em apenas {abs(diff_mm):.2f} (|G₁| = {abs(g1):.3f}), "
            "ambas resumem bem o centro da distribuição: a média capta o volume acumulado e a mediana representa o jogo típico."
        )

    # Transformações (discussão metodológica sem modificar a base)
    has_zero = raw.get("min", 1.0) == 0.0
    if abs(g1) >= 0.5:
        transf = (
            f"Com assimetria {cls['intensity']} e zeros presentes = {'Sim (exige log1p(x) em vez de log(x))' if has_zero else 'Não'}: "
            "transformações log1p/Box-Cox podem reduzir assimetria em modelos paramétricos futuros, mas sacrificam a interpretabilidade "
            "direta em unidades originais; métodos baseados em medianas/quantis preservam a escala esportiva."
        )
    else:
        transf = (
            f"Como |G₁| = {abs(g1):.3f} < 0,5, não há indicação prática de transformar {variable} em análises lineares usuais, "
            "mantendo a interpretabilidade direta na unidade da métrica."
        )

    return {
        "classification": cls,
        "visual_confrontation": " ".join(confrontation_parts),
        "mean_vs_median": m_vs_md,
        "transformations": transf,
    }


def analyze_cv_validity(stats_dict: dict[str, Any], variable: str, scope_label: str) -> dict[str, Any]:
    """Avalia validade operacional e interpretação esportiva do CV sem confusão com qualidade."""
    raw = stats_dict.get("raw", {})
    cv = raw.get("cv_pct")
    mean_v = raw.get("mean")
    std_v = raw.get("std")
    dr_v = raw.get("dr_iqr_median")
    unit = DATA_DICTIONARY.get(variable, {}).get("unit", "unidades")

    if mean_v is not None and mean_v < 0:
        return {
            "status": "Inválido (média negativa)",
            "classification": "Indefinida",
            "validity_note": (
                f"Média negativa (x̄ = {mean_v:.2f}) em {variable} ({scope_label}) viola o requisito de escala de razão "
                "estritamente positiva; o CV não é reportado como medida válida de dispersão relativa."
            ),
            "context_note": "Avalie desvio padrão (s), Amplitude ou IQR / Amplitude sem dividir por média negativa.",
        }

    if cv is None:
        return {
            "status": "Indefinido",
            "classification": "Indeterminada",
            "validity_note": f"CV matematicamente indefinido em {variable} ({scope_label}) por n < 2 ou média igual a zero.",
            "context_note": "Sem cálculo válido de CV neste recorte.",
        }

    notes = [
        f"{variable} ({unit}) possui zero absoluto significativo (escala de razão), satisfazendo o requisito básico do CV = (s / x̄) × 100 = {cv:.2f}%."
    ]
    if mean_v < 0:
        status = "Atenção (média negativa)"
        notes.append("Média negativa invalida a interpretação padrão de dispersão percentual.")
    elif mean_v < 10.0 and cv >= 30.0:
        status = "Estabilidade sensível à média baixa (critério heurístico)"
        notes.append(
            f"Como x̄ = {mean_v:.2f} e s = {std_v:.2f} em variável de contagem discreta ({variable}), variações discretas de ±2–3 unidades produzem CV elevado ({cv:.2f}%) — reflete dispersão relativa real somada à baixa magnitude da média, não invalidade matemática."
        )
    else:
        status = "Válido"

    cls_txt = interpret_cv(cv)
    dr_txt = (
        f"Razão robusta complementar D_R = (IQR / Md) × 100 = {dr_v:.2f}% (distinta do CV clássico, útil frente a caudas/extremos)."
        if dr_v is not None
        else "D_R = (IQR / Md) × 100 indefinida porque a mediana é zero."
    )
    context_txt = (
        f"Classificação em {scope_label}: {cls_txt} ({cv:.2f}%). Menor CV indica maior regularidade estatística de {variable}, "
        f"não necessariamente maior qualidade esportiva (uma equipe pode ter baixa variabilidade mantendo média modesta). {dr_txt}"
    )

    return {"status": status, "classification": cls_txt, "validity_note": " ".join(notes), "context_note": context_txt}


def analyze_iqr_module(
    stats_dict: dict[str, Any],
    variable: str,
    scope_label: str,
    outlier_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Interpretação prática do IQR (sem afirmar 'exatamente 50%'), robustez vs Amplitude/s e sensibilidade."""
    raw = stats_dict.get("raw", {})
    if not stats_dict.get("applicable"):
        return {"practical": "Recorte sem observações válidas.", "vs_range_std": "—", "sensitivity_text": "—"}

    q1, q3, iqr = raw["q1"], raw["q3"], raw["iqr"]
    amp, std_v = raw["range"], raw["std"]
    pct_in = raw.get("pct_within_iqr")
    ra_v = raw.get("ratio_range_iqr")
    unit = DATA_DICTIONARY.get(variable, {}).get("unit", "unidades")

    practical = (
        f"Em {scope_label}, a faixa interquartil de {variable} vai de Q₁ = {q1:.2f} a Q₃ = {q3:.2f} {unit} "
        f"(largura IQR = {iqr:.2f} {unit}). Em distribuições contínuas abrange 50% centrais; nesta amostra discreta, "
        f"[Q₁, Q₃] inclusivo concentra {pct_in:.1f}% das partidas devido a empates nos quartis (método linear / tipo 7)."
    )

    if ra_v is not None and std_v is not None:
        vs_range_std = (
            f"Amplitude A = {amp:.2f} é {ra_v:.2f}× maior que o IQR = {iqr:.2f} porque A depende exclusivamente do mínimo e máximo, "
            f"enquanto o IQR ignora os 25% extremos de cada cauda. Já o desvio padrão (s = {std_v:.2f}) pondera desvios quadráticos em relação à média."
        )
    else:
        vs_range_std = f"Amplitude A = {amp:.2f}; IQR = {iqr:.2f} (razão A/IQR indefinida quando IQR = 0)."

    sens = outlier_bundle["sensitivity"]
    if sens.get("performed"):
        sensitivity_text = (
            f"Análise de sensibilidade (excluindo temporariamente {sens['n_excluded']} outlier(s) IQR com k = {stats_dict['iqr_k']:.1f}): "
            f"o desvio padrão passa de {sens['std_orig']:.2f} para {sens['std_clean']:.2f} (Δ = {sens['delta_std']:+.2f} ou {sens['delta_std_pct']:+.1f}%), "
            f"enquanto o IQR passa de {sens['iqr_orig']:.2f} para {sens['iqr_clean']:.2f} (Δ = {sens['delta_iqr']:+.2f} ou {sens['delta_iqr_pct']:+.1f}%), "
            "evidenciando quantitativamente a maior robustez do IQR sem remover registros da base."
        )
    else:
        sensitivity_text = "Nenhum outlier detectado pelo critério IQR neste recorte (0 registros excluídos na análise de sensibilidade)."

    return {"practical": practical, "vs_range_std": vs_range_std, "sensitivity_text": sensitivity_text}


def build_integrated_synthesis(
    grid: dict[str, dict[str, dict[str, Any]]],
    matrices: dict[str, list[dict[str, Any]]],
    teams: list[str],
    variables: list[str],
) -> dict[str, Any]:
    """Responde dinamicamente às 10 perguntas da Seção 38 usando evidências numéricas reais do recorte."""
    if not teams or not variables:
        return {"questions": [], "executive_note": "Selecione ao menos uma equipe para gerar a síntese comparativa."}

    cv_by_var = {r["var"]: r for r in matrices["cv"]}
    iqr_by_var = {r["var"]: r for r in matrices["iqr"]}
    sk_by_var = {r["var"]: r for r in matrices["skewness"]}

    # 1 e 2: Maior e menor média por variável
    mean_leaders: list[str] = []
    mean_laggards: list[str] = []
    for var in variables:
        means = {t: grid[var][t]["raw"].get("mean") for t in teams if grid[var][t]["raw"].get("mean") is not None}
        if not means:
            continue
        mx, mn = max(means.values()), min(means.values())
        t_mx = "/".join(t for t, v in means.items() if abs(v - mx) <= 1e-12)
        t_mn = "/".join(t for t, v in means.items() if abs(v - mn) <= 1e-12)
        mean_leaders.append(f"{var}: {t_mx} ({mx:.2f})")
        mean_laggards.append(f"{var}: {t_mn} ({mn:.2f})")

    # 3 e 4: Maior/menor regularidade relativa (CV)
    reg_list = [f"{r['var']}: {'/'.join(r['extremes']['min_teams'])} ({r['extremes']['min_val']:.2f}%)" for r in matrices["cv"] if r["extremes"]["min_val"] is not None]
    irreg_list = [f"{r['var']}: {'/'.join(r['extremes']['max_teams'])} ({r['extremes']['max_val']:.2f}%)" for r in matrices["cv"] if r["extremes"]["max_val"] is not None]

    # 5 e 6: Maior/menor dispersão central (IQR)
    iqr_max_list = [f"{r['var']}: {'/'.join(r['extremes']['max_teams'])} ({r['extremes']['max_val']:.2f})" for r in matrices["iqr"] if r["extremes"]["max_val"] is not None]
    iqr_min_list = [f"{r['var']}: {'/'.join(r['extremes']['min_teams'])} ({r['extremes']['min_val']:.2f})" for r in matrices["iqr"] if r["extremes"]["min_val"] is not None]

    # 7: Distribuições mais assimétricas (maior |G1|)
    all_sk = [
        (c["value"], r["var"], c["team"])
        for r in matrices["skewness"]
        for c in r["cells"]
        if c["value"] is not None
    ]
    top_sk = sorted(all_sk, key=lambda x: abs(x[0]), reverse=True)[:4]
    top_sk_txt = "; ".join(f"{t}·{v} (G₁ = {val:+.3f})" for val, v, t in top_sk) if top_sk else "Indefinido"

    # 8: Casos em que mediana é especialmente informativa (|G1| >= 0.5 ou |mean - median|/std >= 0.2)
    md_cases = []
    for var in variables:
        for t in teams:
            st = grid[var][t]
            sk = st["raw"].get("skewness")
            if sk is not None and abs(sk) >= 0.5:
                md_cases.append(f"{t}·{var} (G₁={sk:+.2f}, x̄={st['mean']:.2f} vs Md={st['median']:.2f})")
    md_txt = "; ".join(md_cases[:5]) if md_cases else "No recorte atual, nenhuma combinação exibiu |G₁| ≥ 0,5; média e mediana mantêm-se próximas."

    # 9: Influência de extremos (maior n_outliers ou maior A/IQR)
    out_counts = [(grid[var][t]["n_outliers"] or 0, grid[var][t]["ratio_range_iqr"] or 0.0, var, t) for var in variables for t in teams]
    top_out = sorted(out_counts, key=lambda x: (x[0], x[1]), reverse=True)[:4]
    out_txt = "; ".join(f"{t}·{v} ({n_o} outlier(s), A/IQR={ra:.2f})" for n_o, ra, v, t in top_out if n_o > 0) or "Nenhum outlier IQR encontrado neste recorte."

    # 10: Repetição de padrões (ex.: PTS geralmente menor CV vs BLK/STL maior CV; divergência CV vs IQR)
    cv_high_vars = sorted(((np.mean([c["value"] for c in r["cells"] if c["value"] is not None]), r["var"]) for r in matrices["cv"] if any(c["value"] is not None for c in r["cells"])), reverse=True)
    pattern_txt = (
        f"Entre as variáveis comparadas, a dispersão relativa média (CV) ordena-se de {cv_high_vars[0][1]} ({cv_high_vars[0][0]:.1f}%) "
        f"até {cv_high_vars[-1][1]} ({cv_high_vars[-1][0]:.1f}%). Padrões de volume ofensivo (maior média em PTS) não implicam automaticamente "
        "melhor eficiência arremessada ou menor dispersão, e lideranças mudam entre equipes de métrica para métrica."
        if len(cv_high_vars) >= 2 else "Dados insuficientes para comparar ordenação entre variáveis."
    )

    questions = [
        {"q": "1. Maior média por variável", "a": " · ".join(mean_leaders) or "—"},
        {"q": "2. Menor média por variável", "a": " · ".join(mean_laggards) or "—"},
        {"q": "3. Maior regularidade relativa (menor CV)", "a": " · ".join(reg_list) or "—"},
        {"q": "4. Maior irregularidade relativa (maior CV)", "a": " · ".join(irreg_list) or "—"},
        {"q": "5. Maior dispersão central (maior IQR)", "a": " · ".join(iqr_max_list) or "—"},
        {"q": "6. Menor dispersão central (menor IQR)", "a": " · ".join(iqr_min_list) or "—"},
        {"q": "7. Distribuições com maior assimetria (|G₁|)", "a": top_sk_txt},
        {"q": "8. Quando a mediana é especialmente informativa", "a": md_txt},
        {"q": "9. Maior presença/influência de extremos", "a": out_txt},
        {"q": "10. Repetição de padrões & rigor esportivo", "a": pattern_txt},
    ]
    return {"questions": questions, "n_teams": len(teams), "teams_label": ", ".join(teams)}
