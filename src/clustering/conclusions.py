"""
conclusions.py
==============
Sínteses e conclusões científicas estruturadas por algoritmo, por parte (1, 2 e 3)
e síntese geral do Projeto 2 (10 pontos analíticos + 14 limitações explícitas).
"""

from __future__ import annotations

from .algorithms import ClusteringResult
from .preprocessing import PreparedClusteringData

PROJECT2_GENERAL_LIMITATIONS: list[str] = [
    "Seleção restrita a sete atributos de contagem do box score (PTS, REB, AST, STL, BLK, PF, FG3M).",
    "Ausência de medidas diretas de eficiência ofensiva e defensiva por posse (Offensive/Defensive Rating, eFG%).",
    "Ausência de medidas diretas de ritmo de jogo (Pace / posses estimadas por 48 minutos).",
    "Ausência de avaliação tática especializada ou dados de rastreamento espacial (tracking/play-by-play).",
    "Agrupamento puramente exploratório e não supervisionado, sem rótulos verdadeiros de validação externa.",
    "Sensibilidade estrutural aos hiperparâmetros (K, linkage, ε, minPts, covariância, afinidade/k-NN).",
    "Sensibilidade à padronização Z-Score populacional (ddof = 0) em espaço Euclidiano isotrópico.",
    "Separação geométrica moderada/limitada com fronteiras contínuas e sobreposição parcial entre grupos.",
    "Amostra reduzida de N = 30 unidades agregadas na Parte 3 frente a p = 7 dimensões.",
    "Perda de variabilidade e regularidade intra-equipe decorrente da agregação por média aritmética na Parte 3.",
    "Dependência serial e hierárquica entre observações repetidas da mesma equipe ao longo da temporada.",
    "Dependência mútua entre as duas equipes participantes de uma mesma partida.",
    "Recorte temporal limitado à amostra disponível da temporada regular (2025-10-21 a 2026-03-29).",
    "Impossibilidade de generalização automática destes padrões para playoffs ou temporadas distintas.",
]


def build_structured_conclusion(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    profiles: list[dict],
    *,
    part_id: str,
    leaders_summary: dict,
    origin_summary: dict,
    k_comparison: dict | None = None,
    sil_diagnostics: dict | None = None,
    gmm_uncertainty: dict | None = None,
    p1_integration: dict | None = None,
) -> dict:
    """Constrói conclusão científica estruturada para Parte 1, Parte 2 ou Parte 3."""
    unit_lbl = "franquias agregadas (médias por equipe)" if prepared.scope == "all_teams" else "observações equipe-partida"
    config_str = ", ".join(f"{k}={v}" for k, v in result.effective_params.items() if v is not None)
    sizes_str = ", ".join(f"{p['display_name']}: {p['count']} ({p['pct']:.1f}%)" for p in profiles)

    if not result.applicable or result.n_clusters_found < 2:
        return {
            "part_id": part_id,
            "is_valid": False,
            "configuracao": f"{result.algorithm.upper()} | Escopo: {unit_lbl} (N={result.n_total}) | {config_str}",
            "resultados": f"Clusters válidos = {result.n_clusters_found}; Agrupados = {result.grouped_count}/{result.n_total} ({result.coverage_pct:.1f}%); Ruído (-1) = {result.n_noise}; Silhouette = Indefinido.",
            "caracterizacao": "Partição degenerada ou insuficiente: não há ao menos dois clusters válidos para comparar perfis ou lideranças.",
            "interpretacao": "A ausência de múltiplos clusters (ou excesso de ruído no DBSCAN) constitui um achado matemático legítimo sob a densidade configurada, e não erro automático.",
            "limitacoes": result.limitations + ["Ajuste parâmetros somente se desejar inspecionar outras escalas de densidade/partição."],
        }

    # Texto comparativo para a parte específica
    part_notes: list[str] = []
    if part_id == "parte1" and k_comparison and k_comparison.get("rows"):
        rows_txt = "; ".join(
            f"K={r['k']}: Sil={r['silhouette'] if r['silhouette'] is not None else 'Indefinido'}, WCSS={r['inertia'] if r['inertia'] is not None else '—'}"
            for r in k_comparison["rows"]
        )
        part_notes.append(
            f"Comparação K = 2, 3, 4 ({rows_txt}): observa-se a queda monotônica esperada da inércia (WCSS) com o aumento de K; "
            "por isso, K = 4 nunca deve ser escolhido apenas por menor WCSS, exigindo confronto com Silhouette, DB e CH."
        )
    elif part_id == "parte2":
        part_notes.append(
            f"Na Parte 2, o método {result.algorithm.upper()} traz pressupostos próprios (geometria em grafo/densidade/mistura gaussiana/árvore) "
            f"alcançando cobertura de {result.coverage_pct:.1f}% sobre as {result.n_total} observações equipe-partida."
        )
    elif part_id == "parte3":
        reg = (p1_integration or {}).get("regularity_contrasts", [])
        reg_txt = (
            f"Exemplo observado de contraste interno: no {reg[0]['cluster_name']}, {reg[0]['low_cv_team']} tem CV(PTS)={reg[0]['low_cv_pct']:.2f}% vs. {reg[0]['high_cv_team']} com CV(PTS)={reg[0]['high_cv_pct']:.2f}%."
            if reg
            else "A média por equipe atenua a dispersão jogo a jogo observada no Projeto 1."
        )
        part_notes.append(
            f"Na Parte 3 (N=30 franquias), a redução de escala amostral eleva o risco de sobreajuste em covariâncias irrestritas do GMM "
            f"e torna o DBSCAN altamente sensível a ε/minPts. {reg_txt}"
        )

    if gmm_uncertainty:
        part_notes.append(gmm_uncertainty["note"])
    if sil_diagnostics and sil_diagnostics.get("available") and sil_diagnostics.get("highest_overlap_cluster"):
        ho = sil_diagnostics["highest_overlap_cluster"]
        part_notes.append(
            f"Entre os grupos válidos, {ho['display_name']} exibiu maior sobreposição aparente (Silhouette médio interno = {ho['mean_sil']:.4f}; "
            f"total global com s_i < 0 = {sil_diagnostics['negative_pct']:.1f}%)."
        )

    leaders_list = leaders_summary.get("leaders", [])
    lead_summary = "; ".join(f"{r['variable']} -> {r['leader_names']} ({r['best_value']:.2f})" for r in leaders_list[:5])
    closest = origin_summary.get("closest")
    bk_txt = f"Menor proximidade estatística à origem: {closest['display_name']} (B_k={closest['origin_distance_bk']:.3f})." if closest else ""

    return {
        "part_id": part_id,
        "is_valid": True,
        "configuracao": f"{result.algorithm.upper()} | Unidade: {unit_lbl} (N={result.n_total}) | Equipes: {len(prepared.selected_teams)} | {config_str}",
        "resultados": (
            f"Clusters válidos = {result.n_clusters_found} ({sizes_str}); Cobertura = {result.coverage_pct:.1f}% ({result.grouped_count}/{result.n_total}); "
            f"Silhouette = {result.silhouette if result.silhouette is not None else 'Indefinido'} (universo: {result.eval_universe}); "
            f"Davies-Bouldin = {result.davies_bouldin if result.davies_bouldin is not None else 'Indefinido'}; "
            f"Calinski-Harabasz = {result.calinski_harabasz if result.calinski_harabasz is not None else 'Indefinido'}."
        ),
        "caracterizacao": f"Lideranças independentes: {lead_summary}. {bk_txt}",
        "interpretacao": " ".join(part_notes),
        "limitacoes": list(result.limitations) + [
            "Separação exploratória em 7 variáveis de volume; não comprova eficiência tática ou relação causal."
        ],
    }


def _describe_metric_divergences(comp: dict, label: str) -> str:
    rows = [r for r in comp.get("rows", []) if r["coverage_pct"] == 100.0 and r["silhouette"] is not None]
    if not rows:
        return f"Em {label}, não há múltiplas partições de cobertura completa para confrontar."
    top_sil = max(rows, key=lambda r: float(r["silhouette"]))
    db_rows = [r for r in rows if r["davies_bouldin"] is not None]
    ch_rows = [r for r in rows if r["calinski_harabasz"] is not None]
    top_db = min(db_rows, key=lambda r: float(r["davies_bouldin"])) if db_rows else None
    top_ch = max(ch_rows, key=lambda r: float(r["calinski_harabasz"])) if ch_rows else None

    diff_names = {top_sil["name"]}
    if top_db:
        diff_names.add(top_db["name"])
    if top_ch:
        diff_names.add(top_ch["name"])

    if len(diff_names) == 1:
        return f"Em {label}, {top_sil['name']} liderou simultaneamente Silhouette ({top_sil['silhouette']:.4f}), Davies-Bouldin e Calinski-Harabasz entre as partições de cobertura completa."
    db_s = f"{top_db['name']} ({top_db['davies_bouldin']:.4f})" if top_db else "Indefinido"
    ch_s = f"{top_ch['name']} ({top_ch['calinski_harabasz']:.2f})" if top_ch else "Indefinido"
    return (
        f"Em {label}, as métricas divergem conforme seus critérios geométricos: maior Silhouette = {top_sil['name']} ({top_sil['silhouette']:.4f}); "
        f"menor Davies-Bouldin = {db_s}; maior Calinski-Harabasz = {ch_s}. Essa divergência reflete pesos distintos entre coesão, centróides e dispersão intercluster."
    )


def build_comparison_conclusion(
    comp_matches: dict,
    comp_teams: dict,
    ari_matches: dict | None = None,
    ari_teams: dict | None = None,
) -> dict:
    """Responde aos 10 tópicos da conclusão geral (Seção 49) e integra limitações gerais (Seção 50)."""
    m_full = comp_matches.get("best_full_coverage")
    t_full = comp_teams.get("best_full_coverage")
    db_m = next((r for r in comp_matches.get("rows", []) if r["key"] == "dbscan"), None)
    db_t = next((r for r in comp_teams.get("rows", []) if r["key"] == "dbscan"), None)

    best_m_txt = f"{m_full['full_name']} (Silhouette = {m_full['silhouette']:.4f} em 100%)" if m_full else "Nenhuma configuração full-coverage válida"
    best_t_txt = f"{t_full['full_name']} (Silhouette = {t_full['silhouette']:.4f} em 100%)" if t_full else "Nenhuma configuração full-coverage válida"

    items = [
        {"title": "1. O que os agrupamentos permitem observar", "text": "Permitem mapear padrões estatísticos de coocorrência entre volume ofensivo (PTS, AST, FG3M) e ações físicas/defensivas medidas (REB, STL, BLK, PF) em partidas individuais e perfis agregados de equipe."},
        {"title": "2. Padrões estatísticos identificados", "text": "Partições distinguem conjuntos de maior produção ofensiva/coletiva de grupos com destaque em rebotes/bloqueios ou perfis próximos ao centroide amostral, com sobreposição contínua nas bordas."},
        {"title": "3. Distribuição das equipes entre agrupamentos", "text": "Nas Partes 1 e 2, cada equipe selecionada espalha jogos por múltiplos clusters (evidenciado na matriz Equipe × Cluster e D_TV), recusando rótulos táticos fixos por time."},
        {"title": "4. Existência de perfis médios distintos (Parte 3)", "text": "Sim no nível agregado das 30 franquias, embora médias comprimam a dispersão intra-equipe observada na estatística descritiva (CV% e IQR do Projeto 1)."},
        {"title": "5. Maior Silhouette entre partições de cobertura completa (100%)", "text": f"Em Partidas: {best_m_txt}. Em 30 Equipes: {best_t_txt}. Trata-se do maior índice no universo comparável de cobertura total, não de superioridade universal."},
        {"title": "6. Concordância entre métricas complementares", "text": _describe_metric_divergences(comp_matches, "Partidas") + " " + _describe_metric_divergences(comp_teams, "Equipes (30)")},
        {"title": "7. Comportamento e cobertura do DBSCAN", "text": f"Em Partidas, DBSCAN agrupou {db_m['grouped_count']}/{db_m['total_count']} ({db_m['coverage_pct']:.1f}%, Sil={db_m['silhouette'] if db_m['silhouette'] is not None else 'Indefinido'}); em 30 Equipes, agrupou {db_t['grouped_count']}/{db_t['total_count']} ({db_t['coverage_pct']:.1f}%, Sil={db_t['silhouette'] if db_t['silhouette'] is not None else 'Indefinido'}), ilustrando que Silhouette parcial exclui ruído e não equivale ao recorte global."},
        {"title": "8. Influência dos hiperparâmetros", "text": "Variações em K, tipo de covariância (GMM full p=107 vs spherical p=26 em N=30), vizinhos no Spectral e raio ε / minPts no DBSCAN alteram fortemente cobertura, parcimônia e formação de grupos."},
        {"title": "9. Limitações metodológicas e amostrais", "text": "Separação modesta (Silhouette típico ~0,14–0,18 em 100%), ausência de pace/eficiência, amostra N=30 agregada na Parte 3 e dependência entre partidas repetidas."},
        {"title": "10. Conclusões que NÃO podem ser sustentadas", "text": "Não é válido afirmar superioridade tática comprovada, causalidade (AST causando PTS), melhor eficiência ofensiva/defensiva ou classificação universal definitiva de algoritmo campeão."},
    ]

    return {
        "synthesis_items": items,
        "limitations": PROJECT2_GENERAL_LIMITATIONS,
        "divergence_matches": _describe_metric_divergences(comp_matches, "Partidas"),
        "divergence_teams": _describe_metric_divergences(comp_teams, "Equipes (30)"),
        "ari_matches": ari_matches,
        "ari_teams": ari_teams,
    }


__all__ = [
    "PROJECT2_GENERAL_LIMITATIONS",
    "build_comparison_conclusion",
    "build_structured_conclusion",
]
