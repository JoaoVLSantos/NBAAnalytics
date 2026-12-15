"""
questions.py
============
Respostas estruturadas e dinâmicas às 6 perguntas norteadoras do enunciado (`Projeto 2.pdf`, p. 2),
reproduzidas literalmente sem alterações de redação.

Cada resposta entrega: resposta direta, evidência quantitativa, interpretação estatística,
contextualização esportiva, limitação científica, identificação da configuração e universo.
"""

from __future__ import annotations

from .algorithms import ClusteringResult
from .preprocessing import PreparedClusteringData

VERBATIM_QUESTIONS: tuple[str, ...] = (
    "Quais equipes possuem perfis estatísticos semelhantes?",
    "Existem grupos de equipes ofensivamente semelhantes?",
    "Um time com muitos pontos também possui alto volume de assistências?",
    "Quais equipes se destacam em rebotes, mas não necessariamente em pontuação?",
    "É possível identificar grupos de equipes equilibradas, ofensivas, defensivas ou com características atípicas?",
    "Os agrupamentos encontrados pelos algoritmos realmente fazem sentido no contexto do basquete?",
)


def _format_config_label(prepared: PreparedClusteringData, result: ClusteringResult) -> str:
    ep = ", ".join(f"{k}={v}" for k, v in result.effective_params.items() if v is not None)
    scope_lbl = "Parte 3 (30 franquias agregadas)" if prepared.scope == "all_teams" else f"Partidas ({', '.join(prepared.selected_teams[:6])}{'...' if len(prepared.selected_teams) > 6 else ''})"
    return f"{result.algorithm.upper()} | {scope_lbl} | {ep}"


def _build_entry(
    number: int,
    *,
    direct_answer: str,
    evidence: str,
    interpretation: str,
    context: str,
    limitations: str,
    config_id: str,
    universe: str,
    status: str,
) -> dict[str, object]:
    question_text = VERBATIM_QUESTIONS[number - 1]
    full_answer = f"{direct_answer} Evidências: {evidence} Limitação: {limitations}"
    return {
        "number": number,
        "question": f"{number}. {question_text}",
        "raw_question": question_text,
        "direct_answer": direct_answer,
        "evidence": evidence,
        "interpretation": interpretation,
        "context": context,
        "limitations": limitations,
        "config_id": config_id,
        "universe": universe,
        "status": status,
        "answer": full_answer,
    }


def build_guiding_questions(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    profiles: list[dict],
    *,
    leaders_summary: dict,
    origin_summary: dict,
    team_matrix: dict,
    team_similarity: dict,
    pts_ast_reb_pts: dict,
    sil_diagnostics: dict,
) -> list[dict[str, object]]:
    """Constrói respostas dinâmicas e cientificamente rigorosas às 6 perguntas do enunciado."""
    config_id = _format_config_label(prepared, result)
    universe = f"{result.grouped_count}/{result.n_total} {prepared.unit_of_analysis}(s) (cobertura {result.coverage_pct:.1f}%)"
    valid_profiles = [p for p in profiles if p["cluster_id"] != -1]
    leader_map = {row["variable"]: row for row in leaders_summary.get("leaders", [])}

    # Caso degenerado (<2 clusters): respostas transparentes sem extrapolar grupos inexistentes
    if not result.applicable or result.n_clusters_found < 2:
        degen_note = (
            f"Com apenas {result.n_clusters_found} cluster(es) válido(s) e {result.n_noise} registro(s) não agrupado(s) "
            f"({result.coverage_pct:.1f}% de cobertura), não há partição válida em múltiplos agrupamentos nesta configuração."
        )
        r_s = pts_ast_reb_pts.get("pearson_scope")
        rho_s = pts_ast_reb_pts.get("spearman_scope")
        corr_txt = (
            f"Pearson r = {r_s:.4f} e Spearman rho = {rho_s:.4f} em N = {pts_ast_reb_pts['n_obs']} ({pts_ast_reb_pts['level_label']})."
            if r_s is not None and rho_s is not None
            else "Correlação indisponível por variância nula ou amostra insuficiente."
        )
        return [
            _build_entry(
                1,
                direct_answer="Não foi possível separar grupos distintos de equipes sob os parâmetros atuais.",
                evidence=degen_note,
                interpretation="A configuração atual não gerou partição multi-grupo comparável no espaço 7D.",
                context="Ajuste hiperparâmetros como ε ou minPts no DBSCAN caso deseje explorar subestruturas.",
                limitations="Resultado degenerado é matematicamente válido quando nenhum núcleo atinge densidade suficiente.",
                config_id=config_id,
                universe=universe,
                status=result.status,
            ),
            _build_entry(
                2,
                direct_answer="Sem partição válida para comparar subgrupos ofensivos entre clusters.",
                evidence=degen_note,
                interpretation="Médias agregadas de PTS, AST e FG3M não podem ser contrastadas entre >= 2 grupos.",
                context="A produção ofensiva observável depende de comparação entre agrupamentos válidos.",
                limitations="Sem 2 clusters válidos, apenas o resumo global do recorte está disponível.",
                config_id=config_id,
                universe=universe,
                status=result.status,
            ),
            _build_entry(
                3,
                direct_answer=(
                    f"No recorte analisado, observa-se associação descritiva entre PTS e AST ({corr_txt}), "
                    "independentemente da falta de múltiplos clusters."
                ),
                evidence=corr_txt,
                interpretation=pts_ast_reb_pts["caveat"],
                context="Volume alto de assistências frequentemente coocorre com maior pontuação coletiva, sem implicar relação causal.",
                limitations="Partição degenerada impede comparar médias de AST entre clusters distintos.",
                config_id=config_id,
                universe=universe,
                status=result.status,
            ),
            _build_entry(
                4,
                direct_answer="Não há clusters distintos nesta execução para isolar grupos específicos em rebotes vs. pontuação.",
                evidence=f"Quadrante (REB >= {pts_ast_reb_pts['reb_ref_mean']} e PTS < {pts_ast_reb_pts['pts_ref_mean']}): {pts_ast_reb_pts['quadrants']['reb_high_pts_low']} registro(s).",
                interpretation="A comparação por quadrantes REB × PTS permanece válida sobre a referência média do recorte.",
                context="REB contabiliza rebotes totais (defensivos e ofensivos), não apenas garantia defensiva.",
                limitations="Ausência de 2+ clusters válidos impede contrastar centroides de grupo.",
                config_id=config_id,
                universe=universe,
                status=result.status,
            ),
            _build_entry(
                5,
                direct_answer="A partição atual não formou agrupamentos válidos para diferenciar múltiplos perfis.",
                evidence=degen_note,
                interpretation="Quando DBSCAN classifica todos os pontos como -1, nenhuma região superou minPts no raio ε.",
                context="Ruído (-1) denota baixa densidade em 7D, não ausência absoluta de padrão esportivo.",
                limitations="Requer ao menos 2 clusters válidos para confrontar líderes, B_k e M_k.",
                config_id=config_id,
                universe=universe,
                status=result.status,
            ),
            _build_entry(
                6,
                direct_answer="Não há separação geométrica válida nesta configuração para sustentar interpretação por grupos.",
                evidence=f"Clusters válidos = {result.n_clusters_found}; Silhouette = Indefinido; Cobertura = {result.coverage_pct:.1f}%.",
                interpretation="Silhouette Score exige 2 <= K_válido <= N_eval - 1 e permanece indisponível.",
                context="Resultados nulos demonstram sensibilidade à definição de densidade em 7 dimensões.",
                limitations="Não altera artificialmente parâmetros para forçar grupos.",
                config_id=config_id,
                universe=universe,
                status=result.status,
            ),
        ]

    # Pergunta 1: Equipes semelhantes
    if prepared.scope == "all_teams":
        cluster_teams_txt = "; ".join(
            f"{p['display_name']} ({p['count']} eq.: {', '.join(p['teams'][:6])}{'...' if len(p['teams']) > 6 else ''})"
            for p in valid_profiles
        )
        q1_direct = "Os resultados identificam agrupamentos de franquias com médias próximas nas 7 variáveis selecionadas."
        q1_ev = cluster_teams_txt + (f"; {result.n_noise} não agrupada(s) (-1)." if result.n_noise > 0 else ".")
        q1_ctx = "Equipes no mesmo grupo partilham perfis médios semelhantes no período observado, mas podem diferir em regularidade (CV%/IQR)."
    else:
        t_rows = team_matrix.get("rows", [])
        dom_parts = []
        for tr in t_rows[:6]:
            best_cid = max(tr["pcts"], key=lambda cid: tr["pcts"][cid])
            cname = "Ruído (-1)" if best_cid == -1 else f"Cluster {best_cid + 1}"
            dom_parts.append(f"{tr['team']} -> {cname} ({tr['pcts'][best_cid]:.1f}%)")
        dtv_note = ""
        if team_similarity.get("available"):
            ms = team_similarity["most_similar"]
            dtv_note = f" Menor D_TV entre distribuições: {ms['team_a']} e {ms['team_b']} (D_TV = {ms['d_tv']:.4f})."
        q1_direct = "As equipes selecionadas distribuem suas observações equipe-partida em proporções distintas pelos clusters."
        q1_ev = "; ".join(dom_parts) + "." + dtv_note
        q1_ctx = "Compartilhar registros no mesmo cluster não implica perfis idênticos em todo o período observado, pois cada time alterna padrões entre jogos."

    # Pergunta 2: Grupos ofensivamente semelhantes
    pts_l = leader_map.get("PTS")
    ast_l = leader_map.get("AST")
    fg3_l = leader_map.get("FG3M")
    same_off_leader = bool(
        pts_l and ast_l and fg3_l and pts_l["leader_clusters"] == ast_l["leader_clusters"] == fg3_l["leader_clusters"]
    )
    q2_direct = (
        f"Sim: observa-se agrupamento líder conjunto em PTS, AST e FG3M ({pts_l['leader_names']})."
        if same_off_leader and pts_l
        else "Os destaques de pontuação (PTS), assistências (AST) e 3 pontos (FG3M) distribuem-se conforme os centroides observados."
    )
    q2_ev = (
        f"Líder PTS: {pts_l['leader_names']} ({pts_l['best_value']:.2f}); "
        f"AST: {ast_l['leader_names']} ({ast_l['best_value']:.2f}); "
        f"FG3M: {fg3_l['leader_names']} ({fg3_l['best_value']:.2f})."
        if pts_l and ast_l and fg3_l
        else "Sem liderança calculável."
    )

    # Pergunta 3: Pontos vs Assistências
    r_val = pts_ast_reb_pts.get("pearson_scope")
    rho_val = pts_ast_reb_pts.get("spearman_scope")
    q3_direct = (
        f"Os dados indicam associação descritiva positiva (r = {r_val:.4f}; rho = {rho_val:.4f}) no nível de {pts_ast_reb_pts['level_label']}."
        if r_val is not None and r_val >= 0.25
        else f"A associação linear observada entre PTS e AST é discreta ou nula (r = {r_val if r_val is not None else 'Indefinido'}; rho = {rho_val if rho_val is not None else 'Indefinido'})."
    )
    q3_ev = f"N = {pts_ast_reb_pts['n_obs']}; Pearson r = {r_val}; Spearman rho = {rho_val}; líder PTS = {pts_l['leader_names'] if pts_l else '—'}, líder AST = {ast_l['leader_names'] if ast_l else '—'}."

    # Pergunta 4: Rebotes vs Pontuação
    reb_l = leader_map.get("REB")
    diff_reb_pts = bool(reb_l and pts_l and reb_l["leader_clusters"] != pts_l["leader_clusters"])
    quad = pts_ast_reb_pts["quadrants"]
    q4_direct = (
        f"Sim: {reb_l['leader_names']} apresenta maior média de REB ({reb_l['best_value']:.2f}), diferente do líder em PTS ({pts_l['leader_names']})."
        if diff_reb_pts and reb_l and pts_l
        else (
            f"O mesmo grupo lidera REB ({reb_l['best_value']:.2f}) e PTS ({pts_l['best_value']:.2f}), embora {quad['reb_high_pts_low']} registro(s) estejam no quadrante REB >= média e PTS < média."
            if reb_l and pts_l
            else "Sem dados suficientes para comparar REB e PTS."
        )
    )
    hl_teams = ", ".join(pts_ast_reb_pts.get("high_reb_low_pts_teams", [])[:6]) or "nenhuma equipe agregada no quadrante"
    q4_ev = (
        f"Referência do recorte: REB = {pts_ast_reb_pts['reb_ref_mean']}, PTS = {pts_ast_reb_pts['pts_ref_mean']}. "
        f"Quadrante REB acima e PTS abaixo: {quad['reb_high_pts_low']} registro(s); equipes por média nesse quadrante: {hl_teams}."
    )

    # Pergunta 5: Equilibradas, ofensivas, defensivas ou atípicas
    closest = origin_summary.get("closest")
    stl_l = leader_map.get("STL")
    blk_l = leader_map.get("BLK")
    pf_l = leader_map.get("PF")
    is_exploratory_balanced = bool(closest and closest.get("origin_distance_bk", 99) < 0.75 and abs(closest.get("dominant_z", 99)) < 0.45)
    q5_ev_parts = []
    if closest:
        q5_ev_parts.append(f"Menor distância à média da amostra: {closest['display_name']} (B_k = {closest['origin_distance_bk']:.3f}, max |z| = {closest.get('max_abs_z_mk', 0):.3f})")
    if stl_l and blk_l and pf_l:
        q5_ev_parts.append(f"Líderes STL={stl_l['leader_names']}, BLK={blk_l['leader_names']}, PF={pf_l['leader_names']}")
    q5_ev_parts.append(f"Ruído DBSCAN (-1) = {result.n_noise}")
    q5_direct = (
        f"Observam-se destaques em variáveis ofensivas e ações defensivas medidas, com {closest['display_name']} mais próximo da média global (critério exploratório B_k = {closest['origin_distance_bk']:.3f})."
        if is_exploratory_balanced and closest
        else f"Os grupos distinguem combinações específicas (incluindo múltiplas lideranças no mesmo cluster); {closest['display_name'] if closest else 'nenhum grupo'} é o mais próximo da origem (B_k = {closest['origin_distance_bk']:.3f}), sem configurar perfil estritamente equilibrado em todas as dimensões."
    )

    # Pergunta 6: Sentido no contexto do basquete
    sil = result.silhouette
    neg_pct = sil_diagnostics.get("negative_pct", 0.0)
    if sil is None:
        q6_direct = "Não há separação avaliável (Silhouette indisponível) nesta configuração."
    elif sil < 0.25:
        q6_direct = f"Os grupos oferecem uma segmentação descritiva plausível nas métricas medidas, porém com separação geométrica limitada (Silhouette = {sil:.4f}) e sobreposição relevante."
    else:
        q6_direct = f"Os agrupamentos apresentam estrutura estatisticamente interpretável com separação moderada no subconjunto avaliado (Silhouette = {sil:.4f})."
    q6_ev = (
        f"Silhouette = {sil if sil is not None else 'Indefinido'} ({result.eval_universe}); DB = {result.davies_bouldin}; "
        f"CH = {result.calinski_harabasz}; s_i < 0 em {neg_pct:.1f}% dos pontos avaliados."
    )

    return [
        _build_entry(
            1,
            direct_answer=q1_direct,
            evidence=q1_ev,
            interpretation="A similaridade entre equipes depende da proximidade nos perfis médios (Parte 3) ou na distribuição entre grupos (Partes 1 e 2).",
            context=q1_ctx,
            limitations="As 7 variáveis não capturam mando de quadra, força de tabela, lesões ou elencos.",
            config_id=config_id,
            universe=universe,
            status=result.status,
        ),
        _build_entry(
            2,
            direct_answer=q2_direct,
            evidence=q2_ev,
            interpretation="As médias em unidades originais e Z-scores apontam onde há maior volume combinado de PTS, AST e FG3M.",
            context="Maior volume médio de pontos ou bolas de 3 indica produção observada elevada, não maior eficiência de arremesso ou posse.",
            limitations="Faltam métricas de posses (pace) e aproveitamento (TS%/eFG%) na matriz principal.",
            config_id=config_id,
            universe=universe,
            status=result.status,
        ),
        _build_entry(
            3,
            direct_answer=q3_direct,
            evidence=q3_ev,
            interpretation=pts_ast_reb_pts["caveat"],
            context="Pontuação elevada ocorre tanto em sequências de passe coletivo (AST altas) quanto por volume individual ou lances livres.",
            limitations="Correlação no nível agregado das 30 equipes não equivale necessariamente à correlação intra-equipe jogo a jogo.",
            config_id=config_id,
            universe=universe,
            status=result.status,
        ),
        _build_entry(
            4,
            direct_answer=q4_direct,
            evidence=q4_ev,
            interpretation="O contraste entre os Z-scores de REB e PTS mostra se o volume nas tábuas acompanha ou diverge da pontuação média.",
            context="Rebotes altos com pontuação moderada sugerem maior participação na disputa por segundas posses e rebotes defensivos observados.",
            limitations="REB soma rebotes ofensivos e defensivos e depende do volume de arremessos errados na partida.",
            config_id=config_id,
            universe=universe,
            status=result.status,
        ),
        _build_entry(
            5,
            direct_answer=q5_direct,
            evidence="; ".join(q5_ev_parts) + ".",
            interpretation="Um mesmo cluster pode concentrar múltiplas lideranças (PTS, AST, FG3M, STL, PF), enquanto B_k e M_k medem distância ao centroide global sem pressupor equilíbrio tático.",
            context="Maior média de STL e BLK indica maior frequência nessas ações defensivas observadas; PF mais alto indica apenas mais faltas, não melhor defesa.",
            limitations="Clusters pequenos ou próximos da origem não devem ser rotulados automaticamente como arquétipos puros ou anomalias.",
            config_id=config_id,
            universe=universe,
            status=result.status,
        ),
        _build_entry(
            6,
            direct_answer=q6_direct,
            evidence=q6_ev,
            interpretation="A sobreposição entre grupos reflete natureza contínua das estatísticas da NBA; valores positivos baixos de Silhouette ainda sustentam leitura exploratória desde que suas fronteiras sejam qualificadas.",
            context="Os perfis refletem combinações interpretáveis do box score, mas não comprovam por si estratégias táticas sem validação técnica independente.",
            limitations="Sensível ao algoritmo, à escala (Z-score), à escolha de K/ε e à cobertura da partição.",
            config_id=config_id,
            universe=universe,
            status=result.status,
        ),
    ]
