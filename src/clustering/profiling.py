"""
profiling.py
============
Interpretação automática dos clusters, comparação K=2,3,4, comparação dos
5 algoritmos e respostas analíticas às 6 perguntas do enunciado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CLUSTER_PALETTE, NOISE_COLOR, VALID_K_VALUES
from src.data_prep import TEAM_COL

from .algorithms import ClusteringResult, run_clustering
from .preprocessing import PreparedClusteringData
from .registry import ALGORITHM_REGISTRY

# Mapeamento de variável de destaque -> título e descrição semântica exigida no enunciado
_TRAIT_CATALOG: dict[str, tuple[str, str]] = {
    "PTS": (
        "Maior Pontuação (Produção Ofensiva)",
        "Observações com maior média de pontos convertidos, refletindo alto volume ofensivo.",
    ),
    "AST": (
        "Maior Número de Assistências (Jogo Coletivo)",
        "Observações caracterizadas por maior distribuição de bola e participação coletiva.",
    ),
    "REB": (
        "Maior Número de Rebotes (Domínio de Tábua)",
        "Observações em que o desempenho nos rebotes defensivos e ofensivos se sobressai.",
    ),
    "FG3M": (
        "Maior Produção de Cestas de 3 Pontos",
        "Observações com elevada conversão de arremessos de longa distância (perímetro).",
    ),
    "PF": (
        "Maior Número de Faltas Cometidas",
        "Observações marcadas por maior intensidade física e maior número de faltas.",
    ),
    "STL": (
        "Maior Pressão Defensiva (Roubos de Bola)",
        "Observações com destaque na recuperação de posse e agressividade nas linhas de passe.",
    ),
    "BLK": (
        "Maior Proteção de Aro (Bloqueios)",
        "Observações com forte presença defensiva próxima à cesta e alto número de tocos.",
    ),
}


def _classify_cluster_trait(z_means: dict[str, float], cluster_id: int) -> tuple[str, str, str]:
    """Atribui um rótulo semântico claro com base no maior z-score médio do cluster."""
    if cluster_id == -1:
        return (
            "Ruído / Perfil Atípico (DBSCAN)",
            "Observações isoladas em regiões de baixa densidade que fogem do padrão dos agrupamentos principais.",
            "atypical",
        )

    max_var = max(z_means, key=lambda col: z_means[col])
    max_z = z_means[max_var]
    spread = max(abs(v) for v in z_means.values())

    if spread < 0.35 or max_z < 0.25:
        return (
            "Características Equilibradas",
            "Observações com comportamento intermediário e distribuição equilibrada entre as métricas analisadas.",
            "balanced",
        )

    title, desc = _TRAIT_CATALOG.get(
        max_var,
        ("Perfil Estatístico Distinto", "Combinação específica de métricas ofensivas e defensivas."),
    )
    return title, desc, max_var.lower()


def profile_clusters(prepared: PreparedClusteringData, result: ClusteringResult) -> list[dict]:
    """Constrói perfis descritivos, médias reais, z-scores e times de cada cluster."""
    df_tagged = prepared.work_df.copy()
    df_tagged["_cluster"] = result.labels

    features = prepared.features
    n_total = len(df_tagged) or 1
    unique_ids = sorted(int(c) for c in np.unique(result.labels) if c != -1)
    if -1 in result.labels:
        unique_ids.append(-1)

    profiles: list[dict] = []
    for cid in unique_ids:
        mask = df_tagged["_cluster"] == cid
        sub_raw = df_tagged.loc[mask, features]
        sub_scaled = prepared.X_scaled[result.labels == cid]

        means = {col: round(float(sub_raw[col].mean()), 2) for col in features}
        z_means = {col: round(float(sub_scaled[:, idx].mean()), 3) for idx, col in enumerate(features)}

        trait_title, trait_desc, badge_key = _classify_cluster_trait(z_means, cid)
        display_name = "Ruído (-1)" if cid == -1 else f"Cluster {cid + 1}"
        color = NOISE_COLOR if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]

        teams_list: list[str] = []
        if TEAM_COL in df_tagged.columns:
            teams_list = sorted(df_tagged.loc[mask, TEAM_COL].dropna().unique().tolist())

        profiles.append({
            "cluster_id": cid,
            "display_name": display_name,
            "trait_title": trait_title,
            "trait_desc": trait_desc,
            "badge_key": badge_key,
            "color": color,
            "count": int(mask.sum()),
            "pct": round(float(mask.sum()) / n_total * 100, 2),
            "means": means,
            "z_means": z_means,
            "teams": teams_list,
        })

    return profiles


def compare_k_values(
    prepared: PreparedClusteringData,
    *,
    algorithm: str = "kmeans",
    k_values: tuple[int, ...] = VALID_K_VALUES,
) -> dict:
    """Avalia K = 2, 3, 4 calculando Silhouette Score e métricas auxiliares."""
    effective_algo = "kmeans" if algorithm == "dbscan" else algorithm
    rows: list[dict] = []

    for k in k_values:
        if k >= len(prepared.X_scaled):
            continue
        res = run_clustering(prepared, algorithm=effective_algo, n_clusters=k)
        rows.append({
            "k": k,
            "silhouette": res.silhouette,
            "inertia": res.extra_metrics.get("inertia_wcss"),
            "bic": res.extra_metrics.get("bic"),
            "n_clusters_found": res.n_clusters_found,
        })

    valid_rows = [r for r in rows if r["silhouette"] is not None]
    best_row = max(valid_rows, key=lambda r: r["silhouette"]) if valid_rows else None

    if best_row:
        justification = (
            f"Com base no Silhouette Score, K = {best_row['k']} apresentou a melhor separação "
            f"entre os grupos (Silhouette = {best_row['silhouette']:.4f}). Valores mais altos (próximos de +1) "
            f"indicam que as observações estão bem coesas dentro do próprio cluster e bem separadas dos demais."
        )
    else:
        justification = "Não foi possível calcular o Silhouette Score para os valores de K testados."

    return {
        "algorithm_used": ALGORITHM_REGISTRY[effective_algo].short_name,
        "rows": rows,
        "best_k": best_row["k"] if best_row else None,
        "best_silhouette": best_row["silhouette"] if best_row else None,
        "justification": justification,
    }


def compare_algorithms(
    prepared: PreparedClusteringData,
    *,
    n_clusters: int = 3,
    eps: float = 1.8,
    min_samples: int = 4,
) -> dict:
    """Executa e compara todos os 5 algoritmos para apoiar a tomada de decisão."""
    rows: list[dict] = []
    for key, spec in ALGORITHM_REGISTRY.items():
        res = run_clustering(
            prepared,
            algorithm=key,
            n_clusters=n_clusters,
            eps=eps,
            min_samples=min_samples,
        )
        # Tamanho do maior e do menor cluster válido
        valid_counts = [int((res.labels == c).sum()) for c in np.unique(res.labels) if c != -1]
        rows.append({
            "key": key,
            "name": spec.short_name,
            "full_name": spec.name,
            "family": spec.family,
            "n_clusters": res.n_clusters_found,
            "n_noise": res.n_noise,
            "silhouette": res.silhouette,
            "min_cluster_size": min(valid_counts) if valid_counts else 0,
            "max_cluster_size": max(valid_counts) if valid_counts else 0,
            "extra": res.extra_metrics,
        })

    ranked = [r for r in rows if r["silhouette"] is not None]
    best = max(ranked, key=lambda r: r["silhouette"]) if ranked else None

    if best:
        summary = (
            f"Entre os 5 algoritmos avaliados sobre este recorte, o {best['full_name']} obteve o maior "
            f"Silhouette Score ({best['silhouette']:.4f}), formando {best['n_clusters']} grupos consistentes. "
            f"Já o DBSCAN é valioso de forma complementar para isolar partidas/franquias atípicas como ruído "
            f"({rows[2]['n_noise']} observação(ões) isolada(s))."
        )
    else:
        summary = (
            "Ajuste os hiperparâmetros (como o ε do DBSCAN) para garantir ao menos 2 grupos válidos "
            "na comparação completa."
        )

    return {"rows": rows, "best_algorithm": best["key"] if best else None, "summary": summary}


def answer_basketball_questions(
    prepared: PreparedClusteringData,
    result: ClusteringResult,
    profiles: list[dict],
) -> list[dict[str, str]]:
    """Responde dinamicamente às 6 perguntas norteadoras do enunciado no contexto da NBA."""
    valid_profiles = [p for p in profiles if p["cluster_id"] != -1]
    unit_word = "franquias" if prepared.scope == "all_teams" else "partidas"

    # Correlação PTS x AST no recorte atual
    df_w = prepared.work_df
    corr_pts_ast = float(df_w["PTS"].corr(df_w["AST"])) if {"PTS", "AST"}.issubset(df_w.columns) else 0.0

    best_pts = max(valid_profiles, key=lambda p: p["means"].get("PTS", 0.0)) if valid_profiles else None
    best_reb = max(valid_profiles, key=lambda p: p["means"].get("REB", 0.0)) if valid_profiles else None
    best_ast = max(valid_profiles, key=lambda p: p["means"].get("AST", 0.0)) if valid_profiles else None
    balanced = next((p for p in valid_profiles if p["badge_key"] == "balanced"), None)

    sil_str = f"{result.silhouette:.4f}" if result.silhouette is not None else "N/D"

    def _fmt_teams(prof: dict | None) -> str:
        if not prof or not prof["teams"]:
            return "—"
        return ", ".join(prof["teams"][:8]) + ("..." if len(prof["teams"]) > 8 else "")

    return [
        {
            "question": "1. Quais equipes possuem perfis estatísticos semelhantes?",
            "answer": (
                f"Os {len(valid_profiles)} grupos identificados reúnem {unit_word} com assinaturas estatísticas próximas nas 7 variáveis. "
                + (
                    f"Por exemplo, o {best_pts['display_name']} ({best_pts['count']} {unit_word}) concentra: {_fmt_teams(best_pts)}."
                    if best_pts
                    else ""
                )
            ),
        },
        {
            "question": "2. Existem grupos de equipes ofensivamente semelhantes?",
            "answer": (
                f"Sim. O {best_pts['display_name']} apresenta a maior média ofensiva com {best_pts['means'].get('PTS', 0):.2f} PTS "
                f"e {best_pts['means'].get('FG3M', 0):.2f} cestas de 3 pontos por jogo, agrupando desempenhos de alto ritmo e eficiência de arremesso."
                if best_pts
                else "Não há clusters válidos suficientes para destacar o grupo ofensivo."
            ),
        },
        {
            "question": "3. Um time com muitos pontos também possui alto volume de assistências?",
            "answer": (
                f"No recorte analisado, a correlação linear de Pearson entre PTS e AST é r = {corr_pts_ast:.2f}. "
                + (
                    f"O grupo líder em pontuação ({best_pts['display_name']}: {best_pts['means'].get('PTS', 0):.2f} PTS) "
                    f"registra {best_pts['means'].get('AST', 0):.2f} AST, enquanto o líder em assistências "
                    f"({best_ast['display_name']}) registra {best_ast['means'].get('AST', 0):.2f} AST — "
                    f"{'confirmando forte associação entre jogo coletivo e alta pontuação.' if corr_pts_ast >= 0.4 else 'mostrando que parte da pontuação também ocorre via jogadas individuais (isolation) e lances livres.'}"
                    if best_pts and best_ast
                    else ""
                )
            ),
        },
        {
            "question": "4. Quais equipes se destacam em rebotes, mas não necessariamente em pontuação?",
            "answer": (
                (
                    f"O {best_reb['display_name']} lidera em rebotes ({best_reb['means'].get('REB', 0):.2f} REB) "
                    + (
                        f"com {best_reb['means'].get('PTS', 0):.2f} PTS — distinto do líder ofensivo ({best_pts['display_name']}), "
                        f"evidenciando equipes de garrafão/defesa física ({_fmt_teams(best_reb)})."
                        if best_pts and best_reb["cluster_id"] != best_pts["cluster_id"]
                        else "coincidindo com o grupo de maior pontuação neste K, pois posses extras via rebote ofensivo alimentam o ataque."
                    )
                )
                if best_reb
                else "Dados insuficientes para isolar destaque em rebotes."
            ),
        },
        {
            "question": "5. É possível identificar grupos de equipes equilibradas, ofensivas, defensivas ou com características atípicas?",
            "answer": (
                "Sim. "
                + (
                    f"O {balanced['display_name']} representa o perfil equilibrado ({balanced['count']} {unit_word}). "
                    if balanced
                    else "Os centroides evidenciam separação clara entre perfis ofensivos (PTS/FG3M/AST) e defensivos/físicos (REB/STL/BLK/PF). "
                )
                + (
                    f"Além disso, o DBSCAN isolou {result.n_noise} observação(ões) como ruído atípico."
                    if result.n_noise > 0
                    else "Perfis extremos também aparecem claramente nas caudas dos BoxPlots por cluster."
                )
            ),
        },
        {
            "question": "6. Os agrupamentos encontrados pelos algoritmos realmente fazem sentido no contexto do basquete?",
            "answer": (
                f"Sim. Com Silhouette Score = {sil_str}, os clusters refletem arquétipos táticos reais da NBA: "
                f"jogos/equipes de alto pace e volume no perímetro (PTS + AST + FG3M altos), jogos físicos de garrafão "
                f"(REB + BLK + PF altos) e atuações equilibradas de temporada regular."
            ),
        },
    ]

