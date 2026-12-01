"""
registry.py
===========
Registry Pattern para algoritmos de clustering.

Permite adicionar novos algoritmos sem modificar rotas nem templates.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AlgorithmSpec:
    """Metadados descritivos de um algoritmo suportado."""

    key: str
    name: str
    short_name: str
    family: str
    supports_k: bool
    description: str


ALGORITHM_REGISTRY: dict[str, AlgorithmSpec] = {
    "kmeans": AlgorithmSpec(
        key="kmeans",
        name="K-Means (Particional por Centroides)",
        short_name="K-Means",
        family="Particional",
        supports_k=True,
        description="Minimiza a soma das distâncias quadráticas intra-cluster (WCSS) até os centroides.",
    ),
    "hierarchical": AlgorithmSpec(
        key="hierarchical",
        name="Hierarchical Clustering (Aglomerativo · Ward)",
        short_name="Hierárquico",
        family="Hierárquico",
        supports_k=True,
        description="Constrói uma árvore de fusões (dendrograma) minimizando o incremento de variância (Ward).",
    ),
    "dbscan": AlgorithmSpec(
        key="dbscan",
        name="DBSCAN (Baseado em Densidade + Ruído)",
        short_name="DBSCAN",
        family="Densidade",
        supports_k=False,
        description="Descobre agrupamentos de forma arbitrária por vizinhança ε e isola observações atípicas como ruído (-1).",
    ),
    "gmm": AlgorithmSpec(
        key="gmm",
        name="Gaussian Mixture Model (GMM · EM)",
        short_name="GMM",
        family="Probabilístico",
        supports_k=True,
        description="Modela os dados como mistura de K distribuições gaussianas multivariadas via Expectation-Maximization.",
    ),
    "spectral": AlgorithmSpec(
        key="spectral",
        name="Spectral Clustering (Grafo de Afinidade)",
        short_name="Spectral",
        family="Baseado em Grafo",
        supports_k=True,
        description="Projeta os dados nos autovetores do Laplaciano do grafo de vizinhança antes de agrupar.",
    ),
}


def get_algorithm_spec(key: str) -> AlgorithmSpec:
    """Devolve a especificação do algoritmo ou fallback seguro para K-Means."""
    return ALGORITHM_REGISTRY.get(key, ALGORITHM_REGISTRY["kmeans"])

