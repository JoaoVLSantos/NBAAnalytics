"""
theory.py
=========
Fundamentação teórica completa exigida no Projeto 2:
    * Justificativas dos hiperparâmetros do K-Means (n_clusters, init, n_init, random_state)
    * Os 7 tópicos teóricos fundamentais do K-Means
    * Teoria e formulação matemática dos 5 algoritmos implementados
"""

from __future__ import annotations

KMEANS_HYPERPARAMS_JUSTIFICATION: list[dict[str, str]] = [
    {
        "param": "StandardScaler (Pré-processamento)",
        "value": "μ = 0, σ = 1",
        "why": (
            "A distância Euclidiana é sensível à escala das variáveis. Sem padronização, PTS (média ~114) "
            "dominaria completamente o cálculo frente a BLK (~5) ou STL (~8), anulando o peso defensivo."
        ),
    },
    {
        "param": "n_clusters (K)",
        "value": "K ∈ {2, 3, 4}",
        "why": (
            "Permite comparar agrupamentos binários (ex.: alto vs. baixo ritmo), ternários (ofensivo, "
            "equilibrado, defensivo/físico) e quaternários, validando a melhor separação pelo Silhouette Score."
        ),
    },
    {
        "param": "init",
        "value": "'k-means++'",
        "why": (
            "Escolhe os centroides iniciais de forma probabilística proporcional à distância quadrática entre eles, "
            "evitando mínimos locais ruins e acelerando a convergência frente à inicialização puramente aleatória."
        ),
    },
    {
        "param": "n_init",
        "value": "10",
        "why": (
            "Executa o algoritmo 10 vezes com sementes iniciais distintas e seleciona a partição com menor "
            "inércia (WCSS), garantindo estabilidade mesmo em superfícies não-convexas."
        ),
    },
    {
        "param": "random_state",
        "value": "42",
        "why": (
            "Fixa o gerador pseudoaleatório para que os resultados, gráficos e rótulos sejam 100% reprodutíveis "
            "em qualquer execução local ou em produção."
        ),
    },
]

KMEANS_THEORY_ITEMS: list[dict[str, str]] = [
    {
        "title": "1. O que é um Centroide",
        "formula": "μ_k = (1 / |C_k|) ∑_{x_i ∈ C_k} x_i",
        "explanation": (
            "É o ponto central (vetor de médias aritméticas em todas as dimensões padronizadas) que representa "
            "o 'protótipo típico' de um cluster C_k. Não precisa coincidir com nenhuma partida real do dataset."
        ),
    },
    {
        "title": "2. Como a Distância Euclidiana Funciona",
        "formula": "d(x_i, μ_k) = √( ∑_{j=1}^{p} (x_{ij} - μ_{kj})² )",
        "explanation": (
            "Mede o comprimento em linha reta entre uma observação x_i e o centroide μ_k no espaço p-dimensional "
            "(aqui p = 7 variáveis). Quanto menor d, mais próximo o perfil estatístico."
        ),
    },
    {
        "title": "3. Como as Observações são Atribuídas aos Clusters",
        "formula": "c_i = argmin_{k ∈ {1..K}} ||x_i - μ_k||²",
        "explanation": (
            "Na etapa de atribuição (Assignment Step), cada partida ou time calcula sua distância para todos os K "
            "centroides e é associado ao grupo cujo centroide está mais próximo (partição de Voronoi)."
        ),
    },
    {
        "title": "4. Como os Centroides são Recalculados",
        "formula": "μ_k^{(t+1)} = (1 / |C_k^{(t)}|) ∑_{x_i ∈ C_k^{(t)}} x_i",
        "explanation": (
            "Na etapa de atualização (Update Step), após todas as observações trocarem ou manterem seus grupos, "
            "a posição de cada centroide é movida para a nova média aritmética dos pontos atualmente em C_k."
        ),
    },
    {
        "title": "5. O que Significa Convergência",
        "formula": "||μ_k^{(t+1)} - μ_k^{(t)}|| < tol  ou  C_k^{(t+1)} = C_k^{(t)}",
        "explanation": (
            "O algoritmo converge quando os centroides param de se mover significativamente entre iterações "
            "consecutivas e nenhuma observação muda de cluster, atingindo um mínimo local da função de custo."
        ),
    },
    {
        "title": "6. Função de Custo do K-Means (Inércia / WCSS)",
        "formula": "J = WCSS = ∑_{k=1}^{K} ∑_{x_i ∈ C_k} ||x_i - μ_k||²",
        "explanation": (
            "Within-Cluster Sum of Squares (WCSS) mede a soma das distâncias quadráticas internas de cada ponto "
            "ao seu centroide. O K-Means busca minimizar J, tornando os grupos internamente mais compactos."
        ),
    },
    {
        "title": "7. Por que o Resultado Pode Variar com a Inicialização",
        "formula": "J(μ^{(0)}) é não-convexa → múltiplos mínimos locais",
        "explanation": (
            "Como a função J possui vários mínimos locais, posições iniciais ruins podem aprisionar o algoritmo "
            "em partições subótimas. Por isso usamos `init='k-means++'` e `n_init=10`."
        ),
    },
]

PROJECT2_ALGORITHMS_THEORY: list[dict[str, str]] = [
    {
        "key": "kmeans",
        "name": "1. K-Means (Particional por Centroides)",
        "family": "Particional · Baseado em Centroides",
        "formula": "min_{C} ∑_{k=1}^{K} ∑_{x_i ∈ C_k} ||x_i - μ_k||²",
        "how_it_works": (
            "Divide o espaço em K regiões convexas iterando entre atribuir cada ponto ao centroide mais próximo "
            "e recalcular a média de cada grupo até a estabilização da inércia (WCSS)."
        ),
        "pros_cons": (
            "Rápido O(n·K·d·t) e altamente interpretável pelos centroides; assume clusters aproximadamente esféricos "
            "e exige definir K previamente."
        ),
    },
    {
        "key": "hierarchical",
        "name": "2. Hierarchical Clustering (Aglomerativo · Método de Ward)",
        "family": "Hierárquico · Baseado em Conectividade",
        "formula": "Δ(A, B) = (|A|·|B| / (|A| + |B|)) · ||μ_A - μ_B||²",
        "how_it_works": (
            "Inicia com cada observação como um cluster unitário e funde iterativamente o par de grupos que gera "
            "o menor aumento na soma dos quadrados intra-cluster (critério de Ward), formando um dendrograma."
        ),
        "pros_cons": (
            "Permite inspecionar toda a hierarquia de similaridade no dendrograma sem fixar K de início; "
            "possui complexidade maior O(n² log n) para bases muito grandes."
        ),
    },
    {
        "key": "dbscan",
        "name": "3. DBSCAN (Density-Based Spatial Clustering of Applications with Noise)",
        "family": "Baseado em Densidade",
        "formula": "|N_ε(x_i)| = |{x_j ∈ D : d(x_i, x_j) ≤ ε}| ≥ minPts",
        "how_it_works": (
            "Identifica pontos centrais (core points) com pelo menos `minPts` vizinhos em raio `ε`, expande "
            "clusters por alcançabilidade de densidade e rotula observações isoladas como ruído (-1)."
        ),
        "pros_cons": (
            "Não precisa de K, detecta formatos arbitrários e isola jogos/franquias atípicas naturalmente; "
            "é sensível à escolha de `ε` e sofre quando clusters têm densidades muito distintas."
        ),
    },
    {
        "key": "gmm",
        "name": "4. Gaussian Mixture Model (GMM)",
        "family": "Probabilístico · Modelo Generativo (EM)",
        "formula": "p(x) = ∑_{k=1}^{K} π_k · N(x | μ_k, Σ_k)",
        "how_it_works": (
            "Assume que os dados provêm de uma mistura de K distribuições gaussianas multivariadas com médias μ_k "
            "e matrizes de covariância Σ_k, ajustadas via algoritmo Expectation-Maximization (EM) maximizando a verossimilhança."
        ),
        "pros_cons": (
            "Fornece atribuição probabilística (soft clustering) e adapta-se a grupos elípticos graças a Σ_k; "
            "exige mais parâmetros quando d cresce e pode convergir para máximos locais."
        ),
    },
    {
        "key": "spectral",
        "name": "5. Spectral Clustering",
        "family": "Baseado em Grafos · Álgebra Linear",
        "formula": "L = D - W  (ou L_sym = I - D^{-1/2} W D^{-1/2})",
        "how_it_works": (
            "Constrói um grafo de similaridade W entre as observações, calcula os K menores autovetores da matriz "
            "Laplaciana L para projetar os dados em um espaço espectral de baixa dimensão e aplica K-Means."
        ),
        "pros_cons": (
            "Captura estruturas não-convexas e conexões em variedade (manifolds); requer escolha de K e "
            "construção do grafo de afinidade (k-vizinhos ou kernel RBF)."
        ),
    },
]

