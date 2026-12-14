"""
theory.py
=========
Fundamentação teórica revisada cientificamente (Etapa 6):
    * Justificativas dos hiperparâmetros do K-Means (sem alegar ótimo global garantido)
    * Os 7 tópicos teóricos fundamentais do K-Means
    * Formulação matemática, etapas, pressupostos e correspondência real dos 5 algoritmos
    * Referências metodológicas originais separadas da documentação consultada
"""

from __future__ import annotations

KMEANS_HYPERPARAMS_JUSTIFICATION: list[dict[str, str]] = [
    {
        "param": "StandardScaler (Pré-processamento)",
        "value": "μ = 0, σ = 1 (ddof = 0)",
        "why": (
            "A distância Euclidiana varia diretamente com a escala numérica das variáveis. Sem padronização Z-Score, "
            "PTS (ordem ~100–120) dominaria variáveis de menor magnitude como BLK ou STL (~5–10)."
        ),
    },
    {
        "param": "n_clusters (K)",
        "value": "K ∈ {2, 3, 4}",
        "why": (
            "Permite inspecionar partições exploratórias binárias, ternárias e quaternárias nas 7 métricas, confrontando "
            "Silhouette, Davies-Bouldin, Calinski-Harabasz e inércia (WCSS) sem pressupor arquétipos fixos."
        ),
    },
    {
        "param": "init",
        "value": "'k-means++'",
        "why": (
            "Seleciona centroides iniciais de forma probabilística proporcional ao quadrado da distância entre eles, "
            "reduzindo o risco de aprisionamento em mínimos locais ruins frente à escolha puramente aleatória."
        ),
    },
    {
        "param": "n_init",
        "value": "10",
        "why": (
            "Executa 10 reinicializações distintas e retém a partição de menor inércia observada. Isso melhora a robustez "
            "prática em superfícies não convexas, mas não garante estabilidade absoluta nem convergência ao ótimo global."
        ),
    },
    {
        "param": "random_state",
        "value": "42",
        "why": (
            "Fixa a semente pseudoaleatória no ambiente computacional analisado para reprodutibilidade exata das "
            "execuções nesta base e configuração; partições distintas podem emergir sob outras sementes."
        ),
    },
]

KMEANS_THEORY_ITEMS: list[dict[str, str]] = [
    {
        "title": "1. O que é um Centroide",
        "formula": r"\[\mu_k = \frac{1}{|C_k|} \sum_{x_i \in C_k} x_i\]",
        "explanation": (
            "Vetor das médias aritméticas das observações pertencentes ao cluster Cₖ no espaço padronizado d = 7. "
            "Representa o protótipo geométrico médio do grupo, não precisando coincidir com nenhuma observação real."
        ),
    },
    {
        "title": "2. Como a Distância Euclidiana Funciona",
        "formula": r"\[d(x_i, \mu_k) = \sqrt{\sum_{j=1}^{p} (x_{ij} - \mu_{kj})^2}\]",
        "explanation": (
            "Mede o comprimento geométrico entre a observação xᵢ e o centroide μₖ no espaço p-dimensional (p = 7). "
            "Em espaço padronizado, todas as variáveis contribuem inicialmente com variância unitária."
        ),
    },
    {
        "title": "3. Como as Observações são Atribuídas aos Clusters",
        "formula": r"\[c_i = \arg\min_{k \in \{1,\dots,K\}} \|x_i - \mu_k\|^2\]",
        "explanation": (
            "Na etapa de atribuição (Assignment Step), cada observação é associada ao centroide de menor distância "
            "Euclidiana quadrática, gerando células convexas de Voronoi."
        ),
    },
    {
        "title": "4. Como os Centroides são Recalculados",
        "formula": r"\[\mu_k^{(t+1)} = \frac{1}{|C_k^{(t)}|} \sum_{x_i \in C_k^{(t)}} x_i\]",
        "explanation": (
            "Na etapa de atualização (Update Step), cada centroide é movido para a média exata dos pontos atribuídos a Cₖ "
            "na iteração t, reduzindo monotonicamente a função objetivo até a convergência."
        ),
    },
    {
        "title": "5. O que Significa Convergência",
        "formula": r"\[\|\mu_k^{(t+1)} - \mu_k^{(t)}\| < \text{tol} \quad \text{ou} \quad C_k^{(t+1)} = C_k^{(t)}\]",
        "explanation": (
            "Indica que o deslocamento dos centroides caiu abaixo da tolerância numérica ou que as atribuições não mudam "
            "entre iterações. Convergência no K-Means significa atingir um mínimo local, não necessariamente o ótimo global."
        ),
    },
    {
        "title": "6. Função de Custo do K-Means (Inércia / WCSS)",
        "formula": r"\[J = \text{WCSS} = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|^2\]",
        "explanation": (
            "Soma das distâncias quadráticas internas (Within-Cluster Sum of Squares). Como J decresce monotonicamente "
            "quando K aumenta, menor inércia isoladamente não define o K mais adequado."
        ),
    },
    {
        "title": "7. Por que o Resultado Pode Variar com a Inicialização",
        "formula": r"\[J(\mu^{(0)}) \text{ é não convexa} \implies \text{múltiplos mínimos locais}\]",
        "explanation": (
            "Como o problema de particionamento é NP-difícil e não convexo, centroides iniciais diferentes podem convergir "
            "a mínimos locais distintos. O uso de k-means++ e n_init = 10 mitiga esse risco sem eliminá-lo totalmente."
        ),
    },
]

PROJECT2_ALGORITHMS_THEORY: list[dict[str, str]] = [
    {
        "key": "kmeans",
        "name": "1. K-Means (Particional por Centroides)",
        "family": "Particional · Centroides",
        "definition": "Particiona N observações em K conjuntos disjuntos associando cada ponto ao centroide mais próximo.",
        "objective": "Minimizar a inércia intracluster (WCSS) até um mínimo local.",
        "formula": r"\[\min_{C} \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|^2\]",
        "steps": "1) Inicializa K centroides (k-means++); 2) Atribui pontos ao centroide mais próximo; 3) Recalcula centroides médios; 4) Repete até tolerância.",
        "hyperparams": "n_clusters (K ∈ {2,3,4}), init='k-means++', n_init=10, random_state=42.",
        "assumptions": "Clusters aproximadamente convexos, esféricos e de variâncias comparáveis sob distância Euclidiana.",
        "implementation_alignment": "Corresponde diretamente ao algoritmo de Lloyd implementado em `sklearn.cluster.KMeans`.",
        "how_it_works": "Itera atribuição por menor distância Euclidiana quadrática e atualização da média dos clusters até convergência local da WCSS.",
        "pros_cons": "Escala bem O(N·K·d·t) e facilita leitura de centroides; assume grupos aproximadamente esféricos, sofre com outliers e converge a mínimos locais.",
    },
    {
        "key": "hierarchical",
        "name": "2. Hierarchical Clustering (Aglomerativo)",
        "family": "Hierárquico · Conectividade",
        "definition": "Constrói uma hierarquia bottom-up fundindo iterativamente os pares de grupos mais próximos segundo o critério de linkage.",
        "objective": "Obter uma árvore de fusões (dendrograma) minimizando o critério de linkage (padrão Ward).",
        "formula": r"\[\Delta(A, B) = \frac{|A|\cdot|B|}{|A| + |B|} \|\mu_A - \mu_B\|^2 \quad (\text{Ward · Euclidiana})\]",
        "steps": "1) Inicia com N grupos unitários; 2) Calcula matriz de distâncias; 3) Funde o par de menor Δ(A,B); 4) Corta a árvore em K grupos.",
        "hyperparams": "n_clusters (K), linkage ∈ {ward, complete, average, single}, metric='euclidean' (obrigatório em Ward).",
        "assumptions": "Decisões gananciosas de fusão irreversíveis; Ward pressupõe geometria Euclidiana e variância aditiva.",
        "implementation_alignment": "Implementado via `AgglomerativeClustering` e `scipy.cluster.hierarchy.linkage`; perfis exibidos são médias empíricas pós-corte.",
        "how_it_works": "Parte de cada registro isolado e realiza fusões sucessivas registradas no dendrograma até atingir K clusters no corte final.",
        "pros_cons": "Revela estrutura multinível no dendrograma sem pré-fixar K na construção da árvore; fusões precoces não são revisadas e custo cresce quadraticamente.",
    },
    {
        "key": "dbscan",
        "name": "3. DBSCAN (Baseado em Densidade + Ruído)",
        "family": "Densidade",
        "definition": "Agrupa regiões conectadas de alta densidade local e rotula observações em baixa densidade como ruído (-1).",
        "objective": "Detectar clusters de formato arbitrário sem fixar K antecipadamente, isolando pontos fora de densidade.",
        "formula": r"\[|N_\varepsilon(x_i)| = |\{x_j \in D : d(x_i, x_j) \le \varepsilon\}| \ge \text{minPts}\]",
        "steps": "1) Identifica core points com ≥ minPts vizinhos no raio ε; 2) Conecta regiões por alcançabilidade; 3) Marca border points; 4) Rotula isolados como -1.",
        "hyperparams": "eps (ε ∈ [0.3, 6.0], padrão 1.8), min_samples (minPts ∈ [2, 20], padrão 3), metric='euclidean'.",
        "assumptions": "Densidade relativamente homogênea entre os agrupamentos no raio escolhido; sem pressuposto de convexidade.",
        "implementation_alignment": "Corresponde exatamente a `sklearn.cluster.DBSCAN`; Silhouette é calculado apenas nos pontos agrupados (excluindo -1) e cobertura é reportada.",
        "how_it_works": "Expande clusters a partir de pontos centrais densos (core points) em raio ε e separa como ruído (-1) pontos que não pertencem a regiões densas.",
        "pros_cons": "Dispensa K prévio e isola perfis raros como -1; sensível a ε/minPts, sofre com densidades variadas e alta dimensionalidade.",
    },
    {
        "key": "gmm",
        "name": "4. Gaussian Mixture Model (GMM · EM)",
        "family": "Probabilístico · Modelo Generativo",
        "definition": "Modela os dados como mistura probabilística ponderada de K distribuições Gaussianas multivariadas.",
        "objective": "Maximizar a log-verossimilhança marginal por meio do algoritmo Expectation-Maximization (EM).",
        "formula": r"\[p(x) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(x \mid \mu_k, \Sigma_k), \qquad \text{BIC} = -2\ln(\hat{L}) + p\ln(N)\]",
        "steps": "1) Inicializa parâmetros; 2) Passo E: estima responsabilidades γ_ik = P(z_i=k|x_i); 3) Passo M: atualiza π_k, μ_k, Σ_k; 4) Repete até tolerância.",
        "hyperparams": "n_components (K), covariance_type ∈ {full, tied, diag, spherical}, n_init=5, reg_covar=1e-5, random_state=42.",
        "assumptions": "Aderência aproximada de cada componente à forma elíptica Gaussiana; sensível à razão p/N em amostras reduzidas.",
        "implementation_alignment": "Implementado via `sklearn.mixture.GaussianMixture`; calcula p parâmetros livres exatos, AIC, BIC e entropia H_i das posteriors.",
        "how_it_works": "Ajusta médias, covariâncias e pesos por EM oferecendo probabilidades contínuas de pertencimento e rótulo rígido pelo máximo posterior.",
        "pros_cons": "Modela elipses e incerteza (soft clustering); em N=30 com covariância 'full' (p=107 para K=3, d=7) há alta complexidade nominal e risco de sobreajuste.",
    },
    {
        "key": "spectral",
        "name": "5. Spectral Clustering (Grafo e Autovetores)",
        "family": "Baseado em Grafos · Álgebra Linear",
        "definition": "Representa similaridades entre observações em um grafo ponderado W e agrupa em um subespaço obtido do Laplaciano.",
        "objective": "Encontrar corte balanceado em grafo de afinidade via projeção nos K autovetores principais do Laplaciano normalizado.",
        "formula": r"\[L_{\text{sym}} = I - D^{-1/2} W D^{-1/2} \quad (\text{ou } L = D - W)\]",
        "steps": "1) Constrói matriz de afinidade W (k-NN ou RBF); 2) Obtém Laplaciano e K autovetores; 3) Normaliza linhas; 4) Aplica K-Means no embedding espectral.",
        "hyperparams": "n_clusters (K), affinity ∈ {nearest_neighbors, rbf}, n_neighbors (padrão 10), assign_labels='kmeans', random_state=42.",
        "assumptions": "Conectividade suficiente do grafo para formar componentes coerentes; sensível ao número de vizinhos ou largura RBF.",
        "implementation_alignment": "`sklearn.cluster.SpectralClustering` usa o Laplaciano normalizado (Shi-Malik/Ng-Jordan-Weiss) sobre W e preserva avisos de grafo desconectado.",
        "how_it_works": "Constrói grafo de vizinhos/similaridade, extrai autovetores do Laplaciano normalizado para revelar variedade não linear e particiona via K-Means.",
        "pros_cons": "Captura estruturas não convexas; pode gerar grafos desconectados dependendo de n_neighbors e escala pior para bases massivas.",
    },
]

THEORY_REFERENCES: dict[str, list[dict[str, str]]] = {
    "consulted": [
        {
            "title": "Enunciados Projeto 1 e Projeto 2 — UFAPE (Laboratório de Ciência de Dados)",
            "detail": "Documentos-base da disciplina definindo variáveis obrigatórias, perguntas norteadoras e estrutura avaliativa.",
        },
        {
            "title": "Documentação Oficial scikit-learn (`sklearn.cluster`, `sklearn.mixture`, `sklearn.metrics`)",
            "detail": "Especificação algorítmica de KMeans, AgglomerativeClustering, DBSCAN, GaussianMixture, SpectralClustering, Silhouette, Davies-Bouldin, Calinski-Harabasz e ARI.",
        },
        {
            "title": "Documentação Oficial SciPy (`scipy.cluster.hierarchy`, `scipy.stats`)",
            "detail": "Implementação de linkage/dendrograma hierárquico e correlações descritivas de Pearson e Spearman.",
        },
    ],
    "methodological": [
        {"title": "MacQueen (1967) e Lloyd (1982)", "detail": "Formulação clássica e algoritmo iterativo de quantização/particionamento do K-Means."},
        {"title": "Arthur & Vassilvitskii (2007)", "detail": "Inicialização `k-means++` com ponderação probabilística pelas distâncias quadráticas."},
        {"title": "Ward (1963)", "detail": "Critério hierárquico aglomerativo por incremento mínimo da soma dos quadrados intracluster."},
        {"title": "Ester, Kriegel, Sander & Xu (1996)", "detail": "Algoritmo DBSCAN baseado em conectividade de densidade e tratamento explícito de ruído."},
        {"title": "Dempster, Laird & Rubin (1977)", "detail": "Método Expectation-Maximization (EM) aplicado a modelos de mistura finita (GMM)."},
        {"title": "Ng, Jordan & Weiss (2001) e von Luxburg (2007)", "detail": "Clusterização espectral utilizando Laplacianos normalizados de grafos de afinidade."},
        {"title": "Rousseeuw (1987); Davies & Bouldin (1979); Caliński & Harabasz (1974)", "detail": "Índices internos complementares de coesão, separação e razão de dispersão entre clusters."},
    ],
}
