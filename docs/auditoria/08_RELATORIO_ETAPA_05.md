# Relatório Técnico — Etapa 5/8 (`COR-P2-CLU-001`)

**Projeto:** NBAAnalytics — UFAPE (Laboratório de Ciência de Dados)  
**Escopo da Etapa 5:** Correção, validação e aprimoramento algorítmico e avaliativo do clustering (Projeto 2)  
**Regra arquitetural verificada:** Todos os arquivos do repositório possuem `<= 500` linhas (maior arquivo: `src/clustering/profiling.py` com 422 linhas).

---

## 1. Síntese das Correções Implementadas

1. **Configuração Centralizada e Consistência entre Rotas (`src/clustering/config.py`):**
   - Padrão único institucionalizado (`eps = 1.8`, `min_samples = 3` para DBSCAN; `covariance_type = "full"` para GMM; `n_neighbors = 10` e `affinity = "nearest_neighbors"` para Spectral; `linkage = "ward"` e `metric = "euclidean"` para Hierárquico).
   - Eliminada a divergência oculta `min(3, min_samples)` que fazia `/projeto2/comparacao` divergir silenciosamente de `/projeto2/parte3`. Agora ambas executam os mesmos parâmetros informados pelo usuário (`requested_params` e `effective_params` expostos no resultado).

2. **Pré-processamento Auditável (`src/clustering/preprocessing.py`):**
   - Ordem canônica obrigatória das 7 métricas: `PTS, REB, AST, STL, BLK, PF, FG3M`.
   - Contabilização explícita de retenção/exclusão (`n_initial`, `n_valid`, `n_excluded`, `exclusion_reasons`), detecção de colunas constantes (`constant_features`), preservação de `GAME_ID` e `TEAM_ID`, ordenação cronológica (`GAME_DATE`) e agregação prévia em unidades originais na Parte 3 (`all_teams`) antes do `StandardScaler` (`ddof = 0`, documentada frente ao `ddof = 1` do Projeto 1).

3. **Avaliação Matemática e Cobertura (`src/clustering/metrics.py` e `src/clustering/algorithms.py`):**
   - Guarda exata para métricas internas: `Silhouette Score`, `Davies-Bouldin` e `Calinski-Harabasz` retornam `None` sempre que $K_{\text{válido}} < 2$ ou $K_{\text{válido}} \ge n_{\text{eval}}$ (nunca mascarados como `0.0`).
   - Universo explícito de avaliação (`eval_universe`: `all` vs. `clustered_only` vs. `unavailable`), cobertura (`coverage_pct`), contagem de `core` e `border` points no DBSCAN, captura de `warnings` do scikit-learn/scipy (sem supressão silenciosa) e cálculo exato de parâmetros livres $p$ no GMM ($p_{\text{full}} = 107$, $p_{\text{tied}} = 51$, $p_{\text{diag}} = 44$, $p_{\text{spherical}} = 26$ para $K=3, d=7$), com alerta explícito de sobreparametrização em $N=30$.

4. **Comparação Multidimensional e Perfis Objetivos (`src/clustering/comparison.py` e `src/clustering/profiling.py`):**
   - `compare_algorithms` deixou de premiar DBSCAN parcial por maior Silhouette isolado; diferencia partições com cobertura global (`100%`) de soluções parciais (`clustered_only`) e calcula comparação secundária no subconjunto comum não-ruído.
   - `compute_feature_leaders` e `compute_origin_proximity_summary` ($B_k = \sqrt{\sum_{j=1}^7 c_{kj}^2}$) permitem múltiplas lideranças por cluster, tratam empates e excluem ruído `-1` dos rankings.
   - `compute_team_cluster_matrix` gera matriz Equipe × Cluster com contagens exatas e proporções `%`.

5. **Visualizações e Interface (`src/visualization/clustering_charts.py`, `clustering_comparison_charts.py`, templates Projeto 2):**
   - Scatter com opção de projeção visual PCA 2D (% de variância sem reajustar clusters no PCA); Radar em escala linear deslocada a partir do menor Z-score preservando `0σ`; Histograma com `xbins` idênticos; Timeline estritamente cronológica em `GAME_DATE`; gráficos de cobertura, grade DBSCAN `(ε × minPts)`, BIC/AIC do GMM, tabela $K=2,3,4$ também nas Partes 2 e 3, e distribuição empilhada Equipe × Cluster.

---

## 2. Resultados Empíricos Verificados no Dataset NBA

### 2.1 Comparação dos 5 Algoritmos (`K = 3`, `ε = 1.8`, `minPts = 3`)

| Recorte | Algoritmo | Clusters | Agrupados | Cobertura | Silhouette | Universo | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|---|---|---|---|
| **Partidas (`BOS, LAL, GSW`, N=223)** | **K-Means (Melhor Global)** | 3 | 223/223 | 100,0% | **0,1629** | `all` | 1,7650 | 48,90 |
| Partidas (`BOS, LAL, GSW`, N=223) | Hierárquico (Ward) | 3 | 223/223 | 100,0% | 0,1356 | `all` | 1,9190 | 39,27 |
| Partidas (`BOS, LAL, GSW`, N=223) | DBSCAN (`ε=1.8, min=3`) | 2 | 188/223 | 84,3% | 0,2636 | `clustered_only` | 0,8444 | 8,07 |
| Partidas (`BOS, LAL, GSW`, N=223) | GMM (`full`) | 3 | 223/223 | 100,0% | 0,0824 | `all` | 2,6129 | 26,93 |
| Partidas (`BOS, LAL, GSW`, N=223) | Spectral (`k-NN=10`) | 3 | 223/223 | 100,0% | 0,1549 | `all` | 1,8611 | 45,57 |
| **Equipes (30 times, N=30)** | **Hierárquico (Melhor Global)** | 3 | 30/30 | 100,0% | **0,1765** | `all` | 1,5900 | 6,83 |
| Equipes (30 times, N=30) | K-Means | 3 | 30/30 | 100,0% | 0,1714 | `all` | 1,5407 | 7,70 |
| Equipes (30 times, N=30) | DBSCAN (`ε=1.8, min=3`) | 3 | 12/30 | **40,0%** | 0,2957 | `clustered_only` | 0,9632 | 7,04 |
| Equipes (30 times, N=30) | GMM (`full`, $p=107 \ge 30$) | 3 | 30/30 | 100,0% | 0,1680 | `all` | 1,5575 | 6,99 |
| Equipes (30 times, N=30) | Spectral (`k-NN=10`) | 3 | 30/30 | 100,0% | 0,1688 | `all` | 1,5575 | 7,61 |

Com `ε = 1.8` e `minPts = 4` na Parte 3 e na Comparação (`N=30`), ambos os fluxos agora concordam integralmente: **0 clusters, 0/30 agrupados (0,0%), 30 ruídos e Silhouette = N/D**.

### 2.2 Avaliação $K = 2, 3, 4$ na Parte 3 (`N = 30` Equipes) e Covariâncias do GMM

* **K-Means (`N=30`):** $K=2 \to \text{Sil}=0{,}1740, J=165{,}54$; $K=3 \to \text{Sil}=0{,}1714, J=133{,}70$; $K=4 \to \text{Sil}=0{,}1636, J=116{,}16$.
* **Hierárquico (`N=30`):** $K=2 \to 0{,}1614$; $K=3 \to \mathbf{0{,}1765}$; $K=4 \to 0{,}1590$.
* **GMM Covariâncias (`N=30, K=3`):** `full` ($p=107, p/N=3{,}57$, sobreajuste, BIC=666,22); `tied` ($p=51$, BIC=683,53); `diag` ($p=44$, BIC=684,00); `spherical` ($p=26, p/N=0{,}87 < 1$, menor BIC=**643,86**).

### 2.3 Líderes Independentes, $B_k$ e Matriz Equipe × Cluster (`BOS, LAL, GSW`, K-Means `K=3`)

* **Líderes (`cluster · média`):** `PTS`: Cluster 1 (128,55); `AST`: Cluster 1 (31,86); `STL`: Cluster 1 (9,71); `PF`: Cluster 1 (19,75); `FG3M`: Cluster 1 (17,83); `REB`: Cluster 2 (49,23); `BLK`: Cluster 2 (6,42).
* **Proximidade $B_k$:** Cluster 3 = **1,3011** (mais próximo à origem $\mathbf{0}$), Cluster 2 = 1,3785, Cluster 1 = 1,7481.
* **Composição Equipe × Cluster:** `BOS` (11 / 40 / 23 = 74), `GSW` (34 / 15 / 26 = 75), `LAL` (20 / 14 / 40 = 74).

---

## 3. Verificação por Testes Automatizados

* Base anterior (Etapa 4): 33 testes aprovados.
* Nova suíte (`tests/test_unit_clustering_advanced.py` + expansão em `tests/test_integration_routes.py`): **38 testes executados e aprovados (0 falhas, 0 erros)**.
* Próxima etapa prevista: **Etapa 6/8 — Interpretação Científica e Análise Comparativa (`COR-P2-INT-001`)**.
