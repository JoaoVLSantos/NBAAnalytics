# 01 — Auditoria Acadêmica, Científica e Arquitetural (`NBAAnalytics`)

**Disciplina:** Laboratório de Ciência de Dados (2026.2) — UFAPE (Prof. Ryan Azevedo)  
**Repositório:** `https://github.com/JoaoVLSantos/NBAAnalytics`  
**Aplicação Publicada:** `https://nba-analytics-sooty.vercel.app/`  
**Escopo:** Etapa 1/8 — Diagnóstico somente leitura (sem alterações de código-fonte, datasets, UI ou dependências).

---

## 1. Resumo Executivo

O sistema **NBAAnalytics** é uma aplicação web em **Python/Flask** bem estruturada arquiteturalmente (*Application Factory*, rotas modularizadas por domínio em `routes/`, camada analítica isolada em `src/`, cache *lazy* em `src/data_store.py`, gráficos Plotly centralizados em `src/visualization/`, componentes Jinja2 reutilizáveis em `templates/components/` e deploy ativo na Vercel).

A auditoria acadêmica e científica cruzou integralmente os enunciados de **Projeto 1 (5 páginas)** e **Projeto 2 (4 páginas)** com o código-fonte real, o dataset (`2 238` partidas, `28` colunas brutas / `29` tratadas, `30` franquias da NBA) e execuções controladas. Os principais achados são:

1. **Arquitetura geral sólida:** não há necessidade de refatoração estrutural ampla. A separação entre apresentação (`routes/`, `templates/`), visualização (`src/visualization/`) e ciência de dados (`src/methods/`, `src/clustering/`, `src/stats_metrics.py`) é limpa e compatível com Vercel Serverless.
2. **Lacuna severa no Projeto 1 — Estatística Descritiva (Páginas 3–5):** embora as medidas básicas de uma variável por time estejam implementadas em `/descritiva`, **faltam itens obrigatórios extensos das páginas 3, 4 e 5**, destacando-se:
   - Gráfico de barras comparativo entre os times com discussão de onde o Z-score entra;
   - Histograma com **curva de densidade (KDE)** sobreposta;
   - Boxplot com todas as medidas anotadas explicitamente (inclusive **Moda** e limites);
   - Quadros-resumo **variáveis × times** para **CV** e para **IQR**;
   - Análises comparativas sistemáticas entre equipes e entre variáveis (assimetria, validade do CV em `BLK`/`STL`, robustez do IQR vs. amplitude/desvio e implicações práticas de média vs. mediana);
   - Retorno completo de **todas as modas** em distribuições multimodais (ex.: `PTS` possui 3 modas: `110.0`, `115.0`, `116.0`, mas `stats_metrics.py` retorna apenas `110.0`).
3. **Problemas científicos confirmados no Projeto 1 — Pré-processamento, Missing e Outliers:**
   - `GAME_DATE` permanece como `object`/`string` (`src/data_prep.py`) em vez de tipo temporal (`datetime64`).
   - `jamshidian_jalal_test` (`src/methods/jamshidian_jalal.py`) usa KS 2-amostras sobre uma pontuação média unidimensional — uma **aproximação heurística**, não o teste original de Jamshidian & Jalal (2010) (Hawkins + Anderson-Darling $k$-amostras).
   - `littles_mcar_test` (`src/methods/little_test.py`) usa média/covariância *pairwise* em vez de estimador EM iterativo completo.
   - **Divergência crítica em `/outliers`:** a tabela resumo superior executa `ECOD`, `K-NN`, `DBSCAN` e `LOF` **em 1D** (`[col]`), enquanto os cartões comparativos e a lista de jogos executam os mesmos métodos **em 7D** (`TARGET_VARS`), gerando contagens conflitantes para `PTS` (`106` vs `112` no ECOD; `61` vs `112` no K-NN; `1` vs `7` no DBSCAN; `98` vs `112` no LOF) sem explicitar na interface a mudança de dimensionalidade.
4. **Problemas científicos confirmados no Projeto 2 — Clustering e Comparação:**
   - **Viés crítico na escolha do melhor algoritmo (`compare_algorithms`, `src/clustering/profiling.py`):** seleciona `best_algorithm` exclusivamente pelo maior `Silhouette Score` calculado *sem os pontos de ruído*. Na **Parte 3 (30 equipes)** em `/projeto2/comparacao` (`eps=1.8, min_samples=3`), o **DBSCAN** descarta **18 de 30 equipes (60% de ruído, apenas 40% de cobertura)** e é eleito `"Melhor"` (`Silhouette = 0,2957`) à frente de algoritmos que cobrem 100% da base (`Hierarchical = 0,1765`, `K-Means = 0,1714`).
   - **Divergência de padrão do DBSCAN entre páginas:** em `/projeto2/parte3` usa `min_samples=4` (produzindo **0 clusters e 30 ruídos**, `Silhouette = N/D`), enquanto `/projeto2/comparacao` força `min(3, min_samples)`.
   - **Assimetria estrutural entre Parte 1 e Parte 2/3:** `parte2_algorithms.html` e `parte3_teams.html` não exibem a seção de conclusão comparativa de `K = 2, 3, 4` em tabela, nem a tabela cruzada de **distribuição das partidas de cada equipe por cluster** nas Partes 1 e 2.
   - **Textos interpretativos parcialmente rígidos:** assumem automaticamente "alto ritmo e eficiência de arremesso" para `PTS` alto e "arquétipos táticos reais" mesmo com `Silhouette Score` baixo (~`0,16`–`0,18`), sem ponderar sobreposição entre clusters.
   - **Notação matemática bruta em `<code>`:** strings como `∑_{k=1}^{K}` e `^{-1/2}` aparecem literalmente sem renderização KaTeX/MathJax.

---

## 2. Análise dos Dois Enunciados (Hierarquia e Natureza dos Requisitos)

### 2.1. Classificação dos Requisitos

| Categoria | Descrição nos Enunciados | Exemplos Principais |
|---|---|---|
| **Requisitos Obrigatórios** | Exigências explícitas com verbos imperativos (*"Deve"*, *"Apresente"*, *"Implemente"*, *"Calcule"*, *"Justifique"*). | Sistema web navegável/interativo; todos os gráficos com título, eixos, unidades e legendas; tabelas padronizadas; Dicionário; tratamento de datas e categóricas; 4 testes de missing; 7 métodos de outliers; Boxplot completo; Assimetria, CV e IQR (com quadros-resumo e KDE); K-Means ($K=2,3,4$); 7 gráficos; Silhouette Score; 4 algoritmos da Parte 2; Comparação dos 5 algoritmos; Parte 3 com todos os times; Teoria dos 5 algoritmos; 6 perguntas norteadoras. |
| **Sugestões do Professor** | Recomendações com margem de escolha técnica. | Uso de `Flask` (outro framework aceito se justificado); escolha do critério de intensidade da assimetria (`|g1| < 0,5`, etc.) ou fórmula (`Fisher-Pearson` vs `Pearson` vs `Bowley`); método de quartis (`Tukey`, `Moore & McCabe`, `linear`); hospedagem pública ou instruções claras de execução local no `README.md`. |
| **Decisões Metodológicas Delegadas** | *"itens não especificados neste enunciado devem ser decididos pelo grupo e justificados no relatório."* | Escolha dos times do grupo na Parte 1/2 (padrão `BOS, LAL, GSW`); padronização com `StandardScaler`; estratégia de agregação por equipe na Parte 3 (média por `TEAM_ABBREVIATION`); escolha dos parâmetros de `DBSCAN` (`eps`, `min_samples`) e `Spectral` (`affinity='nearest_neighbors'`); critério de rotulagem de "cluster equilibrado". |
| **Requisitos Ambíguos** | Pontos que admitem mais de uma leitura válida. | 1) **"Altere o nome das colunas com novos nomes intuitivos"** (renomear colunas no CSV vs. mapear nomes intuitivos via dicionário na UI). 2) **"Exclua colunas que não servem para previsões"** (remover do dataset tratado globalmente vs. excluir apenas das matrizes analíticas/ML, mantendo `TEAM_ABBREVIATION` e `GAME_DATE` para filtros/séries temporais). 3) **"Agregação na Parte 3"** (média simples por equipe vs. incluir dispersão/eficiência). 4) **"7 gráficos na Parte 2 para DBSCAN"** (como adaptar "Comparação K=2,3,4" e "Centroid/Radar" para algoritmo baseado em densidade). |
| **Melhorias Complementares (Não Exigidas)** | Boas práticas extras já implementadas além do pedido. | Modo simulado MCAR/MAR interativo no `/qualidade`; auditoria de escala automática `÷ 1000`; Z-score modificado (MAD) e IQR extremo (`3,0·IQR`) extras; suíte de 25 testes automatizados; deploy serverless Vercel; preservação de posição de scroll; botão de seta de rolagem. |

---

## 3. Diagnóstico Acadêmico

### 3.1. Projeto 1
* **Coerência geral:** Dicionário de Dados (`/`), Qualidade & Missing (`/qualidade`), Outliers (`/outliers`) e Base Teórica (`/teoria`) atendem à maior parte dos requisitos estruturais, com destaque para a explicação dos mecanismos MCAR/MAR/MNAR, implementação dos 4 testes de missing e dos 7 métodos de outliers.
* **Principal déficit acadêmico:** A rota `/descritiva` cobre apenas o cálculo básico univariado de **um time e uma variável por vez**, deixando de atender às sub-análises comparativas exigidas nas **páginas 3, 4 e 5** do PDF do Projeto 1 (KDE, gráfico de barras comparando os times do grupo + Z-score, quadro-resumo de CV, quadro-resumo de IQR, comparação conjunta de assimetria/CV/IQR e exibição integral das modas multimodais).

### 3.2. Projeto 2
* **Coerência geral:** A modularização em `/projeto2`, `/projeto2/parte1`, `/projeto2/parte2`, `/projeto2/parte3`, `/projeto2/comparacao` e `/projeto2/teoria` organiza exatamente o relatório conforme o enunciado e atende à exigência do professor de possuir uma aba/link **"Projeto 2"** dedicada.
* **Principais déficits acadêmicos:**
  1. Falta de tabela/análise comparativa explícita da **distribuição das partidas de cada time entre os clusters** nas Partes 1 e 2.
  2. Falta de exibição da **tabela comparativa $K=2, 3, 4$** na Parte 2 (`Hierarchical`, `GMM`, `Spectral`) e na Parte 3.
  3. A comparação dos 5 algoritmos em `/projeto2/comparacao` precisa considerar **cobertura (%)** e **número de ruídos** junto ao *Silhouette Score* para não recomendar configurações degeneradas do DBSCAN (ex.: 40% de cobertura).

---

## 4. Diagnóstico Científico

### 4.1. Pré-processamento (`src/data_prep.py`)
* **Dataset bruto (`data/raw/stats_times_regular_final - stats_times_regular_final.csv`):** `2 238` linhas × `28` colunas, `0` linhas duplicadas, `0` valores ausentes.
* **Correção de escala porcentual (`clean_data()` linhas 119–123):** `W_PCT` (`1 788` corrigidos), `FG_PCT` (`1 983`), `FG3_PCT` (`1 913`) e `FT_PCT` (`1 768`) estavam multiplicados por `1 000`. Verificação cruzada direta contra `FGM/FGA`, `FG3M/FG3A` e `FTM/FTA` no dataset limpo revelou **`0` divergências > `0,002`** (erro máximo de `0,001` devido ao arredondamento de 3 casas). Portanto, **a correção de escala está matematicamente validada**.
* **Tipo de `GAME_DATE`:** permanece como `object`/`str` (`['2026-03-28', ...]`) em `clean_data()`, sendo convertida com `pd.to_datetime` apenas sob demanda em `build_cluster_timeline_figure`.
* **Conversão de `WL`:** no CSV bruto atual, `WL` já é `int64` com valores `[1, 0]`, mas o código em `clean_data()` não possui conversão caso chegue `"W"`/`"L"` em outro arquivo, e o `DATA_DICTIONARY` classifica `WL` como `"Categórica binária"` sem documentar sua codificação prévia.
* **Auditoria de domínio:** `clean_data()` converte `< 0` para `NaN` apenas em `TARGET_VARS + ["MIN"]` (linha 114), deixando sem validação outras contagens (`FGM`, `FGA`, `FG3A`, `FTM`, `FTA`, `OREB`, `DREB`, `TOV`, `W`, `L`) e limites `[0, 1]` inferiores (`< 0`) nas colunas `*_PCT`. Na base atual, `0` negativos foram detectados em todas as colunas numéricas, `MIN` varia entre `240.0` e `290.0` (jogos regulares e prorrogações), e há zeros legítimos em `STL` (`1`) e `BLK` (`33`).

### 4.2. Missing Values (`src/missing_analysis.py` e `src/methods/`)
* A base tratada possui **`0` valores ausentes** (`2 238 × 29 = 64 902` células, `100,00%` completa).
* Os 4 testes retornam `applicable=False, statistic=0.0, p_value=1.0` na base real (comportamento defensivo esperado quando não há missing), mas na UI (`templates/data_cleaning.html` linha 53) há o texto estático `(0,00 %)` hardcoded e não há um aviso explícito diferenciando a **ausência de missing na base real** dos **cenários didáticos simulados** (`mcar` / `mar`).
* **Fidelidade estatística dos 4 testes:**
  1. `littles_mcar_test` (`src/methods/little_test.py`): usa `data.mean()` e `data.cov()` marginais em vez de estimação iterativa EM ($\hat{\mu}_{EM}, \hat{\Sigma}_{EM}$), o que aproxima a estatística $d^2$ quando há poucos ausentes, mas diverge do algoritmo EM formal de Little (1988).
  2. `jamshidian_jalal_test` (`src/methods/jamshidian_jalal.py`): calcula um escore médio por linha e aplica `stats.ks_2samp` entre completo vs. incompleto (2 grupos), **não implementando** o teste de Hawkins para normalidade/homocedasticidade nem o teste de $k$-amostras de Anderson-Darling entre padrões distintos descritos em `JAMSHIDIAN_TEST_GUIDE`.
  3. `listing_schlittgen_test` (`src/methods/listing_schlittgen.py`): usa Welch t-test (`equal_var=False`) com correção de Bonferroni e retorna a variável mais associada. Fiel à formulação paramétrica, embora não forneça tabela completa por variável auxiliar nem alternativa de Mann-Whitney.
  4. `fairclough_logistic_test` (`src/methods/fairclough_logistic.py`): ajusta `LogisticRegression(penalty=None)` e aplica teste da Razão de Verossimilhança ($\chi^2$). Implementação estatisticamente correta.

### 4.3. Detecção de Outliers (`src/outlier_detection.py` e `routes/outliers.py`)
* **Divergência 1D vs. 7D confirmada exatamente com os números da tabela preliminar:**
  - `summarize_columns_inconsistencies_and_outliers` (`src/outlier_detection.py` linhas 108–120) chama `ECOD`, `K-NN`, `DBSCAN` e `LOF` em **1 coluna** (`[col]`). Para `PTS`: `IQR=19`, `Z-Score=5`, `ECOD=106`, `K-NN=61`, `DBSCAN=1`, `LOF=98`.
  - `routes/outliers.py` (linhas 53–57) chama os mesmos 4 métodos em **7 colunas** (`TARGET_VARS`). Resultado: `IQR=19`, `Z-Score=5`, `ECOD=112`, `K-NN=112`, `DBSCAN=7`, `LOF=112`.
  - **Causas raiz identificadas:** (a) mudança de escopo dimensional (`1D` na tabela superior vs. `7D` nos cartões e lista de jogos); (b) empates discretos em `PTS` inteiro em 1D alteram a fração estrita `scores > quantile(..., 0.95)` em ECOD/KNN/LOF; (c) no `DBSCAN`, `effective_eps` muda dinamicamente de `0.65` (1D) para `2.25` (7D).
  - Ademais, em `src/methods/ecod.py` e `src/methods/knn.py` há fallback caso `pyod` não esteja instalado (na `venv` local `pyod` não está instalado — e nem está em `requirements.txt` —, portanto executam sempre os fallbacks NumPy/SciPy/scikit-learn, enquanto em `outlier_detection.py` linha 52 `detect_outliers_pyod(..., method='iforest')` ainda tenta `from pyod.models.iforest import IForest` que falharia com `ModuleNotFoundError` se chamado!).

### 4.4. Estatística Descritiva (`src/stats_metrics.py`)
* Variância e desvio padrão amostrais (`ddof=1`), quartis por interpolação linear (type 7 do pandas), assimetria ajustada de Fisher-Pearson (`stats.skew(..., bias=False)`), e `CV% = (std / mean) * 100`.
* **Modas multimodais:** `PTS` tem `n_modes = 3` (`[110.0, 115.0, 116.0]`), mas `calculate_univariate_stats` retorna apenas `mode: 110.0` (a menor).
* **CV em médias pequenas:** `BLK` (`mean = 4,85`) resulta em **`cv_pct = 50,81%`**, e `STL` (`mean = 8,41`) resulta em **`cv_pct = 37,53%`** — exatamente o fenômeno de inflação do CV por médias próximas de zero citado na página 4 do Projeto 1, sem discussão na interface.

### 4.5. Clustering & Parte 3 (`src/clustering/`)
* **Pré-processamento:** usa exatamente as 7 `TARGET_VARS` padronizadas com `StandardScaler`.
* **Parte 1 (padrão `BOS, LAL, GSW`, `n = 223` jogos):** K-Means $K=2, 3, 4$ obtém `Silhouette = 0,1842` ($K=2$), `0,1629` ($K=3$), `0,1397` ($K=4$).
* **Parte 2 (DBSCAN na Parte 1 padrão, `eps=1.8, min_samples=4`):** produz apenas **`1` cluster e `41` ruídos**, resultando em `Silhouette = N/D` (degenerado).
* **Parte 3 (`scope='all_teams'`, `n = 30` franquias):**
  - Cada franquia possui entre `74` e `76` partidas (`74`: 16 times; `75`: 10 times; `76`: 4 times). A agregação por média simples é **defensável e coerente** com a estratégia solicitada, porém descarta variância/dispersão intra-franquia e reduz $N$ para `30`.
  - Com $N = 30$ e $d = 7$: `GMM` com `covariance_type="full"` estima ~35 parâmetros por componente (risco de subidentificação para $K=3, 4$); `SpectralClustering` usa `n_neighbors = 10` (1/3 dos dados por vértice).
  - **DBSCAN na Parte 3:** com `min_samples=4, eps=1.8` (`/projeto2/parte3`) gera `0` clusters e `30` ruídos (`100%` ruído); com `min_samples=3, eps=1.8` (`/projeto2/comparacao`) gera `3` clusters (`12` equipes, **40% de cobertura**) e `18` ruídos (**60% descartado**), com `Silhouette = 0,2957`, sendo eleito automaticamente o `"Melhor"` algoritmo pelo `compare_algorithms()`.

---

## 5. Diagnóstico Arquitetural

Mapeamento completo da arquitetura atual:
- **Entrada e Fábrica:** `app.py` (`create_app()`, filtro Jinja `num`, handler `404`).
- **Configuração e Dados:** `src/config.py`, `src/data_prep.py`, `src/data_store.py` (`@lru_cache(maxsize=1)`).
- **Analítico Projeto 1:** `src/missing_analysis.py`, `src/outlier_detection.py`, `src/stats_metrics.py`, `src/methods/*.py` (11 arquivos).
- **Analítico Projeto 2:** `src/clustering/{preprocessing,registry,algorithms,profiling,service,theory}.py`.
- **Visualização:** `src/visualization/{plotly_theme,clustering_charts}.py`.
- **Rotas:** `routes/{overview,quality,outliers,descriptive,projeto2,theory}.py`.
- **Apresentação:** `templates/*.html`, `templates/components/*.html`, `templates/projeto2/*.html`, `static/css/style.css`, `static/js/charts.js`.
- **Testes e Deploy:** `tests/` (6 arquivos, 25 testes), `vercel.json`, `requirements.txt`, `.vercelignore`.

**Avaliação arquitetural:** A arquitetura atual é modular, limpa e sem duplicações estruturais graves. As melhorias necessárias são **pontuais e cirúrgicas** dentro dos módulos existentes — **não se recomenda refatoração arquitetural global**. Pontos menores de arquitetura identificados:
1. `outlier_detection.py` (`detect_outliers_pyod`) possui ramo morto/quebrável com `IForest` (`from pyod.models.iforest`) ausente de `requirements.txt`.
2. Inconsistência de idioma: módulos e templates antigos usam termos em português europeu (`registos`, `ficheiro`, `deteção`, `homogéneos`, `ressaltos`, `desarmes`), enquanto o Projeto 2 usa português do Brasil.
3. `templates/data_cleaning.html` possui literais fixos (`2 238 registos por coluna`, `(0,00 %)`).

---

## 6. Classificação Final dos Achados Preliminares (Seção 6 do Roteiro)

### 6.1. Problemas Confirmados
1. `GAME_DATE` permanece `object`/`str` no dataframe limpo (`src/data_prep.py`).
2. Ausência de exclusão explícita documentada ou validação de domínio completa para contagens fora de `TARGET_VARS` e valores `< 0` em `*_PCT` (`src/data_prep.py`).
3. `jamshidian_jalal_test` implementa aproximação KS 2-amostras em vez de Hawkins + Anderson-Darling $k$-amostras; `littles_mcar_test` usa momentos marginais em vez de EM completo.
4. Divergência exata confirmada em `/outliers` para `PTS` (`ECOD 106 vs 112`, `KNN 61 vs 112`, `DBSCAN 1 vs 7`, `LOF 98 vs 112`) causada por mistura não explicita de execução `1D` (tabela geral) vs `7D` (indicador individual e tabela de registros).
5. `calculate_univariate_stats` retorna apenas a menor moda quando `n_modes > 1` (ex.: `PTS` tem 3 modas `[110, 115, 116]`, exibe só `110`).
6. Faltam em `/descritiva` as sub-análises das páginas 3–5 do Projeto 1: curva KDE no histograma, Boxplot com todas as medidas anotadas (inclusive Moda e limites), gráfico de barras comparativo entre equipes (+ discussão Z-score), quadros-resumo de CV e IQR, e interpretações conjuntas.
7. Na Parte 3, `compare_algorithms` seleciona `DBSCAN` (`Silhouette = 0,2957`, 12 agrupadas, 18 ruídos = 40% cobertura) como `"Melhor"` algoritmo ignorando a cobertura; e `eps=1.8, min_samples=4` gera 100% ruído na página `/projeto2/parte3`.
8. Textos interpretativos estáticos/rígidos em `src/clustering/profiling.py` associam `PTS` alto a "alto ritmo e eficiência" e declaram arquétipos táticos comprovados mesmo com `Silhouette ~ 0,16`.
9. Falta tabela de distribuição das partidas por equipe × cluster nas Partes 1 e 2 e tabela comparativa $K=2,3,4$ nas páginas da Parte 2 e Parte 3.
10. Notação matemática bruta `_{...}^{...}` em `<code>` (`src/clustering/theory.py`, `src/methods/lof.py`) sem renderização KaTeX/MathJax e mistura de PT-PT com PT-BR.

### 6.2. Problemas Descartados (Não Confirmados na Versão Atual)
1. **Inconsistência nas correções de escala (`÷ 1000`) frente a convertidos/tentados:** **Descartado** — verificação direta mostrou 100% de consistência (`max diff = 0,001` de arredondamento) entre `FG_PCT`/`FG3_PCT`/`FT_PCT` e `FGM/FGA`, `FG3M/FG3A`, `FTM/FTA`.
2. **Expressões `$...$` LaTeX brutas em templates HTML:** **Descartado** — varredura completa em `templates/` e `src/` confirmou `0` ocorrências de `$...$` bruto em HTML (usa Unicode direto como `μ = 0, σ = 1`); o que existe são subscritos/sobrescritos `_{...}^{...}` dentro de `<code>`.
3. **Excesso de informações em página única no Projeto 2:** **Descartado na versão atual** — já foi refatorado em 6 páginas modulares (`/projeto2`, `/parte1`, `/parte2` com 4 sub-abas, `/parte3`, `/comparacao`, `/teoria`), restando apenas pequenos ajustes de consistência entre elas.
4. **Falta de títulos, eixos ou legendas nos gráficos:** **Descartado** — `src/visualization/plotly_theme.py` (`apply_standard_layout`) e `clustering_charts.py` aplicam título, rótulos com unidades e legendas em todos os gráficos analisados.
5. **Ausência de `requirements.txt`, hospedagem ou instruções de execução:** **Descartado** — `requirements.txt`, `vercel.json`, `README.md` e deploy público estão ativos e funcionais.

### 6.3. Problemas Não Validados (Dependem de Teste E2E em Navegador Real)
1. Responsividade visual real em viewports mobile/tablet e renderização visual do Plotly/hover dropdown em navegadores distintos (não há testes automatizados de browser/DOM como Playwright na suíte atual).
2. Disponibilidade contínua e tempo de resposta *cold start* da URL publicada na Vercel durante a avaliação (não foi executado teste de carga remoto nesta etapa).

### 6.4. Ambiguidades Metodológicas e Decisões que Exigem Confirmação
1. **Nomes das colunas:** manter siglas oficiais da NBA (`PTS`, `REB`, `AST`, etc.) no DataFrame e nomes intuitivos no Dicionário/UI, ou renomear fisicamente o DataFrame tratado?
2. **Exclusão de colunas:** manter colunas identificadoras (`GAME_ID`, `TEAM_NAME`, `GAME_DATE`) no DataFrame para visualizações/filtros e excluí-las apenas na modelagem (ML/clustering), ou removê-las do CSV tratado?
3. **Times selecionados para as Partes 1 e 2:** confirmar se o grupo possui um conjunto fixo oficial definido em sala (atualmente pré-seleciona `BOS, LAL, GSW` com seleção livre na UI).
4. **Unidade de análise na Parte 3:** confirmar se a agregação por **média simples** das 7 métricas por franquia (`N = 30`) atende à expectativa do professor ou se ele deseja incluir métricas de dispersão/média ponderada ou também clustering global das `2 238` partidas.
