# 03 — Plano de Correções e Execução (Etapas 2 a 8)

Este documento detalha o plano cirúrgico de correções derivado da Auditoria Acadêmica (Etapa 1), respeitando a divisão em 8 etapas e preservando integralmente a arquitetura modular atual.

---

## Etapa 2 — Pré-processamento, Qualidade dos Dados e Missing Values

### COR-P1-PRE-001 — Tratamento formal de `GAME_DATE` e auditoria completa de domínio/zeros
* **Prioridade:** P1 (Alto)
* **Requisito relacionado:** `P1-DADOS-004`, `P1-DADOS-006`, `P1-DADOS-007`, `P1-DADOS-008`
* **Problema:** `GAME_DATE` permanece como `object`/`string` em `clean_data()`; auditoria de negativos só cobre `TARGET_VARS + ['MIN']`; ausência de relatório explícito de zeros legítimos (`STL=1, BLK=33`), `<0` em percentuais, e separação entre identificadores (`TEAM_ID, GAME_ID, GAME_DATE, TEAM_NAME, MATCHUP`) e atributos preditivos.
* **Evidência:** `src/data_prep.py:L87-L125` (`GAME_DATE` dtype=`object` na saída tratada).
* **Causa provável:** Pipeline inicial focado apenas em `TARGET_VARS`, `MIN` e `>1` nas 4 colunas `*_PCT`.
* **Arquivos envolvidos:** `src/data_prep.py`, `routes/quality.py`, `routes/overview.py`, `templates/index.html`, `templates/data_cleaning.html`.
* **Solução proposta:**
  1. Converter `GAME_DATE` com `pd.to_datetime(..., errors="coerce")` em `clean_data()` mantendo formatação limpa para exibição e ordenação temporal real;
  2. Adicionar conversão defensiva para `WL` caso venha como `'W'/'L'` (`map({'W':1, 'L':0})` mantendo `1/0` existentes);
  3. Validar domínio (`< 0` -> `NaN`) em todas as colunas de contagem e `[0, 1]` em `*_PCT`;
  4. Criar função `audit_special_values(raw_df, clean_df)` retornando zeros, negativos, duplicados, fora de domínio, intervalo de datas e papel analítico de cada coluna (Identificador vs. Temporal vs. Categórica vs. Analítica/Preditiva), exibindo no Dicionário e em `/qualidade`;
  5. Remover textos hardcoded (`2 238`, `(0,00 %)`) de `templates/data_cleaning.html:L49, L53`.
* **Dependências:** Nenhuma.
* **Riscos de regressão:** Alteração de tipo de `GAME_DATE` afetar serialização em `index.html` ou `clustering_charts.py`. Mitigação: converter explicitamente para string ISO (`YYYY-MM-DD`) apenas na camada de exibição tabular.
* **Testes necessários:** Testes unitários validando `datetime64` em `GAME_DATE`, conversão `'W'/'L'`, detecção de negativos/fora de domínio e `audit_special_values`.
* **Critérios de aceitação:** `clean_df["GAME_DATE"]` é temporal; `/qualidade` mostra tabela completa de valores especiais sem literais hardcoded; `/` exibe papel do atributo e `dtype` no Dicionário.

### COR-P1-MIS-001 — Rigor estatístico nos 4 testes de missing e distinção Real vs. Simulação
* **Prioridade:** P0 (Crítico) / P2 (Médio)
* **Requisito relacionado:** `P1-MISSING-003`, `P1-MISSING-004`, `P1-MISSING-005`
* **Problema:** `jamshidian_jalal_test` usa aproximação KS 2-amostras sobre escore médio em vez do procedimento de Jamshidian & Jalal (2010) (Hawkins + Anderson-Darling $k$-amostras); `littles_mcar_test` usa momentos marginais em vez de EM iterativo; UI não deixa um alerta suficientemente evidente separando resultado da **base real** (0 ausentes) dos resultados de **simulação didática**.
* **Evidência:** `src/methods/jamshidian_jalal.py:L53-L57`, `src/methods/little_test.py:L44-L45`.
* **Causa provável:** Simplificação inicial para prototipagem rápida sem dependências extras.
* **Arquivos envolvidos:** `src/methods/little_test.py`, `src/methods/jamshidian_jalal.py`, `src/methods/listing_schlittgen.py`, `templates/data_cleaning.html`.
* **Solução proposta:**
  1. Implementar estimador EM multivariado iterativo (NumPy puro, 30–50 iterações até convergência) em `littles_mcar_test`;
  2. Em `jamshidian_jalal_test`, implementar teste entre padrões reais de missing (com imputação condicional e teste de normalidade/Hawkins sobre desvios padronizados + `scipy.stats.anderson_ksamp` entre os padrões válidos com $n_g \ge 5$, preservando fallback seguro para 2 grupos quando só houver 1 padrão incompleto);
  3. Em `listing_schlittgen_test`, retornar também tabela detalhada por variável auxiliar (estatística $t$, p-valor e Mann-Whitney $U$);
  4. Destacar visualmente em `data_cleaning.html` um banner claro indicando quando está no modo **Base Real (0 ausentes)** vs **Simulação Didática (MCAR/MAR)**.
* **Dependências:** `COR-P1-PRE-001`.
* **Riscos de regressão:** Instabilidade numérica em matrizes singulares no EM ou `anderson_ksamp` com grupos pequenos. Mitigação: regularização `np.linalg.pinv` e guarda `min_group_size`.
* **Testes necessários:** Testes unitários com dados sintéticos MCAR e MAR controlados validando convergência do EM e p-valores < 0.05 no MAR e >= 0.05 no MCAR.
* **Critérios de aceitação:** Os 4 testes executam conforme suas formulações originais documentadas; banner Real vs Simulado visível em `/qualidade`.

---

## Etapa 3 — Detecção de Outliers

### COR-P1-OUT-001 — Resolução da divergência 1D vs. 7D e distinção Outlier vs. Anomalia vs. Inconsistência
* **Prioridade:** P0 (Crítico)
* **Requisito relacionado:** `P1-OUTLIERS-001`, `P1-OUTLIERS-005`, `P1-OUTLIERS-006`, `P1-OUTLIERS-007`, `P1-OUTLIERS-008`
* **Problema:** Tabela geral por coluna executa `ECOD`, `K-NN`, `DBSCAN` e `LOF` em `1D` (`PTS`: 106, 61, 1, 98), enquanto os cartões comparativos e a lista inferior em `/outliers` executam os mesmos métodos em `7D` (`112, 112, 7, 112`) ignorando a variável escolhida no filtro. Além disso, `detect_outliers_pyod(..., method='iforest')` importa `pyod` que não está instalado.
* **Evidência:** `src/outlier_detection.py:L52, L110-L120`, `routes/outliers.py:L53-L57`, confirmado via execução (`106 vs 112`, `61 vs 112`, `1 vs 7`, `98 vs 112`).
* **Causa provável:** Mistura de escopo univariado (tabela por coluna) com escopo multivariado (`TARGET_VARS`) sob rótulos idênticos na página `/outliers`.
* **Arquivos envolvidos:** `src/outlier_detection.py`, `routes/outliers.py`, `templates/outliers.html`.
* **Solução proposta:**
  1. Separar explicitamente os métodos em **Univariados sobre a variável selecionada** (`IQR 1.5`, `IQR 3.0`, `Z-Score`, `Z-Modificado`, `Grubbs`, `ECOD 1D`) e **Multivariados sobre as 7 métricas (`TARGET_VARS`)** (`ECOD 7D`, `K-NN 7D`, `DBSCAN 7D`, `LOF 7D`), ou permitir alternar o escopo (`Univariado na variável` vs `Multivariado 7D`), deixando os cartões e a tabela geral 100% coerentes quando em modo univariado;
  2. Adicionar nota/explicação clara diferenciando **Inconsistência de domínio/escala** (erro no dado bruto), **Outlier univariado** (extremo em 1 variável) e **Anomalia multivariada** (combinação atípica nas 7 dimensões);
  3. Substituir `from pyod.models.iforest import IForest` por `sklearn.ensemble.IsolationForest` em `detect_outliers_pyod` para eliminar dependência quebrada de `pyod`.
* **Dependências:** Etapa 2.
* **Riscos de regressão:** Mudança nas contagens exibidas nos cartões de `/outliers`. Mitigação: atualizar asserções e testar explicitamente a consistência entre tabela geral e cartões em `test_unit_outlier_detection.py`.
* **Testes necessários:** Teste cruzado garantindo que, para o mesmo recorte e dimensionalidade (`ALL` + `1D`), a contagem da tabela geral == contagem do cartão individual.
* **Critérios de aceitação:** Zero divergências inexplicadas entre tabela geral e indicador individual; distinção explícita entre inconsistência, outlier 1D e anomalia 7D; ausência de imports mortos de `pyod`.

---

## Etapa 4 — Estatística Descritiva, Assimetria, CV e IQR

### COR-P1-DESC-001 — Completude das páginas 3, 4 e 5 do Projeto 1 em `/descritiva`
* **Prioridade:** P1 (Alto)
* **Requisito relacionado:** `P1-DESCRITIVA-001` a `005`, `P1-ASSIMETRIA-001` a `004`, `P1-CV-001` a `002`, `P1-IQR-001` a `003`
* **Problema:** `/descritiva` apresenta apenas estatísticas básicas de 1 time/1 variável por vez e histograma+boxplot simples. Faltam:
  1. Exibição de **todas as modas** em distribuições multimodais (ex.: `PTS`: `[110, 115, 116]`);
  2. **Boxplot completo** anotando explicitamente Q1, Q3, Média, Mediana, Moda, Limite Inferior, Limite Superior e Outliers Sup./Inf. + lista de quantos e quais são os outliers;
  3. **Histograma com curva KDE** sobreposta (`scipy.stats.gaussian_kde`);
  4. **Gráfico de barras comparativo entre os times** (+ discussão de onde o Z-score entra);
  5. **Quadros-resumo (variáveis × times)** para **CV** e para **IQR**;
  6. Análise comparativa e justificativa metodológica de **Assimetria** (Fisher-Pearson ajustado, Bulmer 1979, confronto visual KDE vs coeficiente, média vs mediana, transformações), **CV** (fórmula, $n-1$, validade em `BLK`/`STL`, confronto com `IQR/Md`), e **IQR** (método linear type 7, interpretação "50% centrais", robustez frente a Amplitude e Desvio Padrão, reconciliação com cercas $Q_1 \pm k \cdot IQR$).
* **Evidência:** `src/stats_metrics.py:L89-L90`, `src/visualization/plotly_theme.py:L78-L110`, `routes/descriptive.py`, `templates/descriptive.html`.
* **Causa provável:** Primeira versão construída como MVP mínimo antes da ampliação detalhada das páginas 3–5 do PDF do Projeto 1.
* **Arquivos envolvidos:** `src/stats_metrics.py`, `src/visualization/plotly_theme.py`, `routes/descriptive.py`, `templates/descriptive.html`.
* **Solução proposta:**
  1. Em `stats_metrics.py`, retornar `"modes": [round(float(m), 2) for m in modes]`, além de `lower_fence`, `upper_fence`, `n_outliers_low`, `n_outliers_high`, `outliers_low`, `outliers_high`, e `iqr_median_ratio` (CV robusto $= IQR / Md \times 100$);
  2. Em `src/visualization/plotly_theme.py`, adicionar curva **KDE** ao histograma, construir Boxplot completo com todos os marcos solicitados (inclusive Moda) e criar `build_team_comparison_bar_figure(...)` (com opção normalizada em Z-score vs escala original);
  3. Em `routes/descriptive.py`, aceitar seleção de grupo de times comparados (padrão `BOS, LAL, GSW` ou escolha do usuário) mantendo o filtro individual, e calcular os quadros-resumo `7 variáveis × times` para CV, IQR e Assimetria;
  4. Em `templates/descriptive.html`, organizar em blocos claros/expansíveis (mantendo boa UX): (a) Análise da variável/time + Histograma KDE + Boxplot completo + Outliers; (b) Comparativo entre times (Barras + Z-Score); (c) Painéis dedicados de **Assimetria**, **CV** (com alerta de validade para `BLK`/`STL`) e **IQR** (com quadros-resumo e análise conjunta dinâmica).
* **Dependências:** Etapa 2.
* **Riscos de regressão:** Sobrecarga visual em `/descritiva` se tudo for exibido sem hierarquia. Mitigação: usar cards estruturados ou sub-abas limpas (Visão Univariada | Comparativo & Z-Score | Assimetria | CV | IQR).
* **Testes necessários:** Testes unitários para múltiplas modas, cercas/outliers em `calculate_univariate_stats`, matrizes de CV/IQR e rotas `/descritiva`.
* **Critérios de aceitação:** 100% dos subitens das páginas 3–5 do Projeto 1 presentes, consistentes e dinamicamente calculados.

---

## Etapa 5 — Correções dos Algoritmos de Clustering

### COR-P2-CLU-001 — Cobertura vs. Silhouette no DBSCAN, consistência Parte 2/3 e parâmetros
* **Prioridade:** P0 (Crítico)
* **Requisito relacionado:** `P2-DBSCAN-001`, `P2-COMPARACAO-001`, `P2-PART2-001`, `P2-EQUIPES-001`, `P2-KMEANS-007`, `P2-KMEANS-009`
* **Problema:**
  1. `compare_algorithms` escolhe o `"Melhor"` algoritmo exclusivamente por `max(silhouette)`, elegendo DBSCAN (`0,2957`) na Parte 3 apesar de descartar 60% das equipes (`18/30` ruído)!
  2. Inconsistência de `min_samples` entre `/projeto2/parte3` (`4` -> `0` clusters, `30` ruídos) e `/projeto2/comparacao` (`min(3, min_samples)` -> `3` clusters).
  3. Na Parte 2 com times padrão (`BOS, LAL, GSW`), DBSCAN (`eps=1.8, min_samples=4`) gera apenas 1 cluster (`Silhouette = N/D`).
  4. `GMM(covariance_type='full')` em `N=30` (Parte 3) é superparametrizado; `SpectralClustering` usa `n_neighbors=10` em `N=30`.
  5. Faltam tabela de conclusão $K=2,3,4$ na Parte 2 e Parte 3, tabela Equipe×Cluster nas Partes 1 e 2 e liderança explícita por variável (`PTS, AST, REB, FG3M, PF`).
* **Evidência:** `src/clustering/profiling.py:L168-L216`, `src/clustering/algorithms.py:L90-L133`, `routes/projeto2.py:L99, L145, L188`.
* **Causa provável:** Comparador simplista ignorando `coverage_pct`; ausência de adaptação automática de parâmetros por escopo (`N=30` vs `N>150`).
* **Arquivos envolvidos:** `src/clustering/algorithms.py`, `src/clustering/profiling.py`, `src/clustering/service.py`, `routes/projeto2.py`, `templates/components/_clustering_profiles.html`, `templates/projeto2/{parte1_kmeans,parte2_algorithms,parte3_teams,comparacao}.html`.
* **Solução proposta:**
  1. Calcular `coverage_pct = round((n_total - n_noise) / n_total * 100, 1)` e `n_clustered` em `ClusteringResult` e `compare_algorithms`;
  2. Na comparação de algoritmos, exibir `Cobertura (%)` e `Equipes/Jogos Agrupados`, e **restringir a seleção automática de "Melhor Partição Global"** a algoritmos com cobertura aceitável (ex.: $\ge 75\%$) ou usar escore composto/ressalva explícita quando DBSCAN tiver cobertura parcial;
  3. Unificar defaults adaptativos por escopo (ex.: `selected_teams` -> `eps=1.5, min_samples=4`; `all_teams` ($N=30$) -> `eps=1.5` ou `1.4`, `min_samples=3` e `Spectral` com `n_neighbors=5`, `GMM` com `covariance_type="diag"` ou `"tied"` opcional/documentado para $N=30$);
  4. Incluir tabela Equipe×Cluster nas Partes 1 e 2, resumo dos líderes explícitos das 5 métricas solicitadas e tabela de conclusão $K=2,3,4$ na Parte 2 e Parte 3.
* **Dependências:** Nenhuma.
* **Riscos de regressão:** Mudança no `best_algorithm` retornado em testes existentes. Mitigação: atualizar `test_unit_clustering.py` testando explicitamente cobertura e restrição de ranking.
* **Testes necessários:** Testes unitários cobrindo cobertura, DBSCAN com 0/1 cluster, `all_teams` sem degeneração total e tabela Equipe×Cluster.
* **Critérios de aceitação:** DBSCAN nunca é coroado como melhor modelo global descartando maioria dos dados; Parte 2 e Parte 3 possuem conclusão $K=2,3,4$ e cobertura visível.

---

## Etapa 6 — Interpretação Científica e Análise Comparativa

### COR-P2-INT-001 — Refinamento científico das interpretações dinâmicas
* **Prioridade:** P0 (Crítico)
* **Requisito relacionado:** `P2-INTERP-001`, `GERAL-001` (item b — análise crítica)
* **Problema:** Textos em `src/clustering/profiling.py` afirmam que pontuação alta implica "alto ritmo e eficiência de arremesso", que `PF` indica intensidade defensiva, e concluem que os clusters "refletem arquétipos táticos reais" mesmo quando `Silhouette Score` é baixo (~`0,16`).
* **Evidência:** `src/clustering/profiling.py:L259-L260, L286, L314-L316`.
* **Causa provável:** Templates de texto fixos inseridos nas respostas das 6 perguntas.
* **Arquivos envolvidos:** `src/clustering/profiling.py`, `src/stats_metrics.py`, `routes/descriptive.py`.
* **Solução proposta:**
  1. Condicionar as interpretações às métricas efetivamente observadas (ex.: citar `FG_PCT` ou `FGA` reais se disponíveis, ou limitar a afirmar *maior volume de pontuação* sem inferir ritmo/eficiência sem dados de posse);
  2. Calibrar a resposta da Pergunta 6 pelo valor real de `Silhouette Score`: `< 0,25` (sobreposição considerável / estrutura fraca, exigindo cautela), `0,25–0,50` (estrutura moderada), `> 0,50` (separação forte);
  3. Gerar análise crítica contextualizada também para `compare_algorithms` explicando os trade-offs (K-Means esférico vs GMM elíptico vs Hierárquico em árvore vs DBSCAN por densidade/ruído vs Spectral não-linear).
* **Dependências:** Etapas 4 e 5.
* **Riscos de regressão:** Baixo (mudança apenas em textos interpretativos).
* **Testes necessários:** Testes garantindo que respostas variam qualitativamente conforme faixas de Silhouette (`<0.25` vs `>=0.50`) e correlação `r(PTS, AST)`.
* **Critérios de aceitação:** Nenhuma interpretação faz inferência causal inválida (pontuação != eficiência, faltas != qualidade defensiva, regularidade != alto desempenho, Silhouette baixo != separação forte).

---

## Etapa 7 — Interface, Visualizações e Renderização Matemática

### COR-UI-001 — KaTeX, padronização PT-BR, padronização de tabelas e gráficos
* **Prioridade:** P2 (Médio) / P3 (Baixo)
* **Requisito relacionado:** `GERAL-003`, `GERAL-004`, `GERAL-006`, `P2-TEORIA-001`, `P2-TEORIA-002`
* **Problema:** Fórmulas com `_{...}^{...}` exibidas em `<code>` sem renderização KaTeX; mistura de português europeu (`registos`, `ficheiro`, `deteção`, `homogéneos`, `equipas`, `ressaltos`, `desarmes`) com PT-BR; floats sem filtro `num` na tabela de registros de `outliers.html`.
* **Evidência:** `src/clustering/theory.py`, `src/methods/lof.py`, `templates/outliers.html:L229`, varredura PT-EU realizada na Etapa 1.
* **Causa provável:** Código inicial escrito em PT-PT e atualizado posteriormente em PT-BR; ausência de biblioteca KaTeX em `base.html`.
* **Arquivos envolvidos:** `templates/base.html`, `templates/*.html`, `templates/projeto2/*.html`, `src/**/*.py`, `src/visualization/*.py`.
* **Solução proposta:**
  1. Incluir KaTeX (CSS + JS auto-render via CDN leve em `base.html`) e padronizar fórmulas em `/teoria` e `/projeto2/teoria` para renderização matemática elegante;
  2. Padronizar 100% da interface e textos analíticos para **Português do Brasil**;
  3. Garantir filtro `num` consistente nas células numéricas de `outliers.html` e unidades explícitas nos cabeçalhos de todas as tabelas.
* **Dependências:** Etapas 2 a 6.
* **Riscos de regressão:** Quebra de formatação se delimitadores `$` conflitarem com strings comuns. Mitigação: usar delimitadores `\(...\)` e `\[...\]` no auto-render do KaTeX!
* **Testes necessários:** Testes de integração validando renderização HTML sem erros em todas as rotas.
* **Critérios de aceitação:** Fórmulas matemáticas renderizadas via KaTeX, terminologia 100% PT-BR, todas as tabelas com casas decimais e unidades padronizadas.

---

## Etapa 8 — Testes, Documentação e Auditoria Final

### COR-QA-001 — Ampliação da suíte de testes, atualização do `README.md` e verificação Vercel
* **Prioridade:** P1 (Alto) / P2 (Médio)
* **Requisito relacionado:** `GERAL-005` e todos os requisitos anteriores.
* **Problema:** Faltam testes para consistência 1D vs 7D em outliers, fórmulas/limites de KDE, CV robusto, múltiplas modas, cobertura do DBSCAN na Parte 3, verificação de títulos/eixos/unidades em *todos* os gráficos do Projeto 1 e 2, e consistência da resposta textual.
* **Evidência:** `docs/auditoria/04_BASELINE_TESTES.md`.
* **Arquivos envolvidos:** `tests/*.py`, `README.md`, `requirements.txt`, `vercel.json`.
* **Solução proposta:**
  1. Expandir `tests/` cobrindo todas as correções das Etapas 2–7;
  2. Atualizar `README.md` com instruções exatas, novas funcionalidades, comando único e decisões metodológicas;
  3. Validar que `requirements.txt` respeita o limite serverless da Vercel e executar bateria final completa (`unittest` + validação HTTP de todas as rotas).
* **Dependências:** Etapas 2 a 7.
* **Critérios de aceitação:** 100% dos testes passando sem erros nem avisos críticos; documentação alinhada ao código final; relatório de auditoria final encerrando o ciclo.
