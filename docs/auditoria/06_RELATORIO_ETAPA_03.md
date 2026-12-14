# 06 — Relatório de Execução da Etapa 3 (`COR-P1-OUT-001`)

Data da conclusão: 2026-12-01  
Escopo executado: Exclusivamente **Etapa 3/8** — Detecção de outliers e anomalias (`COR-P1-OUT-001`), mantendo intactas as correções das Etapas 1–2, o dataset bruto, os algoritmos de clustering do Projeto 2 e a análise descritiva da Etapa 4. Todos os arquivos do repositório permanecem abaixo de 500 linhas.

---

## 1. Resumo Executivo

* **Problemas identificados na auditoria prévia e inspeção da Etapa 3:**
  1. Divergência dimensional não sinalizada em `/outliers`: a tabela geral por coluna rodava `ECOD`, `K-NN`, `DBSCAN` e `LOF` em `1D` (`PTS`: `106, 61, 1, 98`), enquanto os cartões e a lista de registros executavam os mesmos métodos em `7D` (`112, 112, 7, 112`) ignorando a variável escolhida no filtro.
  2. Referências mortas a `pyod` (`from pyod.models.ecod import ECOD`, `KNN` e caminho não utilizado `from pyod.models.iforest import IForest`) ausente do ambiente/`requirements.txt`.
  3. Mistura terminológica no Teste de Grubbs (apresentando remoção sequencial iterativa como sinônimo do Generalized ESD formal de Rosner), ajustes silenciosos de `n_neighbors` quando $k \ge n$, inclusão potencial de auto-índice em `K-NN` com duplicatas exatas, avisos de dados discretos suprimidos em `LOF` e falta de diagnóstico explícito para `IQR = 0`, `MAD = 0`, `std = 0` e empates na fronteira de `contamination`.
  4. Falta de distinção visual explícita entre **Inconsistência**, **Outlier 1D**, **Anomalia 7D** e **Ruído DBSCAN**, além de ausência de matriz de concordância (Jaccard) e projeção visual dedicada para 7D.
* **Problemas corrigidos:**
  * Separação explícita de **Escopo 1 (Univariado 1D)** e **Escopo 2 (Multivariado 7D)** com camada analítica centralizada em [outlier_service.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/outlier_service.py) e cache completo em [data_store.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/data_store.py).
  * Revisão científica e estrutura canônica (`applicable`, `status`, `requested_params`, `effective_params`, `scores`, `threshold`, `warnings`, `interpretation`) em todos os 7 módulos de `src/methods/`.
  * Remoção controlada de todas as importações mortas de `pyod`.
* **Situação final:** Todos os requisitos `P1-OUTLIERS-001` a `P1-OUTLIERS-008` atualizados para **Atendido (Etapa 3)** em [02_MATRIZ_REQUISITOS.md](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/docs/auditoria/02_MATRIZ_REQUISITOS.md); **31/31 testes aprovados**.

---

## 2. Análise Univariada e Multivariada

* **Causa das divergências:** `routes/outliers.py` misturava escopo 1D (`iqr`, `iqr_ext`, `zscore`, `mod_zscore`, `grubbs`) e 7D (`ecod`, `knn`, `dbscan`, `lof`) nos mesmos cartões, enquanto `summarize_columns_inconsistencies_and_outliers()` executava todos os 9 métodos em 1D. Em 1D discreto (`PTS`), empates na fronteira de quantil (`> Q_95`) e `k`-distâncias nulas fazem `ECOD=106`, `KNN=61`, `LOF=98` diferirem dos `112` observados em 7D contínuo/padronizado (`~5%` de `2 238`), além de o DBSCAN usar `eps=0,65` em 1D (`1` ruído) e `0,85·√7 = 2,25` em 7D (`7` ruídos).
* **Arquitetura adotada:**
  * [outlier_service.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/outlier_service.py) centraliza `run_outlier_detector()`, `run_scope_analysis()` e `compute_concordance()`, executando cada algoritmo uma única vez por configuração.
  * **Escopo Univariado (1D):** opera estritamente sobre a coluna selecionada (22 variáveis quantitativas) com todos os 9 métodos.
  * **Escopo Multivariado (7D):** opera exclusivamente sobre `TARGET_VARS = [PTS, REB, AST, STL, BLK, PF, FG3M]` com `ECOD`, `K-NN`, `DBSCAN` e `LOF` (métodos puramente 1D retornam `applicable=False, status="not_applicable"` caso solicitados em 7D).
  * **Projeção visual independente ([outlier_charts.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/visualization/outlier_charts.py)):** suporta PCA 2D com variância explicada e dispersão `X × Y` exclusivamente gráficas (a mudança de eixos visuais não recalcula a detecção 7D).
* **Evidência de consistência:** `test_consistency_summary_vs_cards_jaccard_and_permutation_invariance` verifica igualdade exata entre a tabela geral 1D e `run_scope_analysis(scope="univariate", team="ALL")` em todas as 7 variáveis e todos os 9 métodos, bem como invariância à permutação de linhas por `(GAME_ID, TEAM_ID)`.

---

## 3. Validação Científica dos Métodos

| Método | Implementação utilizada | Validação realizada | Limitações documentadas | Situação final |
|---|---|---|---|---|
| **IQR / Boxplot** ([iqr_boxplot.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/iqr_boxplot.py)) | `quantile(..., linear / type 7)`, cercas estritas $k=1,5$ e $3,0$, separação de bigodes observados | Fórmula exata, pontos sobre `LI/LS` preservados, `IQR = 0`, série vazia | Em `IQR = 0`, `LI = LS = Q₁`, sinalizando todo valor distinto da mediana | Atendido |
| **Z-Score Clássico** ([zscore.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/zscore.py)) | `ddof = 1`, `\|z\| > 3,0` | Casos conhecidos, série constante (`s = 0` → `not_applicable`) | Sensível a extremos e assimetria; regra 99,73% depende de normalidade | Atendido |
| **Z-Score Modificado** ([zscore.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/zscore.py)) | `MAD = med(\|x − Md\|)`, fator `0,6745`, `\|M\| > 3,5` | Casos conhecidos, `MAD = 0` bloqueado sem divisão por zero | Retorna `not_applicable` se >50% dos dados empatam na mediana (`MAD = 0`) | Atendido |
| **Grubbs** ([grubbs.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/grubbs.py)) | Grubbs clássico (passo 1: $G, G_{\text{crít}}, p$) + remoção sequencial iterativa | Série válida, constante, `n < 3`, distinção frente ao Generalized ESD | Assume normalidade aproximada; iteração sequencial não controla FWER como Rosner (1983) | Atendido |
| **ECOD** ([ecod.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/ecod.py)) | Vetorial NumPy/SciPy (`rankdata(max)/(n+1)`, caudas + assimetria) sem PyOD | 1D, multivariado, colunas constantes, empates na fronteira `> Q_(1-c)` | Empates discretos reduzem a fração efetiva abaixo do `contamination` nominal | Atendido |
| **K-NN** ([knn.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/knn.py)) | `StandardScaler` + `NearestNeighbors.kneighbors()` (distância ao $k$-ésimo vizinho, sem PyOD) | Exclusão estrita de auto-índice em duplicatas, ajuste explícito se $k \ge n$ | Em 1D discreto com muitos duplicados, `d_k = 0` gera corte `0,0` e muitos empates | Atendido |
| **DBSCAN** ([dbscan.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/dbscan.py)) | `StandardScaler` + `DBSCAN` euclidiano (`eps = 0,65` em 1D ou `0,85·√d`, `min_samples = 8`) | 1D vs 7D, `n < min_samples`, clusters/centrais/fronteira/ruído | Sensível à densidade escolhida; ruído estrutural não indica erro de registro | Atendido |
| **LOF** ([lof.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/lof.py)) | `StandardScaler` + `LocalOutlierFactor(novelty=False)`, escore `−negative_outlier_factor_` | 1D vs 7D, ajuste explícito se $k \ge n$, captura de avisos do `scikit-learn` | Em contagens discretas 1D com >$k$ empates exatos, a $k$-distância zera e o solver emite aviso | Atendido |

---

## 4. Resultados Comparativos Reais Observados

### 4.1 Configuração Univariada (`Equipes = ALL`, `Variável = PTS`, `n = 2 238`)

| Método | Hiperparâmetros Efetivos | Detectados | % Detectada |
|---|---|---:|---:|
| IQR Moderado | `k=1.5, quantile_method=linear (type 7)` | 19 | 0,85 % |
| IQR Extremo | `k=3.0, quantile_method=linear (type 7)` | 0 | 0,00 % |
| Z-Score Clássico | `threshold=3.0, ddof=1` | 5 | 0,22 % |
| Z-Score Modificado (MAD) | `threshold=3.5, scale_factor=0.6745` | 1 | 0,04 % |
| Teste de Grubbs (Sequencial) | `alpha=0.05, max_iter=150` | 0 | 0,00 % |
| ECOD (1D) | `contamination=0.05, rank_max/(n+1)` | 106 | 4,74 % |
| K-NN (1D) | `n_neighbors=5, contamination=0.05` | 61 | 2,73 % |
| DBSCAN (1D) | `eps=0.65 (1D), min_samples=8` | 1 | 0,04 % |
| LOF (1D) | `n_neighbors=20, contamination=0.05, novelty=False` | 98 | 4,38 % |

*Concordância no escopo 1D (`PTS`):* `123` partidas sinalizadas por `≥ 1` método (`89` por `≥ 2` métodos; `34` exclusivas de 1 método; `0` por todos simultaneamente).

### 4.2 Configuração Multivariada 7D (`TARGET_VARS = PTS, REB, AST, STL, BLK, PF, FG3M`)

| Recorte de Equipes | Método | Hiperparâmetros Efetivos | Obs. | Detectados | % Detectada |
|---|---|---|---:|---:|---:|
| **ALL (Liga completa)** | ECOD (7D) | `contamination=0.05, d=7` | 2 238 | 112 | 5,00 % |
| **ALL (Liga completa)** | K-NN (7D) | `n_neighbors=5, contamination=0.05` | 2 238 | 112 | 5,00 % |
| **ALL (Liga completa)** | DBSCAN (7D) | `eps=2.25 (0,85·√7), min_samples=8` | 2 238 | 7 | 0,31 % |
| **ALL (Liga completa)** | LOF (7D) | `n_neighbors=20, contamination=0.05` | 2 238 | 112 | 5,00 % |
| **BOS, LAL, GSW** | ECOD (7D) | `contamination=0.05, d=7` | 223 | 12 | 5,38 % |
| **BOS, LAL, GSW** | K-NN (7D) | `n_neighbors=5, contamination=0.05` | 223 | 12 | 5,38 % |
| **BOS, LAL, GSW** | DBSCAN (7D) | `eps=2.25, min_samples=8` | 223 | 9 | 4,04 % |
| **BOS, LAL, GSW** | LOF (7D) | `n_neighbors=20, contamination=0.05` | 223 | 12 | 5,38 % |

*Concordância Jaccard em `ALL (7D)`:* `J(KNN, LOF) = 0,623`; `J(ECOD, KNN) = 0,266`; `J(ECOD, LOF) = 0,179`; todos os 7 pontos de ruído do `DBSCAN` também foram marcados por `ECOD`, `K-NN` e `LOF` (`n_all = 7`; `n_any = 201`; `n_multi = 103`; `n_single = 98`).

---

## 5. Dependências (Situação de PyOD)

* Confirmado via busca global que nenhuma rota, template ou módulo da UI utilizava `IForest`.
* Removido o caminho morto `from pyod.models.iforest import IForest` de [outlier_detection.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/outlier_detection.py) (levantando `ValueError` explícito se solicitado método não suportado) e removidos os blocos `try: from pyod.models...` de [ecod.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/ecod.py) e [knn.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/knn.py).
* Impacto no deploy (Vercel): zero dependências extras pesadas (`numba`/`pyod` ausentes); execução 100% em NumPy, SciPy e scikit-learn já presentes em `requirements.txt`.

---

## 6. Arquivos Criados e Modificados

| Arquivo | Alteração | Justificativa | Requisito |
|---|---|---|---|
| `src/methods/_anomaly_common.py` | Criado (`~106` linhas) | Preparo matricial, colunas constantes, empates em quantis e schema padrão | P1-OUTLIERS-005..008 |
| `src/methods/iqr_boxplot.py` | Atualizado (`141` linhas) | `analyze_iqr` separando cercas vs bigodes e tratamento `IQR = 0` | P1-OUTLIERS-003 |
| `src/methods/zscore.py` | Atualizado (`181` linhas) | `analyze_zscore` e `analyze_modified_zscore` com guarda `s = 0` / `MAD = 0` | P1-OUTLIERS-002 |
| `src/methods/grubbs.py` | Atualizado (`161` linhas) | Distinção Grubbs clássico vs sequencial e avisos de normalidade/Tipo I | P1-OUTLIERS-004 |
| `src/methods/ecod.py`, `knn.py`, `dbscan.py`, `lof.py` | Atualizados (`125–140` linhas cada) | Remoção de PyOD, `kneighbors()` sem auto-índice, `requested` vs `effective`, avisos LOF/DBSCAN | P1-OUTLIERS-005..008 |
| `src/outlier_detection.py` | Atualizado (`134` linhas) | Orquestração unificada, `CONCEPTUAL_DISTINCTIONS`, remoção de `IForest`, alinhamento com `audit_data_quality` | P1-OUTLIERS-001 |
| `src/outlier_service.py` | Criado (`295` linhas) | Execução centralizada 1D vs 7D, matriz de Jaccard e registros com `GAME_ID`/`TEAM_ID` | P1-OUTLIERS-001 |
| `src/data_store.py` | Atualizado (`107` linhas) | Cache parametrizado completo `get_cached_outlier_scope()` | Desempenho / Cache |
| `src/visualization/outlier_charts.py` | Criado (`227` linhas) | Gráficos 1D (cercas + pontos exatos), PCA 2D / dispersão 7D e distribuição de escores | Visualizações |
| `src/visualization/plotly_theme.py` | Atualizado (`148` linhas) | Delegação compatível de `build_outliers_figure` sem duplicação | Arquitetura |
| `routes/outliers.py`, `src/config.py` | Atualizados | Separação de escopos, hiperparâmetros ativos e rótulo exato de Grubbs sequencial | P1-OUTLIERS-001, 004 |
| `templates/outliers.html` + 2 parciais | Atualizados (`≤ 340` linhas) | Escopo 1D vs 7D, distinções conceituais, Jaccard e tabela rastreável | Interface |
| `tests/test_unit_outlier_detection.py`, `test_integration_routes.py` | Atualizados | Fórmulas exatas, degenerados, sem PyOD, consistência 1D/7D, Jaccard, permutação e rotas | Testes |

---

## 7. Testes

Comando executado após a última edição de código: `.\venv\Scripts\python.exe -m unittest discover -s tests -v`.

| Indicador | Antes (Etapa 2) | Depois (Etapa 3) |
|---|---:|---:|
| Testes coletados | 30 | 31 |
| Testes aprovados | 30 | 31 |
| Testes reprovados | 0 | 0 |
| Testes ignorados | 0 | 0 |
| Erros | 0 | 0 |

*(Nota: os métodos originais em `test_unit_outlier_detection.py` foram consolidados e ampliados para cobrir casos exatos e degenerados de IQR/Z-Score/MAD/Grubbs, 1D e multivariado de ECOD/KNN/DBSCAN/LOF, invariância à permutação, consistência tabela-cartões e matriz de Jaccard; `test_integration_routes.py` passou a validar também POST/GET multivariado 7D e projeções PCA/dispersão em `/outliers`.)*

---

## 8. Pendências

* **Limitações metodológicas:** na ausência de rótulos reais de erro/anomalia na base NBA, não é possível mensurar precisão/recall/F1; em contagens discretas 1D muito concentradas (ex.: `STL`, `BLK`, `FG3M`), empates exatos provocam k-distância nula em `K-NN` e avisos numéricos em `LOF`.
* **Limitações computacionais:** na camada web atual os testes validam HTML/JSON via `app.test_client()`; a inspeção interativa completa em navegador real (Plotly, seletores e responsividade) permanece prevista para a Etapa 7/8.
* **Requisitos acadêmicos das etapas seguintes (não antecipados):** Etapa 4 (`COR-P1-DESC-001` — assimetria, CV, IQR, múltiplas modas, KDE, boxplot descritivo completo e comparativo entre times em `/descritiva`), Etapas 5–6 (Projeto 2 clustering) e Etapas 7–8 (KaTeX, PT-BR, navegador real e documentação final).
