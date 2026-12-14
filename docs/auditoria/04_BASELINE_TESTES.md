# 04 — Baseline da Suíte de Testes (`NBAAnalytics`)

**Data do baseline:** 2026-12-01 (Etapa 1/8 — Somente Leitura)  
**Ambiente Python:** Virtualenv local (`.\venv\Scripts\python.exe`, Python `3.13.2`)

---

## 1. Execução da Suíte Existente

* **Comando executado:**
  ```powershell
  .\venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
* **Resultado:**
  * **Testes coletados:** `25`
  * **Testes aprovados:** `25`
  * **Testes reprovados:** `0`
  * **Testes ignorados (`skipped`):** `0`
  * **Erros:** `0`
  * **Tempo total:** `10.249s`
  * **Status:** `OK`

### Distribuição por Arquivo de Teste

| Arquivo | Qtd. Testes | Status | Escopo Atual Coberto |
|---|---:|---|---|
| `tests/test_unit_data_prep.py` | 3 | `OK` | `clean_data` (duplicados, extração `TEAM_ABBREVIATION`, escala `>1` em `*_PCT`, negativos em `PTS`), `load_raw_dataset`, `load_dataset` (2 238 linhas) |
| `tests/test_unit_missing_analysis.py` | 4 | `OK` | `missing_summary`, `missing_by_group`, `impute` (`median`/`mean`/`zero`/erro), `evaluate_missing_tests` (modos `real`, `mcar`, `mar`), `MISSING_MECHANISMS` e `MISSING_TESTS_GUIDE` |
| `tests/test_unit_outlier_detection.py` | 4 | `OK` | `iqr_bounds`, `detect_outliers_iqr` (`1.5` e `3.0`), `zscore`, `mod_zscore`, `grubbs`, `ecod`, `knn`, `dbscan`, `lof`, `detect_outliers_pyod`, `summarize_columns_inconsistencies_and_outliers` |
| `tests/test_unit_stats_metrics.py` | 3 | `OK` | `calculate_univariate_stats` (série padrão, vazia, 1 elemento), `interpret_skewness`, `interpret_cv` |
| `tests/test_unit_clustering.py` | 4 | `OK` | `prepare_clustering_data` (`selected_teams` e `all_teams`=30), 5 algoritmos nos 2 escopos, `compare_k_values` (K=2,3,4), `compare_algorithms`, `answer_basketball_questions` (6 perguntas), títulos dos 9 gráficos Plotly |
| `tests/test_integration_routes.py` | 7 | `OK` | GET/POST em `/`, `/qualidade`, `/outliers`, `/descritiva`, `/teoria`, `/projeto2`, `/projeto2/parte1`, `/projeto2/parte2` (4 algos), `/projeto2/parte3`, `/projeto2/comparacao`, `/projeto2/teoria`, fallback parâmetros inválidos e `404` |

---

## 2. Avisos, Dependências e Limitações do Ambiente

1. **`pyod` ausente da `venv` e de `requirements.txt`:**
   - Removido propositalmente para respeitar o limite de tamanho das Serverless Functions da Vercel.
   - Os módulos `src/methods/ecod.py` e `src/methods/knn.py` usam seu *fallback* nativo (SciPy/scikit-learn), que é o caminho de execução efetivo tanto local quanto na Vercel.
   - **Atenção:** `detect_outliers_pyod(..., method='iforest')` em `src/outlier_detection.py:L52` ainda tenta importar `pyod.models.iforest.IForest`, não coberto pelos testes atuais — se chamado diretamente, lançaria `ModuleNotFoundError`.
2. **Ausência de testes E2E em navegador real:**
   - Os testes de integração usam `app.test_client()` (validando status HTTP `200`/`404` e presença de strings no HTML), não executando JavaScript (`Plotly.newPlot`, preservação de scroll em `charts.js`, dropdowns hover/mobile no Bootstrap ou responsividade em tela).
3. **Sem verificação de warnings como erro:**
   - Não foram exibidos warnings críticos nesta execução com `.\venv\Scripts\python.exe`, mas caso os testes sejam executados via Python global com Pandas 3 (`C:\Python313`), o inicializador `tests/__init__.py` carrega os pacotes da `venv` local.

---

## 3. Lacunas de Cobertura Identificadas para as Próximas Etapas

1. **Pré-processamento (`src/data_prep.py`):**
   - Não testa o tipo computacional de `GAME_DATE` (atualmente `object`, não `datetime64`).
   - Não testa valores `<= 0` ou `< 0` em colunas além de `TARGET_VARS` (como `FGM`, `FGA`, `FG_PCT`).
   - Não testa validação cruzada entre percentuais (`FG_PCT`) e razões (`FGM / FGA`).
2. **Missing Values (`src/methods/`):**
   - `test_unit_missing_analysis.py` verifica apenas se `p_value` não é `None` no modo `mcar` e se `listing_schlittgen` / `fairclough` têm `p < 0.05` no `mar` — **não testa** rigorosamente o erro de aproximação de `jamshidian_jalal_test` vs. teste $k$-amostras real nem a convergência EM de `littles_mcar_test`.
3. **Outliers (`src/outlier_detection.py` vs. `routes/outliers.py`):**
   - Não há nenhum teste verificando consistência entre as contagens da tabela resumo (`summarize_columns_inconsistencies_and_outliers`) e os cartões comparativos da rota `/outliers`! (Motivo pelo qual a divergência `106 vs 112`, `61 vs 112`, `1 vs 7`, `98 vs 112` passou despercebida).
   - Não testa `detect_outliers_pyod(..., method='iforest')`.
4. **Estatística Descritiva (`src/stats_metrics.py` e `routes/descriptive.py`):**
   - Não testa séries **constantes** (desvio = 0, assimetria = `None`, CV = `0` ou indefinido).
   - Não testa retorno completo de **múltiplas modas** (caso real de `PTS` na base: `[110.0, 115.0, 116.0]`).
   - Não há testes para KDE, comparação multi-time, quadros-resumo de CV e IQR (pois ainda não existem).
5. **Clustering (`src/clustering/`):**
   - `test_unit_clustering.py` testa `eps=1.8, min_samples=3` e ignora asserções de `n_clusters_found` e `silhouette` para `dbscan` (`if algo_key != "dbscan":`, linha 66)! Por isso, não detectou que na Parte 3 (`min_samples=4`) o DBSCAN produz `0` clusters e `100%` ruído, nem que em `/projeto2/comparacao` (`min_samples=3`) o DBSCAN vence com apenas `40%` de cobertura (`18` ruídos de `30` times).
   - `test_clustering_charts_have_titles_and_labels` verifica apenas `title["text"]`, mas não valida `xaxis.title.text`, `yaxis.title.text` nem presença de legenda (`showlegend` / nomes de traces)!
6. **Interface e Textos:**
   - Sem testes verificando padronização de casas decimais em tabelas HTML, ausência de fórmulas brutas (`_{...}`) ou uniformidade PT-BR.
