# 05 — Relatório de Execução da Etapa 2 (`COR-P1-PRE-001` e `COR-P1-MIS-001`)

Data da conclusão: 2026-12-01  
Escopo executado: Exclusivamente **Etapa 2/8** — Pré-processamento, qualidade dos dados, auditoria de domínio e rigor estatístico dos métodos de valores ausentes.  
Baseline preservado: [04_BASELINE_TESTES.md](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/docs/auditoria/04_BASELINE_TESTES.md) mantido intacto. Dataset bruto (`data/raw/`) preservado integralmente.

---

## 1. Resumo Executivo

As duas entregas estruturantes planejadas para a Etapa 2 foram concluídas, integradas às rotas e templates da aplicação web e verificadas por suíte expandida de **30 testes automatizados** (`0` falhas, `0` erros, `0` pulos):

1. **`COR-P1-PRE-001` (Pré-processamento e Qualidade dos Dados):** `GAME_DATE` agora recebe tipagem temporal explícita (`datetime64[ns]`), auditoria de validade e ordenação cronológica estável em `clean_data()` e na releitura via `load_dataset()`; `WL` conta com parser defensivo e verificação sequencial contra `W`/`L`; `audit_data_quality()` consolida zeros esportivos legítimos, negativos permitidos vs. inválidos, validação matemática de escalas percentuais com numerador/denominador, 9 regras de domínio do basquete e balanço de duplicidade distinguindo linhas exatas de registros legítimos compartilhando `GAME_ID`.
2. **`COR-P1-MIS-001` (Rigor Estatístico em Valores Ausentes):** na base real completa (`0` ausentes), os 4 testes deixaram de fabricar `p = 1,0` / `estatística = 0,0` e agora retornam `applicable=False, status="not_applicable", statistic=None, p_value=None`; o algoritmo EM iterativo foi centralizado em [src/methods/_em.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/methods/_em.py); `jamshidian_jalal_test` substituiu o KS de 2 amostras pela transformação de Hawkins (1981) combinada a Anderson–Darling $k$-amostras com permutação; `listing_schlittgen_test` passou a retornar tabela detalhada para todas as variáveis auxiliares (`Welch` + `Bonferroni` + `Mann-Whitney U`); `fairclough_logistic_test` recebeu remoção de colinearidade por posto e alertas explícitos de não-convergência/separação; e `/qualidade` separa visualmente **Base Real** de **Simulação Didática** via `sim_meta` sem valores hardcoded.

---

## 2. Alterações Realizadas em `COR-P1-PRE-001`

### 2.1 Variável Temporal (`GAME_DATE`) e Ordenação (Modularização ≤ 500 linhas)
* Módulos principais: fachada [src/data_prep.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/data_prep.py) estruturada em [src/data_schema.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/data_schema.py) (`377` linhas), [src/data_cleaning.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/data_cleaning.py) (`335` linhas) e [src/data_audit.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/data_audit.py) (`299` linhas), além da parcial [templates/components/_quality_domain_audit.html](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/templates/components/_quality_domain_audit.html) para manter todos os arquivos do projeto com no máximo 500 linhas.
* `clean_data()` converte `GAME_DATE` com `pd.to_datetime(..., errors="coerce")`, detecta entradas inválidas antes da coerção, registra `logger.warning(...)` explícito quando há conversão malsucedida e ordena cronologicamente por `("GAME_DATE", "GAME_ID", "TEAM_ABBREVIATION")` (`kind="mergesort"`).
* `load_dataset()` reaplica `clean_data(pd.read_csv(path))` para garantir que `GAME_DATE` seja reconstruída como `datetime64[ns]` mesmo ao ler CSV tratado salvo em disco ([data/processed/nba_cleaned.csv](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/data/processed/nba_cleaned.csv), regenerado em ordem cronológica preservando exatamente os mesmos 2.238 registros e 29 colunas).
* `format_df_for_display()` formata datas em `"%Y-%m-%d"` e `NaN`/`NaT` em `None` na camada de apresentação tabular e JSON das rotas `/`, `/outliers` e `/projeto2` ([routes/overview.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/routes/overview.py), [routes/outliers.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/routes/outliers.py), [src/clustering/service.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/clustering/service.py), [src/visualization/clustering_charts.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/visualization/clustering_charts.py)).
* **Resultado observado na base real:** `dtype = datetime64[ns]`, `2 238` datas válidas, `0` inválidas, janela temporal de **`2025-10-21`** a **`2026-03-29`**, `is_sorted = True`.

### 2.2 Tratamento Defensivo de `WL`
* `parse_wl_series()` aceita entradas numéricas (`0`, `1`), textuais (`'W'`, `'L'`, `'w'`, `'l'`, `'0'`, `'1'`) e mapeia valores fora do domínio para `<NA>` em série `Int64` anulável.
* Documentada no dicionário e na UI ([templates/index.html](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/templates/index.html)) como **Categórica binária** (`1 = Vitória`, `0 = Derrota`), explicando que o armazenamento inteiro não a converte em medida quantitativa contínua.
* **Resultado observado na base real:** `valid_numeric = 2 238`, `converted_from_text = 0`, `invalid_count = 0`, `sequential_mismatches = 0` frente à evolução sequencial de `W` e `L` por equipe.

### 2.3 Auditoria de Domínio, Zeros, Negativos, Duplicidade e Escalas Percentuais
* Implementada `audit_data_quality(raw_df, clean_df)` e exposta em cache via `get_quality_audit()` ([src/data_store.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/data_store.py)).
* **Duplicidade (base real):** `0` duplicatas exatas de linha; `0` duplicatas na chave única composta `(GAME_ID, TEAM_ID)`; `1 119` identificadores únicos de jogo (`GAME_ID`), explicando que cada partida gera legitimamente 2 linhas (mandante e visitante).
* **Zeros e Negativos legítimos (base real):** preservados integralmente `W` (`35` zeros), `L` (`35` zeros), `W_PCT` (`35` zeros), `STL` (`1` zero) e `BLK` (`33` zeros); nenhuma contagem negativa encontrada (`0` negativos inválidos). Colunas em `SIGNED_NUMERIC_VARS` (como `PLUS_MINUS`) têm negativos legítimos preservados em pipeline defensivo.
* **Escalas percentuais validadas contra `numerador / denominador` (tolerância `0,006`):**
  * `W_PCT`: `450` preservados, `1 788` corrigidos por `÷ 1 000` (ex.: `554.0 → 0.554`, esperado `0.554`), `0` irrecuperáveis.
  * `FG_PCT`: `255` preservados, `1 983` corrigidos por `÷ 1 000` (ex.: `506.0 → 0.506`, esperado `0.506`), `0` irrecuperáveis.
  * `FG3_PCT`: `325` preservados, `1 913` corrigidos por `÷ 1 000` (ex.: `357.0 → 0.357`, esperado `0.357`), `0` irrecuperáveis.
  * `FT_PCT`: `470` preservados, `1 768` corrigidos por `÷ 1 000` (ex.: `773.0 → 0.773`, esperado `0.773`), `0` irrecuperáveis.
* **Regras de domínio esportivo verificadas (`0` violações em todas as 9 regras):**
  * `FGM ≤ FGA`, `FG3M ≤ FG3A`, `FTM ≤ FTA`, `FG3M ≤ FGM`, `FG3A ≤ FGA`, `REB = OREB + DREB`, `PTS = 2·FGM + FG3M + FTM`, consistência sequencial `W/L vs WL` e validade de `GAME_DATE`.
* **Dicionário de Metadados e Política em 6 Etapas:** `DATA_DICTIONARY` enriquecido para todas as 29 colunas com `orig_name`, tipo estatístico, `dtype`, domínio, papel analítico (identificadores, atributo temporal, auxiliares, alvos e variáveis com risco de *data leakage* / redundância linear) e transformação; política explícita de 6 etapas exibida em `/qualidade` ([templates/data_cleaning.html](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/templates/data_cleaning.html)).
* Removidos todos os textos literais hardcoded (`2 238`, `29`, `(0,00 %)`) de `templates/data_cleaning.html`.

---

## 3. Alterações Realizadas em `COR-P1-MIS-001`

### 3.1 Honra aos Casos com Zero Ausentes e Separação Base Real vs. Simulação
* Todos os 4 testes em `src/methods/` retornam `_not_applicable(...)` com `applicable=False`, `status="not_applicable"`, `statistic=None`, `p_value=None` e mensagem `"Teste não aplicável — não foram identificados valores ausentes no recorte analisado."` quando não há valores ausentes.
* `evaluate_missing_tests()` passa a retornar `sim_meta` detalhando cenário, processo, taxa planejada vs. observada, variáveis afetadas, `seed` e limitações.
* `MISSING_INFERENTIAL_CAVEATS` em [src/missing_analysis.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/missing_analysis.py) e [templates/theory.html](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/templates/theory.html) explicita: distinção entre mecanismo e imputação, incapacidade de comprovar MCAR pela não rejeição de $H_0$ e não identificabilidade empírica entre MAR e MNAR apenas com dados observados.
* Corrigidos os caminhos exibidos em `/teoria` (`t.module`) para apontar para os arquivos reais `little_test.py`, `jamshidian_jalal.py`, `listing_schlittgen.py` e `fairclough_logistic.py`.

### 3.2 Resultados Observados nos 4 Testes (Base Real, Simulação MCAR e Simulação MAR, `seed=42`)

| Cenário (`evaluate_missing_tests`, alvo `PTS`) | Little (1988) | Jamshidian–Jalal (2010) | Listing & Schlittgen (1998) | Fairclough (2002) |
|---|---|---|---|---|
| **Base Real** (`0` ausentes) | `Não aplicável` (`stat=None`, `p=None`) | `Não aplicável` (`stat=None`, `p=None`) | `Não aplicável` (`stat=None`, `p=None`) | `Não aplicável` (`stat=None`, `p=None`) |
| **Simulação MCAR** (`p=6%` nas 7 variáveis; `938` ausentes = `5,99%`) | `d² = 201,51`, `df = 202`, `p = 0,4965` (Não rejeita MCAR) | `AD = 3,4087` (`k = 16` padrões), `p = 0,0020` (Rejeita homogeneidade de covariâncias)* | `t = 1,553` em `BLK`, `p_adj = 0,7363` (Não rejeita MCAR) | `G² = 5,315`, `df = 6`, `p = 0,5041` (Não rejeita MCAR) |
| **Simulação MAR** (`PTS` condicionado a `REB+AST > P70`; `183` ausentes em `PTS`) | `d² = 214,535`, `df = 6`, `p = 0,0000` (Rejeita MCAR) | `AD = 0,7234` (`k = 2`), `p = 0,1840`, `Hawkins p = 0,0573` (Não rejeita homogeneidade de covariâncias)* | `t = -13,536` em `REB`, `p_adj = 0,0000` (Rejeita MCAR) | `G² = 216,943`, `df = 6`, `p = 0,0000` (Rejeita MCAR; topo: `REB`) |

*\*Nota científica documentada no código e na UI:* o teste de Jamshidian–Jalal (Hawkins + Anderson–Darling) centraliza cada padrão de ausência pela sua própria média amostral ($\bar{X}_i$), avaliando **igualdade de covariâncias/distribuições** e não deslocamento puro de média. Em benchmark adicional com 7 sementes MCAR distintas (`10, 42, 77, 123, 202, 555, 999`), 6 de 7 sementes apresentaram $p \in [0,142; 0,940]$ sem rejeição e apenas `seed=42` ficou na cauda ($p < 0,05$), evidenciando sensibilidade natural a múltiplos pequenos padrões ($n_g \ge 6$) em variáveis de contagem discretas (`BLK`, `STL`). Por outro lado, na simulação MAR baseada principalmente em deslocamento de média de `PTS` condicionado a `REB + AST`, as covariâncias internas dos 2 padrões permanecem próximas ($p = 0,184$), razão pela qual a literatura recomenda leitura conjunta de testes de média/propensão (Little, Listing–Schlittgen, Fairclough) e testes de homocedasticidade (Jamshidian–Jalal).

---

## 4. Testes Executados e Cobertura

* Comando executado após a edição final: `.\venv\Scripts\python.exe -m unittest discover -s tests -v`.
* **Resultado:** **`Ran 30 tests in 12.685s — OK`** (`0` falhas, `0` erros, `0` pulos), ante `25` testes no baseline da Etapa 1 (`+5` novos cenários abrangentes de testes + expansão de asserções de integração).
* Principais casos adicionados/atualizados:
  * [tests/test_unit_data_prep.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/tests/test_unit_data_prep.py): tipagem/ordenação `GAME_DATE`, logging de data inválida, roundtrip CSV tratado, `WL` defensivo, zeros legítimos (`STL`/`BLK`) vs negativos válidos (`PLUS_MINUS`), escalas `/100` e `/1000` e denominador zero, regras de domínio e chave `(GAME_ID, TEAM_ID)` vs `GAME_ID` compartilhado.
  * [tests/test_unit_missing_analysis.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/tests/test_unit_missing_analysis.py): ausência real (`None` sem valores fabricados), serialização estrita sem `NaN`/`Infinity`, reprodutibilidade, guardas de coluna 100% ausente, poucos padrões, colinearidade perfeita, separação e limite de iterações EM, e calibração multi-semente sob MCAR.
  * [tests/test_integration_routes.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/tests/test_integration_routes.py): validação end-to-end de `/`, `/qualidade` (`real`, `mcar`, `mar`), `/teoria`, `/outliers`, `/descritiva` e `/projeto2/*`, verificando ausência de `"NaN"`/`"Infinity"`/timestamps `" 00:00:00"` em tabelas.

---

## 5. Arquivos Criados e Modificados

* **Criados:** `src/data_schema.py`, `src/data_cleaning.py`, `src/data_audit.py`, `src/methods/_em.py`, `templates/components/_quality_domain_audit.html`, `docs/auditoria/05_RELATORIO_ETAPA_02.md`.
* **Modificados:** `src/data_prep.py` (fachada compatível), `src/data_store.py`, `src/missing_analysis.py`, `src/methods/little_test.py`, `src/methods/jamshidian_jalal.py`, `src/methods/listing_schlittgen.py`, `src/methods/fairclough_logistic.py`, `src/clustering/service.py`, `src/visualization/clustering_charts.py`, `routes/overview.py`, `routes/quality.py`, `routes/theory.py`, `routes/outliers.py`, `templates/index.html`, `templates/data_cleaning.html`, `templates/theory.html`, `tests/test_unit_data_prep.py`, `tests/test_unit_missing_analysis.py`, `tests/test_integration_routes.py`, `data/processed/nba_cleaned.csv`, `docs/auditoria/02_MATRIZ_REQUISITOS.md`.

---

## 6. Pendências Encaminhadas para as Etapas Seguintes (Não Antecipadas)

* **Etapa 3 (`COR-P1-OUT-001`):** resolver divergência de escopo `1D` vs `7D` e dependência ausente de `pyod` em `src/outlier_detection.py` / `/outliers`.
* **Etapa 4 (`COR-P1-DESC-001`):** múltiplas modas, Boxplot completo, KDE, barras comparativas entre equipes + Z-score e quadros comparativos de Assimetria, CV e IQR em `/descritiva`.
* **Etapas 5 a 8:** calibração e comparação de clustering (Etapa 5), interpretação científica (Etapa 6), KaTeX e padronização linguística global/validação visual em navegador (Etapa 7), auditoria final e documentação/deploy (Etapa 8).
