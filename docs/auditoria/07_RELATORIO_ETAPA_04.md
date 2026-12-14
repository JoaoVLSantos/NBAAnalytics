# 07 — Relatório de Execução da Etapa 4 (`COR-P1-DESC-001`)

Data da conclusão: 2026-12-01  
Escopo executado: Exclusivamente **Etapa 4/8** — Completude de Estatística Descritiva, Boxplot completo, Comparação entre Equipes (Original vs. Z-Score), Assimetria + KDE, Coeficiente de Variação (CV), Intervalo Interquartil (IQR) e Síntese Analítica Integrada. Nenhum arquivo excede 500 linhas (maior arquivo: `416` linhas).

---

## 1. Resumo Executivo

* **Objetivos & Problemas Identificados:** A rota `/descritiva` analisava apenas 1 time e 1 variável por vez, exibia somente a 1.ª moda em distribuições multimodais (ex.: `PTS`), não listava nem quantificava outliers na própria seção, não apresentava Boxplot completo com os 9 elementos obrigatórios, não possuía curva KDE no histograma, omitia gráficos de barras comparativos com Z-Score e não tinha os quadros-resumo (`7 variáveis × equipes`) de Assimetria, CV e IQR nem a análise integrada com rigor esportivo.
* **Correções & Funcionalidades Implementadas:**
  * Reorganização de `/descritiva` em **6 módulos com sub-abas independentes** e filtros persistentes (preservando a navbar principal em `Início`, `Projeto 1`, `Projeto 2`): `1. Univariada & Boxplot`, `2. Comparação & Z-Score`, `3. Assimetria & KDE`, `4. Coeficiente de Variação`, `5. Intervalo Interquartil` e `6. Síntese Analítica`.
  * Retorno completo de todas as modas, frequência modal, casos uniformes/constantes/degenerados sem fabricar zeros, integração direta com `analyze_iqr()` (Etapa 3), análise de sensibilidade de `s` e `IQR`, Boxplot completo, Histograma + KDE (`scott`), barras comparativas Original vs. Z-Score (referência comum `league` / `group`), matrizes ranqueadas antes do arredondamento e 10 respostas dinâmicas sustentadas por evidências numéricas.
* **Situação final:** Todos os 14 requisitos (`P1-DESCRITIVA-001..005`, `P1-ASSIMETRIA-001..004`, `P1-CV-001..002`, `P1-IQR-001..003`) marcados como **Atendido (Etapa 4)**; **33/33 testes aprovados**.

---

## 2. Estatística Descritiva e Tratamento de Casos Especiais

* **Convenções adotadas ([stats_metrics.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/stats_metrics.py)):** variância (`s²`, unidades quadráticas) e desvio padrão (`s`, unidade original) amostrais com `ddof = 1`; quartis por interpolação linear (Hyndman & Fan tipo 7); assimetria ajustada `G₁` (`scipy.stats.skew(..., bias=False)`); e precisão bruta integral preservada em `stats["raw"]` para cálculos posteriores, comparações e rankings.
* **Casos especiais tratados com estados explícitos (`applicable` e `None` em indefinidos):** `n = 0` (`applicable=False`), `n = 1` (`variance=std=cv_pct=skewness=None`), `n = 2` (`skewness=None`), média igual a zero (`cv_pct=None`), mediana igual a zero (`dr_iqr_median=None`), série constante (`s=0`, `IQR=0`, `skewness=None`, `cv_pct=0.0` se `mean != 0` e `None` se `mean = 0`).
* **Múltiplas modas & Tipologia:** na base completa (`ALL`, `n = 2 238`), **`PTS`** é trimodal com **`[110.0, 115.0, 116.0]`** (`mode_freq = 75`); distribuições em que todos os valores distintos têm igual frequência recebem explicitamente `"Sem moda destacada"` (`mode_informative=False`), diferenciadas de séries constantes (`"Unimodal (distribuição constante)"`).

---

## 3. Boxplot Completo e Consistência com Etapa 3

* Implementado em [descriptive_charts.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/visualization/descriptive_charts.py) (`build_complete_boxplot_figure`): plota explicitamente os **9 elementos** (`Outliers Superiores > LS`, `LS`, `Q₃`, `Média`, `Mediana`, `Moda(s)`, `Q₁`, `LI`, `Outliers Inferiores < LI`) sincronizados com `calculate_univariate_stats()` e `src.methods.iqr_boxplot.analyze_iqr()`.
* Distingue visualmente e numericamente **cercas teóricas** (`ALL · PTS, k=1,5`: `LI = 81,50`, `LS = 149,50`) dos **bigodes observados** (`[82,00 ; 149,00]`), preservando registros exatamente sobre as cercas e listando os **19 outliers** (`10` inferiores, `9` superiores; `0,85%`) rastreáveis por `GAME_ID`, `TEAM_ID`, data e confronto no Módulo 1.

---

## 4. Comparação entre Equipes e Z-Score

* O Módulo 2 oferece comparação de qualquer medida entre equipes para a variável selecionada e perfis agrupados nas 7 variáveis obrigatórias (`comp_teams` padrão: `BOS, LAL, GSW`), em **Escala Original** e **Padronizado Z-Score** ([stats_comparative.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/stats_comparative.py)).
* **Padronização adotada:** $z_{t, v} = (\bar{x}_{t,v} - \mu_{\mathrm{ref}, v}) / \sigma_{\mathrm{ref}, v}$ sobre uma população de referência comum (selecionável entre `Liga completa (2 238 obs.)` ou `Grupo selecionado`), preservando diferenças entre equipes e protegendo colunas constantes (`σ_ref = 0 → None`). Para métricas de dispersão/forma diferentes da média, informa explicitamente a padronização entre as estimativas agregadas.
* **Z-Scores observados (`BOS, LAL, GSW` vs Liga completa):**
  * `PTS` (`μ_ref = 115,451`, `σ_ref = 12,77`): `BOS = -0,104`, `LAL = +0,093`, `GSW = -0,044`
  * `AST` (`μ_ref = 26,670`, `σ_ref = 5,198`): `BOS = -0,433`, `LAL = -0,233`, `GSW = +0,451`
  * `REB` (`μ_ref = 43,814`, `σ_ref = 6,807`): `BOS = +0,387`, `LAL = -0,413`, `GSW = -0,176`
  * `STL` (`μ_ref = 8,412`, `σ_ref = 3,157`): `BOS = -0,404`, `LAL = -0,006`, `GSW = +0,457`
  * `BLK` (`μ_ref = 4,854`, `σ_ref = 2,466`): `BOS = +0,081`, `LAL = -0,220`, `GSW = -0,233`
  * `PF` (`μ_ref = 19,949`, `σ_ref = 4,214`): `BOS = -0,190`, `LAL = -0,286`, `GSW = -0,054`
  * `FG3M` (`μ_ref = 13,284`, `σ_ref = 3,900`): `BOS = +0,499`, `LAL = -0,333`, `GSW = +0,679`

---

## 5. Assimetria, Histograma com KDE, CV e IQR

* **Assimetria & KDE ([stats_synthesis.py](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/src/stats_synthesis.py)):** fórmula $G_1$ + critério de Bulmer (1979) diferenciando direção e intensidade (`|G₁| < 0,5`, `0,5–1`, `≥ 1`), explicitando que simetria aproximada não comprova normalidade. Histograma em densidade (`histnorm="probability density"`) + `gaussian_kde(bw_method="scott")` (`ALL · PTS`: `h = 2,73`, fator `0,2138`), com confronto numérico automático (`x̄ − Md`, semicaixas, bigodes, extremos e alerta de extensão negativa contínua em variáveis discretas) + discussão de Média vs Mediana e transformações (`log1p`).
* **Coeficiente de Variação (CV):** fórmula $(s/\bar{x})\times 100$ com verificação de escala de razão, diferenciação entre CV indefinido (`mean = 0`) vs. CV elevado legítimo em contagens discretas pequenas (`STL`, `BLK`), alerta para não confundir regularidade com qualidade, rankings sem arredondamento e razão complementar $D_R = (IQR / Md) \times 100$ (`ALL · PTS`: `CV = 11,06%`, `D_R = 14,78%`).
* **Intervalo Interquartil (IQR):** tabela obrigatória (`Equipe, Variável, Q₁, Q₃, IQR, Mín, Máx, A, s, Md`), proporção empírica real dentro de `[Q₁, Q₃]` em contagens discretas (`ALL · PTS`: `51,0%`), razão descritiva $R_A = A / IQR$ (`5,35` em `ALL · PTS`) e **análise de sensibilidade** temporária sem os 19 outliers em `ALL · PTS`: `s` cai de `12,77` para `12,35` (`-0,42` / `-3,3%`), enquanto `IQR` permanece inalterado em `17,00` (`Δ = 0,0%`).

---

## 6. Resultados Reais (Matrizes para `BOS`, `LAL`, `GSW` nas 7 Variáveis)

### 6.1 Matriz de Assimetria ($G_1$)

| Variável | BOS | LAL | GSW | Maior $|G_1|$ |
|---|---:|---:|---:|---|
| `PTS` | +0,330 (`≈ Sim.`) | +0,005 (`≈ Sim.`) | -0,069 (`≈ Sim.`) | BOS |
| `REB` | +0,213 (`≈ Sim.`) | -0,021 (`≈ Sim.`) | +0,541 (`+ Mod.`) | GSW |
| `AST` | +0,280 (`≈ Sim.`) | +0,079 (`≈ Sim.`) | +0,388 (`≈ Sim.`) | GSW |
| `STL` | +0,004 (`≈ Sim.`) | +0,393 (`≈ Sim.`) | +0,636 (`+ Mod.`) | GSW |
| `BLK` | -0,092 (`≈ Sim.`) | +0,681 (`+ Mod.`) | +0,922 (`+ Mod.`) | GSW |
| `PF` | -0,521 (`− Mod.`) | +0,039 (`≈ Sim.`) | -0,008 (`≈ Sim.`) | BOS |
| `FG3M` | +0,344 (`≈ Sim.`) | +0,324 (`≈ Sim.`) | +0,252 (`≈ Sim.`) | BOS |

### 6.2 Matriz de Coeficiente de Variação (`CV%`)

| Variável | BOS | LAL | GSW | Mais regular (`★`) / irregular (`▲`) |
|---|---:|---:|---:|---|
| `PTS` | 11,79 % | 11,17 % | 11,45 % | ★ LAL vs ▲ BOS |
| `REB` | 14,33 % | 14,52 % | 13,50 % | ★ GSW vs ▲ LAL |
| `AST` | 21,20 % | 19,95 % | 17,08 % | ★ GSW vs ▲ BOS |
| `STL` | 38,21 % | 38,39 % | 34,51 % | ★ GSW vs ▲ LAL |
| `BLK` | 44,17 % | 59,47 % | 47,29 % | ★ BOS vs ▲ LAL |
| `PF` | 24,52 % | 22,01 % | 18,98 % | ★ GSW vs ▲ BOS |
| `FG3M` | 25,32 % | 25,48 % | 25,70 % | ★ BOS vs ▲ GSW |

### 6.3 Matriz de Intervalo Interquartil (`IQR`, unidade original)

| Variável | BOS | LAL | GSW | Menor (`★`) / Maior (`▲`) dispersão central |
|---|---:|---:|---:|---|
| `PTS` | 15,75 | 18,50 | 21,50 | ★ BOS vs ▲ GSW |
| `REB` | 11,00 | 7,75 | 6,50 | ★ GSW vs ▲ BOS |
| `AST` | 5,75 | 6,00 | 7,00 | ★ BOS vs ▲ GSW |
| `STL` | 3,00 | 3,00 | 4,00 | ★ BOS/LAL (empate) vs ▲ GSW |
| `BLK` | 3,00 | 4,00 | 2,50 | ★ GSW vs ▲ LAL |
| `PF` | 4,75 | 4,00 | 5,00 | ★ LAL vs ▲ GSW |
| `FG3M` | 5,00 | 4,00 | 6,50 | ★ LAL vs ▲ GSW |

*Exemplo de leitura integrada real (`PTS` entre `BOS` e `GSW`):* `GSW` tem menor dispersão relativa via CV (`11,45%` vs `11,79%` de `BOS`), mas maior amplitude central via IQR (`21,50` pts vs `15,75` pts de `BOS`), demonstrando na prática a divergência possível entre CV (`s / x̄`) e IQR (`Q₃ − Q₁`), além de mostrar que maior volume médio (`LAL = 116,64 pts`) não comprova por si só maior eficiência ofensiva.

---

## 7. Arquivos Criados e Modificados

| Arquivo | Alteração | Justificativa | Requisito |
|---|---|---|---|
| `src/stats_metrics.py` | Atualizado (`291` linhas) | Todas as modas, `raw`, casos degenerados, `D_R`, `R_A` e reuso de `analyze_iqr` | P1-DESCRITIVA-001..003 |
| `src/stats_comparative.py` | Criado (`315` linhas) | Grade por equipe, Z-Score com ref. comum, matrizes sem arredondar ranking e sensibilidade | P1-DESCRITIVA-005, P1-CV-002, P1-IQR-002..003 |
| `src/stats_synthesis.py` | Criado (`314` linhas) | KDE (`scott`), confronto de assimetria, validade do CV, análise IQR e síntese de 10 perguntas | P1-ASSIMETRIA-003..004, P1-CV-001, P1-IQR-001..003 |
| `src/descriptive_service.py` | Criado (`163` linhas) | Orquestrador dos 6 módulos descritivos e fórmulas de referência | Arquitetura modular |
| `src/visualization/descriptive_charts.py` | Criado (`336` linhas) | Boxplot completo (9 elementos), Histograma+KDE e barras comparativas | P1-DESCRITIVA-004..005, P1-ASSIMETRIA-003 |
| `src/data_store.py` | Atualizado (`136` linhas) | Cache completo `get_cached_descriptive_bundle()` | Desempenho serverless |
| `routes/descriptive.py` | Atualizado (`111` linhas) | Suporte aos 6 módulos (`tab`), `comp_teams`, `zscore_mode`, `z_ref`, `bar_metric`, `iqr_k` | P1-DESCRITIVA-001..005 |
| `templates/descriptive.html` + 6 parciais (`_desc_tab_*.html`) | Criados/Atualizados (`≤ 190` linhas cada) | Sub-abas limpas para os 6 módulos mantendo navbar principal inalterada | Modularização UI |
| `tests/test_unit_stats_metrics.py`, `test_integration_routes.py` | Expandidos (`235` linhas) | Casos exatos/degenerados, coordenadas Plotly JSON, Z-Score e integração dos 6 módulos | Testes |

---

## 8. Testes e Rastreabilidade

Comando executado após última edição de código: `.\venv\Scripts\python.exe -m unittest discover -s tests -v`.

| Indicador | Antes (Etapa 3) | Depois (Etapa 4) |
|---|---:|---:|
| Testes coletados | 31 | 33 |
| Testes aprovados | 31 | 33 |
| Testes reprovados | 0 | 0 |
| Testes ignorados | 0 | 0 |
| Erros | 0 | 0 |

Todos os 14 requisitos (`P1-DESCRITIVA-001..005`, `P1-ASSIMETRIA-001..004`, `P1-CV-001..002`, `P1-IQR-001..003`) foram atualizados em [02_MATRIZ_REQUISITOS.md](file:///c:/Users/maxim/OneDrive/Documentos/GitHub/NBAAnalytics/docs/auditoria/02_MATRIZ_REQUISITOS.md).

---

## 9. Pendências

* **Limitações científicas:** a KDE é aproximação contínua suavizada de contagens esportivas discretas; limiares de Bulmer (`0,5` / `1,0`) e de CV (`15%` / `30%`) permanecem heurísticos; e maior volume médio não mede eficiência ou defesa global.
* **Limitações computacionais:** testes de interface executados via HTTP (`app.test_client()`) e inspeção estrutural do JSON Plotly no servidor (validação interativa em navegador real prevista para Etapa 7/8).
* **Próximas etapas (não antecipadas):** Etapa 5 (revisão/correção dos algoritmos de clustering do Projeto 2), Etapa 6 (interpretação científica comparativa do Projeto 2), Etapa 7 (KaTeX global, PT-BR e inspeção em navegador) e Etapa 8 (auditoria final e documentação/deploy).
