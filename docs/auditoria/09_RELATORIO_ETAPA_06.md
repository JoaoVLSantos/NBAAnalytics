# Relatório Científico — Etapa 6/8 (`COR-P2-INT-001`)

**Projeto:** NBAAnalytics — UFAPE (Laboratório de Ciência de Dados)  
**Escopo da Etapa 6:** Revisão científica das interpretações dinâmicas, análise comparativa multidimensional, respostas às 6 perguntas norteadoras e conclusões do Projeto 2.  
**Convenção de modularização:** Todos os arquivos do repositório possuem `<= 431` linhas (abaixo do limite de 500 linhas).

---

## 1. Resumo Executivo

* **Problemas identificados na auditoria inicial:** Uso de expressão categórica `"Melhor Global (100%)"` apesar de divergência entre Silhouette, Davies-Bouldin e Calinski-Harabasz; ausência de decomposição do Silhouette por observação ($s_i < 0$); ausência de reprodução literal completa das 6 perguntas do enunciado e de resposta em 6 dimensões estruturadas; caracterização simples de proximidade ao perfil médio sem $M_k = \max_j |c_{kj}|$; ausência de $D_{TV}(P,Q)$, concordância ARI, entropia posterior $H_i$ do GMM e integração explícita com dispersão (CV%, IQR) e outliers do Projeto 1.
* **Correções realizadas:** Modularização da camada interpretativa em `interpretation.py`, `integration.py`, `questions.py` e `conclusions.py`; substituição integral de inferências inválidas (produção vs. eficiência/ritmo, faltas vs. qualidade defensiva, causalidade vs. correlação); inclusão de análises complementares reativas a filtros e explicitação das 14 limitações metodológicas.
* **Situação final:** 42 testes automatizados aprovados após ajuste final da interface, cobrindo casos reais, sintéticos, degenerados e todas as rotas do Projeto 1 e Projeto 2.

---

## 2. Revisão Científica e Limites de Inferência

* **Unidade de análise:** Partes 1 e 2 tratam exclusivamente de **observações equipe-partida**; Parte 3 trata de **equipes (30 franquias)** agregadas pela média sazonal das 7 variáveis.
* **Produção vs. Eficiência/Ritmo:** PTS, AST e FG3M expressam volume médio observado no recorte, sem incorporar métricas de posse (pace) ou aproveitamento (eFG%/TS%); afirmações de "alto ritmo", "eficiência" ou "defesa superior" foram removidas. `PF` passa a indicar estritamente frequência média de faltas.
* **Superioridade estatística:** Substituída a expressão `"Melhor Global"` por `"Maior Silhouette entre partições de cobertura completa (100%)"`. Resultados degenerados (`0` ou `1` cluster no DBSCAN) exibem aviso e explicação legítima sem conclusões artificiais de clusters inexistentes.

---

## 3. Comparação Real dos Algoritmos e Divergências (`K=3`, `ε=1,8`, `minPts=3`)

* **Observações equipe-partida (`BOS, LAL, GSW`, N = 223):** K-Means obteve maior Silhouette entre partições de cobertura 100% (`0,1629`; DB `1,7650`; CH `48,90`), com `5/223` (`2,2%`) observações apresentando $s_i < 0$ (`Cluster 1`: `0,1541`; `Cluster 2`: `0,1514`; `Cluster 3`: `0,1783`). DBSCAN agrupou `188/223` (`84,3%` de cobertura, `35` ruídos `-1`) com `Silhouette = 0,2636` restrito ao subconjunto agrupado.
* **Equipes agregadas (30 franquias, N = 30):**
  * **Hierárquico (Ward):** `Silhouette = 0,1765`, `DB = 1,5900`, `CH = 6,83` (cobertura 100%).
  * **K-Means:** `Silhouette = 0,1714`, `DB = 1,5407` (**menor DB**), `CH = 7,70` (**maior CH**, cobertura 100%).
  * **Spectral (`k-NN=10`):** `Silhouette = 0,1688`, `DB = 1,5575`, `CH = 7,61` (cobertura 100%).
  * **GMM (`full`, $p=107 \ge 30$):** `Silhouette = 0,1680`, `DB = 1,5575`, `CH = 6,99` (complexidade nominal elevada e risco de sobreajuste; em `spherical`, $p=26 < 30$ apresenta menor BIC = `643,86`, entropia normalizada média $H_{\text{norm}} = 0,1114$, probabilidade máxima média `0,9593` e apenas `1/30` = `3,3%` abaixo do corte exploratório `0,70`).
  * **DBSCAN:** `12/30` agrupados (`40,0%` de cobertura, `18` ruídos, `Silhouette = 0,2957` avaliado somente nos 12 agrupados); com `min_samples = 4`, forma `0/30` (`0,0%`), demonstrando sensibilidade à densidade em $N=30$.
* **Concordância ARI no subconjunto comum não-ruído:** Em Partidas (`188/223`): K-Means × Hierárquico = `0,4935`, K-Means × DBSCAN = `0,0071`. Em Equipes (`12/30`): K-Means × Hierárquico = `0,3803`, K-Means × DBSCAN = `0,2834`.

---

## 4. Caracterização, $D_{TV}$, Perguntas Norteadoras e Integração Projeto 1

* **Liderança e Proximidade (`BOS, LAL, GSW`, K-Means `K=3`):** `Cluster 1` concentra lideranças em PTS (`128,55`), AST (`31,86`), STL (`9,71`), PF (`19,75`) e FG3M (`17,83`); `Cluster 2` lidera REB (`49,23`) e BLK (`6,42`); `Cluster 3` está mais próximo da origem padronizada ($B_k = 1,3011$), sem configurar equilíbrio tático em todas as dimensões.
* **Similaridade $D_{TV}(P, Q)$ (`BOS, LAL, GSW`):** `GSW × LAL = 0,1939` (`80,6%`), `BOS × GSW = 0,3405` (`65,9%`), `BOS × LAL = 0,3514` (`64,9%`).
* **As 6 perguntas literais (`Projeto 2.pdf`):** Todas reproduzidas literalmente com resposta direta, evidência, interpretação, contextualização, limitação, configuração e universo dinâmicos (`BOS, LAL, GSW` K-Means `K=3`: Pearson $r(\text{PTS}, \text{AST}) = 0,6287$, Spearman $\rho = 0,6158$; liga completa `N=2238`: $r = 0,6456, \rho = 0,6363$).
* **Integração Projeto 1 (Parte 3, GMM `spherical`, $N=30$):** Equipes no mesmo agrupamento exibem regularidade distinta em PTS (ex.: `SAS` com `CV=9,79%` e `IQR=14,75` vs. `NYK` com `CV=12,12%` e `IQR=21,00` no Cluster 1; `MEM` `CV=8,97%` vs. `TOR` `12,28%` no Cluster 2). Quadrante REB ≥ média e PTS < média por franquia: `BOS, DAL, HOU, POR`.
* **Evolução Temporal:** Janela `2025-10` a `2026-03` (`6` meses). Na Parte 3, os clusters são fixos na temporada completa e o gráfico acompanha a média mensal ponderada por observações equipe-partida dos times de cada cluster.

---

## 5. Arquivos Criados/Modificados e Verificação por Testes

| Arquivo | Papel na Etapa 6 | Requisito |
|---|---|---|
| `src/clustering/interpretation.py` | Silhouette por observação, ruído (-1), $D_{TV}$, Pearson/Spearman, entropia $H_i$ GMM | `P2-INTERP-001`, `P2-DBSCAN-001` |
| `src/clustering/integration.py` | Integração Projeto 1 (CV/IQR/outliers), matriz ARI e metodologia temporal | `P2-EQUIPES-001`, `P2-COMPARACAO-001` |
| `src/clustering/questions.py` | Motor das 6 perguntas literais estruturadas do enunciado | `P2-INTERP-001` |
| `src/clustering/conclusions.py` | Conclusões por algoritmo/parte + síntese em 10 pontos e 14 limitações | `P2-INTERP-001`, `P2-COMPARACAO-001` |
| `src/clustering/theory.py` | Revisão teórica (sem ótimo global), etapas, pressupostos e referências | `P2-TEORIA-001`, `P2-TEORIA-002` |
| `src/clustering/profiling.py`, `comparison.py`, `service.py`, `__init__.py` | Adição de $M_k$, medianas, divergências e orquestração completa | `P2-KMEANS-006`, `P2-INTERP-001` |
| `src/visualization/clustering_charts.py`, `clustering_comparison_charts.py` | Gráficos complementares PTS×AST / REB×PTS e hover temporal ponderado | `P2-KMEANS-008`, `P2-EQUIPES-001` |
| `routes/projeto2.py`, `templates/projeto2/*.html`, `templates/components/*.html` | Exposição das conclusões, ARI, diagnósticos e perguntas estruturadas | `P2-INTERP-001`, `P2-COMPARACAO-001` |
| `tests/test_unit_clustering_interpretation.py`, `tests/test_integration_routes.py` | Testes unitários e HTTP cobrindo todos os cenários interpretativos | `GERAL-005`, `P2-INTERP-001` |

| Indicador (Suíte Automatizada) | Etapa 5 (Antes) | Etapa 6 (Depois) |
|---|---:|---:|
| Testes coletados | 38 | **42** |
| Testes aprovados | 38 | **42** |
| Falhas / Erros / Ignorados | 0 | **0** |

**Pendências reservadas para as próximas etapas:**
* **Etapa 7:** Renderização KaTeX das fórmulas matemáticas, revisão linguística PT-BR global, formatação residual em `outliers.html` e validação interativa em navegador real (`GERAL-003`, `GERAL-004`, `GERAL-006`, `GERAL-007`).
* **Etapa 8:** Atualização final do `README.md`, auditoria final de limites Vercel (`requirements.txt` / `vercel.json`) e encerramento (`GERAL-005`).
