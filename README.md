# NBAAnalytics — Sistema Interativo de Análise Estatística e Clustering da NBA

Sistema web acadêmico desenvolvido em **Python** e **Flask** para atender integralmente aos **Projetos 1 e 2** da disciplina de **Laboratório de Ciência de Dados (2026.2)** da **Universidade Federal do Agreste de Pernambuco (UFAPE)**, substituindo relatórios estáticos por uma aplicação interativa, auditável e reproduzível.

---

## Demonstração e Repositório

* **Aplicação pública (Vercel):** [https://nba-analytics-sooty.vercel.app/](https://nba-analytics-sooty.vercel.app/)  
  *Situação observada na auditoria final:* a URL pública responde com HTTP 200 nos endpoints principais com KaTeX `0.16.11` ativo (deploy referente à revisão anterior no GitHub); os ajustes pontuais realizados na Etapa 8 (`PCT_TOLERANCE = 0,002`, guarda de `CV%` negativo, responsividade de badge k-NN no mobile e documentação final) aguardam commit/push autorizado para atualização da produção.
* **Repositório GitHub:** [https://github.com/JoaoVLSantos/NBAAnalytics](https://github.com/JoaoVLSantos/NBAAnalytics)

---

## Visão Geral dos Projetos Implementados

### Projeto 1 — Auditoria de Dados, Outliers e Estatística Descritiva
1. **Caracterização, Dicionário e Qualidade ([`/`](routes/overview.py), [`/qualidade`](routes/quality.py)):**
   * Base oficial de box scores equipe-partida da temporada regular da NBA (`2 238` observações × `29` colunas tratadas; `1 119` jogos únicos; `30` franquias; período observado **`2025-10-21` a `2026-03-29`**).
   * Dicionário completo com nome original, sigla preservada, rótulo em português brasileiro, tipo estatístico, `dtype` computacional, unidade de medida, domínio esperado, papel analítico e prevenção de *data leakage*.
   * Conversão explícita de `GAME_DATE` para `datetime64[ns]` com ordenação cronológica e auditoria de datas inválidas; parser defensivo de `WL` para `Int64` categórico binário (`1 = vitória`, `0 = derrota`); validação de 9 regras esportivas de domínio e correção auditada de escalas percentuais (`W_PCT`, `FG_PCT`, `FG3_PCT`, `FT_PCT`, totalizando `7 452` escalas `×1 000` corrigidas com erro máximo observado `0,0005` contra `num/den`, sob `PCT_TOLERANCE = 0,002`).
   * **Valores ausentes:** a base tratada real possui `0` ausências (`100,00 %` de completude), fazendo com que os 4 testes retornem estado explícito **`Não aplicável`** (nunca `p = 1,0` sintético). Cenários didáticos simulados (**MCAR** e **MAR**) demonstram o comportamento do **Teste de Little (1988, EM iterativo)**, aproximação metodológica de **Jamshidian & Jalal (2010, Hawkins + Anderson-Darling)**, **Listing & Schlittgen (1998, Welch + Bonferroni + Mann-Whitney)** e **Regressão Logística de Fairclough (2002)**.
2. **Detecção de Outliers e Anomalias ([`/outliers`](routes/outliers.py)):**
   * Tabela geral nas `29` colunas com contagens exatas no bruto e por método 1D, além da separação explícita entre **Escopo Univariado (1D)** (`IQR 1,5`, `IQR Extremo 3,0`, `Z-Score 3σ`, `Z-Score Modificado MAD`, `Grubbs clássico + remoção sequencial`, `ECOD 1D`, `K-NN 1D`, `DBSCAN 1D`, `LOF 1D`) e **Escopo Multivariado (7D)** (`ECOD 7D`, `K-NN 7D`, `DBSCAN 7D`, `LOF 7D`) sem dependência de PyOD.
   * Identificação rastreável por `GAME_ID` e `TEAM_ID`, matriz de concordância **Jaccard** e distinção clara entre erro de dados, outlier estatístico e ruído de densidade.
3. **Estatística Descritiva Comparativa em 6 Módulos ([`/descritiva`](routes/descriptive.py)):**
   * **Univariada & Boxplot Completo:** média, mediana, todas as modas (`PTS` trimodal), mínimo, máximo, amplitude, variância/desvio padrão amostrais (`ddof = 1`), quartis por interpolação linear (Hyndman & Fan tipo 7) e Boxplot contendo todos os 9 elementos obrigatórios + diferenciação entre cercas teóricas e bigodes observados.
   * **Comparação & Z-Score, Assimetria (`G₁`), CV% e IQR:** gráficos comparativos em escala original vs. Z-Score com população de referência comum, histograma em densidade + curva KDE (Scott), quadros-resumo `7 variáveis × equipes`, guarda contra CV negativo (`mean <= 0`), razão robusta $D_R = (\text{IQR}/\text{Md})\times 100$ e análise de sensibilidade temporária sem outliers.

### Projeto 2 — Aprendizado Não Supervisionado e Clustering ([`/projeto2`](routes/projeto2.py))
* **Variáveis obrigatórias (7D):** `PTS`, `REB`, `AST`, `STL`, `BLK`, `PF` e `FG3M`, padronizadas com `StandardScaler` (`ddof = 0`).
* **Parte 1 (`K-Means`, `/projeto2/parte1`):** partições $K \in \{2, 3, 4\}$ (`k-means++`, `n_init = 10`, `random_state = 42`) sobre observações equipe-partida das equipes selecionadas (padrão `BOS, LAL, GSW`), justificativa dos hiperparâmetros, lideranças independentes por variável, proximidade à origem padronizada ($B_k$ e $M_k$), os 7 gráficos obrigatórios (incluindo Scatter `X × Y` ou projeção visual PCA 2D e timeline cronológica) e escolha baseada em Silhouette, Davies-Bouldin, Calinski-Harabasz e inércia (WCSS).
* **Parte 2 (`Hierarchical`, `DBSCAN`, `GMM`, `Spectral`, `/projeto2/parte2`):** sub-abas independentes com ajuste interativo de linkage/métrica (+ dendrograma), $\varepsilon$ e $\text{minPts}$ (com cobertura %, core/borda/ruído explicitados), covariâncias `full`/`tied`/`diag`/`spherical` (AIC, BIC, parâmetros livres $p$ e entropia posterior $H_i$) e afinidade espectral `nearest_neighbors`/`rbf`.
* **Parte 3 (30 Equipes, `/projeto2/parte3`):** mudança de unidade amostral agregando médias no período observado antes da padronização Z-Score ($N = 30$), contraste com dispersão intra-equipe (`CV%`/`IQR` do Projeto 1) e evolução temporal ponderada sobre grupos fixos.
* **Comparação, Perguntas Norteadoras e Base Teórica (`/projeto2/comparacao`, `/projeto2/teoria`):** confronta os 5 algoritmos nos dois níveis sem eleger partições parciais do DBSCAN como vencedoras sobre partições 100%, calcula concordância ARI no subconjunto comum, responde dinamicamente às 6 perguntas literais do enunciado e apresenta formulação matemática via **KaTeX `0.16.11`**.

---

## Tecnologias Utilizadas

* **Backend e Dados:** Python `3.13`, Flask `3.1.3`, pandas `2.3.3`, NumPy `2.5.x`, SciPy `1.18.1`, scikit-learn `1.9+` (sem PyOD em produção).
* **Visualização e Interface:** Plotly (`5.24.1` servidor / `plotly-2.27.0` cliente), Bootstrap `5.3.3`, Bootstrap Icons `1.11.3`, KaTeX `0.16.11`.
* **Hospedagem e Qualidade:** Vercel (`@vercel/python`, serverless), suíte `unittest` + validação em navegador real via Edge Headless CDP.

---

## Estrutura do Repositório

```text
NBAAnalytics/
├── app.py                              # Application Factory Flask e filtro numérico PT-BR (`| num`)
├── requirements.txt                    # Dependências enxutas de produção (~1,34 MB app + libs padrão)
├── vercel.json                         # Manifesto Serverless Vercel (`includeFiles`: data, src, routes, templates, static)
├── data/
│   ├── raw/                            # Dataset bruto preservado (2 238 × 28)
│   └── processed/nba_cleaned.csv       # Base tratada gerada pelo pipeline (2 238 × 29)
├── routes/                             # Endpoints Flask (`overview`, `quality`, `outliers`, `descriptive`, `projeto2`, `theory`)
├── src/
│   ├── data_schema.py, data_cleaning.py, data_audit.py, data_prep.py, data_store.py
│   ├── missing_analysis.py, outlier_detection.py, outlier_service.py
│   ├── stats_metrics.py, stats_comparative.py, stats_synthesis.py, descriptive_service.py
│   ├── methods/                        # Little (EM), Jamshidian-Jalal, Listing-Schlittgen, Fairclough, IQR, Z-Score, Grubbs, ECOD, K-NN, DBSCAN, LOF
│   ├── clustering/                     # preprocessing, registry, algorithms, metrics, profiling, comparison, interpretation, integration, questions, conclusions, theory, service
│   └── visualization/                  # plotly_theme, outlier_charts, descriptive_charts, clustering_charts, clustering_comparison_charts
├── templates/                          # Base Jinja2 + KaTeX, páginas P1/P2 e parciais em `components/`
├── static/                             # CSS responsivo escuro e JS (`charts.js` + `renderMath`)
└── tests/                              # 9 módulos unittest (unitários, integração HTTP, científicos e UI/KaTeX)
```

---

## Instalação e Execução Local

### Requisitos
Python **3.10+** (validado em **Python 3.13.2**).

### Windows (PowerShell)
```powershell
git clone https://github.com/JoaoVLSantos/NBAAnalytics.git
cd NBAAnalytics
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### Linux / macOS
```bash
git clone https://github.com/JoaoVLSantos/NBAAnalytics.git
cd NBAAnalytics
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Acesse **http://127.0.0.1:5000** no navegador. Para alterar a porta: `$env:PORT = "8080"; python app.py` (PowerShell) ou `PORT=8080 python app.py` (Linux/macOS).

---

## Testes Automatizados

Execute toda a suíte com:
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```
* **Resultado verificado na Etapa 8 (14/12/2026):** **49 testes aprovados**, `0` falhas, `0` erros e `0` ignorados, cobrindo pré-processamento, tolerância de escalas, métodos de missing (incluindo calibração multi-semente), detectores de outliers e comparação ECOD, estatística descritiva (com referência manual e guarda contra CV negativo), os 5 algoritmos e casos degenerados do Projeto 2, interpretações científicas, rotas HTTP e renderização KaTeX/UI/PT-BR.

---

## Metodologia, Limitações e Hospedagem

* **Decisões metodológicas:** preservação das siglas oficiais da NBA associadas a rótulos em PT-BR; variância amostral (`ddof = 1`) e quartis lineares (tipo 7) na estatística descritiva vs. `StandardScaler` (`ddof = 0`) no clustering; seleção padrão de `BOS, LAL, GSW` editável nas Partes 1 e 2; hiperparâmetros unificados para DBSCAN (`ε = 1,8`, `minPts = 3`) entre páginas; seleção de destaque no comparativo condicionada a partições de cobertura 100%.
* **Limitações relevantes:** ausência de métricas de ritmo (*pace*), eficiência por posse (*eFG%*, *TS%*, *ORtg*) e contexto tático externo (os clusters capturam volume estatístico observado no período `2025-10-21` a `2026-03-29`, não causalidade nem qualidade absoluta); `jamshidian_jalal_test` atua como aproximação computacional via imputação única EM + Hawkins + permutação Anderson-Darling (apresentando rejeição inflacionada em contagens discretas sob MCAR e baixa sensibilidade a deslocamentos puros de média); Partes 3 (`N = 30`) sofre dependência de amostra reduzida para modelos covariância `full` ($p = 107 > 30$).
* **Vercel Serverless:** [vercel.json](vercel.json) publica `app.py` via `@vercel/python` com pacote de código + dados aproximado de **~1,34 MB** (excluindo `tests/`, `docs/` e ambientes virtuais via [.vercelignore](.vercelignore)).

---

## Referências Bibliográficas

* **Missing Values:** Little (1988), *JASA* 83(404); Jamshidian & Jalal (2010), *Psychometrika* 75(4) & Hawkins (1981), *Technometrics* 23(1); Listing & Schlittgen (1998), *Biometrical Journal* 40(8); Fairclough (2002), Chapman & Hall/CRC.
* **Outliers e Descritiva:** Tukey (1977) (*Exploratory Data Analysis*); Grubbs (1950); Iglewicz & Hoaglin (1993); Li et al. (2022) (*ECOD*, IEEE TKDE); Ramaswamy et al. (2000) (*K-NN*); Ester et al. (1996) (*DBSCAN*); Breunig et al. (2000) (*LOF*); Hyndman & Fan (1996); Bulmer (1979).
* **Clustering e Métricas:** MacQueen (1967); Lloyd (1982); Arthur & Vassilvitskii (2007); Ward (1963); Dempster, Laird & Rubin (1977); Ng, Jordan & Weiss (2001); von Luxburg (2007); Rousseeuw (1987); Davies & Bouldin (1979); Caliński & Harabasz (1974); Hubert & Arabie (1985).
* **Documentação de Auditoria (local / `.gitignore`):** relatórios detalhados, matriz acadêmica de requisitos, parecer final e evidências de navegador estão mantidos localmente em `docs/auditoria/`.
