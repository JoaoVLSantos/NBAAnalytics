# NBAAnalytics — Análise Estatística, Clustering e Feature Selection da NBA

Aplicação web acadêmica desenvolvida em **Python** e **Flask** para a disciplina de **Laboratório de Ciência de Dados (UFAPE — 2026.2)**, integrando em um único relatório interativo, auditável e reproduzível os **Projetos 1, 2 e 3**.

---

## Demonstração e Repositório

* **Aplicação pública (Vercel):** [https://nba-analytics-sooty.vercel.app/](https://nba-analytics-sooty.vercel.app/)  
  *Nota de implantação:* a URL pública atual corresponde à versão publicada anteriormente no GitHub com os **Projetos 1 e 2**. O **Projeto 3 (*Feature Selection*)** está concluído e auditado localmente na branch `Projeto_3`, aguardando autorização para `commit`/`merge`/publicação.
* **Repositório GitHub:** [https://github.com/JoaoVLSantos/NBAAnalytics](https://github.com/JoaoVLSantos/NBAAnalytics)

---

## Objetivos dos Três Projetos

1. **Projeto 1 — Auditoria de Dados, Outliers e Estatística Descritiva:** caracterizar a qualidade do dataset, auditar escalas percentuais e mecanismos de dados ausentes, comparar detectores univariados (1D) e multivariados (7D) de outliers sem remoção cega de extremos legítimos e contrastar distribuições por equipe nas sete métricas principais (`PTS`, `REB`, `AST`, `STL`, `BLK`, `PF`, `FG3M`).
2. **Projeto 2 — Aprendizado Não Supervisionado (*Clustering*):** aplicar e comparar cinco algoritmos (`K-Means`, `Hierárquico`, `DBSCAN`, `GMM` e `Espectral`) sobre as sete métricas padronizadas no nível equipe-partida (Partes 1 e 2) e no nível de perfis médios das 30 franquias (Parte 3), com avaliação estrutural, entropia posterior, ARI e síntese teórica.
3. **Projeto 3 — *Feature Selection* (Seleção de Atributos):** implementar sete técnicas independentes (`Pearson`, `Spearman`, `Significância OLS`, `VIF`, `Mutual Information`, `Random Forest` e `LASSO`), Ranking Híbrido interativo por média de postos, avaliação dos `12` diagnósticos obrigatórios, análise de estabilidade temporal e fundamentação matemática para seleção causal por time e variável-alvo.

---

## Dataset Utilizado

* **Fonte e abrangência:** box scores equipe-partida da temporada regular da NBA (`2025-10-21` a `2026-03-29`, temporada parcial sem *playoffs*).
* **Dimensões verificadas:**
  * Bruto (`data/raw/stats_times_regular_final - stats_times_regular_final.csv`): **`2.238 × 28`**.
  * Tratado (`data/processed/nba_cleaned.csv`): **`2.238 × 29`** (`1.119` partidas únicas · `30` franquias · `74–76` jogos por equipe · `0` valores ausentes e `0` duplicatas).
* **Registro factual:** a coluna `PLUS_MINUS` mencionada em ilustração do enunciado do Projeto 3 não existe nos arquivos oficiais desta base, não sendo fabricada sinteticamente.

---

## Funcionalidades Implementadas

* **Projeto 1 ([`/`](routes/overview.py), [`/qualidade`](routes/quality.py), [`/outliers`](routes/outliers.py), [`/descritiva`](routes/descriptive.py), [`/teoria`](routes/theory.py)):** dicionário completo (`29` colunas), normalização de escalas (`7.452` correções verificadas), 4 testes de dados ausentes (`Não aplicável` na base real + simulações MCAR/MAR), detectores 1D e 7D sem PyOD (`IQR`, `Z-Score`, `MAD`, `Grubbs`, `ECOD`, `K-NN`, `DBSCAN`, `LOF`) e 6 módulos de estatística descritiva.
* **Projeto 2 ([`/projeto2`](routes/projeto2.py)):** Partes 1 (`K-Means`, $K \in \{2,3,4\}$), 2 (`Hierárquico`, `DBSCAN`, `GMM`, `Spectral`), 3 (`30` franquias), matriz comparativa ARI e respostas às perguntas norteadoras.
* **Projeto 3 ([`/projeto3`](routes/projeto3.py)):**
  * Seletores compartilhados para **30 equipes**, **18 alvos quantitativos** (mantendo os `7` alvos P1/P2 em destaque), **2 escopos** (**Temporal pré-jogo** como principal vs. **Contemporâneo** retrospectivo explícito), **3 transformações causais** (`MA5`, `Lag 1`, `MA3`) + contexto pré-jogo (`IS_HOME`, `REST_DAYS`, `W_PCT_HIST`, histórico do alvo sem duplicação) e **2 universos** (`parcimonioso` e `amplo`).
  * **Sete métodos independentes:** Pearson (`|r|`), Spearman (`|rho|` com empates exatos), Significância OLS via SVD (`HC3` principal + `Clássico` + `HAC Bartlett` + `BH`/`Holm`), VIF pré/pós-poda com representação `∞` sem JSON inválido, Mutual Information (`nats` + sensibilidade $k$), Random Forest (`MDI` conservador + *Permutation Importance* sob demanda) e LASSO (`GridSearchCV` temporal envolvendo `Pipeline(StandardScaler, Lasso)`).
  * **Ranking Híbrido e Diagnósticos:** agregação por média de postos em universo comum $\mathcal{U}$ com seleção interativa de métodos (`VIF` opcional desligado por padrão), recortes visuais `Top 3 / 5 / 10 / Todos` sem refit, concordância (`Spearman`, `Kendall`, `Jaccard`), estabilidade nos `3` folds expansivos, comparação Ridge intra-folds (`Baselines` vs. `Completo` vs. `Top K`), painel dos **12 diagnósticos obrigatórios** (`basic` rápido vs. `advanced` sob demanda) e fundamentação teórica em **KaTeX**.

---

## Tecnologias e Arquitetura

* **Backend:** Python `3.13.2` (compatível `3.10+`), Flask `3.1.3`, pandas `2.3.3`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`.
* **Visualização e UI:** Plotly (`5.24.1` Python / `2.27.0` JS), Bootstrap `5.3.3`, Bootstrap Icons `1.11.3`, KaTeX `0.16.11`.
* **Hospedagem alvo:** Vercel Serverless (`vercel.json` + `.vercelignore`; `statsmodels` permanece fora de produção, restrito apenas à validação cruzada offline).

```text
NBAAnalytics/
├── app.py                              # Application Factory Flask e filtros PT-BR (`num`, `p3_num`, `p3_pval`)
├── requirements.txt                    # Dependências estritas de produção (6 pacotes diretos)
├── vercel.json / .vercelignore         # Empacotamento serverless (exclui tests/, docs/, venv/)
├── data/
│   ├── raw/                            # Base bruta original preservada (2.238 × 28)
│   └── processed/nba_cleaned.csv       # Base tratada (2.238 × 29)
├── routes/                             # overview, quality, outliers, descriptive, projeto2, projeto3, p3_helpers, theory
├── src/
│   ├── data_* / methods/ / clustering/ # Núcleos dos Projetos 1 e 2 preservados
│   ├── feature_selection/              # Núcleo modular do P3 (preparo causal, leakage, 7 métodos, híbrido, estabilidade, diagnósticos, service)
│   └── visualization/                  # plotly_theme, gráficos P1/P2 e fs_charts, fs_companion_charts, fs_hybrid_charts
├── templates/ & static/                # Jinja2 dark theme + projeto3/ + CSS/JS modular
└── tests/                              # 15 arquivos unittest (9 P1/P2 + 5 unitários P3 + 1 integração web/AST P3)
```

---

## Instalação e Execução Local

### Requisitos
Python **3.10+** (validado em **Python 3.13.2**; runtime padrão Vercel suportado `3.12`/`3.13`).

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

Acesse **http://127.0.0.1:5000**. Para alterar a porta: `$env:PORT = "8080"; python app.py` (PowerShell) ou `PORT=8080 python app.py` (Linux/macOS).

---

## Execução dos Testes

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

* **Última execução integral (`P3-E08-A`):** **`97/97` testes aprovados (`425,563 s`, `0` falhas)** — `49` dos Projetos 1 e 2 + `43` unitários do Projeto 3 + `5` de integração web/UI/AST (`test_integration_projeto3.py`).
* **Validação em ambiente virtual limpo (`requirements.txt` isolado na `P3-E08-B`):** **`17/17` testes de integração e UI aprovados (`42,365 s`)** (`test_integration_routes`, `test_ui_and_math` e `test_integration_projeto3`), além de `pip check` limpo e `24` verificações HTTP via `test_client()`.

---

## Principais Rotas

| Projeto | Rotas | Descrição |
|---|---|---|
| **Início / P1** | `/`, `/qualidade`, `/outliers`, `/descritiva`, `/teoria` | Visão geral, auditoria de dados/missing, detectores 1D/7D, descritiva em 6 módulos e fundamentação P1 |
| **Projeto 2** | `/projeto2`, `/projeto2/parte1`, `/projeto2/parte2`, `/projeto2/parte3`, `/projeto2/comparacao`, `/projeto2/teoria` | K-Means, algoritmos avançados, 30 franquias, comparativo ARI e base teórica P2 |
| **Projeto 3** | `/projeto3`, `/projeto3/preparacao`, `/projeto3/metodo/<slug>`, `/projeto3/hibrido`, `/projeto3/diagnosticos`, `/projeto3/teoria` | Visão geral, causalidade/partição, 7 métodos (`pearson`, `spearman`, `significancia`, `vif`, `mutual-information`, `random-forest`, `lasso`), Ranking Híbrido/Estabilidade, 12 diagnósticos e teoria KaTeX |

---

## Metodologia e Limitações Científicas

* **Prevenção de *Data Leakage*:** defasagens (`Lag 1`, `MA3`, `MA5`) calculadas estritamente dentro de cada franquia para jogos anteriores ($s < t$); `StandardScaler` e seleção de hiperparâmetros do LASSO encapsulados em `GridSearchCV` dentro dos folds de desenvolvimento; conjunto de teste reservado (`20%` via `ROUND_HALF_UP`) isolado das rotas web (validado por AST).
* **Escopo Temporal vs. Contemporâneo:** no Escopo Contemporâneo (Escopo A), ajustes elevados (`R² > 0,99` mesmo após poda direta em `PTS`) refletem reconstrução multiplicativa no mesmo jogo ($\text{PTS} \approx 2\,\text{FGA}\cdot\text{FG\_PCT} + \dots$), rotulada explicitamente como análise retrospectiva. No Escopo Temporal principal (Escopo B), o poder preditivo fora da amostra com `n = 74–76` jogos por time é limitado (`962/1.620` combinações LASSO em configurações temporais parcimoniosas zeram todos os coeficientes e os valores médios de $R^2$ de validação na avaliação Ridge são tipicamente negativos).
* **Limitações operacionais:** janela parcial de temporada única (`out/2025–mar/2026`), ausência de contexto pré-jogo de lesões/escalações/`PLUS_MINUS` e dependência de confirmação remota do tamanho dos pacotes Linux (`manylinux`) frente ao manifesto atual de [vercel.json](vercel.json) antes da promoção pública do Projeto 3.
* **Documentação de auditoria (`docs/`):** relatórios de etapas, matriz acadêmica e pareceres finais são mantidos localmente fora do empacotamento público via `.gitignore` e `.vercelignore`.
