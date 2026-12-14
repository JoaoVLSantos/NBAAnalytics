# Relatório Técnico e Visual — Etapa 7/8 (`GERAL-003`, `GERAL-004`, `GERAL-006`, `GERAL-007`)

**Projeto:** NBAAnalytics — UFAPE (Laboratório de Ciência de Dados)  
**Escopo da Etapa 7:** Renderização matemática global (KaTeX), revisão linguística PT-BR e terminológica, padronização visual de tabelas e gráficos Plotly, acessibilidade/responsividade e validação em navegador real.  
**Convenção de modularização:** Todos os arquivos do repositório possuem `<= 447` linhas (abaixo do limite de 500 linhas).

---

## 1. Resumo Executivo

* **Achados da auditoria de interface:** Expressões LaTeX em texto corrido/fórmulas apareciam em código bruto ou subscritos em `<code>` (`P2-TEORIA-001`, `P2-TEORIA-002`); mistura pontual de termos PT-PT (`registos`, `ficheiro`, `deteção`, `equipas`, `triplos`, `em falta`) e rótulos `N/A`/`N/D`; formatação inconsistente em `_outlier_records.html` (valores numéricos crus) e `_clustering_questions.html` (`GAME_ID`/`TEAM_ID` formatados com casas decimais via `num(2)`); ausência de navegador real na validação JS/Plotly; legendas Plotly configuradas em `y=1.02` colidindo visualmente com títulos em gráficos de densidade (`KDE`), dispersão multicluster e comparação dos 5 algoritmos; transformação automática para maiúsculas em `ε` (`DBSCAN E`) e `3σ` (`3Σ`) e requisição `GET /favicon.ico` retornando HTTP 404.
* **Correções executadas:** Integração centralizada do KaTeX `0.16.11` com função idempotente `renderMath(root)` em `static/js/charts.js` e re-renderização dinâmica em `<details>`; substituição segura de LaTeX bruto com `\lt`/`\le`/`\ge`/`\ne` sob autoescape Jinja2; padronização integral PT-BR e de tabelas; classe CSS `.symbol-exact` para símbolos gregos; deslocamento da legenda Plotly horizontal para `y=-0,24` (`yanchor="top"`) com `automargin=True`; favicon SVG inline; skip-link, `:focus-visible`, tecla `Escape` em dropdowns, indicador de carregamento sem porcentagem fictícia e regras responsivas mobile.
* **Situação final:** **47 testes automatizados aprovados** (`0` falhas, `0` erros), além de validação bem-sucedida em **Edge headless via CDP** contra servidor Flask local em **14 cenários**, **3 viewports adicionais** (`1920x1080`, `1024x768`, `768x1024`) e fluxos interativos, com `0` erros de console, `0` falhas de rede e `0` erros `.katex-error`.

---

## 2. Integração Matemática Global (KaTeX `0.16.11`)

* **Carregamento centralizado (`templates/base.html`):** CSS (`katex.min.css`) no `<head>` e scripts síncronos `katex.min.js` + `auto-render.min.js` imediatamente antes de `static/js/charts.js` e dos blocos `{% block scripts %}`. Nenhum MathJax foi incluído.
* **Função reutilizável (`static/js/charts.js`):** `renderMath(root = document.body)` com ordem prioritária de delimitadores (`$$...$$`, `\[...\]` em bloco; `\(...\)`, `$...$` inline), `throwOnError: false`, `trust: false`, `ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option", "select"]` e `ignoredClasses: ["js-plotly-plot", "katex-rendered"]`.
* **Conteúdo dinâmico e segurança:** Evento `toggle` em `<details>` dispara `renderMath(event.target)` e `Plotly.Plots.resize(...)`. Strings Python usam prefixo raw `r"\[...\]"` / `r"\(...\)"` e operadores `\lt`/`\le`/`\ge`/`\ne` para preservar o autoescape padrão do Jinja2 sem uso indiscriminado do filtro `| safe`.
* **Gráficos Plotly vs. HTML:** Rótulos simples dentro do SVG Plotly utilizam Unicode (`x̄`, `Q₁`, `Q₃`, `σ`, `G₁`), enquanto equações completas ficam nos blocos `.math-block` HTML próximos aos gráficos.

---

## 3. Acessibilidade, Navegação e Responsividade (`static/css/style.css`, `static/js/charts.js`)

* **Navbar principal:** Preservados exatamente os 3 itens raiz (`Início`, `Projeto 1`, `Projeto 2`), atributos `aria-haspopup="true"`/`aria-current="page"` e fechamento via clique externo ou tecla `Escape` com retorno de foco.
* **Acessibilidade e carregamento:** Adicionados `<html lang="pt-BR">`, skip-link `.skip-link` para `#main-content`, destaque `:focus-visible`, favicon SVG inline (eliminando 404 de `/favicon.ico`) e barra fixa `#app-loading-pill` (`role="status"`) exibida na submissão de formulários com desabilitação de botões para evitar duplo envio, sem barra de progresso fictícia.
* **Layout responsivo e fórmulas:** `.math-block` e `.katex-display` possuem `overflow-x: auto` para impedir quebra horizontal em telas estreitas; regras `@media (max-width: 767.98px)` ajustam padding, altura mínima de `.chart-container`/`.chart-box` (`340px`) e KPIs em `390x844` e `768x1024`.

---

## 4. Visualizações Plotly e Correções Detectadas na Auditoria Visual

| Módulo / Arquivo | Melhoria Aplicada |
|---|---|
| `src/visualization/plotly_theme.py` | `apply_standard_layout` move a legenda horizontal para abaixo do eixo X (`y=-0,24`, `yanchor="top"`, `x=0,5`, `xanchor="center"`), ajusta título no topo (`y=0,96`), amplia margens (`t=62, b=84`) e ativa `automargin=True` em ambos os eixos, eliminando colisões observadas inicialmente no KDE, Scatter e Comparação. |
| `src/visualization/clustering_charts.py` | Título do Radar Chart resumido para `"Radar Chart — Perfil Z-Score Linear (Origem 0σ)"` evitando corte lateral em colunas `col-lg-6`; datas formatadas via `YYYY-MM-DD`; suporte ao modo PCA 2D visual na Parte 1 (`templates/projeto2/parte1_kmeans.html`). |
| `src/visualization/clustering_comparison_charts.py` | Substituição de `"N/D"` por `"Indefinido"`, barra neutra `#64748b` quando Silhouette é nulo, título encurtado e `margin={"t": 78, "b": 88}` garantindo separação entre título principal, subtítulos dos painéis e legenda inferior. |
| `src/visualization/descriptive_charts.py`, `outlier_charts.py` | `cliponaxis=False` e `None` com texto explícito `"Não aplicável"` para métricas indefinidas em barras; tratamento seguro de assimetria `0.0` vs. `None`. |

---

## 5. Padronização Linguística (PT-BR) e Formatação de Tabelas

* **PT-BR e símbolos matemáticos:** Substituição de variantes lusitanas em schema, rotas e templates (`registos` → `registros`, `ficheiro` → `arquivo`, `deteção` → `detecção`, `Valores em Falta` → `Valores Ausentes`, `Triplos` → `Cestas de 3 Pontos`, `mando de campo` → `mando de quadra`); criação da classe `.symbol-exact` (`text-transform: none`) impedindo que `ε` e `σ` aparecessem como `E` e `Σ` em labels/cabeçalhos em caixa alta; textos de `<select>` ajustados (`"k = 1,5 (Tukey Moderado)"`, `"DBSCAN (Densidade + Ruído)"`) evitando truncamento visual.
* **Tabelas (`GERAL-004`):** `_outlier_records.html` passou a manter `GAME_ID`/`TEAM_ID` sem separador de milhar ou decimais, formatando estatísticas com `| num` e `score | num(4)`; `_clustering_questions.html` usa `num(0)` em `N_GAMES` e `num(2)` nas métricas; rótulos legados `N/A` e `N/D` foram padronizados para `"Não aplicável"` e `"Indefinido"`.

---

## 6. Validação em Navegador Real (Microsoft Edge Headless via CDP)

Execução realizada contra servidor Werkzeug local (`127.0.0.1:5057`) com inspeção automática do DOM (`.katex`, `.katex-error`, `.js-plotly-plot .main-svg`, `scrollWidth <= innerWidth`, regex de LaTeX bruto), console JS, falhas de rede HTTP >= 400 e capturas PNG inspecionadas em `docs/auditoria/evidencias/etapa07/`:

| Captura PNG | Rota / Cenário Validado | Viewport | `.katex` / Erros | Gráficos SVG | Overflow X | Console / Rede |
|---|---|---:|---:|---:|---|---|
| `01_home_desktop.png` | `/` | `1366x768` | `0 / 0` | `0` | Não (`1351/1366`) | `0` / `0` |
| `02_home_mobile.png` | `/` (Mobile) | `390x844` | `0 / 0` | `0` | Não (`390/390`) | `0` / `0` |
| `03_qualidade_mar.png` | `/qualidade?sim_mode=mar&variable=PTS` | `1366x768` | `0 / 0` | `3` | Não (`1351/1366`) | `0` / `0` |
| `04_outliers_7d.png` | `/outliers?scope=multivariate&team=ALL&method=ecod&vis_mode=pca` | `1366x768` | `0 / 0` | `6` | Não (`1351/1366`) | `0` / `0` |
| `05_desc_boxplot.png` | `/descritiva?tab=univariada&team=BOS&variable=PTS` | `1366x768` | `8 / 0` | `3` | Não (`1351/1366`) | `0` / `0` |
| `06_desc_kde.png` | `/descritiva?tab=assimetria&team=BOS&variable=PTS` | `1366x768` | `4 / 0` | `3` | Não (`1351/1366`) | `0` / `0` |
| `07_desc_matrizes.png` | `/descritiva?tab=comparacao&comp_teams=BOS,LAL,GSW` | `1366x768` | `2 / 0` | `6` | Não (`1351/1366`) | `0` / `0` |
| `08_teoria_p1_katex.png` | `/teoria` | `1366x768` | `16 / 0` | `0` | Não (`1351/1366`) | `0` / `0` |
| `09_p2_parte1_kmeans.png` | `/projeto2/parte1?teams=BOS,LAL,GSW&k=3` | `1366x768` | `5 / 0` | `30` | Não (`1351/1366`) | `0` / `0` |
| `10_p2_dbscan_ruido.png` | `/projeto2/parte2?algo=dbscan&teams=BOS,LAL,GSW&eps=1.8&min_samples=3` | `1366x768` | `5 / 0` | `30` | Não (`1351/1366`) | `0` / `0` |
| `11_p2_parte3_sem_clusters.png` | `/projeto2/parte3?algorithm=dbscan&eps=1.8&min_samples=4` | `1366x768` | `4 / 0` | `27` | Não (`1351/1366`) | `0` / `0` |
| `12_p2_parte3_gmm_temporal.png` | `/projeto2/parte3?algorithm=gmm&k=3&covariance_type=spherical&variable=PTS` | `1366x768` | `5 / 0` | `30` | Não (`1351/1366`) | `0` / `0` |
| `13_p2_comparacao.png` | `/projeto2/comparacao?k=3&eps=1.8&min_samples=3` | `1366x768` | `0 / 0` | `6` | Não (`1351/1366`) | `0` / `0` |
| `14_p2_teoria_katex.png` | `/projeto2/teoria` | `1366x768` | `12 / 0` | `0` | Não (`1351/1366`) | `0` / `0` |

* **Testes interativos reais verificados via CDP:**
  * **Dropdown + teclado:** Clique em `#nav-projeto2` abriu menu (`dropdown_opened: true`); tecla `Escape` fechou (`dropdown_closed_esc: true`).
  * **Atualização de filtros (`K=3` → `K=4`):** Submissão interativa em `/projeto2/parte1` atualizou KPIs para `['223', '4', '100,0%', '0,1384', '0']` e manteve `selectedK == '4'`.
  * **Expansão dinâmica `<details>`:** Abertura em `/descritiva?tab=univariada` renderizou dinamicamente `8` fórmulas `.katex` internas com `0` `.katex-error`.
  * **Viewports extras em `/projeto2/comparacao`:** `1920x1080` (`scrollWidth=1905`), `1024x768` (`scrollWidth=1009`) e `768x1024` (`scrollWidth=768`) sem overflow horizontal (`plotlyCount=6` em todos).

---

## 7. Cobertura de Testes Automatizados e Rastreabilidade

| Indicador (Suíte `unittest`) | Etapa 6 (Antes) | Etapa 7 (Depois) | Escopo Adicionado (`tests/test_ui_and_math.py`) |
|---|---:|---:|---|
| Testes coletados | 42 | **47** | `5` novos testes estruturais/HTTP/JSON |
| Testes aprovados | 42 | **47** | Assets base + KaTeX + a11y/JS + PT-BR + tabelas + Plotly |
| Falhas / Erros / Ignorados | 0 | **0** | Nenhuma regressão nas etapas 2–6 |

* **Arquivos principais modificados/criados na Etapa 7:** `templates/base.html`, `static/js/charts.js`, `static/css/style.css`, `src/visualization/{plotly_theme,descriptive_charts,outlier_charts,clustering_charts,clustering_comparison_charts}.py`, `src/data_schema.py`, `src/data_audit.py`, `src/descriptive_service.py`, `src/missing_analysis.py`, `src/methods/*.py`, `src/clustering/{theory,registry,comparison,conclusions,questions,integration}.py`, `routes/quality.py`, `templates/{index,data_cleaning,outliers,descriptive,theory}.html`, `templates/projeto2/{overview,parte1_kmeans,parte2_algorithms,parte3_teams,comparacao,teoria}.html`, `templates/components/*.html`, `tests/test_ui_and_math.py`, `docs/auditoria/02_MATRIZ_REQUISITOS.md` e `docs/auditoria/evidencias/etapa07/*.png`.
* **Escopo reservado à Etapa 8:** Auditoria final de `README.md`, verificação final de limites de implantação na Vercel (`requirements.txt`, `vercel.json`), revisão documental global e encerramento do projeto (`GERAL-005`).
