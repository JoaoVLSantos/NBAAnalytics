r"""
theory.py
=========
Fundamentação teórica estruturada do Projeto 3 (Feature Selection) compatível
com KaTeX (`\[...\]` e `\(...\)`) para consumo da futura interface web e auditoria
científica: taxonomia, 7 métodos obrigatórios, Ranking Híbrido, estabilidade,
Data Leakage, validação temporal, Feature Selection vs. PCA e referências verificáveis.
"""

from __future__ import annotations

from typing import Any

FS_TAXONOMY: list[dict[str, str]] = [
    {
        "category": "Métodos de Filtro (Filter)",
        "methods": "Correlação de Pearson, Correlação de Spearman, Mutual Information",
        "mechanism": "Avaliam a relevância de cada atributo para o alvo Y independentemente de um modelo preditivo final (análise univariada/bivariada).",
        "pros_cons": "Rápidos e agnósticos ao modelo; contudo, analisam pares (X_j, Y) isoladamente sem controlar efeitos conjuntos nem remover redundância sozinhos.",
    },
    {
        "category": "Métodos Embutidos (Embedded)",
        "methods": "Regressão LASSO (L1), Random Forest Feature Importance (MDI)",
        "mechanism": "Executam seleção ou ponderação de atributos como parte integrante do ajuste do modelo preditivo (penalização L1 ou partição em árvores).",
        "pros_cons": "Capturam efeito conjunto de preditores; exigem ajuste cuidadoso de hiperparâmetros e escalonamento (StandardScaler intra-fold no LASSO) para evitar overfitting.",
    },
    {
        "category": "Inferência Condicional, Diagnóstico e Complemento",
        "methods": "Teste de Significância (OLS HC3 + BH/Holm), VIF (diagnóstico X), Permutation Importance (complementar)",
        "mechanism": "Inferem contribuição condicional (p-value) ou diagnosticam colinearidade linear entre preditores X (VIF) e queda de desempenho sob permutação na validação.",
        "pros_cons": "OLS e VIF exigem posto completo pós-poda estrutural; Permutation Importance avalia impacto fora do treino, porém sofre sob preditores correlacionados.",
    },
]

METHODS_THEORY: list[dict[str, str]] = [
    {
        "id": "pearson",
        "name": "1. Correlação de Pearson (r)",
        "taxonomy": "Filtro Linear",
        "formula": r"\[r_j = \frac{\sum_{i=1}^{n}(x_{ij}-\bar{x}_j)(y_i-\bar{y})}{\sqrt{\sum_{i=1}^{n}(x_{ij}-\bar{x}_j)^2\sum_{i=1}^{n}(y_i-\bar{y})^2}}\]",
        "assumptions": "Associação linear na média; sensível a outliers, assimetria e dependência temporal serial.",
        "ranking_criterion": "Decrescente por |r_j| preservando sinal (+/−); empates resolvidos por posto médio.",
        "limitations": "Não detecta relações não lineares não monotônicas; p-valores nominais ignoram dependência temporal entre jogos.",
    },
    {
        "id": "spearman",
        "name": "2. Correlação de Spearman (ρ)",
        "taxonomy": "Filtro Não Paramétrico Monotônico",
        "formula": r"\[\rho_j = \text{Pearson}\bigl(\operatorname{rg}(X_j),\,\operatorname{rg}(Y)\bigr) \quad \text{(com ajuste exato de empates)}\]",
        "assumptions": "Associação monotônica (não exige linearidade nem normalidade); invariante a transformações estritamente crescentes.",
        "ranking_criterion": "Decrescente por |ρ_j| preservando sinal (+/−); utiliza posto médio para empates.",
        "limitations": "Não detecta padrões não monotônicos (ex.: curva quadrática simétrica Y = X²); perde poder quando há empates pesados.",
    },
    {
        "id": "significance",
        "name": "3. Significância Estatística (OLS + HC3 + BH/Holm)",
        "taxonomy": "Inferência Condicional Multivariada",
        "formula": r"\[t_j = \frac{\hat{\beta}_j}{\operatorname{EP}_{\text{HC3}}(\hat{\beta}_j)}, \quad \hat{\Omega}_{\text{HC3}} = \operatorname{diag}\!\left(\frac{e_i^2}{(1-h_{ii})^2}\right), \quad df_{\text{res}} = n - \operatorname{rank}([\mathbf{1}, \mathbf{X}])\]",
        "assumptions": "Linearidade na média, posto completo pós-poda estrutural; HC3 mitiga heterocedasticidade (não corrige autocorrelação).",
        "ranking_criterion": "Crescente por p_bruto, avaliando seleção FDR (Benjamini-Hochberg) e FWER (Holm) a α = 0,05 (intercepto fora da família).",
        "limitations": "Alavancagem unitária (h_ii = 1 em jogo único OT de MIN) bloqueia HC3; inferência pós-seleção perde validade nominal.",
    },
    {
        "id": "vif",
        "name": "4. Variance Inflation Factor (VIF)",
        "taxonomy": "Diagnóstico Estrutural entre Preditores X",
        "formula": r"\[R_j^2 = 1 - \frac{\text{RSS}_j}{\text{TSS}_j}, \qquad \text{Tolerância}_j = 1 - R_j^2 = \frac{\text{RSS}_j}{\text{TSS}_j}, \qquad \text{VIF}_j = \frac{1}{\text{Tolerância}_j}\]",
        "assumptions": "Regressão auxiliar linear X_j ~ [1, X_{-j}] via SVD/lstsq; diferencia VIF=∞ matemático vs. tratado numericamente como ∞.",
        "ranking_criterion": "Principal crescente (menor colinearidade); diagnóstico decrescente (∞ primeiro). Limiares 5 e 10 são heurísticos (sem corte cego).",
        "limitations": "Mede exclusivamente colinearidade linear entre X; NÃO mede relevância preditiva para Y.",
    },
    {
        "id": "mutual_information",
        "name": "5. Mutual Information (Informação Mútua)",
        "taxonomy": "Filtro Não Linear (Teoria da Informação)",
        "formula": r"\[I(X_j;Y) = \iint p(x_j,y)\log\frac{p(x_j,y)}{p(x_j)p(y)}\,dx_j\,dy \qquad \bigl(\text{discreta: }\sum_{x,y}P(x,y)\log\frac{P(x,y)}{P(x)P(y)}\bigr)\]",
        "assumptions": "Estimação k-NN (KSG/Ross, k=3, random_state=42) em nats (I >= 0); `discrete_features` aplica-se apenas a X_j.",
        "ranking_criterion": "Decrescente por I(X_j;Y); MI=0,0 pode resultar de truncamento negativo->0 do estimador.",
        "limitations": "Não é direcional (+/−); alta variância em amostras n ≈ 55–60; sensível à escolha de k e à aproximação contínua de Y inteiro.",
    },
    {
        "id": "random_forest",
        "name": "6. Random Forest Feature Importance (MDI + Perm. Complementar)",
        "taxonomy": "Embutido Não Linear em Conjunto de Árvores",
        "formula": r"\[\operatorname{Imp}_j = \frac{1}{B}\sum_{b=1}^{B}\sum_{t \in T_b:\,v(t)=j}\frac{n_t}{n_b}\Delta\operatorname{MSE}_t \quad\text{com}\quad \sum_{j=1}^{p}\operatorname{Imp}_j = 1\]",
        "assumptions": "Partições ortogonais com hiperparâmetros conservadores (B=200, max_depth=4, min_samples_leaf=5, max_features='sqrt', n_jobs=1).",
        "ranking_criterion": "Decrescente por MDI (corte nominal 1/p); Permutation Importance complementar (MAE na validação) preserva valores negativos.",
        "limitations": "MDI favorece variáveis contínuas e dilui importância entre colineares; não identifica interações específicas nem comprova causalidade.",
    },
    {
        "id": "lasso",
        "name": "7. Regressão LASSO (Regularização L1)",
        "taxonomy": "Embutido Linear Esparso",
        "formula": r"\[\min_{\beta_0,\beta}\left[\frac{1}{2n}\sum_{i=1}^{n}\left(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij}^{\text{std}}\right)^2 + \alpha\sum_{j=1}^{p}|\beta_j|\right]\]",
        "assumptions": "StandardScaler ajustado isoladamente no treino via Pipeline dentro de GridSearchCV temporal (MAE); captura ConvergenceWarning.",
        "ranking_criterion": "Decrescente por |β_j(X_std)| preservando sinal; |β_j| <= 1e-8 => zeroed_lasso (não preenche Top K artificialmente).",
        "limitations": "Seleção instável entre preditores fortemente correlacionados; pode zerar todos os coeficientes quando o sinal temporal linear é fraco.",
    },
]

HYBRID_AND_STABILITY_THEORY: dict[str, Any] = {
    "hybrid_formula": r"\[\bar{R}_j = \frac{\sum_{m \in \mathcal{M}_{\text{ativo}}} w_m\, r_{j,m}}{\sum_{m \in \mathcal{M}_{\text{ativo}}} w_m} \quad \text{para } j \in \mathcal{U} = \bigcap_{m} \text{avaliados}_m\]",
    "special_cases": (
        "Atributos fora de U (ex.: podas estruturais de OLS/VIF) são listados em não comparáveis; métodos indisponíveis são omitidos sem inventar posto; "
        "LASSO=0 parcial recebe posto médio empatado na cauda mantendo status zeroed_lasso; LASSO=0 integral contribui neutramente com (|U|+1)/2."
    ),
    "agreement_vs_stability": (
        "Concordância entre métodos (Spearman, Kendall tau-b, Jaccard Top K) mede alinhamento de critérios distintos sobre o mesmo desenvolvimento. "
        "Estabilidade temporal mede se os rankings se mantêm ao longo dos 3 treinos expansivos (F1 ⊂ F2 ⊂ F3, sobrepostos)."
    ),
}

LEAKAGE_AND_TEMPORAL_THEORY: dict[str, str] = {
    "scopes": (
        "Escopo B (principal, temporal): prevê partida t usando apenas estatísticas passadas s < t (MA5 padrão, Lag 1, MA3) e contexto pré-jogo comprovado "
        "(IS_HOME, REST_DAYS, W_PCT_HIST, histórico do alvo sem duplicação). Escopo A (contemporâneo): analisa relações dentro da mesma partida t e NÃO é previsão."
    ),
    "validation_protocol": (
        "Separação cronológica 80% desenvolvimento / 20% teste reservado (ROUND_HALF_UP) com bloqueio intra-dia em datas ambíguas. "
        "GridSearchCV, StandardScaler e seleção de atributos ocorrem exclusivamente dentro de cada treino expansivo; o teste fica travado."
    ),
}

FS_VS_PCA_COMPARISON: list[dict[str, str]] = [
    {
        "aspect": "Representação resultante",
        "feature_selection": "Seleciona um subconjunto dos atributos originais sem transformar suas unidades físicas (ex.: FGA_MA5, FG_PCT).",
        "pca": "Cria novas componentes latentes ortogonais (PC1, PC2) por combinações lineares de todas as variáveis originais.",
    },
    {
        "aspect": "Interpretabilidade esportiva",
        "feature_selection": "Direta: técnicos e analistas identificam exatamente qual estatística de jogo explica ou prevê o alvo.",
        "pca": "Indireta: exige decompor cargas fatoriais para interpretar o significado combinado de cada componente.",
    },
    {
        "aspect": "Uso no NBAAnalytics",
        "feature_selection": "Tema central do Projeto 3 (7 métodos, diagnóstico de redundância/leakage e Ranking Híbrido).",
        "pca": "Utilizado apenas como projeção visual PCA 2D no agrupamento K-Means/clustering do Projeto 2.",
    },
]

VERIFIABLE_REFERENCES: list[dict[str, str]] = [
    {"id": "guyon2003", "citation": "Guyon, I., & Elisseeff, A. (2003). An introduction to variable and feature selection. Journal of Machine Learning Research, 3, 1157–1182."},
    {"id": "breiman2001", "citation": "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32."},
    {"id": "tibshirani1996", "citation": "Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society Series B, 58(1), 267–288."},
    {"id": "kraskov2004", "citation": "Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. Physical Review E, 69(6), 066138."},
    {"id": "ross2014", "citation": "Ross, B. C. (2014). Mutual information between discrete and continuous data sets. PLoS ONE, 9(2), e87357."},
    {"id": "bh1995", "citation": "Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. JRSS-B, 57(1), 289–300."},
    {"id": "holm1979", "citation": "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70."},
    {"id": "mackinnon1985", "citation": "MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. Journal of Econometrics, 29(3), 305–325."},
    {"id": "newey1987", "citation": "Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703–708."},
    {"id": "kendall1945", "citation": "Kendall, M. G. (1945). The treatment of ties in ranking problems. Biometrika, 33(3), 239–251."},
    {"id": "belsley1980", "citation": "Belsley, D. A., Kuh, E., & Welsch, R. E. (1980). Regression Diagnostics: Identifying Influential Data and Sources of Collinearity. Wiley."},
]


def get_theory_content() -> dict[str, Any]:
    """Devolve todo o material teórico estruturado e compatível com KaTeX."""
    return {
        "taxonomy": FS_TAXONOMY,
        "methods": METHODS_THEORY,
        "hybrid_and_stability": HYBRID_AND_STABILITY_THEORY,
        "leakage_and_temporal": LEAKAGE_AND_TEMPORAL_THEORY,
        "fs_vs_pca": FS_VS_PCA_COMPARISON,
        "references": VERIFIABLE_REFERENCES,
    }
