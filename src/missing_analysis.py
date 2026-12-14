"""
missing_analysis.py
===================
Orquestrador de diagnóstico de valores ausentes (missing values), explicação dos
mecanismos clássicos (MCAR, MAR, MNAR), simulações didáticas separadas da base
real e imputação simples.

Cada teste estatístico individual reside em `src/methods/`:
    * src/methods/little_test.py          -> Teste de Little (1988) com EM
    * src/methods/jamshidian_jalal.py     -> Teste de Jamshidian & Jalal (2010)
    * src/methods/listing_schlittgen.py   -> Teste de Listing & Schlittgen (1998)
    * src/methods/fairclough_logistic.py  -> Regressão Logística de Fairclough (2002)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .methods.fairclough_logistic import FAIRCLOUGH_LOGISTIC_GUIDE, fairclough_logistic_test
from .methods.jamshidian_jalal import JAMSHIDIAN_TEST_GUIDE, jamshidian_jalal_test
from .methods.listing_schlittgen import LISTING_SCHLITTGEN_GUIDE, listing_schlittgen_test
from .methods.little_test import LITTLE_TEST_GUIDE, littles_mcar_test

# ------------------------------------------------------------------
# Referencial teórico dos mecanismos MCAR, MAR e MNAR
# ------------------------------------------------------------------
MISSING_MECHANISMS: list[dict[str, str]] = [
    {
        "code": "MCAR",
        "title": "Missing Completely at Random (Ausente Completamente ao Acaso)",
        "formula": r"\[P(M \mid Y_{\text{obs}}, Y_{\text{mis}}) = P(M)\]",
        "description": (
            "A distribuição da matriz indicadora de ausência M independe tanto dos valores observados (Y_obs) "
            "quanto dos valores não observados (Y_mis). A probabilidade de falha é uniforme no processo de coleta."
        ),
        "nba_example": (
            "Uma falha aleatória de transmissão apaga o registro de rebotes (REB) de algumas partidas, "
            "sem qualquer relação com equipe, placar ou minutos jogados."
        ),
        "consequence": (
            "A remoção de casos incompletos (listwise deletion) reduz o tamanho amostral e o poder estatístico, "
            "mas não introduz viés nas estimativas dos parâmetros."
        ),
    },
    {
        "code": "MAR",
        "title": "Missing at Random (Ausente ao Acaso Condicional)",
        "formula": r"\[P(M \mid Y_{\text{obs}}, Y_{\text{mis}}) = P(M \mid Y_{\text{obs}})\]",
        "description": (
            "Condicionada às variáveis efetivamente observadas (Y_obs), a probabilidade de ausência não depende "
            "do próprio valor faltante (Y_mis). O mecanismo é explicável por informações medidas no dataset."
        ),
        "nba_example": (
            "A ausência de tocos (BLK) ocorrer com maior frequência em jogos com menor tempo de quadra (MIN) ou "
            "determinadas franquias, mas independentemente do número real não registrado de tocos após controlar por Y_obs."
        ),
        "consequence": (
            "Exclusão simples gera viés. Exige métodos que condicionem em Y_obs, como Imputação Múltipla (MICE) "
            "ou Máxima Verossimilhança (FIML/EM). Imputação por média/mediana global distorce variâncias e covariâncias."
        ),
    },
    {
        "code": "MNAR",
        "title": "Missing Not at Random (Ausente Não ao Acaso / Não Ignorável)",
        "formula": r"\[P(M \mid Y_{\text{obs}}, Y_{\text{mis}}) \text{ depende de } Y_{\text{mis}}\]",
        "description": (
            "Mesmo após controlar por todas as variáveis observadas (Y_obs), a probabilidade de ausência continua "
            "dependendo do próprio valor não observado (Y_mis)."
        ),
        "nba_example": (
            "Registros de aproveitamento de 3 pontos (FG3_PCT) serem omitidos especificamente nas partidas em que "
            "o próprio aproveitamento foi muito baixo."
        ),
        "consequence": (
            "Mecanismo não ignorável: nem testes observacionais comuns conseguem distingui-lo isoladamente de MAR, "
            "exigindo pressupostos externos e análises de sensibilidade (ex.: modelos de seleção ou pattern-mixture)."
        ),
    },
]

MISSING_INFERENTIAL_CAVEATS: list[str] = [
    "Mecanismos (MCAR/MAR/MNAR) descrevem o processo gerador das ausências; imputação (média, mediana, MICE) é uma técnica de tratamento aplicada após o diagnóstico.",
    "A rejeição de MCAR (p < 0,05) indica que os dados são incompatíveis com MCAR, podendo ser MAR ou MNAR.",
    "A não rejeição de MCAR (p ≥ 0,05) NÃO comprova que os dados sejam MCAR — ausência de evidência pode decorrer de baixo poder amostral ou violações não captadas pelo teste.",
    "A distinção entre MAR e MNAR geralmente não é identificável apenas com os dados observados, exigindo conhecimento de domínio ou pressupostos adicionais.",
]

MISSING_TESTS_GUIDE: list[dict[str, str]] = [
    LITTLE_TEST_GUIDE,
    JAMSHIDIAN_TEST_GUIDE,
    LISTING_SCHLITTGEN_GUIDE,
    FAIRCLOUGH_LOGISTIC_GUIDE,
]


# ------------------------------------------------------------------
# Funções de resumo e imputação
# ------------------------------------------------------------------
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Contagem e percentual de valores ausentes por coluna (ordem decrescente)."""
    n = len(df)
    summary = pd.DataFrame({
        "missing": df.isna().sum(),
        "pct_missing": (df.isna().mean() * 100).round(2) if n else 0.0,
        "dtype": df.dtypes.astype(str),
    })
    return summary.sort_values("missing", ascending=False)


def missing_by_group(df: pd.DataFrame, group_col: str, cols: list[str]) -> pd.DataFrame:
    """Percentual de missing por grupo (ex.: por Time) — útil para avaliar padrões condicionais."""
    return (
        df.groupby(group_col)[cols]
        .apply(lambda g: g.isna().mean() * 100)
        .round(2)
    )


def impute(df: pd.DataFrame, cols: list[str], strategy: str = "median") -> pd.DataFrame:
    """Imputação simples demonstrativa (média/mediana/zero). Devolve uma cópia sem alterar `df`."""
    out = df.copy()
    for col in cols:
        if strategy == "median":
            fill = out[col].median()
        elif strategy == "mean":
            fill = out[col].mean()
        elif strategy == "zero":
            fill = 0
        else:
            raise ValueError(f"Estratégia desconhecida: {strategy}")
        out[col] = out[col].fillna(fill)
    return out


def evaluate_missing_tests(
    df: pd.DataFrame,
    cols: list[str],
    target_col: str,
    sim_mode: str = "real",
    seed: int = 42,
) -> dict:
    """Executa os 4 testes sobre a base real ou sobre uma cópia com simulação didática (MCAR/MAR)."""
    work_df = df.copy()
    rng = np.random.default_rng(seed)

    real_missing_total = int(df[cols].isna().sum().sum()) if cols else 0
    real_cells = int(df[cols].size) if cols else 1

    if sim_mode == "mcar":
        planned_rate = 0.06
        for c in cols:
            mask = rng.random(len(work_df)) < planned_rate
            work_df.loc[mask, c] = np.nan
        sim_meta = {
            "is_simulation": True,
            "mode": "mcar",
            "label": "Simulação Didática · MCAR",
            "affected_vars": ", ".join(cols),
            "process": f"Sorteio Bernoulli independente (p = {planned_rate:.0%}) em cada uma das {len(cols)} variáveis selecionadas.",
            "planned_rate_pct": round(planned_rate * 100, 2),
            "seed": seed,
            "limitations": "Não altera o dataset real; apenas demonstra o comportamento esperado dos 4 testes sob ausência aleatória pura.",
        }
    elif sim_mode == "mar":
        aux = (
            pd.to_numeric(work_df["REB"], errors="coerce").fillna(0)
            + pd.to_numeric(work_df["AST"], errors="coerce").fillna(0)
        )
        high_aux = aux > aux.quantile(0.70)
        prob_missing = np.where(high_aux, 0.25, 0.02)
        mask_target = rng.random(len(work_df)) < prob_missing
        work_df.loc[mask_target, target_col] = np.nan
        planned_rate = float(prob_missing.mean())
        sim_meta = {
            "is_simulation": True,
            "mode": "mar",
            "label": "Simulação Didática · MAR Condicional",
            "affected_vars": target_col,
            "process": (
                f"Ausência injetada apenas em {target_col} com probabilidade condicionada a variáveis observadas "
                f"(25% quando REB + AST > P70; 2% caso contrário)."
            ),
            "planned_rate_pct": round(planned_rate * 100, 2),
            "seed": seed,
            "limitations": "Gera apenas 1 variável incompleta (2 padrões de ausência), ilustrando detecção MAR via Listing-Schlittgen, Fairclough e Jamshidian-Jalal.",
        }
    else:
        sim_mode = "real"
        sim_meta = {
            "is_simulation": False,
            "mode": "real",
            "label": "Base Real Tratada (Sem Simulação)",
            "affected_vars": "Nenhuma (dados reais)",
            "process": "Avaliação direta sobre o dataset tratado sem injeção artificial de valores ausentes.",
            "planned_rate_pct": round(real_missing_total / (real_cells or 1) * 100, 2),
            "seed": None,
            "limitations": "Quando a base real possui 0 valores ausentes, os 4 testes são marcados como não aplicáveis.",
        }

    observed_missing_total = int(work_df[cols].isna().sum().sum()) if cols else 0
    observed_target_missing = int(work_df[target_col].isna().sum()) if target_col in work_df.columns else 0
    observed_rate_pct = round(observed_missing_total / (work_df[cols].size or 1) * 100, 2) if cols else 0.0
    observed_target_rate_pct = round(observed_target_missing / (len(work_df) or 1) * 100, 2)

    sim_meta["observed_missing_total"] = observed_missing_total
    sim_meta["observed_rate_pct"] = observed_rate_pct
    sim_meta["observed_target_missing"] = observed_target_missing
    sim_meta["observed_target_rate_pct"] = observed_target_rate_pct

    aux_cols = [c for c in cols if c != target_col]
    return {
        "sim_mode": sim_mode,
        "sim_meta": sim_meta,
        "little": littles_mcar_test(work_df, cols),
        "jamshidian": jamshidian_jalal_test(work_df, cols),
        "listing_schlittgen": listing_schlittgen_test(work_df, target_col, aux_cols),
        "fairclough": fairclough_logistic_test(work_df, target_col, aux_cols),
        "work_df": work_df,
    }
