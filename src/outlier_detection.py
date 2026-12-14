"""
outlier_detection.py
====================
Orquestrador de detecção de valores inconsistentes, outliers univariados (1D) e anomalias (7D).

Cada método individual reside no seu próprio módulo dentro de `src/methods/`:
    * src/methods/iqr_boxplot.py  -> IQR / Boxplot e extremos (Tukey, 1977)
    * src/methods/zscore.py       -> Z-Score Clássico e Z-Score Modificado (MAD)
    * src/methods/grubbs.py       -> Teste de Grubbs clássico e sequencial (1950)
    * src/methods/ecod.py         -> ECOD vetorial sem PyOD (Li et al., 2022)
    * src/methods/knn.py          -> K-NN distância ao k-ésimo vizinho (Ramaswamy et al., 2000)
    * src/methods/dbscan.py       -> DBSCAN ruído de densidade (Ester et al., 1996)
    * src/methods/lof.py          -> LOF densidade local relativa (Breunig et al., 2000)
"""

from __future__ import annotations

import pandas as pd

from .data_audit import audit_data_quality
from .methods.dbscan import DBSCAN_THEORY, analyze_dbscan, detect_outliers_dbscan
from .methods.ecod import ECOD_THEORY, analyze_ecod, detect_outliers_ecod
from .methods.grubbs import GRUBBS_THEORY, analyze_grubbs, detect_outliers_grubbs, grubbs_test_summary
from .methods.iqr_boxplot import IQR_THEORY, analyze_iqr, detect_outliers_iqr, iqr_bounds
from .methods.knn import KNN_THEORY, analyze_knn, detect_outliers_knn
from .methods.lof import LOF_THEORY, analyze_lof, detect_outliers_lof
from .methods.zscore import (
    ZSCORE_THEORY,
    analyze_modified_zscore,
    analyze_zscore,
    detect_outliers_modified_zscore,
    detect_outliers_zscore,
)

OUTLIER_THEORY_GUIDE: list[dict[str, str]] = [
    IQR_THEORY,
    ZSCORE_THEORY,
    GRUBBS_THEORY,
    ECOD_THEORY,
    KNN_THEORY,
    DBSCAN_THEORY,
    LOF_THEORY,
]

CONCEPTUAL_DISTINCTIONS: list[dict[str, str]] = [
    {
        "title": "Inconsistência de Dados",
        "badge": "Erro / Escala",
        "desc": (
            "Valor incompatível com o domínio físico ou regra matemática do basquete "
            "(ex.: escalas ×1000 em *_PCT ou FGM > FGA)."
        ),
    },
    {
        "title": "Outlier Univariado (1D)",
        "badge": "Extremo em 1 Coluna",
        "desc": (
            "Observação estatisticamente extrema em uma única variável isolada (ex.: PTS muito acima "
            "das cercas de Tukey). Não implica erro automático de coleta."
        ),
    },
    {
        "title": "Anomalia Multivariada (7D)",
        "badge": "Combinação Atípica",
        "desc": (
            "Perfil incomum na interação simultânea das 7 métricas (PTS, REB, AST, STL, BLK, PF, FG3M), "
            "mesmo quando nenhuma coluna isolada é extrema."
        ),
    },
    {
        "title": "Ruído no DBSCAN",
        "badge": "Baixa Densidade",
        "desc": (
            "Observação rotulada como -1 por não pertencer a regiões densas sob (ε, min_samples). "
            "Reflete estrutura de vizinhança, não invalidade dos dados."
        ),
    },
]


def detect_outliers_pyod(
    df: pd.DataFrame, cols: list[str], contamination: float = 0.05, method: str = "ecod"
) -> pd.Series:
    """Despachante compatível sem dependência externa de PyOD (ecod, knn, dbscan, lof)."""
    if method == "ecod":
        return detect_outliers_ecod(df, cols, contamination=contamination)
    if method == "knn":
        return detect_outliers_knn(df, cols, contamination=contamination)
    if method == "lof":
        return detect_outliers_lof(df, cols, contamination=contamination)
    if method == "dbscan":
        return detect_outliers_dbscan(df, cols)
    raise ValueError(
        f"Método '{method}' não suportado pelo núcleo sem PyOD. "
        "Utilize 'ecod', 'knn', 'dbscan' ou 'lof'."
    )


def summarize_columns_inconsistencies_and_outliers(
    raw_df: pd.DataFrame, clean_df: pd.DataFrame, dictionary: dict[str, dict[str, str]]
) -> list[dict]:
    """Auditoria univariada (1D) por coluna combinando inconsistências do bruto e os 9 detectores."""
    id_or_cat_cols = {"TEAM_ID", "GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "TEAM_NAME", "MATCHUP", "WL"}
    quality_audit = audit_data_quality(raw_df, clean_df)
    audit_by_col = {row["column"]: row for row in quality_audit["column_audit"]}

    summary_rows: list[dict] = []
    for col in clean_df.columns:
        meta = dictionary.get(col, {})
        label = meta.get("label", col)
        col_type = meta.get("type", str(clean_df[col].dtype))
        q_row = audit_by_col.get(col, {})
        inconsistent = int(q_row.get("inconsistent", 0))
        if inconsistent > 0 and col in {"W_PCT", "FG_PCT", "FG3_PCT", "FT_PCT"}:
            inconsistency_note = f"{inconsistent} registro(s) fora de [0, 1] / escala corrigida"
        elif inconsistent > 0:
            inconsistency_note = f"{inconsistent} registro(s) ajustados/inválidos ({q_row.get('rule', '')})"
        else:
            inconsistency_note = "Nenhuma inconsistência"

        is_quantitative = (col not in id_or_cat_cols) and pd.api.types.is_numeric_dtype(clean_df[col])
        if is_quantitative:
            col_df = clean_df[[col]]
            counts = {
                "iqr_mod": analyze_iqr(col_df, col, k=1.5)["n_outliers"],
                "iqr_ext": analyze_iqr(col_df, col, k=3.0)["n_outliers"],
                "zscore": analyze_zscore(col_df, col, threshold=3.0)["n_outliers"],
                "mod_zscore": analyze_modified_zscore(col_df, col, threshold=3.5)["n_outliers"],
                "grubbs": analyze_grubbs(col_df, col, alpha=0.05)["n_outliers"],
                "ecod": analyze_ecod(col_df, [col], contamination=0.05, scope="univariate")["n_outliers"],
                "knn": analyze_knn(col_df, [col], contamination=0.05, scope="univariate")["n_outliers"],
                "dbscan": analyze_dbscan(col_df, [col], scope="univariate")["n_outliers"],
                "lof": analyze_lof(col_df, [col], contamination=0.05, scope="univariate")["n_outliers"],
            }
        else:
            counts = {k: None for k in ("iqr_mod", "iqr_ext", "zscore", "mod_zscore", "grubbs", "ecod", "knn", "dbscan", "lof")}

        summary_rows.append({
            "column": col,
            "label": label,
            "type": col_type,
            "is_quantitative": is_quantitative,
            "inconsistent": inconsistent,
            "inconsistency_note": inconsistency_note,
            **counts,
        })

    return summary_rows


__all__ = [
    "CONCEPTUAL_DISTINCTIONS",
    "OUTLIER_THEORY_GUIDE",
    "analyze_dbscan",
    "analyze_ecod",
    "analyze_grubbs",
    "analyze_iqr",
    "analyze_knn",
    "analyze_lof",
    "analyze_modified_zscore",
    "analyze_zscore",
    "iqr_bounds",
    "detect_outliers_iqr",
    "detect_outliers_zscore",
    "detect_outliers_modified_zscore",
    "grubbs_test_summary",
    "detect_outliers_grubbs",
    "detect_outliers_ecod",
    "detect_outliers_knn",
    "detect_outliers_dbscan",
    "detect_outliers_lof",
    "detect_outliers_pyod",
    "summarize_columns_inconsistencies_and_outliers",
]
