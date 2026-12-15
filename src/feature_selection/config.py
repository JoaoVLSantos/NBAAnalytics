"""
config.py
=========
Configurações centralizadas, catálogos de alvos/atributos e validação de parâmetros
para a preparação de dados e prevenção de Data Leakage do Projeto 3 (`Feature Selection`).

Preserva integralmente `TARGET_VARS` dos Projetos 1 e 2 sem modificações.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from src.data_schema import DATA_DICTIONARY, TARGET_VARS

from .contracts import AnalysisConfig

METHODOLOGY_VERSION: str = "p3-e02-v1.0"
DEFAULT_RANDOM_STATE: int = 42

# 7 alvos em destaque (Projetos 1 e 2, mantidos intactos) + 11 complementares = 18 alvos quantitativos
P3_HIGHLIGHT_TARGETS: tuple[str, ...] = tuple(TARGET_VARS)
P3_COMPLEMENTARY_TARGETS: tuple[str, ...] = (
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "TOV",
)
P3_QUANTITATIVE_TARGETS: tuple[str, ...] = P3_HIGHLIGHT_TARGETS + P3_COMPLEMENTARY_TARGETS

# 19 métricas quantitativas de partida (18 alvos + MIN)
P3_ALL_GAME_METRICS: tuple[str, ...] = (
    "MIN",
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3M",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
    "PTS",
)

# 13 métricas-base não redundantes usadas no conjunto parcimonioso temporal
P3_PARSIMONIOUS_BASE_METRICS: tuple[str, ...] = (
    "FGA",
    "FG_PCT",
    "FG3A",
    "FG3_PCT",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
)

# No conjunto parcimonioso contemporâneo (Escopo A), MIN entra quando não constante no treino
P3_CONTEMPORARY_PARSIMONIOUS_METRICS: tuple[str, ...] = ("MIN",) + P3_PARSIMONIOUS_BASE_METRICS

P3_PREGAME_CONTEXT_FEATURES: tuple[str, ...] = ("IS_HOME", "REST_DAYS", "W_PCT_HIST")
P3_PREGAME_CONTEMPORARY_CONTEXT: tuple[str, ...] = ("IS_HOME", "REST_DAYS")

DERIVED_FEATURE_METADATA: dict[str, dict[str, str]] = {
    "IS_HOME": {
        "label": "Mando de Quadra",
        "unit": "0 (Visitante) / 1 (Mandante)",
        "stat_type": "Categórica binária",
        "desc": "Indicador pré-jogo extraído de MATCHUP: 1 se mandante ('vs.'), 0 se visitante ('@').",
        "source_column": "MATCHUP",
        "temporal_availability": "pre_game",
    },
    "REST_DAYS": {
        "label": "Dias de Descanso",
        "unit": "dias",
        "stat_type": "Quantitativa discreta",
        "desc": "Intervalo em dias entre a partida-alvo e a partida imediatamente anterior da equipe.",
        "source_column": "GAME_DATE",
        "temporal_availability": "pre_game",
    },
    "W_PCT_HIST": {
        "label": "Aproveitamento Pré-Jogo",
        "unit": "proporção (0–1)",
        "stat_type": "Quantitativa contínua",
        "desc": "Aproveitamento acumulado da equipe antes da partida-alvo (W_PCT da partida t−1).",
        "source_column": "W_PCT",
        "temporal_availability": "historical",
    },
}

VALID_SCOPES: tuple[str, ...] = ("temporal", "contemporaneo")
DEFAULT_SCOPE: str = "temporal"

VALID_TEMPORAL_TRANSFORMS: tuple[str, ...] = ("ma5", "lag1", "ma3", "none")
VALID_TEMPORAL_TRANSFORMS_BY_SCOPE: dict[str, tuple[str, ...]] = {
    "temporal": ("ma5", "lag1", "ma3"),
    "contemporaneo": ("none",),
}
DEFAULT_TEMPORAL_TRANSFORM_BY_SCOPE: dict[str, str] = {
    "temporal": "ma5",
    "contemporaneo": "none",
}

TEMPORAL_TRANSFORM_SPECS: dict[str, dict[str, Any]] = {
    "ma5": {
        "lag": 1,
        "window": 5,
        "loss": 5,
        "suffix": "_MA5",
        "label": "Média móvel das 5 partidas anteriores (t−1..t−5)",
    },
    "lag1": {
        "lag": 1,
        "window": 1,
        "loss": 1,
        "suffix": "_LAG1",
        "label": "Lag 1 da partida imediatamente anterior (t−1)",
    },
    "ma3": {
        "lag": 1,
        "window": 3,
        "loss": 3,
        "suffix": "_MA3",
        "label": "Média móvel das 3 partidas anteriores (t−1..t−3)",
    },
    "none": {
        "lag": 0,
        "window": 0,
        "loss": 0,
        "suffix": "",
        "label": "Associação contemporânea (mesma partida t)",
    },
}

COMMON_ALIGNMENT_LOSS: int = 5
VALID_FEATURE_POOLS: tuple[str, ...] = ("parsimonious", "broad")
DEFAULT_FEATURE_POOL: str = "parsimonious"

DEFAULT_TEST_RATIO: float = 0.20
DEFAULT_N_EXPANDING_SPLITS: int = 3
DEFAULT_VAL_BLOCK_SIZE: int = 9
DEFAULT_MIN_TRAIN_OBS: int = 10
DEFAULT_MIN_OLS_DF_RES: int = 5

EXACT_R2_TOLERANCE: float = 1e-8
HIGH_CONDITION_THRESHOLD: float = 30.0
HIGH_CORRELATION_FLAG_THRESHOLD: float = 0.85


def get_feature_metadata(feature_name: str, *, base_col: str | None = None, transform: str = "none") -> dict[str, str]:
    """Devolve metadados legíveis em PT-BR para atributo original, defasado ou derivado."""
    if feature_name in DERIVED_FEATURE_METADATA:
        return dict(DERIVED_FEATURE_METADATA[feature_name])

    src = base_col or feature_name
    for suffix in ("_MA5", "_MA3", "_LAG1"):
        if src.endswith(suffix):
            src = src[: -len(suffix)]
            break

    meta = DATA_DICTIONARY.get(src, {})
    base_label = meta.get("label", src)
    unit = meta.get("unit", "—")
    stat_type = meta.get("type", "Quantitativa")
    if transform in ("ma5", "ma3"):
        w = TEMPORAL_TRANSFORM_SPECS[transform]["window"]
        return {
            "label": f"{base_label} (MM{w} anterior)",
            "unit": unit,
            "stat_type": "Quantitativa contínua" if unit != "proporção (0–1)" else stat_type,
            "desc": f"Média móvel estritamente passada das {w} partidas anteriores de {src}.",
            "source_column": src,
            "temporal_availability": "historical",
        }
    if transform == "lag1":
        return {
            "label": f"{base_label} (Lag 1)",
            "unit": unit,
            "stat_type": stat_type,
            "desc": f"Valor histórico de {src} na partida imediatamente anterior (t−1).",
            "source_column": src,
            "temporal_availability": "historical",
        }
    return {
        "label": base_label,
        "unit": unit,
        "stat_type": stat_type,
        "desc": meta.get("desc", f"Atributo {src} da partida."),
        "source_column": src,
        "temporal_availability": "post_game" if src not in ("TEAM_ID", "GAME_ID", "GAME_DATE", "MATCHUP", "TEAM_NAME", "TEAM_ABBREVIATION") else "excluded_id",
    }


def build_analysis_config(
    *,
    team: str,
    target: str = "PTS",
    scope: str = DEFAULT_SCOPE,
    temporal_transform: str | None = None,
    feature_pool: str = DEFAULT_FEATURE_POOL,
    align_common_dates: bool = False,
    available_teams: list[str] | tuple[str, ...] | None = None,
    test_ratio: float = DEFAULT_TEST_RATIO,
    n_expanding_splits: int = DEFAULT_N_EXPANDING_SPLITS,
    val_block_size: int = DEFAULT_VAL_BLOCK_SIZE,
    min_train_obs: int = DEFAULT_MIN_TRAIN_OBS,
    min_ols_df_res: int = DEFAULT_MIN_OLS_DF_RES,
    display_top_k: int | None = None,
    hyperparams: dict[str, Any] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> AnalysisConfig:
    """Valida parâmetros e combinações de escopo/transformação devolvendo `AnalysisConfig` imutável."""
    team_norm = str(team).strip().upper()
    if not team_norm:
        raise ValueError("A sigla da equipe não pode ser vazia.")
    if available_teams is not None and team_norm not in available_teams:
        raise ValueError(f"Equipe inválida '{team_norm}'. Equipes disponíveis: {len(available_teams)} franquias.")

    target_norm = str(target).strip().upper()
    if target_norm not in P3_QUANTITATIVE_TARGETS:
        raise ValueError(
            f"Variável-alvo inválida '{target_norm}'. Escolha entre os 18 alvos quantitativos: {P3_QUANTITATIVE_TARGETS}."
        )

    scope_norm = str(scope).strip().lower()
    if scope_norm not in VALID_SCOPES:
        raise ValueError(f"Escopo inválido '{scope}'. Use {VALID_SCOPES}.")

    default_tf = DEFAULT_TEMPORAL_TRANSFORM_BY_SCOPE[scope_norm]
    tf_norm = default_tf if temporal_transform is None else str(temporal_transform).strip().lower()
    if tf_norm not in VALID_TEMPORAL_TRANSFORMS:
        raise ValueError(f"Transformação temporal inválida '{tf_norm}'. Use {VALID_TEMPORAL_TRANSFORMS}.")
    if tf_norm not in VALID_TEMPORAL_TRANSFORMS_BY_SCOPE[scope_norm]:
        raise ValueError(
            f"Combinação incompatível: escopo '{scope_norm}' exige transformação em "
            f"{VALID_TEMPORAL_TRANSFORMS_BY_SCOPE[scope_norm]}, não '{tf_norm}'."
        )

    pool_norm = str(feature_pool).strip().lower()
    if pool_norm not in VALID_FEATURE_POOLS:
        raise ValueError(f"Conjunto de atributos inválido '{feature_pool}'. Use {VALID_FEATURE_POOLS}.")

    if scope_norm == "contemporaneo" and align_common_dates:
        raise ValueError("Alinhamento por datas comuns de janelas temporais só se aplica ao escopo 'temporal'.")

    if not (0.05 <= float(test_ratio) <= 0.45):
        raise ValueError(f"test_ratio fora do intervalo válido [0.05, 0.45]: {test_ratio}.")
    if int(n_expanding_splits) < 1 or int(val_block_size) < 1 or int(min_train_obs) < 2:
        raise ValueError("Parâmetros de validação temporal devem ser positivos (min_train_obs >= 2).")
    if int(min_ols_df_res) < 1:
        raise ValueError("min_ols_df_res deve ser >= 1.")
    if display_top_k is not None and int(display_top_k) not in (3, 5, 10):
        raise ValueError("display_top_k deve ser None, 3, 5 ou 10.")

    return AnalysisConfig(
        team=team_norm,
        target=target_norm,
        scope=scope_norm,
        temporal_transform=tf_norm,
        feature_pool=pool_norm,
        align_common_dates=bool(align_common_dates),
        test_ratio=float(test_ratio),
        n_expanding_splits=int(n_expanding_splits),
        val_block_size=int(val_block_size),
        min_train_obs=int(min_train_obs),
        min_ols_df_res=int(min_ols_df_res),
        display_top_k=int(display_top_k) if display_top_k is not None else None,
        hyperparams=MappingProxyType(dict(hyperparams or {})),
        methodology_version=METHODOLOGY_VERSION,
        random_state=int(random_state),
    )


DEFAULT_ALPHA: float = 0.05
PEARSON_STRONG_THRESHOLD: float = 0.50
PEARSON_MODERATE_THRESHOLD: float = 0.30
VIF_MODERATE_THRESHOLD: float = 5.0
VIF_SEVERE_THRESHOLD: float = 10.0
DEFAULT_MI_N_NEIGHBORS: int = 3
MI_SENSITIVITY_NEIGHBORS: tuple[int, ...] = (2, 3, 5)
DEFAULT_RF_N_ESTIMATORS: int = 200
DEFAULT_RF_MAX_DEPTH: int = 4
DEFAULT_RF_MIN_SAMPLES_SPLIT: int = 5
DEFAULT_RF_MIN_SAMPLES_LEAF: int = 5
DEFAULT_RF_MAX_FEATURES: str = "sqrt"
DEFAULT_RF_N_JOBS: int = 1
DEFAULT_PERMUTATION_N_REPEATS: int = 10
DEFAULT_LASSO_MAX_ITER: int = 10000
DEFAULT_LASSO_TOL: float = 1e-4
DEFAULT_LASSO_COEF_ZERO_TOL: float = 1e-8
DEFAULT_LASSO_ALPHA_FACTORS: tuple[float, ...] = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0,
)
P3_STATISTICAL_METHODS: tuple[str, ...] = ("pearson", "spearman", "significance")
P3_ML_METHODS: tuple[str, ...] = ("random_forest", "lasso")
P3_ALL_METHODS: tuple[str, ...] = (
    "pearson",
    "spearman",
    "significance",
    "vif",
    "mutual_information",
    "random_forest",
    "lasso",
)
P3_METHOD_LABELS: dict[str, str] = {
    "pearson": "Correlação de Pearson",
    "spearman": "Correlação de Spearman",
    "significance": "Significância Estatística (OLS)",
    "vif": "VIF (Multicolinearidade)",
    "mutual_information": "Mutual Information (Informação Mútua)",
    "random_forest": "Random Forest Feature Importance (MDI)",
    "lasso": "Regressão LASSO (L1)",
}


def classify_feature_estimation_type(feature_name: str, temporal_transform: str) -> str:
    """Classifica tipo empírico do atributo para escolha do estimador de Informação Mútua."""
    if feature_name == "IS_HOME":
        return "binary"
    if feature_name in ("W_PCT_HIST", "FG_PCT", "FG3_PCT", "FT_PCT") or "_PCT_" in feature_name:
        return "proportion"
    if temporal_transform in ("ma3", "ma5") and feature_name not in ("IS_HOME", "REST_DAYS"):
        return "moving_average"
    return "discrete_count"


def compute_hac_default_lags(n_obs: int) -> int:
    """Regra automática Newey-West (1994) para kernel de Bartlett: floor(4 · (n/100)^(2/9))."""
    if n_obs <= 2:
        return 0
    raw = int(4.0 * ((float(n_obs) / 100.0) ** (2.0 / 9.0)))
    return max(0, min(raw, n_obs - 2))
