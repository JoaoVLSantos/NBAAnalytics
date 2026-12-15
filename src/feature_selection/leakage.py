"""
leakage.py
==========
Regras formais de prevenção de Data Leakage e identificação de relações determinísticas
para os 18 alvos quantitativos nos Escopos A (Contemporâneo) e B (Temporal).
"""

from __future__ import annotations

from .config import P3_QUANTITATIVE_TARGETS

SCOPE_NOTICES: dict[str, str] = {
    "temporal": (
        "Escopo B (Seleção Preditiva Temporal): utiliza exclusivamente histórico estritamente anterior "
        "à partida-alvo e contexto pré-jogo comprovadamente disponível."
    ),
    "contemporaneo": (
        "Escopo A (Associação Contemporânea — Retrospectiva): analisa relações entre estatísticas da mesma "
        "partida; NÃO representa previsão futura."
    ),
}

# Identidades lineares exatas entre colunas do box score na mesma janela/partida
KNOWN_LINEAR_IDENTITIES: tuple[dict[str, object], ...] = (
    {
        "name": "REB = OREB + DREB",
        "aggregate": "REB",
        "components": ("OREB", "DREB"),
        "description": "Rebotes totais igualam exatamente a soma de rebotes ofensivos e defensivos.",
    },
    {
        "name": "PTS = 2·FGM + FG3M + FTM",
        "aggregate": "PTS",
        "components": ("FGM", "FG3M", "FTM"),
        "description": "Pontuação total decorre exatamente da combinação linear de FGM, FG3M e FTM.",
    },
)

# Grupos de redundância conhecidos (não necessariamente excluídos automaticamente)
REDUNDANCY_GROUPS: tuple[dict[str, object], ...] = (
    {
        "group": "Pontuação e Conversões",
        "columns": ("PTS", "FGM", "FG3M", "FTM"),
        "note": "Identidade linear exata na mesma partida (PTS = 2·FGM + FG3M + FTM).",
    },
    {
        "group": "Rebotes",
        "columns": ("REB", "OREB", "DREB"),
        "note": "Identidade linear exata (REB = OREB + DREB; r(DREB, REB) elevado).",
    },
    {
        "group": "Arremessos de Quadra",
        "columns": ("FGM", "FGA", "FG_PCT"),
        "note": "Relação determinística de razão (FG_PCT = FGM / FGA).",
    },
    {
        "group": "Arremessos de 3 Pontos",
        "columns": ("FG3M", "FG3A", "FG3_PCT"),
        "note": "Relação determinística de razão (FG3_PCT = FG3M / FG3A) e subconjunto de FG.",
    },
    {
        "group": "Lances Livres",
        "columns": ("FTM", "FTA", "FT_PCT"),
        "note": "Relação determinística de razão (FT_PCT = FTM / FTA) e forte colinearidade FTM×FTA.",
    },
)

# Regras determinísticas de reconstrução do alvo no Escopo A (contemporâneo)
_SCOPE_A_RECONSTRUCTORS: dict[str, dict[str, str]] = {
    "PTS": {
        "FGM": "Identidade linear determinística com o alvo (PTS = 2·FGM + FG3M + FTM).",
        "FG3M": "Identidade linear determinística com o alvo (PTS = 2·FGM + FG3M + FTM).",
        "FTM": "Identidade linear determinística com o alvo (PTS = 2·FGM + FG3M + FTM).",
    },
    "REB": {
        "OREB": "Identidade linear determinística com o alvo (REB = OREB + DREB).",
        "DREB": "Identidade linear determinística com o alvo (REB = OREB + DREB).",
    },
    "FGM": {
        "PTS": "Permite reconstrução linear exata do alvo junto a FG3M e FTM (FGM = (PTS − FG3M − FTM)/2).",
        "FG_PCT": "Permite reconstrução determinística do alvo junto a FGA (FGM = FGA · FG_PCT).",
    },
    "FG3M": {
        "PTS": "Permite reconstrução linear exata do alvo junto a FGM e FTM (FG3M = PTS − 2·FGM − FTM).",
        "FG3_PCT": "Permite reconstrução determinística do alvo junto a FG3A (FG3M = FG3A · FG3_PCT).",
    },
    "FTM": {
        "PTS": "Permite reconstrução linear exata do alvo junto a FGM e FG3M (FTM = PTS − 2·FGM − FG3M).",
        "FT_PCT": "Permite reconstrução determinística do alvo junto a FTA (FTM = FTA · FT_PCT).",
    },
    "OREB": {
        "REB": "Identidade linear exata com DREB (OREB = REB − DREB).",
    },
    "DREB": {
        "REB": "Identidade linear exata com OREB (DREB = REB − OREB).",
    },
    "FGA": {
        "FG_PCT": "Permite reconstrução determinística junto a FGM (FGA = FGM / FG_PCT).",
    },
    "FG3A": {
        "FG3_PCT": "Permite reconstrução determinística junto a FG3M (FG3A = FG3M / FG3_PCT).",
    },
    "FTA": {
        "FT_PCT": "Permite reconstrução determinística junto a FTM (FTA = FTM / FT_PCT).",
    },
    "FG_PCT": {
        "FGM": "Numerador definidor da razão-alvo (FG_PCT = FGM / FGA).",
        "FGA": "Denominador definidor da razão-alvo (FG_PCT = FGM / FGA).",
    },
    "FG3_PCT": {
        "FG3M": "Numerador definidor da razão-alvo (FG3_PCT = FG3M / FG3A).",
        "FG3A": "Denominador definidor da razão-alvo (FG3_PCT = FG3M / FG3A).",
    },
    "FT_PCT": {
        "FTM": "Numerador definidor da razão-alvo (FT_PCT = FTM / FTA).",
        "FTA": "Denominador definidor da razão-alvo (FT_PCT = FTM / FTA).",
    },
    "AST": {},
    "STL": {},
    "BLK": {},
    "PF": {},
    "TOV": {},
}

# Colunas de identificação/texto nunca elegíveis como preditores diretos
ALWAYS_EXCLUDED_IDENTIFIERS: dict[str, str] = {
    "TEAM_ID": "Identificador numérico da franquia (metadado, sem valor preditivo direto).",
    "GAME_ID": "Identificador da partida (metadado, risco de ordenação artificial).",
    "GAME_DATE": "Timestamp bruto da partida; utilizado apenas para ordenação e derivação de REST_DAYS.",
    "MATCHUP": "Texto de confronto; informação pré-jogo aproveitada via atributo binário IS_HOME.",
    "TEAM_NAME": "Rótulo textual completo da franquia (metadado).",
    "TEAM_ABBREVIATION": "Sigla da franquia (chave de agrupamento e filtro por equipe).",
}

# Colunas da própria partida t proibidas no Escopo B (ou pós-jogo/acumuladas no Escopo A)
POST_GAME_RECORD_COLS: dict[str, str] = {
    "WL": "Resultado binário da partida-alvo t (variável pós-jogo / alvo de classificação futuro).",
    "W": "Vitórias acumuladas até a partida t (já inclui o resultado WL_t da própria partida).",
    "L": "Derrotas acumuladas até a partida t (já inclui o resultado WL_t da própria partida).",
    "W_PCT": "Aproveitamento acumulado até a partida t (já inclui WL_t; elegível somente em t−1 via W_PCT_HIST).",
}


def get_scope_a_exclusions(target: str) -> dict[str, str]:
    """Devolve mapa `{coluna: motivo}` de exclusões por vazamento ou reconstrução no Escopo A."""
    target_u = str(target).strip().upper()
    if target_u not in P3_QUANTITATIVE_TARGETS:
        raise ValueError(f"Alvo inválido para regras de leakage: '{target}'.")

    exclusions: dict[str, str] = dict(ALWAYS_EXCLUDED_IDENTIFIERS)
    exclusions.update(POST_GAME_RECORD_COLS)
    exclusions[target_u] = "Variável-alvo contemporânea (Y_t) excluída dos preditores no Escopo A."
    for col, reason in _SCOPE_A_RECONSTRUCTORS.get(target_u, {}).items():
        if col not in exclusions:
            exclusions[col] = reason
    return exclusions


def get_scope_notice(scope: str) -> str:
    """Devolve o aviso metodológico oficial correspondente ao escopo analítico."""
    return SCOPE_NOTICES[scope]
