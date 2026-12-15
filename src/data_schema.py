"""
data_schema.py
==============
Constantes de caminho, esquema do conjunto de dados NBA, regras de tipo/domínio
e dicionário completo de metadados para exibição e auditoria.
"""

from __future__ import annotations

from pathlib import Path

# ------------------------------------------------------------------
# Caminhos e constantes do projeto
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_PATH = RAW_DIR / "stats_times_regular_final - stats_times_regular_final.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "nba_cleaned.csv"

# Variáveis-alvo obrigatórias da análise (box score e clustering)
TARGET_VARS: list[str] = ["PTS", "REB", "AST", "STL", "BLK", "PF", "FG3M"]
TEAM_COL = "TEAM_ABBREVIATION"

# Variáveis de contagem (nunca negativas; zero pode ser desempenho legítimo)
COUNT_VARS: tuple[str, ...] = (
    "W", "L", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA",
    "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS",
)
# Variáveis que admitem valores negativos legítimos (caso presentes em datasets futuros)
SIGNED_NUMERIC_VARS: tuple[str, ...] = ("PLUS_MINUS",)
# Colunas percentuais [0, 1] e suas fórmulas de verificação (numerador, denominador)
PCT_RELATIONS: dict[str, tuple[str, str]] = {
    "FG_PCT": ("FGM", "FGA"),
    "FG3_PCT": ("FG3M", "FG3A"),
    "FT_PCT": ("FTM", "FTA"),
}
PCT_VARS: tuple[str, ...] = ("W_PCT", "FG_PCT", "FG3_PCT", "FT_PCT")

# Tolerância para validação de proporções contra razão num/den:
# Na base oficial da NBA (3 casas decimais), o erro teórico de arredondamento é <= 0.0005
# (observado máximo 0.0005 em 2.238 linhas); 0.002 oferece margem conservadora sem mascarar erros maiores.
PCT_TOLERANCE = 0.002

# Papéis analíticos para documentação e prevenção de vazamento de dados (data leakage)
ID_COLS: tuple[str, ...] = ("TEAM_ID", "GAME_ID")
TEMPORAL_COLS: tuple[str, ...] = ("GAME_DATE",)
CATEGORICAL_COLS: tuple[str, ...] = ("TEAM_ABBREVIATION", "TEAM_NAME", "MATCHUP", "WL")
AUX_METADATA_COLS: tuple[str, ...] = (
    "TEAM_ID", "GAME_ID", "GAME_DATE", "TEAM_NAME", "MATCHUP", "TEAM_ABBREVIATION"
)

# ------------------------------------------------------------------
# Dicionário de metadados completo (siglas NBA preservadas + nomes em PT-BR)
# ------------------------------------------------------------------
DATA_DICTIONARY: dict[str, dict[str, str]] = {
    "TEAM_ID": {
        "orig_name": "Team_ID",
        "label": "ID do Time",
        "desc": "Identificador numérico único da franquia na NBA.",
        "type": "Categórica nominal (Identificador)",
        "dtype": "int64",
        "unit": "—",
        "domain": "Inteiro positivo",
        "role": "Identificador",
        "transformation": "Nome normalizado para maiúsculas; preservado para rastreabilidade e chaves.",
    },
    "GAME_ID": {
        "orig_name": "Game_ID",
        "label": "ID do Jogo",
        "desc": "Identificador único da partida (compartilhado pelas 2 equipes do confronto).",
        "type": "Categórica nominal (Identificador)",
        "dtype": "int64",
        "unit": "—",
        "domain": "Inteiro positivo",
        "role": "Identificador",
        "transformation": "Nome normalizado para maiúsculas; compõe a chave (GAME_ID, TEAM_ID).",
    },
    "GAME_DATE": {
        "orig_name": "GAME_DATE",
        "label": "Data do Jogo",
        "desc": "Data em que a partida foi disputada.",
        "type": "Temporal",
        "dtype": "datetime64[ns]",
        "unit": "AAAA-MM-DD",
        "domain": "Data válida do calendário",
        "role": "Atributo Temporal",
        "transformation": "Convertida com pandas.to_datetime e usada na ordenação cronológica.",
    },
    "TEAM_ABBREVIATION": {
        "orig_name": "Derivada (MATCHUP / TEAM_NAME)",
        "label": "Sigla do Time",
        "desc": "Sigla oficial de 3 letras da franquia NBA.",
        "type": "Categórica nominal",
        "dtype": "object (str)",
        "unit": "—",
        "domain": "3 letras maiúsculas",
        "role": "Metadado Auxiliar / Filtro",
        "transformation": "Extraída de MATCHUP (ou abreviada de TEAM_NAME) para filtros e agrupamentos.",
    },
    "TEAM_NAME": {
        "orig_name": "TEAM_NAME",
        "label": "Nome do Time",
        "desc": "Nome completo da franquia NBA.",
        "type": "Categórica nominal",
        "dtype": "object (str)",
        "unit": "—",
        "domain": "Texto não vazio",
        "role": "Metadado Auxiliar",
        "transformation": "Remoção de espaços extras nas extremidades (strip).",
    },
    "MATCHUP": {
        "orig_name": "MATCHUP",
        "label": "Confronto",
        "desc": "Equipes e mando de quadra (vs. mandante / @ visitante).",
        "type": "Categórica nominal",
        "dtype": "object (str)",
        "unit": "—",
        "domain": "SIGLA (vs.|@) SIGLA",
        "role": "Metadado Auxiliar",
        "transformation": "Remoção de espaços extras; origem da coluna TEAM_ABBREVIATION.",
    },
    "WL": {
        "orig_name": "WL",
        "label": "Resultado (V/D)",
        "desc": (
            "Indicador binário de resultado da equipe na partida: 1 = vitória, 0 = derrota. "
            "Embora armazenado como inteiro, é categórico binário (não quantitativo contínuo)."
        ),
        "type": "Categórica binária",
        "dtype": "Int64",
        "unit": "0 (Derrota) / 1 (Vitória)",
        "domain": "{0, 1}",
        "role": "Categórica Binária (Alvo Supervisionado)",
        "transformation": "Conversão defensiva ('W'→1, 'L'→0, '0'/'1'→0/1); inválidos viram <NA>.",
    },
    "W": {
        "orig_name": "W",
        "label": "Vitórias Acumuladas",
        "desc": "Total de vitórias acumuladas da equipe na temporada até a partida.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "vitórias",
        "domain": "Inteiro ≥ 0",
        "role": "Quantitativa (Pós-jogo / Risco de leakage para WL)",
        "transformation": "Validação de não negatividade e consistência sequencial com WL.",
    },
    "L": {
        "orig_name": "L",
        "label": "Derrotas Acumuladas",
        "desc": "Total de derrotas acumuladas da equipe na temporada até a partida.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "derrotas",
        "domain": "Inteiro ≥ 0",
        "role": "Quantitativa (Pós-jogo / Risco de leakage para WL)",
        "transformation": "Validação de não negatividade e consistência sequencial com WL.",
    },
    "W_PCT": {
        "orig_name": "W_PCT",
        "label": "Aproveitamento (Vitórias)",
        "desc": "Proporção acumulada de vitórias na temporada: W / (W + L).",
        "type": "Quantitativa contínua",
        "dtype": "float64",
        "unit": "proporção (0–1)",
        "domain": "[0, 1]",
        "role": "Quantitativa (Pós-jogo / Derivada de W e L)",
        "transformation": "Correção de escala validada contra W/(W+L) (÷1000 ou ÷100 quando aplicável).",
    },
    "MIN": {
        "orig_name": "MIN",
        "label": "Minutos Jogados",
        "desc": "Minutos totais da equipe na partida (~240 min em tempo regulamentar + 25 min por prorrogação).",
        "type": "Quantitativa contínua",
        "dtype": "float64",
        "unit": "min",
        "domain": "> 0",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Conversão numérica; negativos viram NaN.",
    },
    "FGM": {
        "orig_name": "FGM",
        "label": "Arremessos Convertidos",
        "desc": "Arremessos de quadra convertidos (2 e 3 pontos).",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "0 ≤ FGM ≤ FGA",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade e FGM ≤ FGA.",
    },
    "FGA": {
        "orig_name": "FGA",
        "label": "Arremessos Tentados",
        "desc": "Total de arremessos de quadra tentados.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "FGA ≥ FGM ≥ 0",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade e consistência com FGM.",
    },
    "FG_PCT": {
        "orig_name": "FG_PCT",
        "label": "% Arremessos de Quadra",
        "desc": "Eficiência nos arremessos de quadra (FGM / FGA).",
        "type": "Quantitativa contínua",
        "dtype": "float64",
        "unit": "proporção (0–1)",
        "domain": "[0, 1]",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Correção de escala validada contra FGM/FGA (tolerância 0,006).",
    },
    "FG3M": {
        "orig_name": "FG3M",
        "label": "Cestas de 3 Pontos Convertidas",
        "desc": "Arremessos de 3 pontos convertidos.",
        "type": "Quantitativa discreta",
        "dtype": "float64",
        "unit": "contagem",
        "domain": "0 ≤ FG3M ≤ FG3A, FGM",
        "role": "Alvo (Análise & Clustering)",
        "transformation": "Validação de não negatividade; zeros preservados.",
    },
    "FG3A": {
        "orig_name": "FG3A",
        "label": "Cestas de 3 Pontos Tentadas",
        "desc": "Arremessos de 3 pontos tentados.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "FG3A ≥ FG3M ≥ 0, FG3A ≤ FGA",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade e consistência com FGA.",
    },
    "FG3_PCT": {
        "orig_name": "FG3_PCT",
        "label": "% Cestas de 3 Pontos",
        "desc": "Eficiência nos arremessos de 3 pontos (FG3M / FG3A).",
        "type": "Quantitativa contínua",
        "dtype": "float64",
        "unit": "proporção (0–1)",
        "domain": "[0, 1]",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Correção de escala validada contra FG3M/FG3A (tolerância 0,006).",
    },
    "FTM": {
        "orig_name": "FTM",
        "label": "Lances Livres Convertidos",
        "desc": "Lances livres convertidos.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "0 ≤ FTM ≤ FTA",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade e FTM ≤ FTA.",
    },
    "FTA": {
        "orig_name": "FTA",
        "label": "Lances Livres Tentados",
        "desc": "Lances livres tentados.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "FTA ≥ FTM ≥ 0",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade.",
    },
    "FT_PCT": {
        "orig_name": "FT_PCT",
        "label": "% Lances Livres",
        "desc": "Eficiência nos lances livres (FTM / FTA).",
        "type": "Quantitativa contínua",
        "dtype": "float64",
        "unit": "proporção (0–1)",
        "domain": "[0, 1]",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Correção de escala validada contra FTM/FTA (tolerância 0,006).",
    },
    "OREB": {
        "orig_name": "OREB",
        "label": "Rebotes Ofensivos",
        "desc": "Rebotes conquistados no ataque.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade e soma REB = OREB + DREB.",
    },
    "DREB": {
        "orig_name": "DREB",
        "label": "Rebotes Defensivos",
        "desc": "Rebotes conquistados na defesa.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade e soma REB = OREB + DREB.",
    },
    "REB": {
        "orig_name": "REB",
        "label": "Rebotes Totais",
        "desc": "Rebotes totais (OREB + DREB).",
        "type": "Quantitativa discreta",
        "dtype": "float64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0 (REB = OREB + DREB)",
        "role": "Alvo (Análise & Clustering)",
        "transformation": "Validação de não negatividade e consistência aditiva.",
    },
    "AST": {
        "orig_name": "AST",
        "label": "Assistências",
        "desc": "Passes que resultaram diretamente em cesta convertida.",
        "type": "Quantitativa discreta",
        "dtype": "float64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0",
        "role": "Alvo (Análise & Clustering)",
        "transformation": "Validação de não negatividade; zeros preservados.",
    },
    "STL": {
        "orig_name": "STL",
        "label": "Roubos de Bola",
        "desc": "Recuperações de posse sobre o adversário.",
        "type": "Quantitativa discreta",
        "dtype": "float64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0",
        "role": "Alvo (Análise & Clustering)",
        "transformation": "Validação de não negatividade; zeros legítimos preservados.",
    },
    "BLK": {
        "orig_name": "BLK",
        "label": "Tocos (Bloqueios)",
        "desc": "Arremessos adversários bloqueados.",
        "type": "Quantitativa discreta",
        "dtype": "float64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0",
        "role": "Alvo (Análise & Clustering)",
        "transformation": "Validação de não negatividade; zeros legítimos preservados.",
    },
    "TOV": {
        "orig_name": "TOV",
        "label": "Turnovers (Perdas)",
        "desc": "Perdas de posse de bola cometidas na partida.",
        "type": "Quantitativa discreta",
        "dtype": "float64 / int64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0",
        "role": "Quantitativa / Potencial Preditor",
        "transformation": "Validação de não negatividade.",
    },
    "PF": {
        "orig_name": "PF",
        "label": "Faltas Pessoais",
        "desc": "Faltas pessoais cometidas pela equipe.",
        "type": "Quantitativa discreta",
        "dtype": "float64",
        "unit": "contagem",
        "domain": "Inteiro ≥ 0",
        "role": "Alvo (Análise & Clustering)",
        "transformation": "Validação de não negatividade.",
    },
    "PTS": {
        "orig_name": "PTS",
        "label": "Pontos",
        "desc": "Total de pontos marcados (2·FGM + FG3M + FTM).",
        "type": "Quantitativa discreta",
        "dtype": "float64",
        "unit": "pontos",
        "domain": "Inteiro ≥ 0 (PTS = 2·FGM + FG3M + FTM)",
        "role": "Alvo (Análise & Clustering)",
        "transformation": "Validação de não negatividade e identidade de pontuação.",
    },
}
