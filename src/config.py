"""
config.py
=========
Configurações e constantes centralizadas da aplicação NBA Analytics.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

APP_NAME = "NBA Analytics"
APP_SUBTITLE = "UFAPE · Laboratório de Ciência de Dados"
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-key-change-me")

ACCENT_COLOR = "#f97316"  # laranja "bola de basquetebol"
CLUSTER_PALETTE = [
    "#f97316",  # Laranja destaque
    "#38bdf8",  # Azul ciano
    "#a3e635",  # Verde lima
    "#c084fc",  # Roxo
    "#f43f5e",  # Rosa/vermelho
    "#facc15",  # Amarelo
]
NOISE_COLOR = "#94a3b8"  # Cinza neutro para ruído do DBSCAN (-1)

ALL_TEAMS = "ALL"
# Conjunto padrão representativo para Partes 1 e 2 do Projeto 2 (editável livremente na UI)
DEFAULT_GROUP_TEAMS: tuple[str, ...] = ("BOS", "LAL", "GSW")
VALID_K_VALUES: tuple[int, ...] = (2, 3, 4)

# Estrutura da tabela descritiva: (grupo, [(chave, rótulo, notação)])
STAT_GROUPS = [
    ("Tendência Central", [
        ("mean", "Média", "x̄"),
        ("median", "Mediana", "Md"),
        ("mode", "Moda", "Mo"),
    ]),
    ("Posição", [
        ("min", "Mínimo", "min"),
        ("q1", "1.º Quartil", "Q1"),
        ("q3", "3.º Quartil", "Q3"),
        ("max", "Máximo", "max"),
    ]),
    ("Dispersão", [
        ("range", "Amplitude", "R"),
        ("iqr", "Amplitude Interquartil", "IQR"),
        ("variance", "Variância Amostral", "s²"),
        ("std", "Desvio Padrão Amostral", "s"),
        ("cv_pct", "Coeficiente de Variação", "CV%"),
    ]),
    ("Forma", [
        ("skewness", "Assimetria (Fisher-Pearson ajust.)", "G₁"),
    ]),
]

OUTLIER_METHODS = {
    "iqr": "IQR / Boxplot Moderado (k = 1,5)",
    "iqr_ext": "IQR / Boxplot Extremo (k = 3,0)",
    "zscore": "Z-Score Clássico (|z| > 3,0)",
    "mod_zscore": "Z-Score Modificado / MAD (|Mz| > 3,5)",
    "grubbs": "Teste de Grubbs (Sequencial Iterativo, α = 5%)",
    "ecod": "ECOD · Distribuição Acumulada Empírica (5%)",
    "knn": "K-NN · K-Nearest Neighbors (k = 5, 5%)",
    "dbscan": "DBSCAN · Agrupamento por Densidade (Ruído)",
    "lof": "LOF · Local Outlier Factor (k = 20, 5%)",
}

