"""
Pacote `routes` — Registro modular de rotas HTTP da aplicação NBA Analytics.
"""

from __future__ import annotations

from flask import Flask

from .descriptive import register as register_descriptive
from .outliers import register as register_outliers
from .overview import register as register_overview
from .projeto2 import register as register_projeto2
from .projeto3 import register as register_projeto3
from .quality import register as register_quality
from .theory import register as register_theory


def register_all_routes(app: Flask) -> None:
    """Registra todos os módulos de rotas na instância Flask."""
    register_overview(app)
    register_quality(app)
    register_outliers(app)
    register_descriptive(app)
    register_projeto2(app)
    register_projeto3(app)
    register_theory(app)
