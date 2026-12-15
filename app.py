"""
app.py — Ponto de entrada (Application Factory) do NBA Analytics.

Toda a lógica analítica reside em `src/`, a construção de gráficos em
`src/visualization/` e o roteamento HTTP em `routes/`.
"""

from __future__ import annotations

import logging
import os

import numpy as np
from flask import Flask, render_template

from routes import register_all_routes
from routes.p3_helpers import format_ptbr, format_pval
from src.config import BASE_DIR, SECRET_KEY

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


def format_number(value, decimals: int = 2) -> str:
    """Formata números no padrão português (espaço nos milhares, vírgula decimal)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return f"{int(value):,}".replace(",", " ")
    try:
        text = f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)
    return text.replace(",", " ").replace(".", ",")


def create_app() -> Flask:
    """Fábrica da aplicação Flask (Application Factory Pattern)."""
    flask_app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    flask_app.config["SECRET_KEY"] = SECRET_KEY
    flask_app.jinja_env.filters["num"] = format_number
    flask_app.jinja_env.filters["p3_num"] = format_ptbr
    flask_app.jinja_env.filters["p3_pval"] = format_pval

    register_all_routes(flask_app)

    @flask_app.errorhandler(404)
    def not_found(_error):
        return render_template("base.html", not_found=True), 404

    return flask_app


app = create_app()


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=debug)
