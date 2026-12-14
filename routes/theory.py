"""
routes/theory.py
================
Rota `/teoria`: fundamentação teórica do Projeto 1 e referência cruzada para o Projeto 2.
"""

from __future__ import annotations

from flask import Flask, render_template

from src.clustering.theory import KMEANS_THEORY_ITEMS, PROJECT2_ALGORITHMS_THEORY
from src.missing_analysis import MISSING_INFERENTIAL_CAVEATS, MISSING_MECHANISMS, MISSING_TESTS_GUIDE
from src.outlier_detection import OUTLIER_THEORY_GUIDE


def register(app: Flask) -> None:
    """Registra a rota `/teoria`."""

    @app.route("/teoria", endpoint="teoria")
    def teoria():
        """Explicações e base teórica dos mecanismos de missing, testes, outliers e clustering."""
        return render_template(
            "theory.html",
            mechanisms=MISSING_MECHANISMS,
            caveats=MISSING_INFERENTIAL_CAVEATS,
            tests_guide=MISSING_TESTS_GUIDE,
            theory_guide=OUTLIER_THEORY_GUIDE,
            kmeans_theory=KMEANS_THEORY_ITEMS,
            clustering_algorithms_theory=PROJECT2_ALGORITHMS_THEORY,
        )
