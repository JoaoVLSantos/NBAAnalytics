"""
tests/test_ui_and_math.py
=========================
Testes de regressão da Etapa 7: renderização matemática (KaTeX), acessibilidade,
navegação, terminologia PT-BR, formatação padronizada de tabelas e tema Plotly.
"""

from __future__ import annotations

import json
import pathlib
import re
import unittest

from app import app
from src.clustering import compare_algorithms, prepare_clustering_data, run_clustering
from src.config import DEFAULT_GROUP_TEAMS
from src.data_store import get_clean_df, get_target_variables
from src.descriptive_service import build_descriptive_bundle
from src.visualization.clustering_charts import build_cluster_scatter_figure
from src.visualization.clustering_comparison_charts import build_algorithms_comparison_figure


class TestUiAndMath(unittest.TestCase):
    """Valida os requisitos GERAL-003, GERAL-004, GERAL-006 e GERAL-007."""

    @classmethod
    def setUpClass(cls) -> None:
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_base_template_katex_accessibility_and_navbar(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        self.assertIn('<html lang="pt-BR"', html)
        self.assertIn('rel="icon" type="image/svg+xml"', html)
        self.assertIn('href="#main-content"', html)
        self.assertIn('<main id="main-content"', html)
        self.assertIn('id="app-loading-pill"', html)
        self.assertEqual(html.count("katex.min.css"), 1)
        self.assertEqual(html.count("katex.min.js"), 1)
        self.assertEqual(html.count("auto-render.min.js"), 1)
        self.assertEqual(html.count("plotly-2.27.0.min.js"), 1)
        self.assertNotIn("MathJax", html)
        self.assertNotIn("mathjax", html)

        # Barra principal preserva exatamente 4 nós raiz: Início, Projeto 1, Projeto 2 e Projeto 3
        self.assertIn('id="nav-index"', html)
        self.assertIn('id="nav-projeto1"', html)
        self.assertIn('id="nav-projeto2"', html)
        self.assertIn('id="nav-projeto3"', html)
        self.assertIn('aria-haspopup="true"', html)

    def test_js_and_css_structural_contracts(self) -> None:
        js = pathlib.Path("static/js/charts.js").read_text(encoding="utf-8")
        css = pathlib.Path("static/css/style.css").read_text(encoding="utf-8")

        self.assertIn("global.renderMath = renderMath;", js)
        self.assertIn('left: "$$"', js)
        self.assertIn('left: "\\\\["', js)
        self.assertIn('left: "\\\\("', js)
        self.assertIn('left: "$"', js)
        self.assertIn("throwOnError: false", js)
        self.assertIn("trust: false", js)
        self.assertIn('"code"', js)
        self.assertIn("js-plotly-plot", js)
        self.assertIn("Escape", js)
        self.assertIn('addEventListener("toggle"', js)
        self.assertIn("showLoadingIndicator", js)

        for selector in (".skip-link", ":focus-visible", ".math-block", ".katex-display", ".symbol-exact", ".loading-pill[hidden]"):
            self.assertIn(selector, css)

    def test_latex_delimiters_and_safe_formulas_across_routes(self) -> None:
        math_routes = (
            "/teoria",
            "/projeto2/teoria",
            "/descritiva?tab=univariada&team=BOS&variable=PTS",
            "/descritiva?tab=assimetria&team=BOS&variable=PTS",
            "/descritiva?tab=cv&comp_teams=BOS,LAL,GSW",
            "/descritiva?tab=comparacao&comp_teams=BOS,LAL,GSW",
            "/projeto2/parte1?teams=BOS,LAL,GSW&k=3",
            "/projeto2/parte2?algo=gmm&teams=BOS,LAL,GSW&k=3",
        )
        for route in math_routes:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Falha em {route}")
            html = resp.get_data(as_text=True)
            has_delim = ("\\[" in html) or ("\\(" in html) or ("$$" in html) or bool(re.search(r"\$[^$\n]+\$", html))
            self.assertTrue(has_delim, f"Delimitadores KaTeX ausentes em {route}")
            self.assertNotIn("Traceback", html)
            self.assertNotIn("undefined", html.lower())

        # Nenhuma página teórica deve vazar variáveis crus como Y_obs sem LaTeX
        t1 = self.client.get("/teoria").get_data(as_text=True)
        self.assertIn(r"\(Y = (Y_{\text{obs}}, Y_{\text{mis}})\)", t1)
        self.assertNotIn("<code>Y = (Y_obs, Y_mis)</code>", t1)

    def test_ptbr_terminology_and_table_formatting(self) -> None:
        routes = (
            "/",
            "/qualidade?sim=real",
            "/outliers?scope=multivariate&team=ALL&method=ecod",
            "/descritiva?tab=univariada&team=BOS&variable=PTS",
            "/teoria",
            "/projeto2/parte1?teams=BOS,LAL,GSW&k=3",
            "/projeto2/parte2?algo=dbscan&teams=BOS,LAL,GSW&eps=1.8&min_samples=3",
            "/projeto2/parte3?algorithm=dbscan&eps=1.8&min_samples=4",
            "/projeto2/comparacao?k=3&eps=1.8&min_samples=3",
            "/projeto2/teoria",
        )
        forbidden_ptpt = re.compile(
            r"\b(registos|registo|ficheiro|ficheiros|deteção|equipa|equipas|ressaltos|triplos|utilizador|ecrã|em falta)\b",
            re.IGNORECASE,
        )
        for route in routes:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Falha em {route}")
            html = resp.get_data(as_text=True)
            match = forbidden_ptpt.search(html)
            self.assertIsNone(match, f"Termo PT-PT encontrado em {route}: {match.group(0) if match else ''}")
            self.assertIsNone(re.search(r">\s*N/D\s*<", html), f"Badge legado N/D em {route}")

        # DBSCAN degenerado em Parte 3 exibe "Indefinido" explícito para Silhouette
        html_p3_deg = self.client.get("/projeto2/parte3?algorithm=dbscan&eps=1.8&min_samples=4").get_data(as_text=True)
        self.assertIn("Indefinido", html_p3_deg)

        # Parte 2 DBSCAN preserva wrap responsivo no badge de quantis k-NN
        html_p2_db = self.client.get("/projeto2/parte2?algo=dbscan&teams=BOS,LAL,GSW&eps=1.8&min_samples=3").get_data(as_text=True)
        self.assertIn("badge badge-soft font-monospace text-wrap", html_p2_db)

        # Tabela de registros em /outliers preserva IDs brutos inteiros sem vírgula decimal nem espaços
        html_out = self.client.get("/outliers?scope=multivariate&team=ALL&method=ecod").get_data(as_text=True)
        self.assertIsNotNone(re.search(r'<td class="font-monospace">\s*\d{8,12}\s*</td>', html_out))
        self.assertNotIn("2 25", html_out)  # GAME_ID não deve receber separador de milhar

    def test_interactive_filters_and_plotly_legend_theme(self) -> None:
        resp_pca = self.client.post(
            "/projeto2/parte1",
            data={"teams": "BOS,LAL,GSW", "k": "4", "variable": "PTS", "scatter_mode": "pca"},
        )
        self.assertEqual(resp_pca.status_code, 200)
        html_pca = resp_pca.get_data(as_text=True)
        self.assertIn("PCA 2D", html_pca)
        self.assertIn('value="4" selected', html_pca)

        # Garante legenda abaixo do eixo X (sem sobreposição ao título) nos gráficos padronizados
        df = get_clean_df()
        target_vars = get_target_variables()
        prep = prepare_clustering_data(df, scope="selected_teams", teams=list(DEFAULT_GROUP_TEAMS), features=target_vars)
        res = run_clustering(prep, algorithm="kmeans", n_clusters=3)
        fig_scatter = json.loads(build_cluster_scatter_figure(prep, res, "PTS", "AST"))
        self.assertLess(fig_scatter["layout"]["legend"]["y"], 0)
        self.assertEqual(fig_scatter["layout"]["legend"]["yanchor"], "top")
        self.assertTrue(fig_scatter["layout"]["xaxis"]["automargin"])
        self.assertTrue(fig_scatter["layout"]["yaxis"]["automargin"])

        prep_all = prepare_clustering_data(df, scope="all_teams", features=target_vars)
        comp = compare_algorithms(prep_all, n_clusters=3, eps=1.8, min_samples=3)
        fig_comp = json.loads(build_algorithms_comparison_figure(comp))
        self.assertLess(fig_comp["layout"]["legend"]["y"], 0)

        bundle = build_descriptive_bundle(
            df,
            team="BOS",
            variable="PTS",
            comp_teams=list(DEFAULT_GROUP_TEAMS),
            target_vars=target_vars,
        )
        fig_kde = json.loads(bundle["charts"]["kde_hist"])
        self.assertLess(fig_kde["layout"]["legend"]["y"], 0)


if __name__ == "__main__":
    unittest.main()
