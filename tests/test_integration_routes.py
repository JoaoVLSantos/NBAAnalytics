"""
Testes de integração da aplicação Flask (`app.py`), cobrindo todas as rotas,
filtros (GET/POST), modos de simulação, estratégias de imputação e métodos de outliers.
"""

from __future__ import annotations

import unittest

from app import app


class TestIntegrationRoutes(unittest.TestCase):
    """Valida o funcionamento end-to-end das rotas HTTP e templates Jinja2."""

    @classmethod
    def setUpClass(cls) -> None:
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_home_route(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("NBA", html)
        self.assertIn("Dicionário", html)
        self.assertIn("2025-10-21", html)
        self.assertIn("2026-03-29", html)
        self.assertIn("Categórica binária", html)
        self.assertNotIn("00:00:00", html)

    def test_qualidade_route_and_simulation_modes(self) -> None:
        resp_real = self.client.get("/qualidade?sim=real&variable=PTS&strategy=median")
        self.assertEqual(resp_real.status_code, 200)
        html_real = resp_real.get_data(as_text=True)
        self.assertIn("Teste não aplicável", html_real)
        self.assertIn("Não aplicável", html_real)
        self.assertNotIn("p-valor = 1,0000", html_real)
        self.assertIn("domain-rules-table", html_real)
        self.assertIn("treatment-policy-section", html_real)
        self.assertIn("554.0", html_real)
        self.assertIn("0.554", html_real)
        self.assertNotIn("Infinity", html_real)

        for sim in ("mcar", "mar"):
            resp = self.client.get(f"/qualidade?sim={sim}&variable=PTS&strategy=median")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("Simulação Didática", html)
            self.assertIn("Teste de Little", html)
            self.assertIn("Jamshidian", html)
            self.assertIn("Listing", html)
            self.assertIn("Fairclough", html)
            self.assertIn("p-valor =", html)
            self.assertNotIn("Infinity", html)

    def test_outliers_route_all_methods(self) -> None:
        methods = (
            "iqr",
            "iqr_ext",
            "zscore",
            "mod_zscore",
            "grubbs",
            "ecod",
            "knn",
            "dbscan",
            "lof",
        )
        for method in methods:
            resp = self.client.get(f"/outliers?scope=univariate&team=BOS&variable=PTS&method={method}")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("column-outliers-table", html)
            self.assertIn("methods-comparison-table", html)
            self.assertNotIn(" 00:00:00", html)
            self.assertNotIn("Infinity", html)

        # Alternância para Escopo Multivariado (7D) com PCA e Scatter XxY e alteração de contamination
        for mode in ("pca", "scatter"):
            resp_mv = self.client.post(
                "/outliers",
                data={
                    "scope": "multivariate",
                    "team": "ALL",
                    "method": "ecod",
                    "contamination": "0.01",
                    "vis_mode": mode,
                    "vis_x": "PTS",
                    "vis_y": "AST",
                },
            )
            self.assertEqual(resp_mv.status_code, 200)
            html_mv = resp_mv.get_data(as_text=True)
            self.assertIn("Escopo 2: Análise Multivariada (7D)", html_mv)
            self.assertIn("jaccard-matrix-table", html_mv)
            self.assertIn("GAME_ID", html_mv)
            self.assertIn("TEAM_ID", html_mv)
            self.assertNotIn("Infinity", html_mv)

        # DBSCAN multivariado com eps/min_samples explícitos e método univariado em fallback defensivo
        resp_db = self.client.get("/outliers?scope=multivariate&team=GROUP_DEFAULT&method=iqr")
        self.assertEqual(resp_db.status_code, 200)
        self.assertIn("Multivariado (7D)", resp_db.get_data(as_text=True))

    def test_descritiva_route_get_and_post(self) -> None:
        for tab_id, expected in (
            ("univariada", "Boxplot Completo"),
            ("comparacao", "team-comparison-table"),
            ("assimetria", "skewness-matrix-table"),
            ("cv", "cv-matrix-table"),
            ("iqr", "iqr-mandatory-table"),
            ("sintese", "Síntese Analítica Integrada"),
        ):
            resp = self.client.get(
                f"/descritiva?tab={tab_id}&team=LAL&variable=PTS&comp_teams=BOS,LAL,GSW&zscore_mode=1&z_ref=league"
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn(expected, html)
            self.assertNotIn("Infinity", html)

        resp_post = self.client.post(
            "/descritiva",
            data={
                "tab": "comparacao",
                "team": "BOS",
                "variable": "AST",
                "comp_teams": ["BOS", "GSW", "DEN"],
                "bar_metric": "cv_pct",
                "zscore_mode": "0",
                "z_ref": "group",
                "iqr_k": "3.0",
            },
        )
        self.assertEqual(resp_post.status_code, 200)
        html_post = resp_post.get_data(as_text=True)
        self.assertIn("BOS", html_post)
        self.assertIn("DEN", html_post)
        self.assertNotIn("Infinity", html_post)

    def test_teoria_route_and_deep_links(self) -> None:
        resp = self.client.get("/teoria")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("MCAR", html)
        self.assertIn("MAR", html)
        self.assertIn("MNAR", html)
        self.assertIn("little_test.py", html)
        self.assertIn("jamshidian_jalal.py", html)
        self.assertIn("listing_schlittgen.py", html)
        self.assertIn("fairclough_logistic.py", html)
        self.assertIn("Limites Inferenciais", html)
        self.assertIn("Teste de Grubbs", html)
        self.assertIn("/qualidade", html)
        self.assertIn("/outliers", html)
        self.assertIn("/projeto2", html)

    def test_projeto2_route_parts_and_algorithms(self) -> None:
        # Verifica os 3 itens principais da navbar (Início, Projeto 1, Projeto 2)
        home_html = self.client.get("/").get_data(as_text=True)
        self.assertIn("id=\"nav-index\"", home_html)
        self.assertIn("id=\"nav-projeto1\"", home_html)
        self.assertIn("id=\"nav-projeto2\"", home_html)
        self.assertIn("/projeto2/parte1", home_html)
        self.assertIn("/projeto2/parte2", home_html)
        self.assertIn("/projeto2/parte3", home_html)
        self.assertIn("/projeto2/comparacao", home_html)
        self.assertIn("/projeto2/teoria", home_html)

        # Visão Geral do Projeto 2
        self.assertEqual(self.client.get("/projeto2").status_code, 200)

        # Parte 1: K-Means (GET e POST)
        resp_p1 = self.client.get("/projeto2/parte1?teams=BOS,LAL&k=3")
        self.assertEqual(resp_p1.status_code, 200)
        html_p1 = resp_p1.get_data(as_text=True)
        self.assertIn("Silhouette Score", html_p1)
        self.assertIn("p2-conclusao-estruturada", html_p1)
        self.assertIn("p2-aprofundamentos", html_p1)
        self.assertIn("Quais equipes possuem perfis estatísticos semelhantes?", html_p1)
        self.assertNotIn(" 00:00:00", html_p1)
        self.assertNotIn("Infinity", html_p1)

        # Parte 2: Sub-abas independentes para os 4 algoritmos + K=2..4 e matrizes
        for algo in ("hierarchical", "dbscan", "gmm", "spectral"):
            resp_p2 = self.client.get(f"/projeto2/parte2?algo={algo}&teams=BOS,LAL&k=3")
            self.assertEqual(resp_p2.status_code, 200)
            html_p2 = resp_p2.get_data(as_text=True)
            self.assertIn("Perfis Estatísticos Identificados", html_p2)
            self.assertIn("feature-leaders-table", html_p2)
            self.assertIn("team-cluster-matrix-table", html_p2)
            if algo == "dbscan":
                self.assertIn("dbscan-grid-table", html_p2)
            else:
                self.assertIn("k-comparison-table", html_p2)
                if algo == "gmm":
                    self.assertIn("gmm-covariances-table", html_p2)

        # Parte 3: Todos os 30 times via POST + K=2..4 + consistência DBSCAN
        resp_p3 = self.client.post(
            "/projeto2/parte3",
            data={"algorithm": "kmeans", "k": "4", "variable": "PTS"},
        )
        self.assertEqual(resp_p3.status_code, 200)
        html_p3 = resp_p3.get_data(as_text=True)
        self.assertIn("Franquias (30 times)", html_p3)
        self.assertIn("k-comparison-table", html_p3)
        self.assertIn("feature-leaders-table", html_p3)

        # Consistência obrigatória entre /projeto2/parte3 e /projeto2/comparacao para DBSCAN (min_samples=4)
        resp_p3_db = self.client.get("/projeto2/parte3?algorithm=dbscan&eps=1.8&min_samples=4")
        self.assertEqual(resp_p3_db.status_code, 200)
        html_p3_db = resp_p3_db.get_data(as_text=True)
        self.assertIn("0/30", html_p3_db)
        self.assertIn("0,0%", html_p3_db)

        # Comparação dos 5 algoritmos (Partidas vs Equipes) com Cobertura e ARI
        resp_comp = self.client.get("/projeto2/comparacao?k=3&eps=1.8&min_samples=3")
        self.assertEqual(resp_comp.status_code, 200)
        comp_html = resp_comp.get_data(as_text=True)
        self.assertIn("Nível 1", comp_html)
        self.assertIn("Nível 2", comp_html)
        self.assertIn("Cobertura", comp_html)
        self.assertIn("Maior Silhouette (cobertura 100%)", comp_html)
        self.assertNotIn("Melhor Global (100%)", comp_html)
        self.assertIn("comp-ari-section", comp_html)
        self.assertIn("comp-general-conclusion", comp_html)
        self.assertIn("40,0%", comp_html)
        self.assertIn("12/30", comp_html)

        resp_comp_ms4 = self.client.get("/projeto2/comparacao?k=3&eps=1.8&min_samples=4")
        self.assertEqual(resp_comp_ms4.status_code, 200)
        self.assertIn("0/30", resp_comp_ms4.get_data(as_text=True))

        # Fundamentação Teórica
        resp_teoria = self.client.get("/projeto2/teoria")
        self.assertEqual(resp_teoria.status_code, 200)
        teoria_html = resp_teoria.get_data(as_text=True)
        self.assertIn("Fundamentos Teóricos do K-Means", teoria_html)
        self.assertIn("teoria-referencias", teoria_html)

    def test_defensive_fallback_on_invalid_params_and_404(self) -> None:
        resp_invalid = self.client.get("/outliers?team=INVALID_TEAM&variable=INVALID_VAR&method=INVALID_M")
        self.assertEqual(resp_invalid.status_code, 200)

        resp_p2_invalid = self.client.get("/projeto2/parte2?algo=INVALID&k=99")
        self.assertEqual(resp_p2_invalid.status_code, 200)

        resp_404 = self.client.get("/rota-inexistente-xyz")
        self.assertEqual(resp_404.status_code, 404)


if __name__ == "__main__":
    unittest.main()
