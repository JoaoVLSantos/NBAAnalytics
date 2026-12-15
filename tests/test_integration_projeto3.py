"""
tests/test_integration_projeto3.py
==================================
Testes HTTP, de interface, visualização Plotly/KaTeX, segurança contra Data Leakage
e regressão da etapa P3-E07 (Projeto 3 — Feature Selection).
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import unittest

from app import app
from routes.p3_helpers import format_pval
from src.feature_selection import clear_fs_caches, get_cache_stats, run_selection_evaluation


FORBIDDEN_PTPT = re.compile(
    r"\b(registos|registo|ficheiro|ficheiros|deteção|equipa|equipas|ressaltos|triplos|utilizador|ecrã|em falta)\b",
    re.IGNORECASE,
)


def _extract_plotly_payloads(html: str) -> list[dict]:
    """Extrai e valida payloads JSON passados a `renderPlotlyChart(..., {...})`."""
    matches = re.findall(r'renderPlotlyChart\("[^"]+",\s*(\{.*?\})\);', html)
    out = []
    for raw in matches:
        parsed = json.loads(raw)
        # Re-serializa estritamente sem permitir NaN/Infinity
        json.dumps(parsed, allow_nan=False)
        out.append(parsed)
    return out


class TestProjeto3WebIntegration(unittest.TestCase):
    """Cobertura completa das 12 páginas, controles, casos especiais e regressões do P3."""

    @classmethod
    def setUpClass(cls) -> None:
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_navbar_twelve_entries_home_and_no_auto_heavy_execution(self) -> None:
        clear_fs_caches()
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        h_html = r_home.get_data(as_text=True)
        self.assertIn('id="nav-projeto3"', h_html)
        self.assertIn('id="home-btn-projeto3"', h_html)
        for sub_href in (
            "/projeto3",
            "/projeto3/preparacao",
            "/projeto3/metodo/pearson",
            "/projeto3/metodo/spearman",
            "/projeto3/metodo/significancia",
            "/projeto3/metodo/vif",
            "/projeto3/metodo/mutual-information",
            "/projeto3/metodo/random-forest",
            "/projeto3/metodo/lasso",
            "/projeto3/hibrido",
            "/projeto3/diagnosticos",
            "/projeto3/teoria",
        ):
            self.assertIn(sub_href, h_html)
        self.assertEqual(get_cache_stats()["method_cache"]["currsize"], 0)

        r_ov = self.client.get("/projeto3")
        self.assertEqual(r_ov.status_code, 200)
        ov_html = r_ov.get_data(as_text=True)
        self.assertIn("Feature Selection", ov_html)
        self.assertIn("PCA", ov_html)
        self.assertIn("PLUS_MINUS", ov_html)
        # Carregar a Visão Geral não deve disparar automaticamente os 7 métodos
        self.assertEqual(get_cache_stats()["method_cache"]["currsize"], 0)
        self.assertIsNone(FORBIDDEN_PTPT.search(ov_html))

    def test_preparacao_and_seven_method_pages_with_plotly_and_katex(self) -> None:
        r_prep = self.client.get("/projeto3/preparacao?team=BOS&target=PTS&scope=temporal&tf=ma5&pool=parsimonious")
        self.assertEqual(r_prep.status_code, 200)
        p_html = r_prep.get_data(as_text=True)
        self.assertIn("Particionamento Cronológico Sem Vazamento", p_html)
        self.assertIn("Viável", p_html)
        self.assertNotIn("Infinity", p_html)
        p_figs = _extract_plotly_payloads(p_html)
        self.assertEqual(len(p_figs), 1)
        self.assertLess(p_figs[0]["layout"]["legend"]["y"], 0)

        slugs = (
            "pearson",
            "spearman",
            "significancia",
            "vif",
            "mutual-information",
            "random-forest",
            "lasso",
        )
        for slug in slugs:
            resp = self.client.get(f"/projeto3/metodo/{slug}?team=BOS&target=PTS&scope=temporal&tf=ma5&pool=parsimonious")
            self.assertEqual(resp.status_code, 200, f"Falha em /projeto3/metodo/{slug}")
            html = resp.get_data(as_text=True)
            self.assertIn("Critérios Matemáticos Internos", html)
            self.assertIn("Limitações Científicas", html)
            self.assertIn('id="p3-method-interpretation-summary"', html)
            self.assertIn("\\[", html)
            if slug == "pearson":
                self.assertIn("sem relação significativa", html)
                self.assertIn("Positiva forte:", html)
            self.assertNotIn("Infinity", html)
            if slug in ("pearson", "spearman", "significancia"):
                self.assertNotIn("<td>0,0000</td>", html)
            self.assertIsNone(FORBIDDEN_PTPT.search(html), f"Termo PT-PT em {slug}")
            figs = _extract_plotly_payloads(html)
            self.assertGreaterEqual(len(figs), 1, f"Sem gráfico Plotly em {slug}")
            for fig in figs:
                self.assertIn("title", fig["layout"])
                self.assertTrue(fig["layout"]["xaxis"]["automargin"])

    def test_team_target_scope_transform_and_topk_without_refit(self) -> None:
        # Troca de equipe/alvo + escopo contemporâneo desabilita transformações temporais
        r_cont = self.client.get("/projeto3/metodo/pearson?team=GSW&target=AST&scope=contemporaneo&tf=ma5")
        self.assertEqual(r_cont.status_code, 200)
        html_cont = r_cont.get_data(as_text=True)
        self.assertIn("Escopo A — Associação Contemporânea", html_cont)
        self.assertIn("disabled", html_cont)

        # Alternar Top K no Híbrido não recalcula nem gera misses adicionais
        clear_fs_caches()
        r_h3 = self.client.get("/projeto3/hibrido?team=BOS&target=PTS&scope=temporal&tf=ma5&top_k=3")
        self.assertEqual(r_h3.status_code, 200)
        misses_after_first = get_cache_stats()["hybrid_cache"]["misses"]
        r_h10 = self.client.get("/projeto3/hibrido?team=BOS&target=PTS&scope=temporal&tf=ma5&top_k=10")
        self.assertEqual(r_h10.status_code, 200)
        stats_after_second = get_cache_stats()
        self.assertEqual(stats_after_second["hybrid_cache"]["misses"], misses_after_first)
        self.assertGreaterEqual(stats_after_second["hybrid_cache"]["hits"], 1)

        # Seleção personalizada de métodos + inclusão opcional de VIF
        r_hvif = self.client.get(
            "/projeto3/hibrido?team=BOS&target=PTS&scope=temporal&tf=ma5&methods=pearson&methods=random_forest&include_vif=1"
        )
        self.assertEqual(r_hvif.status_code, 200)
        hv_html = r_hvif.get_data(as_text=True)
        self.assertIn("menor multicolinearidade entre preditores", hv_html)
        figs = _extract_plotly_payloads(hv_html)
        self.assertGreaterEqual(len(figs), 3)

    def test_special_cases_hc3_unavailable_lasso_zeroed_vif_inf_and_strict_json(self) -> None:
        # 1. OLS-HC3 indisponível no Escopo A (BOS/PTS): diferencia ajuste OLS disponível de HC3 indisponível
        r_sig = self.client.get("/projeto3/metodo/significancia?team=BOS&target=PTS&scope=contemporaneo")
        self.assertEqual(r_sig.status_code, 200)
        sig_html = r_sig.get_data(as_text=True)
        self.assertIn("Ajuste OLS: Disponível", sig_html)
        self.assertIn("EP HC3 (Principal): Indisponível", sig_html)
        self.assertIn("Procedimento principal indisponível neste recorte", sig_html)
        _extract_plotly_payloads(sig_html)

        # 2. LASSO integralmente zerado (DEN/REB Lag1): não preenche Top 3 com zerados
        r_las = self.client.get("/projeto3/metodo/lasso?team=DEN&target=REB&scope=temporal&tf=lag1&top_k=3")
        self.assertEqual(r_las.status_code, 200)
        las_html = r_las.get_data(as_text=True)
        self.assertIn("Top 3 efetivos: <strong>0</strong>", las_html)
        self.assertIn("zeroed_lasso", las_html)
        _extract_plotly_payloads(las_html)

        # 3. VIF infinito (BOS/PTS broad): renderiza "∞" sem vazar "Infinity" no JSON/HTML
        r_vif = self.client.get("/projeto3/metodo/vif?team=BOS&target=PTS&scope=temporal&tf=ma5&pool=broad")
        self.assertEqual(r_vif.status_code, 200)
        vif_html = r_vif.get_data(as_text=True)
        self.assertIn("∞", vif_html)
        self.assertNotIn("Infinity", vif_html)
        _extract_plotly_payloads(vif_html)

    def test_ondemand_diagnostics_stability_evaluation_theory_and_security(self) -> None:
        # Diagnósticos modo básico rápido vs avançado completo (12/12)
        r_db = self.client.get("/projeto3/diagnosticos?team=BOS&target=PTS&scope=temporal&tf=ma5")
        self.assertEqual(r_db.status_code, 200)
        db_html = r_db.get_data(as_text=True)
        self.assertIn("Diagnósticos Estruturais", db_html)
        self.assertEqual(db_html.count("p3-diag-card"), 12)
        self.assertNotIn("aguardam a etapa P3-E06", db_html)

        r_da = self.client.get("/projeto3/diagnosticos?team=BOS&target=PTS&scope=temporal&tf=ma5&diag_mode=advanced")
        self.assertEqual(r_da.status_code, 200)
        da_html = r_da.get_data(as_text=True)
        self.assertEqual(da_html.count("p3-diag-card"), 12)
        _extract_plotly_payloads(da_html)

        # Estabilidade + avaliação Ridge + E06 melhoria relativa padronizada
        r_he = self.client.get("/projeto3/hibrido?team=GSW&target=AST&scope=temporal&tf=ma5&run_stability=1&run_selection_eval=1")
        self.assertEqual(r_he.status_code, 200)
        he_html = r_he.get_data(as_text=True)
        self.assertIn("Melhoria MAE Médio (%)", he_html)
        self.assertIn("Média Melhorias p/ Fold (%)", he_html)
        self.assertIn("Estabilidade Temporal nos 3 Treinos Expansivos", he_html)
        _extract_plotly_payloads(he_html)
        ev_chk = run_selection_evaluation(team="GSW", target="AST", scope="temporal", temporal_transform="ma5", mode="temporal_cv")
        bl_mae = ev_chk.comparable_summary["baseline_mean_train"]["mean_eval_mae"]
        t5_mae = ev_chk.comparable_summary["top_5"]["mean_eval_mae"]
        self.assertAlmostEqual(ev_chk.comparable_summary["top_5"]["rel_improvement_over_mean_mae_pct"], 100.0 * (bl_mae - t5_mae) / bl_mae, places=6)

        # Random Forest Permutation sob demanda
        r_rfp = self.client.get("/projeto3/metodo/random-forest?team=BOS&target=PTS&scope=temporal&tf=ma5&compute_permutation=1")
        self.assertEqual(r_rfp.status_code, 200)
        self.assertIn("Perm. ΔMAE", r_rfp.get_data(as_text=True))

        # Fundamentação teórica KaTeX + referências
        r_th = self.client.get("/projeto3/teoria")
        self.assertEqual(r_th.status_code, 200)
        th_html = r_th.get_data(as_text=True)
        self.assertIn("\\[", th_html)
        self.assertIn("Tibshirani", th_html)
        self.assertIn("PCA", th_html)

        # Parâmetros inválidos e 404
        r_bad = self.client.get("/projeto3/metodo/pearson?team=ZZZ&target=XYZ&scope=bad&tf=bad&pool=bad")
        self.assertEqual(r_bad.status_code, 200)
        self.assertIn("inválida", r_bad.get_data(as_text=True))
        self.assertEqual(self.client.get("/projeto3/metodo/naoexiste").status_code, 404)

        # p-valores muito pequenos nunca viram 0,0000 (incl. Pearson Escopo A altamente significativo)
        self.assertNotIn("0,0000", format_pval(1e-12))
        self.assertEqual(format_pval(0.0), "< 1,0×10⁻¹⁶")
        r_p_cont = self.client.get("/projeto3/metodo/pearson?team=BOS&target=PTS&scope=contemporaneo")
        self.assertEqual(r_p_cont.status_code, 200)
        self.assertNotIn("<td>0,0000</td>", r_p_cont.get_data(as_text=True))

        # Segurança: AST das rotas web não importa nem chama evaluate_locked_heldout_test
        for p_file in ("routes/projeto3.py", "routes/p3_helpers.py"):
            src_code = pathlib.Path(p_file).read_text(encoding="utf-8")
            tree = ast.parse(src_code)
            ast_names = {
                getattr(n, "id", getattr(n, "attr", None))
                for n in ast.walk(tree)
            }
            self.assertNotIn("evaluate_locked_heldout_test", ast_names)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse(any(alias.name == "evaluate_locked_heldout_test" for alias in node.names))
            self.assertFalse(
                any(isinstance(node, ast.Constant) and node.value == "locked_heldout_test" for node in ast.walk(tree))
            )
            self.assertNotIn("protocol_locked=True", src_code)

        # Projetos 1 e 2 continuam operacionais
        self.assertEqual(self.client.get("/qualidade?sim=real").status_code, 200)
        self.assertEqual(self.client.get("/projeto2").status_code, 200)


if __name__ == "__main__":
    unittest.main()
