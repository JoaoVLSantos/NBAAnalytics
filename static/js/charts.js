/**
 * charts.js — utilitários globais de Plotly, KaTeX, navegação e estado de carregamento.
 */
(function (global) {
    "use strict";

    /** Configuração comum a todos os gráficos Plotly. */
    const DEFAULT_CONFIG = {
        responsive: true,
        displaylogo: false,
        locale: "pt-BR",
        modeBarButtonsToRemove: ["lasso2d", "select2d"],
        toImageButtonOptions: { format: "png", filename: "nba_analytics", scale: 2 },
    };

    /**
     * Renderiza uma figura Plotly em um elemento HTML.
     * @param {string} elementId  id do <div> de destino
     * @param {{data: Array, layout: Object}} figure  figura serializada em JSON
     * @param {Object} [config]  overrides opcionais de configuração
     */
    function renderPlotlyChart(elementId, figure, config = {}) {
        const el = document.getElementById(elementId);
        if (!el) {
            return;
        }
        if (typeof Plotly === "undefined") {
            el.innerHTML = '<p class="text-danger p-3">Não foi possível carregar o Plotly.js (verifique a conexão à internet).</p>';
            return;
        }
        if (!figure || typeof figure !== "object") {
            el.innerHTML = '<p class="text-secondary p-3 small">Visualização indisponível para esta configuração.</p>';
            return;
        }

        el.innerHTML = "";
        const layout = Object.assign({ autosize: true }, figure.layout || {});
        Plotly.newPlot(el, figure.data || [], layout, Object.assign({}, DEFAULT_CONFIG, config));
    }

    /**
     * Renderiza expressões matemáticas com KaTeX mantendo código e controles intactos.
     * Suporta \[...\], $$...$$, \(...\) e $...$, evitando dupla renderização.
     * @param {HTMLElement} [root=document.body]
     */
    function renderMath(root = document.body) {
        if (!root || typeof renderMathInElement !== "function") {
            return;
        }
        try {
            renderMathInElement(root, {
                delimiters: [
                    { left: "$$", right: "$$", display: true },
                    { left: "\\[", right: "\\]", display: true },
                    { left: "\\(", right: "\\)", display: false },
                    { left: "$", right: "$", display: false },
                ],
                ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option", "select"],
                ignoredClasses: ["js-plotly-plot", "katex-rendered"],
                throwOnError: false,
                strict: false,
                trust: false,
            });
            root.querySelectorAll(".katex").forEach((node) => node.classList.add("katex-rendered"));
        } catch (err) {
            console.warn("[math] Falha não fatal ao renderizar KaTeX:", err);
        }
    }

    let resizeTimer;
    window.addEventListener("resize", () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => {
            if (typeof Plotly !== "undefined") {
                document.querySelectorAll(".js-plotly-plot").forEach((plot) => Plotly.Plots.resize(plot));
            }
        }, 150);
    });

    function initScrollIndicators() {
        const upBtn = document.getElementById("scroll-up-btn");
        const downBtn = document.getElementById("scroll-down-btn");
        if (!upBtn || !downBtn) return;

        function updateArrows() {
            const scrollTop = window.scrollY || document.documentElement.scrollTop;
            const windowHeight = window.innerHeight;
            const docHeight = document.documentElement.scrollHeight;
            upBtn.classList.toggle("visible", scrollTop > 100);
            downBtn.classList.toggle("visible", scrollTop + windowHeight < docHeight - 80);
        }

        upBtn.addEventListener("click", () => window.scrollBy({ top: -window.innerHeight * 0.75, behavior: "smooth" }));
        downBtn.addEventListener("click", () => window.scrollBy({ top: window.innerHeight * 0.75, behavior: "smooth" }));

        window.addEventListener("scroll", updateArrows, { passive: true });
        window.addEventListener("resize", updateArrows);
        updateArrows();
    }

    const SCROLL_STORAGE_KEY = "nba_analytics_form_scroll";

    function saveScrollPosition() {
        try {
            const payload = {
                path: window.location.pathname,
                y: window.scrollY || document.documentElement.scrollTop || 0,
            };
            sessionStorage.setItem(SCROLL_STORAGE_KEY, JSON.stringify(payload));
        } catch (_err) {
            // Sem impacto se storage estiver bloqueado
        }
    }

    function showLoadingIndicator(formEl) {
        const pill = document.getElementById("app-loading-pill");
        if (pill) {
            pill.hidden = false;
        }
        if (formEl) {
            formEl.querySelectorAll("button[type='submit']").forEach((btn) => {
                btn.disabled = true;
            });
        }
    }

    function initScrollPreservation() {
        try {
            const raw = sessionStorage.getItem(SCROLL_STORAGE_KEY);
            if (raw) {
                sessionStorage.removeItem(SCROLL_STORAGE_KEY);
                const saved = JSON.parse(raw);
                if (saved && saved.path === window.location.pathname && typeof saved.y === "number") {
                    const restore = () => window.scrollTo({ top: saved.y, behavior: "instant" });
                    restore();
                    setTimeout(restore, 80);
                }
            }
        } catch (_err) {
            // Sem impacto em erro de parse
        }

        document.addEventListener("submit", (event) => {
            if (event.target && event.target.tagName === "FORM") {
                saveScrollPosition();
                showLoadingIndicator(event.target);
            }
        }, true);

        const nativeSubmit = HTMLFormElement.prototype.submit;
        HTMLFormElement.prototype.submit = function () {
            saveScrollPosition();
            showLoadingIndicator(this);
            return nativeSubmit.apply(this, arguments);
        };
    }

    function initKeyboardNavbarEnhancements() {
        document.addEventListener("keydown", (event) => {
            if (event.key !== "Escape") return;
            document.querySelectorAll(".dropdown-menu.show").forEach((menu) => {
                const toggle = menu.previousElementSibling;
                if (toggle && typeof bootstrap !== "undefined" && bootstrap.Dropdown) {
                    const inst = bootstrap.Dropdown.getOrCreateInstance(toggle);
                    inst.hide();
                    toggle.focus();
                }
            });
        });

        // Re-renderiza fórmulas matemáticas ao expandir blocos <details> dinâmicos
        document.addEventListener("toggle", (event) => {
            if (event.target && event.target.tagName === "DETAILS" && event.target.open) {
                renderMath(event.target);
                if (typeof Plotly !== "undefined") {
                    event.target.querySelectorAll(".js-plotly-plot").forEach((plot) => Plotly.Plots.resize(plot));
                }
            }
        }, true);
    }

    function bootstrapApp() {
        initScrollPreservation();
        initScrollIndicators();
        initKeyboardNavbarEnhancements();
        renderMath(document.body);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", bootstrapApp);
    } else {
        bootstrapApp();
    }

    global.renderPlotlyChart = renderPlotlyChart;
    global.renderMath = renderMath;
})(window);
