/**
 * projeto3.js — Interatividade leve do Projeto 3 (sem cálculos estatísticos):
 * - Desabilita transformações temporais quando Escopo Contemporâneo é selecionado.
 * - Alterna o recorte visual Top 3 / 5 / 10 / Todos instantaneamente sem recomputar modelos.
 * - Atualiza query strings dos links de navegação do Projeto 3 para preservar filtros.
 */
(function (global) {
    "use strict";

    function syncScopeTransformControls() {
        const scopeEl = document.getElementById("p3-scope-select");
        const tfEl = document.getElementById("p3-tf-select");
        const hintEl = document.getElementById("p3-tf-contemp-hint");
        if (!scopeEl || !tfEl) return;

        const isContemp = scopeEl.value === "contemporaneo";
        tfEl.disabled = isContemp;
        if (hintEl) {
            hintEl.hidden = !isContemp;
        }
        if (isContemp) {
            tfEl.setAttribute("aria-disabled", "true");
        } else {
            tfEl.removeAttribute("aria-disabled");
        }
    }

    function applyTopKSlice(topKValue) {
        const kNum = topKValue === "all" ? null : parseInt(topKValue, 10);
        document.querySelectorAll("[data-p3-topk-table]").forEach((tableEl) => {
            const rows = tableEl.querySelectorAll("tbody tr[data-rank-pos]");
            rows.forEach((row) => {
                const pos = parseInt(row.getAttribute("data-rank-pos") || "999", 10);
                const isSelectedAttr = row.getAttribute("data-effective-selected") !== "0";
                if (kNum === null) {
                    row.classList.remove("p3-topk-hidden");
                } else if (pos <= kNum && isSelectedAttr) {
                    row.classList.remove("p3-topk-hidden");
                } else {
                    row.classList.add("p3-topk-hidden");
                }
            });
        });

        document.querySelectorAll("[data-p3-topk-btn]").forEach((btn) => {
            const active = btn.getAttribute("data-p3-topk-btn") === String(topKValue);
            btn.classList.toggle("btn-accent", active);
            btn.classList.toggle("badge-soft", !active);
            btn.setAttribute("aria-pressed", active ? "true" : "false");
        });

        document.querySelectorAll("input[name='top_k']").forEach((inp) => {
            inp.value = String(topKValue);
        });

        const countBadge = document.getElementById("p3-topk-visible-count");
        if (countBadge) {
            const tableEl = document.querySelector("[data-p3-topk-table]");
            if (tableEl) {
                const visible = tableEl.querySelectorAll("tbody tr[data-rank-pos]:not(.p3-topk-hidden)").length;
                const total = tableEl.querySelectorAll("tbody tr[data-rank-pos]").length;
                countBadge.textContent = kNum === null ? `Mostrando todos (${total})` : `Recorte visual Top ${kNum}: ${visible} de ${total}`;
                const emptyMsg = document.getElementById("p3-empty-topk-msg");
                if (emptyMsg) {
                    emptyMsg.hidden = !(kNum !== null && visible === 0 && total > 0);
                }
            }
        }

        // Sincroniza URL e links internos do Projeto 3 sem recarregar página nem refazer modelos
        try {
            const url = new URL(window.location.href);
            url.searchParams.set("top_k", String(topKValue));
            window.history.replaceState({}, "", url.toString());
            document.querySelectorAll("a[data-p3-nav-link], #nav-projeto3 + .dropdown-menu a").forEach((anchor) => {
                const href = anchor.getAttribute("href");
                if (!href || !href.startsWith("/projeto3")) return;
                const aUrl = new URL(href, window.location.origin);
                aUrl.searchParams.set("top_k", String(topKValue));
                anchor.setAttribute("href", aUrl.pathname + aUrl.search);
            });
        } catch (_err) {
            // Sem impacto se History API estiver restrita
        }
    }

    function initHybridMethodNotice() {
        const vifBox = document.getElementById("p3-hyb-include-vif");
        const vifHint = document.getElementById("p3-hyb-vif-notice");
        if (!vifBox || !vifHint) return;
        const sync = () => { vifHint.hidden = !vifBox.checked; };
        vifBox.addEventListener("change", sync);
        sync();
    }

    function initProjeto3UI() {
        const scopeEl = document.getElementById("p3-scope-select");
        if (scopeEl) {
            scopeEl.addEventListener("change", syncScopeTransformControls);
            syncScopeTransformControls();
        }
        document.querySelectorAll("[data-p3-topk-btn]").forEach((btn) => {
            btn.addEventListener("click", () => {
                applyTopKSlice(btn.getAttribute("data-p3-topk-btn") || "all");
            });
        });
        initHybridMethodNotice();
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initProjeto3UI);
    } else {
        initProjeto3UI();
    }
    global.applyTopKSlice = applyTopKSlice;
})(window);
