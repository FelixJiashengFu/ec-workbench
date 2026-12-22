import { BOHR, EV, formula, frontier, symbols, difference, norm, evaluateDiagnostics } from "./model.mjs";
import { $, all, node, button, add, scrollBox, t, fmt, csv, local, embedded, preserveFocus } from "./ui.mjs";

export const samples = {
    butadiene: ["1,3-丁二烯", "1,3-Butadiene", "C₄H₆"],
    formaldehyde: ["甲醛", "Formaldehyde", "CH₂O"],
    pyridine: ["吡啶", "Pyridine", "C₅H₅N"],
    water: ["水", "Water", "H₂O"],
    oxygen: ["三重态氧气", "Triplet oxygen", "O₂ · ³Σ"],
};
export const title = (m) => (m?.sample ? t(...samples[m.sample]) : m?.name || "");
export const method = (m) => [m.meta.model, m.meta.method, m.meta.basis].filter(Boolean).join(" / ") || m.format;
export const formulaLabel = (m) => formula(m.atoms).replace(/[0-9]/g, (n) => "₀₁₂₃₄₅₆₇₈₉"[n]);
export function table(headers, rows, options = {}) {
    const tbl = node("table");
    if (options.caption) {
        tbl.append(node("caption", options.caption, options.srOnly === false ? "" : "sr-only"));
    }
    const head = add(
        node("tr"),
        ...headers.map((h) => {
            const th = node("th", h);
            th.setAttribute("scope", "col");
            return th;
        }),
    );
    const body = node("tbody");
    for (const row of rows) {
        const tr = node("tr");
        for (const value of row) tr.append(value instanceof Element ? add(node("td"), value) : node("td", value));
        body.append(tr);
    }
    return add(tbl, add(node("thead"), head), body);
}
function list(target, rows) {
    const dl = node("dl");
    for (const [k, v] of rows) if (v != null && v !== "") dl.append(node("dt", k), node("dd", v));
    target.append(dl);
}
function plotDOS(mos, reference, sigma, activeIndex = null, onSelect = null) {
    const graph = $("dos");
    graph._dosTooltipCleanup?.();
    graph._dosTooltipCleanup = null;
    const firstEmpty = mos.filter((m) => m.occ === 0).map((m) => m.energy * EV);
    const lo = Math.floor(reference - 7),
        hi = Math.ceil(Math.max(reference + 10, firstEmpty.length ? Math.min(...firstEmpty) + 4 : reference));
    const vals = [[], []];
    const plotted = mos
        .map((mo) => ({ mo, e: mo.energy * EV, k: mo.occ > 0 ? 0 : 1 }))
        .filter(({ e }) => e > lo - 6 * sigma && e < hi + 6 * sigma);
    for (let i = 0; i <= 260; i++) {
        const x = lo + ((hi - lo) * i) / 260;
        const height = [0, 0];
        for (const { e, k } of plotted)
            height[k] += Math.exp(-0.5 * ((x - e) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
        vals.forEach((row, k) => row.push(height[k]));
    }
    const max = Math.max(...vals.flat(), 1e-9);
    const ns = "http://www.w3.org/2000/svg",
        svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 300 118");
    svg.setAttribute("role", "group");
    svg.setAttribute(
        "aria-label",
        t(
            "态密度 · 绿色为占据轨道，橙色为未占轨道，水平轴为 eV。点击或按回车选择轨道。",
            "Density of states · occupied in teal, virtual in orange. Energy in eV. Click or press Enter on a tick to select an orbital.",
        ),
    );
    function svgNode(tag, attrs, text) {
        const item = document.createElementNS(ns, tag);
        for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value);
        if (text != null) item.textContent = text;
        return item;
    }
    function element(tag, attrs, text) {
        svg.append(svgNode(tag, attrs, text));
    }
    for (let i = 0; i <= 4; i++) {
        const x = 16 + 65 * i,
            energy = lo + ((hi - lo) * i) / 4;
        element("path", { d: "M" + x + " 10V91", stroke: "var(--border-strong)", "stroke-dasharray": "3 4" });
        element(
            "text",
            { x, y: 109, "text-anchor": "middle", "font-size": 11, fill: "var(--text-secondary)" },
            +energy.toFixed(1),
        );
    }
    element("text", { x: 297, y: 87, "text-anchor": "end", "font-size": 10, fill: "var(--text-secondary)" }, "eV");
    vals.forEach((row, k) => {
        const color = k ? "var(--accent)" : "var(--positive-phase)";
        const d =
            "M16 90 " + row.map((v, i) => "L" + (16 + i) + " " + (90 - (78 * v) / max).toFixed(1)).join("") + " V90Z";
        element("path", { d, stroke: color, fill: color, "fill-opacity": 0.12, "stroke-width": 1.65 });
    });
    const tooltip = node("div", "", "dos-tooltip");
    tooltip.setAttribute("role", "tooltip");
    tooltip.hidden = true;
    let hideTimer = null;
    let keydownController = null;
    let tooltipHovered = false;
    const hasFocusedTick = () => {
        const active = document.activeElement;
        return Boolean(active && graph.contains(active) && active.closest?.(".dos-tick"));
    };
    const cancelHideTooltip = () => {
        if (hideTimer != null) {
            clearTimeout(hideTimer);
            hideTimer = null;
        }
    };
    const removeEscapeListener = () => {
        if (keydownController) {
            keydownController.abort();
            keydownController = null;
        }
    };
    const hideTooltip = () => {
        cancelHideTooltip();
        removeEscapeListener();
        tooltipHovered = false;
        tooltip.hidden = true;
    };
    const scheduleHideTooltip = () => {
        cancelHideTooltip();
        hideTimer = setTimeout(() => {
            hideTimer = null;
            if (!tooltipHovered && !hasFocusedTick()) hideTooltip();
        }, 150);
    };
    const showTooltip = (text, x) => {
        cancelHideTooltip();
        tooltip.textContent = text;
        tooltip.hidden = false;
        const width = graph.clientWidth || 300;
        const tipWidth = tooltip.offsetWidth || 0;
        const target = (x / 300) * width - tipWidth / 2;
        const clamped = Math.max(0, Math.min(Math.max(0, width - tipWidth), target));
        tooltip.style.left = clamped.toFixed(1) + "px";
        if (!keydownController) {
            keydownController = new AbortController();
            document.addEventListener(
                "keydown",
                (ev) => {
                    if (ev.key === "Escape" && !$("dialog")?.open) {
                        hideTooltip();
                    }
                },
                { signal: keydownController.signal },
            );
        }
    };
    tooltip.addEventListener("mouseenter", () => {
        tooltipHovered = true;
        cancelHideTooltip();
    });
    tooltip.addEventListener("mouseleave", () => {
        tooltipHovered = false;
        if (!hasFocusedTick()) hideTooltip();
    });
    graph._dosTooltipCleanup = hideTooltip;
    const ticks = plotted
        .filter(({ e }) => e >= lo && e <= hi)
        .map((item) => ({ ...item, x: 16 + (260 * (item.e - lo)) / (hi - lo) }))
        .sort((a, b) => a.x - b.x || a.mo.index - b.mo.index);
    ticks.forEach((tick, i) => {
        const prev = i > 0 ? ticks[i - 1].x : -Infinity;
        const next = i < ticks.length - 1 ? ticks[i + 1].x : Infinity;
        const left = Math.max(tick.x - 5, (prev + tick.x) / 2);
        const right = Math.min(tick.x + 5, (tick.x + next) / 2);
        tick.hitX = right - left >= 1 ? left : tick.x - 0.5;
        tick.hitW = Math.max(1, right - left);
    });
    let activeTick = null;
    for (const { mo, e, k, x, hitX, hitW } of ticks) {
        const color = k ? "var(--accent)" : "var(--positive-phase)";
        const isActive = activeIndex != null && mo.index === activeIndex;
        if (isActive) activeTick = { x, color };
        const tipText = mo.label + " · " + fmt(e, 3) + " eV · " + t("占据 ", "occ. ") + mo.occ;
        const groupAttrs = {
            class: "dos-tick" + (isActive ? " active" : ""),
            "data-mo-index": String(mo.index),
            "data-focus-key": "dos-mo:" + mo.index,
            "aria-label": tipText,
        };
        if (onSelect) {
            groupAttrs.role = "button";
            groupAttrs.tabindex = "0";
            groupAttrs["aria-pressed"] = String(isActive);
        }
        const g = svgNode("g", groupAttrs);
        g.append(
            svgNode("rect", {
                x: hitX.toFixed(2),
                y: 72,
                width: hitW.toFixed(2),
                height: 28,
                fill: "transparent",
                class: "dos-hit",
            }),
        );
        g.append(
            svgNode("path", {
                d: "M" + x.toFixed(2) + (isActive ? " 77V95" : " 84V94"),
                stroke: color,
                "stroke-width": isActive ? 2.6 : 1.5,
                class: "dos-line",
            }),
        );
        if (isActive) {
            g.append(
                svgNode("circle", {
                    cx: x.toFixed(2),
                    cy: 75,
                    r: 3.1,
                    fill: color,
                    class: "dos-active-marker",
                }),
            );
        }
        g.addEventListener("mouseenter", () => showTooltip(tipText, x));
        g.addEventListener("mouseleave", scheduleHideTooltip);
        g.addEventListener("focus", () => showTooltip(tipText, x));
        g.addEventListener("blur", () => {
            if (!tooltipHovered) hideTooltip();
        });
        if (onSelect) {
            g.addEventListener("click", () => onSelect(mo));
            g.addEventListener("keydown", (ev) => {
                if (ev.key === "Enter" || ev.key === " ") {
                    ev.preventDefault();
                    onSelect(mo);
                }
            });
        }
        svg.append(g);
    }
    if (activeTick) {
        const overlay = svgNode("g", {
            class: "dos-active-overlay",
            "aria-hidden": "true",
            "pointer-events": "none",
        });
        overlay.append(
            svgNode("path", {
                d: "M" + activeTick.x.toFixed(2) + " 77V95",
                stroke: activeTick.color,
                "stroke-width": 2.6,
                class: "dos-line",
            }),
        );
        overlay.append(
            svgNode("circle", {
                cx: activeTick.x.toFixed(2),
                cy: 75,
                r: 3.1,
                fill: activeTick.color,
                class: "dos-active-marker",
            }),
        );
        svg.append(overlay);
    }
    preserveFocus(
        graph,
        () => graph.replaceChildren(svg, tooltip),
        () => graph.querySelector('.dos-tick[aria-pressed="true"]') || graph.querySelector('.dos-tick[role="button"]'),
    );
}

let showAll = false;
let ledgerSort = { key: null, dir: null };
export function activePanel() {
    return all("[data-panel]").find((el) => el.getAttribute("aria-selected") === "true")?.dataset.panel || "levels";
}
export function panel(name) {
    for (const el of all("[data-panel]")) {
        const active = el.dataset.panel === name;
        el.setAttribute("aria-selected", String(active));
        el.setAttribute("tabindex", active ? "0" : "-1");
        $(el.dataset.panel).hidden = !active;
    }
}
export function inspect(m, selectOrbital, changed = false) {
    if (changed) {
        $("spin").value = "α";
        showAll = false;
        const current = activePanel();
        if (current === "levels" && !m.mos.length) panel("summary");
        else panel(current);
    }
    $("spin").hidden = !m.unrestricted;
    const spin = $("spin").value;
    const { occupied, virtual, h, l, gap } = frontier(m.mos, spin);
    const levels = m.mos.filter((o) => o.spin === spin);
    const overview = $("gap");
    const energyList = $("energy-list");
    overview.replaceChildren();
    $("dos-block").hidden = !levels.length;
    if (!levels.length) $("dos")?._dosTooltipCleanup?.();
    $("assign").parentElement.hidden = !m.hasBasis;
    $("all-levels").hidden = levels.length <= 8;
    preserveFocus(
        energyList,
        () => {
            energyList.replaceChildren();
            if (!levels.length) {
                overview.textContent = t(
                    "此文件不含能级。可打开 Molden、FCHK 或内置算例。",
                    "No orbital levels. Open a Molden, FCHK or bundled calculation.",
                );
            } else {
                const header = add(
                    node("div", null, "horizontal"),
                    node("span", t("轨道能隙", "HOMO–LUMO gap"), "micro"),
                    add(node("strong", fmt(gap)), node("small", " eV")),
                );
                const row = add(
                    node("div", null, "frontiers"),
                    node("span", "H " + fmt(h?.energy * EV)),
                    node("span", "L " + fmt(l?.energy * EV)),
                );
                overview.append(header, row);
                const shown = showAll
                    ? levels.slice().sort((a, b) => b.energy - a.energy || b.index - a.index)
                    : [...virtual.slice(0, 4).reverse(), ...occupied.slice(0, 4)];
                const assigned = $("assign").value.toLowerCase();
                const activeSlotMatches = $("system" + (assigned === "a" ? "" : "-b")).value === m.id;
                const activeFieldVal = activeSlotMatches ? $("field-" + assigned).value : "";
                const activeOrbitalIndex = /^\d+$/.test(activeFieldVal) ? Number(activeFieldVal) : null;
                for (const mo of shown) {
                    const active = activeSlotMatches && activeFieldVal === String(mo.index);
                    const item = button("", () => selectOrbital(mo, assigned), "level " + (mo.occ > 0 ? "filled" : "empty"));
                    item.dataset.focusKey = "mo:" + mo.index;
                    item.setAttribute("aria-pressed", String(active));
                    const name = mo.label.replace(/^[αβ] /, "");
                    item.title =
                        "MO " + mo.number + " · " + fmt(mo.energy, 7) + " Eh · " + t("占据数 ", "Occupancy ") + mo.occ;
                    item.setAttribute("aria-description", "eV · " + item.title);
                    item.disabled = !m.hasBasis;
                    const line = node("span", null, "bar");
                    line.setAttribute("aria-hidden", "true");
                    if (mo.occ > 0) line.append(node("i", mo.occ >= 1.99 ? "↑↓" : mo.spin === "α" ? "↑" : "↓"));
                    item.append(node("span", name), line, node("span", fmt(mo.energy * EV, 3)));
                    energyList.append(item);
                }
                $("all-levels").textContent = showAll
                    ? t("仅前线轨道", "Frontier only")
                    : t("全部 ", "All ") + levels.length + " MO";
                $("all-levels").onclick = () => {
                    showAll = !showAll;
                    inspect(m, selectOrbital);
                    if (showAll)
                        energyList.scrollTop = Math.max(
                            0,
                            (energyList.querySelector('[aria-pressed="true"]')?.offsetTop || 0) -
                                energyList.offsetTop -
                                100,
                        );
                };
                plotDOS(
                    levels,
                    (h || l).energy * EV,
                    Number($("sigma").value),
                    activeOrbitalIndex,
                    m.hasBasis ? (mo) => selectOrbital(mo, assigned) : null,
                );
            }
        },
        () =>
            energyList.querySelector('[aria-pressed="true"]') ||
            energyList.querySelector("button:not([disabled])") ||
            $("all-levels"),
    );
    const s = $("summary"),
        q = $("charges"),
        meta = m.meta;
    s.replaceChildren();
    q.replaceChildren();
    const label = (i) => symbols[m.atoms[i].z] + (i + 1);
    const coord = m.atoms.map((a, i) => [label(i), ...a.r.map((x) => fmt(x * BOHR, 4))]);
    const diag = evaluateDiagnostics(m);
    const convergenceLabel = (value) => {
        if (value === "damped") return t("阻尼 + 能级移动", "Damped + level shift");
        if (value === "second_order") return t("二阶牛顿 (SOSCF)", "Second-order (SOSCF)");
        if (value === "standard") return t("标准 DIIS", "Standard DIIS");
        return null;
    };
    const s2Text =
        meta.s2 == null
            ? null
            : diag.expectedS2 != null
              ? `${fmt(meta.s2, 5)} (${t("理想", "ideal")} ${fmt(diag.expectedS2, 4)}, Δ ${fmt(diag.s2Deviation, 4)})${diag.spinContaminated ? " · " + t("⚠ 自旋污染", "⚠ Spin contamination") : ""}`
              : fmt(meta.s2, 5);
    const cyclesText =
        diag.cycles == null
            ? null
            : `${diag.cycles}${diag.maxCycle ? " / " + diag.maxCycle : ""}${diag.slowConvergence ? " · " + t("⚠ 收敛较慢", "⚠ Slow convergence") : ""}`;
    list(s, [
        [t("来源", "Source"), meta.program || m.format],
        [t("方法", "Method"), method(m)],
        [t("原子数", "Atoms"), m.atoms.length],
        [t("基函数", "AO count"), m.nao],
        [t("电子数", "Electrons"), meta.electrons],
        [t("电荷", "Charge"), meta.charge],
        [t("多重度", "Multiplicity"), meta.multiplicity],
        ["⟨S²⟩", s2Text],
        [t("SCF 步数", "SCF cycles"), cyclesText],
        [t("SCF 策略", "SCF preset"), convergenceLabel(diag.convergence)],
        ["E / Eh", meta.energy != null ? fmt(meta.energy, 8) : null],
        ["|μ| / D", meta.dipole ? fmt(norm(meta.dipole), 4) : null],
        ["SMILES", meta.smiles],
        [t("几何", "Geometry"), meta.geometry],
        [t("文件单位", "Input unit"), m.grid?.units],
        [t("通道数", "Channels"), m.grid?.channels.length],
        [t("网格", "Grid"), m.grid?.dims.join(" × ")],
    ]);
    if (diag.spinContaminated || diag.slowConvergence) {
        const summaryWarnings = [];
        if (diag.spinContaminated) {
            summaryWarnings.push(
                t(
                    `自旋污染警告：实测 ⟨S²⟩ = ${fmt(diag.actualS2, 4)}，理想值 ${fmt(diag.expectedS2, 4)}（Δ = ${fmt(diag.s2Deviation, 4)}）。`,
                    `Spin contamination warning: actual ⟨S²⟩ = ${fmt(diag.actualS2, 4)} vs ideal ${fmt(diag.expectedS2, 4)} (Δ = ${fmt(diag.s2Deviation, 4)}).`,
                ),
            );
        }
        if (diag.slowConvergence) {
            summaryWarnings.push(
                t(
                    `SCF 收敛较慢：共耗时 ${diag.cycles} 步。`,
                    `Slow SCF convergence: completed in ${diag.cycles} cycles.`,
                ),
            );
        }
        s.append(node("p", summaryWarnings.join(" "), "diag-note"));
    }
    if (meta.charge && meta.dipole)
        s.append(
            node(
                "p",
                t("带电体系的偶极矩取决于坐标原点。", "A charged system's dipole depends on the origin."),
                "fine",
            ),
        );
    if (coord.length)
        s.append(
            scrollBox(
                table([t("坐标 / Å", "Å"), "X", "Y", "Z"], coord, {
                    caption: t("原子坐标（Å）", "Atomic coordinates (Å)"),
                }),
                t("原子坐标表", "Atomic coordinates table"),
            ),
        );
    if (m.digest) s.append(node("p", "SHA-256 · " + m.digest, "fine"));
    q.append(node("h2", t("布居电荷", "Population charges")));
    if (!meta.charges)
        q.append(
            node(
                "p",
                t(
                    "文件未提供布居。可查看 PySCF 示例或在本机进行单点计算。",
                    "No populations in this file. Try a PySCF example or a local single point.",
                ),
                "fine",
            ),
        );
    else {
        const charges = meta.charges.map(([a, b], i) => [label(i), fmt(a, 4), fmt(b, 4)]);
        q.append(
            scrollBox(
                table([t("电荷 / e", "Charge / e"), "Mulliken", "Löwdin"], charges, {
                    caption: t("Mulliken 与 Löwdin 原子电荷", "Mulliken and Löwdin atomic charges"),
                }),
                t("原子电荷表", "Atomic charges table"),
            ),
        );
        const sum = meta.charges.reduce((sum, [a]) => sum + a, 0);
        q.append(node("p", "Σ q (Mulliken) = " + fmt(sum, 5) + " e", "fine"));
        if (meta.bonds) {
            const rows = meta.bonds
                .filter(([, , v]) => v >= 0.1)
                .sort((a, b) => b[2] - a[2])
                .map(([i, j, v]) => [
                    label(i) + "–" + label(j),
                    fmt(norm(difference(m.atoms[i].r, m.atoms[j].r)) * BOHR, 3),
                    fmt(v, 4),
                ]);
            q.append(
                node("h3", t("Mayer 键级 ≥ 0.10", "Mayer orders ≥ 0.10")),
                scrollBox(
                    table([t("原子对", "Pair"), "Å", "Mayer"], rows, {
                        caption: t("Mayer 键级（≥ 0.10）", "Mayer bond orders (≥ 0.10)"),
                    }),
                    t("Mayer 键级表", "Mayer bond orders table"),
                ),
            );
        }
    }
}
const LEDGER_COLUMNS = [
    { key: "system", type: "text", label: () => t("体系", "System") },
    { key: "method", type: "text", label: () => t("方法 / 基组", "Method / basis") },
    { key: "spin", type: null, label: () => t("自旋", "Spin") },
    { key: "homo", type: "number", label: () => "HOMO / eV" },
    { key: "lumo", type: "number", label: () => "LUMO / eV" },
    { key: "gap", type: "number", label: () => "Δε / eV" },
    { key: "energy", type: "number", label: () => "E / Eh" },
    { key: "dipole", type: "number", label: () => "|μ| / D" },
    { key: "diagnostics", type: "text", label: () => t("诊断", "Diagnostics") },
];
export function sortLedgerRows(rows, sortState) {
    const ordered = rows.slice();
    if (!sortState?.key || !sortState?.dir) return ordered;
    const col = LEDGER_COLUMNS.find((c) => c.key === sortState.key && c.type);
    if (!col) return ordered;
    const factor = sortState.dir === "asc" ? 1 : -1;
    ordered.sort((a, b) => {
        const av = a.sortValues[col.key];
        const bv = b.sortValues[col.key];
        const aMissing = col.type === "number" ? !Number.isFinite(av) : av == null || av === "";
        const bMissing = col.type === "number" ? !Number.isFinite(bv) : bv == null || bv === "";
        if (aMissing && bMissing) return a.order - b.order;
        if (aMissing) return 1;
        if (bMissing) return -1;
        const cmp =
            col.type === "number"
                ? av - bv
                : String(av).localeCompare(String(bv), undefined, { numeric: true, sensitivity: "base" });
        return cmp !== 0 ? cmp * factor : a.order - b.order;
    });
    return ordered;
}
const FOLLOWUP_BASES = ["sto-3g", "6-31g*", "def2-svp"];

function normalizeFollowupBasis(raw) {
    if (typeof raw !== "string" || !raw.trim()) return null;
    const lower = raw.trim().toLowerCase();
    if (lower === "6-31g(d)") return "6-31g*";
    return FOLLOWUP_BASES.find((b) => b === lower) || null;
}

export function ledgerFollowupAction(x) {
    if (!x || !Array.isArray(x.atoms) || !x.atoms.length) return null;
    if (!x.hasEsp) {
        return {
            kind: "esp",
            zh: "算 ESP",
            en: "Run ESP",
            options: { esp: true },
        };
    }
    const curBasis = normalizeFollowupBasis(x.meta?.basis);
    const idx = curBasis ? FOLLOWUP_BASES.indexOf(curBasis) : -1;
    if (idx >= 0 && idx < FOLLOWUP_BASES.length - 1) {
        const nextBasis = FOLLOWUP_BASES[idx + 1];
        return {
            kind: "basis",
            basis: nextBasis,
            zh: `升基组 ${nextBasis}`,
            en: `Higher ${nextBasis}`,
            options: { basis: nextBasis, esp: true },
        };
    }
    return {
        kind: "rerun",
        zh: "重算",
        en: "Re-run",
        options: { esp: Boolean(x.hasEsp) },
    };
}

export function ledger(molecules, m, activate, remove = null, compare = null, activeSpin = "α", followup = null) {
    const csvHeaders = LEDGER_COLUMNS.map((c) => c.label());
    const hasActions = Boolean(remove || compare || followup);
    const currentSpin = activeSpin === "β" ? "β" : "α";
    const items = [];
    let order = 0;
    for (const x of molecules) {
        const spins = x.unrestricted ? ["α", "β"] : ["α"];
        const canCompare = Boolean(x.grid || x.hasBasis);
        const nextAction = followup ? ledgerFollowupAction(x) : null;
        for (let si = 0; si < spins.length; si++) {
            const spin = spins[si];
            const isSameActiveSpin = x.id === m.id && (!x.unrestricted || spin === currentSpin);
            const { h, l, gap } = frontier(x.mos, spin);
            const nameText = title(x);
            const methodText = method(x);
            const homoVal = h ? h.energy * EV : null;
            const lumoVal = l ? l.energy * EV : null;
            const energyVal = x.meta.energy ?? null;
            const dipoleVal = x.meta.dipole ? norm(x.meta.dipole) : null;
            const diag = evaluateDiagnostics(x);
            let diagText = "—";
            let diagWarn = false;
            if (diag.spinContaminated && diag.slowConvergence) {
                diagText = t(
                    `⚠ 自旋污染 (Δ${fmt(diag.s2Deviation, 2)}) · 收敛慢 (${diag.cycles})`,
                    `⚠ Spin contam. (Δ${fmt(diag.s2Deviation, 2)}) · Slow SCF (${diag.cycles})`,
                );
                diagWarn = true;
            } else if (diag.spinContaminated) {
                diagText = t(
                    `⚠ 自旋污染 (Δ${fmt(diag.s2Deviation, 2)})`,
                    `⚠ Spin contam. (Δ${fmt(diag.s2Deviation, 2)})`,
                );
                diagWarn = true;
            } else if (diag.slowConvergence) {
                diagText = t(`⚠ 收敛慢 (${diag.cycles} 步)`, `⚠ Slow SCF (${diag.cycles})`);
                diagWarn = true;
            } else if (diag.cycles != null) {
                diagText = `${diag.cycles} ${t("步", "cyc")}`;
            }
            const values = [
                nameText,
                methodText,
                x.unrestricted ? spin : "—",
                homoVal,
                lumoVal,
                gap,
                energyVal,
                dipoleVal,
                diagText,
            ];
            const rowBtn = button(nameText, () => activate(x, spin));
            rowBtn.dataset.focusKey = "row:" + x.id + ":" + spin;
            if (isSameActiveSpin) rowBtn.setAttribute("aria-current", "true");
            const diagCell = diagWarn ? node("span", diagText, "diag-badge diag-warn") : diagText;
            const cells = [
                rowBtn,
                ...values.slice(1, 3),
                ...values.slice(3, 8).map((v, i) => fmt(v, i === 3 ? 7 : 4)),
                diagCell,
            ];
            if (hasActions) {
                const actionWrap = node("div", null, "row-actions");
                if (compare) {
                    const cmp = button(t("对照", "Compare"), () => compare(x, spin), "row-compare");
                    cmp.dataset.focusKey = "cmp:" + x.id + ":" + spin;
                    cmp.disabled = isSameActiveSpin || !canCompare;
                    cmp.setAttribute(
                        "aria-label",
                        t("对照 ", "Compare with ") + nameText + (x.unrestricted ? " (" + spin + ")" : ""),
                    );
                    actionWrap.append(cmp);
                }
                if (followup && nextAction && si === 0) {
                    const label = t(nextAction.zh, nextAction.en);
                    const nextBtn = button(label, () => followup(x, nextAction), "row-followup");
                    nextBtn.dataset.focusKey = "followup:" + x.id;
                    nextBtn.dataset.followupKind = nextAction.kind;
                    nextBtn.setAttribute("aria-label", label + " · " + nameText);
                    actionWrap.append(nextBtn);
                }
                if (remove && si === 0) {
                    const rm = button(t("移除", "Remove"), () => remove(x.id), "row-remove");
                    rm.dataset.focusKey = "rm:" + x.id;
                    rm.disabled = molecules.length < 2;
                    rm.setAttribute("aria-label", t("移除 ", "Remove ") + nameText);
                    actionWrap.append(rm);
                }
                cells.push(actionWrap);
            }
            items.push({
                order: order++,
                cells,
                isActive: x.id === m.id,
                sortValues: {
                    system: nameText,
                    method: methodText,
                    homo: homoVal,
                    lumo: lumoVal,
                    gap,
                    energy: energyVal,
                    dipole: dipoleVal,
                    diagnostics: diagText === "—" ? "" : diagText,
                },
                source: [...values, x.meta.smiles, x.meta.charge, x.meta.multiplicity, x.digest],
            });
        }
    }
    const sorted = sortLedgerRows(items, ledgerSort);
    $("total").textContent = "· " + molecules.length;
    const headRow = node("tr");
    for (const col of LEDGER_COLUMNS) {
        const text = col.label();
        if (!col.type) {
            const plainTh = node("th", text);
            plainTh.setAttribute("scope", "col");
            headRow.append(plainTh);
            continue;
        }
        const th = node("th");
        th.setAttribute("scope", "col");
        const activeDir = ledgerSort.key === col.key ? ledgerSort.dir : null;
        th.setAttribute("aria-sort", activeDir === "asc" ? "ascending" : activeDir === "desc" ? "descending" : "none");
        const sortBtn = button(
            "",
            () => {
                if (ledgerSort.key !== col.key) ledgerSort = { key: col.key, dir: "asc" };
                else if (ledgerSort.dir === "asc") ledgerSort = { key: col.key, dir: "desc" };
                else ledgerSort = { key: null, dir: null };
                ledger(molecules, m, activate, remove, compare, currentSpin, followup);
            },
            "sort-btn" + (activeDir ? " sorted" : ""),
        );
        sortBtn.dataset.focusKey = "sort:" + col.key;
        sortBtn.dataset.sortKey = col.key;
        const arrow = activeDir === "asc" ? "↑" : activeDir === "desc" ? "↓" : "";
        sortBtn.append(node("span", text), node("span", arrow, "sort-arrow"));
        sortBtn.lastChild.setAttribute("aria-hidden", "true");
        const nextHint =
            activeDir === "asc"
                ? t("按降序排列", "sort descending")
                : activeDir === "desc"
                  ? t("恢复默认顺序", "reset to default order")
                  : t("按升序排列", "sort ascending");
        sortBtn.setAttribute("aria-label", text + " · " + nextHint);
        th.append(sortBtn);
        headRow.append(th);
    }
    if (hasActions) {
        const actionTh = node("th", t("操作", "Action"));
        actionTh.setAttribute("scope", "col");
        headRow.append(actionTh);
    }
    const caption = node("caption", t("体系对照表", "System comparison table"), "sr-only");
    const body = node("tbody");
    for (const item of sorted) {
        const tr = node("tr");
        if (item.isActive) tr.classList.add("active");
        for (const value of item.cells) tr.append(value instanceof Element ? add(node("td"), value) : node("td", value));
        body.append(tr);
    }
    const ledgerEl = $("ledger");
    preserveFocus(
        ledgerEl,
        () => ledgerEl.replaceChildren(caption, add(node("thead"), headRow), body),
        () => ledgerEl.querySelector("button:not([disabled])") || $("system"),
    );
    $("csv").onclick = () =>
        csv("WaveLens-systems.csv", [
            [...csvHeaders, "SMILES", "charge", "multiplicity", "sha256"],
            ...sorted.map((item) => item.source),
        ]);
    $("send").hidden = !(local && embedded && m.meta.smiles);
    $("batch-send").hidden = !(local && embedded && molecules.some((x) => x.meta.smiles && x.mos.length));
}
