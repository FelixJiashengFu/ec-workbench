import { BOHR, EV, formula, frontier, symbols, difference, norm } from "./model.mjs";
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
function plotDOS(mos, reference, sigma) {
    const graph = $("dos");
    graph.replaceChildren();
    const firstEmpty = mos.filter((m) => m.occ === 0).map((m) => m.energy * EV);
    const lo = Math.floor(reference - 7),
        hi = Math.ceil(Math.max(reference + 10, firstEmpty.length ? Math.min(...firstEmpty) + 4 : reference));
    const vals = [[], []];
    const energies = mos
        .map((m) => [m.energy * EV, m.occ > 0 ? 0 : 1])
        .filter(([e]) => e > lo - 6 * sigma && e < hi + 6 * sigma);
    for (let i = 0; i <= 260; i++) {
        const x = lo + ((hi - lo) * i) / 260;
        const height = [0, 0];
        for (const [e, j] of energies)
            height[j] += Math.exp(-0.5 * ((x - e) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
        vals.forEach((row, k) => row.push(height[k]));
    }
    const max = Math.max(...vals.flat(), 1e-9);
    const ns = "http://www.w3.org/2000/svg",
        svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 300 118");
    svg.setAttribute("role", "img");
    svg.setAttribute(
        "aria-label",
        t(
            "态密度 · 绿色为占据轨道，橙色为未占轨道，水平轴为 eV",
            "Density of states · occupied in teal, virtual in orange. Energy in eV.",
        ),
    );
    function element(tag, attrs, text) {
        const item = document.createElementNS(ns, tag);
        for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value);
        if (text != null) item.textContent = text;
        svg.append(item);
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
    for (const [e, k] of energies)
        if (e >= lo && e <= hi) {
            const x = 16 + (260 * (e - lo)) / (hi - lo);
            element("path", {
                d: "M" + x + " 84V94",
                stroke: k ? "var(--accent)" : "var(--positive-phase)",
                "stroke-width": 1.5,
            });
        }
    graph.append(svg);
}

let showAll = false;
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
        panel(m.mos.length ? "levels" : "summary");
    }
    $("spin").hidden = !m.unrestricted;
    const spin = $("spin").value;
    const { occupied, virtual, h, l, gap } = frontier(m.mos, spin);
    const levels = m.mos.filter((o) => o.spin === spin);
    const overview = $("gap");
    const energyList = $("energy-list");
    overview.replaceChildren();
    $("dos-block").hidden = !levels.length;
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
                for (const mo of shown) {
                    const assigned = $("assign").value.toLowerCase();
                    const active =
                        $("system" + (assigned === "a" ? "" : "-b")).value === m.id &&
                        $("field-" + assigned).value === String(mo.index);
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
                plotDOS(levels, (h || l).energy * EV, Number($("sigma").value));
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
    list(s, [
        [t("来源", "Source"), meta.program || m.format],
        [t("方法", "Method"), method(m)],
        [t("原子数", "Atoms"), m.atoms.length],
        [t("基函数", "AO count"), m.nao],
        [t("电子数", "Electrons"), meta.electrons],
        [t("电荷", "Charge"), meta.charge],
        [t("多重度", "Multiplicity"), meta.multiplicity],
        ["⟨S²⟩", meta.s2 != null ? fmt(meta.s2, 5) : null],
        ["E / Eh", meta.energy != null ? fmt(meta.energy, 8) : null],
        ["|μ| / D", meta.dipole ? fmt(norm(meta.dipole), 4) : null],
        ["SMILES", meta.smiles],
        [t("几何", "Geometry"), meta.geometry],
        [t("文件单位", "Input unit"), m.grid?.units],
        [t("通道数", "Channels"), m.grid?.channels.length],
        [t("网格", "Grid"), m.grid?.dims.join(" × ")],
    ]);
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
export function ledger(molecules, m, activate, remove = null) {
    const csvHeaders = [
        t("体系", "System"),
        t("方法 / 基组", "Method / basis"),
        t("自旋", "Spin"),
        "HOMO / eV",
        "LUMO / eV",
        "Δε / eV",
        "E / Eh",
        "|μ| / D",
    ];
    const headers = remove ? [...csvHeaders, t("操作", "Action")] : csvHeaders;
    const rows = [],
        rowMeta = [],
        source = [];
    for (const x of molecules) {
        const spins = x.unrestricted ? ["α", "β"] : ["α"];
        for (let si = 0; si < spins.length; si++) {
            const spin = spins[si];
            const { h, l, gap } = frontier(x.mos, spin);
            const values = [
                title(x),
                method(x),
                x.unrestricted ? spin : "—",
                h ? h.energy * EV : null,
                l ? l.energy * EV : null,
                gap,
                x.meta.energy,
                x.meta.dipole ? norm(x.meta.dipole) : null,
            ];
            const rowBtn = button(title(x), () => activate(x, spin));
            rowBtn.dataset.focusKey = "row:" + x.id + ":" + spin;
            if (x.id === m.id) rowBtn.setAttribute("aria-current", "true");
            const cells = [
                rowBtn,
                ...values.slice(1, 3),
                ...values.slice(3).map((v, i) => fmt(v, i === 3 ? 7 : 4)),
            ];
            if (remove) {
                if (si === 0) {
                    const rm = button(t("移除", "Remove"), () => remove(x.id), "row-remove");
                    rm.dataset.focusKey = "rm:" + x.id;
                    rm.disabled = molecules.length < 2;
                    rm.setAttribute("aria-label", t("移除 ", "Remove ") + title(x));
                    cells.push(rm);
                } else {
                    cells.push("");
                }
            }
            rows.push(cells);
            rowMeta.push(x.id === m.id);
            source.push([...values, x.meta.smiles, x.meta.charge, x.meta.multiplicity, x.digest]);
        }
    }
    $("total").textContent = "· " + molecules.length;
    const result = table(headers, rows, { caption: t("体系对照表", "System comparison table") });
    const bodyRows = result.querySelectorAll("tbody tr");
    rowMeta.forEach((isActive, idx) => {
        if (isActive && bodyRows[idx]) bodyRows[idx].classList.add("active");
    });
    const ledgerEl = $("ledger");
    preserveFocus(
        ledgerEl,
        () => ledgerEl.replaceChildren(...result.children),
        () => ledgerEl.querySelector("button:not([disabled])") || $("system"),
    );
    $("csv").onclick = () =>
        csv("WaveLens-systems.csv", [[...csvHeaders, "SMILES", "charge", "multiplicity", "sha256"], ...source]);
    $("send").hidden = !(local && embedded && m.meta.smiles);
    $("batch-send").hidden = !(local && embedded && molecules.some((x) => x.meta.smiles && x.mos.length));
}
