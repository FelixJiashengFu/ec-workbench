"use strict";
// The charts always describe the full paired sample. A selection narrows only the row table.
window.createValidationInsights = function ({
  el, t, tr, esc, format, table, onSelect, exportRowsToCsv,
  announce = msg => window.ZAO_ANNOUNCE?.status(msg),
}) {
  let report, rows, active = 0, selectSlice;
  const model = () => el("model").value;
  const paired = () => report.audit.paired;
  const regression = () => report.task_type === "regression";
  const lossName = () => regression() ? "MAE" : tr("error");
  const modelName = key => key.toUpperCase();
  const stat = (label, value) => `<div><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`;
  const button = (index, label, count) => `<button type="button" data-case="${index}" class="va-case"
    ${count ? "" : "disabled"}>${esc(label)}<b>${count}</b></button>`;

  // Divide before subtraction so ranges crossing ±1e308 still project to finite SVG coordinates.
  function axis(values, symmetric = false) {
    const min = Math.min(...values);
    const max = Math.max(...values);
    const scale = Math.max(Math.abs(min), Math.abs(max)) || 1;
    const lo = symmetric ? -1 : min / scale;
    const hi = symmetric ? 1 : max / scale;
    return {
      project: v => hi === lo ? 0.5 : (v / scale - lo) / (hi - lo),
      ticks: hi === lo ? [[0.5, min]] : [0, 0.5, 1].map(f => [f, (lo * (1 - f) + hi * f) * scale]),
    };
  }

  function scatter(key, mode) {
    const residual = mode === "residual";
    const actual = rows.map(r => r.observed);
    const values = rows.map(r => r[(residual ? "residual_" : "estimated_") + key]);
    const x = axis(residual ? actual : actual.concat(values));
    const y = residual ? axis(values, true) : x;
    const px = f => 96 + f * 432;
    const py = f => 226 - f * 194;
    const title = tr(residual ? "residualLabel" : "parity");
    const guides = x.ticks.map(([f, value]) => `<path d="M${px(f)} 32V226"/>
      <text x="${px(f)}" y="248" text-anchor="middle">${format(value)}</text>`).join("") +
      y.ticks.map(([f, value]) => `<path d="M96 ${py(f)}H528"/>
      <text x="86" y="${py(f) + 4}" text-anchor="end">${format(value)}</text>`).join("");
    const reference = residual ? "M96 129H528" : "M96 226L528 32";
    const points = actual.map((v, i) => [px(x.project(v)), py(y.project(values[i]))]);
    // One path, independent of row count. Retain the exact coordinates for hit testing.
    const radius = rows.length > 500 ? 2.4 : 4.5;
    const dots = points.map(([x, y]) => `M${x.toFixed(2)} ${y.toFixed(2)}h.01`).join("");
    const svg = `<svg viewBox="0 0 594 282" role="img" aria-label="${esc(title)}" class="va-plot">
      <g class="va-guides">${guides}</g>
      <text x="96" y="16">${esc(title)}</text>
      <text x="312" y="273" text-anchor="middle">${esc(tr("observed"))}</text>
      <path class="va-reference" d="${reference}" />
      <path class="va-dots" d="${dots}" stroke-linecap="round" stroke-width="${radius * 2}" /></svg>`;
    return { svg, points };
  }

  function errorView(key, mode, interactive) {
    const m = report.diagnostics.models[modelName(key)];
    const { svg, points } = scatter(key, mode);
    const fields = ["under", "exact", "over"];
    const counts = fields.map((k, i) => interactive ? button(i, tr(k), m[k]) : stat(tr(k), m[k])).join("");
    const stats = stat(tr("median"), format(m.median_absolute)) +
      stat(tr("p90"), format(m.p90_absolute)) + stat(tr("largest"), format(m.max_absolute));
    const controls = interactive ? `<div class="va-spot">
      <label for="va-cursor">${esc(tr("locate"))}</label>
      <input type="range" id="va-cursor" min="0" max="${rows.length - 1}" value="${active}" step="1" />
      <output id="va-point" for="va-cursor"></output>
      <button type="button" class="bridge-link-btn" id="va-pick-point">${esc(tr("pickPoint"))}</button></div>` : "";
    const html = `<div class="va-visual"><div>${svg}</div><div class="va-reading">
      <div class="va-stats">${stats}</div><div class="va-cases">${counts}</div>${controls}</div></div>`;
    return { html, points };
  }

  function bindPlot(key, points) {
    const svg = el("chart").querySelector("svg");
    const ring = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    ring.setAttribute("r", 8);
    ring.setAttribute("class", "va-ring");
    svg.append(ring);
    const cursor = el("cursor");
    function inspect(i) {
      active = i;
      const [x, y] = points[i];
      ring.setAttribute("cx", x);
      ring.setAttribute("cy", y);
      cursor.value = i;
      const r = rows[i];
      const desc = `#${r.row} · ${r.name || r.smiles} · ${format(r.observed)} → ${format(r["estimated_" + key])}` +
        ` · ${tr("residual")} ${format(r["residual_" + key])}`;
      el("point").textContent = desc;
      cursor.setAttribute("aria-valuetext", desc);
    }
    const pick = () => onSelect({ type: "point", row: rows[active].row });
    function nearest(event) {
      const matrix = svg.getScreenCTM();
      if (!matrix) return;
      const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
      let best = 16 ** 2, index = -1;
      points.forEach(([x, y], i) => {
        const d = (p.x - x) ** 2 + (p.y - y) ** 2;
        if (d < best) { best = d; index = i; }
      });
      if (index !== -1 && index !== active) inspect(index);
      return index !== -1;
    }
    svg.addEventListener("pointermove", event => { if (event.pointerType === "mouse") nearest(event); });
    svg.addEventListener("click", event => { if (nearest(event)) pick(); });
    cursor.addEventListener("input", () => inspect(cursor.valueAsNumber));
    el("pick-point").addEventListener("click", pick);
    inspect(active);
    selectSlice = index => onSelect({ type: ["under", "exact", "over"][index], key });
  }

  // These tables are rebuilt for the selected model and language. Keep the
  // visible DOM bounded, but retain global row offsets for drill-down and print.
  const pages = { pairs: 0, classes: 0, units: 0 };
  function pagedTable(id, caption, headers, items, render, interactive, size = 25) {
    if (!interactive || items.length <= size) return table(caption, headers, items.map(render));
    const count = Math.ceil(items.length / size);
    const page = Math.max(0, Math.min(pages[id] || 0, count - 1));
    pages[id] = page;
    const start = page * size;
    const body = items.slice(start, start + size).map((item, i) => render(item, start + i));
    const control = (step, key, disabled) => `<button type="button" class="btn btn-secondary btn-sm"
      data-page="${id}" data-step="${step}" ${disabled ? "disabled" : ""}>${esc(t(key))}</button>`;
    return table(caption, headers, body) + `<div class="va-page-tools" role="group" aria-label="${esc(caption)}">
      ${control(-1, "common.prev_page", !page)}
      <span class="va-page-info">${page + 1} / ${count} · ${items.length}</span>
      ${control(1, "common.next_page", page + 1 === count)}</div>`;
  }

  function classView(key, interactive) {
    const { classes, cells } = report.diagnostics.models[modelName(key)];
    const labels = classes.map(c => c.label);
    const cell = (i, label) => {
      const count = cells[i]?.n || 0;
      if (!interactive || !count) return String(count);
      return `<button class="va-cell" type="button" data-case="${i}" aria-label="${esc(label)} · ${count}">${count}</button>`;
    };
    const title = tr("matrix");
    let matrix;
    // Large vocabularies are sparse. Render observed pairs, never a K × K DOM.
    if (classes.length <= 10) {
      const byLabel = new Map(labels.map((value, i) => [value, i]));
      const entries = new Map(cells.map((c, i) => [byLabel.get(c.actual) * labels.length + byLabel.get(c.predicted), i]));
      matrix = table(title, [tr("pair"), ...labels], labels.map((label, i) => {
        const row = labels.map((pred, j) => {
          const index = entries.get(i * labels.length + j);
          return `<td class="${i === j ? "va-hit" : "va-miss"}">${cell(index, label + " → " + pred)}</td>`;
        }).join("");
        return `<tr><th scope="row">${esc(label)}</th>${row}</tr>`;
      }));
    } else {
      matrix = pagedTable("pairs", title, [tr("observed"), tr("predicted"), tr("number")],
        cells, ({ actual, predicted }, i) => `<tr><th scope="row">${esc(actual)}</th>
          <td>${esc(predicted)}</td><td>${cell(i, actual + " → " + predicted)}</td></tr>`, interactive);
    }
    const byClass = pagedTable("classes", tr("perClass"), [tr("class"), "n", tr("precision"), tr("recall"), "F1"],
      classes, c => `<tr><th scope="row">${esc(c.label)}</th><td>${c.support}</td>
        <td>${format(c.precision)}</td><td>${format(c.recall)}</td><td>${format(c.f1)}</td></tr>`, interactive);
    if (interactive) selectSlice = index => onSelect({ type: "cell", key, ...cells[index] });
    return `<div class="va-visual va-class"><div><h4>${esc(title)}</h4>${matrix}</div>
      <div><h4>${esc(tr("perClass"))}</h4>${byClass}</div></div>`;
  }

  function groupsHtml(interactive) {
    const { units, equal_unit_loss: equal, subsets } = report.diagnostics;
    const headings = [tr("subset"), "n", "A · " + lossName()];
    if (paired()) headings.push("B · " + lossName(), "Δ");
    function line(label, item, action) {
      const title = interactive && action && item.n ? `<button type="button" class="bridge-link-btn"
        ${action}>${esc(label)}</button>` : esc(label);
      return `<tr><th scope="row">${title}</th><td>${item.n}</td><td>${format(item.loss_a)}</td>` +
        (paired() ? `<td>${format(item.loss_b)}</td><td>${format(item.delta)}</td>` : "") + "</tr>";
    }
    const body = Object.entries(subsets).map(([key, value]) => line(tr(key), value, `data-subset="${key}"`));
    if (units.length) body.push(line(tr("equal"), equal));
    const subset = table(tr("subset"), headings, body);
    let breakdown = "";
    if (units.length) {
      const list = units.map((item, i) => ({ item, i })).sort((a, b) => b.item.loss_a - a.item.loss_a);
      const heading = tr(report.audit.grouping);
      const rows = pagedTable("units", heading, [heading, ...headings.slice(1)], list,
        ({ item, i }) => line(item.key, item, `data-unit="${i}"`), interactive, 10);
      breakdown = `<h4>${esc(tr("unitList", { total: list.length }))}</h4>${rows}
        ${interactive ? `<button type="button" class="bridge-link-btn" data-unit-save>${esc(tr("saveUnits"))}</button>` : ""}`;
    }
    return `${subset}<p class="muted-text">${esc(tr("lossHelp"))}</p>${breakdown}`;
  }

  function draw() {
    if (!report?.diagnostics) return;
    const key = model();
    const chart = el("chart");
    if (regression()) {
      const { html, points } = errorView(key, el("mode").value, true);
      chart.innerHTML = html;
      bindPlot(key, points);
    } else {
      chart.innerHTML = classView(key, true);
    }
  }

  function show(data) {
    if (report !== data) {
      active = pages.pairs = pages.classes = pages.units = 0;
      el("model").value = "a";
      el("mode").value = "residual";
      el("group-details").open = false;
    }
    report = data;
    rows = report?.rows.filter(r => r.included) || [];
    el("insights").hidden = !report?.diagnostics;
    el("chart").replaceChildren();
    el("groups").replaceChildren();
    selectSlice = null;
    if (!report?.diagnostics) return;
    el("model").hidden = !paired();
    el("mode").hidden = !regression();
    draw();
    el("groups").innerHTML = groupsHtml(true);
  }

  function sliceName(slice) {
    if (slice.type === "unit") return slice.value;
    if (slice.type === "point") return "#" + slice.row;
    const model = slice.key ? modelName(slice.key) + " · " : "";
    if (slice.type === "cell") return model + slice.actual + " → " + slice.predicted;
    return model + tr(slice.type);
  }

  function matches(row, slice) {
    if (!slice) return true;
    if (!row.included) return false;
    const residual = row["residual_" + slice.key];
    switch (slice.type) {
      case "point": return row.row === slice.row;
      case "cell": return row.observed === slice.actual && row["estimated_" + slice.key] === slice.predicted;
      case "under": return residual < 0;
      case "over": return residual > 0;
      case "exact": return residual === 0;
      case "unit": return row[slice.column] === slice.value;
      case "unseen_parent": return ["shared_scaffold", "new_scaffold"].includes(row.overlap);
      case "new_scaffold": return row.overlap === "new_scaffold";
      case "complete": return true;
      default: return false;
    }
  }

  function printCharts() {
    const models = paired() ? ["a", "b"] : ["a"];
    return models.map(key => `<section><h2>${esc(tr(key === "a" ? "resultA" : "resultB"))}</h2>
      ${regression() ? errorView(key, "residual", false).html : classView(key, false)}</section>`).join("") +
      `<section><h2>${esc(tr("groupTitle"))}</h2>${groupsHtml(false)}</section>`;
  }

  el("insights").addEventListener("click", event => {
    const button = event.target.closest("button[data-page]");
    if (!button || button.disabled || !report) return;
    const { page, step } = button.dataset;
    const delta = Number(step);
    if (!Object.prototype.hasOwnProperty.call(pages, page) || !Number.isFinite(delta) || !delta) return;
    const prevPage = pages[page] || 0;
    pages[page] = Math.max(0, prevPage + delta);
    if (page === "units") el("groups").innerHTML = groupsHtml(true);
    else draw();
    const selector = `button[data-page="${page}"]`;
    const root = el("insights");
    const focusTarget = root.querySelector(selector + `[data-step="${step}"]:enabled`) ||
      root.querySelector(selector + ":enabled");
    focusTarget?.focus();
    if (pages[page] !== prevPage) {
      const tools = (focusTarget || root.querySelector(selector))?.closest(".va-page-tools");
      const info = tools?.querySelector(".va-page-info")?.textContent?.trim();
      if (info) {
        const label = tools.getAttribute("aria-label")?.trim();
        announce?.(label ? `${label}: ${info}` : info);
      }
    }
  });
  el("model").addEventListener("change", () => {
    pages.pairs = pages.classes = 0;
    draw();
  });
  el("mode").addEventListener("change", draw);
  el("chart").addEventListener("click", event => {
    const button = event.target.closest("[data-case]");
    if (button) selectSlice?.(Number(button.dataset.case));
  });
  el("groups").addEventListener("click", event => {
    if (!report) return;
    const { units } = report.diagnostics;
    const button = event.target.closest("button");
    if (!button) return;
    if (button.hasAttribute("data-unit-save")) {
      const headers = ["key", "n", "loss_a", "loss_b", "delta"];
      exportRowsToCsv({ filename: "holdout-units.csv", headers, rows: units.map(r => headers.map(h => r[h])) });
    } else if (button.dataset.subset) {
      onSelect({ type: button.dataset.subset });
    } else if (button.hasAttribute("data-unit")) {
      onSelect({ type: "unit", column: report.audit.grouping === "murcko" ? "scaffold" : "group",
        value: units[Number(button.dataset.unit)].key });
    }
  });
  return { show, matches, sliceName, printCharts };
};

// An archive has no external assets, scripts or live controls. All user strings
// in the shared table/chart renderers are escaped before reaching this template.
window.holdoutDocument = function ({ esc, tr, report, summary, charts, records, method }) {
  const heading = esc(report.target || tr(report.task_type === "regression" ? "reg" : "clf"));
  const lang = document.documentElement.lang.startsWith("zh") ? "zh-CN" : "en";
  return `<!doctype html>
<html lang="${lang}"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>${heading} · ${esc(tr("record"))}</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#152b3e;background:#edf2f6;font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1220px;margin:auto;background:white;padding:clamp(14px,4vw,48px);overflow-wrap:anywhere}
header{border-top:6px solid #176f70;padding:20px 0 10px}header b{letter-spacing:1px;color:#176f70;font-size:13px}
h1{font-size:clamp(30px,4vw,45px);line-height:1.18;margin:10px 0}h2{font-size:21px;margin:24px 0 12px;border-top:1px solid #adbec9;padding-top:15px}
h4{margin:0 0 8px}p,small,.muted-text{color:#495e70}small{display:block}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
.va-counts,.va-stats,.va-cases,.va-tables,.va-visual{display:grid;gap:12px;grid-template-columns:repeat(4,minmax(0,1fr));margin:12px 0}
.va-stats,.va-cases{grid-template-columns:repeat(3,minmax(0,1fr))}.va-tables,.va-visual{grid-template-columns:1.25fr 1fr;align-items:start;gap:24px}
.va-tables>div,.va-visual>div{min-width:0}.va-warning{background:#fcf1d9;padding:12px;color:#724300;border-left:3px solid #a56809}
.va-counts>div,.va-cases>div,.va-stats>div{background:#eef6f7;padding:12px;color:#245365;font-size:13px}
strong{font-size:20px;display:block;color:#115962}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{text-align:left;vertical-align:top;padding:8px;border-bottom:1px solid #d6e1e8;max-width:32ch}th{font-weight:600}
thead,.va-hit{background:#e6f1f3;color:#174b52}tbody tr:nth-child(even){background:#f6f9fa}pre{white-space:pre-wrap;font:12px/1.55 ui-monospace,monospace}
.va-plot{width:100%;display:block}.va-plot text{font:13px system-ui;fill:#33495e}.va-guides path{stroke:#d5dfe7;fill:none}
.va-reference{fill:none;stroke:#657e8d;stroke-dasharray:5 4}.va-dots{stroke:#08716d;fill:none}.va-visual{align-items:center}
@media screen and (max-width:850px){.va-visual,.va-tables{display:block}.va-counts{grid-template-columns:1fr 1fr}}
@page{size:landscape;margin:12mm}
@media print{body,main{background:white;padding:0;font-size:10pt}table{font-size:8pt}td,th{padding:4px}tr,.va-visual,.va-counts{break-inside:avoid}
  .table-wrap{overflow:visible}h2,h4{break-after:avoid}#records{break-before:page}#records table{table-layout:fixed;font-size:7pt}
  #records th:first-child{width:4%}#records th:nth-last-child(2){width:18%}*{print-color-adjust:exact}}
</style></head><body><main>
<header><b>EC WORKBENCH · ${esc(tr("record"))}${report.demo ? " · " + esc(tr("demoBadge")) : ""}</b>
<h1>${heading}</h1><p>${esc(tr("reportAll"))}</p>${report.demo ? `<p>${esc(tr("demoHint"))}</p>` : ""}</header>
${summary}${charts}
<section><h2>${esc(tr("method"))}</h2><pre>${esc(method)}</pre></section>
<section id="records"><h2>${esc(tr("peek"))} · ${report.rows.length}</h2>${records}</section>
</main></body></html>`;
};
