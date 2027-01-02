// Inputs and results stay in this tab. Only explicit validation sends CSV text to the local API.
window.createHoldoutValidation = function ({
  $, t, apiJson, escapeHtml: esc, buildCsvContent, exportRowsToCsv, triggerBlobDownload,
  createPaginationController, handoffToPanel, getTraining, setControlBusy,
}) {
  const panel = $("holdout-validation");
  const el = id => $(`va-${id}`);
  const tr = (id, args) => t(`val.${id}`, args);
  const composeAccessibleLabel = (visibleLabel, context = "") => {
    if (window.ZAO_I18N?.composeAccessibleLabel) {
      return window.ZAO_I18N.composeAccessibleLabel(visibleLabel, context);
    }
    const label = visibleLabel == null ? "" : String(visibleLabel).trim();
    const extra = context == null ? "" : String(context).trim();
    if (label && extra) return `${label} · ${extra}`;
    return label || extra;
  };
  const keys = ["current", "reference", "training"];
  const strata = ["seen_structure", "same_parent", "shared_scaffold", "new_scaffold"];
  const sources = {};
  let demo, latest, report, pending, slice;
  let visible = [];
  const format = v => Number.isFinite(v) ? String(Number(v.toPrecision(5))) : "—";

  function setDisabled(node, disabled, opts) {
    if (!node) return;
    if (window.ZaoFocus?.setControlDisabled) {
      window.ZaoFocus.setControlDisabled(node, disabled, opts);
    } else {
      node.disabled = Boolean(disabled);
    }
  }

  function setHidden(node, hidden, opts) {
    if (!node) return;
    if (window.ZaoFocus?.setElementHidden) {
      window.ZaoFocus.setElementHidden(node, hidden, opts);
    } else {
      node.classList.toggle("hidden", Boolean(hidden));
    }
  }

  function syncTraining() {
    el("training-copy").classList.toggle("hidden", Boolean(demo) || !getTraining?.()?.smiles?.length);
  }

  function showInputs() {
    syncTraining();
    el("copy-note").classList.toggle("hidden", !sources.training?.snapshot);
    el("latest-b").classList.toggle("hidden", Boolean(demo) || !sources.current || !latest ||
      sources.current.origin === latest);
    for (const key of keys) {
      const file = sources[key];
      el(`${key}-name`).textContent = file?.name ?? tr("empty");
      const save = el(key + "-save");
      save.classList.toggle("hidden", file?.textCSV === undefined);
      save.setAttribute("aria-label", composeAccessibleLabel(tr("saveInput"), tr(key)));
      const clear = el(key + "-clear");
      clear.classList.toggle("hidden", !file);
      clear.setAttribute("aria-label", tr("remove", { source: tr(key) }));
    }
    el("demo").classList.toggle("hidden", !demo);
    const runBtn = el("run");
    const isBusy = Boolean(pending);
    if (isBusy && sources.current) {
      setDisabled(runBtn, false);
      if (typeof setControlBusy === "function") {
        setControlBusy(runBtn, true, { busyKey: "pending.running", idleKey: "val.run", announce: false });
      } else {
        runBtn.setAttribute("aria-disabled", "true");
        runBtn.setAttribute("aria-busy", "true");
        runBtn.classList.add("is-busy");
      }
    } else {
      if (typeof setControlBusy === "function") {
        setControlBusy(runBtn, false);
      } else {
        runBtn.removeAttribute("aria-disabled");
        runBtn.removeAttribute("aria-busy");
        runBtn.classList.remove("is-busy");
      }
      setDisabled(runBtn, !sources.current, {
        fallbacks: [el("current"), el("reset")],
        container: el("settings"),
        focusOptions: { preventScroll: true },
      });
    }
    setHidden(el("cancel"), !pending, {
      fallbacks: [sources.current ? runBtn : null, el("current"), el("reset")].filter(Boolean),
      focusOptions: { preventScroll: true },
    });
    const noGroupColumn = Boolean(demo || sources.current?.snapshot || sources.reference?.snapshot);
    el("task").disabled = noGroupColumn;
    el("target").readOnly = Boolean(demo);
    el("group").querySelector('[value="provided"]').disabled = noGroupColumn;
    if (noGroupColumn && el("group").value === "provided") el("group").value = "murcko";
  }

  function invalidate() {
    pending?.abort();
    report = pending = null;
    el("status").textContent = "";
    el("status").classList.remove("va-error");
    el("results").classList.add("hidden");
    pager.reset();
    slice = null;
    visible = [];
    insights.show(null);
    el("query").value = "";
    el("sort").replaceChildren();
    el("filter").replaceChildren();
    el("slice").textContent = el("count").textContent = "";
    for (const id of ["preview", "summary", "method"]) el(id).replaceChildren();
    showInputs();
  }

  function reset() {
    for (const key of keys) {
      delete sources[key];
      el(key).value = "";
    }
    demo = null;
    el("settings").reset();
    invalidate();
  }

  function begin() {
    invalidate();
    pending = new AbortController();
    showInputs();
    el("status").textContent = tr("running");
    return pending.signal;
  }

  function fail(error, signal) {
    if (signal.aborted) return;
    invalidate();
    el("status").textContent = tr("fail", { error: error.message });
    el("status").classList.add("va-error");
    showInputs();
  }

  async function read(file) {
    if (!file) return null;
    if (file.textCSV !== undefined) return file.textCSV;
    if (file.size > 4 * 1024 * 1024) throw new Error(tr("fileError"));
    try {
      return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(await file.arrayBuffer());
    } catch {
      throw new Error(tr("fileError"));
    }
  }

  async function run() {
    if (pending || !sources.current || !el("settings").reportValidity()) return;
    const signal = begin();
    try {
      const [current_csv, reference_csv, training_csv] = await Promise.all(keys.map(key => read(sources[key])));
      if (signal.aborted) return;
      const data = await apiJson("/api/holdout/validate", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal,
        body: JSON.stringify({
          current_csv, reference_csv, training_csv, task_type: el("task").value,
          grouping: el("group").value, target: el("target").value,
          seed: el("seed").valueAsNumber, resamples: Number(el("draws").value),
        }),
      });
      if (signal.aborted) return;
      data.sources = Object.fromEntries(keys.filter(k => sources[k]).map(k => [k, sources[k].name]));
      if (demo) data.demo = { ...demo, included_sources: Object.keys(data.sources) };
      pending = null;
      report = data;
      showInputs();
      render();
    } catch (error) {
      fail(error, signal);
    }
  }

  for (const key of keys) {
    el(key + "-save").addEventListener("click", () => {
      const csv = sources[key]?.textCSV;
      if (csv === undefined) return;
      // Replay checks the submitted UTF-8 bytes. Do not add a BOM or reformat cells.
      triggerBlobDownload(new Blob([csv], { type: "text/csv;charset=utf-8" }), "holdout-" + key + ".csv");
    });
    el(key).addEventListener("change", event => {
      const file = event.target.files[0];
      if (!file) return;
      // Never compare a user's table with a hidden example baseline.
      if (demo) reset();
      sources[key] = file;
      invalidate();
    });
    el(`${key}-clear`).addEventListener("click", () => {
      delete sources[key];
      el(key).value = "";
      if (key === "current") {
        el("target").value = "";
        if (demo) reset();
      }
      invalidate();
      el(key).focus();
    });
  }

  for (const id of ["esol", "bbb"]) {
    el(id).addEventListener("click", async () => {
      const signal = begin();
      try {
        const examples = await apiJson("/static/validation-demo.json", { signal });
        if (signal.aborted) return;
        const item = examples[id];
        reset();
        demo = item.manifest;
        el("task").value = item.task_type;
        el("target").value = item.target;
        const files = [demo.outputs.descriptors, demo.outputs.morgan, demo.training_csv];
        keys.forEach((key, i) => {
          sources[key] = { name: files[i].file, textCSV: item[`${key}_csv`] };
        });
        showInputs();
        await run();
      } catch (error) {
        fail(error, signal);
      }
    });
  }

  function usePrediction(key = "current") {
    if (!latest) return;
    if (demo) reset();
    const isReference = key === "reference";
    const other = sources[isReference ? "current" : "reference"];
    if (isReference && !other) return;
    if ((isReference || other?.snapshot) && el("task").value !== latest.task_type) {
      el("status").textContent = tr("taskConflict");
      el("status").classList.add("va-error");
      return;
    }
    // Capture the whole prediction, independent of sorting, row selection and triage filters.
    const fields = ["name", "smiles", "prediction", "actual"];
    sources[key] = {
      name: tr("currentSource", { file: latest.output_csv_name || latest.target_col }),
      textCSV: buildCsvContent(fields, latest.rows.map(row => fields.map(k => row[k]))),
      snapshot: true, origin: latest,
    };
    el(key).value = "";
    el("task").value = latest.task_type;
    if (!isReference || !el("target").value) el("target").value = latest.target_col || "";
    invalidate();
    panel.open = true;
    el("run").focus({ preventScroll: true });
    panel.scrollIntoView({ block: "start" });
  }

  function table(caption, headers, body) {
    return `<div class="table-wrap" tabindex="0"><table class="data-table">
      <caption class="sr-only">${esc(caption)}</caption>
      <thead><tr>${headers.map(h => `<th scope="col">${esc(h)}</th>`).join("")}</tr></thead>
      <tbody>${body.join("")}</tbody></table></div>`;
  }

  function score(value, low, high) {
    const interval = low == null ? "" : `<small>[${format(low)}, ${format(high)}]</small>`;
    return `<td>${format(value)}${interval}</td>`;
  }

  function metricsTable(metrics, paired) {
    const names = { mae: "MAE", rmse: "RMSE", r2: "R²", spearman: "Spearman ρ", mcc: "MCC" };
    const headers = [tr("metric"), tr("resultA")];
    if (paired) headers.push(tr("resultB"), tr("delta"));
    const rows = Object.entries(metrics).map(([key, m]) => {
      let line = `<th scope="row">${esc(names[key] || tr(key))}</th>` + score(m.estimate, m.lower, m.upper);
      if (paired) {
        line += score(m.reference, m.reference_lower, m.reference_upper);
        line += score(m.delta, m.delta_lower, m.delta_upper);
      }
      return `<tr>${line}</tr>`;
    });
    return table(tr("scores"), headers, rows);
  }

  function trainingTable(training, paired, regression) {
    if (!training) return `<p class="muted-text">${esc(tr("noTrain"))}</p>`;
    const loss = regression ? "MAE" : tr("error");
    const headers = [tr("strata"), tr("count"), `A · ${loss}`];
    if (paired) headers.push(`B · ${loss}`);
    const rows = strata.map(key => {
      const sub = training.evaluated[key];
      return `<tr><th scope="row">${esc(tr(key))}</th>
        <td>${training.overlap[key] || 0} / ${sub?.n || 0}</td>
        ${score(sub?.mean_loss_a)}${paired ? score(sub?.mean_loss_b) : ""}</tr>`;
    });
    return table(tr("strata"), headers, rows);
  }

  const insights = window.createValidationInsights({
    el, t, tr, esc, format, table, exportRowsToCsv,
    onSelect(next) {
      slice = next;
      el("query").value = "";
      el("filter").value = "all";
      refreshRows();
      el("slice").focus();
    },
  });

  function visibleRows() {
    if (!report) return [];
    const filter = el("filter").value;
    const sort = el("sort").value;
    const q = el("query").value.trim().toLowerCase();
    const classification = report.task_type === "classification";
    const filtered = report.rows.filter(r => {
      if (!insights.matches(r, slice)) return false;
      if (q && ![r.name, r.smiles, r.canonical, r.scaffold, r.group, r.excluded_reason,
        ...(classification ? [r.observed, r.estimated_a, r.estimated_b] : [])].some(
          v => v != null && String(v).toLowerCase().includes(q))) return false;
      if (filter === "excluded") return !r.included;
      if (filter === "tie") return r.loss_delta === 0;
      if (filter === "worse") return r.loss_delta > 0;
      if (filter === "better") return r.loss_delta < 0;
      return filter === "all" || r.overlap === filter;
    });
    if (sort === "sourceOrder") return filtered;
    const metric = sort === "lossB" ? "loss_b" : sort === "gap" ? "loss_delta" : "loss_a";
    return filtered.sort((a, b) => {
      if (a.included !== b.included) return a.included ? -1 : 1;
      return Math.abs(b[metric]) - Math.abs(a[metric]) || a.row - b.row;
    });
  }

  function refreshRows({ reset = true } = {}) {
    visible = visibleRows();
    if (reset) pager.reset();
    el("count").textContent = tr("matches", { n: visible.length, total: report.rows.length });
    el("slice").classList.toggle("hidden", !slice);
    el("slice").textContent = slice ? tr("clearSlice", { label: insights.sliceName(slice) }) : "";
    pager.render();
  }

  function rowTable(rows) {
    const paired = report.audit.paired;
    const regression = report.task_type === "regression";
    const headers = ["#", t("common.col_name"), t("predict.col_actual"), "A"];
    if (paired) headers.push("B");
    if (regression) headers.push("A · " + tr("residual"));
    headers.push(`A · ${tr("loss")}`);
    if (paired) headers.push("B · " + tr("loss"), `Δ ${tr("loss")}`);
    if (report.audit.grouping === "provided") headers.push(tr("provided"));
    headers.push(tr("strata"), "SMILES", tr("reason"));
    const display = value => regression && value.trim() && Number.isFinite(Number(value))
      ? format(Number(value)) : value || "—";
    const body = rows.map(r => {
      const fields = [r.row, r.name || r.smiles, display(r.actual), display(r.prediction)];
      if (paired) fields.push(display(r.reference));
      if (regression) fields.push(format(r.residual_a));
      fields.push(r.included ? format(r.loss_a) : tr("excluded"));
      if (paired) fields.push(format(r.loss_b), format(r.loss_delta));
      if (report.audit.grouping === "provided") fields.push(r.group);
      fields.push(tr(r.overlap), r.smiles, r.excluded_reason || "—");
      return `<tr>${fields.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`;
    });
    return rows.length ? table(tr("peek"), headers, body) : esc(tr("none"));
  }

  function renderPreview({ slice: rows }) {
    el("studio").disabled = el("filtered-csv").disabled = !rows.length;
    el("preview").innerHTML = rowTable(rows);
  }

  const pager = createPaginationController({
    barId: "va-pager", prevId: "va-prev", nextId: "va-next", infoId: "va-page",
    pageSize: 20, getItems: () => visible, onPageChange: renderPreview,
  });

  function lossBar(portable) {
    const { lower_a, equal, lower_b } = report.audit.paired_loss;
    const counts = { better: lower_a, tie: equal, worse: lower_b };
    const keys = Object.keys(counts);
    if (portable) return '<div class="va-stats">' + keys.map(key =>
      `<div>${esc(tr(key))}<strong>${counts[key]}</strong></div>`).join("") + "</div>";
    const bars = keys.map(key => `<span class="va-${key}" data-loss="${key}" style="flex:${counts[key]}"></span>`);
    const controls = keys.map(key => `<button class="bridge-link-btn" type="button"
      data-loss="${key}" ${counts[key] ? "" : "disabled"}>
      <i class="va-${key}" aria-hidden="true"></i>${esc(tr(key))} · ${counts[key]}</button>`);
    return `<div class="va-breakdown">
      <div class="va-track" aria-hidden="true">${bars.join("")}</div>
      <div class="va-bar"><span class="muted-text">${esc(tr("tally"))}</span>${controls.join("")}</div>
    </div>`;
  }

  function scoreSummary(portable = false) {
    const { audit: a, statistics: s, training, method } = report;
    const regression = report.task_type === "regression";
    const warnings = [];
    if (training?.overlap.seen_structure) warnings.push(tr("leak"));
    if (training?.overlap.same_parent) warnings.push(tr("parentWarn"));
    if (a.n_excluded) warnings.push(tr("missing", {
      y: a.missing_actual, a: a.missing_prediction, b: a.missing_reference_prediction,
    }));
    if (a.n_duplicates) warnings.push(tr("duplicates", { n: a.n_duplicates }));
    if (a.n_acyclic && (training || a.grouping === "murcko")) warnings.push(tr("acyclic", { n: a.n_acyclic }));
    if (s.resamples && s.n_groups < 20) warnings.push(tr(s.n_groups < method.min_units ? "few" : "small"));
    if (s.resamples && a.grouping === "row") warnings.push(tr("rowWarn"));
    if (a.unobserved_predictions?.length) warnings.push(tr("unseen"));
    if (s.resamples && a.has_group_column && a.grouping !== "provided") warnings.push(tr("unusedGroup"));
    if (a.prediction_counts) {
      if (Object.keys(a.support).length === 1) warnings.push(tr("oneObserved"));
      for (const [model, counts] of Object.entries(a.prediction_counts)) {
        const labels = Object.keys(counts);
        if (labels.length === 1) warnings.push(tr("constant", { model, label: labels[0] }));
      }
    }
    const counts = [
      [tr("rows"), `${a.n_evaluated} / ${a.n_input}`],
      [tr("groups"), s.n_groups], [tr("excluded"), a.n_excluded],
      [tr("seen_structure"), training ? (training.overlap.seen_structure || 0) : "—"],
    ];
    function countsText(values) {
      const items = Object.entries(values);
      return items.slice(0, 20).map(([label, n]) => `${label} (${n})`).join(" · ") +
        (items.length > 20 ? " …" : "");
    }
    const support = a.support && [countsText(a.support), ...Object.entries(a.prediction_counts).map(
      ([model, values]) => `${model} · ${countsText(values)}`
    )].join("   /   ");
    return `
      <div class="va-counts">${counts.map(([k, v]) => `<div>${esc(k)}<strong>${esc(v)}</strong></div>`).join("")}</div>
      ${warnings.length ? `<div class="va-warning">${warnings.map(esc).join(" ")}</div>` : ""}
      ${support ? `<p class="muted-text">${esc(tr("support"))} · ${esc(support)}</p>` : ""}
      <div class="va-tables">
        <div>${metricsTable(s.metrics, a.paired)}</div>
        <div>${trainingTable(training, a.paired, regression)}
          <p class="muted-text">${esc(tr(regression ? "legendReg" : "legendClf"))}
          ${s.resamples && s.n_groups >= method.min_units ? esc(tr("interval")) : ""}</p>
        </div>
      </div>${a.paired ? lossBar(portable) : ""}`;
  }

  function render() {
    if (!report) return;
    const { audit: a, statistics: s, training, method, sha256, sources: names } = report;
    el("summary").innerHTML = scoreSummary();
    el("method").textContent = JSON.stringify({
      sources: names, sha256, method, seed: s.seed, resamples: s.resamples, rdkit: a.rdkit_version,
      python: report.python_version, workbench: report.workbench_version,
    }, null, 2);
    const filter = el("filter").value;
    const choices = ["all", "excluded", ...(a.paired ? ["worse", "tie", "better"] : []), ...(training ? strata : [])];
    el("filter").replaceChildren(...choices.map(key => new Option(tr(key), key)));
    if (choices.includes(filter)) el("filter").value = filter;
    const sort = el("sort").value;
    const sorts = ["lossA", ...(a.paired ? ["lossB", "gap"] : []), "sourceOrder"];
    el("sort").replaceChildren(...sorts.map(key => new Option(tr(key), key)));
    if (sorts.includes(sort)) el("sort").value = sort;
    insights.show(report);
    refreshRows({ reset: false });
    el("status").textContent = tr("ready", { n: a.n_evaluated });
    el("results").classList.remove("hidden");
  }

  function exportCsv(rows, filename) {
    if (!report) return;
    const headers = Object.keys(report.rows[0]);
    exportRowsToCsv({ filename, headers, rows: rows.map(r => headers.map(k => r[k])) });
  }
  el("csv").addEventListener("click", () => exportCsv(report?.rows, "holdout-rows.csv"));
  el("filtered-csv").addEventListener("click", () => exportCsv(visible, "holdout-filtered.csv"));
  el("cancel").addEventListener("click", () => {
    invalidate();
    el("status").textContent = tr("cancelled");
    el(sources.current ? "run" : "current").focus();
  });
  el("html").addEventListener("click", () => {
    if (!report) return;
    const html = window.holdoutDocument({
      esc, tr, report, summary: scoreSummary(true), charts: insights.printCharts(),
      records: rowTable(report.rows), method: el("method").textContent,
    });
    triggerBlobDownload(new Blob([html], { type: "text/html;charset=utf-8" }), "holdout-report.html");
  });
  el("json").addEventListener("click", () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2) + "\n"], { type: "application/json" });
    triggerBlobDownload(blob, "holdout-validation.json");
  });
  el("use").addEventListener("click", () => usePrediction());
  el("latest").addEventListener("click", () => usePrediction());
  el("latest-b").addEventListener("click", () => usePrediction("reference"));
  el("training-copy").addEventListener("click", () => {
    const smiles = getTraining?.()?.smiles;
    if (!smiles?.length || demo) return;
    sources.training = {
      name: tr("trainingCopy", { n: smiles.length }),
      textCSV: buildCsvContent(["smiles"], smiles.map(smi => [smi])),
      snapshot: true,
    };
    el("training").value = "";
    invalidate();
  });
  panel.addEventListener("toggle", syncTraining);
  el("settings").addEventListener("input", invalidate);
  el("settings").addEventListener("submit", e => { e.preventDefault(); run(); });
  el("query").addEventListener("input", () => refreshRows());
  for (const id of ["filter", "sort"]) el(id).addEventListener("change", () => refreshRows());
  el("slice").addEventListener("click", () => {
    slice = null;
    refreshRows();
    el("query").focus();
  });
  el("filter-clear").addEventListener("click", () => {
    slice = null;
    el("filter").value = "all";
    el("query").value = "";
    refreshRows();
    el("query").focus();
  });
  el("summary").addEventListener("click", event => {
    const filter = event.target.closest("[data-loss]")?.dataset.loss;
    if (!filter) return;
    slice = null;
    el("query").value = "";
    el("filter").value = filter;
    refreshRows();
    el("filter").focus();
    el("preview").scrollIntoView({ block: "nearest" });
  });
  el("studio").addEventListener("click", () => {
    const molecules = pager.getSlice().slice.map(({ name, smiles }) => ({ name, smiles }));
    if (molecules.length) handoffToPanel("studio", { molecules, returnTarget: "pred" });
  });
  el("reset").addEventListener("click", reset);
  window.addEventListener("zao-lang-change", () => { showInputs(); render(); });
  showInputs();
  return {
    syncTraining,
    setPrediction(result) {
      latest = result?.rows?.length && result.task_type ? result : null;
      for (const id of ["use", "latest"]) el(id).classList.toggle("hidden", !latest);
      showInputs();
    },
  };
};
