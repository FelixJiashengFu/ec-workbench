// Shared import conventions. Keep original record positions even after exclusions.
(() => {
  "use strict";
  const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
  const nameHeader = /^(?:(?:compound|mol(?:ecule)?|sample)[ _-]?)?(?:name|id)$|^(?:compound|cid|名称|分子名称|编号)$/i;
  const missing = /^(?:nan|na|none|null)?$/i;

  function columns(data) {
    const smiles = data.smiles_col || data.columns[0];
    const name = data.name_col ?? data.columns.find(c => c !== smiles && nameHeader.test(c)) ?? "";
    // Older snapshots and servers did not include a suggested_target.
    const target = Object.hasOwn(data, "suggested_target") ? data.suggested_target :
      (data.target_candidates || data.columns).find(c => c !== name && c !== smiles && !nameHeader.test(c));
    return { smiles, name, target: target || "" };
  }

  function train(data, sCol, tCol, task, nCol) {
    const dataset = { smiles: [], names: [], y: [] };
    const rejected = [];
    const invalid = !sCol || !tCol || sCol === tCol;
    if (!invalid) data.rows.forEach((row, index) => {
      const smi = String(row[sCol] ?? "").trim();
      const raw = String(row[tCol] ?? "").trim();
      const name = String(row[nCol] ?? "").trim() || `Row_${index + 1}`;
      let reason;
      if (!smi) reason = "missingStructure";
      else if (/[\r\n]/.test(smi)) reason = "multiline";
      else if (missing.test(raw)) reason = "missingLabel";
      else if (task === "regression" && (!decimal.test(raw) || !Number.isFinite(Number(raw)))) reason = "notNumeric";
      if (reason) {
        rejected.push({ index, reason });
      } else {
        dataset.smiles.push(smi);
        dataset.names.push(name);
        dataset.y.push(task === "regression" ? Number(raw) : raw);
      }
    });
    return { dataset, skipped: rejected.length, rejected, invalid };
  }

  function createReview({ $, t, escapeHtml, exportRowsToCsv, getTable }) {
    const tr = (key, args) => t(`import.${key}`, args);
    const status = $("train-mapping-status");
    const details = $("train-import-details");
    const only = $("train-skips-only");
    const download = $("train-skips-export");
    const preview = $("train-import-preview");
    const smi = $("train-smiles-col");
    const name = $("train-name-col");
    const label = $("train-target-col");
    const getMapping = () => train(getTable(), smi.value, label.value, $("tr-task-type").value, name.value);

    function configure(data, saved) {
      const defaults = columns(data);
      // Older snapshots can contain column metadata and a prepared dataset
      // without the original rows. Preserve that dataset until a fresh import.
      for (const input of [smi, name, label]) input.disabled = !Array.isArray(data.rows);
      const options = () => data.columns.map(c => new Option(c, c));
      smi.replaceChildren(...options());
      name.replaceChildren(new Option(tr("rowName"), ""), ...options());
      label.replaceChildren(new Option(tr("chooseTarget"), ""), ...options());
      smi.value = data.columns.includes(saved?.smilesCol) ? saved.smilesCol : defaults.smiles;
      name.value = saved?.nameCol ?? defaults.name;
      label.value = saved?.targetCol === "" || data.columns.includes(saved?.targetCol) ? saved.targetCol : defaults.target;
      details.open = only.checked = false;
    }

    function render(mapping) {
      const data = getTable();
      preview.replaceChildren();
      status.textContent = "";
      if (!data) return;
      name.options[0].textContent = tr("rowName");
      label.options[0].textContent = tr("chooseTarget");
      if (!Array.isArray(data.rows)) {
        status.textContent = tr("mappingOnly");
        status.classList.add("status-warn");
        details.hidden = true;
        label.removeAttribute("aria-invalid");
        return;
      }
      const result = mapping || getMapping();
      const { invalid, skipped, rejected } = result;
      label.setAttribute("aria-invalid", String(invalid));
      const source = data.source;
      const summary = [source?.encoding, source?.format?.toUpperCase(), tr("total", { n: data.rows.length })];
      if (source?.smiles_header === false && smi.value === data.columns[0]) summary.push(tr("checkStructure"));
      if (invalid) summary.push(tr("chooseDistinct"));
      else if (skipped) summary.push(tr("skipped", { n: skipped }));
      status.textContent = summary.filter(Boolean).join(" · ");
      status.classList.toggle("status-warn", invalid || skipped > 0);
      details.hidden = invalid;
      only.disabled = download.disabled = !skipped;
      if (!skipped) only.checked = false;
      if (!details.open || invalid) return;
      const limit = 10;
      const reasons = new Map(rejected.slice(0, limit).map(r => [r.index, r.reason]));
      const indices = only.checked ? [...reasons.keys()] : data.rows.slice(0, limit).map((_, i) => i);
      const cells = (values, tag) => values.map(value =>
        `<${tag}${tag === "th" ? ' scope="col"' : ""}>${escapeHtml(String(value))}</${tag}>`).join("");
      const body = indices.map(i => {
        const row = data.rows[i];
        const values = [i + 1, row[name.value] || `Row_${i + 1}`, row[smi.value] || "—",
          row[label.value] || "—", tr(reasons.get(i) || "included")];
        return `<tr>${cells(values, "td")}</tr>`;
      }).join("");
      const headers = ["#", t("common.col_name"), "SMILES", label.value, tr("mapping")];
      const hint = tr("preview", { n: indices.length, total: only.checked ? skipped : data.rows.length });
      preview.innerHTML = `<p class="muted-text">${escapeHtml(hint)}</p>
        <div class="table-wrap" tabindex="0"><table class="data-table">
        <caption class="sr-only">${escapeHtml(tr("review"))}</caption>
        <thead><tr>${cells(headers, "th")}</tr></thead><tbody>${body}</tbody></table></div>`;
    }

    download.addEventListener("click", () => {
      const data = getTable();
      if (!Array.isArray(data?.rows)) return;
      const { rejected } = getMapping();
      if (!rejected.length) return;
      const extra = key => {
        while (data.columns.includes(key)) key = "_" + key;
        return key;
      };
      exportRowsToCsv({
        filename: "training-skipped.csv",
        headers: [extra("source_row"), extra("reason"), ...data.columns],
        rows: rejected.map(({ index, reason }) => [index + 1, reason, ...data.columns.map(c => data.rows[index][c])]),
      });
    });
    details.addEventListener("toggle", () => render());
    only.addEventListener("change", () => render());
    return { configure, render };
  }

  window.ZaoTables = { columns, train, createReview };
})();
