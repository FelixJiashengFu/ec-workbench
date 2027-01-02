(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const english = document.documentElement.lang === "en";
  const t = (zh, en) => english ? en : zh;
  const num = (n, digits = 2) => Number.isFinite(n) ? n.toFixed(digits) : "—";
  const embedded = parent !== window;
  const state = {
    items: [], rows: [], visible: [], picked: new Set(), active: 0, ref: null, smarts: "", scaffold: "",
    lipinskiFilter: null, painsFilter: null, scaffoldExpanded: false,
    wavelensReady: false, hasQmOnly: false,
    colorBy: "state", showGuides: false, brushFilter: null,
    library: "", libraryLimit: 30, demo: false, subset: null, sort: "index", direction: 1, busy: false,
    dirty: false, originTarget: null,
  };
  const RANGE_FIELDS = ["mw", "logp", "tpsa", "similarity", "qed", "qm_gap"];
  const RANGE_LABELS = {
    mw: "MW",
    logp: "cLogP",
    tpsa: "TPSA",
    similarity: "Tanimoto",
    qed: "QED",
    qm_gap: "Δε (eV)",
  };
  function readRanges() {
    const out = {};
    for (const field of RANGE_FIELDS) {
      out[field] = {
        min: $("range-" + field + "-min")?.value ?? "",
        max: $("range-" + field + "-max")?.value ?? "",
      };
    }
    return out;
  }
  function applyRanges(ranges = {}) {
    for (const field of RANGE_FIELDS) {
      const pair = ranges?.[field] || {};
      const minEl = $("range-" + field + "-min");
      const maxEl = $("range-" + field + "-max");
      if (minEl) minEl.value = pair.min ?? "";
      if (maxEl) maxEl.value = pair.max ?? "";
    }
  }
  function parseBound(el) {
    if (!el) return null;
    const raw = String(el.value ?? "").trim();
    if (!raw) return null;
    const val = Number(raw);
    return Number.isFinite(val) ? val : null;
  }
  function effectiveQedMin() {
    const rangeVal = parseBound($("range-qed-min"));
    if (rangeVal != null) return rangeVal;
    const qedVal = parseBound($("qed"));
    return qedVal != null && qedVal > 0 ? qedVal : null;
  }
  function syncQedInputs(source) {
    const qedEl = $("qed");
    const rangeMinEl = $("range-qed-min");
    if (!qedEl || !rangeMinEl) return;
    if (source === "qed") {
      const raw = String(qedEl.value ?? "").trim();
      const val = parseBound(qedEl);
      rangeMinEl.value = (val != null && val > 0) ? raw : "";
    } else if (source === "range") {
      const raw = String(rangeMinEl.value ?? "").trim();
      const val = parseBound(rangeMinEl);
      qedEl.value = (raw && val != null && val > 0) ? raw : "0";
    }
  }
  function setQedMin(value) {
    const qedEl = $("qed");
    const rangeMinEl = $("range-qed-min");
    const raw = value == null ? "" : String(value).trim();
    const numVal = raw ? Number(raw) : 0;
    const active = Number.isFinite(numVal) && numVal > 0;
    if (qedEl) qedEl.value = active ? raw : "0";
    if (rangeMinEl) rangeMinEl.value = active ? raw : "";
  }
  function validateRanges() {
    const invalidFields = [];
    for (const field of RANGE_FIELDS) {
      const minEl = $("range-" + field + "-min");
      const maxEl = $("range-" + field + "-max");
      const qedEl = field === "qed" ? $("qed") : null;
      const group = minEl?.closest(".range-group");
      const lo = field === "qed" ? effectiveQedMin() : parseBound(minEl);
      const hi = parseBound(maxEl);
      const invalid = lo != null && hi != null && lo > hi;
      if (invalid) {
        invalidFields.push({ field, label: RANGE_LABELS[field] || field, lo, hi });
        for (const el of [minEl, maxEl, qedEl]) {
          el?.setAttribute("aria-invalid", "true");
          el?.setAttribute("aria-describedby", "range-warning");
        }
      } else {
        for (const el of [minEl, maxEl, qedEl]) {
          el?.removeAttribute("aria-invalid");
          el?.removeAttribute("aria-describedby");
        }
      }
      group?.classList.toggle("is-invalid", invalid);
    }
    const warningEl = $("range-warning");
    if (warningEl) {
      if (invalidFields.length) {
        const labels = invalidFields.map(item => item.label).join("、");
        const labelsEn = invalidFields.map(item => item.label).join(", ");
        const message = t(
          `范围边界无效：${labels} 的最小值大于最大值，已暂缓应用该项范围筛选，请调整下限或上限。`,
          `Invalid range: ${labelsEn} min exceeds max — adjust bounds to apply.`
        );
        warningEl.hidden = false;
        if (warningEl.textContent !== message) {
          warningEl.textContent = "";
          warningEl.textContent = message;
        }
      } else {
        warningEl.textContent = "";
        warningEl.hidden = true;
      }
    }
    $("toggle-ranges")?.classList.toggle("is-invalid", invalidFields.length > 0);
    return invalidFields;
  }
  function countActiveRanges() {
    let count = 0;
    for (const field of RANGE_FIELDS) {
      const lo = field === "qed" ? effectiveQedMin() : parseBound($("range-" + field + "-min"));
      const hi = parseBound($("range-" + field + "-max"));
      if (lo != null || hi != null) {
        count += 1;
      }
    }
    return count;
  }
  function syncRangeToggle() {
    const btn = $("toggle-ranges");
    if (!btn) return;
    const activeCount = countActiveRanges();
    const hasInvalid = btn.classList.contains("is-invalid");
    btn.classList.toggle("is-active", activeCount > 0);
    btn.removeAttribute("aria-pressed");
    if (hasInvalid) {
      btn.setAttribute("aria-describedby", "range-warning");
    } else {
      btn.removeAttribute("aria-describedby");
    }
    const baseLabel = activeCount > 0
      ? t(`范围筛选 (${activeCount})`, `Ranges (${activeCount})`)
      : t("范围筛选", "Ranges");
    btn.textContent = hasInvalid
      ? `${baseLabel} · ${t("无效", "Invalid")}`
      : baseLabel;
  }
  const UNDO_LIMIT = 20;
  const undoStack = [];
  const redoStack = [];
  function sanitizeName(value) {
    return String(value || "").replace(/[\r\n\t]/g, " ").trim().slice(0, 128);
  }
  function setDirty(flag) {
    const next = Boolean(flag);
    state.dirty = next;
    if (embedded) parent.postMessage({ kind: "studio-dirty", dirty: next }, location.origin);
  }
  function captureSnapshot() {
    return {
      items: state.items.map(item => ({ ...item })),
      rows: state.rows.map(row => ({
        ...row,
        bits: Array.isArray(row.bits) ? row.bits.slice() : row.bits,
        alerts: Array.isArray(row.alerts) ? row.alerts.slice() : [],
        matched_atoms: Array.isArray(row.matched_atoms) ? row.matched_atoms.slice() : [],
      })),
      picked: new Set(state.picked),
      active: state.active,
      ref: state.ref,
      smarts: state.smarts,
      scaffold: state.scaffold,
      lipinskiFilter: state.lipinskiFilter,
      painsFilter: state.painsFilter,
      scaffoldExpanded: state.scaffoldExpanded,
      wavelensReady: state.wavelensReady,
      hasQmOnly: state.hasQmOnly,
      colorBy: state.colorBy,
      showGuides: state.showGuides,
      brushFilter: state.brushFilter ? new Set(state.brushFilter) : null,
      sort: state.sort,
      direction: state.direction,
      axisX: $("axis-x")?.value || "mw",
      axisY: $("axis-y")?.value || "logp",
      filters: {
        find: $("find")?.value || "",
        qed: $("qed")?.value ?? "0",
        unique: Boolean($("unique")?.checked),
        passes: Boolean($("passes")?.checked),
        clean: Boolean($("clean")?.checked),
        matches: Boolean($("matches")?.checked),
        ranges: readRanges(),
      },
      library: state.library,
      libraryLimit: state.libraryLimit,
      demo: state.demo,
      subset: state.subset ? { ...state.subset } : null,
      dirty: state.dirty,
    };
  }
  function updateHistoryButtons() {
    const undoBtn = $("undo");
    const redoBtn = $("redo");
    if (undoBtn) {
      setDisabled(undoBtn, state.busy || !undoStack.length, {
        fallbacks: [redoBtn, $("draw"), $("input"), $("btn-theme-toggle"), $("close")].filter(Boolean),
        container: undoBtn.closest("header") || undoBtn.closest(".tools"),
      });
    }
    if (redoBtn) {
      setDisabled(redoBtn, state.busy || !redoStack.length, {
        fallbacks: [undoBtn, $("draw"), $("input"), $("btn-theme-toggle"), $("close")].filter(Boolean),
        container: redoBtn.closest("header") || redoBtn.closest(".tools"),
      });
    }
  }
  function pushUndo() {
    undoStack.push(captureSnapshot());
    if (undoStack.length > UNDO_LIMIT) undoStack.shift();
    redoStack.length = 0;
    updateHistoryButtons();
  }
  function clearUndo() {
    undoStack.length = 0;
    redoStack.length = 0;
    updateHistoryButtons();
  }
  function canPatchOriginSlice(targetValue = $("target")?.value) {
    return Boolean(embedded && state.subset?.mode === "slice" && state.originTarget && targetValue === state.originTarget);
  }
  function syncSendMode({ resetMode = false } = {}) {
    const modeEl = $("send-mode");
    const targetEl = $("target");
    const sendEl = $("send");
    if (!modeEl || !targetEl || !sendEl) return;
    const canPatchSlice = canPatchOriginSlice(targetEl.value);
    const patchOpt = modeEl.querySelector('option[value="patch-slice"]');
    if (patchOpt) {
      patchOpt.hidden = !canPatchSlice;
      patchOpt.disabled = !canPatchSlice;
    }
    if (resetMode || (modeEl.value === "patch-slice" && !canPatchSlice)) {
      if (canPatchSlice) {
        modeEl.value = "patch-slice";
      } else if (state.subset) {
        modeEl.value = "append";
      } else {
        modeEl.value = (state.originTarget && targetEl.value === state.originTarget) ? "replace" : "append";
      }
    }
    if (modeEl.value === "patch-slice") {
      sendEl.textContent = t("更新当前分批", "Update slice");
    } else if (modeEl.value === "replace") {
      sendEl.textContent = t("替换面板分子", "Replace panel");
    } else {
      sendEl.textContent = t("追加已选分子", "Append selected");
    }
    updateSelection(false);
  }
  function syncBusyControls() {
    const busy = state.busy;
    for (const id of ["draw", "input", "catalog", "library", "demo"]) {
      const el = $(id);
      if (el) {
        setDisabled(el, busy, {
          fallbacks: [$("btn-theme-toggle"), $("close")].filter(Boolean),
          container: el.closest("header"),
        });
      }
    }
    const clearQm = $("clear-qm");
    if (clearQm) {
      setDisabled(clearQm, busy, {
        fallbacks: [$("axis-y"), $("axis-x")].filter(Boolean),
        container: clearQm.closest(".axes"),
      });
    }
    if (typeof syncLoadInputDisabled === "function") {
      syncLoadInputDisabled();
    } else {
      const loadInput = $("load-input");
      if (loadInput) {
        setDisabled(loadInput, busy, {
          fallbacks: [$("lines"), $("file"), $("dismiss")].filter(Boolean),
          container: $("source-input"),
        });
      }
    }
    const searchSubmit = $("search")?.querySelector('button[type="submit"]');
    if (searchSubmit) {
      setDisabled(searchSubmit, busy, {
        fallbacks: [$("smarts"), $("find")].filter(Boolean),
        container: $("search"),
      });
    }
    const lookupSubmit = $("lookup-form")?.querySelector("button");
    if (lookupSubmit) {
      setDisabled(lookupSubmit, busy, {
        fallbacks: [$("keyword"), $("provider"), $("dismiss")].filter(Boolean),
        container: $("lookup-form"),
      });
    }
    for (const btn of document.querySelectorAll("#hits .hit:not(.added) > button")) {
      setDisabled(btn, busy, {
        fallbacks: [$("keyword"), $("dismiss")].filter(Boolean),
        container: $("source-catalog"),
      });
    }
    for (const btn of document.querySelectorAll("#inspect-variants button:not([data-inspect-action='copy'])")) {
      if (btn.dataset.inspectAction === "add" && btn.closest("li.added")) continue;
      setDisabled(btn, busy, {
        fallbacks: [$("inspect-close")].filter(Boolean),
        container: inspector,
      });
    }
    if ($("catalog-preview-all")) {
      setDisabled($("catalog-preview-all"), busy || !catalogHits.length, {
        fallbacks: [$("keyword"), $("dismiss")].filter(Boolean),
        container: $("source-catalog"),
      });
    }
    if (typeof updateCatalogToolbar === "function") updateCatalogToolbar();
    if ($("clear-file")) {
      setDisabled($("clear-file"), busy, {
        fallbacks: [$("file"), $("lines"), $("dismiss")].filter(Boolean),
        container: $("source-input"),
      });
    }
    for (const id of ["conflict-clear-lines", "conflict-clear-file", "csv-smiles-col", "csv-name-col", "import-dedupe", "import-truncate"]) {
      const el = $(id);
      if (el) {
        setDisabled(el, busy, {
          fallbacks: [$("lines"), $("file"), $("dismiss")].filter(Boolean),
          container: $("source-input"),
        });
      }
    }
    if (busy) {
      cancelPrefetch();
      abortHoverDraw();
    }
    updateLibraryCompareButton();
    updateHistoryButtons();
    syncDetailControls();
    updateSelection(false);
    renderContext();
  }
  const axes = {mw:"MW",logp:"cLogP",qed:"QED",mpo_score:t("综合分","MPO"),tpsa:"TPSA",fsp3:"Fsp³",rotors:t("可旋转键","Rotors"),
    heavy_atoms:t("重原子","Heavy atoms"),similarity:"Tanimoto",cosine:"ZAO cos"};
  const quantumAxes = {qm_gap:"Δε / eV",qm_homo:"HOMO / eV",qm_lumo:"LUMO / eV"};
  const quantumFields = [...Object.keys(quantumAxes), "qm_source"];
  const WAVELENS_ELEMENTS = new Set(["H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar"]);
  const WAVELENS_MAX_ATOMS = 48;
  function parseFormula(formula) {
    if (typeof formula !== "string" || !formula.trim()) return null;
    const cleaned = formula.trim().replace(/(?:\d+[+-]|[+-]\d*)$/, "");
    if (!cleaned || !/^(?:[A-Z][a-z]?\d*)+$/.test(cleaned)) return null;
    const elements = [];
    let totalAtoms = 0;
    for (const [, el, countStr] of cleaned.matchAll(/([A-Z][a-z]?)(\d*)/g)) {
      elements.push(el);
      totalAtoms += countStr ? Number(countStr) : 1;
    }
    return { elements, totalAtoms };
  }
  function wavelensIssues(r) {
    if (!r?.valid) return ["invalid"];
    const issues = [];
    if (typeof r.canonical === "string" && r.canonical.includes(".")) issues.push("disconnected");
    if (r.unspecified_stereo > 0) issues.push("unspecified_stereo");
    if (Number.isFinite(r.charge) && r.charge !== 0) issues.push("non_neutral");
    const parsed = parseFormula(r.formula);
    if (parsed) {
      if (parsed.elements.some(el => !WAVELENS_ELEMENTS.has(el))) issues.push("unsupported_element");
      if (parsed.totalAtoms > WAVELENS_MAX_ATOMS) issues.push("atom_limit");
    }
    return issues;
  }
  const WAVELENS_ISSUE_ORDER = ["disconnected", "non_neutral", "unspecified_stereo", "unsupported_element", "atom_limit"];
  const WAVELENS_ISSUE_META = {
    disconnected: {
      label: () => t("含反离子/多组分", "Disconnected salt"),
      batch: count => t(`${count} 含反离子`, `${count} ${count === 1 ? "salt" : "salts"}`),
    },
    non_neutral: {
      label: () => t("非电中性", "Non-neutral charge"),
      batch: count => t(`${count} 非电中性`, `${count} non-neutral`),
    },
    unspecified_stereo: {
      label: () => t("手性未指定", "Unspecified stereocenter"),
      batch: count => t(`${count} 手性未指定`, `${count} unspecified stereo`),
    },
    unsupported_element: {
      label: () => t("含 H–Ar 外元素", "Element outside H-Ar"),
      batch: count => t(`${count} 含 H–Ar 外元素`, `${count} outside H-Ar`),
    },
    atom_limit: {
      label: () => t("超过 48 原子", "Over 48 atoms"),
      batch: count => t(`${count} 超过 48 原子`, `${count} over 48 atoms`),
    },
  };
  function wavelensIssueLabel(code) {
    return WAVELENS_ISSUE_META[code]?.label() || code;
  }
  function formatWavelensIssues(issues) {
    return issues.filter(code => code !== "invalid").map(wavelensIssueLabel).join(t("、", ", "));
  }
  function summarizeWavelensIssues(rows) {
    const counts = new Map();
    for (const r of rows) {
      for (const code of wavelensIssues(r)) {
        if (!Object.hasOwn(WAVELENS_ISSUE_META, code)) continue;
        counts.set(code, (counts.get(code) || 0) + 1);
      }
    }
    const parts = [];
    for (const code of WAVELENS_ISSUE_ORDER) {
      const count = counts.get(code) || 0;
      if (count > 0) parts.push(WAVELENS_ISSUE_META[code].batch(count));
    }
    return parts.join(t("、", ", "));
  }
  function compositeScoreBreakdown(r) {
    if (!r?.valid) return null;
    const qedRaw = Number.isFinite(r.qed) ? Math.max(0, Math.min(1, r.qed)) : 0;
    const qed = Math.round(qedRaw * 40);
    const violations = Number.isFinite(r.lipinski_violations) ? r.lipinski_violations : 0;
    const lipinski = violations === 0 ? 20 : violations === 1 ? 10 : 0;
    const alerts = Array.isArray(r.alerts) && r.alerts.length > 0 ? 0 : 20;
    const wavelens = wavelensIssues(r).length === 0 ? 20 : 0;
    return { total: qed + lipinski + alerts + wavelens, qed, lipinski, alerts, wavelens };
  }
  function compositeScore(r) {
    const b = compositeScoreBreakdown(r);
    return b ? b.total : null;
  }
  function formatCompositeBreakdown(r) {
    const b = compositeScoreBreakdown(r);
    if (!b) return "";
    return t(
      `综合分 ${b.total}/100（QED ${b.qed}/40 · 五规则 ${b.lipinski}/20 · 无警示 ${b.alerts}/20 · WaveLens ${b.wavelens}/20）`,
      `MPO ${b.total}/100 (QED ${b.qed}/40 · Ro5 ${b.lipinski}/20 · No alerts ${b.alerts}/20 · WaveLens ${b.wavelens}/20)`
    );
  }
  let mpoBreakdownPopover = null;
  let mpoBreakdownTrigger = null;
  function ensureMpoBreakdownPopover() {
    if (mpoBreakdownPopover && mpoBreakdownPopover.isConnected) return mpoBreakdownPopover;
    const el = node("div", "", "mpo-breakdown-popover");
    el.id = "mpo-breakdown-popover";
    el.setAttribute("role", "region");
    el.setAttribute("aria-label", t("综合分明细", "MPO score breakdown"));
    el.hidden = true;
    document.body.append(el);
    mpoBreakdownPopover = el;
    return el;
  }
  function closeMpoBreakdownPopover() {
    if (mpoBreakdownTrigger) {
      mpoBreakdownTrigger.setAttribute("aria-expanded", "false");
      mpoBreakdownTrigger.removeAttribute("aria-describedby");
      mpoBreakdownTrigger = null;
    }
    if (mpoBreakdownPopover) {
      mpoBreakdownPopover.hidden = true;
      mpoBreakdownPopover.textContent = "";
    }
  }
  function positionMpoBreakdownPopover(trigger, popover) {
    const margin = 8;
    const gap = 6;
    const rect = trigger.getBoundingClientRect();
    popover.style.left = "0px";
    popover.style.top = "0px";
    const popRect = popover.getBoundingClientRect();
    const vw = window.innerWidth || document.documentElement.clientWidth || 800;
    const vh = window.innerHeight || document.documentElement.clientHeight || 600;
    let left = rect.right - popRect.width;
    if (left < margin) left = rect.left;
    left = Math.max(margin, Math.min(left, vw - popRect.width - margin));
    let top = rect.bottom + gap;
    if (top + popRect.height + margin > vh) {
      const above = rect.top - popRect.height - gap;
      top = above >= margin ? above : Math.max(margin, vh - popRect.height - margin);
    }
    popover.style.left = Math.round(left) + "px";
    popover.style.top = Math.round(top) + "px";
  }
  function toggleMpoBreakdownPopover(trigger, text) {
    if (!trigger || !text) return;
    if (mpoBreakdownTrigger === trigger && mpoBreakdownPopover && !mpoBreakdownPopover.hidden) {
      closeMpoBreakdownPopover();
      return;
    }
    closeMpoBreakdownPopover();
    const popover = ensureMpoBreakdownPopover();
    popover.textContent = text;
    popover.hidden = false;
    mpoBreakdownTrigger = trigger;
    trigger.setAttribute("aria-expanded", "true");
    trigger.setAttribute("aria-describedby", popover.id);
    positionMpoBreakdownPopover(trigger, popover);
  }
  function createMpoScoreButton(r, labelText) {
    const breakdown = formatCompositeBreakdown(r);
    if (!r?.valid || !Number.isFinite(r.mpo_score) || !breakdown) return null;
    const btn = node("button", labelText, "mpo-score-btn");
    btn.type = "button";
    btn.setAttribute("aria-expanded", "false");
    btn.setAttribute("aria-controls", "mpo-breakdown-popover");
    const namePart = r.name ? ` · ${r.name}` : "";
    btn.setAttribute(
      "aria-label",
      t(
        `综合分 ${r.mpo_score}/100${namePart}，查看分项明细`,
        `MPO ${r.mpo_score}/100${namePart}, toggle score breakdown`
      )
    );
    btn.addEventListener("click", e => {
      e.stopPropagation();
      toggleMpoBreakdownPopover(btn, breakdown);
    });
    return btn;
  }
  document.addEventListener("keydown", e => {
    if (e.key !== "Escape") return;
    if (!mpoBreakdownPopover || mpoBreakdownPopover.hidden) return;
    e.preventDefault();
    closeMpoBreakdownPopover();
  });
  document.addEventListener("click", e => {
    if (!mpoBreakdownPopover || mpoBreakdownPopover.hidden) return;
    if (mpoBreakdownPopover.contains(e.target) || mpoBreakdownTrigger?.contains(e.target)) return;
    closeMpoBreakdownPopover();
  });
  document.querySelector(".grid-scroll")?.addEventListener("scroll", () => {
    if (mpoBreakdownTrigger) closeMpoBreakdownPopover();
  }, { passive: true });
  window.addEventListener("scroll", () => {
    if (mpoBreakdownTrigger) closeMpoBreakdownPopover();
  }, { passive: true });
  window.addEventListener("resize", () => {
    if (mpoBreakdownTrigger) closeMpoBreakdownPopover();
  }, { passive: true });
  function refreshCompositeScores(rows) {
    for (const r of rows) {
      r.mpo_score = r?.valid ? compositeScore(r) : null;
    }
  }
  function selectDiverseTop(candidates, limit = 12) {
    const valid = candidates.filter(r => r?.valid);
    if (!valid.length || limit <= 0) return [];
    refreshCompositeScores(valid);
    const ranked = valid.slice().sort((a, b) => {
      const scoreDiff = (b.mpo_score ?? -1) - (a.mpo_score ?? -1);
      if (scoreDiff) return scoreDiff;
      const qedDiff = (Number.isFinite(b.qed) ? b.qed : -1) - (Number.isFinite(a.qed) ? a.qed : -1);
      if (qedDiff) return qedDiff;
      return a.index - b.index;
    });
    const k = Math.min(limit, ranked.length);
    if (wasm && ranked.every(r => Array.isArray(r.bits))) {
      setPool(ranked);
      const n = wasm.pick(0, k);
      if (n > 0) return Array.from({ length: n }, (_, i) => ranked[wasm.selected(i)]);
    }
    return ranked.slice(0, k);
  }
  function syncQuantumAxes() {
    const available = state.rows.some(row=>Number.isFinite(row.qm_gap));
    $("studio").classList.toggle("has-qm", available);
    if (!available) {
      if (Object.hasOwn(quantumAxes, state.sort)) {
        state.sort = "index";
        state.direction = 1;
      }
      state.hasQmOnly = false;
      if (state.colorBy === "qm_gap") state.colorBy = "state";
      const qmMin = $("range-qm_gap-min");
      const qmMax = $("range-qm_gap-max");
      if (qmMin) qmMin.value = "";
      if (qmMax) qmMax.value = "";
    }
    for (const [key,label] of Object.entries(quantumAxes)) {
      if (available) axes[key]=label;
      else delete axes[key];
    }
    for(const id of ["axis-x","axis-y"]) {
      const el=$(id);
      for(const key of Object.keys(quantumAxes)) {
        const opt=el.querySelector('option[value="'+key+'"]');
        if(available && !opt) el.add(new Option(axes[key],key));
        if(!available && opt) {
          if (el.value===key) el.value=id==="axis-x"?"mw":"logp";
          opt.remove();
        }
      }
    }
    syncColorByOptions();
    const clearBtn = $("clear-qm");
    if (clearBtn) {
      setHidden(clearBtn, !available, {
        useAttribute: true,
        fallbacks: [$("axis-y"), $("axis-x")].filter(Boolean),
        container: clearBtn.closest(".axes"),
      });
    }
    const noticeEl = $("qm-notice");
    if (noticeEl) {
      const sources = [...new Set(
        state.rows.filter(r => Number.isFinite(r.qm_gap) && r.qm_source).map(r => r.qm_source)
      )];
      if (sources.length > 1) {
        noticeEl.hidden = false;
        noticeEl.textContent = t(
          `注意：当前列表包含 ${sources.length} 种不同的量化来源（${sources.join("；")}），不同方法或构象的轨道能级不可直接横向比较。`,
          `Mixed QM sources (${sources.length}): ${sources.join("; ")}. Orbital energies from different methods or geometries are not directly comparable.`
        );
      } else {
        noticeEl.hidden = true;
        noticeEl.textContent = "";
      }
    }
  }
  const fp = fetch("/static/space.wasm").then(r => r.arrayBuffer()).then(b => WebAssembly.instantiate(b))
    .then(({instance}) => instance.exports).catch(() => null);
  let wasm;
  let sourceTask = null;
  let sourceOpener = null;
  let pendingSourceClose = false;
  let pendingSourceFocusOpener = null;
  let catalogAddedCount = 0;
  const CATALOG_CACHE_LIMIT = 50;
  const CATALOG_GATE_MS = 650;
  const CATALOG_BATCH_LIMIT = 10;
  const CATALOG_PREVIEW_CONCURRENCY = 2;
  const CHEM_IMPORT_EXTS = new Set(["sdf", "sd", "mol", "inchi", "selfies"]);
  const catalogCache = new Map();
  let lastCatalogLookupAt = 0;
  let catalogHits = [];
  let catalogBatchController = null;
  const catalogPreviewQueue = [];
  let catalogPreviewInFlight = 0;
  const catalogPreviewControllers = new Set();
  let catalogPreviewGen = 0;
  const importDraft = {
    file: null,
    ext: "",
    parsedCsv: null,
    parsedJson: null,
    parsedChem: null,
    parseController: null,
    parsePromise: null,
    parseSeq: 0,
    parsing: false,
    parseError: "",
    submitBlocked: true,
  };
  const LIBRARY_PAGE_SIZE = 50;
  const libraryPicker = {
    stem: "", q: "", offset: 0, limit: LIBRARY_PAGE_SIZE, total: 0, filtered_total: 0, has_more: false, selected: null,
  };
  let libraryPickerController = null;
  let libraryPickerSeq = 0;
  let libraryFilterTimer = null;
  const SVG_CACHE_LIMIT = 64;
  const DRAW_RETRY_DELAYS_MS = [150, 350, 700];
  const DRAW_PREFETCH_DELAY_MS = 250;
  const svgCache = new Map();
  let drawController = null;
  let drawKey = "";
  let drawSeq = 0;
  let hoverDrawController = null;
  let hoverDrawTimer = null;
  let hoverDrawSeq = 0;
  let hoverActiveIndex = null;
  let hoverHideTimer = null;
  let hoverCardHovered = false;
  let hoverEscapeController = null;
  let hoverDescribedMarker = null;
  let currentColorScale = null;
  let prefetchTimer = null;
  let prefetchController = null;
  function getCachedSvg(key) {
    if (!svgCache.has(key)) return null;
    const value = svgCache.get(key);
    svgCache.delete(key);
    svgCache.set(key, value);
    return value;
  }
  function setCachedSvg(key, value) {
    if (svgCache.has(key)) svgCache.delete(key);
    svgCache.set(key, value);
    while (svgCache.size > SVG_CACHE_LIMIT) {
      const oldest = svgCache.keys().next().value;
      svgCache.delete(oldest);
    }
  }
  let plotFocusIndex = null;
  const plotMarkers = new Map();
  let plotAxes = { x: null, y: null };
  let lastPlotWidth = 0;
  let lastPlotHeight = 0;
  let plotResizeFrame = 0;
  let filterRenderTimer = null;
  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  function action(text, run) {
    const button = node("button",text);
    button.type = "button";
    button.onclick = run;
    return button;
  }
  function guardStatusFocus(slot) {
    const activeEl = document.activeElement;
    if (!slot || !activeEl || activeEl === slot || !slot.contains(activeEl)) return false;
    const fallbacks = slot === $("source-status")
      ? [$("dismiss"), $("lines"), $("keyword"), $("library-filter")]
      : slot === $("inspect-status")
        ? [$("inspect-run"), $("ph-min"), $("inspect-close")]
        : [$("clear"), $("smarts"), $("find")];
    for (const candidate of fallbacks) {
      if (focusElement(candidate)) return true;
    }
    return false;
  }
  let sourceAnnounceFrame = null;
  let sourceAnnounceTimer = null;
  function scheduleAnnounceFrame(fn) {
    if (typeof requestAnimationFrame === "function") return requestAnimationFrame(fn);
    return setTimeout(fn, 0);
  }
  function cancelAnnounceFrame(id) {
    if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(id);
    else clearTimeout(id);
  }
  function cancelSourceAnnouncement() {
    if (sourceAnnounceTimer !== null) {
      clearTimeout(sourceAnnounceTimer);
      sourceAnnounceTimer = null;
    }
    if (sourceAnnounceFrame !== null) {
      cancelAnnounceFrame(sourceAnnounceFrame);
      sourceAnnounceFrame = null;
    }
    const announcer = $("source-announcer");
    if (announcer) announcer.textContent = "";
  }
  function formatSourceAnnouncement(kind, payload = {}) {
    if (kind === "catalog") {
      const count = Number(payload.count || 0);
      if (count > 0) {
        return t(
          `找到 ${count} 个匹配结构`,
          count === 1 ? "Found 1 matching structure" : `Found ${count} matching structures`
        );
      }
      return t("没有结构匹配。", "No structures found.");
    }
    if (kind === "library") {
      const count = Number(payload.count || 0);
      const offset = Number(payload.offset || 0);
      const total = Number(payload.total || 0);
      const filteredTotal = Number(payload.filtered_total ?? total);
      const q = String(payload.q || "");
      if (!count) {
        return total ? t(`0 / 共 ${total} 条`, `0 of ${total}`) : "";
      }
      const start = offset + 1;
      const end = offset + count;
      return filteredTotal !== total || q
        ? t(
            `显示 ${start}–${end} / ${filteredTotal}（共 ${total} 条）`,
            `Showing ${start}–${end} of ${filteredTotal} (${total} total)`
          )
        : t(`显示 ${start}–${end} / ${total}`, `Showing ${start}–${end} of ${total}`);
    }
    return "";
  }
  function announceSourceStatus(message = "", { debounceMs = 0 } = {}) {
    cancelSourceAnnouncement();
    const text = String(message || "").trim();
    const announcer = $("source-announcer");
    if (!text || !announcer || !$("source")?.open || pendingSourceClose) return;
    const commit = () => {
      if (!$("source")?.open || pendingSourceClose) {
        announcer.textContent = "";
        return;
      }
      announcer.textContent = "";
      sourceAnnounceFrame = scheduleAnnounceFrame(() => {
        sourceAnnounceFrame = null;
        if (!$("source")?.open || pendingSourceClose) {
          announcer.textContent = "";
          return;
        }
        announcer.textContent = text;
      });
    };
    if (debounceMs > 0) {
      sourceAnnounceTimer = setTimeout(() => {
        sourceAnnounceTimer = null;
        commit();
      }, debounceMs);
    } else {
      commit();
    }
  }
  function setSourceStatusVisual(text = "", error = false) {
    const slot = $("source-status");
    if (!slot) return;
    guardStatusFocus(slot);
    slot.removeAttribute("role");
    slot.setAttribute("aria-live", "off");
    slot.textContent = text;
    slot.classList.toggle("error", error === true || error === "error");
    slot.classList.toggle("warning", error === "warning");
  }
  function status(text = "", error = false) {
    const slot = ($("source").open && !pendingSourceClose) ? $("source-status") : $("status");
    guardStatusFocus(slot);
    if (slot === $("source-status")) {
      slot.setAttribute("role", "status");
      slot.removeAttribute("aria-live");
      if (text) cancelSourceAnnouncement();
    }
    slot.textContent = text;
    slot.classList.toggle("error", error === true || error === "error");
    slot.classList.toggle("warning", error === "warning");
  }
  function notifyFilteredOut(hiddenCount, totalCount = hiddenCount, edited = false) {
    if (!hiddenCount || ($("source").open && !pendingSourceClose)) return;
    const slot = $("status");
    guardStatusFocus(slot);
    slot.classList.remove("error");
    const msg = edited
      ? t("已保留当前筛选，编辑后的结构当前未命中筛选条件。", "Active filters kept; the edited structure is hidden by current filters.")
      : totalCount === 1
        ? t("已保留当前筛选，新加入的结构当前未命中筛选条件。", "Active filters kept; the added structure is hidden by current filters.")
        : t(`已保留当前筛选，新加入的 ${hiddenCount} 条结构当前未命中筛选条件。`, `Active filters kept; ${hiddenCount} added ${hiddenCount === 1 ? "row is" : "rows are"} hidden by current filters.`);
    const resetBtn = action(t("重置筛选", "Reset filters"), () => $("clear")?.click());
    resetBtn.className = "status-action";
    slot.replaceChildren(node("span", msg), resetBtn);
  }
  function renderContext() {
    const host = $("context");
    if (state.library) {
      host.textContent = "ZAO · " + state.library + " · " + t("仅对照以下近邻","Ranks within this set");
      return;
    }
    if (state.demo) {
      host.textContent = t("示例数据 · 导入或绘图后将替换示例","Demo · Import or draw to replace this example");
      return;
    }
    if (state.subset) {
      const { mode, offset = 0, limit = 200, total = 0 } = state.subset;
      const banner = node("span", null, "subset-banner");
      if (mode === "slice") {
        const count = state.items.length || Math.min(limit, Math.max(0, total - offset));
        const start = total ? offset + 1 : 0;
        const end = Math.min(total, offset + count);
        banner.append(
          node("span", t("分批切片", "Slice"), "subset-pill"),
          node("span", t(`第 ${start}–${end} / ${total} 条`, `Rows ${start}–${end} of ${total}`))
        );
        if (embedded && total > limit) {
          const prev = action(t("上一批", "Prev 200"), () => requestChunk(Math.max(0, offset - limit), limit));
          prev.id = "chunk-prev";
          prev.disabled = state.busy || offset <= 0;
          const next = action(t("下一批", "Next 200"), () => requestChunk(offset + limit, limit));
          next.id = "chunk-next";
          next.disabled = state.busy || offset + limit >= total;
          banner.append(prev, next);
        }
      } else if (mode === "sample") {
        const shown = state.items.length || limit;
        banner.append(
          node("span", t("均匀抽样", "Sample"), "subset-pill"),
          node("span", t(`已抽样 ${shown} / ${total} 条`, `Uniform sample · ${shown} of ${total} rows`))
        );
      } else {
        banner.append(
          node("span", t("空白画布", "Empty canvas"), "subset-pill"),
          node("span", t(`原面板共 ${total} 条`, `${total} rows in panel`))
        );
      }
      host.replaceChildren(banner);
      return;
    }
    host.textContent = t("本机分析 · 手性 Morgan 指纹 · 半径 2 / 2048 位","Local · Chiral Morgan · Radius 2 / 2048 bits");
  }
  let pendingChunkRequest = null;
  function currentSliceMolecules() {
    // A slice update replaces the entire original range. A selection, filter or
    // failed RDKit parse must never implicitly delete the remaining rows.
    if (state.items.some(({ smiles }) => !/^[^,\s\x00-\x1f]{1,2048}$/.test(smiles))) {
      status(t("请先修正无法回传的 SMILES。", "Correct the malformed SMILES before updating this slice."), true);
      return [];
    }
    return state.items.map(({ name, smiles }) => ({ name, smiles }));
  }
  function hasQuantumData() {
    return state.rows.some(r => Number.isFinite(r.qm_gap));
  }
  function closeChunkGuard() {
    pendingChunkRequest = null;
    const dialog = $("chunk-guard");
    if (dialog?.open) dialog.close();
  }
  function openChunkGuard({ offset, limit, hasDirty, hasPicked, hasQm }) {
    const dialog = $("chunk-guard");
    if (!dialog) {
      if (confirm(t("切换分批将清空当前编辑、勾选与量化列，是否继续？", "Switching slices will reset current edits, selections, and QM columns. Continue?"))) {
        parent.postMessage({ kind: "studio-chunk", offset, limit }, location.origin);
      }
      return;
    }
    pendingChunkRequest = { offset, limit };
    const items = [];
    if (hasDirty) items.push(t("未保存的分子编辑", "unsaved edits"));
    if (hasPicked) items.push(t(`${state.picked.size} 条已勾选行`, `${state.picked.size} selected ${state.picked.size === 1 ? "row" : "rows"}`));
    if (hasQm) items.push(t("WaveLens 量化列", "WaveLens QM columns"));
    const listText = items.join(t("、", ", "));
    const canSave = canPatchOriginSlice(state.originTarget) && state.items.length > 0;
    const saveBtn = $("chunk-guard-save");
    if (saveBtn) saveBtn.hidden = !canSave;
    const summaryEl = $("chunk-guard-summary");
    if (summaryEl) {
      summaryEl.textContent = canSave && hasDirty
        ? t(
            `当前分批包含${listText}。切换分批会重置工作室视图与量化列；你可以先将当前分批分子写回原面板再切换，或放弃改动继续。`,
            `This slice has ${listText}. Switching slices will reset the Studio view and any QM columns. Save current slice edits back to the panel first, or discard and continue?`
          )
        : t(
            `当前分批包含${listText}。切换分批会重置当前勾选与 WaveLens 量化列，是否继续？`,
            `This slice has ${listText}. Switching slices will clear current selections and any WaveLens QM columns. Continue?`
          );
    }
    dialog.showModal();
  }
  $("chunk-guard-save")?.addEventListener("click", () => {
    const req = pendingChunkRequest;
    closeChunkGuard();
    if (!req || !embedded || state.busy) return;
    const molecules = currentSliceMolecules();
    if (!molecules.length) return;
    setDirty(false);
    parent.postMessage({
      kind: "studio-chunk",
      offset: req.offset,
      limit: req.limit,
      patch: { molecules, subset: state.subset ? { ...state.subset } : null },
    }, location.origin);
  });
  $("chunk-guard-discard")?.addEventListener("click", () => {
    const req = pendingChunkRequest;
    closeChunkGuard();
    if (!req || !embedded || state.busy) return;
    parent.postMessage({ kind: "studio-chunk", offset: req.offset, limit: req.limit }, location.origin);
  });
  $("chunk-guard-cancel")?.addEventListener("click", closeChunkGuard);
  $("chunk-guard-close")?.addEventListener("click", closeChunkGuard);
  $("chunk-guard")?.addEventListener("close", () => { pendingChunkRequest = null; });
  function requestChunk(offset, limit = 200) {
    if (!embedded || state.busy) return;
    const hasDirty = Boolean(state.dirty);
    const hasPicked = state.picked.size > 0;
    const hasQm = hasQuantumData();
    if (!hasDirty && !hasPicked && !hasQm) {
      parent.postMessage({ kind: "studio-chunk", offset, limit }, location.origin);
      return;
    }
    openChunkGuard({ offset, limit, hasDirty, hasPicked, hasQm });
  }
  function focusElement(el) {
    if (!el) return false;
    if (window.ZaoFocus && typeof window.ZaoFocus.focusProgrammatic === "function") {
      if (window.ZaoFocus.isElementVisibleForFocus(el)) {
        return window.ZaoFocus.focusProgrammatic(el);
      }
      return false;
    }
    if (!el.disabled && !el.hidden) {
      el.focus();
      return document.activeElement === el;
    }
    return false;
  }
  function focusFirstFocusable(candidates, opts) {
    if (window.ZaoFocus && typeof window.ZaoFocus.focusFirstFocusable === "function") {
      return window.ZaoFocus.focusFirstFocusable(candidates, opts);
    }
    const list = Array.isArray(candidates) ? candidates : candidates ? [candidates] : [];
    for (const el of list) {
      if (focusElement(el)) return true;
    }
    return false;
  }
  function requestSourceClose() {
    if (!$("source").open) return;
    cancelSourceAnnouncement();
    if (state.busy) {
      pendingSourceClose = true;
      return;
    }
    const opener = sourceOpener;
    sourceOpener = null;
    $("source").close();
    focusElement(opener);
  }
  async function task(work, { restoreFocus = true } = {}) {
    if (state.busy) return;
    const activeBefore = document.activeElement;
    const triggerEl =
      activeBefore && activeBefore !== document.body && activeBefore !== document.documentElement
        ? activeBefore
        : null;
    const triggerStringAction =
      triggerEl?.closest?.("#strings [data-string-action]")?.dataset.stringAction || "";
    const triggerId = triggerEl?.id || "";
    const triggerContainer =
      triggerEl?.closest?.("form, header, dialog, .detail, .axes, footer, #studio") || $("studio");
    const focusIntent =
      triggerEl && window.ZaoFocus && typeof window.ZaoFocus.captureFocusIntent === "function"
        ? window.ZaoFocus.captureFocusIntent(triggerEl, triggerContainer)
        : null;
    state.busy = true;
    const controller = new AbortController();
    if ($("source").open) sourceTask = controller;
    $("studio").setAttribute("aria-busy","true");
    syncBusyControls();
    const activeAfterDisable = document.activeElement;
    const handoffEl =
      triggerEl &&
      activeAfterDisable &&
      activeAfterDisable !== triggerEl &&
      activeAfterDisable !== document.body &&
      activeAfterDisable !== document.documentElement
        ? activeAfterDisable
        : null;
    status(t("正在处理…","Working…"));
    try { await work(); }
    catch (e) { status(controller.signal.aborted ? "" : e.message || String(e), !controller.signal.aborted); }
    finally {
      sourceTask = null;
      state.busy = false;
      $("studio").setAttribute("aria-busy","false");
      syncBusyControls();
      if (pendingSourceClose) {
        pendingSourceClose = false;
        cancelSourceAnnouncement();
        const opener = sourceOpener;
        sourceOpener = null;
        if ($("source").open) $("source").close();
        focusElement(opener);
      } else if (pendingSourceFocusOpener) {
        const opener = pendingSourceFocusOpener;
        pendingSourceFocusOpener = null;
        focusElement(opener);
      } else if (restoreFocus && focusIntent && focusIntent.hadFocus) {
        const activeNow = document.activeElement;
        const activeIsBody = !activeNow || activeNow === document.body || activeNow === document.documentElement;
        const stillOnHandoff = Boolean(handoffEl && activeNow === handoffEl);
        if (activeIsBody || stillOnHandoff) {
          let preferredEl = triggerStringAction
            ? $("strings")?.querySelector(`[data-string-action="${CSS.escape(triggerStringAction)}"]`) || null
            : null;
          if (!preferredEl && (triggerId === "keep-largest-fragment" || triggerId === "standardize-wavelens" || triggerId === "neutralize-charge")) {
            preferredEl = $(triggerId) || $("standardize-wavelens") || $("neutralize-charge") || $("keep-largest-fragment") || $("quantum") || $("edit");
          } else if (!preferredEl && (triggerId === "keep-largest-fragment-batch" || triggerId === "standardize-wavelens-batch" || triggerId === "neutralize-charge-batch")) {
            preferredEl = $(triggerId)
              || $("standardize-wavelens-batch")
              || $("neutralize-charge-batch")
              || $("keep-largest-fragment-batch")
              || (!$("quantum-batch").disabled ? $("quantum-batch") : null)
              || ($("deselect-ineligible") && !$("deselect-ineligible").disabled ? $("deselect-ineligible") : null)
              || (!$("none").disabled ? $("none") : $("pick"));
          }
          if (window.ZaoFocus && typeof window.ZaoFocus.restoreFocusFromIntent === "function") {
            window.ZaoFocus.restoreFocusFromIntent(focusIntent, {
              preferredEl,
              container: triggerContainer,
              fallbackEl: $("btn-theme-toggle") || $("close"),
              force: true,
            });
          } else {
            focusElement(preferredEl || triggerEl);
          }
        }
      }
    }
  }
  async function request(path, body, headers = {}, binary = false, signal = sourceTask?.signal) {
    const config = {cache:"no-store",signal};
    if (body != null) {
      config.method = "POST";
      config.body = body instanceof FormData ? body : JSON.stringify(body);
      config.headers = body instanceof FormData ? headers : {"Content-Type":"application/json", ...headers};
    }
    const resp = await fetch("/api/" + path, config);
    if (!resp.ok) {
      const error = (await resp.json().catch(() => ({}))).detail;
      const err = new Error(typeof error === "string" ? error : error?.[0]?.msg || "HTTP " + resp.status);
      err.httpStatus = resp.status;
      throw err;
    }
    return binary ? resp.blob() : resp.json();
  }

  // The Rust module only receives active bit indices, never structures or identifiers.
  function setPool(rows) {
    if (!wasm || !wasm.reset(rows.length)) return;
    rows.forEach((r, i) => { if (r.valid) r.bits.forEach(b => wasm.mark(i,b)); });
  }
  function competitionRanks(candidates, key) {
    const ranks = new Map();
    if (!candidates.length) return ranks;
    const sorted = candidates.slice().sort((a, b) => b[key] - a[key]);
    let rank = 1;
    for (let i = 0; i < sorted.length; i++) {
      if (i > 0 && sorted[i][key] < sorted[i - 1][key]) rank = i + 1;
      ranks.set(sorted[i], rank);
    }
    return ranks;
  }
  function reference(index) {
    state.ref = index;
    setPool(state.rows);
    for (const row of state.rows) {
      if (wasm) row.similarity = row.valid && index != null ? wasm.similarity(index,row.index) : null;
      row.gap = null;
    }
    if (state.library) {
      const candidates = state.rows.filter(r => r.valid && r.index !== index && Number.isFinite(r.similarity));
      // Shared ranks for ties. Restrict both rankings to the same eligible candidates.
      const cosineRanks = competitionRanks(candidates, "cosine");
      const similarityRanks = competitionRanks(candidates, "similarity");
      for (const r of candidates) {
        r.gap = Math.abs(cosineRanks.get(r) - similarityRanks.get(r));
      }
    }
  }
  function cancelFilterRender() {
    if (filterRenderTimer != null) {
      clearTimeout(filterRenderTimer);
      filterRenderTimer = null;
    }
  }
  function scheduleFilterRender() {
    cancelFilterRender();
    filterRenderTimer = setTimeout(() => {
      filterRenderTimer = null;
      render();
    }, 120);
  }
  function isDrugLikeActive() {
    const qedMin = effectiveQedMin();
    const passesRo5 = Boolean($("passes")?.checked) || state.lipinskiFilter === 0;
    const cleanPains = Boolean($("clean")?.checked) || state.painsFilter === "clean";
    return Boolean($("unique")?.checked) && passesRo5 && cleanPains && qedMin != null && qedMin >= 0.5;
  }
  function syncPresetChips() {
    $("preset-druglike")?.setAttribute("aria-pressed", String(isDrugLikeActive()));
    $("preset-wavelens")?.setAttribute("aria-pressed", String(state.wavelensReady));
    $("preset-has-qm")?.setAttribute("aria-pressed", String(state.hasQmOnly));
  }
  function resetFilters() {
    cancelFilterRender();
    ["unique","passes","clean","matches"].forEach(id => $(id).checked = false);
    $("find").value = "";
    applyRanges({});
    setQedMin("");
    state.scaffold = "";
    state.lipinskiFilter = null;
    state.painsFilter = null;
    state.scaffoldExpanded = false;
    state.brushFilter = null;
    state.wavelensReady = false;
    state.hasQmOnly = false;
    state.sort = "index";
    state.direction = 1;
    validateRanges();
    syncRangeToggle();
    syncPresetChips();
  }
  function normalizeMolecules(items, offset = 0) {
    return items.map((m,i) => {
      if (!m || typeof m.smiles !== "string") throw new Error(t("缺少 SMILES。","Missing SMILES."));
      return {name:String(m.name || "Mol_" + (offset + i + 1)).replace(/[\r\n\t]/g," "),smiles:m.smiles.trim()};
    });
  }
  function reindexAndDedupe(rows) {
    const first = new Map();
    rows.forEach((r, i) => {
      r.index = i;
      if (!r.valid) {
        r.mpo_score = null;
        return;
      }
      r.duplicate_of = first.has(r.canonical) ? first.get(r.canonical) : null;
      if (!first.has(r.canonical)) first.set(r.canonical, i);
      r.mpo_score = compositeScore(r);
    });
  }
  function copyQuantumFields(target, source) {
    if (!target || !source) return;
    for (const key of Object.keys(quantumAxes)) {
      if (Number.isFinite(source[key])) target[key] = source[key];
    }
    if (typeof source.qm_source === "string" && source.qm_source.trim()) {
      target.qm_source = source.qm_source.trim();
    }
  }
  function findRowIndexBySmiles(rows, smiles, startIndex = 0) {
    if (typeof smiles !== "string" || !smiles.trim()) return null;
    const target = smiles.trim();
    for (let i = startIndex; i < rows.length; i++) {
      const r = rows[i];
      if (!r?.valid) continue;
      if (r.canonical === target || (typeof r.smiles === "string" && r.smiles.trim() === target)) return r.index;
    }
    return null;
  }
  async function analyze(items, {
    pattern = "", library = "", libraryLimit = null, demo = false, subset = null,
    ref = 0, referenceSmiles = null, active = 0, warning = "", rescanOnly = false,
    keepOpen = false, preserveFilters = false, preservePicked = false,
    recordUndo = false, resetUndo = false, markDirty = null,
  } = {}) {
    if (!items.length || items.length > 200) throw new Error(t("请提供 1 至 200 个分子。","Provide 1–200 molecules."));
    const molecules = normalizeMolecules(items);
    wasm = await fp;
    const {rows} = await request("studio/analyze", {molecules,smarts:pattern || null, draw:false, fingerprints:true,
      query:!wasm && library ? molecules[0].smiles : null});
    if (rows.length !== items.length) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
    sourceTask?.signal.throwIfAborted();
    if (library && !rows[0]?.valid)
      throw new Error(t("原参照分子无法解析，请换一个库内行号。","Cannot parse the original reference. Choose a different library row."));
    if (!keepOpen && $("source").open) requestSourceClose();
    if (recordUndo) pushUndo();
    else if (resetUndo) clearUndo();
    state.items = items.map((m,i) => ({...m,...molecules[i]}));
    state.rows = rows.map((r,i) => {
      const row = {...r,cosine:library ? items[i].cosine : null,source:items[i].source || "",
        id:items[i].id || "",library_index:library ? items[i].index : null};
      copyQuantumFields(row, items[i]);
      return row;
    });
    Object.assign(state,{
      library,
      libraryLimit: library ? (libraryLimit || Math.max(1, Math.min(199, items.length - 1 || 30))) : state.libraryLimit,
      demo,
      subset: library || demo ? null : subset,
      active,
      smarts: pattern,
    });
    syncQuantumAxes();
    if (!rescanOnly) {
      if (!preservePicked) state.picked.clear();
      if (!preserveFilters) resetFilters();
    }
    $("smarts").value = pattern;
    $("matches").disabled = !pattern;
    $("matches").checked = !!pattern;
    $("studio").classList.toggle("comparing",!!library);
    const resolvedRef = findRowIndexBySmiles(state.rows, referenceSmiles);
    reference(resolvedRef != null ? resolvedRef : (rows[ref]?.valid ? ref : rows.find(r => r.valid)?.index ?? null));
    for (const id of ["axis-x","axis-y"]) {
      const opts = Object.entries(axes).filter(([k]) => (k !== "cosine" || library) && (k !== "similarity" || wasm || library));
      const current = $(id).value;
      $(id).replaceChildren(...opts.map(([k,label]) => new Option(label,k)));
      $(id).value = rescanOnly && current ? current : library ? (id === "axis-x" ? "similarity" : "cosine")
        : current && current !== "cosine" && current !== "similarity" ? current : id === "axis-x" ? "mw" : "logp";
    }
    syncColorByOptions();
    if (markDirty != null) setDirty(markDirty);
    syncSendMode();
    renderContext();
    status(warning || (wasm ? "" : t("无法加载 WebAssembly，多样性挑选已停用。","WebAssembly unavailable. Diversity picking disabled.")),!wasm || !!warning);
    render();
  }
  async function add(items, warningOrOptions = "") {
    const opts = typeof warningOrOptions === "string" ? { warning: warningOrOptions } : (warningOrOptions || {});
    const { warning = "", keepOpen = false, preserveFilters = true, preservePicked = true, keepActive = false, smarts = "", reference: referenceSmiles = null } = opts;
    sourceTask?.signal.throwIfAborted();
    if (!items.length) throw new Error(t("未读到分子。","No molecules found."));
    if (state.library && !confirm(t("添加新结构会退出近邻对照，是否继续？","Leave neighbor comparison and start a new batch?"))) {
      status(); return false;
    }
    if (state.demo || state.library || !state.rows.length) {
      const nextSubset = (state.demo || state.library) ? null : state.subset;
      await analyze(items, {
        active: 0, subset: nextSubset, warning, keepOpen,
        pattern: smarts || "", referenceSmiles,
        preserveFilters: false, preservePicked: false, recordUndo: true, markDirty: true,
      });
      return true;
    }
    if (state.items.length + items.length > 200) throw new Error(t("请提供 1 至 200 个分子。","Provide 1–200 molecules."));
    const molecules = normalizeMolecules(items, state.items.length);
    wasm = await fp;
    const nextSmarts = smarts || (preserveFilters && state.smarts ? state.smarts : "");
    const {rows} = await request("studio/analyze", {molecules, smarts:nextSmarts || null, draw:false, fingerprints:true, query:null});
    if (rows.length !== items.length) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
    sourceTask?.signal.throwIfAborted();
    let existingMatches = null;
    if (smarts && smarts !== state.smarts && state.items.length) {
      const existingMolecules = state.items.map(({ name, smiles }) => ({ name, smiles }));
      const matched = await request("studio/match", { molecules: existingMolecules, smarts });
      sourceTask?.signal.throwIfAborted();
      existingMatches = matched.rows;
    }
    if (!keepOpen && $("source").open) requestSourceClose();
    pushUndo();
    const active = state.items.length;
    const addedItems = items.map((m,i) => ({...m,...molecules[i]}));
    const addedRows = rows.map((r,i) => {
      const row = {...r,cosine:null,source:items[i].source || "",id:items[i].id || "",library_index:null};
      copyQuantumFields(row, items[i]);
      return row;
    });
    if (smarts && smarts !== state.smarts) {
      if (Array.isArray(existingMatches) && existingMatches.length === state.rows.length) {
        state.rows.forEach((r, i) => {
          r.match = existingMatches[i].match;
          r.matched_atoms = Array.isArray(existingMatches[i].matched_atoms) ? existingMatches[i].matched_atoms : [];
        });
      }
      state.smarts = smarts;
      $("smarts").value = smarts;
      $("matches").disabled = false;
    } else if (state.smarts && !preserveFilters) {
      for (const r of state.rows) { r.match = null; r.matched_atoms = []; }
      state.smarts = "";
      $("smarts").value = "";
      $("matches").disabled = true;
      $("matches").checked = false;
    }
    state.items = state.items.concat(addedItems);
    state.rows = state.rows.concat(addedRows);
    reindexAndDedupe(state.rows);
    syncQuantumAxes();
    if (!keepActive || state.active < 0 || state.active >= state.rows.length) state.active = active;
    if (!preservePicked) state.picked.clear();
    if (!preserveFilters) resetFilters();
    const resolvedRef = findRowIndexBySmiles(state.rows, referenceSmiles, active)
      ?? findRowIndexBySmiles(state.rows, referenceSmiles, 0);
    reference(resolvedRef != null ? resolvedRef : (state.rows[state.ref]?.valid ? state.ref : state.rows.find(r => r.valid)?.index ?? null));
    setDirty(true);
    status(warning || (wasm ? "" : t("无法加载 WebAssembly，多样性挑选已停用。","WebAssembly unavailable. Diversity picking disabled.")),!wasm || !!warning);
    render();
    if (preserveFilters && !keepOpen && !warning && wasm) {
      const visibleSet = new Set(state.visible.map(r => r.index));
      let hiddenCount = 0;
      for (let i = active; i < state.rows.length; i++) {
        if (!visibleSet.has(i)) hiddenCount += 1;
      }
      if (hiddenCount > 0) notifyFilteredOut(hiddenCount, addedRows.length, false);
    }
    return true;
  }
  function nonQmTags(r) {
    if (!r.valid) return [t("无效","Invalid")];
    return [r.duplicate_of != null ? t("重复","Duplicate") + " #" + (r.duplicate_of + 1) : "",
      r.alerts.length ? "PAINS" : "", r.unspecified_stereo ? t("手性待定","Stereo?") : "",
      r.lipinski_violations ? "Ro5 ×" + r.lipinski_violations : ""].filter(Boolean);
  }
  function tags(r) {
    if (!r.valid) return [t("无效","Invalid")];
    return [...nonQmTags(r), wavelensIssues(r).length ? t("量化受限","QM?") : ""].filter(Boolean);
  }
  function topScaffoldSet() {
    return new Set(aggregateScaffolds(state.rows).slice(0, CAT_TOKENS.length).map(entry => entry.scaffold));
  }
  function visibleRows() {
    refreshCompositeScores(state.rows);
    const text = $("find").value.trim().toLowerCase();
    const topScaffolds = state.scaffold === "__other__" ? topScaffoldSet() : null;
    const activeRanges = [];
    for (const field of RANGE_FIELDS) {
      const lo = field === "qed" ? effectiveQedMin() : parseBound($("range-" + field + "-min"));
      const hi = parseBound($("range-" + field + "-max"));
      if (lo != null && hi != null && lo > hi) continue;
      if (lo != null || hi != null) activeRanges.push([field, lo, hi]);
    }
    const lipinski = state.lipinskiFilter != null ? state.lipinskiFilter : ($("passes").checked ? 0 : null);
    const pains = state.painsFilter != null ? state.painsFilter : ($("clean").checked ? "clean" : null);
    const rows = state.rows.filter(r => {
      if (state.brushFilter && !state.brushFilter.has(r.index)) return false;
      if (text && ![r.name,r.smiles,r.canonical,r.inchikey,r.formula,r.id,r.scaffold].some(s => s?.toLowerCase().includes(text))) return false;
      if (state.scaffold === "__acyclic__") {
        if (!r.valid || r.scaffold) return false;
      } else if (state.scaffold === "__other__") {
        if (!r.valid || (r.scaffold && topScaffolds.has(r.scaffold))) return false;
      } else if (state.scaffold && (!r.valid || r.scaffold !== state.scaffold)) {
        return false;
      }
      if (state.wavelensReady && (!r.valid || wavelensIssues(r).length > 0)) return false;
      if (state.hasQmOnly && !Number.isFinite(r.qm_gap)) return false;
      if ($("matches").checked && !r.match) return false;
      if ($("unique").checked && r.duplicate_of != null) return false;
      if (lipinski === 0 && (!r.valid || r.lipinski_violations !== 0)) return false;
      if (lipinski === 1 && (!r.valid || r.lipinski_violations !== 1)) return false;
      if (lipinski === 2 && (!r.valid || !(r.lipinski_violations >= 2))) return false;
      if (pains === "clean" && (!r.valid || r.alerts.length)) return false;
      if (pains === "flagged" && (!r.valid || !r.alerts.length)) return false;
      for (const [field, lo, hi] of activeRanges) {
        if (!r.valid || !Number.isFinite(r[field])) return false;
        if (lo != null && r[field] < lo) return false;
        if (hi != null && r[field] > hi) return false;
      }
      return true;
    });
    const key = state.sort;
    return rows.sort((a,b) => {
      if (a[key] == null || b[key] == null) return Number(a[key] == null) - Number(b[key] == null);
      const diff = key === "name" ? a.name.localeCompare(b.name) : a[key] - b[key];
      return diff * state.direction || a.index - b.index;
    });
  }
  function setDisabled(el, disabled, opts) {
    if (window.ZaoFocus && typeof window.ZaoFocus.setControlDisabled === "function") {
      return window.ZaoFocus.setControlDisabled(el, disabled, opts);
    }
    if (el) el.disabled = Boolean(disabled);
    return false;
  }
  function setHidden(el, hidden, opts) {
    if (window.ZaoFocus && typeof window.ZaoFocus.setElementHidden === "function") {
      return window.ZaoFocus.setElementHidden(el, hidden, opts);
    }
    if (el) {
      if (opts?.useAttribute) el.hidden = Boolean(hidden);
      else el.classList.toggle("hidden", Boolean(hidden));
    }
    return false;
  }
  function selected() { return state.rows.filter(r => r.valid && state.picked.has(r.index)); }
  function syncPlotState() {
    if (!plotMarkers.size || !$("plot").querySelector("svg")) return;
    const x = plotAxes.x || $("axis-x").value;
    const y = plotAxes.y || $("axis-y").value;
    if (plotFocusIndex == null || !plotMarkers.has(plotFocusIndex)) {
      plotFocusIndex = plotMarkers.has(state.active) ? state.active : plotMarkers.keys().next().value;
    }
    for (const [i, entry] of plotMarkers) {
      const isChosen = state.picked.has(i);
      const isRef = i === state.ref;
      const isActive = i === state.active;
      const isTabTarget = i === plotFocusIndex;
      const desiredShape = isRef ? "diamond" : isChosen ? "square" : "circle";
      if (entry.el.getAttribute("data-shape") !== desiredShape) {
        const wasFocused = document.activeElement === entry.el;
        const wasDescribed = entry.el.getAttribute("aria-describedby") === "plot-hover-card"
          || (hoverActiveIndex === i && !$("plot-hover-card")?.hidden);
        const nextEl = createPlotMarker(svgNode, entry.cx, entry.cy, { active: isActive, isRef, isChosen });
        configurePlotMarker(nextEl, i, { x, y, isChosen, isRef, isActive, isTabTarget });
        if (wasDescribed) {
          nextEl.setAttribute("aria-describedby", "plot-hover-card");
          hoverDescribedMarker = nextEl;
        }
        entry.el.replaceWith(nextEl);
        entry.el = nextEl;
        if (wasFocused) nextEl.focus({ preventScroll: true });
      } else {
        updateMarkerGeometry(entry.el, entry.cx, entry.cy, desiredShape, isActive);
        configurePlotMarker(entry.el, i, { x, y, isChosen, isRef, isActive, isTabTarget });
      }
    }
  }
  function updateBatchCleanupButtons() {
    const invalidBtn = $("remove-invalid");
    const dupBtn = $("remove-duplicates");
    const delSelBtn = $("delete-selected");
    const invalidCount = state.rows.filter(r => !r.valid).length;
    const dupCount = state.rows.filter(r => r.duplicate_of != null).length;
    const pickedCount = state.picked.size;
    const container = invalidBtn?.closest(".explore") || $("studio");
    if (invalidBtn) {
      setDisabled(invalidBtn, state.busy || invalidCount === 0, {
        fallbacks: [dupBtn, delSelBtn, $("clear"), $("find"), $("undo"), $("draw")].filter(Boolean),
        container,
      });
    }
    if (dupBtn) {
      setDisabled(dupBtn, state.busy || dupCount === 0, {
        fallbacks: [invalidBtn, delSelBtn, $("clear"), $("find"), $("undo"), $("draw")].filter(Boolean),
        container,
      });
    }
    if (delSelBtn) {
      setDisabled(delSelBtn, state.busy || pickedCount === 0, {
        fallbacks: [invalidBtn, dupBtn, $("clear"), $("find"), $("undo"), $("draw")].filter(Boolean),
        container,
      });
    }
  }
  function updateSelection(syncPlot = true) {
    const pickedRows = selected();
    const totalPicked = pickedRows.length;
    const visibleValid = state.visible.filter(r => r.valid);
    const visibleTotal = visibleValid.length;
    const visiblePicked = visibleValid.filter(r => state.picked.has(r.index)).length;
    const ineligibleRows = pickedRows.filter(r => wavelensIssues(r).length > 0);
    const ineligible = ineligibleRows.length;
    const saltRows = ineligibleRows.filter(r => wavelensIssues(r).includes("disconnected"));
    const chargedRows = ineligibleRows.filter(r => wavelensIssues(r).includes("non_neutral"));
    const standardizableIndices = [...new Set([...saltRows, ...chargedRows].map(r => r.index))];
    const breakdown = ineligible > 0 ? summarizeWavelensIssues(ineligibleRows) : "";
    $("all").disabled = state.busy || !visibleTotal;
    $("all").checked = visibleTotal > 0 && visibleTotal === visiblePicked;
    $("all").indeterminate = visiblePicked > 0 && visiblePicked < visibleTotal;
    $("selected").textContent = totalPicked !== visiblePicked
      ? t("已选 ", "Selected ") + totalPicked + t(`（可见 ${visiblePicked} / ${visibleTotal}）`, ` (${visiblePicked} / ${visibleTotal} visible)`)
      : t("已选 ", "Selected ") + totalPicked + " / " + visibleTotal;
    const footer = $("none").closest("footer");
    const footerOpts = { fallbacks: [$("pick"), $("k")], container: footer };
    const sendMode = $("send-mode")?.value;
    const canSend = sendMode === "patch-slice" ? state.items.length > 0 : totalPicked > 0;
    $("pick").disabled = state.busy || !wasm || !visibleTotal;
    setDisabled($("download"), state.busy || !totalPicked, footerOpts);
    setDisabled($("send"), state.busy || !canSend, footerOpts);
    setDisabled($("none"), state.busy || !totalPicked, footerOpts);
    setDisabled($("quantum-batch"), state.busy || !totalPicked || totalPicked > 12, footerOpts);
    $("quantum-batch").title = ineligible > 0
      ? t(
          `勾选 1–12 个分子 · PySCF（${ineligible} 条可能未通过 WaveLens 预检${breakdown ? "：" + breakdown : ""}）`,
          `Select 1–12 molecules · PySCF (${ineligible} ${ineligible === 1 ? "row" : "rows"} may fail WaveLens preflight${breakdown ? ": " + breakdown : ""})`
        )
      : t("勾选 1–12 个分子 · PySCF","Select 1–12 molecules · PySCF");
    const hintEl = $("quantum-hint");
    if (hintEl) {
      const showHint = totalPicked > 0 && (ineligible > 0 || totalPicked > 12);
      const focusedHintId = hintEl.contains(document.activeElement) ? document.activeElement.id : "";
      hintEl.hidden = !showHint;
      if (showHint) {
        const hintText = ineligible > 0 && totalPicked > 12
          ? t(
              `⚠ 已选 ${totalPicked} 条（上限 12），其中 ${ineligible} 条可能未通过 WaveLens 预检${breakdown ? `（${breakdown}）` : ""}`,
              `⚠ ${totalPicked} selected (limit 12); ${ineligible} ${ineligible === 1 ? "row" : "rows"} may fail WaveLens preflight${breakdown ? ` (${breakdown})` : ""}`
            )
          : ineligible > 0
            ? t(
                `⚠ ${ineligible} 条可能未通过 WaveLens 预检${breakdown ? `（${breakdown}）` : ""}`,
                `⚠ ${ineligible} ${ineligible === 1 ? "row" : "rows"} may fail WaveLens preflight${breakdown ? ` (${breakdown})` : ""}`
              )
            : t(`⚠ 批量量化上限 12 条（当前已选 ${totalPicked} 条）`, `⚠ Batch limit is 12 (${totalPicked} selected)`);
        const children = [node("span", hintText)];
        if (saltRows.length > 0) {
          const stdBtn = action(t("为 WaveLens 标准化", "Standardize for WaveLens"), () => {
            if (state.busy) return;
            standardizeRows(standardizableIndices, { stripSalts: true, neutralize: true });
          });
          stdBtn.id = "standardize-wavelens-batch";
          stdBtn.className = "quantum-hint-btn";
          stdBtn.disabled = state.busy;
          children.push(stdBtn);
          const stripBtn = action(t("保留最大片段", "Keep largest fragment"), () => {
            if (state.busy) return;
            stripCounterions(saltRows.map(r => r.index));
          });
          stripBtn.id = "keep-largest-fragment-batch";
          stripBtn.className = "quantum-hint-btn";
          stripBtn.disabled = state.busy;
          children.push(stripBtn);
        } else if (chargedRows.length > 0) {
          const neutBtn = action(t("电中性化", "Neutralize charge"), () => {
            if (state.busy) return;
            standardizeRows(chargedRows.map(r => r.index), { stripSalts: false, neutralize: true });
          });
          neutBtn.id = "neutralize-charge-batch";
          neutBtn.className = "quantum-hint-btn";
          neutBtn.disabled = state.busy;
          children.push(neutBtn);
        }
        if (ineligible > 0) {
          const deselectBtn = action(t("取消勾选不合规项", "Deselect ineligible"), () => {
            if (state.busy) return;
            const hadFocus = document.activeElement === deselectBtn;
            for (const r of ineligibleRows) state.picked.delete(r.index);
            updateSelection();
            if (hadFocus && !document.contains(deselectBtn)) {
              const target = !$("quantum-batch").disabled ? $("quantum-batch") : (!$("none").disabled ? $("none") : $("pick"));
              target?.focus?.();
            }
            status(t(
              `已取消勾选 ${ineligible} 条 WaveLens 不合规分子。`,
              `Deselected ${ineligible} WaveLens-ineligible ${ineligible === 1 ? "row" : "rows"}.`
            ));
          });
          deselectBtn.id = "deselect-ineligible";
          deselectBtn.className = "quantum-hint-btn";
          deselectBtn.disabled = state.busy;
          children.push(deselectBtn);
        }
        if (totalPicked > 12) {
          const trimBtn = action(t("裁剪至 12 条", "Trim to 12"), () => {
            if (state.busy) return;
            const hadFocus = document.activeElement === trimBtn;
            const eligible = pickedRows.filter(r => wavelensIssues(r).length === 0);
            const pool = eligible.length ? eligible : pickedRows;
            const kept = selectDiverseTop(pool, 12);
            state.picked = new Set(kept.map(r => r.index));
            updateSelection();
            if (hadFocus && !document.contains(trimBtn)) {
              const target = !$("quantum-batch").disabled ? $("quantum-batch") : (!$("none").disabled ? $("none") : $("pick"));
              target?.focus?.();
            }
            status(t(
              `已按综合分与指纹多样性裁剪至 ${kept.length} 条可送 WaveLens 的分子。`,
              `Trimmed selection to ${kept.length} diverse top-ranked ${kept.length === 1 ? "row" : "rows"}.`
            ));
          });
          trimBtn.id = "trim-wavelens";
          trimBtn.className = "quantum-hint-btn";
          trimBtn.disabled = state.busy;
          children.push(trimBtn);
        }
        hintEl.replaceChildren(...children);
        if (focusedHintId) {
          const restored = $(focusedHintId);
          if (restored && !restored.disabled) restored.focus();
          else (!$("quantum-batch").disabled ? $("quantum-batch") : (!$("none").disabled ? $("none") : $("pick")))?.focus?.();
        }
      } else {
        if (focusedHintId) {
          (!$("quantum-batch").disabled ? $("quantum-batch") : (!$("none").disabled ? $("none") : $("pick")))?.focus?.();
        }
        hintEl.replaceChildren();
      }
    }
    updateBatchCleanupButtons();
    const plotActionsContainer = $("filter-selection")?.closest(".plot-actions") || $("studio");
    const plotActionFallbacks = [$("invert-selection"), $("clear-brush-filter"), $("find"), $("clear")].filter(Boolean);
    setDisabled($("filter-selection"), state.busy || totalPicked === 0, {
      fallbacks: plotActionFallbacks,
      container: plotActionsContainer,
    });
    setHidden($("clear-brush-filter"), !state.brushFilter, {
      useAttribute: true,
      fallbacks: [$("filter-selection"), $("invert-selection"), $("find")].filter(Boolean),
      container: plotActionsContainer,
    });
    setDisabled($("clear-brush-filter"), state.busy || !state.brushFilter, {
      fallbacks: plotActionFallbacks,
      container: plotActionsContainer,
    });
    setDisabled($("invert-selection"), state.busy || visibleTotal === 0, {
      fallbacks: [$("filter-selection"), $("find"), $("clear")].filter(Boolean),
      container: plotActionsContainer,
    });
    $("rows").querySelectorAll("input").forEach(el => { el.checked = state.picked.has(+el.value); });
    if (syncPlot) syncPlotState();
  }
  function syncActiveRow(tr, active) {
    tr.classList.toggle("active", active);
    const button = tr.querySelector("button");
    if (!button) return;
    if (active) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
  function focus(index, scroll = false) {
    state.active = index;
    plotFocusIndex = index;
    for (const el of $("rows").children) syncActiveRow(el, +el.dataset.index === index);
    if (scroll) $("entry-" + index)?.scrollIntoView({block:"nearest"});
    renderDetail();
    syncPlotState();
  }
  function render() {
    closeMpoBreakdownPopover();
    cancelFilterRender();
    const invalidRanges = validateRanges();
    syncRangeToggle();
    syncPresetChips();
    state.visible = visibleRows();
    const showing = new Set(state.visible.map(r => r.index));
    for (const i of state.picked) if (!state.rows[i]?.valid) state.picked.delete(i);
    if (!showing.has(state.active)) state.active = state.visible[0]?.index ?? -1;
    const scaffoldCaption = state.scaffold === "__acyclic__"
      ? t("无环", "Acyclic")
      : state.scaffold === "__other__"
        ? t("其他 / 无环", "Other / Acyclic")
        : state.scaffold;
    const rangeWarningCaption = invalidRanges.length
      ? "  ·  " + t(
        `范围无效（${invalidRanges.map(item => item.label).join("、")}：下限 > 上限）`,
        `Invalid range (${invalidRanges.map(item => item.label).join(", ")}: min > max)`
      )
      : "";
    $("caption").textContent = t("可见 ","Showing ") + state.visible.length + " / " + state.rows.length
      + "  ·  " + t("无效 ","Invalid ") + state.rows.filter(r => !r.valid).length
      + "  ·  " + t("重复 ","Duplicates ") + state.rows.filter(r => r.duplicate_of != null).length
      + (state.ref != null ? "  ·  " + t("参照 ","Reference ") + state.rows[state.ref].name : "")
      + (scaffoldCaption ? "  ·  " + t("骨架 ","Scaffold ") + scaffoldCaption : "")
      + (state.lipinskiFilter === 1 ? "  ·  " + t("五规则 1 违背", "Ro5 1 violation") : "")
      + (state.lipinskiFilter === 2 ? "  ·  " + t("五规则 2+ 违背", "Ro5 2+ violations") : "")
      + (state.painsFilter === "flagged" ? "  ·  " + t("含 PAINS 提醒", "PAINS flagged") : "")
      + (state.brushFilter ? "  ·  " + t("框选筛选 ", "Brush filter ") + state.brushFilter.size : "")
      + (state.smarts ? "  ·  SMARTS " + state.smarts : "")
      + rangeWarningCaption;
    for (const btn of document.querySelectorAll("[data-sort]")) {
      const active = state.sort === btn.dataset.sort;
      btn.setAttribute("aria-pressed",String(active));
      btn.closest("th").setAttribute("aria-sort",active ? (state.direction > 0 ? "ascending":"descending") : "none");
      btn.dataset.arrow = active ? (state.direction > 0 ? " ↑":" ↓") : "";
    }
    const fragment = document.createDocumentFragment();
    for (const r of state.visible) {
      const tr = node("tr",null,state.active === r.index ? "active":"");
      tr.dataset.index = r.index;
      tr.id = "entry-" + r.index;
      const check = node("input");
      check.type = "checkbox";
      check.disabled = !r.valid;
      check.value = r.index;
      check.setAttribute("aria-label",t("勾选 ","Select ") + r.name);
      check.onchange = () => {
        if (check.checked) state.picked.add(r.index); else state.picked.delete(r.index);
        updateSelection();
      };
      tr.insertCell().append(check);
      const button = action((r.index === state.ref ? "◆ " : "") + r.name,() => focus(r.index));
      button.title = r.name + " · " + r.smiles;
      tr.insertCell().append(button);
      syncActiveRow(tr, state.active === r.index);
      tr.onclick = e => { if (!e.target.closest("button,input")) focus(r.index); };
      tr.insertCell().textContent = num(r.similarity,3);
      for (const value of [num(r.cosine,3),num(r.gap,0)]) {
        const td = tr.insertCell(); td.className = "zcol"; td.textContent = value;
      }
      for (const value of [num(r.mw,1),num(r.logp),num(r.tpsa,1),num(r.qed,3)]) tr.insertCell().textContent = value;
      const mpoTd = tr.insertCell();
      mpoTd.className = "mpo-score";
      const mpoBtn = createMpoScoreButton(r, String(r.mpo_score));
      if (mpoBtn) {
        mpoTd.append(mpoBtn);
      } else {
        mpoTd.textContent = "—";
      }
      for (const key of ["qm_gap","qm_homo","qm_lumo"]) {
        const td = tr.insertCell();
        td.className = key === "qm_gap" ? "qcol qm-gap" : "qcol";
        td.textContent = num(r[key], 2);
      }
      const notesCell = tr.insertCell();
      const baseTags = nonQmTags(r);
      const qmIssues = r.valid ? wavelensIssues(r) : [];
      if (qmIssues.length) {
        if (baseTags.length) notesCell.append(baseTags.join(" · ") + " · ");
        const reasonText = formatWavelensIssues(qmIssues);
        const qmLabel = t("量化受限", "QM?");
        const qmTag = node("abbr", qmLabel, "qm-tag");
        qmTag.title = t(`WaveLens 预检受限：${reasonText}`, `WaveLens blockers: ${reasonText}`);
        qmTag.setAttribute("aria-label", `${qmLabel}: ${reasonText}`);
        notesCell.append(qmTag);
      } else {
        notesCell.textContent = baseTags.join(" · ");
      }
      fragment.append(tr);
    }
    $("rows").replaceChildren(fragment);
    renderScaffoldStrip();
    renderDetail();
    updateSelection(false);
    plot();
  }
  $("rows").addEventListener("keydown", e => {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    const tr = e.target.closest?.("tr[data-index]");
    if (!tr) return;
    const rowEls = Array.from($("rows").children);
    const pos = rowEls.indexOf(tr);
    if (pos < 0) return;
    const index = Number(tr.dataset.index);
    const isCheckbox = e.target.matches?.('input[type="checkbox"]');
    const isMpoBtn = Boolean(e.target.closest?.(".mpo-score-btn"));
    if (e.key === " " || e.key === "Spacebar") {
      if (isCheckbox || isMpoBtn) return;
      e.preventDefault();
      if (state.rows[index]?.valid) {
        if (state.picked.has(index)) state.picked.delete(index);
        else state.picked.add(index);
        updateSelection();
      }
      return;
    }
    let nextPos = null;
    if (e.key === "ArrowDown") nextPos = Math.min(rowEls.length - 1, pos + 1);
    else if (e.key === "ArrowUp") nextPos = Math.max(0, pos - 1);
    else if (e.key === "Home") nextPos = 0;
    else if (e.key === "End") nextPos = rowEls.length - 1;
    if (nextPos === null) return;
    e.preventDefault();
    const nextTr = rowEls[nextPos];
    const nextIndex = Number(nextTr.dataset.index);
    focus(nextIndex, true);
    if (e.shiftKey) {
      const lo = Math.min(pos, nextPos), hi = Math.max(pos, nextPos);
      for (let k = lo; k <= hi; k++) {
        const idx = Number(rowEls[k].dataset.index);
        if (state.rows[idx]?.valid) state.picked.add(idx);
      }
      updateSelection();
    }
    const targetControl = isCheckbox
      ? (nextTr.querySelector('input[type="checkbox"]:not(:disabled)') || nextTr.querySelector("button"))
      : nextTr.querySelector("button");
    targetControl?.focus({ preventScroll: true });
  });
  function clearDrawLoading() {
    const pic = $("picture");
    pic.classList.remove("loading");
    pic.setAttribute("aria-busy", "false");
  }
  function detailActionFallback() {
    return [$("edit"), $("rename"), $("view"), $("picture")].find(
      el => el && (!window.ZaoFocus || window.ZaoFocus.isElementVisibleForFocus(el))
    ) || $("picture");
  }
  function restoreDrawFocus(focusIntent, { preferredEl = null, fallbackEl = null } = {}) {
    if (!focusIntent || !focusIntent.hadFocus || focusIntent.consumed) return false;
    const active = document.activeElement;
    const stillOnHandoff = Boolean(focusIntent.handoffEl && active === focusIntent.handoffEl);
    const resolvedFallback = fallbackEl || detailActionFallback();
    if (window.ZaoFocus && typeof window.ZaoFocus.restoreFocusFromIntent === "function") {
      return window.ZaoFocus.restoreFocusFromIntent(focusIntent, {
        preferredEl,
        container: focusIntent.container,
        fallbackEl: resolvedFallback,
        force: stillOnHandoff,
      });
    }
    if (stillOnHandoff || !active || active === document.body || active === document.documentElement) {
      focusIntent.consumed = true;
      return focusElement(preferredEl || resolvedFallback);
    }
    focusIntent.consumed = true;
    return false;
  }
  function showDrawLoading(focusIntent = null) {
    const pic = $("picture");
    const hadFocusInside = Boolean(
      pic && document.activeElement && (document.activeElement === pic || pic.contains(document.activeElement))
    );
    pic.classList.add("loading");
    pic.setAttribute("aria-busy", "true");
    const box = node("div", null, "picture-loading");
    box.setAttribute("role", "status");
    box.setAttribute("aria-live", "polite");
    const spinner = node("span", null, "picture-spinner");
    spinner.setAttribute("aria-hidden", "true");
    box.append(spinner, node("span", t("正在渲染结构图…", "Rendering structure…")));
    pic.replaceChildren(box);
    if (hadFocusInside) {
      const anchored =
        window.ZaoFocus && typeof window.ZaoFocus.focusProgrammatic === "function"
          ? window.ZaoFocus.focusProgrammatic(pic, { preventScroll: true })
          : focusElement(pic);
      if (anchored && focusIntent) {
        focusIntent.handoffEl = pic;
      }
    }
  }
  function showSvg(svg, r, focusIntent = null) {
    clearDrawLoading();
    const image = node("img");
    image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    image.alt = r.name + " · " + r.canonical;
    $("picture").replaceChildren(image);
    restoreDrawFocus(focusIntent, { fallbackEl: detailActionFallback() });
  }
  function showDrawError(message = "", focusIntent = null) {
    clearDrawLoading();
    const box = node("div", null, "picture-error");
    box.setAttribute("role", "alert");
    const text = node("span", message || t("无法渲染结构图。", "Could not render structure."));
    const retryBtn = action(t("重试", "Retry"), () => {
      const active = state.rows[state.active];
      if (!active || !active.valid) return;
      const detailPane = $("picture")?.closest(".pane.detail") || $("picture")?.parentElement || null;
      const retryIntent =
        window.ZaoFocus && typeof window.ZaoFocus.captureFocusIntent === "function"
          ? window.ZaoFocus.captureFocusIntent(retryBtn, detailPane)
          : null;
      requestRowDraw(active, { force: true, focusIntent: retryIntent });
    });
    retryBtn.className = "picture-retry-btn";
    retryBtn.setAttribute("aria-label", t("重试渲染结构图", "Retry structure rendering"));
    box.append(text, retryBtn);
    $("picture").replaceChildren(box);
    restoreDrawFocus(focusIntent, { preferredEl: retryBtn });
  }
  function sleepWithSignal(ms, signal) {
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      const timer = setTimeout(() => {
        signal?.removeEventListener("abort", onAbort);
        resolve();
      }, ms);
      function onAbort() {
        clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      }
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }
  async function fetchDrawSvg(smiles, smarts, signal, { allowRetry = true, onRetry = null } = {}) {
    const maxRetries = allowRetry ? DRAW_RETRY_DELAYS_MS.length : 0;
    for (let attempt = 0; ; attempt++) {
      const resp = await fetch("/api/studio/draw", {
        method: "POST",
        cache: "no-store",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({smiles, smarts: smarts || null}),
        signal,
      });
      if (resp.ok) {
        const data = await resp.json();
        return data.svg || "";
      }
      if ((resp.status === 429 || resp.status === 503) && attempt < maxRetries) {
        onRetry?.(attempt + 1, maxRetries, resp.status);
        await sleepWithSignal(DRAW_RETRY_DELAYS_MS[attempt], signal);
        continue;
      }
      const error = (await resp.json().catch(() => ({}))).detail;
      const err = new Error(typeof error === "string" ? error : error?.[0]?.msg || "HTTP " + resp.status);
      err.httpStatus = resp.status;
      throw err;
    }
  }
  function cancelPrefetch() {
    if (prefetchTimer != null) {
      clearTimeout(prefetchTimer);
      prefetchTimer = null;
    }
    prefetchController?.abort();
    prefetchController = null;
  }
  function scheduleAdjacentPrefetch() {
    cancelPrefetch();
    if (state.busy || drawController || !state.visible.length) return;
    const pos = state.visible.findIndex(row => row.index === state.active);
    if (pos < 0) return;
    const candidates = [];
    for (const offset of [1, -1]) {
      const neighbor = state.visible[pos + offset];
      if (!neighbor?.valid) continue;
      const neighborKey = neighbor.canonical + "\0" + state.smarts;
      if (!svgCache.has(neighborKey) && !candidates.some(c => c.key === neighborKey)) {
        candidates.push({ smiles: neighbor.canonical, smarts: state.smarts, key: neighborKey });
      }
    }
    if (!candidates.length) return;
    prefetchTimer = setTimeout(() => {
      prefetchTimer = null;
      if (state.busy || drawController || prefetchController) return;
      const target = candidates.find(c => !svgCache.has(c.key) && c.smarts === state.smarts);
      if (!target) return;
      const controller = new AbortController();
      prefetchController = controller;
      fetchDrawSvg(target.smiles, target.smarts, controller.signal, { allowRetry: false })
        .then(svg => {
          if (prefetchController === controller) prefetchController = null;
          if (controller.signal.aborted || !svg) return;
          setCachedSvg(target.key, svg);
        })
        .catch(() => {
          if (prefetchController === controller) prefetchController = null;
        });
    }, DRAW_PREFETCH_DELAY_MS);
  }
  function abortDraw() {
    cancelPrefetch();
    drawController?.abort();
    drawController = null;
    drawKey = "";
    drawSeq += 1;
    clearDrawLoading();
  }
  function requestRowDraw(r, { force = false, focusIntent = null } = {}) {
    const key = r.canonical + "\0" + state.smarts;
    const cached = force ? null : getCachedSvg(key);
    if (cached) {
      abortDraw();
      showSvg(cached, r, focusIntent);
      scheduleAdjacentPrefetch();
      return;
    }
    const needFetch = force || !drawController || drawKey !== key;
    if (!needFetch) {
      showDrawLoading(focusIntent);
      return;
    }
    abortDraw();
    showDrawLoading(focusIntent);
    const seq = drawSeq;
    const controller = new AbortController();
    drawController = controller;
    drawKey = key;
    fetchDrawSvg(r.canonical, state.smarts, controller.signal, { allowRetry: true })
      .then(svg => {
        if (seq !== drawSeq) return;
        drawController = null;
        drawKey = "";
        if (svg) {
          setCachedSvg(key, svg);
          const active = state.rows[state.active];
          if (active && active.valid && active.canonical === r.canonical) {
            showSvg(svg, active, focusIntent);
            scheduleAdjacentPrefetch();
          } else {
            clearDrawLoading();
          }
        } else {
          showDrawError("", focusIntent);
        }
      })
      .catch(err => {
        if (err?.name === "AbortError" || seq !== drawSeq) return;
        drawController = null;
        drawKey = "";
        showDrawError("", focusIntent);
      });
  }
  function closeRenameForm({ restoreFocus = false } = {}) {
    const form = $("rename-form");
    const nameEl = $("name");
    if (!form || form.hidden) return;
    form.hidden = true;
    if (nameEl) nameEl.hidden = false;
    if (restoreFocus && $("rename") && !$("rename").disabled) $("rename").focus();
  }
  function restoreStringActionFocus(actionKey, prevIndex) {
    if (!actionKey) return;
    const stringsEl = $("strings");
    const exact = stringsEl?.querySelector(`[data-string-action="${CSS.escape(actionKey)}"]`);
    if (exact && focusElement(exact)) return;
    const detailFallback = [$("edit"), $("rename"), $("view"), $("btn-theme-toggle"), $("close")].find(
      el => el && (!window.ZaoFocus || window.ZaoFocus.isElementVisibleForFocus(el))
    );
    if (window.ZaoFocus && typeof window.ZaoFocus.restoreFocusAfterRemoval === "function") {
      window.ZaoFocus.restoreFocusAfterRemoval(stringsEl, prevIndex, detailFallback);
    } else {
      const remaining = stringsEl?.querySelectorAll("button") || [];
      const target = remaining[Math.min(Math.max(prevIndex, 0), remaining.length - 1)] || detailFallback;
      focusElement(target);
    }
  }
  // The inspector operates on a snapshot. A late response must never replace
  // a newer pH range or a result for a different molecule.
  const inspector = $("chem-inspector");
  const INSPECT_CACHE_LIMIT = 32;
  const inspectCache = new Map();
  let inspection = null;
  let inspectedSmiles = "";
  let inspectedRow = null;
  let inspectIneligible = false;
  let lastInspectMeta = null;

  function setInspectorStatus(text = "", error = false, { stale = false } = {}) {
    const info = $("inspect-status");
    if (!info) return;
    const isError = Boolean(error);
    const isStale = Boolean(stale) && !isError;
    guardStatusFocus(info);
    info.textContent = "";
    info.classList.toggle("is-stale", isStale);
    info.classList.toggle("error", isError);
    info.classList.toggle("is-error", isError);
    info.setAttribute("role", isError ? "alert" : "status");
    info.textContent = text;
  }
  function setInspectorPhInvalid(invalid) {
    for (const id of ["ph-min", "ph-max"]) {
      const input = $(id);
      if (!input) continue;
      if (invalid) {
        input.setAttribute("aria-invalid", "true");
        input.setAttribute("aria-describedby", "inspect-status");
      } else {
        input.removeAttribute("aria-invalid");
        input.removeAttribute("aria-describedby");
      }
    }
  }

  function inspectCacheKey(canonical, phMin, phMax) {
    const id = typeof canonical === "string" ? canonical.trim() : "";
    return id + "\0" + Number(phMin) + "\0" + Number(phMax);
  }
  function getCachedInspection(key) {
    if (!inspectCache.has(key)) return null;
    const value = inspectCache.get(key);
    inspectCache.delete(key);
    inspectCache.set(key, value);
    return value;
  }
  function setCachedInspection(key, value) {
    if (inspectCache.has(key)) inspectCache.delete(key);
    inspectCache.set(key, value);
    while (inspectCache.size > INSPECT_CACHE_LIMIT) {
      const oldest = inspectCache.keys().next().value;
      inspectCache.delete(oldest);
    }
  }
  function hasIsotopeLabel(smiles) {
    return typeof smiles === "string" && /\[\d+[A-Za-z*]/.test(smiles);
  }
  function inspectIneligibilityReason(r) {
    const canonical = r?.canonical || r?.smiles || "";
    const hasFragments = canonical.includes(".");
    const hasCharge = Number.isFinite(r?.charge) && r.charge !== 0;
    const hasIsotopes = hasIsotopeLabel(canonical) || hasIsotopeLabel(r?.smiles);
    if (hasFragments && hasCharge) {
      return t(
        "该结构包含多个片段且带净电荷，仅支持单个电中性分子。",
        "Multi-fragment charged structure is not supported. Choose a single neutral molecule."
      );
    }
    if (hasFragments) {
      return t(
        "该结构包含多个片段（如盐或反离子），仅支持单个电中性分子。",
        "Multi-fragment structures (salts or counterions) are not supported. Choose a single neutral molecule."
      );
    }
    if (hasCharge) {
      const chargeLabel = r.charge > 0 ? "+" + r.charge : String(r.charge);
      return t(
        `该结构净电荷为 ${chargeLabel}，仅支持电中性分子。`,
        `Charged structure (charge ${chargeLabel}) is not supported. Choose a neutral molecule.`
      );
    }
    if (hasIsotopes) {
      return t(
        "该结构包含同位素标记，天然同位素分布仅支持无同位素标记的分子。",
        "Isotope-labeled structures are not supported. Choose a molecule without isotope labels."
      );
    }
    return "";
  }
  function inspectRemediationAction(r) {
    const canonical = r?.canonical || r?.smiles || "";
    const hasFragments = canonical.includes(".");
    const hasCharge = Number.isFinite(r?.charge) && r.charge !== 0;
    const hasIsotopes = hasIsotopeLabel(canonical) || hasIsotopeLabel(r?.smiles);
    if (hasIsotopes) return null;
    if (hasFragments) {
      return {
        id: "inspect-standardize",
        label: t("为 WaveLens 标准化", "Standardize for WaveLens"),
        stripSalts: true,
        neutralize: true,
      };
    }
    if (hasCharge) {
      return {
        id: "inspect-neutralize",
        label: t("电中性化", "Neutralize charge"),
        stripSalts: false,
        neutralize: true,
      };
    }
    return null;
  }
  function attachInspectRemediation(r, reason) {
    const info = $("inspect-status");
    const remediation = inspectRemediationAction(r);
    if (!info || !remediation) return;
    const fixBtn = action(remediation.label, () => {
      if (state.busy) return;
      standardizeRows([r.index], {
        stripSalts: remediation.stripSalts,
        neutralize: remediation.neutralize,
        reopenInspector: true,
      });
    });
    fixBtn.id = remediation.id;
    fixBtn.className = "status-action inspect-remediate";
    fixBtn.disabled = state.busy;
    info.replaceChildren(node("span", reason), fixBtn);
  }
  function inspectExportFilename(name, phMin, phMax) {
    const slug = String(name || "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 64) || "molecule";
    const lo = Number.isFinite(phMin) ? String(phMin) : "0";
    const hi = Number.isFinite(phMax) ? String(phMax) : "14";
    return `${slug}-ph${lo}-${hi}-inspection.json`;
  }
  function candidateDisplayName(baseName, variant) {
    const root = sanitizeName(baseName) || "Mol";
    const charge = Number.isFinite(variant?.charge) ? variant.charge : 0;
    const chargeLabel = charge > 0 ? "+" + charge : String(charge);
    return sanitizeName(`${root} (q=${chargeLabel})`);
  }
  function setInspectStatus(text, { stale = false, error = false } = {}) {
    setInspectorStatus(text, error, { stale });
  }
  function showInspectError(message, retryable = false) {
    const info = $("inspect-status");
    if (!info) return;
    if (!retryable) {
      setInspectorStatus(message, true);
      return;
    }
    guardStatusFocus(info);
    info.classList.remove("is-stale");
    info.classList.add("error", "is-error");
    info.setAttribute("role", "alert");
    const retryBtn = action(t("重试", "Retry"), () => {
      if (!inspectIneligible && !inspection) $("inspect-form").requestSubmit();
    });
    retryBtn.className = "status-action inspect-retry";
    info.replaceChildren(node("span", message), retryBtn);
  }
  function setInspectStale(stale) {
    const results = $("inspect-results");
    results.classList.toggle("is-stale", stale);
    if (stale) results.dataset.stale = "true";
    else delete results.dataset.stale;
  }
  function syncPhPresets() {
    const lo = $("ph-min").valueAsNumber;
    const hi = $("ph-max").valueAsNumber;
    for (const btn of inspector.querySelectorAll(".inspect-ph-preset")) {
      const active = Number(btn.dataset.phMin) === lo && Number(btn.dataset.phMax) === hi;
      btn.setAttribute("aria-pressed", String(active));
    }
  }
  function setInspectorControlsDisabled(disabled) {
    const opts = { fallbacks: [$("inspect-close")], container: inspector };
    setDisabled($("ph-min"), disabled, opts);
    setDisabled($("ph-max"), disabled, opts);
    setDisabled($("inspect-run"), disabled, opts);
    for (const btn of inspector.querySelectorAll(".inspect-ph-preset")) {
      setDisabled(btn, disabled, opts);
    }
  }
  function resetInspection() {
    inspection?.abort();
    inspection = null;
    lastInspectMeta = null;
    setInspectStale(false);
    if (!inspectIneligible) $("inspect-run").disabled = false;
    $("inspect-results").hidden = true;
    $("inspect-export").onclick = null;
    setInspectorPhInvalid(false);
    setInspectorStatus("");
  }
  function renderInspectionResult(smiles, ph_min, ph_max, result) {
    const peaks = $("inspect-peaks");
    peaks.replaceChildren();
    for (const peak of result.peaks) {
      const row = node("tr");
      const intensity = node("td");
      const bar = node("span", null, "peak-bar");
      bar.style.width = Math.min(100, peak.intensity) + "%";
      bar.setAttribute("aria-hidden", "true");
      intensity.append(bar, num(peak.intensity, 2) + "%");
      row.append(node("td", peak.nominal), node("td", num(peak.mass, 6)), intensity);
      peaks.append(row);
    }
    const variants = $("inspect-variants");
    variants.replaceChildren();
    const sourceRow = inspectedRow;
    const sourceName = sourceRow?.name || "Mol";
    for (const v of result.variants) {
      const item = node("li");
      const idx = variants.children.length + 1;
      const candName = candidateDisplayName(sourceName, v);
      const candRow = {
        valid: true,
        name: candName,
        smiles: v.smiles,
        canonical: v.smiles,
        formula: v.formula,
        charge: v.charge,
      };
      const actions = node("span", null, "inspect-variant-actions");
      const addBtn = action(t("添加为新行", "Add row"), async () => {
        if (state.busy || addBtn.disabled) return;
        const hadFocus = document.activeElement === addBtn;
        const replacesBatch = Boolean(state.demo || state.library || !state.rows.length);
        let added = false;
        let addError = "";
        await task(async () => {
          try {
            added = await add([{ name: candName, smiles: v.smiles }], {
              keepOpen: !replacesBatch,
              preserveFilters: true,
              preservePicked: true,
              keepActive: !replacesBatch,
            });
          } catch (err) {
            addError = err?.message || String(err);
            throw err;
          }
        }, { restoreFocus: false });
        if (replacesBatch && added && inspector.open) {
          inspector.close();
          return;
        }
        if (addError && inspector.open) {
          setInspectorStatus(addError, true);
          return;
        }
        if (added && inspector.open) {
          item.classList.add("added");
          addBtn.textContent = t("已添加", "Added");
          addBtn.setAttribute("aria-label", t("已添加 · 候选 ", "Added · candidate ") + idx);
          const variantAddButtons = Array.from($("inspect-variants").querySelectorAll('[data-inspect-action="add"]'));
          const btnIdx = variantAddButtons.indexOf(addBtn);
          const nextEnabled = variantAddButtons.slice(btnIdx + 1).find(b => !b.disabled);
          const prevEnabled = variantAddButtons.slice(0, Math.max(0, btnIdx)).reverse().find(b => !b.disabled);
          const fallbacks = [nextEnabled, prevEnabled, $("inspect-close")].filter(Boolean);
          setDisabled(addBtn, true, { fallbacks, container: inspector });
          if (hadFocus && (!document.activeElement || document.activeElement === document.body || !inspector.contains(document.activeElement))) {
            fallbacks[0]?.focus?.();
          }
          setInspectorStatus(t(`已添加 ${candName} 为新行。`, `Added ${candName} as a new row.`));
        }
      });
      addBtn.dataset.inspectAction = "add";
      addBtn.setAttribute("aria-label", t("添加为新行 · 候选 ", "Add row · candidate ") + idx);

      const replaceBtn = action(t("替换当前行", "Replace row"), () => {
        if (state.busy) return;
        const targetIndex = sourceRow?.index;
        inspector.close();
        if (!Number.isInteger(targetIndex) || !state.rows[targetIndex]) return;
        const current = state.rows[targetIndex];
        if (v.smiles === current.smiles) {
          status(t("当前行已是该结构。", "Active row already has this structure."));
          return;
        }
        task(() => replaceRowStructure(current, current.name, v.smiles));
      });
      replaceBtn.dataset.inspectAction = "replace";
      replaceBtn.setAttribute("aria-label", t("替换当前行 · 候选 ", "Replace row · candidate ") + idx);

      const view3dBtn = action("3D", () => {
        if (state.busy) return;
        inspector.close();
        StudioViewer.open3D({ ...candRow, onQuantum: data => toWaveLens(candRow, data) });
      });
      view3dBtn.dataset.inspectAction = "3d";
      view3dBtn.setAttribute("aria-label", t("3D 构象 · 候选 ", "3D conformers · candidate ") + idx);

      const wlBtn = action("WaveLens", () => {
        if (state.busy) return;
        inspector.close();
        toWaveLens(candRow);
      });
      wlBtn.dataset.inspectAction = "wavelens";
      wlBtn.setAttribute("aria-label", t("发送到 WaveLens · 候选 ", "WaveLens · candidate ") + idx);

      const copy = action(t("复制", "Copy"), async () => {
        try {
          await navigator.clipboard.writeText(v.smiles);
          const msg = t("已复制候选结构 ","Copied candidate ") + idx;
          const prevStatus = $("inspect-status")?.textContent || "";
          setInspectorStatus(prevStatus === msg ? msg + "\u00a0" : msg);
        } catch {
          setInspectorStatus(t("请手动选择并复制 SMILES。","Select and copy the SMILES manually."));
        }
      });
      copy.dataset.inspectAction = "copy";
      copy.setAttribute("aria-label", t("复制候选结构 ","Copy candidate ") + idx);

      actions.append(addBtn, replaceBtn, view3dBtn, wlBtn, copy);
      item.append(node("b", v.formula), node("span", t("电荷 ", "Charge ") + v.charge), actions, node("code", v.smiles));
      variants.append(item);
    }
    lastInspectMeta = { formula: result.formula, ph_min, ph_max };
    setInspectStale(false);
    setInspectStatus(result.formula + " · pH " + ph_min + " – " + ph_max);
    const filename = inspectExportFilename(sourceName, ph_min, ph_max);
    $("inspect-export").onclick = () => save(
      new Blob([JSON.stringify({ smiles, ...result }, null, 2)], { type: "application/json" }), filename
    );
    $("inspect-results").hidden = false;
  }

  inspector.addEventListener("close", () => {
    if (!inspector.open) resetInspection();
  });
  $("inspect-close").onclick = () => inspector.close();
  for (const btn of inspector.querySelectorAll(".inspect-ph-preset")) {
    btn.onclick = () => {
      if (inspectIneligible) return;
      $("ph-min").value = btn.dataset.phMin;
      $("ph-max").value = btn.dataset.phMax;
      syncPhPresets();
      $("inspect-form").requestSubmit();
    };
  }
  $("inspect-form").oninput = () => {
    if (inspectIneligible) return;
    if (inspection) {
      inspection.abort();
      inspection = null;
      $("inspect-run").disabled = false;
    }
    syncPhPresets();
    setInspectorPhInvalid(false);
    if (!$("inspect-results").hidden && lastInspectMeta) {
      const ph_min = $("ph-min").valueAsNumber;
      const ph_max = $("ph-max").valueAsNumber;
      const changed = ph_min !== lastInspectMeta.ph_min || ph_max !== lastInspectMeta.ph_max;
      setInspectStale(changed);
      if (changed) {
        setInspectStatus(
          t(
            `当前显示 pH ${lastInspectMeta.ph_min}–${lastInspectMeta.ph_max} 的结果（pH 范围已更改，请重新计算）`,
            `Showing pH ${lastInspectMeta.ph_min}–${lastInspectMeta.ph_max} results (pH changed — click Calculate to update)`
          ),
          { stale: true }
        );
      } else {
        setInspectStatus(lastInspectMeta.formula + " · pH " + lastInspectMeta.ph_min + " – " + lastInspectMeta.ph_max);
      }
    }
  };
  $("inspect-form").onsubmit = async event => {
    event.preventDefault();
    if (inspectIneligible) return;
    const ph_min = $("ph-min").valueAsNumber, ph_max = $("ph-max").valueAsNumber;
    if (ph_min > ph_max) {
      resetInspection();
      setInspectorPhInvalid(true);
      setInspectorStatus(t("最低 pH 不能超过最高 pH。", "Min pH must not exceed max pH."), true);
      $("ph-min").focus();
      return;
    }
    setInspectorPhInvalid(false);
    inspection?.abort();
    inspection = null;
    syncPhPresets();
    const smiles = inspectedSmiles;
    const cacheKey = inspectCacheKey(smiles, ph_min, ph_max);
    const cached = getCachedInspection(cacheKey);
    if (cached) {
      renderInspectionResult(smiles, ph_min, ph_max, cached);
      return;
    }
    const controller = new AbortController();
    inspection = controller;
    const runBtn = $("inspect-run");
    const info = $("inspect-status");
    const activeBeforeSubmit = document.activeElement;
    const startedInStatus = Boolean(
      info && activeBeforeSubmit && activeBeforeSubmit !== info && info.contains(activeBeforeSubmit)
    );
    const focusIntent =
      runBtn && window.ZaoFocus && typeof window.ZaoFocus.captureFocusIntent === "function"
        ? window.ZaoFocus.captureFocusIntent(runBtn, inspector)
        : null;
    if (focusIntent && startedInStatus) {
      focusIntent.hadFocus = true;
    }
    setDisabled(runBtn, true, { fallbacks: [$("ph-min"), $("inspect-close")], container: inspector });
    const activeAfterDisable = document.activeElement;
    let handoffEl =
      runBtn &&
      activeAfterDisable &&
      activeAfterDisable !== runBtn &&
      activeAfterDisable !== document.body &&
      activeAfterDisable !== document.documentElement
        ? activeAfterDisable
        : null;
    if (!$("inspect-results").hidden && lastInspectMeta) {
      setInspectStale(ph_min !== lastInspectMeta.ph_min || ph_max !== lastInspectMeta.ph_max);
    }
    setInspectorStatus(t("正在本机计算…", "Calculating locally…"));
    if (startedInStatus) {
      const activeAfterStatus = document.activeElement;
      handoffEl =
        activeAfterStatus &&
        activeAfterStatus !== runBtn &&
        activeAfterStatus !== document.body &&
        activeAfterStatus !== document.documentElement
          ? activeAfterStatus
          : null;
    }
    try {
      const result = await request("studio/inspect", { smiles, ph_min, ph_max }, {}, false, controller.signal);
      if (controller.signal.aborted || !inspector.open || smiles !== inspectedSmiles || inspection !== controller) return;
      setCachedInspection(cacheKey, result);
      renderInspectionResult(smiles, ph_min, ph_max, result);
    } catch (error) {
      if (controller.signal.aborted || !inspector.open || smiles !== inspectedSmiles || inspection !== controller) return;
      const retryable = error?.httpStatus === 429 || error?.httpStatus === 408;
      showInspectError(error.message || t("本机计算失败。", "Local calculation failed."), retryable);
    } finally {
      if (inspection === controller) {
        inspection = null;
        if (!inspectIneligible) setDisabled(runBtn, false);
        if (!inspectIneligible && inspector.open && ((focusIntent && focusIntent.hadFocus) || startedInStatus)) {
          const activeNow = document.activeElement;
          const activeIsBody = !activeNow || activeNow === document.body || activeNow === document.documentElement;
          const stillOnHandoff = Boolean(handoffEl && activeNow === handoffEl);
          if (activeIsBody || stillOnHandoff) {
            if (focusIntent && window.ZaoFocus && typeof window.ZaoFocus.restoreFocusFromIntent === "function") {
              window.ZaoFocus.restoreFocusFromIntent(focusIntent, {
                preferredEl: runBtn,
                container: inspector,
                fallbackEl: $("inspect-close") || $("ph-min"),
                force: true,
              });
            } else {
              focusElement(runBtn);
            }
          }
        }
      }
    }
  };
  function openInspector(r) {
    inspectIneligible = false;
    resetInspection();
    inspectedSmiles = r.canonical;
    inspectedRow = { index: r.index, name: r.name, canonical: r.canonical, smiles: r.smiles };
    $("inspect-name").textContent = [r.name, r.canonical].filter(Boolean).join(" · ");
    const reason = inspectIneligibilityReason(r);
    inspectIneligible = Boolean(reason);
    syncPhPresets();
    inspector.showModal();
    inspector.scrollTop = 0;
    setInspectorControlsDisabled(inspectIneligible);
    if (inspectIneligible) {
      setInspectorStatus(reason, true);
      attachInspectRemediation(r, reason);
      return;
    }
    $("inspect-form").requestSubmit();
  }
  $("inspect").onclick = () => {
    const current = state.rows[state.active];
    if (current?.valid && !state.busy) openInspector(current);
  };

  function syncDetailControls() {
    const r = state.rows[state.active];
    const detailTools = $("reference")?.closest(".tools");
    const detailBusyFallbacks = [$("btn-theme-toggle"), $("close")].filter(Boolean);
    setDisabled($("edit"), state.busy || !r, {
      fallbacks: [$("rename"), $("view"), ...detailBusyFallbacks].filter(Boolean),
      container: detailTools,
    });
    if ($("rename")) {
      setDisabled($("rename"), state.busy || !r, {
        fallbacks: [$("edit"), $("view"), ...detailBusyFallbacks].filter(Boolean),
        container: detailTools,
      });
    }
    if ($("delete-row")) {
      setDisabled($("delete-row"), state.busy || !r, {
        fallbacks: [$("undo"), $("draw"), ...detailBusyFallbacks].filter(Boolean),
        container: $("studio"),
      });
    }
    setDisabled($("view"), state.busy || !r?.valid, {
      fallbacks: [$("edit"), $("rename"), ...detailBusyFallbacks].filter(Boolean),
      container: detailTools,
    });
    setDisabled($("inspect"), state.busy || !r?.valid, {
      fallbacks: [$("view"), $("edit"), ...detailBusyFallbacks].filter(Boolean),
      container: detailTools,
    });
    setDisabled($("quantum"), state.busy || !r?.valid, {
      fallbacks: [$("view"), $("edit"), ...detailBusyFallbacks].filter(Boolean),
      container: detailTools,
    });
    const canPivotLibrary = Boolean(state.library && r?.valid && Number.isInteger(r.library_index) && r.index !== state.ref);
    const canSetLocalRef = Boolean(!state.library && r?.valid && wasm && r.index !== state.ref);
    setDisabled($("reference"), state.busy || !(canPivotLibrary || canSetLocalRef), {
      fallbacks: [$("view"), $("edit"), ...detailBusyFallbacks].filter(Boolean),
      container: detailTools,
    });
    for (const id of ["standardize-wavelens", "neutralize-charge", "keep-largest-fragment"]) {
      const btn = $(id);
      if (btn) {
        setDisabled(btn, state.busy, {
          fallbacks: [$("quantum"), $("edit"), ...detailBusyFallbacks].filter(Boolean),
          container: $("notice")?.closest(".detail") || $("studio"),
        });
      }
    }
    const hasValid = state.rows.some(row => row.valid);
    for (const id of ["triage-wavelens-diverse", "triage-druglike-lead"]) {
      const btn = $(id);
      if (btn) btn.disabled = state.busy || !hasValid;
    }
  }

  function renderDetail() {
    closeMpoBreakdownPopover();
    closeRenameForm();
    const stringsEl = $("strings");
    const activeStringBtn = document.activeElement?.closest?.("#strings [data-string-action]");
    const activeStringAction = activeStringBtn ? activeStringBtn.dataset.stringAction : "";
    const activeStringIndex = activeStringBtn
      ? Array.from(stringsEl.querySelectorAll("[data-string-action]")).indexOf(activeStringBtn)
      : -1;
    const r = state.rows[state.active];
    $("name").textContent = r?.name || t("没有匹配的分子","No matching molecules");
    $("counter").textContent = r ? "#" + (r.index + 1) : "";
    for (const id of ["strings","picture","stats","notice"]) $(id).replaceChildren();
    clearDrawLoading();
    syncDetailControls();
    const qmIssues = r?.valid ? wavelensIssues(r) : [];
    const quantumBtn = $("quantum");
    if (quantumBtn) {
      const hasQmIssues = qmIssues.length > 0;
      quantumBtn.classList.toggle("has-warning", hasQmIssues);
      quantumBtn.textContent = hasQmIssues ? t("⚠ 波函数分析", "⚠ WaveLens") : t("波函数分析", "WaveLens");
      quantumBtn.title = hasQmIssues
        ? t(
            `可能未通过 WaveLens 预检：${formatWavelensIssues(qmIssues)}（仍可点击查看预检详情）`,
            `May fail WaveLens preflight: ${formatWavelensIssues(qmIssues)} (click to inspect preflight)`
          )
        : t("发送至 WaveLens 进行波函数分析", "Open in WaveLens for wavefunction analysis");
    }
    if (!r) {
      abortDraw();
      restoreStringActionFocus(activeStringAction, activeStringIndex);
      return;
    }
    function identifier(label, value, extraActions = [], key = "") {
      if (!value) return;
      const group = node("div", null, extraActions.length ? "string-row-actions" : "");
      const copy = action(t("复制","Copy"),async () => {
        try { await navigator.clipboard.writeText(value); status(t("已复制 ","Copied ") + label); }
        catch { status(t("请选中文字手动复制。","Select the text to copy manually."),true); }
      });
      copy.setAttribute("aria-label", t("复制 ","Copy ") + label);
      if (key) copy.dataset.stringAction = "copy-" + key;
      if (extraActions.length) {
        const actions = node("span", null, "string-actions");
        actions.append(...extraActions, copy);
        group.append(node("small",label),node("code",value),actions);
      } else {
        group.append(node("small",label),node("code",value),copy);
      }
      $("strings").append(group);
    }
    if (!r.valid) {
      abortDraw();
      $("picture").textContent = r.error;
      identifier("SMILES", r.smiles, [], "smiles");
      restoreStringActionFocus(activeStringAction, activeStringIndex);
      return;
    }
    requestRowDraw(r);
    const noticeParts = [...nonQmTags(r), ...r.alerts];
    if (qmIssues.length) {
      noticeParts.push(t("WaveLens 预检受限：", "WaveLens: ") + formatWavelensIssues(qmIssues));
    }
    const noticeEl = $("notice");
    if (noticeParts.length) {
      noticeEl.append(node("span", noticeParts.join(" · "), "notice-text"));
      if (qmIssues.includes("disconnected")) {
        const stdBtn = action(t("为 WaveLens 标准化", "Standardize for WaveLens"), () => {
          if (state.busy) return;
          standardizeRows([r.index], { stripSalts: true, neutralize: true });
        });
        stdBtn.id = "standardize-wavelens";
        stdBtn.className = "notice-action-btn";
        stdBtn.disabled = state.busy;
        noticeEl.append(stdBtn);
        const stripBtn = action(t("保留最大片段", "Keep largest fragment"), () => {
          if (state.busy) return;
          stripCounterions([r.index]);
        });
        stripBtn.id = "keep-largest-fragment";
        stripBtn.className = "notice-action-btn";
        stripBtn.disabled = state.busy;
        noticeEl.append(stripBtn);
      } else if (qmIssues.includes("non_neutral")) {
        const neutBtn = action(t("电中性化", "Neutralize charge"), () => {
          if (state.busy) return;
          standardizeRows([r.index], { stripSalts: false, neutralize: true });
        });
        neutBtn.id = "neutralize-charge";
        neutBtn.className = "notice-action-btn";
        neutBtn.disabled = state.busy;
        noticeEl.append(neutBtn);
      }
    }
    const refRow = state.ref != null && state.ref !== r.index && state.rows[state.ref]?.valid ? state.rows[state.ref] : null;
    function appendStat(label, text, val = null, refVal = null, digits = 2, contentNode = null) {
      const pair = node("div");
      const dd = contentNode ? node("dd") : node("dd", text);
      if (contentNode) dd.append(contentNode);
      if (refRow && Number.isFinite(val) && Number.isFinite(refVal)) {
        const deltaEl = makeDeltaSpan(val, refVal, digits, "stat-delta");
        if (deltaEl) dd.append(deltaEl);
      }
      pair.append(node("dt", label), dd);
      $("stats").append(pair);
    }
    for (const [label, text, val, refVal, digits, contentNode] of [
      [t("分子式","Formula"), r.formula],
      ["MW", num(r.mw), r.mw, refRow?.mw, 2],
      ["cLogP", num(r.logp), r.logp, refRow?.logp, 2],
      ["TPSA / Å²", num(r.tpsa), r.tpsa, refRow?.tpsa, 2],
      ["HBD / HBA", r.hbd + " / " + r.hba],
      ["QED", num(r.qed, 3), r.qed, refRow?.qed, 3],
      [t("综合分","MPO"), Number.isFinite(r.mpo_score) ? r.mpo_score + " / 100" : "—", null, null, 0, createMpoScoreButton(r, r.mpo_score + " / 100")],
      ["Fsp³", num(r.fsp3, 3), r.fsp3, refRow?.fsp3, 3],
      [axes.rotors, r.rotors, r.rotors, refRow?.rotors, 0],
      [t("形式电荷","Formal charge"), r.charge, r.charge, refRow?.charge, 0],
      [t("精确质量 / Da","Exact mass / Da"), num(r.exact_mass, 4), r.exact_mass, refRow?.exact_mass, 4],
      [axes.heavy_atoms, r.heavy_atoms, r.heavy_atoms, refRow?.heavy_atoms, 0],
      ["Tanimoto", num(r.similarity, 3)],
    ]) {
      appendStat(label, text, val, refVal, digits, contentNode);
    }
    identifier("SMILES", r.canonical, [], "smiles");
    if (Number.isFinite(r.qm_gap)) {
      for (const [key,label] of Object.entries(quantumAxes)) {
        appendStat(label, num(r[key], 4), r[key], refRow?.[key], 4);
      }
      identifier("WaveLens", r.qm_source, [], "wavelens");
    }
    identifier("InChIKey", r.inchikey, [], "inchikey");
    identifier("InChI", r.inchi, [], "inchi");
    if (r.scaffold) {
      const filterScaffold = action(t("筛选骨架","Filter scaffold"), () => {
        state.scaffold = state.scaffold === r.scaffold ? "" : r.scaffold;
        render();
      });
      filterScaffold.dataset.stringAction = "scaffold-filter";
      filterScaffold.setAttribute("aria-label", t("筛选骨架","Filter scaffold"));
      filterScaffold.setAttribute("aria-pressed", String(state.scaffold === r.scaffold));
      const matchScaffold = action(t("SMARTS 匹配","Match SMARTS"), () => rescan(r.scaffold));
      matchScaffold.dataset.stringAction = "scaffold-match";
      matchScaffold.setAttribute("aria-label", t("SMARTS 匹配","Match SMARTS"));
      identifier(t("Murcko 骨架","Murcko scaffold"), r.scaffold, [filterScaffold, matchScaffold], "scaffold");
    }
    if (r.source) identifier(t("数据来源","Source"), r.source + " · " + r.id, [], "source");
    restoreStringActionFocus(activeStringAction, activeStringIndex);
  }
  const CAT_TOKENS = [
    "var(--cat-0)", "var(--cat-1)", "var(--cat-2)", "var(--cat-3)",
    "var(--cat-4)", "var(--cat-5)", "var(--cat-6)", "var(--cat-7)",
  ];
  const CONTINUOUS_COLOR_KEYS = new Set(["qed", "similarity", "mw", "logp", "tpsa", "qm_gap"]);
  function formatSignedDelta(val, refVal, digits = 2) {
    if (!Number.isFinite(val) || !Number.isFinite(refVal)) return null;
    const raw = val - refVal;
    const rounded = Math.abs(raw) < Math.pow(10, -(digits + 1)) ? 0 : raw;
    const sign = rounded > 0 ? "+" : rounded < 0 ? "-" : "+";
    return {
      diff: rounded,
      text: sign + Math.abs(rounded).toFixed(digits),
      cls: rounded > 0 ? "is-pos" : rounded < 0 ? "is-neg" : "is-zero",
    };
  }
  function makeDeltaSpan(val, refVal, digits = 2, baseClass = "stat-delta") {
    const delta = formatSignedDelta(val, refVal, digits);
    if (!delta) return null;
    const span = node("span", delta.text, baseClass + " " + delta.cls);
    span.dataset.delta = delta.text;
    span.title = t("相对参照分子的差值", "Delta vs reference");
    return span;
  }
  function aggregateScaffolds(rows = state.rows) {
    const groups = new Map();
    for (const r of rows) {
      if (!r?.valid || !r.scaffold) continue;
      let g = groups.get(r.scaffold);
      if (!g) {
        g = { scaffold: r.scaffold, count: 0, qedSum: 0, qedCount: 0, simSum: 0, simCount: 0, cleanCount: 0 };
        groups.set(r.scaffold, g);
      }
      g.count += 1;
      if (Number.isFinite(r.qed)) { g.qedSum += r.qed; g.qedCount += 1; }
      if (Number.isFinite(r.similarity)) { g.simSum += r.similarity; g.simCount += 1; }
      if (!r.alerts?.length) g.cleanCount += 1;
    }
    return [...groups.values()]
      .map(g => ({
        scaffold: g.scaffold,
        count: g.count,
        meanQed: g.qedCount ? g.qedSum / g.qedCount : null,
        meanSim: g.simCount ? g.simSum / g.simCount : null,
        cleanCount: g.cleanCount,
      }))
      .sort((a, b) => (b.count - a.count) || a.scaffold.localeCompare(b.scaffold));
  }
  function renderScaffoldStrip() {
    const host = $("scaffold-chips");
    const countEl = $("scaffold-strip-count");
    if (!host || !countEl) return;
    const activeInHost = Boolean(document.activeElement && host.contains(document.activeElement));
    const activeChip = activeInHost
      ? (document.activeElement.closest?.("#scaffold-toggle-all, button[data-scaffold]") || document.activeElement)
      : null;
    const capturedIsToggle = activeChip?.id === "scaffold-toggle-all";
    const capturedScaffold = capturedIsToggle ? "" : (activeChip?.dataset?.scaffold || "");
    const fallbackEl = $("scaffold-strip")?.querySelector(":scope > summary") || $("scaffold-strip");
    const series = aggregateScaffolds(state.rows);
    const validCount = state.rows.filter(r => r.valid).length;
    const acyclicRows = state.rows.filter(r => r.valid && !r.scaffold);
    const acyclicCount = acyclicRows.length;
    const buildAcyclicChip = () => {
      const active = state.scaffold === "__acyclic__";
      const qedVals = acyclicRows.map(r => r.qed).filter(Number.isFinite);
      const simVals = acyclicRows.map(r => r.similarity).filter(Number.isFinite);
      const meanQed = qedVals.length ? qedVals.reduce((a, b) => a + b, 0) / qedVals.length : null;
      const meanSim = simVals.length ? simVals.reduce((a, b) => a + b, 0) / simVals.length : null;
      const cleanCount = acyclicRows.filter(r => !r.alerts?.length).length;
      const chip = action("", () => {
        state.scaffold = state.scaffold === "__acyclic__" ? "" : "__acyclic__";
        render();
      });
      chip.className = "scaffold-chip-acyclic";
      chip.dataset.scaffold = "__acyclic__";
      chip.setAttribute("aria-pressed", String(active));
      const label = t("无环", "Acyclic");
      chip.title = `${label} · n=${acyclicCount} · QED ${num(meanQed, 2)}${meanSim != null ? " · Sim " + num(meanSim, 2) : ""} · ${t("无警报", "Clean")} ${cleanCount}/${acyclicCount}`;
      if (state.colorBy === "scaffold") {
        const dot = node("span", null, "scaffold-chip-dot");
        dot.style.background = "var(--cat-other)";
        dot.setAttribute("aria-hidden", "true");
        chip.append(dot);
      }
      const metaParts = [`n=${acyclicCount}`, `QED ${num(meanQed, 2)}`];
      if (meanSim != null) metaParts.push(`Sim ${num(meanSim, 2)}`);
      metaParts.push(t(`清洁 ${cleanCount}/${acyclicCount}`, `Clean ${cleanCount}/${acyclicCount}`));
      chip.append(
        node("span", label, "scaffold-chip-smiles"),
        node("span", metaParts.join(" · "), "scaffold-chip-meta")
      );
      return chip;
    };
    const applyUpdate = () => {
      if (!series.length) {
        countEl.textContent = validCount
          ? t(`0 种环状骨架（${acyclicCount} 条无环）`, `0 ring scaffolds (${acyclicCount} acyclic)`)
          : "";
        const frag = document.createDocumentFragment();
        frag.append(node("span", t("当前批次没有可聚合的 Murcko 环状骨架。", "No Murcko ring scaffolds in this batch."), "scaffold-empty"));
        if (acyclicCount > 0) frag.append(buildAcyclicChip());
        host.replaceChildren(frag);
        return;
      }
      countEl.textContent = t(
        `${series.length} 种骨架${acyclicCount ? ` · ${acyclicCount} 条无环` : ""}`,
        `${series.length} ${series.length === 1 ? "scaffold" : "scaffolds"}${acyclicCount ? ` · ${acyclicCount} acyclic` : ""}`
      );
      const SCAFFOLD_LIMIT = 12;
      const frag = document.createDocumentFragment();
      let visibleEntries;
      if (state.scaffoldExpanded || series.length <= SCAFFOLD_LIMIT) {
        visibleEntries = series.map((entry, idx) => ({ entry, idx }));
      } else {
        visibleEntries = series.slice(0, SCAFFOLD_LIMIT).map((entry, idx) => ({ entry, idx }));
        if (state.scaffold && state.scaffold !== "__acyclic__" && state.scaffold !== "__other__") {
          const activeIdx = series.findIndex(entry => entry.scaffold === state.scaffold);
          if (activeIdx >= SCAFFOLD_LIMIT) {
            visibleEntries.push({ entry: series[activeIdx], idx: activeIdx });
          }
        }
      }
      visibleEntries.forEach(({ entry, idx }) => {
        const active = state.scaffold === entry.scaffold;
        const chip = action("", () => {
          state.scaffold = state.scaffold === entry.scaffold ? "" : entry.scaffold;
          render();
        });
        chip.className = "scaffold-chip";
        chip.dataset.scaffold = entry.scaffold;
        chip.setAttribute("aria-pressed", String(active));
        chip.title = `${entry.scaffold} · n=${entry.count} · QED ${num(entry.meanQed, 2)}${entry.meanSim != null ? " · Sim " + num(entry.meanSim, 2) : ""} · ${t("无警报", "Clean")} ${entry.cleanCount}/${entry.count}`;
        if (state.colorBy === "scaffold") {
          const dot = node("span", null, "scaffold-chip-dot");
          dot.style.background = idx < CAT_TOKENS.length ? CAT_TOKENS[idx] : "var(--cat-other)";
          dot.setAttribute("aria-hidden", "true");
          chip.append(dot);
        }
        const metaParts = [
          `n=${entry.count}`,
          `QED ${num(entry.meanQed, 2)}`,
        ];
        if (entry.meanSim != null) metaParts.push(`Sim ${num(entry.meanSim, 2)}`);
        metaParts.push(t(`清洁 ${entry.cleanCount}/${entry.count}`, `Clean ${entry.cleanCount}/${entry.count}`));
        chip.append(
          node("span", entry.scaffold, "scaffold-chip-smiles"),
          node("span", metaParts.join(" · "), "scaffold-chip-meta")
        );
        frag.append(chip);
      });
      if (acyclicCount > 0) {
        frag.append(buildAcyclicChip());
      }
      if (series.length > SCAFFOLD_LIMIT) {
        const toggleLabel = state.scaffoldExpanded
          ? t("仅看前 12", "Show top 12")
          : t(`显示全部 (${series.length})`, `Show all (${series.length})`);
        const toggleBtn = action(toggleLabel, () => {
          state.scaffoldExpanded = !state.scaffoldExpanded;
          renderScaffoldStrip();
        });
        toggleBtn.id = "scaffold-toggle-all";
        toggleBtn.className = "filter-chip scaffold-chip-toggle";
        toggleBtn.setAttribute("aria-expanded", String(state.scaffoldExpanded));
        frag.append(toggleBtn);
      }
      host.replaceChildren(frag);
    };
    if (activeChip && window.ZaoFocus && typeof window.ZaoFocus.preserveFocusAcrossUpdate === "function") {
      window.ZaoFocus.preserveFocusAcrossUpdate(applyUpdate, {
        triggerEl: activeChip,
        container: host,
        fallbackEl,
        resolveTarget: () => {
          if (capturedIsToggle) return $("scaffold-toggle-all");
          if (capturedScaffold) {
            return host.querySelector(`button[data-scaffold="${CSS.escape(capturedScaffold)}"]`)
              || $("scaffold-toggle-all");
          }
          return null;
        },
      });
    } else {
      applyUpdate();
    }
  }
  function colorByOptions() {
    const hasQm = state.rows.some(r => Number.isFinite(r.qm_gap));
    const opts = [
      ["state", t("默认状态", "Default state")],
      ["qed", "QED"],
      ...((wasm || state.library) ? [["similarity", "Tanimoto"]] : []),
      ["mw", "MW"],
      ["logp", "cLogP"],
      ["tpsa", "TPSA"],
      ...(hasQm ? [["qm_gap", "Δε / eV"]] : []),
      ["scaffold", t("Murcko 骨架", "Murcko scaffold")],
      ["lipinski", t("五规则违背", "Ro5 violations")],
      ["alerts", t("PAINS 提醒", "PAINS alerts")],
    ];
    return opts;
  }
  function colorOptionLabel(key) {
    const found = colorByOptions().find(([k]) => k === key);
    return found ? found[1] : key;
  }
  function syncColorByOptions() {
    const el = $("color-by");
    if (!el) return;
    const opts = colorByOptions();
    el.replaceChildren(...opts.map(([k, label]) => new Option(label, k)));
    if (!opts.some(([k]) => k === state.colorBy)) state.colorBy = "state";
    el.value = state.colorBy;
  }
  function buildColorScale(mode, rows) {
    if (!mode || mode === "state") {
      return { mode: "state", kind: "state", colorFor: () => "", labelFor: () => "" };
    }
    if (CONTINUOUS_COLOR_KEYS.has(mode)) {
      const vals = rows.map(r => r[mode]).filter(Number.isFinite);
      const min = vals.length ? Math.min(...vals) : 0;
      const max = vals.length ? Math.max(...vals) : 1;
      const digits = (mode === "qed" || mode === "similarity") ? 3 : mode === "qm_gap" ? 2 : 1;
      const hasMissing = rows.some(r => !Number.isFinite(r[mode]));
      return {
        mode,
        kind: "continuous",
        label: colorOptionLabel(mode),
        min,
        max,
        digits,
        hasValues: vals.length > 0,
        hasMissing,
        colorFor(r) {
          const v = r?.[mode];
          if (!Number.isFinite(v)) return "var(--cat-other)";
          const u = max === min ? 0.5 : (v - min) / (max - min);
          const pct = Math.round(Math.max(0, Math.min(1, u)) * 100);
          return `color-mix(in srgb, var(--heat-hi) ${pct}%, var(--heat-lo))`;
        },
        labelFor(r) {
          return `${colorOptionLabel(mode)} ${num(r?.[mode], digits)}`;
        },
      };
    }
    if (mode === "scaffold") {
      const series = aggregateScaffolds(state.rows);
      const top = series.slice(0, CAT_TOKENS.length);
      const map = new Map(top.map((entry, idx) => [entry.scaffold, CAT_TOKENS[idx]]));
      const items = top.map((entry, idx) => ({
        key: entry.scaffold,
        label: entry.scaffold.length > 18 ? entry.scaffold.slice(0, 17) + "…" : entry.scaffold,
        fullLabel: entry.scaffold,
        color: CAT_TOKENS[idx],
        count: rows.filter(r => r.scaffold === entry.scaffold).length,
        pressed: state.scaffold === entry.scaffold,
        onClick() {
          state.scaffold = state.scaffold === entry.scaffold ? "" : entry.scaffold;
          render();
        },
      }));
      const otherCount = rows.filter(r => !r.scaffold || !map.has(r.scaffold)).length;
      if (otherCount > 0 || state.scaffold === "__other__") {
        items.push({
          key: "__other__",
          label: t("其他 / 无环", "Other / Acyclic"),
          fullLabel: t("其他或无环分子", "Other or acyclic molecules"),
          color: "var(--cat-other)",
          count: otherCount,
          pressed: state.scaffold === "__other__",
          onClick() {
            state.scaffold = state.scaffold === "__other__" ? "" : "__other__";
            render();
          },
        });
      }
      return {
        mode,
        kind: "categorical",
        label: colorOptionLabel(mode),
        items,
        colorFor(r) {
          return (r?.scaffold && map.get(r.scaffold)) || "var(--cat-other)";
        },
        labelFor(r) {
          return t("骨架 ", "Scaffold ") + (r?.scaffold || t("无环", "Acyclic"));
        },
      };
    }
    if (mode === "lipinski") {
      const bucket = r => !r?.valid ? -1 : r.lipinski_violations === 0 ? 0 : r.lipinski_violations === 1 ? 1 : 2;
      const defs = [
        { code: 0, label: t("0 违背", "0 Ro5"), color: "var(--cat-5)" },
        { code: 1, label: t("1 违背", "1 Ro5"), color: "var(--cat-3)" },
        { code: 2, label: t("2+ 违背", "2+ Ro5"), color: "var(--cat-7)" },
      ];
      const items = defs.map(d => ({
        key: "ro5-" + d.code,
        label: d.label,
        fullLabel: d.label,
        color: d.color,
        count: rows.filter(r => bucket(r) === d.code).length,
        pressed: d.code === 0
          ? (state.lipinskiFilter === 0 || Boolean($("passes")?.checked))
          : state.lipinskiFilter === d.code,
        onClick() {
          if (d.code === 0) {
            const next = !(state.lipinskiFilter === 0 || Boolean($("passes")?.checked));
            $("passes").checked = next;
            state.lipinskiFilter = next ? 0 : null;
          } else {
            const next = state.lipinskiFilter === d.code ? null : d.code;
            state.lipinskiFilter = next;
            if (next != null) $("passes").checked = false;
          }
          render();
        },
      }));
      return {
        mode,
        kind: "categorical",
        label: colorOptionLabel(mode),
        items,
        colorFor(r) {
          const b = bucket(r);
          return b === 0 ? "var(--cat-5)" : b === 1 ? "var(--cat-3)" : b === 2 ? "var(--cat-7)" : "var(--cat-other)";
        },
        labelFor(r) {
          return `Ro5 ×${r?.lipinski_violations ?? "—"}`;
        },
      };
    }
    if (mode === "alerts") {
      const hasAlerts = r => Boolean(r?.alerts?.length);
      const items = [
        {
          key: "pains-clean",
          label: t("无 PAINS", "Clean"),
          fullLabel: t("无 PAINS 提醒", "No PAINS alerts"),
          color: "var(--cat-2)",
          count: rows.filter(r => !hasAlerts(r)).length,
          pressed: state.painsFilter === "clean" || Boolean($("clean")?.checked),
          onClick() {
            const next = !(state.painsFilter === "clean" || Boolean($("clean")?.checked));
            $("clean").checked = next;
            state.painsFilter = next ? "clean" : null;
            render();
          },
        },
        {
          key: "pains-flagged",
          label: t("含 PAINS", "PAINS"),
          fullLabel: t("含 PAINS 提醒", "Has PAINS alerts"),
          color: "var(--cat-7)",
          count: rows.filter(hasAlerts).length,
          pressed: state.painsFilter === "flagged",
          onClick() {
            const next = state.painsFilter === "flagged" ? null : "flagged";
            state.painsFilter = next;
            if (next != null) $("clean").checked = false;
            render();
          },
        },
      ];
      return {
        mode,
        kind: "categorical",
        label: colorOptionLabel(mode),
        items,
        colorFor(r) {
          return hasAlerts(r) ? "var(--cat-7)" : "var(--cat-2)";
        },
        labelFor(r) {
          return hasAlerts(r) ? `PAINS (${r.alerts.length})` : t("无 PAINS", "PAINS: Clean");
        },
      };
    }
    return { mode: "state", kind: "state", colorFor: () => "", labelFor: () => "" };
  }
  function renderColorLegend(scale) {
    const host = $("plot-color-legend");
    if (!host) return;
    if (!scale || scale.kind === "state") {
      setHidden(host, true, { useAttribute: true, fallbacks: [$("color-by"), $("plot")] });
      host.replaceChildren();
      return;
    }
    const activeInHost = Boolean(document.activeElement && host.contains(document.activeElement));
    const activeBtn = activeInHost
      ? (document.activeElement.closest?.(".legend-cat-btn") || document.activeElement)
      : null;
    const capturedKey = activeBtn?.dataset?.legendKey || "";
    const applyUpdate = () => {
      setHidden(host, false, { useAttribute: true });
      const frag = document.createDocumentFragment();
      frag.append(node("span", scale.label + ":", "color-scale-label"));
      if (scale.kind === "continuous") {
        if (scale.hasValues) {
          frag.append(
            node("span", num(scale.min, scale.digits), "color-scale-num"),
            node("span", null, "color-scale-bar"),
            node("span", num(scale.max, scale.digits), "color-scale-num")
          );
        } else {
          frag.append(node("span", t("无数值", "N/A"), "color-scale-num"));
        }
        if (scale.hasMissing) {
          const naDot = node("span", null, "color-cat-dot");
          naDot.style.background = "var(--cat-other)";
          naDot.setAttribute("aria-hidden", "true");
          const naWrap = node("span", null, "legend-item");
          naWrap.append(naDot, node("span", t("缺失", "N/A")));
          frag.append(naWrap);
        }
      } else if (scale.kind === "categorical") {
        for (const item of scale.items) {
          const btn = action("", item.onClick);
          btn.className = "legend-cat-btn";
          btn.dataset.legendKey = item.key;
          if (typeof item.pressed === "boolean") {
            btn.setAttribute("aria-pressed", String(item.pressed));
          }
          btn.title = `${item.fullLabel} (${item.count})`;
          const dot = node("span", null, "color-cat-dot");
          dot.style.background = item.color;
          dot.setAttribute("aria-hidden", "true");
          btn.append(dot, node("span", `${item.label} (${item.count})`));
          frag.append(btn);
        }
      }
      host.replaceChildren(frag);
    };
    if (activeBtn && window.ZaoFocus && typeof window.ZaoFocus.preserveFocusAcrossUpdate === "function") {
      window.ZaoFocus.preserveFocusAcrossUpdate(applyUpdate, {
        triggerEl: activeBtn,
        container: host,
        fallbackEl: $("color-by") || $("plot"),
        resolveTarget: () => (
          capturedKey
            ? host.querySelector(`.legend-cat-btn[data-legend-key="${CSS.escape(capturedKey)}"]`)
            : null
        ),
      });
    } else {
      applyUpdate();
    }
  }
  function abortHoverDraw() {
    if (hoverDrawTimer != null) {
      clearTimeout(hoverDrawTimer);
      hoverDrawTimer = null;
    }
    hoverDrawController?.abort();
    hoverDrawController = null;
    hoverDrawSeq += 1;
  }
  function cancelHoverHide() {
    if (hoverHideTimer != null) {
      clearTimeout(hoverHideTimer);
      hoverHideTimer = null;
    }
  }
  function removeHoverEscapeListener() {
    if (hoverEscapeController) {
      hoverEscapeController.abort();
      hoverEscapeController = null;
    }
  }
  function clearHoverDescribedBy() {
    if (hoverDescribedMarker) {
      hoverDescribedMarker.removeAttribute("aria-describedby");
      hoverDescribedMarker = null;
    }
  }
  function hasFocusedPlotMarker() {
    const active = document.activeElement;
    return Boolean(active && $("plot")?.contains(active) && active.closest?.(".plot-point[data-index]"));
  }
  function scheduleHoverHide() {
    cancelHoverHide();
    hoverHideTimer = setTimeout(() => {
      hoverHideTimer = null;
      if (!hoverCardHovered && !hasFocusedPlotMarker()) hideHoverCard();
    }, 150);
  }
  function ensureHoverCard() {
    let card = $("plot-hover-card");
    if (!card) {
      card = node("div");
      card.id = "plot-hover-card";
      card.setAttribute("role", "tooltip");
      card.hidden = true;
      card.addEventListener("pointerenter", () => {
        hoverCardHovered = true;
        cancelHoverHide();
      });
      card.addEventListener("pointerleave", () => {
        hoverCardHovered = false;
        if (!hasFocusedPlotMarker()) scheduleHoverHide();
      });
    }
    return card;
  }
  function hideHoverCard() {
    cancelHoverHide();
    removeHoverEscapeListener();
    hoverCardHovered = false;
    abortHoverDraw();
    clearHoverDescribedBy();
    hoverActiveIndex = null;
    const card = $("plot-hover-card");
    if (card) card.hidden = true;
  }
  function showHoverCard(index) {
    const entry = plotMarkers.get(index);
    const r = state.rows[index];
    const host = $("plot");
    if (!entry || !r?.valid || !host) {
      hideHoverCard();
      return;
    }
    cancelHoverHide();
    if (hoverActiveIndex === index && !$("plot-hover-card")?.hidden) {
      if (hoverDescribedMarker !== entry.el) {
        clearHoverDescribedBy();
        entry.el.setAttribute("aria-describedby", "plot-hover-card");
        hoverDescribedMarker = entry.el;
      }
      return;
    }
    abortHoverDraw();
    clearHoverDescribedBy();
    hoverActiveIndex = index;
    const card = ensureHoverCard();
    if (card.parentElement !== host) host.append(card);
    const x = plotAxes.x || $("axis-x").value;
    const y = plotAxes.y || $("axis-y").value;
    const refRow = state.ref != null && state.ref !== index && state.rows[state.ref]?.valid ? state.rows[state.ref] : null;
    const thumb = node("div", null, "hover-thumb");
    const cacheKey = r.canonical + "\0" + state.smarts;
    const cachedSvg = getCachedSvg(cacheKey);
    if (cachedSvg) {
      const img = node("img");
      img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(cachedSvg);
      img.alt = "";
      thumb.append(img);
    } else if (state.busy) {
      thumb.textContent = t("任务进行中…", "Busy…");
    } else {
      thumb.textContent = t("加载结构…", "Loading…");
      const seq = hoverDrawSeq;
      hoverDrawTimer = setTimeout(() => {
        hoverDrawTimer = null;
        if (seq !== hoverDrawSeq || hoverActiveIndex !== index) return;
        if (state.busy) {
          thumb.textContent = t("任务进行中…", "Busy…");
          return;
        }
        const controller = new AbortController();
        hoverDrawController = controller;
        fetchDrawSvg(r.canonical, state.smarts, controller.signal, {
          allowRetry: true,
          onRetry() {
            if (seq !== hoverDrawSeq || hoverActiveIndex !== index) return;
            thumb.textContent = t("繁忙重试中…", "Busy, retrying…");
          },
        }).then(svg => {
          if (seq !== hoverDrawSeq || hoverActiveIndex !== index) return;
          hoverDrawController = null;
          if (svg) {
            setCachedSvg(cacheKey, svg);
            const img = node("img");
            img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
            img.alt = "";
            thumb.replaceChildren(img);
          } else {
            thumb.textContent = t("无结构图", "No preview");
          }
        }).catch(err => {
          if (err?.name === "AbortError" || seq !== hoverDrawSeq) return;
          hoverDrawController = null;
          thumb.textContent = (err?.httpStatus === 429 || err?.httpStatus === 503)
            ? t("服务繁忙，稍后重试", "Server busy")
            : t("无结构图", "No preview");
        });
      }, 180);
    }
    const meta = node("div", null, "hover-meta");
    const nameEl = node("div", (index === state.ref ? "◆ " : "") + r.name, "hover-name");
    meta.append(nameEl);
    const axisDigits = key => (key === "qed" || key === "similarity" || key === "cosine" || key === "fsp3") ? 3 : 2;
    const addMetricRow = (label, key) => {
      const row = node("div", `${label}: ${num(r[key], axisDigits(key))}`, "hover-row");
      if (refRow && Number.isFinite(r[key]) && Number.isFinite(refRow[key])) {
        const deltaEl = makeDeltaSpan(r[key], refRow[key], axisDigits(key), "hover-delta");
        if (deltaEl) row.append(deltaEl);
      }
      meta.append(row);
    };
    addMetricRow(axes[x] || x, x);
    if (y !== x) addMetricRow(axes[y] || y, y);
    if (currentColorScale && currentColorScale.kind !== "state") {
      if (currentColorScale.kind === "continuous" && currentColorScale.mode !== x && currentColorScale.mode !== y) {
        addMetricRow(currentColorScale.label, currentColorScale.mode);
      } else if (currentColorScale.kind === "categorical") {
        meta.append(node("div", currentColorScale.labelFor(r), "hover-row"));
      }
    }
    card.replaceChildren(thumb, meta);
    card.hidden = false;
    entry.el.setAttribute("aria-describedby", "plot-hover-card");
    hoverDescribedMarker = entry.el;
    if (!hoverEscapeController) {
      hoverEscapeController = new AbortController();
      document.addEventListener("keydown", e => {
        if (e.defaultPrevented || e.key !== "Escape") return;
        if (document.querySelector("dialog[open]")) return;
        if ($("plot-hover-card")?.hidden) return;
        e.preventDefault();
        e.stopPropagation();
        hideHoverCard();
      }, { signal: hoverEscapeController.signal });
    }
    const w = host.clientWidth;
    const h = host.clientHeight;
    const cardW = card.offsetWidth;
    const cardH = card.offsetHeight;
    const pad = 6;
    let left = entry.cx + 12;
    if (left + cardW > w - pad) left = entry.cx - cardW - 12;
    left = Math.max(pad, Math.min(left, Math.max(pad, w - cardW - pad)));
    let top = entry.cy - cardH / 2;
    top = Math.max(pad, Math.min(top, Math.max(pad, h - cardH - pad)));
    card.style.left = Math.round(left) + "px";
    card.style.top = Math.round(top) + "px";
  }
  function svgNode(tag, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, val] of Object.entries(attrs)) el.setAttribute(key, val);
    return el;
  }
  function createPlotMarker(mkNode, cx, cy, { active, isRef, isChosen }) {
    if (isRef) {
      const d = active ? 8.5 : 7;
      return mkNode("polygon", {
        points: `${cx},${cy - d} ${cx + d},${cy} ${cx},${cy + d} ${cx - d},${cy}`,
        "data-shape": "diamond",
      });
    }
    if (isChosen) {
      const s = active ? 6.5 : 5;
      return mkNode("rect", {
        x: cx - s, y: cy - s, width: s * 2, height: s * 2, rx: 1.2,
        "data-shape": "square",
      });
    }
    return mkNode("circle", { cx, cy, r: active ? 7 : 5.5, "data-shape": "circle" });
  }
  function updateMarkerGeometry(marker, cx, cy, shape, active) {
    if (shape === "diamond") {
      const d = active ? 8.5 : 7;
      marker.setAttribute("points", `${cx},${cy - d} ${cx + d},${cy} ${cx},${cy + d} ${cx - d},${cy}`);
    } else if (shape === "square") {
      const s = active ? 6.5 : 5;
      marker.setAttribute("x", cx - s);
      marker.setAttribute("y", cy - s);
      marker.setAttribute("width", s * 2);
      marker.setAttribute("height", s * 2);
    } else {
      marker.setAttribute("r", active ? "7" : "5.5");
    }
  }
  function configurePlotMarker(marker, i, { x, y, isChosen, isRef, isActive, isTabTarget }) {
    const r = state.rows[i];
    marker.classList.add("plot-point");
    marker.classList.toggle("chosen", isChosen);
    marker.classList.toggle("ref", isRef);
    marker.classList.toggle("active", isActive);
    if (currentColorScale && currentColorScale.kind !== "state") {
      marker.style.fill = currentColorScale.colorFor(r);
      marker.dataset.colorEncoded = "true";
    } else {
      marker.style.fill = "";
      delete marker.dataset.colorEncoded;
    }
    marker.setAttribute("data-index", String(i));
    marker.setAttribute("role", "button");
    marker.setAttribute("tabindex", isTabTarget ? "0" : "-1");
    marker.setAttribute("aria-pressed", String(isChosen));
    const states = [isRef ? t("参照", "Reference") : t("候选", "Candidate")];
    if (isChosen) states.push(t("已选", "Selected"));
    const colorSuffix = currentColorScale && currentColorScale.kind !== "state"
      ? " · " + currentColorScale.labelFor(r)
      : "";
    const labelText = r.name + " · " + axes[x] + " " + num(r[x],3) + " · " + axes[y] + " " + num(r[y],3) + " · " + states.join(", ") + colorSuffix;
    marker.setAttribute("aria-label", labelText);
  }
  function plot() {
    if (plotResizeFrame) {
      cancelAnimationFrame(plotResizeFrame);
      plotResizeFrame = 0;
    }
    hideHoverCard();
    const host = $("plot");
    const prevFocused = document.activeElement?.closest?.("#plot [data-index]");
    const restoreIndex = prevFocused ? Number(prevFocused.dataset.index) : null;
    const w = host.clientWidth, h = host.clientHeight;
    lastPlotWidth = w;
    lastPlotHeight = h;
    plotMarkers.clear();
    const x = $("axis-x").value, y = $("axis-y").value;
    plotAxes = { x, y };
    const valid = state.visible.filter(r => Number.isFinite(r[x]) && Number.isFinite(r[y]));
    currentColorScale = buildColorScale(state.colorBy, valid);
    host.classList.toggle("color-encoded", currentColorScale.kind !== "state");
    renderColorLegend(currentColorScale);
    host.replaceChildren();
    if (!valid.length || !w || !h) return;
    const svg = svgNode("svg", {
      viewBox: "0 0 " + w + " " + h,
      role: "group",
      "aria-roledescription": t("散点图", "scatter plot"),
      "aria-label": axes[x] + " × " + axes[y],
      "aria-describedby": "plot-legend",
    });
    host.append(svg, ensureHoverCard());
    function axis(key, horizontal) {
      const values = valid.map(r => r[key]);
      const min = Math.min(...values), max = Math.max(...values);
      const pad = Math.max((max-min)*.08, max === min ? .5 : .001);
      const span = max-min+2*pad, low = min-pad, high = low + span;
      const scale = v => horizontal ? 58+(w-86)*(v-low)/span : h-30-(h-48)*(v-low)/span;
      const steps = horizontal && w<440 ? 2 : 4;
      for (let i=0;i<=steps;i++) {
        const value=low+span*i/steps, a=scale(value);
        svg.append(svgNode("line",horizontal
          ? {x1:a,x2:a,y1:18,y2:h-30,"aria-hidden":"true"}
          : {x1:58,x2:w-28,y1:a,y2:a,"aria-hidden":"true"}));
        const label = svgNode("text",horizontal
          ? {x:a,y:h-8,"text-anchor":"middle","aria-hidden":"true"}
          : {x:50,y:a+4,"text-anchor":"end","aria-hidden":"true"});
        label.textContent = num(value,span>20?0:span>2?1:span<.1?3:2);
        svg.append(label);
      }
      return { scale, low, high };
    }
    const axX = axis(x, true), axY = axis(y, false);
    const sx = axX.scale, sy = axY.scale;
    if (state.showGuides) {
      const drawGuide = (horizontal, val, domain, className, labelText) => {
        if (!Number.isFinite(val) || val < domain.low || val > domain.high) return;
        const pos = horizontal ? sy(val) : sx(val);
        svg.append(svgNode("line", horizontal
          ? { x1: 58, x2: w - 28, y1: pos, y2: pos, class: "plot-guide " + className, "aria-hidden": "true" }
          : { x1: pos, x2: pos, y1: 18, y2: h - 30, class: "plot-guide " + className, "aria-hidden": "true" }));
        if (labelText) {
          const lbl = svgNode("text", horizontal
            ? { x: w - 30, y: Math.max(26, pos - 4), "text-anchor": "end", class: "plot-guide-label", "aria-hidden": "true" }
            : { x: Math.min(w - 32, pos + 4), y: 28, "text-anchor": "start", class: "plot-guide-label", "aria-hidden": "true" });
          lbl.textContent = labelText;
          svg.append(lbl);
        }
      };
      const refRow = state.ref != null && state.rows[state.ref]?.valid ? state.rows[state.ref] : null;
      if (refRow) {
        drawGuide(false, refRow[x], axX, "guide-ref", t("参照", "Ref"));
        drawGuide(true, refRow[y], axY, "guide-ref", "");
      }
      if (x === "mw") drawGuide(false, 500, axX, "guide-ro5", "MW 500");
      if (y === "mw") drawGuide(true, 500, axY, "guide-ro5", "MW 500");
      if (x === "logp") drawGuide(false, 5, axX, "guide-ro5", "cLogP 5");
      if (y === "logp") drawGuide(true, 5, axY, "guide-ro5", "cLogP 5");
    }
    const ordered = valid.slice().sort((a, b) => (a[x] - b[x]) || (a[y] - b[y]) || (a.index - b.index));
    const orderedIndices = ordered.map(r => r.index);
    const validSet = new Set(orderedIndices);
    const tabIndexTarget = restoreIndex != null && validSet.has(restoreIndex) ? restoreIndex
      : plotFocusIndex != null && validSet.has(plotFocusIndex) ? plotFocusIndex
      : validSet.has(state.active) ? state.active
      : orderedIndices[0];
    plotFocusIndex = tabIndexTarget;
    const coords = valid.map(r => ({cx:sx(r[x]),cy:sy(r[y]),i:r.index}));
    for (const pos of coords) {
      const {cx,cy,i} = pos;
      const isChosen = state.picked.has(i);
      const isRef = i === state.ref;
      const isActive = i === state.active;
      const marker = createPlotMarker(svgNode, cx, cy, { active: isActive, isRef, isChosen });
      configurePlotMarker(marker, i, { x, y, isChosen, isRef, isActive, isTabTarget: i === tabIndexTarget });
      svg.append(marker);
      plotMarkers.set(i, { el: marker, cx, cy });
    }
    svg.addEventListener("pointerover", e => {
      const m = e.target.closest?.(".plot-point[data-index]");
      if (m) showHoverCard(Number(m.dataset.index));
    });
    svg.addEventListener("pointerout", e => {
      const from = e.target.closest?.(".plot-point[data-index]");
      if (!from) return;
      const to = e.relatedTarget?.closest?.(".plot-point[data-index]");
      if (!to) scheduleHoverHide();
    });
    svg.addEventListener("pointerleave", scheduleHoverHide);
    svg.addEventListener("focusin", e => {
      const m = e.target.closest?.(".plot-point[data-index]");
      if (m) showHoverCard(Number(m.dataset.index));
    });
    svg.addEventListener("focusout", e => {
      const to = e.relatedTarget?.closest?.(".plot-point[data-index]");
      if (!to && !hoverCardHovered) hideHoverCard();
    });
    svg.addEventListener("keydown", e => {
      const current = e.target.closest?.("[data-index]");
      if (!current) return;
      if (e.key === "Escape" && !$("plot-hover-card")?.hidden) {
        e.preventDefault();
        e.stopPropagation();
        hideHoverCard();
        return;
      }
      const index = Number(current.dataset.index);
      const pos = orderedIndices.indexOf(index);
      if (pos < 0) return;
      if (e.key === "Enter") {
        e.preventDefault();
        focus(index, true);
        return;
      }
      if (e.key === " " || e.key === "Spacebar") {
        e.preventDefault();
        if (state.picked.has(index)) state.picked.delete(index); else state.picked.add(index);
        updateSelection();
        return;
      }
      let nextPos = null;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") nextPos = Math.min(orderedIndices.length - 1, pos + 1);
      else if (e.key === "ArrowLeft" || e.key === "ArrowUp") nextPos = Math.max(0, pos - 1);
      else if (e.key === "Home") nextPos = 0;
      else if (e.key === "End") nextPos = orderedIndices.length - 1;
      if (nextPos === null) return;
      e.preventDefault();
      const nextIndex = orderedIndices[nextPos];
      plotFocusIndex = nextIndex;
      current.setAttribute("tabindex", "-1");
      const nextMarker = plotMarkers.get(nextIndex)?.el;
      if (nextMarker) {
        nextMarker.setAttribute("tabindex", "0");
        nextMarker.focus({ preventScroll: true });
      }
      if (e.shiftKey) {
        const lo = Math.min(pos, nextPos), hi = Math.max(pos, nextPos);
        for (let k = lo; k <= hi; k++) state.picked.add(orderedIndices[k]);
        updateSelection();
      }
    });
    const point = e => new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    svg.onpointerdown = e => {
      if (e.button !== 0) return;
      e.preventDefault();
      hideHoverCard();
      const start = point(e), marker = e.target.closest?.("[data-index]"), index = marker?.dataset.index;
      const rect = svgNode("rect", { class: "brush", "aria-hidden": "true" });
      svg.append(rect);
      svg.setPointerCapture(e.pointerId);
      svg.onpointermove = move => {
        const end=point(move);
        rect.classList.toggle("subtract", Boolean(move.altKey || e.altKey));
        rect.setAttribute("x",Math.min(start.x,end.x)); rect.setAttribute("y",Math.min(start.y,end.y));
        rect.setAttribute("width",Math.abs(start.x-end.x)); rect.setAttribute("height",Math.abs(start.y-end.y));
      };
      svg.onpointercancel = () => { rect.remove(); svg.onpointermove = svg.onpointerup = null; };
      svg.onpointerup = up => {
        const end=point(up);
        svg.onpointercancel();
        if (Math.hypot(end.x-start.x,end.y-start.y) < 5) {
          if (index != null) focus(+index,true);
          return;
        }
        const inRect = coords.filter(p => (p.cx-start.x)*(p.cx-end.x)<=0 && (p.cy-start.y)*(p.cy-end.y)<=0);
        const ids = inRect.map(p => p.i);
        if (up.altKey || e.altKey) {
          for (const id of ids) state.picked.delete(id);
        } else if (up.shiftKey || e.shiftKey) {
          for (const id of ids) state.picked.add(id);
        } else {
          state.picked = new Set(ids);
        }
        updateSelection();
      };
    };
    if (restoreIndex != null) plotMarkers.get(tabIndexTarget)?.el?.focus({ preventScroll: true });
  }

  const libraryListbox =
    window.ZaoFocus && typeof window.ZaoFocus.createRovingListbox === "function"
      ? window.ZaoFocus.createRovingListbox($("library-molecules"), {
          optionSelector: '.library-mol-row[role="option"]',
          selectionFollowsFocus: true,
          onSelect: (el) => {
            const idx = Number(el.dataset.index);
            if (Number.isInteger(idx)) selectLibraryRow(idx);
          },
        })
      : null;

  function libraryControlOpts(kind) {
    const activeOpt = libraryListbox ? libraryListbox.getActiveOption() : null;
    const fallbacks =
      kind === "prev"
        ? [$("library-next"), activeOpt, $("limit"), $("library-filter"), $("libraries"), $("dismiss")]
        : kind === "next"
          ? [$("library-prev"), activeOpt, $("limit"), $("library-filter"), $("libraries"), $("dismiss")]
          : [activeOpt, $("limit"), $("library-next"), $("library-prev"), $("library-filter"), $("dismiss")];
    return {
      fallbacks: fallbacks.filter(Boolean),
      container: $("source-library"),
    };
  }

  function setLibraryPickerStatus(message = "", { live = true } = {}) {
    const list = $("library-molecules");
    const statusEl = $("library-molecules-status");
    const text = String(message || "");
    if (text) {
      list.replaceChildren();
      list.hidden = true;
      if (statusEl) {
        if (live) {
          statusEl.setAttribute("role", "status");
          statusEl.setAttribute("aria-live", "polite");
        } else {
          statusEl.removeAttribute("role");
          statusEl.setAttribute("aria-live", "off");
        }
        statusEl.textContent = text;
        statusEl.hidden = false;
      }
      return;
    }
    if (statusEl) {
      statusEl.textContent = "";
      statusEl.hidden = true;
      statusEl.setAttribute("role", "status");
      statusEl.setAttribute("aria-live", "polite");
    }
    list.hidden = false;
  }
  function abortLibraryPicker() {
    clearTimeout(libraryFilterTimer);
    libraryFilterTimer = null;
    cancelSourceAnnouncement();
    libraryPickerController?.abort();
    libraryPickerController = null;
    libraryPickerSeq += 1;
    $("library-molecules")?.removeAttribute("aria-busy");
    setLibraryPickerStatus("");
  }
  function updateLibraryCompareButton() {
    setDisabled(
      $("compare"),
      state.busy || !libraryPicker.stem || !Number.isInteger(libraryPicker.selected),
      libraryControlOpts("compare")
    );
  }
  function updateLibraryPager() {
    const info = $("library-page-info");
    const { offset, total, filtered_total, has_more, q } = libraryPicker;
    const count = $("library-molecules").querySelectorAll(".library-mol-row").length;
    if (!libraryPicker.stem) {
      info.textContent = "";
      setDisabled($("library-prev"), true, libraryControlOpts("prev"));
      setDisabled($("library-next"), true, libraryControlOpts("next"));
      return;
    }
    info.textContent = formatSourceAnnouncement("library", { count, offset, total, filtered_total, q });
    setDisabled($("library-prev"), offset <= 0, libraryControlOpts("prev"));
    setDisabled($("library-next"), !has_more, libraryControlOpts("next"));
  }
  function selectLibraryRow(index) {
    libraryPicker.selected = index;
    let activeBtn = null;
    for (const el of $("library-molecules").querySelectorAll(".library-mol-row")) {
      const active = Number(el.dataset.index) === index;
      el.classList.toggle("active", active);
      el.setAttribute("aria-selected", String(active));
      if (active) activeBtn = el;
    }
    libraryListbox?.sync(activeBtn);
    updateLibraryCompareButton();
  }
  function renderLibraryMolecules(data) {
    const list = $("library-molecules");
    libraryPicker.total = Number(data.total || 0);
    libraryPicker.filtered_total = Number(data.filtered_total ?? libraryPicker.total);
    libraryPicker.offset = Number(data.offset || 0);
    libraryPicker.has_more = Boolean(data.has_more);
    const molecules = Array.isArray(data.molecules) ? data.molecules : [];
    if (!molecules.length) {
      libraryPicker.selected = null;
      setLibraryPickerStatus(t("没有匹配的库内分子。", "No matching library molecules."));
      libraryListbox?.sync();
      updateLibraryPager();
      updateLibraryCompareButton();
      return;
    }
    setLibraryPickerStatus("");
    const prev = libraryPicker.selected;
    const stillValid = Number.isInteger(prev) && molecules.some(m => m.index === prev && m.ok);
    const firstValid = molecules.find(m => m.ok);
    libraryPicker.selected = stillValid ? prev : (firstValid ? firstValid.index : null);
    const fragment = document.createDocumentFragment();
    for (const m of molecules) {
      const isSelected = m.index === libraryPicker.selected;
      const btn = node("button", null, "library-mol-row" + (isSelected ? " active" : ""));
      btn.type = "button";
      btn.role = "option";
      btn.dataset.index = String(m.index);
      btn.disabled = !m.ok;
      btn.tabIndex = m.ok && isSelected ? 0 : -1;
      btn.setAttribute("aria-selected", String(isSelected));
      btn.append(
        node("span", "#" + (m.index + 1), "library-mol-idx"),
        node("span", m.name || ("Mol_" + (m.index + 1)), "library-mol-name"),
        node("span", m.ok ? t("有效", "Valid") : t("无效", "Invalid"), "library-mol-badge " + (m.ok ? "ok" : "bad"))
      );
      if (m.ok) btn.onclick = () => selectLibraryRow(m.index);
      fragment.append(btn);
    }
    list.replaceChildren(fragment);
    libraryListbox?.sync();
    updateLibraryPager();
    updateLibraryCompareButton();
  }
  function restoreLibraryFocus(focusIntent, triggerEl, handoffEl) {
    if (!focusIntent || !focusIntent.hadFocus) return;
    const prevBtn = $("library-prev");
    const nextBtn = $("library-next");
    const isPagerTrigger = triggerEl === prevBtn || triggerEl === nextBtn;
    const isTransientTrigger =
      isPagerTrigger ||
      triggerEl === $("compare") ||
      Boolean(triggerEl && $("library-molecules")?.contains(triggerEl));
    if (!isTransientTrigger) return;

    const active = document.activeElement;
    const activeIsBody = !active || active === document.body || active === document.documentElement;
    const stillOnHandoff = Boolean(handoffEl && active === handoffEl);
    if (!activeIsBody && !stillOnHandoff && active !== triggerEl) return;

    const activeOpt = libraryListbox ? libraryListbox.getActiveOption() : null;
    let preferredEl = null;
    if (triggerEl === nextBtn) {
      preferredEl = !nextBtn.disabled ? nextBtn : (!prevBtn.disabled ? prevBtn : activeOpt);
    } else if (triggerEl === prevBtn) {
      preferredEl = !prevBtn.disabled ? prevBtn : (!nextBtn.disabled ? nextBtn : activeOpt);
    } else {
      preferredEl = activeOpt;
    }

    if (window.ZaoFocus && typeof window.ZaoFocus.restoreFocusFromIntent === "function") {
      window.ZaoFocus.restoreFocusFromIntent(focusIntent, {
        preferredEl,
        fallbackEl: $("limit") || $("library-filter") || $("dismiss"),
        container: $("source-library"),
        force: true,
      });
    }
  }
  async function loadLibraryMolecules({ offset = libraryPicker.offset, triggerEl = null } = {}) {
    const activeTrigger = triggerEl || document.activeElement;
    const focusIntent =
      window.ZaoFocus && typeof window.ZaoFocus.captureFocusIntent === "function"
        ? window.ZaoFocus.captureFocusIntent(activeTrigger, $("source-library"))
        : null;
    abortLibraryPicker();
    const stem = $("libraries").value;
    libraryPicker.stem = stem;
    libraryPicker.offset = offset;
    const list = $("library-molecules");
    if (!stem) {
      libraryPicker.selected = null;
      setLibraryPickerStatus("");
      list.replaceChildren();
      list.removeAttribute("aria-busy");
      updateLibraryPager();
      updateLibraryCompareButton();
      return;
    }
    const seq = libraryPickerSeq;
    const controller = new AbortController();
    libraryPickerController = controller;
    list.setAttribute("aria-busy", "true");
    const loadingOpts = {
      fallbacks: [$("limit"), $("library-filter"), $("libraries"), $("dismiss")].filter(Boolean),
      container: $("source-library"),
    };
    let movedFocus = false;
    movedFocus = setDisabled($("library-prev"), true, loadingOpts) || movedFocus;
    movedFocus = setDisabled($("library-next"), true, loadingOpts) || movedFocus;
    movedFocus = setDisabled($("compare"), true, loadingOpts) || movedFocus;
    const handoffEl = movedFocus ? document.activeElement : null;
    setLibraryPickerStatus(t("正在加载分子列表…", "Loading molecules…"));
    const params = new URLSearchParams({ offset: String(offset), limit: String(libraryPicker.limit) });
    if (libraryPicker.q) params.set("q", libraryPicker.q);
    try {
      const resp = await fetch(`/api/libraries/${encodeURIComponent(stem)}/molecules?${params}`, {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!resp.ok) {
        const error = (await resp.json().catch(() => ({}))).detail;
        throw new Error(typeof error === "string" ? error : error?.[0]?.msg || "HTTP " + resp.status);
      }
      const data = await resp.json();
      if (seq !== libraryPickerSeq || !$("source").open || stem !== $("libraries").value) {
        if (seq === libraryPickerSeq) {
          list.removeAttribute("aria-busy");
          setLibraryPickerStatus("");
        }
        return;
      }
      libraryPickerController = null;
      renderLibraryMolecules(data);
      list.removeAttribute("aria-busy");
      restoreLibraryFocus(focusIntent, activeTrigger, handoffEl);
      status("");
      const renderedCount = Array.isArray(data.molecules) ? data.molecules.length : 0;
      if (renderedCount > 0) {
        announceSourceStatus(formatSourceAnnouncement("library", {
          count: renderedCount,
          offset: libraryPicker.offset,
          total: libraryPicker.total,
          filtered_total: libraryPicker.filtered_total,
          q: libraryPicker.q,
        }));
      } else {
        cancelSourceAnnouncement();
      }
    } catch (err) {
      if (err?.name === "AbortError" || seq !== libraryPickerSeq) return;
      libraryPickerController = null;
      libraryPicker.selected = null;
      cancelSourceAnnouncement();
      setLibraryPickerStatus(err.message || String(err), { live: false });
      list.removeAttribute("aria-busy");
      updateLibraryPager();
      updateLibraryCompareButton();
      restoreLibraryFocus(focusIntent, activeTrigger, handoffEl);
      status(err.message || String(err), true);
    }
  }
  function openSource(mode) {
    if (state.busy) return;
    const active = document.activeElement;
    sourceOpener =
      $(mode) ||
      (active && active !== document.body && active !== document.documentElement ? active : null);
    pendingSourceClose = false;
    pendingSourceFocusOpener = null;
    for (const id of ["catalog","library","input"]) $("source-" + id).hidden = id !== mode;
    $("source-title").textContent = $(mode).textContent;
    cancelSourceAnnouncement();
    $("source-status").setAttribute("role", "status");
    $("source-status").removeAttribute("aria-live");
    $("source-status").textContent = "";
    $("source-status").classList.remove("error", "warning");
    if (mode === "catalog") {
      catalogAddedCount = 0;
      refreshCatalogHitBadges();
      updateCatalogToolbar();
    } else if (mode === "input") {
      updateImportPreview();
    }
    $("source").showModal();
  }
  function cancelSource() {
    abortLibraryPicker();
    cancelSourceAnnouncement();
    abortCatalogPreviews();
    if (catalogBatchController) {
      catalogBatchController.abort();
      catalogBatchController = null;
    }
    if ($("catalog-batch-bar")) {
      setHidden($("catalog-batch-bar"), true, {
        useAttribute: true,
        fallbacks: [$("keyword"), $("dismiss")].filter(Boolean),
        container: $("source-catalog"),
      });
    }
    abortImportParse();
    sourceTask?.abort();
    pendingSourceClose = false;
    const opener = sourceOpener;
    sourceOpener = null;
    if ($("source").open) $("source").close();
    if (opener) {
      if (state.busy) pendingSourceFocusOpener = opener;
      else focusElement(opener);
    }
  }
  $("dismiss").onclick = cancelSource;
  $("source").addEventListener("cancel",cancelSource);
  $("input").onclick = () => openSource("input");
  $("catalog").onclick = () => openSource("catalog");
  $("library").onclick = () => {
    if (state.busy) return;
    openSource("library");
    abortLibraryPicker();
    libraryPicker.stem = "";
    libraryPicker.q = "";
    libraryPicker.offset = 0;
    libraryPicker.selected = null;
    $("library-filter").value = "";
    $("library-molecules").replaceChildren();
    updateLibraryPager();
    updateLibraryCompareButton();
    $("libraries").replaceChildren();
    task(async () => {
      const {libraries} = await request("libraries");
      const usable = libraries.filter(l => l.usable);
      for (const lib of usable) $("libraries").add(new Option(lib.stem + " · " + lib.n_molecules, lib.stem));
      if (!usable.length) {
        updateLibraryCompareButton();
        status(t("请先在工作台中编码并生成表征库。","Encode molecules in Workbench to create a library first."));
        return;
      }
      status("");
      await loadLibraryMolecules({ offset: 0 });
    });
  };
  $("libraries").onchange = () => {
    libraryPicker.q = "";
    libraryPicker.offset = 0;
    libraryPicker.selected = null;
    $("library-filter").value = "";
    loadLibraryMolecules({ offset: 0, triggerEl: $("libraries") });
  };
  $("library-filter").oninput = () => {
    clearTimeout(libraryFilterTimer);
    cancelSourceAnnouncement();
    libraryPicker.q = $("library-filter").value.trim();
    libraryFilterTimer = setTimeout(() => loadLibraryMolecules({ offset: 0, triggerEl: $("library-filter") }), 150);
  };
  $("library-filter").onkeydown = e => {
    if (e.key === "Enter" && !e.isComposing) {
      e.preventDefault();
      clearTimeout(libraryFilterTimer);
      libraryPicker.q = $("library-filter").value.trim();
      loadLibraryMolecules({ offset: 0, triggerEl: $("library-filter") });
    }
  };
  $("library-prev").onclick = () => loadLibraryMolecules({
    offset: Math.max(0, libraryPicker.offset - libraryPicker.limit),
    triggerEl: $("library-prev"),
  });
  $("library-next").onclick = () => loadLibraryMolecules({
    offset: libraryPicker.offset + libraryPicker.limit,
    triggerEl: $("library-next"),
  });
  $("compare").onclick = () => task(async () => {
    abortLibraryPicker();
    const index = libraryPicker.selected, limit = +$("limit").value;
    if (!Number.isInteger(index) || index < 0 || !Number.isInteger(limit) || limit < 1 || limit > 199)
      throw new Error(t("请选择有效参照分子并输入 1–199 个近邻。","Select a valid reference molecule and 1–199 neighbors."));
    if (!state.demo && state.items.length && !confirm(t("用库内近邻替换工作室当前批次？原面板输入不变。",
        "Replace the Studio batch with library neighbors? The original panel is unchanged."))) {
      status(); return;
    }
    const params = new URLSearchParams({library:$("libraries").value,index,limit});
    const response = await request("studio/neighbors?" + params);
    await analyze(response.molecules,{library:response.library, libraryLimit: limit, resetUndo: true, markDirty: false});
  });
  function inferCatalogProvider(query) {
    const trimmed = String(query || "").trim();
    if (/^CHEMBL[0-9]{1,10}$/i.test(trimmed)) return "chembl";
    if (/^[0-9]{1,10}$/.test(trimmed)) return "pubchem";
    return null;
  }
  function catalogCacheKey(source, query) {
    const trimmed = String(query || "").trim();
    const norm = source === "chembl" && /^CHEMBL[0-9]{1,10}$/i.test(trimmed)
      ? trimmed.toUpperCase()
      : trimmed.replace(/\s+/g, " ").toLowerCase();
    return source + "\0" + norm;
  }
  function delayAbortable(ms, signal) {
    if (ms <= 0) return Promise.resolve();
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(signal.reason || new DOMException("Aborted", "AbortError"));
        return;
      }
      const onAbort = () => {
        clearTimeout(timer);
        reject(signal.reason || new DOMException("Aborted", "AbortError"));
      };
      const timer = setTimeout(() => {
        signal?.removeEventListener("abort", onAbort);
        resolve();
      }, ms);
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }
  function findDuplicateRowForHit(item) {
    if (!item || !state.rows.length) return null;
    const hitKey = String(item.inchikey || "").trim().toUpperCase();
    const hitSmiles = String(item.smiles || "").trim();
    for (const r of state.rows) {
      if (!r?.valid) continue;
      if (hitKey && r.inchikey && r.inchikey.trim().toUpperCase() === hitKey) return r;
      if (hitSmiles && (r.canonical === hitSmiles || (typeof r.smiles === "string" && r.smiles.trim() === hitSmiles))) return r;
    }
    return null;
  }
  function isCatalogHitDuplicate(entry) {
    return Boolean(entry && findDuplicateRowForHit(entry.item));
  }
  function refreshCatalogHitBadges() {
    for (const entry of catalogHits) {
      const dup = findDuplicateRowForHit(entry.item);
      if (dup) {
        entry.dupBadge.hidden = false;
        entry.dupBadge.textContent = t(`已在批次中 #${dup.index + 1}`, `Duplicate #${dup.index + 1}`);
      } else {
        entry.dupBadge.hidden = true;
        entry.dupBadge.textContent = "";
      }
    }
  }
  function abortCatalogPreviews() {
    catalogPreviewGen += 1;
    catalogPreviewQueue.length = 0;
    for (const controller of catalogPreviewControllers) {
      controller.abort();
    }
    catalogPreviewControllers.clear();
    catalogPreviewInFlight = 0;
  }
  function catalogPreviewFallback(container) {
    const hit = container?.closest(".hit") || null;
    const candidates = [
      hit?.querySelector(".hit-preview > summary"),
      hit?.querySelector(":scope > button"),
      hit?.querySelector("a[href]"),
      $("keyword"),
      $("dismiss"),
    ].filter(Boolean);
    return candidates.find(el => !window.ZaoFocus || window.ZaoFocus.isElementVisibleForFocus(el)) || hit || $("dismiss");
  }
  function restoreCatalogPreviewFocus(focusIntent, container, { preferredEl = null } = {}) {
    if (!focusIntent || !focusIntent.hadFocus || focusIntent.consumed) return false;
    const active = document.activeElement;
    const stillOnHandoff = Boolean(focusIntent.handoffEl && active === focusIntent.handoffEl);
    const resolvedFallback = catalogPreviewFallback(container);
    const targetEl = preferredEl || resolvedFallback;
    if (window.ZaoFocus && typeof window.ZaoFocus.restoreFocusFromIntent === "function") {
      return window.ZaoFocus.restoreFocusFromIntent(focusIntent, {
        preferredEl: targetEl,
        container: focusIntent.container || container?.closest(".hit") || null,
        fallbackEl: resolvedFallback,
        force: stillOnHandoff,
      });
    }
    if (stillOnHandoff || !active || active === document.body || active === document.documentElement) {
      focusIntent.consumed = true;
      return focusFirstFocusable([targetEl, resolvedFallback]);
    }
    focusIntent.consumed = true;
    return false;
  }
  function renderCatalogPreviewSvg(container, svg, name, smiles, focusIntent = null) {
    delete container.dataset.loading;
    container.setAttribute("aria-busy", "false");
    const img = node("img");
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    img.alt = name ? `${name} · ${smiles}` : smiles;
    container.replaceChildren(img);
    container.dataset.loaded = "1";
    restoreCatalogPreviewFocus(focusIntent, container);
  }
  function renderCatalogPreviewError(container, smiles, name, { focusIntent = null, batch = false } = {}) {
    delete container.dataset.loading;
    delete container.dataset.loaded;
    container.setAttribute("aria-busy", "false");
    const wrap = node("div", null, "hit-preview-error");
    if (batch && catalogHits.length > 1 && !(focusIntent && focusIntent.hadFocus)) {
      wrap.setAttribute("role", "status");
      wrap.setAttribute("aria-live", "polite");
    } else {
      wrap.setAttribute("role", "alert");
    }
    const msg = node("span", t("无法渲染结构图。", "Could not render structure."));
    const targetName = String(name || smiles || "").trim();
    const retryBtn = action(t("重试", "Retry"), () => {
      const hitCard = container.closest(".hit") || container.parentElement || null;
      const retryIntent =
        window.ZaoFocus && typeof window.ZaoFocus.captureFocusIntent === "function"
          ? window.ZaoFocus.captureFocusIntent(retryBtn, hitCard)
          : null;
      enqueueCatalogPreview(smiles, container, name, { focusIntent: retryIntent });
    });
    retryBtn.className = "hit-preview-retry";
    retryBtn.setAttribute(
      "aria-label",
      targetName
        ? t(`重试渲染 ${targetName} 的 2D 预览`, `Retry 2D preview for ${targetName}`)
        : t("重试渲染 2D 预览", "Retry 2D preview")
    );
    wrap.append(msg, retryBtn);
    container.replaceChildren(wrap);
    restoreCatalogPreviewFocus(focusIntent, container, { preferredEl: retryBtn });
  }
  function enqueueCatalogPreview(smiles, container, name, { focusIntent = null, batch = false } = {}) {
    if (!smiles || !container || container.dataset.loaded === "1" || container.dataset.loading === "1") return;
    const key = smiles + "\0";
    const cached = getCachedSvg(key);
    if (cached) {
      renderCatalogPreviewSvg(container, cached, name, smiles, focusIntent);
      return;
    }
    const hadFocusInside = Boolean(
      container && document.activeElement && (document.activeElement === container || container.contains(document.activeElement))
    );
    container.dataset.loading = "1";
    container.setAttribute("aria-busy", "true");
    const statusEl = node("span", t("正在渲染 2D 结构…", "Rendering 2D…"), "hit-preview-loading");
    statusEl.setAttribute("role", "status");
    statusEl.setAttribute("aria-live", "polite");
    container.replaceChildren(statusEl);
    if (hadFocusInside) {
      const anchored =
        window.ZaoFocus && typeof window.ZaoFocus.focusProgrammatic === "function"
          ? window.ZaoFocus.focusProgrammatic(container, { preventScroll: true })
          : focusElement(container);
      if (anchored && focusIntent) {
        focusIntent.handoffEl = container;
      }
    }
    if (catalogPreviewQueue.some(job => job.container === container)) return;
    catalogPreviewQueue.push({ smiles, key, container, name, gen: catalogPreviewGen, focusIntent, batch });
    drainCatalogPreviewQueue();
  }
  function drainCatalogPreviewQueue() {
    while (catalogPreviewInFlight < CATALOG_PREVIEW_CONCURRENCY && catalogPreviewQueue.length > 0) {
      const job = catalogPreviewQueue.shift();
      if (!job || job.gen !== catalogPreviewGen || !job.container.isConnected) continue;
      const cached = getCachedSvg(job.key);
      if (cached) {
        renderCatalogPreviewSvg(job.container, cached, job.name, job.smiles, job.focusIntent);
        continue;
      }
      catalogPreviewInFlight += 1;
      runCatalogPreviewJob(job);
    }
  }
  async function runCatalogPreviewJob(job) {
    const controller = new AbortController();
    catalogPreviewControllers.add(controller);
    try {
      const svg = await fetchDrawSvg(job.smiles, null, controller.signal, { allowRetry: true });
      if (job.gen !== catalogPreviewGen || !job.container.isConnected) return;
      if (svg) {
        setCachedSvg(job.key, svg);
        renderCatalogPreviewSvg(job.container, svg, job.name, job.smiles, job.focusIntent);
      } else {
        renderCatalogPreviewError(job.container, job.smiles, job.name, { focusIntent: job.focusIntent, batch: job.batch });
      }
    } catch (err) {
      if (err?.name === "AbortError" || job.gen !== catalogPreviewGen || !job.container.isConnected) return;
      renderCatalogPreviewError(job.container, job.smiles, job.name, { focusIntent: job.focusIntent, batch: job.batch });
    } finally {
      catalogPreviewControllers.delete(controller);
      if (job.gen === catalogPreviewGen) {
        catalogPreviewInFlight = Math.max(0, catalogPreviewInFlight - 1);
        drainCatalogPreviewQueue();
      }
    }
  }
  function updateCatalogToolbar() {
    const toolbar = $("catalog-toolbar");
    const selectAll = $("catalog-select-all");
    const previewAll = $("catalog-preview-all");
    const addSelected = $("catalog-add-selected");
    if (!toolbar || !selectAll || !addSelected) return;
    const hasHits = catalogHits.length > 0;
    setHidden(toolbar, !hasHits, {
      useAttribute: true,
      fallbacks: [$("keyword"), $("dismiss")].filter(Boolean),
      container: $("source-catalog"),
    });
    if (!hasHits) return;
    const bulkEligible = catalogHits.filter(entry => !entry.added && !isCatalogHitDuplicate(entry));
    const chosenBulk = bulkEligible.filter(entry => entry.checkbox.checked);
    const chosenAll = catalogHits.filter(entry => !entry.added && entry.checkbox.checked);
    selectAll.disabled = state.busy || bulkEligible.length === 0;
    selectAll.checked = bulkEligible.length > 0 && chosenBulk.length === bulkEligible.length;
    selectAll.indeterminate = chosenBulk.length > 0 && chosenBulk.length < bulkEligible.length;
    for (const entry of catalogHits) {
      entry.checkbox.disabled = state.busy || entry.added;
    }
    if (previewAll) {
      setDisabled(previewAll, state.busy || !hasHits, {
        fallbacks: [$("keyword"), $("dismiss")].filter(Boolean),
        container: $("source-catalog"),
      });
    }
    addSelected.textContent = chosenAll.length > 0
      ? t(`加入已选 (${chosenAll.length})`, `Add selected (${chosenAll.length})`)
      : t("加入已选", "Add selected");
    setDisabled(addSelected, state.busy || chosenAll.length === 0, {
      fallbacks: [$("keyword"), $("dismiss")].filter(Boolean),
      container: $("source-catalog"),
    });
  }
  function markCatalogHitAdded(entry) {
    entry.added = true;
    entry.hit.classList.add("added");
    entry.addBtn.textContent = t("已加入", "Added");
    entry.checkbox.checked = false;
    entry.checkbox.disabled = true;
  }
  function renderCatalogHits(source, molecules) {
    abortCatalogPreviews();
    catalogHits = [];
    $("hits").replaceChildren();
    for (const item of molecules) {
      const hitSource = item.source || source;
      const hit = node("div", null, "hit");
      const checkbox = node("input", null, "hit-check");
      checkbox.type = "checkbox";
      checkbox.setAttribute("aria-label", t(`选择 ${item.name}`, `Select ${item.name}`));
      const link = node("a", (hitSource === "pubchem" ? "CID " : "") + item.id);
      link.href = item.url; link.target = "_blank"; link.rel = "noopener noreferrer";
      const dupBadge = node("span", "", "hit-badge hit-badge-dup");
      dupBadge.hidden = true;
      const entry = { item, hit, checkbox, dupBadge, addBtn: null, details: null, previewBox: null, added: false };
      checkbox.onchange = () => updateCatalogToolbar();
      const addBtn = action(t("加入","Add"), async () => {
        const hadFocus = document.activeElement === addBtn;
        let added = false;
        await task(async () => {
          added = await add([item], { keepOpen: true, preserveFilters: true, preservePicked: true });
          if (!added) return;
          catalogAddedCount += 1;
          markCatalogHitAdded(entry);
          refreshCatalogHitBadges();
          updateCatalogToolbar();
          status(t(
            `已加入 ${item.name}（本次共加入 ${catalogAddedCount} 个分子）`,
            `Added ${item.name} (${catalogAddedCount} added this session)`
          ));
        }, { restoreFocus: false });
        if (added) {
          const hitButtons = Array.from($("hits").querySelectorAll(".hit > button"));
          const idx = hitButtons.indexOf(addBtn);
          const nextEnabled = hitButtons.slice(idx + 1).find((btn) => !btn.disabled);
          const prevEnabled = hitButtons.slice(0, Math.max(0, idx)).reverse().find((btn) => !btn.disabled);
          const fallbacks = [nextEnabled, prevEnabled, $("keyword"), $("dismiss")].filter(Boolean);
          setDisabled(addBtn, true, { fallbacks, container: $("source-catalog") });
          if (hadFocus && (!document.activeElement || document.activeElement === document.body || document.activeElement === $("keyword") || document.activeElement === $("dismiss"))) {
            fallbacks[0]?.focus?.();
          }
        }
      });
      entry.addBtn = addBtn;
      const details = node("details", null, "hit-preview");
      const summary = node("summary", t("2D 预览", "2D preview"));
      const previewBox = node("div", "", "hit-preview-box");
      details.append(summary, previewBox);
      details.addEventListener("toggle", () => {
        const isBatch = details.dataset.batchPreview === "1";
        delete details.dataset.batchPreview;
        if (details.open) enqueueCatalogPreview(item.smiles, previewBox, item.name, { batch: isBatch });
      });
      entry.details = details;
      entry.previewBox = previewBox;
      hit.append(checkbox, node("strong", item.name), link, dupBadge, addBtn, node("code", item.smiles), details);
      $("hits").append(hit);
      catalogHits.push(entry);
    }
    refreshCatalogHitBadges();
    updateCatalogToolbar();
  }
  $("catalog-select-all")?.addEventListener("change", e => {
    const checked = Boolean(e.target.checked);
    for (const entry of catalogHits) {
      if (!entry.added && !isCatalogHitDuplicate(entry)) entry.checkbox.checked = checked;
    }
    updateCatalogToolbar();
  });
  $("catalog-preview-all")?.addEventListener("click", () => {
    for (const entry of catalogHits) {
      if (!entry.details.open) {
        entry.details.dataset.batchPreview = "1";
        entry.details.open = true;
      } else {
        enqueueCatalogPreview(entry.item.smiles, entry.previewBox, entry.item.name, { batch: true });
      }
    }
  });
  $("catalog-add-selected")?.addEventListener("click", async () => {
    const chosen = catalogHits.filter(entry => !entry.added && entry.checkbox.checked);
    if (!chosen.length) return;
    await task(async () => {
      const added = await add(chosen.map(entry => entry.item), { keepOpen: true, preserveFilters: true, preservePicked: true });
      if (!added) return;
      catalogAddedCount += chosen.length;
      for (const entry of chosen) {
        markCatalogHitAdded(entry);
        setDisabled(entry.addBtn, true, { fallbacks: [$("keyword"), $("dismiss")].filter(Boolean), container: $("source-catalog") });
      }
      refreshCatalogHitBadges();
      updateCatalogToolbar();
      status(t(
        `已加入 ${chosen.length} 个分子（本次共加入 ${catalogAddedCount} 个分子）`,
        `Added ${chosen.length} ${chosen.length === 1 ? "molecule" : "molecules"} (${catalogAddedCount} added this session)`
      ));
    }, { restoreFocus: false });
  });
  function parseCatalogQueries(raw) {
    return String(raw || "")
      .split(/[\r\n,，]+/)
      .map(s => s.trim())
      .filter(Boolean);
  }
  function catalogHitDedupKey(item, fallbackSource) {
    const src = item?.source || fallbackSource || "";
    const id = String(item?.id || "").trim();
    if (src && id) return src + "\0id\0" + id;
    const ik = String(item?.inchikey || "").trim().toUpperCase();
    if (ik) return "ik\0" + ik;
    return "smi\0" + String(item?.smiles || "").trim();
  }
  function setCatalogBatchBar(visible, text = "") {
    const bar = $("catalog-batch-bar");
    const prog = $("catalog-batch-progress");
    if (prog) prog.textContent = text;
    if (bar) {
      setHidden(bar, !visible, {
        useAttribute: true,
        fallbacks: [$("keyword"), $("dismiss")].filter(Boolean),
        container: $("source-catalog"),
      });
    }
  }
  $("catalog-batch-cancel")?.addEventListener("click", () => {
    catalogBatchController?.abort("user-cancel");
  });
  $("lookup-form").onsubmit = e => {
    e.preventDefault();
    task(async () => {
      const rawInput = $("keyword").value.trim();
      const rawQueries = parseCatalogQueries(rawInput);
      if (!rawQueries.length) return;
      if (rawQueries.length > CATALOG_BATCH_LIMIT) {
        throw new Error(t(
          `每次最多查询 ${CATALOG_BATCH_LIMIT} 个化合物，请精简列表。`,
          `Enter up to ${CATALOG_BATCH_LIMIT} queries per search.`
        ));
      }
      if (rawQueries.length === 1) {
        const query = rawQueries[0];
        const detected = inferCatalogProvider(query);
        if (detected && $("provider").value !== detected) $("provider").value = detected;
        const source = $("provider").value;
        const cacheKey = catalogCacheKey(source, query);
        if (catalogCache.has(cacheKey)) {
          const cachedMolecules = catalogCache.get(cacheKey);
          catalogCache.delete(cacheKey);
          catalogCache.set(cacheKey, cachedMolecules);
          renderCatalogHits(source, cachedMolecules);
          const announcement = formatSourceAnnouncement("catalog", { count: cachedMolecules.length });
          if (cachedMolecules.length) {
            status(t("已命中本地缓存。", "Loaded cached results."));
          } else {
            setSourceStatusVisual(announcement);
          }
          announceSourceStatus(announcement);
          return;
        }
        const waitMs = CATALOG_GATE_MS - (performance.now() - lastCatalogLookupAt);
        if (lastCatalogLookupAt > 0 && waitMs > 0) {
          status(t("正在等待限流间隔…", "Waiting for lookup rate limit…"));
          await delayAbortable(waitMs, sourceTask?.signal);
        }
        lastCatalogLookupAt = performance.now();
        const {molecules} = await request("studio/lookup",{source,query},{"X-ZAO-Lookup":source});
        if (!$("source").open || source !== $("provider").value || rawInput !== $("keyword").value.trim()) {
          status(); return;
        }
        if (catalogCache.size >= CATALOG_CACHE_LIMIT) {
          const oldestKey = catalogCache.keys().next().value;
          if (oldestKey !== undefined) catalogCache.delete(oldestKey);
        }
        catalogCache.set(cacheKey, molecules);
        renderCatalogHits(source, molecules);
        const announcement = formatSourceAnnouncement("catalog", { count: molecules.length });
        if (molecules.length) {
          status("");
        } else {
          setSourceStatusVisual(announcement);
        }
        announceSourceStatus(announcement);
        return;
      }

      const selectedSource = $("provider").value;
      const plan = [];
      const seenQueries = new Set();
      for (const query of rawQueries) {
        if (query.length > 100) {
          throw new Error(t("单条查询不超过 100 个字符。", "Each query must be at most 100 characters."));
        }
        const source = inferCatalogProvider(query) || selectedSource;
        const cacheKey = catalogCacheKey(source, query);
        if (seenQueries.has(cacheKey)) continue;
        seenQueries.add(cacheKey);
        plan.push({ query, source, cacheKey });
      }
      const batchController = new AbortController();
      catalogBatchController = batchController;
      const onSourceAbort = () => batchController.abort("source-close");
      sourceTask?.signal?.addEventListener("abort", onSourceAbort, { once: true });
      const merged = [];
      const seenHits = new Set();
      const failed = [];
      let completed = 0;
      let cachedCount = 0;
      let userCancelled = false;
      const mergeMolecules = (mols, fallbackSource) => {
        for (const item of mols || []) {
          const normalized = item?.source ? item : { ...item, source: fallbackSource };
          const dedupKey = catalogHitDedupKey(normalized, fallbackSource);
          if (seenHits.has(dedupKey)) continue;
          seenHits.add(dedupKey);
          merged.push(normalized);
        }
      };
      try {
        setCatalogBatchBar(true, t(
          `准备查询 ${plan.length} 条…`,
          `Starting ${plan.length} queries…`
        ));
        for (const step of plan) {
          if (batchController.signal.aborted) {
            userCancelled = batchController.signal.reason === "user-cancel";
            break;
          }
          if (catalogCache.has(step.cacheKey)) {
            const cachedMolecules = catalogCache.get(step.cacheKey);
            catalogCache.delete(step.cacheKey);
            catalogCache.set(step.cacheKey, cachedMolecules);
            mergeMolecules(cachedMolecules, step.source);
            cachedCount += 1;
            completed += 1;
            setCatalogBatchBar(true, t(
              `已完成 ${completed} / ${plan.length}：${step.query}（缓存）`,
              `Completed ${completed} / ${plan.length}: ${step.query} (cached)`
            ));
            continue;
          }
          const waitMs = CATALOG_GATE_MS - (performance.now() - lastCatalogLookupAt);
          if (lastCatalogLookupAt > 0 && waitMs > 0) {
            const paceMsg = t(
              `查询 ${completed + 1} / ${plan.length}：${step.query}（限流等待…）`,
              `Searching ${completed + 1} / ${plan.length}: ${step.query} (pacing…)`
            );
            setCatalogBatchBar(true, paceMsg);
            status(paceMsg);
            try {
              await delayAbortable(waitMs, batchController.signal);
            } catch (err) {
              if (batchController.signal.aborted) {
                userCancelled = batchController.signal.reason === "user-cancel";
                break;
              }
              throw err;
            }
          }
          if (batchController.signal.aborted) {
            userCancelled = batchController.signal.reason === "user-cancel";
            break;
          }
          const fetchMsg = t(
            `正在查询 ${completed + 1} / ${plan.length}：${step.query}…`,
            `Searching ${completed + 1} / ${plan.length}: ${step.query}…`
          );
          setCatalogBatchBar(true, fetchMsg);
          status(fetchMsg);
          lastCatalogLookupAt = performance.now();
          try {
            const { molecules } = await request(
              "studio/lookup",
              { source: step.source, query: step.query },
              { "X-ZAO-Lookup": step.source },
              false,
              batchController.signal
            );
            if (!$("source").open) return;
            if (catalogCache.size >= CATALOG_CACHE_LIMIT) {
              const oldestKey = catalogCache.keys().next().value;
              if (oldestKey !== undefined) catalogCache.delete(oldestKey);
            }
            catalogCache.set(step.cacheKey, molecules);
            mergeMolecules(molecules, step.source);
            completed += 1;
            renderCatalogHits(selectedSource, merged);
          } catch (err) {
            if (err?.name === "AbortError" || batchController.signal.aborted) {
              userCancelled = batchController.signal.reason === "user-cancel";
              break;
            }
            failed.push(step.query);
            completed += 1;
          }
        }
      } finally {
        sourceTask?.signal?.removeEventListener("abort", onSourceAbort);
        if (catalogBatchController === batchController) catalogBatchController = null;
        setCatalogBatchBar(false, "");
      }
      if (!$("source").open) return;
      renderCatalogHits(selectedSource, merged);
      const announcement = formatSourceAnnouncement("catalog", { count: merged.length });
      if (userCancelled) {
        status(t(
          `已取消查询（已完成 ${completed} / ${plan.length} 条，保留 ${merged.length} 个结果）。`,
          `Lookup cancelled (${completed} / ${plan.length} completed, ${merged.length} hits kept).`
        ));
        announceSourceStatus(announcement);
        return;
      }
      if (failed.length === plan.length) {
        throw new Error(t("所有查询均失败，请检查网络或输入后重试。", "All catalog lookups failed. Check your input and try again."));
      }
      const cacheNote = cachedCount > 0
        ? t(`，缓存命中 ${cachedCount} 条`, `, ${cachedCount} cached`)
        : "";
      const failNote = failed.length > 0
        ? t(`，${failed.length} 条失败`, `, ${failed.length} failed`)
        : "";
      if (merged.length) {
        status(t(
          `已完成 ${plan.length} 条查询，共 ${merged.length} 个唯一结果${cacheNote}${failNote}。`,
          `Completed ${plan.length} queries · ${merged.length} unique hits${cacheNote}${failNote}.`
        ), failed.length > 0);
      } else {
        setSourceStatusVisual(announcement);
      }
      announceSourceStatus(announcement);
    });
  };
  $("keyword").oninput = () => {
    const queries = parseCatalogQueries($("keyword").value);
    if (queries.length === 1) {
      const detected = inferCatalogProvider(queries[0]);
      if (detected && $("provider").value !== detected) $("provider").value = detected;
    }
    cancelSourceAnnouncement();
  };
  $("keyword").addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !e.isComposing) {
      e.preventDefault();
      $("lookup-form")?.requestSubmit();
    }
  });

  function parseLines(text) {
    return text.split(/\r?\n/).map(s => s.trim()).filter(s => s && !s.startsWith("#")).map(s => {
      const quoted = s.match(/^"((?:[^"]|"")*)"\s*,\s*(.+)$/);
      if (quoted) return {name:quoted[1].replaceAll('""','"'), smiles:quoted[2].trim()};
      const comma=s.indexOf(",");
      if (comma>0) return {name:s.slice(0,comma).trim(),smiles:s.slice(comma+1).trim()};
      const [smiles,...name] = s.split(/\s+/);
      return {name:name.join(" "),smiles};
    });
  }
  function parseStudioJsonText(text) {
    const data = JSON.parse(text);
    if (data.format !== "zao-studio/1" || !Array.isArray(data.rows))
      throw new Error(t("请选择工作室导出的 JSON。","Choose a Studio JSON export."));
    const molecules = data.rows.map(r => {
      const item = {
        name: r.name,
        smiles: r.smiles,
        source: r.source || "",
        id: r.id || "",
        inchikey: r.inchikey || "",
      };
      copyQuantumFields(item, r);
      return item;
    });
    return {
      molecules,
      reference: typeof data.reference === "string" && data.reference.trim() ? data.reference.trim() : null,
      smarts: typeof data.smarts === "string" ? data.smarts.trim() : "",
    };
  }
  function isStandardSmilesHeader(col) {
    return /^(smiles|smi|mol|canonical_smiles)$/i.test(String(col || "").trim());
  }
  function inferDefaultNameCol(columns, smilesCol) {
    return columns.find(key => key !== smilesCol && /^(name|id|title|compound|molecule|名称|编号)$/i.test(key)) || "";
  }
  function getActiveImportFile() {
    return importDraft.file || $("file")?.files?.[0] || null;
  }
  function remainingBatchCapacity() {
    if (state.demo || state.library || !state.rows.length) return 200;
    return Math.max(0, 200 - state.items.length);
  }
  function syncLoadInputDisabled() {
    const loadInput = $("load-input");
    if (!loadInput) return;
    setDisabled(loadInput, state.busy || importDraft.submitBlocked, {
      fallbacks: [$("lines"), $("file"), $("dismiss")].filter(Boolean),
      container: $("source-input"),
    });
  }
  function abortImportParse() {
    importDraft.parseSeq += 1;
    if (importDraft.parseController) {
      importDraft.parseController.abort();
      importDraft.parseController = null;
    }
    importDraft.parsePromise = null;
    importDraft.parsing = false;
  }
  function clearImportFile({ focusTarget = null } = {}) {
    abortImportParse();
    importDraft.file = null;
    importDraft.ext = "";
    importDraft.parsedCsv = null;
    importDraft.parsedJson = null;
    importDraft.parsedChem = null;
    importDraft.parseError = "";
    if ($("file")) $("file").value = "";
    const sourceInput = $("source-input");
    const fileFallbacks = [focusTarget, $("file"), $("lines"), $("dismiss")].filter(Boolean);
    if ($("file-selected-bar")) {
      setHidden($("file-selected-bar"), true, {
        useAttribute: true,
        fallbacks: fileFallbacks,
        container: sourceInput,
      });
    }
    if ($("file-selected-name")) $("file-selected-name").textContent = "";
    if ($("csv-mapping")) {
      setHidden($("csv-mapping"), true, {
        useAttribute: true,
        fallbacks: fileFallbacks,
        container: sourceInput,
      });
    }
    updateImportPreview();
    if (focusTarget) focusElement(focusTarget);
  }
  function getMappedCsvMolecules() {
    const parsed = importDraft.parsedCsv;
    if (!parsed) return [];
    const smilesCol = $("csv-smiles-col")?.value || parsed.smiles_col || parsed.columns[0];
    const nameCol = $("csv-name-col")?.value || "";
    return parsed.rows.map(row => ({
      name: nameCol ? String(row[nameCol] ?? "") : "",
      smiles: String(row[smilesCol] ?? ""),
    }));
  }
  function analyzeImportCandidates(rawMolecules, { totalRecords = null, truncated = false } = {}) {
    const remaining = remainingBatchCapacity();
    const appending = !(state.demo || state.library || !state.rows.length);
    const seenSmiles = new Set();
    const seenKeys = new Set();
    if (appending) {
      for (const r of state.rows) {
        if (!r?.valid) continue;
        if (r.canonical) seenSmiles.add(r.canonical);
        if (typeof r.smiles === "string" && r.smiles.trim()) seenSmiles.add(r.smiles.trim());
        if (r.inchikey) seenKeys.add(r.inchikey.trim().toUpperCase());
      }
    }
    let duplicateCount = 0;
    const deduped = [];
    for (const m of rawMolecules) {
      const smi = String(m?.smiles || "").trim();
      const key = String(m?.inchikey || "").trim().toUpperCase();
      const isDup = Boolean((key && seenKeys.has(key)) || (smi && seenSmiles.has(smi)));
      if (isDup) {
        duplicateCount += 1;
      } else {
        if (smi) seenSmiles.add(smi);
        if (key) seenKeys.add(key);
        deduped.push(m);
      }
    }
    const useDedupe = Boolean($("import-dedupe")?.checked);
    const useTruncate = Boolean($("import-truncate")?.checked);
    let effective = useDedupe ? deduped : rawMolecules.slice();
    if (useTruncate) effective = effective.slice(0, remaining);
    const total = Number.isInteger(totalRecords) && totalRecords > rawMolecules.length
      ? totalRecords
      : rawMolecules.length;
    const isTruncated = Boolean(truncated || total > rawMolecules.length);
    const exceeds = effective.length > remaining || (isTruncated && !useTruncate && !useDedupe);
    return {
      total,
      parsedCount: rawMolecules.length,
      truncated: isTruncated,
      duplicateCount,
      remaining,
      effective,
      exceeds,
    };
  }
  function updateImportPreview() {
    const file = getActiveImportFile();
    const text = ($("lines")?.value || "").trim();
    const hasConflict = Boolean(file && text);
    const conflictEl = $("input-conflict");
    const sourceInput = $("source-input");
    const previewFallbacks = [$("load-input"), $("lines"), $("file"), $("dismiss")].filter(Boolean);
    const previewHideOpts = { useAttribute: true, fallbacks: previewFallbacks, container: sourceInput };
    if (conflictEl) setHidden(conflictEl, !hasConflict, previewHideOpts);
    const previewEl = $("import-preview");
    const summaryEl = $("import-summary");
    if (!previewEl || !summaryEl) return;
    if (hasConflict || (!file && !text)) {
      setHidden(previewEl, true, previewHideOpts);
      previewEl.classList.remove("is-over");
      importDraft.submitBlocked = true;
      syncLoadInputDisabled();
      return;
    }
    if (file) {
      if (importDraft.parsing) {
        setHidden(previewEl, false, { useAttribute: true });
        previewEl.classList.remove("is-over");
        summaryEl.textContent = t("正在解析文件…", "Parsing file…");
        if ($("import-dedupe-wrap")) setHidden($("import-dedupe-wrap"), true, previewHideOpts);
        if ($("import-truncate-wrap")) setHidden($("import-truncate-wrap"), true, previewHideOpts);
        importDraft.submitBlocked = true;
        syncLoadInputDisabled();
        return;
      }
      if (importDraft.parseError) {
        setHidden(previewEl, false, { useAttribute: true });
        previewEl.classList.add("is-over");
        summaryEl.textContent = importDraft.parseError;
        if ($("import-dedupe-wrap")) setHidden($("import-dedupe-wrap"), true, previewHideOpts);
        if ($("import-truncate-wrap")) setHidden($("import-truncate-wrap"), true, previewHideOpts);
        importDraft.submitBlocked = true;
        syncLoadInputDisabled();
        return;
      }
      if (!importDraft.parsedCsv && !importDraft.parsedJson && !importDraft.parsedChem) {
        setHidden(previewEl, true, previewHideOpts);
        previewEl.classList.remove("is-over");
        importDraft.submitBlocked = true;
        syncLoadInputDisabled();
        return;
      }
    }
    let rawMolecules;
    let candidateOpts = {};
    if (file) {
      if (importDraft.parsedJson) {
        rawMolecules = importDraft.parsedJson.molecules;
      } else if (importDraft.parsedCsv) {
        rawMolecules = getMappedCsvMolecules();
      } else {
        rawMolecules = importDraft.parsedChem.molecules || [];
        candidateOpts = {
          totalRecords: importDraft.parsedChem.total_records,
          truncated: Boolean(importDraft.parsedChem.truncated),
        };
      }
    } else {
      rawMolecules = parseLines(text);
    }
    const stats = analyzeImportCandidates(rawMolecules, candidateOpts);
    setHidden(previewEl, false, { useAttribute: true });
    previewEl.classList.toggle("is-over", stats.exceeds);
    if ($("import-dedupe-wrap")) setHidden($("import-dedupe-wrap"), false, { useAttribute: true });
    if ($("import-truncate-wrap")) setHidden($("import-truncate-wrap"), false, { useAttribute: true });
    const baseText = t(
      `已解析 ${stats.total} 条 · 重复 ${stats.duplicateCount} 条 · 剩余容量 ${stats.remaining} / 200`,
      `${stats.total} parsed · ${stats.duplicateCount} duplicate · ${stats.remaining} / 200 remaining capacity`
    );
    const tailText = stats.effective.length !== stats.total
      ? t(` · 将读取 ${stats.effective.length} 条`, ` · will load ${stats.effective.length}`)
      : "";
    const overText = stats.exceeds
      ? t("（超出剩余容量，可勾选去重或截断）", " (exceeds remaining capacity — enable skip duplicates or truncate)")
      : "";
    summaryEl.textContent = baseText + tailText + overText;
    importDraft.submitBlocked = stats.exceeds || stats.effective.length === 0;
    syncLoadInputDisabled();
  }
  function populateCsvMapping(data) {
    const mappingEl = $("csv-mapping");
    const smilesSel = $("csv-smiles-col");
    const nameSel = $("csv-name-col");
    const hintEl = $("csv-mapping-hint");
    if (!mappingEl || !smilesSel || !nameSel) return;
    const columns = Array.isArray(data.columns) ? data.columns : [];
    const hasStandard = columns.some(isStandardSmilesHeader);
    const defaultSmiles = data.smiles_col && columns.includes(data.smiles_col) ? data.smiles_col : (columns[0] || "");
    const defaultName = data.name_col ?? inferDefaultNameCol(columns, defaultSmiles);
    smilesSel.replaceChildren(...columns.map(col => new Option(col, col)));
    if (defaultSmiles) smilesSel.value = defaultSmiles;
    nameSel.replaceChildren(
      new Option(t("（不使用名称列）", "(None)"), ""),
      ...columns.map(col => new Option(col, col))
    );
    nameSel.value = defaultName;
    if (hintEl) {
      hintEl.textContent = hasStandard
        ? t("已识别 CSV 列，可按需调整 SMILES 与名称列：", "CSV columns detected; adjust SMILES or name column if needed:")
        : t("未检测到标准 SMILES 表头，请手动选择 SMILES 与名称列：", "Non-standard CSV headers detected; choose SMILES and name columns:");
    }
    setHidden(mappingEl, columns.length === 0, {
      useAttribute: true,
      fallbacks: [$("file"), $("lines"), $("dismiss")].filter(Boolean),
      container: $("source-input"),
    });
  }
  async function handleSelectedImportFile(file) {
    abortImportParse();
    importDraft.file = file || null;
    importDraft.parsedCsv = null;
    importDraft.parsedJson = null;
    importDraft.parsedChem = null;
    importDraft.parseError = "";
    const sourceInput = $("source-input");
    const fileFallbacks = [$("file"), $("lines"), $("dismiss")].filter(Boolean);
    const fileHideOpts = { useAttribute: true, fallbacks: fileFallbacks, container: sourceInput };
    if ($("csv-mapping")) setHidden($("csv-mapping"), true, fileHideOpts);
    if (!file) {
      if ($("file-selected-bar")) setHidden($("file-selected-bar"), true, fileHideOpts);
      if ($("file-selected-name")) $("file-selected-name").textContent = "";
      updateImportPreview();
      return;
    }
    if ($("file-selected-bar")) setHidden($("file-selected-bar"), false, { useAttribute: true });
    if ($("file-selected-name")) $("file-selected-name").textContent = file.name;
    const ext = file.name.split(".").pop().toLowerCase();
    importDraft.ext = ext;
    if (file.size > 5 * 1024 * 1024) {
      importDraft.parseError = t("文件上限为 5 MiB。", "File limit is 5 MiB.");
      updateImportPreview();
      return;
    }
    const seq = importDraft.parseSeq;
    if (ext === "json") {
      importDraft.parsing = true;
      updateImportPreview();
      const promise = (async () => {
        try {
          const parsed = parseStudioJsonText(await file.text());
          if (seq !== importDraft.parseSeq) return;
          importDraft.parsedJson = parsed;
        } catch (err) {
          if (seq !== importDraft.parseSeq) return;
          importDraft.parseError = err?.message || t("无法解析 Studio JSON。", "Could not parse Studio JSON.");
        } finally {
          if (seq === importDraft.parseSeq) {
            importDraft.parsePromise = null;
            importDraft.parsing = false;
            updateImportPreview();
          }
        }
      })();
      importDraft.parsePromise = promise;
      await promise;
      return;
    }
    if (["csv", "tsv", "smi"].includes(ext)) {
      const controller = new AbortController();
      importDraft.parseController = controller;
      importDraft.parsing = true;
      updateImportPreview();
      const promise = (async () => {
        try {
          const form = new FormData();
          form.set("file", file);
          const data = await request("parse-csv", form, {}, false, controller.signal);
          if (seq !== importDraft.parseSeq) return;
          importDraft.parsedCsv = data;
          populateCsvMapping(data);
        } catch (err) {
          if (err?.name === "AbortError" || seq !== importDraft.parseSeq) return;
          importDraft.parseError = err?.message || t("CSV 解析失败。", "CSV parsing failed.");
        } finally {
          if (seq === importDraft.parseSeq) {
            importDraft.parseController = null;
            importDraft.parsePromise = null;
            importDraft.parsing = false;
            updateImportPreview();
          }
        }
      })();
      importDraft.parsePromise = promise;
      await promise;
      return;
    }
    if (CHEM_IMPORT_EXTS.has(ext)) {
      const controller = new AbortController();
      importDraft.parseController = controller;
      importDraft.parsing = true;
      updateImportPreview();
      const promise = (async () => {
        try {
          const form = new FormData();
          form.set("file", file);
          const data = await request("studio/import?truncate=true", form, {}, false, controller.signal);
          if (seq !== importDraft.parseSeq) return;
          importDraft.parsedChem = data;
        } catch (err) {
          if (err?.name === "AbortError" || seq !== importDraft.parseSeq) return;
          importDraft.parseError = err?.message || t("结构文件解析失败。", "Structure file parsing failed.");
        } finally {
          if (seq === importDraft.parseSeq) {
            importDraft.parseController = null;
            importDraft.parsePromise = null;
            importDraft.parsing = false;
            updateImportPreview();
          }
        }
      })();
      importDraft.parsePromise = promise;
      await promise;
      return;
    }
    importDraft.parseError = t(
      "请选择 CSV、SMI、MOL、SDF、SD、InChI、SELFIES 或 Studio JSON 文件。",
      "Choose a CSV, SMI, MOL, SDF, SD, InChI, SELFIES, or Studio JSON file."
    );
    updateImportPreview();
  }
  async function readFile(file) {
    if (file.size > 5 * 1024 * 1024) throw new Error(t("文件上限为 5 MiB。","File limit is 5 MiB."));
    if (importDraft.file === file && importDraft.parsePromise) {
      await importDraft.parsePromise;
    }
    if (importDraft.file === file && importDraft.parseError) {
      throw new Error(importDraft.parseError);
    }
    const ext = file.name.split(".").pop().toLowerCase();
    if (ext === "json") {
      if (importDraft.file === file && importDraft.parsedJson) return importDraft.parsedJson;
      return parseStudioJsonText(await file.text());
    }
    const form = new FormData();
    form.set("file", file);
    if (["csv", "tsv", "smi"].includes(ext)) {
      const data = (importDraft.file === file && importDraft.parsedCsv)
        ? importDraft.parsedCsv
        : await request("parse-csv", form);
      if (importDraft.file !== file || !importDraft.parsedCsv) {
        importDraft.file = file;
        importDraft.parsedCsv = data;
        populateCsvMapping(data);
      }
      return { molecules: getMappedCsvMolecules() };
    }
    if (importDraft.file === file && importDraft.parsedChem) {
      return importDraft.parsedChem;
    }
    const chemData = await request("studio/import?truncate=true", form);
    if (importDraft.file !== file || !importDraft.parsedChem) {
      importDraft.file = file;
      importDraft.parsedChem = chemData;
    }
    return chemData;
  }
  $("file")?.addEventListener("change", () => {
    const file = $("file").files[0] || null;
    handleSelectedImportFile(file);
  });
  $("lines")?.addEventListener("input", () => updateImportPreview());
  $("csv-smiles-col")?.addEventListener("change", () => updateImportPreview());
  $("csv-name-col")?.addEventListener("change", () => updateImportPreview());
  $("import-dedupe")?.addEventListener("change", () => updateImportPreview());
  $("import-truncate")?.addEventListener("change", () => updateImportPreview());
  $("clear-file")?.addEventListener("click", () => clearImportFile({ focusTarget: $("file") }));
  $("conflict-clear-file")?.addEventListener("click", () => clearImportFile({ focusTarget: $("lines") }));
  $("conflict-clear-lines")?.addEventListener("click", () => {
    $("lines").value = "";
    updateImportPreview();
    focusFirstFocusable([$("load-input"), $("file"), $("lines"), $("dismiss")]);
  });
  const fileDropzone = $("file-dropzone");
  if (fileDropzone) {
    for (const evt of ["dragenter", "dragover"]) {
      fileDropzone.addEventListener(evt, e => {
        e.preventDefault();
        if (state.busy) return;
        fileDropzone.classList.add("is-dragover");
      });
    }
    for (const evt of ["dragleave", "dragend"]) {
      fileDropzone.addEventListener(evt, () => fileDropzone.classList.remove("is-dragover"));
    }
    fileDropzone.addEventListener("drop", e => {
      e.preventDefault();
      fileDropzone.classList.remove("is-dragover");
      if (state.busy) return;
      const dropped = e.dataTransfer?.files?.[0];
      if (!dropped) return;
      try {
        const dt = new DataTransfer();
        dt.items.add(dropped);
        $("file").files = dt.files;
      } catch {}
      handleSelectedImportFile(dropped);
    });
  }
  $("load-input").onclick = () => task(async () => {
    const file = getActiveImportFile(), text = $("lines").value.trim();
    if (file && text) {
      updateImportPreview();
      throw new Error(t("请选择文件或粘贴输入中的一种。","Choose either pasted text or a file."));
    }
    const data = file ? await readFile(file) : {molecules:parseLines(text)};
    const stats = analyzeImportCandidates(data.molecules, {
      totalRecords: data.total_records,
      truncated: Boolean(data.truncated),
    });
    const molecules = stats.effective;
    await add(molecules, {
      warning: data.warnings?.join(" ") || "",
      smarts: data.smarts || "",
      reference: data.reference || null,
    });
    if (!$("source").open || pendingSourceClose) {
      $("lines").value = "";
      if ($("import-dedupe")) $("import-dedupe").checked = false;
      if ($("import-truncate")) $("import-truncate").checked = false;
      clearImportFile();
    }
  });
  async function replaceRowStructure(current, nextName, smiles) {
    if (state.library && !confirm(t("编辑后将退出近邻对照并保留这批结构，是否继续？",
        "Editing exits the ZAO comparison and keeps these structures. Continue?"))) { status(); return; }
    if (state.demo || state.library) {
      const items = state.items.slice();
      items[current.index] = {name:nextName,smiles};
      return analyze(items,{active:current.index,ref:state.ref,pattern:state.smarts,subset:state.subset,recordUndo:true,markDirty:true});
    }
    const molecules = normalizeMolecules([{name:nextName,smiles}], current.index);
    wasm = await fp;
    const {rows} = await request("studio/analyze", {
      molecules, smarts:state.smarts || null, draw:false, fingerprints:true, query:null,
    });
    if (rows.length !== 1) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
    sourceTask?.signal.throwIfAborted();
    pushUndo();
    state.items[current.index] = {name:molecules[0].name, smiles:molecules[0].smiles};
    state.rows[current.index] = {...rows[0], cosine:null, source:"", id:"", library_index:null};
    syncQuantumAxes();
    reindexAndDedupe(state.rows);
    state.active = current.index;
    $("matches").disabled = !state.smarts;
    reference(state.rows[state.ref]?.valid ? state.ref : state.rows.find(r => r.valid)?.index ?? null);
    setDirty(true);
    status(wasm ? "" : t("无法加载 WebAssembly，多样性挑选已停用。","WebAssembly unavailable. Diversity picking disabled."),!wasm);
    render();
    if (wasm && !state.visible.some(r => r.index === current.index)) {
      notifyFilteredOut(1, 1, true);
    }
  }
  function sketch(edit) {
    if (state.busy) return;
    const current = edit && state.rows[state.active];
    StudioViewer.draw({smiles:current?.smiles || "", name:current?.name || "", onApply: (smiles, rawName) => task(async () => {
      if (!current) {
        const nextName = sanitizeName(rawName) || ("Sketch_" + (state.demo ? 1 : state.items.length + 1));
        return add([{smiles, name: nextName}]);
      }
      const nextName = sanitizeName(rawName) || current.name;
      if (smiles === current.smiles && nextName === current.name) { status(); return; }
      if (smiles === current.smiles) {
        pushUndo();
        state.items[current.index].name = nextName;
        state.rows[current.index].name = nextName;
        setDirty(true);
        status(t("已重命名。", "Renamed."));
        render();
        return;
      }
      return replaceRowStructure(current, nextName, smiles);
    })});
  }
  function openRenameForm() {
    if (state.busy) return;
    const r = state.rows[state.active];
    if (!r) return;
    const form = $("rename-form");
    const input = $("rename-input");
    const nameEl = $("name");
    if (!form || !input || !nameEl) return;
    input.value = r.name;
    nameEl.hidden = true;
    form.hidden = false;
    input.focus();
    input.select();
  }
  $("rename")?.addEventListener("click", openRenameForm);
  $("rename-cancel")?.addEventListener("click", () => closeRenameForm({ restoreFocus: true }));
  $("rename-input")?.addEventListener("keydown", e => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closeRenameForm({ restoreFocus: true });
    }
  });
  $("rename-form")?.addEventListener("submit", e => {
    e.preventDefault();
    if (state.busy) return;
    const r = state.rows[state.active];
    if (!r) return closeRenameForm();
    const nextName = sanitizeName($("rename-input").value);
    if (!nextName) {
      status(t("分子名称不能为空。", "Molecule name cannot be empty."), true);
      $("rename-input").focus();
      return;
    }
    if (nextName === r.name) {
      closeRenameForm({ restoreFocus: true });
      return;
    }
    pushUndo();
    state.items[r.index].name = nextName;
    state.rows[r.index].name = nextName;
    setDirty(true);
    closeRenameForm();
    render();
    if ($("rename") && !$("rename").disabled) $("rename").focus();
    status(t("已重命名。", "Renamed."));
  });
  function stripCounterions(indices) {
    if (state.busy) return;
    const targetIndices = [...new Set(indices)].filter(i => {
      const r = state.rows[i];
      return r?.valid && wavelensIssues(r).includes("disconnected");
    });
    if (!targetIndices.length) return;
    if (state.library && !confirm(t(
      "移除反离子后将退出近邻对照并保留当前结构，是否继续？",
      "Keeping the largest fragment exits the ZAO comparison and keeps these structures. Continue?"
    ))) {
      status();
      return;
    }
    task(async () => {
      const molecules = targetIndices.map(i => ({
        name: state.rows[i].name,
        smiles: state.rows[i].canonical || state.rows[i].smiles,
      }));
      const { rows: strippedRows } = await request("studio/largest-fragment", { molecules });
      if (!Array.isArray(strippedRows) || strippedRows.length !== targetIndices.length) {
        throw new Error(t("返回的分子数不一致。", "Molecule count mismatch."));
      }
      sourceTask?.signal.throwIfAborted();
      const changedList = [];
      const changedIndices = new Set();
      for (let k = 0; k < targetIndices.length; k++) {
        const idx = targetIndices[k];
        const res = strippedRows[k];
        if (res?.valid && res.changed && typeof res.smiles === "string" && res.smiles) {
          changedList.push({ idx, name: state.items[idx]?.name || state.rows[idx].name, smiles: res.smiles });
          changedIndices.add(idx);
        }
      }
      if (!changedList.length) {
        status(t("未发现可移除的游离反离子。", "No disconnected counterions were stripped."), "warning");
        return;
      }
      if (state.demo || state.library) {
        const nextItems = state.items.map(item => ({ ...item }));
        for (const c of changedList) {
          nextItems[c.idx] = { ...nextItems[c.idx], smiles: c.smiles };
        }
        const savedQm = new Map();
        for (const r of state.rows) {
          if (!changedIndices.has(r.index) && Number.isFinite(r.qm_gap)) {
            const qm = {};
            for (const key of quantumFields) qm[key] = r[key];
            savedQm.set(r.index, qm);
          }
        }
        await analyze(nextItems, {
          active: state.active,
          ref: state.ref ?? 0,
          pattern: state.smarts,
          subset: state.subset,
          preserveFilters: true,
          preservePicked: true,
          recordUndo: true,
          markDirty: true,
        });
        if (savedQm.size) {
          for (const [idx, qm] of savedQm) {
            if (state.rows[idx]?.valid) Object.assign(state.rows[idx], qm);
          }
          syncQuantumAxes();
          render();
        }
      } else {
        const deltaMolecules = normalizeMolecules(changedList.map(c => ({ name: c.name, smiles: c.smiles })));
        wasm = await fp;
        const { rows: updatedRows } = await request("studio/analyze", {
          molecules: deltaMolecules,
          smarts: state.smarts || null,
          draw: false,
          fingerprints: true,
          query: null,
        });
        if (updatedRows.length !== changedList.length) {
          throw new Error(t("返回的分子数不一致。", "Molecule count mismatch."));
        }
        sourceTask?.signal.throwIfAborted();
        pushUndo();
        for (let k = 0; k < changedList.length; k++) {
          const { idx } = changedList[k];
          const prev = state.rows[idx];
          state.items[idx] = { ...state.items[idx], name: deltaMolecules[k].name, smiles: deltaMolecules[k].smiles };
          state.rows[idx] = {
            ...updatedRows[k],
            cosine: null,
            source: prev?.source || "",
            id: prev?.id || "",
            library_index: null,
          };
        }
        syncQuantumAxes();
        reindexAndDedupe(state.rows);
        $("matches").disabled = !state.smarts;
        reference(state.rows[state.ref]?.valid ? state.ref : state.rows.find(r => r.valid)?.index ?? null);
        setDirty(true);
        render();
      }
      const count = changedList.length;
      status(t(
        `已为 ${count} 条结构保留最大片段（可撤销）。`,
        `Kept largest fragment for ${count} ${count === 1 ? "row" : "rows"} (undoable).`
      ));
    });
  }
  function standardizeRows(indices, { stripSalts = true, neutralize = true, reopenInspector = false } = {}) {
    if (state.busy) return;
    const targetIndices = [...new Set(indices)].filter(i => {
      const r = state.rows[i];
      if (!r?.valid) return false;
      const issues = wavelensIssues(r);
      return (stripSalts && issues.includes("disconnected")) || (neutralize && issues.includes("non_neutral"));
    });
    if (!targetIndices.length) return;
    if (state.library && !confirm(t(
      "标准化结构后将退出近邻对照并保留当前结构，是否继续？",
      "Standardizing structures exits the ZAO comparison and keeps these structures. Continue?"
    ))) {
      status();
      return;
    }
    task(async () => {
      const molecules = targetIndices.map(i => ({
        name: state.rows[i].name,
        smiles: state.rows[i].canonical || state.rows[i].smiles,
      }));
      const { rows: stdRows } = await request("studio/standardize", {
        molecules,
        strip_salts: stripSalts,
        neutralize,
      });
      if (!Array.isArray(stdRows) || stdRows.length !== targetIndices.length) {
        throw new Error(t("返回的分子数不一致。", "Molecule count mismatch."));
      }
      sourceTask?.signal.throwIfAborted();
      const changedList = [];
      const changedIndices = new Set();
      let neutralizedCount = 0;
      let permanentlyChargedCount = 0;
      for (let k = 0; k < targetIndices.length; k++) {
        const idx = targetIndices[k];
        const res = stdRows[k];
        if (!res?.valid) continue;
        if (res.changed && typeof res.smiles === "string" && res.smiles) {
          changedList.push({ idx, name: state.items[idx]?.name || state.rows[idx].name, smiles: res.smiles });
          changedIndices.add(idx);
        }
        if (res.neutralized || (neutralize && res.changed && res.charge_after === 0)) {
          neutralizedCount += 1;
        }
        if (res.permanently_charged || (neutralize && Number.isFinite(res.charge_after) && res.charge_after !== 0)) {
          permanentlyChargedCount += 1;
        }
      }
      if (changedList.length) {
        if (state.demo || state.library) {
          const nextItems = state.items.map(item => ({ ...item }));
          for (const c of changedList) {
            nextItems[c.idx] = { ...nextItems[c.idx], smiles: c.smiles };
          }
          const savedQm = new Map();
          for (const r of state.rows) {
            if (!changedIndices.has(r.index) && Number.isFinite(r.qm_gap)) {
              const qm = {};
              for (const key of quantumFields) qm[key] = r[key];
              savedQm.set(r.index, qm);
            }
          }
          await analyze(nextItems, {
            active: state.active,
            ref: state.ref ?? 0,
            pattern: state.smarts,
            subset: state.subset,
            preserveFilters: true,
            preservePicked: true,
            recordUndo: true,
            markDirty: true,
          });
          if (savedQm.size) {
            for (const [idx, qm] of savedQm) {
              if (state.rows[idx]?.valid) Object.assign(state.rows[idx], qm);
            }
            syncQuantumAxes();
            render();
          }
        } else {
          const deltaMolecules = normalizeMolecules(changedList.map(c => ({ name: c.name, smiles: c.smiles })));
          wasm = await fp;
          const { rows: updatedRows } = await request("studio/analyze", {
            molecules: deltaMolecules,
            smarts: state.smarts || null,
            draw: false,
            fingerprints: true,
            query: null,
          });
          if (updatedRows.length !== changedList.length) {
            throw new Error(t("返回的分子数不一致。", "Molecule count mismatch."));
          }
          sourceTask?.signal.throwIfAborted();
          pushUndo();
          for (let k = 0; k < changedList.length; k++) {
            const { idx } = changedList[k];
            const prev = state.rows[idx];
            state.items[idx] = { ...state.items[idx], name: deltaMolecules[k].name, smiles: deltaMolecules[k].smiles };
            state.rows[idx] = {
              ...updatedRows[k],
              cosine: null,
              source: prev?.source || "",
              id: prev?.id || "",
              library_index: null,
            };
          }
          syncQuantumAxes();
          reindexAndDedupe(state.rows);
          $("matches").disabled = !state.smarts;
          reference(state.rows[state.ref]?.valid ? state.ref : state.rows.find(r => r.valid)?.index ?? null);
          setDirty(true);
          render();
        }
      }
      const changedCount = changedList.length;
      if (changedCount > 0 && permanentlyChargedCount > 0) {
        status(t(
          `已标准化 ${changedCount} 条结构（${neutralizedCount} 条已电中性化，${permanentlyChargedCount} 条含永久电荷无法中和；可撤销）。`,
          `Standardized ${changedCount} ${changedCount === 1 ? "row" : "rows"} (${neutralizedCount} neutralized, ${permanentlyChargedCount} permanently charged; undoable).`
        ), "warning");
      } else if (changedCount > 0) {
        if (!stripSalts && neutralize) {
          status(t(
            `已电中性化 ${changedCount} 条结构（可撤销）。`,
            `Neutralized ${changedCount} ${changedCount === 1 ? "row" : "rows"} (undoable).`
          ));
        } else {
          status(t(
            `已为 WaveLens 标准化 ${changedCount} 条结构（${neutralizedCount} 条已电中性化；可撤销）。`,
            `Standardized ${changedCount} ${changedCount === 1 ? "row" : "rows"} for WaveLens (${neutralizedCount} neutralized; undoable).`
          ));
        }
      } else if (permanentlyChargedCount > 0) {
        status(t(
          `${permanentlyChargedCount} 条结构含永久电荷（如季铵盐），无法电中性化。`,
          `${permanentlyChargedCount} ${permanentlyChargedCount === 1 ? "row has" : "rows have"} a permanent formal charge (e.g. quaternary ammonium) and could not be neutralized.`
        ), "warning");
      } else {
        status(t("未发现需要标准化的结构。", "No structures required standardization."), "warning");
      }
      if (reopenInspector && inspector.open) {
        const updated = state.rows[targetIndices[0]];
        if (updated?.valid) {
          inspectedSmiles = updated.canonical;
          inspectedRow = { index: updated.index, name: updated.name, canonical: updated.canonical, smiles: updated.smiles };
          $("inspect-name").textContent = [updated.name, updated.canonical].filter(Boolean).join(" · ");
          const nextReason = inspectIneligibilityReason(updated);
          inspectIneligible = Boolean(nextReason);
          setInspectorControlsDisabled(inspectIneligible);
          if (!inspectIneligible) {
            $("inspect-form").requestSubmit();
          } else {
            const msg = permanentlyChargedCount > 0
              ? t(
                  `该结构含永久电荷（净电荷 ${updated.charge > 0 ? "+" + updated.charge : updated.charge}），无法电中性化，仅支持单个电中性分子。`,
                  `Permanent formal charge (${updated.charge > 0 ? "+" + updated.charge : updated.charge}) cannot be neutralized. Choose a single neutral molecule.`
                )
              : nextReason;
            setInspectorStatus(msg, true);
            $("inspect-close")?.focus();
          }
        }
      }
    }, reopenInspector ? { restoreFocus: false } : {});
  }
  function deleteRows(indices, statusMessage) {
    if (state.busy) return false;
    const toDelete = new Set([...indices].filter(i => Number.isInteger(i) && i >= 0 && i < state.rows.length));
    if (!toDelete.size) return false;
    if (state.library && !confirm(t("删除后将退出近邻对照并保留其余结构，是否继续？",
        "Deleting exits the ZAO comparison and keeps the remaining structures. Continue?"))) {
      status();
      return false;
    }
    pushUndo();
    const indexMap = new Map();
    const nextItems = [];
    const nextRows = [];
    for (let i = 0; i < state.rows.length; i++) {
      if (toDelete.has(i)) continue;
      indexMap.set(i, nextRows.length);
      nextItems.push(state.items[i]);
      nextRows.push(state.rows[i]);
    }
    state.items = nextItems;
    state.rows = nextRows;
    if (state.library) {
      state.library = "";
      $("studio").classList.remove("comparing");
      for (const row of state.rows) {
        row.cosine = null;
        row.gap = null;
        row.library_index = null;
      }
    }
    const nextPicked = new Set();
    for (const i of state.picked) {
      if (indexMap.has(i)) nextPicked.add(indexMap.get(i));
    }
    state.picked = nextPicked;
    if (state.brushFilter) {
      const nextBrush = new Set();
      for (const i of state.brushFilter) {
        if (indexMap.has(i)) nextBrush.add(indexMap.get(i));
      }
      state.brushFilter = nextBrush.size ? nextBrush : null;
    }
    state.ref = state.ref != null && indexMap.has(state.ref) ? indexMap.get(state.ref) : null;
    if (indexMap.has(state.active)) {
      state.active = indexMap.get(state.active);
    } else if (state.rows.length) {
      let deletedBeforeActive = 0;
      for (const idx of toDelete) {
        if (idx < state.active) deletedBeforeActive += 1;
      }
      state.active = Math.max(0, Math.min(state.active - deletedBeforeActive, state.rows.length - 1));
    } else {
      state.active = -1;
    }
    reindexAndDedupe(state.rows);
    syncQuantumAxes();
    reference(state.rows[state.ref]?.valid ? state.ref : state.rows.find(row => row.valid)?.index ?? null);
    setDirty(true);
    renderContext();
    render();
    status(statusMessage);
    return true;
  }
  $("delete-row")?.addEventListener("click", () => {
    const r = state.rows[state.active];
    if (!r) return;
    deleteRows([r.index], t("已删除 ", "Deleted ") + r.name);
  });
  $("remove-invalid")?.addEventListener("click", () => {
    const indices = state.rows.filter(r => !r.valid).map(r => r.index);
    if (!indices.length) return;
    deleteRows(
      indices,
      t(`已移除 ${indices.length} 条无效结构。`, `Removed ${indices.length} invalid ${indices.length === 1 ? "row" : "rows"}.`)
    );
  });
  $("remove-duplicates")?.addEventListener("click", () => {
    const indices = state.rows.filter(r => r.duplicate_of != null).map(r => r.index);
    if (!indices.length) return;
    deleteRows(
      indices,
      t(`已移除 ${indices.length} 条重复结构。`, `Removed ${indices.length} duplicate ${indices.length === 1 ? "row" : "rows"}.`)
    );
  });
  $("delete-selected")?.addEventListener("click", () => {
    const indices = [...state.picked].filter(i => i >= 0 && i < state.rows.length);
    if (!indices.length) return;
    deleteRows(
      indices,
      t(`已删除 ${indices.length} 条已选结构。`, `Deleted ${indices.length} selected ${indices.length === 1 ? "row" : "rows"}.`)
    );
  });
  function applySnapshot(snap) {
    cancelFilterRender();
    state.items = snap.items;
    state.rows = snap.rows;
    state.picked = new Set(snap.picked);
    state.active = snap.active;
    state.ref = snap.ref;
    state.smarts = snap.smarts;
    state.scaffold = snap.scaffold || "";
    state.lipinskiFilter = snap.lipinskiFilter ?? null;
    state.painsFilter = snap.painsFilter ?? null;
    state.scaffoldExpanded = Boolean(snap.scaffoldExpanded);
    state.wavelensReady = Boolean(snap.wavelensReady);
    state.hasQmOnly = Boolean(snap.hasQmOnly);
    state.colorBy = snap.colorBy || "state";
    state.showGuides = Boolean(snap.showGuides);
    state.brushFilter = snap.brushFilter ? new Set(snap.brushFilter) : null;
    state.sort = snap.sort || "index";
    state.direction = snap.direction ?? 1;
    state.library = snap.library;
    state.libraryLimit = snap.libraryLimit;
    state.demo = snap.demo;
    state.subset = snap.subset;
    const f = snap.filters || {};
    if ($("find")) $("find").value = f.find ?? "";
    if ($("unique")) $("unique").checked = Boolean(f.unique);
    if ($("passes")) $("passes").checked = Boolean(f.passes);
    if ($("clean")) $("clean").checked = Boolean(f.clean);
    applyRanges(f.ranges || {});
    if (f.ranges?.qed?.min) {
      syncQedInputs("range");
    } else {
      setQedMin(f.qed ?? 0);
    }
    validateRanges();
    syncRangeToggle();
    $("toggle-guides")?.setAttribute("aria-pressed", String(state.showGuides));
    $("smarts").value = state.smarts;
    $("matches").disabled = !state.smarts;
    $("matches").checked = state.smarts ? (f.matches !== undefined ? Boolean(f.matches) : true) : false;
    $("studio").classList.toggle("comparing", !!state.library);
    syncQuantumAxes();
    for (const [id, savedVal, fallback] of [
      ["axis-x", snap.axisX, state.library ? "similarity" : "mw"],
      ["axis-y", snap.axisY, state.library ? "cosine" : "logp"],
    ]) {
      const el = $(id);
      if (!el) continue;
      const opts = Object.entries(axes).filter(([k]) => (k !== "cosine" || state.library) && (k !== "similarity" || wasm || state.library));
      el.replaceChildren(...opts.map(([k, label]) => new Option(label, k)));
      el.value = opts.some(([k]) => k === savedVal) ? savedVal : fallback;
    }
    reference(state.rows[state.ref]?.valid ? state.ref : state.rows.find(row => row.valid)?.index ?? null);
    setDirty(snap.dirty);
    syncSendMode();
    renderContext();
    render();
    updateHistoryButtons();
  }
  function applyUndo() {
    if (state.busy || !undoStack.length) return;
    redoStack.push(captureSnapshot());
    if (redoStack.length > UNDO_LIMIT) redoStack.shift();
    applySnapshot(undoStack.pop());
    status(t("已撤销上一步更改。", "Undid last change."));
  }
  function applyRedo() {
    if (state.busy || !redoStack.length) return;
    undoStack.push(captureSnapshot());
    if (undoStack.length > UNDO_LIMIT) undoStack.shift();
    applySnapshot(redoStack.pop());
    status(t("已重做上一步更改。", "Redid last change."));
  }
  $("undo")?.addEventListener("click", applyUndo);
  $("redo")?.addEventListener("click", applyRedo);
  function toWaveLens(row, data = {}) {
    if (!row?.valid || state.busy) return;
    const message = {...data,kind:"studio-quantum",name:row.name,smiles:row.canonical || row.smiles};
    if (embedded) parent.postMessage(message, location.origin);
    else {
      try {
        sessionStorage.setItem("zao-wavelens-transfer",JSON.stringify(message));
        location.assign("/#wavelens-import");
      } catch {
        status(t("无法访问会话存储，请从工作台打开分子工作室。","Session storage unavailable. Open Studio from the workbench."),true);
      }
    }
  }
  $("quantum").onclick = () => toWaveLens(state.rows[state.active]);
  $("quantum-batch").onclick = () => {
    const batch=selected().map(r=>({name:r.name,smiles:r.canonical}));
    if (batch.length>0 && batch.length<=12) toWaveLens(selected()[0],{batch});
  };
  function validQuantumRows(rows) {
    return Array.isArray(rows) && rows.length > 0 && rows.length <= 12 &&
      rows.every(r => r && typeof r.smiles === "string" && r.smiles.trim().length > 0 &&
        typeof r.qm_source === "string" && r.qm_source.trim().length > 0 &&
        Object.keys(quantumAxes).every(k => Number.isFinite(r[k])));
  }
  function applyQuantumRows(rows, { allowIndexFallback = false, recordUndo = false, markDirty = false } = {}) {
    if (!validQuantumRows(rows)) return false;
    const byStructure = new Map();
    rows.forEach((r, idx) => {
      const key = r.smiles.trim();
      if (!byStructure.has(key)) byStructure.set(key, []);
      byStructure.get(key).push(idx);
    });
    const matchedIncoming = new Set();
    const pendingUpdates = [];
    for (const r of state.rows) {
      if (!r.valid) continue;
      const matchedIndices = byStructure.get(r.canonical) || byStructure.get(String(r.smiles || "").trim());
      let data = matchedIndices ? rows[matchedIndices[matchedIndices.length - 1]] : null;
      if (matchedIndices) {
        for (const idx of matchedIndices) matchedIncoming.add(idx);
      } else if (allowIndexFallback && r.index >= 0 && r.index < rows.length) {
        data = rows[r.index];
        matchedIncoming.add(r.index);
      }
      if (!data) continue;
      pendingUpdates.push({ row: r, data });
    }
    if (!pendingUpdates.length) {
      status(t("无匹配结构。", "No matching structures."), true);
      return false;
    }
    if (recordUndo) pushUndo();
    const hits = [];
    for (const { row, data } of pendingUpdates) {
      for (const key of quantumFields) row[key] = data[key];
      hits.push(row);
    }
    syncQuantumAxes();
    $("axis-y").value = "qm_gap";
    state.active = hits[0].index;
    if (markDirty) setDirty(true);
    const totalQm = state.rows.filter(r => Number.isFinite(r.qm_gap)).length;
    const matchedCount = matchedIncoming.size;
    const unmatchedCount = rows.length - matchedCount;
    const baseStatus = "WaveLens · " + totalQm + " / " + state.rows.length + " · " + rows[0].qm_source;
    if (unmatchedCount > 0) {
      status(
        baseStatus + t(
          ` · 已匹配 ${matchedCount} 条，${unmatchedCount} 条返回结果未匹配`,
          ` · ${matchedCount} matched, ${unmatchedCount} returned ${unmatchedCount === 1 ? "row" : "rows"} did not match`
        ),
        "warning"
      );
    } else {
      status(baseStatus);
    }
    render();
    return true;
  }
  if (embedded) window.addEventListener("message",event=>{
    if (event.source!==parent || event.origin!==location.origin || event.data?.kind!=="studio-properties") return;
    applyQuantumRows(event.data.rows, { allowIndexFallback: false, recordUndo: true, markDirty: true });
  });
  $("clear-qm")?.addEventListener("click", () => {
    if (state.busy) return;
    if (!state.rows.some(r => Number.isFinite(r.qm_gap))) return;
    if (!confirm(t("清除所有分子的量化计算列？清除后可通过撤销恢复。", "Clear QM columns from all molecules? You can undo this action."))) return;
    pushUndo();
    for (const r of state.rows) {
      for (const key of quantumFields) delete r[key];
    }
    syncQuantumAxes();
    setDirty(true);
    status(t("已清除量化列。", "Cleared QM columns."));
    render();
  });
  $("view").onclick = () => {
    const row = state.rows[state.active];
    StudioViewer.open3D({...row,onQuantum:data=>toWaveLens(row,data)});
  };
  $("draw").onclick = () => sketch(false);
  $("edit").onclick = () => sketch(true);
  $("reference").onclick = () => {
    const r = state.rows[state.active];
    if (!r?.valid || r.index === state.ref) return;
    if (state.library) {
      if (!Number.isInteger(r.library_index)) return;
      const limit = Math.max(1, Math.min(199, state.libraryLimit || (state.items.length > 1 ? state.items.length - 1 : 30)));
      task(async () => {
        const params = new URLSearchParams({ library: state.library, index: r.library_index, limit });
        const response = await request("studio/neighbors?" + params);
        await analyze(response.molecules, { library: response.library, libraryLimit: limit, resetUndo: true, markDirty: false });
      });
      return;
    }
    reference(state.active);
    render();
  };
  $("all").onchange = () => {
    const visibleValid = state.visible.filter(r => r.valid);
    if ($("all").checked) {
      for (const r of visibleValid) state.picked.add(r.index);
    } else {
      for (const r of visibleValid) state.picked.delete(r.index);
    }
    updateSelection();
  };
  $("none").onclick = () => { state.picked.clear(); updateSelection(); };
  $("pick").onclick = () => {
    const rows = state.visible.filter(r => r.valid);
    const k = +$("k").value;
    if (!Number.isInteger(k) || k < 1 || k > 200) return status(t("请选择 1 至 200 个分子。","Choose 1–200 molecules."),true);
    setPool(rows);
    const n = wasm.pick(Math.max(0,rows.findIndex(r=>r.index===state.ref)), k);
    state.picked = new Set(Array.from({length:n},(_,i) => rows[wasm.selected(i)].index));
    status(t("选出 ","Picked ") + n + t(" 个不同指纹 · Rust / WebAssembly"," distinct fingerprints · Rust / WebAssembly"));
    updateSelection();
  };
  for (const id of ["unique","matches"]) $(id).oninput = render;
  $("passes").oninput = () => {
    state.lipinskiFilter = $("passes").checked ? 0 : (state.lipinskiFilter === 0 ? null : state.lipinskiFilter);
    render();
  };
  $("clean").oninput = () => {
    state.painsFilter = $("clean").checked ? "clean" : (state.painsFilter === "clean" ? null : state.painsFilter);
    render();
  };
  $("find").oninput = scheduleFilterRender;
  $("qed").oninput = () => {
    syncQedInputs("qed");
    validateRanges();
    syncRangeToggle();
    syncPresetChips();
    scheduleFilterRender();
  };
  for (const field of RANGE_FIELDS) {
    for (const bound of ["min", "max"]) {
      const el = $("range-" + field + "-" + bound);
      if (el) {
        el.oninput = () => {
          if (field === "qed" && bound === "min") syncQedInputs("range");
          validateRanges();
          syncRangeToggle();
          syncPresetChips();
          scheduleFilterRender();
        };
      }
    }
  }
  $("toggle-ranges")?.addEventListener("click", () => {
    const drawer = $("range-filters");
    const btn = $("toggle-ranges");
    if (!drawer || !btn) return;
    drawer.hidden = !drawer.hidden;
    btn.setAttribute("aria-expanded", String(!drawer.hidden));
  });
  $("color-by")?.addEventListener("change", () => {
    state.colorBy = $("color-by").value || "state";
    renderScaffoldStrip();
    plot();
  });
  $("toggle-guides")?.addEventListener("click", () => {
    state.showGuides = !state.showGuides;
    $("toggle-guides").setAttribute("aria-pressed", String(state.showGuides));
    plot();
  });
  $("filter-selection")?.addEventListener("click", () => {
    if (state.busy || !state.picked.size) return;
    state.brushFilter = new Set(state.picked);
    render();
  });
  $("clear-brush-filter")?.addEventListener("click", () => {
    if (state.busy || !state.brushFilter) return;
    state.brushFilter = null;
    render();
  });
  $("invert-selection")?.addEventListener("click", () => {
    if (state.busy) return;
    const visibleValid = state.visible.filter(r => r.valid);
    if (!visibleValid.length) return;
    for (const r of visibleValid) {
      if (state.picked.has(r.index)) state.picked.delete(r.index);
      else state.picked.add(r.index);
    }
    updateSelection();
  });
  $("preset-druglike")?.addEventListener("click", () => {
    const active = isDrugLikeActive();
    const next = !active;
    $("unique").checked = next;
    $("passes").checked = next;
    $("clean").checked = next;
    state.lipinskiFilter = next ? 0 : (state.lipinskiFilter === 0 ? null : state.lipinskiFilter);
    state.painsFilter = next ? "clean" : (state.painsFilter === "clean" ? null : state.painsFilter);
    setQedMin(next ? "0.5" : "");
    render();
  });
  $("preset-wavelens")?.addEventListener("click", () => {
    state.wavelensReady = !state.wavelensReady;
    render();
  });
  $("preset-has-qm")?.addEventListener("click", () => {
    state.hasQmOnly = !state.hasQmOnly;
    render();
  });
  function runGuidedTriage(profile) {
    if (state.busy) return;
    resetFilters();
    state.wavelensReady = true;
    $("unique").checked = true;
    if (profile === "druglike-lead") {
      $("passes").checked = true;
      $("clean").checked = true;
      setQedMin("0.5");
    }
    state.sort = "mpo_score";
    state.direction = -1;
    render();
    const candidates = state.visible.filter(r => r.valid);
    const kept = selectDiverseTop(candidates, 12);
    state.picked = new Set(kept.map(r => r.index));
    updateSelection();
    const label = profile === "druglike-lead"
      ? t("类药先导优选", "Drug-Like Lead Triage")
      : t("WaveLens 多样优选", "WaveLens Ready + Diverse");
    if (!kept.length) {
      status(t(
        `${label}：当前没有符合条件的分子。`,
        `${label}: 0 molecules matched the eligibility filters.`
      ), "warning");
      return;
    }
    const scores = kept.map(r => r.mpo_score).filter(Number.isFinite);
    const scoreRange = scores.length
      ? (Math.min(...scores) === Math.max(...scores) ? `MPO ${scores[0]}` : `MPO ${Math.min(...scores)}–${Math.max(...scores)}`)
      : "";
    status(t(
      `${label}：已选出 ${kept.length} 条多样高分分子${scoreRange ? "（" + scoreRange + "）" : ""}。`,
      `${label}: selected ${kept.length} diverse top-ranked ${kept.length === 1 ? "molecule" : "molecules"}${scoreRange ? " (" + scoreRange + ")" : ""}.`
    ));
  }
  $("triage-wavelens-diverse")?.addEventListener("click", () => runGuidedTriage("wavelens-diverse"));
  $("triage-druglike-lead")?.addEventListener("click", () => runGuidedTriage("druglike-lead"));
  function clearSmarts() {
    state.smarts = "";
    for (const r of state.rows) { r.match = null; r.matched_atoms = []; }
    $("smarts").value = "";
    setDisabled($("matches"), true, { fallbacks: [$("clear"), $("smarts"), $("find")], container: $("studio") });
    $("matches").checked = false;
    status();
    render();
  }
  $("clear").onclick = () => {
    resetFilters();
    $("smarts").value = "";
    if (state.smarts) clearSmarts(); else render();
  };
  for (const id of ["axis-x","axis-y"]) $(id).onchange = plot;
  // The initial notification can arrive after plot() has already rendered.
  // Keep the SVG (and its pointer capture) when its drawing size has not changed,
  // and coalesce rapid resize notifications into a single animation frame.
  new ResizeObserver(([{ target }]) => {
    if (target.clientWidth === lastPlotWidth && target.clientHeight === lastPlotHeight) return;
    if (plotResizeFrame) return;
    plotResizeFrame = requestAnimationFrame(() => {
      plotResizeFrame = 0;
      const host = $("plot");
      if (host.clientWidth === lastPlotWidth && host.clientHeight === lastPlotHeight) return;
      plot();
    });
  }).observe($("plot"));
  function rescan(pattern) {
    if (!pattern) {
      if (state.busy) return;
      clearSmarts();
      return;
    }
    if (!state.items.length) return;
    task(async () => {
      const molecules = normalizeMolecules(state.items);
      const {rows} = await request("studio/match", {molecules, smarts:pattern});
      if (rows.length !== state.rows.length) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
      sourceTask?.signal.throwIfAborted();
      rows.forEach((m, i) => {
        state.rows[i].match = state.rows[i].valid ? m.match : null;
        state.rows[i].matched_atoms = state.rows[i].valid ? m.matched_atoms : [];
      });
      state.smarts = pattern;
      $("smarts").value = pattern;
      $("matches").disabled = false;
      $("matches").checked = true;
      status();
      render();
    });
  }
  $("find").onkeydown = e => { if (e.key === "Enter" && !e.isComposing) e.preventDefault(); };
  $("search").onsubmit = e => { e.preventDefault(); rescan($("smarts").value.trim()); };
  for (const btn of document.querySelectorAll("[data-sort]")) {
    btn.onclick = () => {
      const key=btn.dataset.sort;
      state.direction = state.sort===key ? -state.direction : key==="name"?1:-1;
      state.sort = key;
      render();
    };
  }
  function csvCell(value) {
    if (value == null) return "";
    if (typeof value === "number") return String(value);
    let text = Array.isArray(value) ? value.join(" | ") : String(value);
    if (/^[\s\uFEFF]*[=+@\-]/u.test(text) || /^[\r\n\t]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"','""') + '"';
  }
  function save(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = node("a"); a.href = url; a.download = filename;
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  function chosenMolecules() { return selected().map(({name,smiles}) => ({name,smiles})); }
  $("download").onclick = () => task(async () => {
    const format = $("format").value;
    const rows = selected().map(({bits,svg,...data}) => data);
    if (!rows.length) { status(); return; }
    let blob;
    if (format === "SDF") {
      blob = await request("studio/export",{molecules:chosenMolecules()},{},true);
    } else if (format === "CSV") {
      const keys = ["name","smiles","canonical","formula","mw","exact_mass","logp","tpsa","hbd","hba","rotors","qed",
        "fsp3","charge","heavy_atoms","unspecified_stereo","scaffold","alerts","lipinski_violations","inchikey","inchi",
        "source","id","match","similarity","cosine","gap","library_index"];
      if (rows.some(r=>Number.isFinite(r.qm_gap))) keys.push("qm_homo","qm_lumo","qm_gap","qm_source");
      const csv = [keys.join(","), ...rows.map(r => keys.map(k=>csvCell(r[k])).join(","))].join("\r\n");
      blob = new Blob(["\uFEFF",csv,"\r\n"],{type:"text/csv;charset=utf-8"});
    } else if (format === "SMI") {
      blob = new Blob(rows.map(r => r.smiles + "\t" + r.name + "\n"),{type:"text/plain"});
    } else {
      const data = {format:"zao-studio/1",fingerprint:"RDKit Morgan r=2, 2048 bits, chirality on",exported_at:new Date().toISOString(),library:state.library,
        reference:state.rows[state.ref]?.smiles || null,smarts:state.smarts,rows};
      blob = new Blob([JSON.stringify(data,null,2)],{type:"application/json"});
    }
    save(blob,"zao-studio." + format.toLowerCase());
    status(t("已导出 ","Exported ") + rows.length + " · " + format);
  });
  $("target").onchange = () => syncSendMode({ resetMode: true });
  $("send-mode")?.addEventListener("change", () => syncSendMode());
  function hiddenSubsetRowCount() {
    if (!state.subset) return 0;
    const total = Math.max(0, Number(state.subset.total) || 0);
    if (!total) return 0;
    if (state.subset.mode === "empty") return total;
    const loaded = Number.isInteger(state.subset.originalCount)
      ? state.subset.originalCount
      : Math.min(Number(state.subset.limit) || 200, Math.max(0, total - (Number(state.subset.offset) || 0)));
    return Math.max(0, total - loaded);
  }
  $("send").onclick = () => {
    const rawMode = $("send-mode")?.value;
    const mode = rawMode === "patch-slice" && canPatchOriginSlice()
      ? "patch-slice"
      : (rawMode === "replace" ? "replace" : "append");
    const molecules = mode === "patch-slice" ? currentSliceMolecules() : chosenMolecules();
    if (state.busy || !molecules.length) return;
    if (mode === "replace" && state.subset) {
      const hiddenCount = hiddenSubsetRowCount();
      if (hiddenCount > 0) {
        const total = Number(state.subset.total) || hiddenCount;
        const promptText = state.subset.mode === "empty"
          ? t(
              `当前是空白画布模式，原面板中共有 ${total} 个分子未载入。用当前 ${molecules.length} 个分子替换面板将删除这 ${hiddenCount} 条记录，确定继续？`,
              `Studio is in empty-canvas mode; ${total} existing row(s) in the panel are not loaded. Replacing the panel with ${molecules.length} molecule(s) will remove those ${hiddenCount} row(s). Continue?`
            )
          : t(
              `当前仅载入了原面板 ${total} 个分子中的一部分（另有 ${hiddenCount} 条未显示）。用当前 ${molecules.length} 个分子替换整个面板将丢失这 ${hiddenCount} 条未显示的分子，确定继续？`,
              `Only part of the ${total} panel rows is loaded in Studio (${hiddenCount} hidden row(s) are outside this subset). Replacing the entire panel with ${molecules.length} molecule(s) will remove those ${hiddenCount} hidden row(s). Continue?`
            );
        if (!confirm(promptText)) return;
      }
    }
    const message = {
      kind: "studio-import",
      molecules,
      target: $("target").value,
      mode,
      ...(mode === "patch-slice" && state.subset ? { subset: { ...state.subset } } : {}),
    };
    setDirty(false);
    if (embedded) parent.postMessage(message, location.origin);
    else {
      try {
        sessionStorage.setItem("zao-studio-transfer", JSON.stringify(message));
        location.assign("/#studio-import");
      } catch { status(t("请允许会话存储，或导出文件。", "Enable session storage or export a file."), true); }
    }
  };
  function closeStudio() {
    const hasQm = hasQuantumData();
    if (state.dirty || hasQm) {
      const promptText = state.dirty && hasQm
        ? t("当前有未保存的分子编辑和 WaveLens 量化列，确定放弃并返回工作台？",
            "You have unsaved Studio edits and imported WaveLens QM columns. Discard changes and leave?")
        : hasQm
          ? t("当前包含已导入的 WaveLens 量化列，确定放弃并返回工作台？",
              "You have imported WaveLens QM columns. Discard them and leave?")
          : t("当前有未保存的分子编辑，确定放弃并返回工作台？",
              "You have unsaved Studio edits. Discard changes and leave?");
      if (!confirm(promptText)) return;
    }
    setDirty(false);
    if (embedded) parent.postMessage({kind:"studio-close"},location.origin);
    else location.assign("/");
  }
  $("close").onclick = closeStudio;
  window.addEventListener("keydown", e => {
    if (e.defaultPrevented || state.busy) return;
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    if (document.querySelector("dialog[open]")) return;
    const target = e.target;
    if (target && (target.isContentEditable || target.closest?.("input, textarea, select, [contenteditable]"))) return;
    const key = e.key.toLowerCase();
    if (key === "z" && !e.shiftKey) {
      e.preventDefault();
      applyUndo();
    } else if ((key === "z" && e.shiftKey) || (key === "y" && e.ctrlKey && !e.metaKey && !e.shiftKey)) {
      e.preventDefault();
      applyRedo();
    }
  });
  if (embedded) {
    window.addEventListener("keydown", e => {
      if (e.defaultPrevented || e.key !== "Escape") return;
      if (document.querySelector("dialog[open]")) return;
      const renameForm = $("rename-form");
      if (renameForm && !renameForm.hidden) return;
      e.preventDefault();
      closeStudio();
    });
  } else {
    window.addEventListener("beforeunload", e => {
      if (!state.dirty && !hasQuantumData()) return;
      e.preventDefault();
      e.returnValue = "";
    });
  }
  const demo = async () => analyze((await request("presets")).encode_presets.classic_drugs.items,{demo:true,resetUndo:true,markDirty:false});
  $("demo").onclick = () => {
    if (!state.items.length || state.demo || confirm(t("用示例替换当前工作室批次？","Replace the current Studio batch with the demo?"))) task(demo);
  };
  document.title = t("ZAO · 分子工作室","ZAO · Molecular Studio");
  if (english) {
    document.querySelectorAll("[data-en]").forEach(el => el.textContent = el.dataset.en);
    document.querySelectorAll("[data-ph]").forEach(el => el.placeholder = el.dataset.ph);
    document.querySelectorAll("[data-aria-en]").forEach(el => el.setAttribute("aria-label", el.dataset.ariaEn));
  }
  syncColorByOptions();
  syncSendMode({ resetMode: true });
  render();
  if (embedded) {
    let started = false;
    window.addEventListener("message", event => {
      if (event.source !== parent || event.origin !== location.origin) return;
      const data = event.data;
      if (data?.kind === "studio-start" && !started) {
        started = true;
        const { molecules = [], target, subset = null, pendingQmRows = null } = data;
        state.originTarget = target || null;
        state.subset = subset ? { ...subset } : null;
        $("target").value = target;
        syncSendMode({ resetMode: true });
        if (subset?.mode === "empty") {
          state.subset = subset;
          state.demo = false;
          state.library = "";
          clearUndo();
          setDirty(false);
          renderContext();
          render();
          status("");
          return;
        }
        task(async () => {
          if (molecules.length) {
            await analyze(molecules, { subset, resetUndo: true, markDirty: false });
            if (validQuantumRows(pendingQmRows)) {
              applyQuantumRows(pendingQmRows, { allowIndexFallback: true, recordUndo: false, markDirty: false });
            }
          } else {
            await demo();
          }
        });
      } else if (data?.kind === "studio-batch" && Array.isArray(data.molecules) && data.molecules.length) {
        task(() => analyze(data.molecules, { subset: data.subset || null, resetUndo: true, markDirty: false }));
      }
    });
    parent.postMessage({kind:"studio-ready"},location.origin);
  } else task(demo);
})();
