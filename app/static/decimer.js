// One dialog for all SMILES panels. Upload only on an explicit click. Edits
// and previews always use Workbench's local RDKit service.
window.ZAO_DECIMER = {
  init({
    apiJson,
    createLatestRunner,
    t,
    tx,
    append,
    openStudio,
    setFieldError = () => {},
    clearFieldError = () => {},
  }) {
    const $ = (part) => document.getElementById("decimer-" + part);
    const dialog = $("dialog");
    const dropzone = $("dropzone");
    const file = $("file");
    const pickedInfo = $("picked");
    const previewBox = $("preview");
    const consent = $("consent");
    const start = $("start");
    const studioBtn = $("studio");
    const toolbar = $("toolbar");
    const pageFilter = $("page-filter");
    const filterFlaggedBtn = $("filter-flagged");
    const filterEmpty = $("filter-empty");
    const selectionSummary = $("selection-summary");
    const selectionCount = $("selection-count");
    const clearAllBtn = $("clear-all");
    const runner = createLatestRunner("decimer");
    const CONSENT_STORAGE_KEY = "zao.decimer.consentEndpoint";
    const panelKeys = { encode: "history.kind_encode", pred: "history.kind_predict", scaffold: "history.kind_scaffold", search: "history.kind_search" };
    const supportedMimes = new Set(["application/pdf", "image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"]);
    const rasterPreviewMimes = new Set(["image/png", "image/jpeg", "image/webp"]);
    let target, config, timer;
    let activeFile = null;
    let activeFilePasted = false;
    let previewObjectUrl = null;
    let uploading = false;
    let flaggedOnly = false;
    let selectedPage = "all";
    let rows = [];
    let checkSeq = 0;

    function status(message, error = false) {
      $("status").textContent = message;
      $("status").classList.toggle("error", error);
    }

    function formatBytes(bytes) {
      if (bytes >= 1048576) return (bytes / 1048576).toFixed(2) + " MiB";
      if (bytes >= 1024) return (bytes / 1024).toFixed(1) + " KiB";
      return `${bytes} B`;
    }

    function isSupportedFile(picked) {
      if (!picked || !picked.size || (config && picked.size > config.max_bytes)) return false;
      const mime = (picked.type || "").split(";", 1)[0].trim().toLowerCase();
      const hasValidExt = typeof picked.name === "string" && /\.(pdf|png|jpe?g|webp|heic)$/i.test(picked.name);
      return hasValidExt || supportedMimes.has(mime);
    }

    function getStoredConsentEndpoint() {
      try {
        return window.sessionStorage.getItem(CONSENT_STORAGE_KEY) || "";
      } catch {
        return "";
      }
    }

    function setStoredConsentEndpoint(endpoint) {
      try {
        if (endpoint) window.sessionStorage.setItem(CONSENT_STORAGE_KEY, endpoint);
        else window.sessionStorage.removeItem(CONSENT_STORAGE_KEY);
      } catch {
        // Ignore storage errors in restricted environments.
      }
    }

    function hasStoredConsent(endpoint) {
      return Boolean(endpoint) && getStoredConsentEndpoint() === endpoint;
    }

    function revokePreviewUrl() {
      if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
        previewObjectUrl = null;
      }
    }

    function isRasterPreviewFile(picked) {
      if (!picked) return false;
      const mime = (picked.type || "").split(";", 1)[0].trim().toLowerCase();
      if (rasterPreviewMimes.has(mime)) return true;
      return typeof picked.name === "string" && /\.(png|jpe?g|webp)$/i.test(picked.name);
    }

    function isPdfFile(picked) {
      if (!picked) return false;
      const mime = (picked.type || "").split(";", 1)[0].trim().toLowerCase();
      return mime === "application/pdf" || (typeof picked.name === "string" && /\.pdf$/i.test(picked.name));
    }

    function renderFileBadge(picked) {
      const badge = document.createElement("span");
      badge.className = "decimer-file-badge";
      const typeTag = document.createElement("span");
      typeTag.className = "decimer-file-badge-type";
      const pdf = isPdfFile(picked);
      const extMatch = typeof picked.name === "string" ? picked.name.match(/\.([a-z0-9]+)$/i) : null;
      typeTag.textContent = pdf ? "PDF" : (extMatch ? extMatch[1].toUpperCase() : "IMG");
      const meta = document.createElement("span");
      meta.className = "decimer-file-badge-meta";
      const size = formatBytes(picked.size);
      meta.textContent = picked.name ? `${picked.name} · ${size}` : `${pdf ? t("decimer.pdf_badge") : t("decimer.file_badge")} · ${size}`;
      badge.append(typeTag, meta);
      return badge;
    }

    function updatePickedLabel() {
      revokePreviewUrl();
      if (!activeFile) {
        pickedInfo.textContent = "";
        pickedInfo.classList.add("hidden");
        if (previewBox) {
          previewBox.replaceChildren();
          previewBox.classList.add("hidden");
        }
        return;
      }
      const size = formatBytes(activeFile.size);
      pickedInfo.textContent = !activeFilePasted && activeFile.name
        ? t("decimer.picked_file", { name: activeFile.name, size })
        : t("decimer.pasted_file", { size });
      pickedInfo.classList.remove("hidden");
      if (!previewBox) return;
      if (isRasterPreviewFile(activeFile)) {
        const url = URL.createObjectURL(activeFile);
        previewObjectUrl = url;
        const img = new Image();
        img.className = "decimer-preview-thumb";
        img.alt = t("decimer.preview_alt");
        const currentFile = activeFile;
        img.onerror = () => {
          if (previewObjectUrl === url && activeFile === currentFile) {
            revokePreviewUrl();
            previewBox.replaceChildren(renderFileBadge(currentFile));
          }
        };
        img.src = url;
        previewBox.replaceChildren(img);
      } else {
        previewBox.replaceChildren(renderFileBadge(activeFile));
      }
      previewBox.classList.remove("hidden");
    }

    function setActiveFile(picked, { pasted = false } = {}) {
      if (!config?.available || file.disabled) {
        file.value = "";
        return false;
      }
      if (!picked) {
        activeFile = null;
        activeFilePasted = false;
        updatePickedLabel();
        status("");
        clearFieldError(file);
        consent.checked = false;
        consent.disabled = true;
        start.disabled = true;
        return false;
      }
      if (!isSupportedFile(picked)) {
        activeFile = null;
        activeFilePasted = false;
        updatePickedLabel();
        const message = t("decimer.bad_file");
        status(message, true);
        setFieldError(file, message, {
          errorEl: $("status"),
          visualTarget: dropzone,
          focus: false,
          announce: false,
        });
        consent.checked = false;
        consent.disabled = true;
        start.disabled = true;
        return false;
      }
      activeFile = picked;
      activeFilePasted = pasted;
      updatePickedLabel();
      status("");
      clearFieldError(file);
      const preConsented = hasStoredConsent(config?.endpoint);
      consent.checked = preConsented;
      consent.disabled = false;
      start.disabled = !preConsented;
      return true;
    }

    function confirmDiscard() {
      if (uploading) return window.confirm(t("decimer.confirm_abort_upload"));
      if (rows.length > 0) return window.confirm(t("decimer.confirm_discard_rows", { n: rows.length }));
      return true;
    }

    function reset() {
      runner.abort();
      clearTimeout(timer);
      uploading = false;
      flaggedOnly = false;
      selectedPage = "all";
      activeFile = null;
      activeFilePasted = false;
      revokePreviewUrl();
      for (const row of rows) clearFieldError(row.input);
      rows = [];
      clearFieldError(file);
      file.value = "";
      file.disabled = !config?.available;
      dropzone.classList.remove("is-dragover");
      updatePickedLabel();
      consent.checked = false;
      consent.disabled = true;
      start.disabled = true;
      start.classList.remove("hidden");
      $("cancel").classList.add("hidden");
      $("apply").disabled = true;
      studioBtn.disabled = true;
      if (selectionSummary) selectionSummary.classList.add("hidden");
      if (selectionCount) selectionCount.textContent = "";
      if (clearAllBtn) clearAllBtn.disabled = true;
      toolbar.classList.add("hidden");
      if (pageFilter) {
        pageFilter.replaceChildren();
        pageFilter.classList.add("hidden");
      }
      filterFlaggedBtn.setAttribute("aria-pressed", "false");
      filterEmpty.classList.add("hidden");
      filterEmpty.textContent = "";
      $("results").replaceChildren();
      $("warnings").textContent = "";
      $("retry").classList.add("hidden");
      $("review").classList.add("hidden");
      $("footer").classList.add("hidden");
      $("upload").classList.toggle("hidden", !config?.available);
      $("setup").classList.add("hidden");
      dialog.classList.remove("reviewing");
      status("");
    }

    async function open(panel) {
      target = panel;
      config = null;
      reset();
      $("endpoint").textContent = "";
      status(t("common.loading"));
      dialog.showModal();
      try {
        const outcome = await runner.run(({ signal }) => apiJson("/api/decimer/status", { signal }));
        if (outcome.stale) return;
        config = outcome.result;
        status("");
        if (config.reason === "configuration" || config.reason === "unavailable") {
          status(t("decimer." + config.reason), true);
          return;
        }
        if (!config.available || !config.endpoint) {
          $("command").textContent = config.build_command;
          $("setup").classList.remove("hidden");
          return;
        }
        const storedEndpoint = getStoredConsentEndpoint();
        if (storedEndpoint && storedEndpoint !== config.endpoint) {
          setStoredConsentEndpoint("");
        }
        $("endpoint").textContent = config.endpoint;
        $("limits").textContent = t("decimer.limits", { mb: Number((config.max_bytes / 1048576).toPrecision(4)) });
        file.disabled = false;
        $("upload").classList.remove("hidden");
        file.focus();
      } catch (err) {
        status(tx(err.message), true);
      }
    }

    Object.keys(panelKeys).forEach((panel) => {
      document.getElementById("btn-decimer-" + panel).addEventListener("click", () => open(panel));
    });
    dialog.addEventListener("cancel", (e) => {
      if (!confirmDiscard()) e.preventDefault();
    });
    $("close").addEventListener("click", () => {
      if (confirmDiscard()) {
        revokePreviewUrl();
        dialog.close();
      }
    });
    dialog.addEventListener("close", () => {
      if (dialog.open) return;
      config = null;
      reset();
    });
    $("reset").addEventListener("click", () => {
      if (!confirmDiscard()) return;
      reset();
      file.focus();
    });

    file.addEventListener("change", () => {
      setActiveFile(file.files[0] || null, { pasted: false });
    });

    dropzone.addEventListener("dragenter", (e) => {
      if (!config?.available || file.disabled) return;
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragover", (e) => {
      if (!config?.available || file.disabled) return;
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", (e) => {
      if (!dropzone.contains(e.relatedTarget)) dropzone.classList.remove("is-dragover");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      if (!config?.available || file.disabled || $("upload").classList.contains("hidden")) return;
      const dropped = e.dataTransfer?.files?.[0];
      if (!dropped) return;
      file.value = "";
      if (setActiveFile(dropped, { pasted: false })) (consent.checked ? start : consent).focus();
    });

    document.addEventListener("paste", (e) => {
      if (!dialog.open || !config?.available || file.disabled || $("upload").classList.contains("hidden")) return;
      const dt = e.clipboardData;
      if (!dt) return;
      let pasted = dt.files?.[0] || null;
      if (!pasted && dt.items) {
        for (const item of dt.items) {
          if (item.kind === "file") {
            const candidate = item.getAsFile();
            if (candidate) {
              pasted = candidate;
              break;
            }
          }
        }
      }
      if (!pasted) return;
      e.preventDefault();
      file.value = "";
      if (setActiveFile(pasted, { pasted: true })) (consent.checked ? start : consent).focus();
    });

    consent.addEventListener("change", () => {
      setStoredConsentEndpoint(consent.checked ? (config?.endpoint || "") : "");
      start.disabled = !consent.checked || !activeFile;
    });

    async function recognize({ signal, isCurrent }) {
      const response = await fetch("/api/decimer/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream", "X-ZAO-DECIMER-Consent": config.endpoint },
        body: activeFile,
        signal,
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || `HTTP ${response.status}`);
      }

      // A chunk can contain partial UTF-8, half a line, or multiple events.
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const fragments = [];
      const stages = ["upload", "queued", "render", "segment", "recognise", "check", "crops", "running"];
      while (isCurrent()) {
        const { value, done } = await reader.read();
        if (!isCurrent()) return;
        // Scan each chunk once, even when the final line contains many PNGs.
        const lines = decoder.decode(value, { stream: !done }).split("\n");
        const tail = done ? "" : lines.pop();
        for (const part of lines) {
          fragments.push(part);
          const line = fragments.join("");
          fragments.length = 0;
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === "error") throw new Error(event.message);
          if (event.type === "done") return event;
          const stage = stages.includes(event.stage) ? event.stage : "running";
          const count = event.count > 0 ? " · " + t("decimer.count", { n: event.count }) : "";
          status(t("decimer." + stage) + count);
        }
        if (done) throw new Error(t("decimer.interrupted"));
        if (tail) fragments.push(tail);
      }
    }

    function endUpload() {
      uploading = false;
      file.disabled = false;
      consent.disabled = !activeFile;
      start.disabled = !consent.checked || !activeFile;
      start.classList.remove("hidden");
      $("cancel").classList.add("hidden");
    }

    $("cancel").addEventListener("click", () => {
      runner.abort();
      endUpload();
      status(t("common.cancelled"));
      start.disabled ? consent.focus() : start.focus();
    });
    start.addEventListener("click", async () => {
      if (!consent.checked || consent.disabled || !activeFile) return;
      uploading = true;
      start.disabled = true;
      start.classList.add("hidden");
      file.disabled = consent.disabled = true;
      $("cancel").classList.remove("hidden");
      $("cancel").focus();
      status(t("decimer.upload"));
      try {
        const outcome = await runner.run(recognize);
        uploading = false;
        if (!outcome.stale) review(outcome.result);
      } catch (err) {
        endUpload();
        status(tx(err.message), true);
        start.disabled ? consent.focus() : start.focus();
      }
    });

    function isSelectable(row) {
      return !row.box.disabled && row.checkedValue === row.input.value;
    }

    function isHighConfidence(row) {
      return isSelectable(row) &&
        row.localStatus === "eligible" &&
        Number.isFinite(row.result.confidence) &&
        row.result.confidence >= 0.8 &&
        row.result.is_structure !== false &&
        row.result.valid !== false &&
        !row.result.incomplete &&
        !row.duplicateOf;
    }

    function isFlagged(row) {
      return (Number.isFinite(row.result.confidence) && row.result.confidence < 0.8) ||
        row.result.is_structure === false ||
        !row.result.valid ||
        Boolean(row.result.incomplete) ||
        row.localStatus === "warning" ||
        row.localStatus === "error";
    }

    function isAutoSelectable(row) {
      return isHighConfidence(row);
    }

    function isRowVisible(row) {
      const matchesPage = selectedPage === "all" || String(row.result.page) === selectedPage;
      return matchesPage && (!flaggedOnly || isFlagged(row));
    }

    function visibleRows() {
      return rows.filter(isRowVisible);
    }

    function rowName(row) {
      const custom = row.nameInput ? row.nameInput.value.replace(/[\r\n]+/g, " ").trim() : "";
      return custom || row.defaultName;
    }

    function renderRowFlags(row) {
      row.flagsEl.replaceChildren();
      if (row.staticFlags.length) {
        const text = document.createElement("span");
        text.className = "decimer-flag-text";
        text.textContent = row.staticFlags.join(" · ");
        row.flagsEl.append(text);
      }
      if (row.duplicateOf) {
        const badge = document.createElement("span");
        badge.className = "decimer-dup-badge";
        badge.textContent = t("decimer.duplicate_of", { first: row.duplicateOf.label });
        row.flagsEl.append(badge);
      }
      row.el.classList.toggle("is-duplicate", Boolean(row.duplicateOf));
    }

    function updateDuplicates() {
      const firstByCanonical = new Map();
      for (const row of rows) {
        const key = !row.box.disabled && row.canonicalSmiles ? row.canonicalSmiles : null;
        if (key && firstByCanonical.has(key)) {
          row.duplicateOf = firstByCanonical.get(key);
        } else {
          row.duplicateOf = null;
          if (key) firstByCanonical.set(key, row);
        }
        renderRowFlags(row);
      }
    }

    function selected() {
      return rows.filter((row) => row.box.checked && isSelectable(row));
    }

    function updateToolbar() {
      const pageRows = selectedPage === "all"
        ? rows
        : rows.filter((row) => String(row.result.page) === selectedPage);
      const flaggedCount = pageRows.filter(isFlagged).length;
      filterFlaggedBtn.textContent = t("decimer.flagged_only", { n: flaggedCount });
      filterFlaggedBtn.setAttribute("aria-pressed", String(flaggedOnly));
      const visible = visibleRows();
      const visibleSet = new Set(visible);
      for (const row of rows) {
        row.el.classList.toggle("hidden", !visibleSet.has(row));
      }
      const visibleCount = visible.length;
      const isFiltered = flaggedOnly || selectedPage !== "all";
      const showFilterEmpty = isFiltered && visibleCount === 0;
      const wasFilterEmptyHidden = filterEmpty.classList.contains("hidden");
      filterEmpty.classList.toggle("hidden", !showFilterEmpty);
      if (showFilterEmpty) {
        const msg = selectedPage === "all"
          ? t("decimer.flagged_empty")
          : t("decimer.page_flagged_empty", { page: selectedPage });
        if (wasFilterEmptyHidden || filterEmpty.textContent !== msg) {
          filterEmpty.textContent = "";
          filterEmpty.textContent = msg;
        }
      } else {
        filterEmpty.textContent = "";
      }
      const selectValidBtn = $("select-valid");
      const selectHighBtn = $("select-high");
      const clearSelectionBtn = $("clear-selection");
      const toolbarFallbacks = [selectValidBtn, selectHighBtn, filterFlaggedBtn, pageFilter, toolbar];
      const setToolbarButtonDisabled = (el, disabled) => {
        if (!el) return;
        if (window.ZaoFocus && typeof window.ZaoFocus.setControlDisabled === "function") {
          window.ZaoFocus.setControlDisabled(el, disabled, {
            fallbacks: toolbarFallbacks,
            container: toolbar,
          });
        } else {
          el.disabled = Boolean(disabled);
        }
      };
      setToolbarButtonDisabled(selectValidBtn, !visible.some(isSelectable));
      setToolbarButtonDisabled(selectHighBtn, !visible.some(isHighConfidence));
      setToolbarButtonDisabled(clearSelectionBtn, !visible.some((row) => row.box.checked));
    }

    function updateApply() {
      const n = selected().length;
      $("apply").disabled = !n;
      $("apply").textContent = t("decimer.apply", { n, panel: t(panelKeys[target]) });
      studioBtn.disabled = !n || !openStudio;
      const visible = visibleRows();
      const visibleSelectable = visible.filter(isSelectable);
      const visibleSelected = visibleSelectable.filter((row) => row.box.checked).length;
      const hasHiddenSelected = n > visibleSelected;
      const footerEl = $("footer");
      const footerFallbacks = [
        $("apply"),
        studioBtn,
        $("reset"),
        $("select-valid"),
        $("select-high"),
        filterFlaggedBtn,
        pageFilter,
        $("close"),
      ];
      if (clearAllBtn) {
        if (window.ZaoFocus && typeof window.ZaoFocus.setControlDisabled === "function") {
          window.ZaoFocus.setControlDisabled(clearAllBtn, !hasHiddenSelected, {
            fallbacks: footerFallbacks,
            container: footerEl,
          });
        } else {
          clearAllBtn.disabled = !hasHiddenSelected;
        }
      }
      if (selectionSummary) {
        selectionSummary.classList.toggle("hidden", !hasHiddenSelected);
      }
      if (selectionCount) {
        selectionCount.textContent = hasHiddenSelected
          ? t("decimer.selection_hidden_summary", {
              total: n,
              visible: visibleSelected,
              visibleTotal: visibleSelectable.length,
            })
          : "";
      }
      updateToolbar();
    }

    $("select-valid").addEventListener("click", () => {
      for (const row of visibleRows()) {
        if (isSelectable(row)) {
          row.box.checked = true;
          row.autoCheckOnValid = false;
        }
      }
      updateApply();
    });
    $("select-high").addEventListener("click", () => {
      for (const row of visibleRows()) {
        row.box.checked = isHighConfidence(row);
        row.autoCheckOnValid = false;
      }
      updateApply();
    });
    $("clear-selection").addEventListener("click", () => {
      for (const row of visibleRows()) {
        row.box.checked = false;
        row.autoCheckOnValid = false;
      }
      updateApply();
    });
    if (clearAllBtn) {
      clearAllBtn.addEventListener("click", () => {
        for (const row of rows) {
          row.box.checked = false;
          row.autoCheckOnValid = false;
        }
        updateApply();
      });
    }
    filterFlaggedBtn.addEventListener("click", () => {
      flaggedOnly = !flaggedOnly;
      updateApply();
    });
    if (pageFilter) {
      pageFilter.addEventListener("change", () => {
        selectedPage = pageFilter.value || "all";
        updateApply();
      });
    }

    function picture(container, src, label, className) {
      container.disabled = !src;
      container.textContent = t("decimer.no_image");
      if (!src) return;
      const image = new Image();
      image.className = className;
      image.alt = label;
      image.onerror = () => {
        if (image.parentNode) {
          container.textContent = t("decimer.no_image");
          container.disabled = true;
        }
      };
      image.src = src;
      container.replaceChildren(image);
    }

    function makeRow(result) {
      const el = $("row-template").content.firstElementChild.cloneNode(true);
      const box = el.querySelector('[type="checkbox"]');
      const nameInput = el.querySelector(".decimer-name-input");
      const edit2dBtn = el.querySelector(".decimer-edit-2d");
      const input = el.querySelector(".decimer-smiles-input");
      const flagsEl = el.querySelector(".decimer-flags");
      const check = el.querySelector(".decimer-check");
      check.id = `decimer-check-${++checkSeq}`;
      const [source, preview] = el.querySelectorAll(".decimer-image");
      for (const image of [source, preview]) {
        image.title = t("decimer.zoom");
        image.addEventListener("click", () => {
          const enlarged = el.classList.toggle("enlarged");
          source.setAttribute("aria-pressed", String(enlarged));
          preview.setAttribute("aria-pressed", String(enlarged));
        });
      }
      const defaultName = `DECIMER_p${result.page}_${result.index + 1}`;
      const label = t("decimer.molecule", { page: result.page, n: result.index + 1 });
      el.querySelector("strong").textContent = label;
      el.querySelector("figcaption").textContent = t("decimer.original");
      const crop = result.crop?.startsWith("data:image/png;base64,") ? result.crop : null;
      picture(source, crop, label + " · " + t("decimer.original"), "crop");
      if (Number.isFinite(result.confidence)) {
        el.querySelector(".decimer-confidence").textContent = t("decimer.confidence", {
          value: (result.confidence * 100).toFixed(1),
        });
      }
      const staticFlags = [];
      if (Number.isFinite(result.confidence) && result.confidence < 0.8) staticFlags.push(t("decimer.low"));
      if (result.is_structure === false) staticFlags.push(t("decimer.not_structure"));
      if (!result.valid) staticFlags.push(t("decimer.unverified"));
      if (nameInput) {
        nameInput.value = defaultName;
        nameInput.placeholder = defaultName;
        nameInput.setAttribute("aria-label", label + " · " + t("decimer.name_label"));
      }
      if (edit2dBtn) {
        const edit2dLabel = t("decimer.edit_2d");
        edit2dBtn.textContent = edit2dLabel;
        edit2dBtn.setAttribute("aria-label", label + " · " + edit2dLabel);
      }
      input.setAttribute("aria-label", label + " · SMILES");
      input.value = result.smiles.replace(/[\r\n]/g, " ");
      const row = {
        el,
        defaultName,
        label,
        box,
        nameInput,
        edit2dBtn,
        input,
        flagsEl,
        staticFlags,
        check,
        preview,
        result,
        checkedValue: null,
        canonicalSmiles: null,
        duplicateOf: null,
        localStatus: "pending",
        initialValidated: false,
        autoCheckOnValid: false,
      };
      renderRowFlags(row);
      function markRowPendingForEdit() {
        clearFieldError(input);
        row.initialValidated = true;
        row.autoCheckOnValid = true;
        box.checked = false;
        box.disabled = true;
        row.checkedValue = null;
        row.canonicalSmiles = null;
        row.localStatus = "pending";
        check.textContent = t("decimer.local");
        check.className = "decimer-check";
        preview.disabled = true;
        preview.replaceChildren();
        updateDuplicates();
        updateApply();
        runner.abort();
        clearTimeout(timer);
      }
      input.addEventListener("input", () => {
        markRowPendingForEdit();
        timer = setTimeout(validate, 300);
      });
      if (edit2dBtn) {
        if (window.StudioViewer && typeof window.StudioViewer.draw === "function") {
          edit2dBtn.addEventListener("click", () => {
            window.StudioViewer.draw({
              smiles: input.value.trim(),
              name: rowName(row),
              onApply: (newSmiles, newName) => {
                input.value = String(newSmiles || "").replace(/[\r\n]/g, " ").trim();
                if (nameInput) {
                  nameInput.value = String(newName || "").replace(/[\r\n]+/g, " ").trim() || defaultName;
                }
                markRowPendingForEdit();
                validate();
              },
            });
          });
        } else {
          edit2dBtn.classList.add("hidden");
        }
      }
      box.addEventListener("change", () => {
        row.autoCheckOnValid = false;
        updateApply();
      });
      $("results").append(el);
      return row;
    }

    async function validate() {
      $("retry").classList.add("hidden");
      const pending = rows.filter((row) => {
        const value = row.input.value;
        if (row.checkedValue === value) return false;
        if (!value || value.length > 2048 || /[\s,\x00-\x1f\x7f]/.test(value)) {
          row.localStatus = "error";
          row.canonicalSmiles = null;
          row.initialValidated = true;
          row.box.disabled = true;
          row.box.checked = false;
          const message = t("decimer.invalid");
          row.check.textContent = message;
          row.check.className = "decimer-check error";
          setFieldError(row.input, message, {
            errorEl: row.check,
            focus: false,
            announce: false,
          });
          return false;
        }
        clearFieldError(row.input);
        row.localStatus = "pending";
        row.check.textContent = t("decimer.local");
        row.check.className = "decimer-check";
        return true;
      });
      if (!pending.length) {
        updateDuplicates();
        updateApply();
        return;
      }
      const smiles = pending.map((row) => row.input.value);
      try {
        const outcome = await runner.run(({ signal }) => apiJson("/api/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles }),
          signal,
        }));
        if (outcome.stale) return;
        const items = outcome.result.items;
        if (items.length !== pending.length) throw new Error(t("decimer.interrupted"));
        pending.forEach((row, i) => {
          const item = items[i];
          const valid = Boolean(item.canonical_smiles);
          const incomplete = row.result.incomplete && smiles[i] === row.result.smiles;
          row.checkedValue = smiles[i];
          row.canonicalSmiles = valid ? item.canonical_smiles : null;
          row.box.disabled = !valid || incomplete;
          if (row.box.disabled) {
            row.localStatus = "error";
            row.box.checked = false;
            row.check.className = "decimer-check error";
            const message = incomplete ? t("decimer.incomplete") : t("encode.invalid_smiles");
            row.check.textContent = message;
            setFieldError(row.input, message, {
              errorEl: row.check,
              focus: false,
              announce: false,
            });
          } else {
            row.localStatus = item.eligible ? "eligible" : "warning";
            row.check.className = "decimer-check " + row.localStatus;
            row.check.textContent = item.eligible ? t("decimer.eligible") : t("decimer.ineligible", { reason: tx(item.reason) });
            clearFieldError(row.input);
          }
          // Display only the local drawing, in a non-interactive image context.
          const svg = item.svg ? "data:image/svg+xml;charset=utf-8," + encodeURIComponent(item.svg) : null;
          picture(row.preview, svg, rowName(row) + " · RDKit", "drawing");
        });
        updateDuplicates();
        pending.forEach((row) => {
          if (!row.initialValidated) {
            row.initialValidated = true;
            if (!row.box.disabled && isAutoSelectable(row)) {
              row.box.checked = true;
            }
          } else if (row.autoCheckOnValid) {
            if (!row.box.disabled && !row.duplicateOf) row.box.checked = true;
            row.autoCheckOnValid = false;
          }
        });
        updateApply();
      } catch (err) {
        for (const row of pending) {
          row.localStatus = "error";
          row.canonicalSmiles = null;
          row.check.className = "decimer-check error";
          const message = t("decimer.check_failed", { msg: tx(err.message) });
          row.check.textContent = message;
          setFieldError(row.input, message, {
            errorEl: row.check,
            focus: false,
            announce: false,
          });
        }
        updateDuplicates();
        $("retry").classList.remove("hidden");
        updateApply();
      }
    }

    function review(job) {
      revokePreviewUrl();
      const count = job.results.length;
      status(count ? t("decimer.summary", { count, pages: job.pages, processed: job.pages_processed }) : t("decimer.none"));
      const warnings = job.warnings.slice();
      if (job.truncated) warnings.unshift(t("decimer.truncated", { n: job.structures_dropped }));
      $("warnings").textContent = warnings.join("\n");
      $("hint").classList.toggle("hidden", !count);
      toolbar.classList.toggle("hidden", !count);
      flaggedOnly = false;
      selectedPage = "all";
      rows = job.results.map(makeRow);
      if (pageFilter) {
        pageFilter.replaceChildren();
        const pageCounts = new Map();
        for (const row of rows) {
          const p = row.result.page;
          pageCounts.set(p, (pageCounts.get(p) || 0) + 1);
        }
        const pages = Array.from(pageCounts.keys()).sort((a, b) => a - b);
        if (pages.length > 1) {
          pageFilter.add(new Option(t("decimer.page_all", { n: rows.length }), "all"));
          for (const p of pages) {
            pageFilter.add(new Option(t("decimer.page_option", { page: p, n: pageCounts.get(p) }), String(p)));
          }
          pageFilter.value = "all";
          pageFilter.classList.remove("hidden");
        } else {
          pageFilter.classList.add("hidden");
        }
      }
      $("upload").classList.add("hidden");
      $("review").classList.remove("hidden");
      $("footer").classList.remove("hidden");
      dialog.classList.add("reviewing");
      updateApply();
      $("close").focus();
      validate();
    }

    $("retry").addEventListener("click", validate);
    studioBtn.addEventListener("click", () => {
      const molecules = selected().map((row) => ({ name: rowName(row), smiles: row.checkedValue }));
      if (!molecules.length || !openStudio) return;
      const currentTarget = target;
      dialog.close();
      openStudio(currentTarget, molecules);
    });
    $("apply").addEventListener("click", () => {
      const molecules = selected().map((row) => ({ name: rowName(row), smiles: row.checkedValue }));
      if (!molecules.length) return;
      const currentTarget = target;
      dialog.close();
      append(currentTarget, molecules);
    });
  },
};
