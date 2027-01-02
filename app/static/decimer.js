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
    getPanelSmiles = () => [],
    setFieldError = () => {},
    clearFieldError = () => {},
  }) {
    const $ = (part) => document.getElementById("decimer-" + part);
    const dialog = $("dialog");
    const dropzone = $("dropzone");
    const file = $("file");
    const pickedInfo = $("picked");
    const previewBox = $("preview");
    const progressBox = $("progress");
    const progressQueue = $("progress-queue");
    const progressCount = $("progress-count");
    const progressElapsed = $("progress-elapsed");
    const stopRemainingBtn = $("stop-remaining");
    const stageItems = Array.from(document.querySelectorAll("#decimer-stages li[data-stage]"));
    const consent = $("consent");
    const start = $("start");
    const backToReviewBtn = $("back-to-review");
    const addFilesBtn = $("add-files");
    const studioBtn = $("studio");
    const toolbar = $("toolbar");
    const sortSelect = $("sort");
    const sourceFilter = $("source-filter");
    const pageFilter = $("page-filter");
    const filterFlaggedBtn = $("filter-flagged");
    const nextFlaggedBtn = $("next-flagged");
    const filterEmpty = $("filter-empty");
    const selectionSummary = $("selection-summary");
    const selectionCount = $("selection-count");
    const clearAllBtn = $("clear-all");
    const statusRunner = createLatestRunner("decimer");
    const CONSENT_STORAGE_KEY = "zao.decimer.consentEndpoint";
    const INSPECT_BATCH_SIZE = 36;
    const PIPELINE_STAGES = ["upload", "queued", "render", "segment", "recognise", "check", "crops"];
    const panelKeys = { encode: "history.kind_encode", pred: "history.kind_predict", scaffold: "history.kind_scaffold", search: "history.kind_search" };
    const supportedMimes = new Set(["application/pdf", "image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"]);
    const rasterPreviewMimes = new Set(["image/png", "image/jpeg", "image/webp"]);
    let target, config;
    let queuedFiles = [];
    let previewObjectUrls = [];
    let uploading = false;
    let flaggedOnly = false;
    let selectedSource = "all";
    let selectedPage = "all";
    let sortMode = "order";
    let rows = [];
    let rowOrderSeq = 0;
    let sourceSeq = 0;
    let processedFilesCount = 0;
    let totalPages = 0;
    let totalPagesProcessed = 0;
    let accumulatedWarnings = [];
    let usedDefaultNames = new Set();
    let panelCanonicalSet = new Set();
    let panelCanonicalLoaded = false;
    let panelCanonicalPromise = null;
    let lastFlaggedRow = null;
    let jumpHighlightRow = null;
    let elapsedInterval = null;
    let progressStartedAt = 0;
    let recognizeController = null;
    let recognizeRunId = 0;
    const batchValidateControllers = new Set();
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

    function formatElapsed(ms) {
      const totalSec = Math.max(0, Math.floor(ms / 1000));
      const min = Math.floor(totalSec / 60);
      const sec = totalSec % 60;
      return `${min}:${String(sec).padStart(2, "0")}`;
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

    function revokePreviewUrls() {
      for (const url of previewObjectUrls) {
        URL.revokeObjectURL(url);
      }
      previewObjectUrls = [];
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

    function renderFileBadge(picked, index = -1) {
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
      const displayName = picked.name || (pdf ? t("decimer.pdf_badge") : t("decimer.file_badge"));
      meta.textContent = `${displayName} · ${size}`;
      badge.append(typeTag, meta);
      if (index >= 0) {
        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "decimer-file-badge-remove";
        removeBtn.textContent = "×";
        removeBtn.setAttribute("aria-label", t("decimer.remove_file", { name: displayName }));
        removeBtn.title = t("decimer.remove_file", { name: displayName });
        removeBtn.disabled = uploading;
        removeBtn.addEventListener("click", () => removeQueuedFile(index));
        badge.append(removeBtn);
      }
      return badge;
    }

    function syncQueueControls() {
      if (!queuedFiles.length) {
        consent.checked = false;
        consent.disabled = true;
        start.disabled = true;
        return;
      }
      const preConsented = hasStoredConsent(config?.endpoint);
      consent.checked = consent.checked || preConsented;
      consent.disabled = uploading;
      start.disabled = uploading || !consent.checked;
    }

    function removeQueuedFile(index) {
      if (uploading || index < 0 || index >= queuedFiles.length) return;
      queuedFiles.splice(index, 1);
      updatePickedLabel();
      clearFieldError(file);
      if (!queuedFiles.length) status("");
      syncQueueControls();
      if (!queuedFiles.length) {
        file.focus();
      } else if (previewBox) {
        const removeButtons = previewBox.querySelectorAll(".decimer-file-badge-remove");
        const nextFocus = removeButtons[Math.min(index, removeButtons.length - 1)] || file;
        nextFocus.focus();
      }
    }

    function clearQueuedFiles() {
      if (uploading || !queuedFiles.length) return;
      queuedFiles = [];
      file.value = "";
      updatePickedLabel();
      clearFieldError(file);
      status("");
      syncQueueControls();
      file.focus();
    }

    function updatePickedLabel() {
      revokePreviewUrls();
      if (!queuedFiles.length) {
        pickedInfo.replaceChildren();
        pickedInfo.classList.add("hidden");
        if (previewBox) {
          previewBox.replaceChildren();
          previewBox.classList.add("hidden");
        }
        return;
      }
      const summaryText = document.createElement("span");
      summaryText.className = "decimer-picked-text";
      if (queuedFiles.length === 1) {
        const { file: activeFile, pasted: activeFilePasted } = queuedFiles[0];
        const size = formatBytes(activeFile.size);
        summaryText.textContent = !activeFilePasted && activeFile.name
          ? t("decimer.picked_file", { name: activeFile.name, size })
          : t("decimer.pasted_file", { size });
      } else {
        const totalBytes = queuedFiles.reduce((sum, entry) => sum + entry.file.size, 0);
        summaryText.textContent = t("decimer.picked_multiple", {
          n: queuedFiles.length,
          size: formatBytes(totalBytes),
        });
      }
      const clearQueueBtn = document.createElement("button");
      clearQueueBtn.type = "button";
      clearQueueBtn.id = "decimer-clear-queue";
      clearQueueBtn.className = "btn btn-secondary btn-sm decimer-clear-queue";
      clearQueueBtn.textContent = t("decimer.clear_queue");
      clearQueueBtn.disabled = uploading;
      clearQueueBtn.addEventListener("click", clearQueuedFiles);
      pickedInfo.replaceChildren(summaryText, clearQueueBtn);
      pickedInfo.classList.remove("hidden");

      if (!previewBox) return;
      if (queuedFiles.length === 1) {
        const { file: activeFile } = queuedFiles[0];
        if (isRasterPreviewFile(activeFile)) {
          const url = URL.createObjectURL(activeFile);
          previewObjectUrls.push(url);
          const img = new Image();
          img.className = "decimer-preview-thumb";
          img.alt = t("decimer.preview_alt");
          const currentFile = activeFile;
          img.onerror = () => {
            if (previewObjectUrls.includes(url) && queuedFiles.length === 1 && queuedFiles[0].file === currentFile) {
              revokePreviewUrls();
              previewBox.replaceChildren(renderFileBadge(currentFile, 0));
            }
          };
          img.src = url;
          previewBox.replaceChildren(img, renderFileBadge(activeFile, 0));
        } else {
          previewBox.replaceChildren(renderFileBadge(activeFile, 0));
        }
        previewBox.classList.remove("hidden");
        return;
      }
      const list = document.createElement("div");
      list.className = "decimer-queue-list";
      queuedFiles.forEach((entry, idx) => {
        list.append(renderFileBadge(entry.file, idx));
      });
      previewBox.replaceChildren(list);
      previewBox.classList.remove("hidden");
    }

    function setQueuedFiles(fileList, { pasted = false } = {}) {
      if (!config?.available || file.disabled) {
        file.value = "";
        return false;
      }
      const incoming = Array.from(fileList || []).filter(Boolean);
      if (!incoming.length) {
        if (queuedFiles.length > 0) return false;
        queuedFiles = [];
        updatePickedLabel();
        status("");
        clearFieldError(file);
        consent.checked = false;
        consent.disabled = true;
        start.disabled = true;
        return false;
      }
      const supported = [];
      const rejected = [];
      for (const item of incoming) {
        if (isSupportedFile(item)) supported.push({ file: item, pasted });
        else rejected.push(item);
      }
      if (!supported.length) {
        const message = t("decimer.bad_file");
        status(message, true);
        if (!queuedFiles.length) {
          updatePickedLabel();
          setFieldError(file, message, {
            errorEl: $("status"),
            visualTarget: dropzone,
            focus: false,
            announce: false,
          });
          consent.checked = false;
          consent.disabled = true;
          start.disabled = true;
        }
        return false;
      }
      queuedFiles = queuedFiles.concat(supported);
      updatePickedLabel();
      clearFieldError(file);
      if (rejected.length) {
        const names = rejected.map((item) => item.name || t("decimer.file_badge")).slice(0, 3).join(", ");
        status(t("decimer.partial_rejected", {
          rejected: rejected.length,
          names,
          accepted: supported.length,
        }), true);
      } else {
        status("");
      }
      const preConsented = hasStoredConsent(config?.endpoint);
      consent.checked = consent.checked || preConsented;
      consent.disabled = false;
      start.disabled = !consent.checked;
      return true;
    }

    function updateProgressStage(stage, count = 0) {
      if (!progressBox) return;
      const activeIdx = PIPELINE_STAGES.indexOf(stage);
      for (const li of stageItems) {
        const idx = PIPELINE_STAGES.indexOf(li.dataset.stage);
        const done = activeIdx > idx;
        const active = activeIdx === idx;
        li.classList.toggle("is-done", done);
        li.classList.toggle("is-active", active);
        if (active) li.setAttribute("aria-current", "step");
        else li.removeAttribute("aria-current");
        const stateEl = li.querySelector(".decimer-stage-state");
        if (stateEl) {
          if (done) {
            stateEl.textContent = t("decimer.stage_done");
            stateEl.setAttribute("data-i18n", "decimer.stage_done");
          } else {
            stateEl.textContent = "";
            stateEl.removeAttribute("data-i18n");
          }
        }
      }
      if (progressCount) {
        progressCount.textContent = count > 0 ? t("decimer.count", { n: count }) : "";
      }
    }

    function setProgressElementHidden(el, hidden) {
      if (!el) return;
      const shouldHide = Boolean(hidden);
      if (window.ZaoFocus && typeof window.ZaoFocus.setElementHidden === "function") {
        window.ZaoFocus.setElementHidden(el, shouldHide, {
          fallbacks: [$("apply"), $("close"), toolbar, dialog],
          container: dialog,
        });
      } else {
        el.classList.toggle("hidden", shouldHide);
      }
    }

    function startProgress({ compact = false } = {}) {
      stopProgress();
      if (!progressBox) return;
      progressStartedAt = Date.now();
      if (progressElapsed) progressElapsed.textContent = "0:00";
      progressBox.classList.toggle("is-compact", compact);
      if (stopRemainingBtn) setProgressElementHidden(stopRemainingBtn, !compact);
      progressBox.classList.remove("hidden");
      elapsedInterval = window.setInterval(() => {
        if (progressElapsed) {
          progressElapsed.textContent = formatElapsed(Date.now() - progressStartedAt);
        }
      }, 1000);
    }

    function setProgressCompact(compact) {
      if (!progressBox) return;
      progressBox.classList.toggle("is-compact", compact);
      if (stopRemainingBtn) setProgressElementHidden(stopRemainingBtn, !compact);
    }

    function setProgressFile(index, total, name) {
      if (progressQueue) {
        progressQueue.textContent = t("decimer.queue_progress", {
          current: index + 1,
          total,
          name,
        });
      }
      updateProgressStage("upload", 0);
    }

    function stopProgress() {
      if (elapsedInterval !== null) {
        clearInterval(elapsedInterval);
        elapsedInterval = null;
      }
      if (stopRemainingBtn) setProgressElementHidden(stopRemainingBtn, true);
      if (progressBox) {
        setProgressElementHidden(progressBox, true);
        progressBox.classList.remove("is-compact");
      }
      if (progressQueue) progressQueue.textContent = "";
      if (progressCount) progressCount.textContent = "";
      if (progressElapsed) progressElapsed.textContent = "0:00";
      for (const li of stageItems) {
        li.classList.remove("is-done", "is-active");
        li.removeAttribute("aria-current");
        const stateEl = li.querySelector(".decimer-stage-state");
        if (stateEl) {
          stateEl.textContent = "";
          stateEl.removeAttribute("data-i18n");
        }
      }
    }

    function abortRowEdit(row) {
      if (!row) return;
      if (row.editTimer !== null && row.editTimer !== undefined) {
        clearTimeout(row.editTimer);
        row.editTimer = null;
      }
      if (row.editController) {
        row.editController.abort();
        row.editController = null;
      }
      row.editInFlight = false;
    }

    function abortAllWork() {
      statusRunner.abort();
      recognizeRunId += 1;
      if (recognizeController) {
        recognizeController.abort();
        recognizeController = null;
      }
      for (const ctrl of batchValidateControllers) {
        ctrl.abort();
      }
      batchValidateControllers.clear();
      panelCanonicalPromise = null;
      for (const row of rows) {
        abortRowEdit(row);
        row.batchInFlight = false;
      }
    }

    function confirmDiscard() {
      if (uploading) return window.confirm(t("decimer.confirm_abort_upload"));
      if (rows.length > 0) return window.confirm(t("decimer.confirm_discard_rows", { n: rows.length }));
      return true;
    }

    function clearJumpHighlight() {
      if (jumpHighlightRow) {
        jumpHighlightRow.el.classList.remove("is-jump-target");
        jumpHighlightRow = null;
      }
    }

    function reset() {
      abortAllWork();
      stopProgress();
      uploading = false;
      flaggedOnly = false;
      selectedSource = "all";
      selectedPage = "all";
      sortMode = "order";
      queuedFiles = [];
      revokePreviewUrls();
      clearJumpHighlight();
      lastFlaggedRow = null;
      for (const row of rows) clearFieldError(row.input);
      rows = [];
      rowOrderSeq = 0;
      sourceSeq = 0;
      processedFilesCount = 0;
      totalPages = 0;
      totalPagesProcessed = 0;
      accumulatedWarnings = [];
      usedDefaultNames = new Set();
      panelCanonicalSet = new Set();
      panelCanonicalLoaded = false;
      panelCanonicalPromise = null;
      clearFieldError(file);
      file.value = "";
      file.disabled = !config?.available;
      dropzone.classList.remove("is-dragover");
      updatePickedLabel();
      consent.checked = false;
      consent.disabled = true;
      start.disabled = true;
      start.classList.remove("hidden");
      if (backToReviewBtn) backToReviewBtn.classList.add("hidden");
      if (addFilesBtn) addFilesBtn.disabled = false;
      $("cancel").classList.add("hidden");
      $("apply").disabled = true;
      studioBtn.disabled = true;
      if (selectionSummary) selectionSummary.classList.add("hidden");
      if (selectionCount) selectionCount.textContent = "";
      if (clearAllBtn) clearAllBtn.disabled = true;
      toolbar.classList.add("hidden");
      if (sortSelect) sortSelect.value = "order";
      if (sourceFilter) {
        sourceFilter.replaceChildren();
        sourceFilter.classList.add("hidden");
      }
      if (pageFilter) {
        pageFilter.replaceChildren();
        pageFilter.classList.add("hidden");
      }
      filterFlaggedBtn.setAttribute("aria-pressed", "false");
      if (nextFlaggedBtn) nextFlaggedBtn.disabled = true;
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

    function openAddFilesView() {
      stopProgress();
      queuedFiles = [];
      revokePreviewUrls();
      clearFieldError(file);
      file.value = "";
      file.disabled = !config?.available;
      dropzone.classList.remove("is-dragover");
      updatePickedLabel();
      const preConsented = hasStoredConsent(config?.endpoint);
      consent.checked = preConsented;
      consent.disabled = true;
      start.disabled = true;
      start.classList.remove("hidden");
      $("cancel").classList.add("hidden");
      if (backToReviewBtn) backToReviewBtn.classList.toggle("hidden", rows.length === 0);
      $("review").classList.add("hidden");
      $("footer").classList.add("hidden");
      $("upload").classList.remove("hidden");
      dialog.classList.remove("reviewing");
      status("");
      file.focus();
    }

    function showReviewView({ keepProgress = false, focusClose = true } = {}) {
      if (!keepProgress) stopProgress();
      revokePreviewUrls();
      if (backToReviewBtn) backToReviewBtn.classList.add("hidden");
      $("upload").classList.add("hidden");
      $("review").classList.remove("hidden");
      $("footer").classList.remove("hidden");
      dialog.classList.add("reviewing");
      updateApply();
      if (focusClose) $("close").focus();
    }

    async function open(panel) {
      target = panel;
      config = null;
      reset();
      $("endpoint").textContent = "";
      status(t("common.loading"));
      dialog.showModal();
      try {
        const outcome = await statusRunner.run(({ signal }) => apiJson("/api/decimer/status", { signal }));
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
        revokePreviewUrls();
        stopProgress();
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
    if (addFilesBtn) {
      addFilesBtn.addEventListener("click", () => {
        if (uploading || !config?.available) return;
        openAddFilesView();
      });
    }
    if (backToReviewBtn) {
      backToReviewBtn.addEventListener("click", () => {
        if (uploading || !rows.length) return;
        status("");
        showReviewView();
      });
    }

    file.addEventListener("change", () => {
      const selectedFiles = Array.from(file.files || []);
      file.value = "";
      setQueuedFiles(selectedFiles, { pasted: false });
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
      const dropped = e.dataTransfer?.files;
      if (!dropped || !dropped.length) return;
      file.value = "";
      if (setQueuedFiles(dropped, { pasted: false })) (consent.checked ? start : consent).focus();
    });

    document.addEventListener("paste", (e) => {
      if (!dialog.open || !config?.available || file.disabled || $("upload").classList.contains("hidden")) return;
      const dt = e.clipboardData;
      if (!dt) return;
      let pastedFiles = dt.files && dt.files.length ? Array.from(dt.files) : [];
      if (!pastedFiles.length && dt.items) {
        for (const item of dt.items) {
          if (item.kind === "file") {
            const candidate = item.getAsFile();
            if (candidate) pastedFiles.push(candidate);
          }
        }
      }
      if (!pastedFiles.length) return;
      e.preventDefault();
      file.value = "";
      if (setQueuedFiles(pastedFiles, { pasted: true })) (consent.checked ? start : consent).focus();
    });

    consent.addEventListener("change", () => {
      setStoredConsentEndpoint(consent.checked ? (config?.endpoint || "") : "");
      start.disabled = !consent.checked || !queuedFiles.length;
    });

    async function recognizeFile(fileObj, { signal, isCurrent, updateStatus = true }) {
      const response = await fetch("/api/decimer/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream", "X-ZAO-DECIMER-Consent": config.endpoint },
        body: fileObj,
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
      const stages = [...PIPELINE_STAGES, "running"];
      while (isCurrent()) {
        const { value, done } = await reader.read();
        if (!isCurrent()) return null;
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
          if (PIPELINE_STAGES.includes(stage)) {
            updateProgressStage(stage, event.count || 0);
          }
          if (updateStatus) status(t("decimer." + stage) + count);
        }
        if (done) throw new Error(t("decimer.interrupted"));
        if (tail) fragments.push(tail);
      }
      return null;
    }

    function endUpload() {
      stopProgress();
      uploading = false;
      file.disabled = false;
      consent.disabled = !queuedFiles.length;
      start.disabled = !consent.checked || !queuedFiles.length;
      start.classList.remove("hidden");
      if (backToReviewBtn) backToReviewBtn.classList.toggle("hidden", rows.length === 0);
      if (addFilesBtn) addFilesBtn.disabled = false;
      $("cancel").classList.add("hidden");
      updatePickedLabel();
    }

    function stopRemainingRecognition() {
      if (!uploading) return;
      recognizeRunId += 1;
      if (recognizeController) {
        recognizeController.abort();
        recognizeController = null;
      }
      uploading = false;
      stopProgress();
      if (addFilesBtn) addFilesBtn.disabled = false;
      status(t("decimer.queue_cancelled_partial", { n: rows.length }));
      const nextFocus = !$("apply").disabled ? $("apply") : $("close");
      nextFocus.focus();
    }

    if (stopRemainingBtn) {
      stopRemainingBtn.addEventListener("click", stopRemainingRecognition);
    }

    $("cancel").addEventListener("click", () => {
      recognizeRunId += 1;
      if (recognizeController) {
        recognizeController.abort();
        recognizeController = null;
      }
      endUpload();
      status(t("common.cancelled"));
      start.disabled ? consent.focus() : start.focus();
    });

    start.addEventListener("click", async () => {
      if (!consent.checked || consent.disabled || !queuedFiles.length) return;
      const batch = queuedFiles.slice();
      const isAppending = rows.length > 0;
      const runId = ++recognizeRunId;
      const controller = new AbortController();
      recognizeController = controller;
      let reviewOpened = false;
      const pendingWarnings = [];
      uploading = true;
      start.disabled = true;
      start.classList.add("hidden");
      if (backToReviewBtn) backToReviewBtn.classList.add("hidden");
      if (addFilesBtn) addFilesBtn.disabled = true;
      file.disabled = consent.disabled = true;
      updatePickedLabel();
      $("cancel").classList.remove("hidden");
      $("cancel").focus();
      startProgress({ compact: false });
      try {
        for (let i = 0; i < batch.length; i++) {
          if (runId !== recognizeRunId || controller.signal.aborted) return;
          const entry = batch[i];
          const hasMoreFiles = i + 1 < batch.length;
          const sourceId = ++sourceSeq;
          const sourceName = entry.file.name || (
            entry.pasted ? t("decimer.pasted_source", { n: sourceId }) : t("decimer.file_source", { n: sourceId })
          );
          setProgressFile(i, batch.length, sourceName);
          if (!reviewOpened) status(t("decimer.upload"));
          try {
            const job = await recognizeFile(entry.file, {
              signal: controller.signal,
              isCurrent: () => runId === recognizeRunId && !controller.signal.aborted,
              updateStatus: !reviewOpened,
            });
            if (runId !== recognizeRunId || controller.signal.aborted || !job) return;
            const extraWarnings = pendingWarnings.splice(0);
            if (!reviewOpened) {
              reviewOpened = true;
              review([{ job, sourceName, sourceId }], {
                append: isAppending,
                extraWarnings,
                keepProgress: hasMoreFiles,
                focusClose: true,
              });
              if (hasMoreFiles) {
                setProgressCompact(true);
              }
            } else {
              review([{ job, sourceName, sourceId }], {
                append: true,
                extraWarnings,
                keepProgress: hasMoreFiles,
                focusClose: false,
              });
            }
          } catch (err) {
            if (controller.signal.aborted || err.name === "AbortError") return;
            if (batch.length === 1) throw err;
            const warningText = t("decimer.file_failed", { name: sourceName, msg: tx(err.message) });
            if (reviewOpened) {
              accumulatedWarnings.push(warningText);
              $("warnings").textContent = accumulatedWarnings.join("\n");
            } else {
              pendingWarnings.push(warningText);
            }
          }
        }
        if (runId !== recognizeRunId || controller.signal.aborted) return;
        recognizeController = null;
        uploading = false;
        stopProgress();
        if (addFilesBtn) addFilesBtn.disabled = false;
        if (!reviewOpened) {
          endUpload();
          status(pendingWarnings.join(" ") || t("decimer.interrupted"), true);
          start.disabled ? consent.focus() : start.focus();
          return;
        }
        if (pendingWarnings.length) {
          accumulatedWarnings.push(...pendingWarnings);
          $("warnings").textContent = accumulatedWarnings.join("\n");
        }
        updateReviewSummaryStatus();
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (runId !== recognizeRunId) return;
        recognizeController = null;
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
        !row.duplicateOf &&
        !row.panelDuplicate;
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

    function orderedRows() {
      if (sortMode === "confidence-asc") {
        return rows.slice().sort((a, b) => {
          const ca = Number.isFinite(a.result.confidence) ? a.result.confidence : -1;
          const cb = Number.isFinite(b.result.confidence) ? b.result.confidence : -1;
          if (ca !== cb) return ca - cb;
          return a.orderIndex - b.orderIndex;
        });
      }
      return rows.slice().sort((a, b) => a.orderIndex - b.orderIndex);
    }

    function applySortOrder() {
      const container = $("results");
      if (!container) return;
      const ordered = orderedRows();
      const activeEl = document.activeElement;
      const focusInContainer = Boolean(activeEl && container.contains(activeEl));
      let selectionStart = null;
      let selectionEnd = null;
      let selectionDirection = null;
      if (
        focusInContainer &&
        typeof activeEl.selectionStart === "number" &&
        typeof activeEl.selectionEnd === "number"
      ) {
        try {
          selectionStart = activeEl.selectionStart;
          selectionEnd = activeEl.selectionEnd;
          selectionDirection = activeEl.selectionDirection || "none";
        } catch {
          selectionStart = null;
          selectionEnd = null;
        }
      }
      // Reconcile children in place so existing rows stay attached and keep input focus/caret.
      for (let i = 0; i < ordered.length; i++) {
        const targetEl = ordered[i].el;
        const currentEl = container.children[i] || null;
        if (currentEl === targetEl) continue;
        container.insertBefore(targetEl, currentEl);
      }
      if (focusInContainer && activeEl.isConnected && document.activeElement !== activeEl) {
        if (window.ZaoFocus && typeof window.ZaoFocus.focusProgrammatic === "function") {
          window.ZaoFocus.focusProgrammatic(activeEl, { preventScroll: true });
        } else if (typeof activeEl.focus === "function") {
          try {
            activeEl.focus({ preventScroll: true });
          } catch {
            activeEl.focus();
          }
        }
        if (selectionStart !== null && selectionEnd !== null && typeof activeEl.setSelectionRange === "function") {
          try {
            activeEl.setSelectionRange(selectionStart, selectionEnd, selectionDirection || undefined);
          } catch {
            // Some input types do not support selection ranges.
          }
        }
      }
    }

    function isRowVisible(row) {
      const matchesSource = selectedSource === "all" || String(row.sourceId) === selectedSource;
      const matchesPage = selectedPage === "all" || String(row.result.page) === selectedPage;
      return matchesSource && matchesPage && (!flaggedOnly || isFlagged(row));
    }

    function visibleRows() {
      return orderedRows().filter(isRowVisible);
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
      if (row.panelDuplicate) {
        const panelBadge = document.createElement("span");
        panelBadge.className = "decimer-panel-dup-badge";
        panelBadge.textContent = t("decimer.duplicate_in_panel", { panel: t(panelKeys[target]) });
        row.flagsEl.append(panelBadge);
      }
      if (row.duplicateOf) {
        const badge = document.createElement("span");
        badge.className = "decimer-dup-badge";
        badge.textContent = t("decimer.duplicate_of", { first: row.duplicateOf.label });
        row.flagsEl.append(badge);
      }
      row.el.classList.toggle("is-panel-duplicate", Boolean(row.panelDuplicate));
      row.el.classList.toggle("is-duplicate", Boolean(row.duplicateOf || row.panelDuplicate));
    }

    function updateDuplicates() {
      const firstByCanonical = new Map();
      for (const row of rows) {
        const key = !row.box.disabled && row.canonicalSmiles ? row.canonicalSmiles : null;
        row.panelDuplicate = Boolean(key && panelCanonicalSet.has(key));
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
      const scopedRows = rows.filter((row) =>
        (selectedSource === "all" || String(row.sourceId) === selectedSource) &&
        (selectedPage === "all" || String(row.result.page) === selectedPage),
      );
      const flaggedCount = scopedRows.filter(isFlagged).length;
      filterFlaggedBtn.textContent = t("decimer.flagged_only", { n: flaggedCount });
      filterFlaggedBtn.setAttribute("aria-pressed", String(flaggedOnly));
      const visible = visibleRows();
      const visibleSet = new Set(visible);
      for (const row of rows) {
        row.el.classList.toggle("hidden", !visibleSet.has(row));
      }
      const visibleCount = visible.length;
      const isFiltered = flaggedOnly || selectedSource !== "all" || selectedPage !== "all";
      const showFilterEmpty = isFiltered && visibleCount === 0;
      const wasFilterEmptyHidden = filterEmpty.classList.contains("hidden");
      filterEmpty.classList.toggle("hidden", !showFilterEmpty);
      if (showFilterEmpty) {
        let msg;
        if (selectedSource !== "all") {
          const sourceRow = rows.find((row) => String(row.sourceId) === selectedSource);
          const sourceLabel = sourceRow ? sourceRow.sourceName : selectedSource;
          msg = selectedPage === "all"
            ? t("decimer.source_flagged_empty", { name: sourceLabel })
            : t("decimer.source_page_flagged_empty", { name: sourceLabel, page: selectedPage });
        } else {
          msg = selectedPage === "all"
            ? t("decimer.flagged_empty")
            : t("decimer.page_flagged_empty", { page: selectedPage });
        }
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
      const toolbarFallbacks = [
        selectValidBtn,
        selectHighBtn,
        filterFlaggedBtn,
        sourceFilter,
        pageFilter,
        sortSelect,
        nextFlaggedBtn,
        toolbar,
      ];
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
      setToolbarButtonDisabled(nextFlaggedBtn, !visible.some(isFlagged));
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
        addFilesBtn,
        $("select-valid"),
        $("select-high"),
        filterFlaggedBtn,
        sourceFilter,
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
    if (sortSelect) {
      sortSelect.addEventListener("change", () => {
        sortMode = sortSelect.value === "confidence-asc" ? "confidence-asc" : "order";
        applySortOrder();
        updateToolbar();
      });
    }
    if (nextFlaggedBtn) {
      nextFlaggedBtn.addEventListener("click", () => {
        const flaggedVisible = visibleRows().filter(isFlagged);
        if (!flaggedVisible.length) return;
        const currentIdx = lastFlaggedRow ? flaggedVisible.indexOf(lastFlaggedRow) : -1;
        const nextRow = flaggedVisible[(currentIdx + 1) % flaggedVisible.length];
        lastFlaggedRow = nextRow;
        clearJumpHighlight();
        jumpHighlightRow = nextRow;
        nextRow.el.classList.add("is-jump-target");
        if (typeof nextRow.el.scrollIntoView === "function") {
          nextRow.el.scrollIntoView({ block: "nearest", behavior: "auto" });
        }
        nextRow.input.focus();
      });
    }
    if (sourceFilter) {
      sourceFilter.addEventListener("change", () => {
        selectedSource = sourceFilter.value || "all";
        rebuildPageFilter();
        updateApply();
      });
    }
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

    function updateRevertButton(row) {
      if (!row.revertBtn) return;
      const modified = row.input.value !== row.originalSmiles;
      if (!modified && document.activeElement === row.revertBtn) {
        if (window.ZaoFocus && typeof window.ZaoFocus.focusProgrammatic === "function") {
          window.ZaoFocus.focusProgrammatic(row.input);
        } else {
          row.input.focus();
        }
      }
      row.revertBtn.classList.toggle("hidden", !modified);
    }

    function sanitizeSourceStem(sourceName) {
      const raw = String(sourceName || "").trim();
      if (!raw) return "DECIMER";
      const withoutExt = raw.replace(/\.[a-z0-9]{1,8}$/i, "");
      const cleaned = withoutExt
        .replace(/[^\p{L}\p{N}_-]+/gu, "_")
        .replace(/^[_-]+|[_-]+$/g, "")
        .slice(0, 40);
      return cleaned || "DECIMER";
    }

    function uniqueDefaultName(sourceName, page, index) {
      const stem = sanitizeSourceStem(sourceName);
      const base = `${stem}_p${page}_${index + 1}`;
      if (!usedDefaultNames.has(base)) {
        usedDefaultNames.add(base);
        return base;
      }
      let suffix = 2;
      while (usedDefaultNames.has(`${stem}_${suffix}_p${page}_${index + 1}`)) suffix += 1;
      const unique = `${stem}_${suffix}_p${page}_${index + 1}`;
      usedDefaultNames.add(unique);
      return unique;
    }

    function makeRow(result, sourceName = "", sourceId = 0) {
      const el = $("row-template").content.firstElementChild.cloneNode(true);
      const box = el.querySelector('[type="checkbox"]');
      const sourceBadge = el.querySelector(".decimer-source-badge");
      const nameInput = el.querySelector(".decimer-name-input");
      const edit2dBtn = el.querySelector(".decimer-edit-2d");
      const revertBtn = el.querySelector(".decimer-revert");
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
      const defaultName = uniqueDefaultName(sourceName, result.page, result.index);
      const label = t("decimer.molecule", { page: result.page, n: result.index + 1 });
      el.querySelector("strong").textContent = label;
      if (sourceBadge && sourceName) {
        sourceBadge.textContent = sourceName;
        sourceBadge.title = sourceName;
        sourceBadge.classList.remove("hidden");
      }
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
      if (revertBtn) {
        const revertLabel = t("decimer.revert_ocr");
        revertBtn.textContent = revertLabel;
        revertBtn.setAttribute("aria-label", label + " · " + revertLabel);
      }
      const originalSmiles = result.smiles.replace(/[\r\n]/g, " ");
      input.setAttribute("aria-label", label + " · SMILES");
      input.value = originalSmiles;
      const row = {
        el,
        orderIndex: rowOrderSeq++,
        sourceId,
        sourceName,
        crop,
        originalSmiles,
        defaultName,
        label,
        box,
        nameInput,
        edit2dBtn,
        revertBtn,
        input,
        flagsEl,
        staticFlags,
        check,
        preview,
        result,
        checkedValue: null,
        canonicalSmiles: null,
        duplicateOf: null,
        panelDuplicate: false,
        localStatus: "pending",
        initialValidated: false,
        autoCheckOnValid: false,
        editTimer: null,
        editController: null,
        editSeq: 0,
        editInFlight: false,
        batchInFlight: false,
      };
      renderRowFlags(row);
      function markRowPendingForEdit({ autoCheck = true, initialValidated = true } = {}) {
        abortRowEdit(row);
        clearFieldError(input);
        row.initialValidated = initialValidated;
        row.autoCheckOnValid = autoCheck;
        row.editInFlight = true;
        box.checked = false;
        box.disabled = true;
        row.checkedValue = null;
        row.canonicalSmiles = null;
        row.localStatus = "pending";
        check.textContent = t("decimer.local");
        check.className = "decimer-check";
        preview.disabled = true;
        preview.replaceChildren();
        updateRevertButton(row);
        updateDuplicates();
        updateApply();
      }
      input.addEventListener("input", () => {
        markRowPendingForEdit({ autoCheck: true, initialValidated: true });
        row.editTimer = window.setTimeout(() => {
          row.editTimer = null;
          validateRow(row);
        }, 300);
      });
      if (revertBtn) {
        revertBtn.addEventListener("click", () => {
          input.value = row.originalSmiles;
          markRowPendingForEdit({ autoCheck: false, initialValidated: false });
          validateRow(row);
        });
      }
      if (edit2dBtn) {
        if (window.StudioViewer && typeof window.StudioViewer.draw === "function") {
          edit2dBtn.addEventListener("click", () => {
            window.StudioViewer.draw({
              smiles: input.value.trim(),
              name: rowName(row),
              referenceImage: row.crop,
              onApply: (newSmiles, newName) => {
                input.value = String(newSmiles || "").replace(/[\r\n]/g, " ").trim();
                if (nameInput) {
                  nameInput.value = String(newName || "").replace(/[\r\n]+/g, " ").trim() || defaultName;
                }
                markRowPendingForEdit({ autoCheck: true, initialValidated: true });
                validateRow(row);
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

    function applyClientInvalidToRow(row) {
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
    }

    function applyInspectItemToRow(row, expectedSmiles, item) {
      const valid = Boolean(item?.canonical_smiles);
      const incomplete = row.result.incomplete && expectedSmiles === row.result.smiles;
      row.checkedValue = expectedSmiles;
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
      const svg = item?.svg ? "data:image/svg+xml;charset=utf-8," + encodeURIComponent(item.svg) : null;
      picture(row.preview, svg, rowName(row) + " · RDKit", "drawing");
    }

    function finalizeRowAutoCheck(row) {
      if (!row.initialValidated) {
        row.initialValidated = true;
        if (!row.box.disabled && isAutoSelectable(row)) {
          row.box.checked = true;
        }
      } else if (row.autoCheckOnValid) {
        if (!row.box.disabled && !row.duplicateOf && !row.panelDuplicate) row.box.checked = true;
        row.autoCheckOnValid = false;
      }
    }

    function applyCheckErrorToRow(row, err) {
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

    async function inspectSmilesBatched(smilesList, { signal, onChunk } = {}) {
      const allItems = [];
      for (let offset = 0; offset < smilesList.length; offset += INSPECT_BATCH_SIZE) {
        const chunk = smilesList.slice(offset, offset + INSPECT_BATCH_SIZE);
        const result = await apiJson("/api/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles: chunk }),
          signal,
        });
        const items = Array.isArray(result?.items) ? result.items : [];
        if (items.length !== chunk.length) throw new Error(t("decimer.interrupted"));
        allItems.push(...items);
        if (typeof onChunk === "function") {
          onChunk({ items, offset, chunk });
        }
      }
      return allItems;
    }

    function getValidPanelSmiles() {
      return Array.from(new Set(
        (Array.isArray(getPanelSmiles(target)) ? getPanelSmiles(target) : [])
          .map((s) => String(s || "").trim())
          .filter((s) => s && s.length <= 2048 && !/[\s,\x00-\x1f\x7f]/.test(s)),
      ));
    }

    async function ensurePanelCanonicalLoaded(signal) {
      if (panelCanonicalLoaded) return;
      if (panelCanonicalPromise) {
        await panelCanonicalPromise;
        return;
      }
      const validPanel = getValidPanelSmiles();
      if (!validPanel.length) {
        panelCanonicalLoaded = true;
        return;
      }
      const loadPromise = inspectSmilesBatched(validPanel, { signal })
        .then((panelItems) => {
          for (const item of panelItems) {
            if (item?.canonical_smiles) panelCanonicalSet.add(item.canonical_smiles);
          }
          panelCanonicalLoaded = true;
        })
        .finally(() => {
          if (panelCanonicalPromise === loadPromise) panelCanonicalPromise = null;
        });
      panelCanonicalPromise = loadPromise;
      await loadPromise;
    }

    async function validateRow(row) {
      if (!rows.includes(row)) return;
      const value = row.input.value;
      if (!value || value.length > 2048 || /[\s,\x00-\x1f\x7f]/.test(value)) {
        row.editInFlight = false;
        applyClientInvalidToRow(row);
        updateDuplicates();
        updateApply();
        return;
      }
      abortRowEdit(row);
      clearFieldError(row.input);
      row.localStatus = "pending";
      row.check.textContent = t("decimer.local");
      row.check.className = "decimer-check";
      const controller = new AbortController();
      row.editController = controller;
      row.editInFlight = true;
      const seq = ++row.editSeq;
      try {
        const result = await apiJson("/api/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles: [value] }),
          signal: controller.signal,
        });
        if (seq !== row.editSeq || controller.signal.aborted || !rows.includes(row)) return;
        const items = Array.isArray(result?.items) ? result.items : [];
        if (items.length !== 1) throw new Error(t("decimer.interrupted"));
        row.editController = null;
        row.editInFlight = false;
        applyInspectItemToRow(row, value, items[0]);
        updateDuplicates();
        finalizeRowAutoCheck(row);
        updateApply();
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (seq !== row.editSeq || !rows.includes(row)) return;
        row.editController = null;
        row.editInFlight = false;
        applyCheckErrorToRow(row, err);
        updateDuplicates();
        $("retry").classList.remove("hidden");
        updateApply();
      }
    }

    async function validate(targetRows = rows) {
      $("retry").classList.add("hidden");
      const candidateRows = Array.isArray(targetRows) ? targetRows : rows;
      const pending = candidateRows.filter((row) => {
        if (row.editInFlight || row.batchInFlight) return false;
        const value = row.input.value;
        if (row.checkedValue === value) return false;
        if (!value || value.length > 2048 || /[\s,\x00-\x1f\x7f]/.test(value)) {
          applyClientInvalidToRow(row);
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
      const validPanel = !panelCanonicalLoaded ? getValidPanelSmiles() : [];
      const controller = new AbortController();
      batchValidateControllers.add(controller);
      for (const row of pending) row.batchInFlight = true;
      let nextOffset = 0;
      try {
        const inlinePanel = validPanel.length > 0 && smiles.length + validPanel.length <= INSPECT_BATCH_SIZE;
        if (validPanel.length > 0 && !inlinePanel) {
          await ensurePanelCanonicalLoaded(controller.signal);
          if (controller.signal.aborted) return;
        }
        const requestSmiles = inlinePanel ? smiles.concat(validPanel) : smiles;
        await inspectSmilesBatched(requestSmiles, {
          signal: controller.signal,
          onChunk: ({ items, offset }) => {
            if (controller.signal.aborted) return;
            if (inlinePanel && !panelCanonicalLoaded) {
              for (const item of items.slice(smiles.length)) {
                if (item?.canonical_smiles) panelCanonicalSet.add(item.canonical_smiles);
              }
              panelCanonicalLoaded = true;
            }
            const rowCount = inlinePanel ? smiles.length : items.length;
            const appliedRows = [];
            for (let i = 0; i < rowCount; i++) {
              const row = pending[offset + i];
              const expected = smiles[offset + i];
              if (!row || !rows.includes(row)) continue;
              row.batchInFlight = false;
              // Skip if user edited this row while the batch chunk was in flight.
              if (row.editInFlight || row.input.value !== expected) continue;
              applyInspectItemToRow(row, expected, items[i]);
              appliedRows.push(row);
            }
            nextOffset = offset + rowCount;
            updateDuplicates();
            for (const row of appliedRows) {
              finalizeRowAutoCheck(row);
            }
            updateApply();
          },
        });
      } catch (err) {
        if (err && err.name === "AbortError") return;
        for (let i = nextOffset; i < pending.length; i++) {
          const row = pending[i];
          if (!row || !rows.includes(row)) continue;
          row.batchInFlight = false;
          if (row.editInFlight || row.input.value !== smiles[i]) continue;
          applyCheckErrorToRow(row, err);
        }
        updateDuplicates();
        $("retry").classList.remove("hidden");
        updateApply();
      } finally {
        for (const row of pending) row.batchInFlight = false;
        batchValidateControllers.delete(controller);
      }
    }

    function rebuildSourceFilter() {
      if (!sourceFilter) return;
      const prevSelected = selectedSource;
      sourceFilter.replaceChildren();
      const sourceEntries = new Map();
      for (const row of rows) {
        const key = String(row.sourceId);
        const existing = sourceEntries.get(key);
        if (existing) {
          existing.count += 1;
        } else {
          sourceEntries.set(key, { key, name: row.sourceName || key, count: 1 });
        }
      }
      if (sourceEntries.size > 1) {
        sourceFilter.add(new Option(t("decimer.source_all", { n: rows.length }), "all"));
        for (const entry of sourceEntries.values()) {
          sourceFilter.add(new Option(t("decimer.source_option", { name: entry.name, n: entry.count }), entry.key));
        }
        selectedSource = prevSelected !== "all" && sourceEntries.has(prevSelected) ? prevSelected : "all";
        sourceFilter.value = selectedSource;
        sourceFilter.classList.remove("hidden");
      } else {
        selectedSource = "all";
        sourceFilter.classList.add("hidden");
      }
    }

    function rebuildPageFilter() {
      if (!pageFilter) return;
      const prevSelected = selectedPage;
      pageFilter.replaceChildren();
      const scopedRows = selectedSource === "all"
        ? rows
        : rows.filter((row) => String(row.sourceId) === selectedSource);
      const pageCounts = new Map();
      for (const row of scopedRows) {
        const p = row.result.page;
        pageCounts.set(p, (pageCounts.get(p) || 0) + 1);
      }
      const pages = Array.from(pageCounts.keys()).sort((a, b) => a - b);
      if (pages.length > 1) {
        pageFilter.add(new Option(t("decimer.page_all", { n: scopedRows.length }), "all"));
        for (const p of pages) {
          pageFilter.add(new Option(t("decimer.page_option", { page: p, n: pageCounts.get(p) }), String(p)));
        }
        selectedPage = prevSelected !== "all" && pageCounts.has(Number(prevSelected)) ? prevSelected : "all";
        pageFilter.value = selectedPage;
        pageFilter.classList.remove("hidden");
      } else {
        selectedPage = "all";
        pageFilter.classList.add("hidden");
      }
    }

    function updateReviewSummaryStatus({ cancelledPartial = false } = {}) {
      const count = rows.length;
      if (cancelledPartial) {
        status(t("decimer.queue_cancelled_partial", { n: count }));
      } else if (!count) {
        status(t("decimer.none"));
      } else if (processedFilesCount > 1) {
        status(t("decimer.summary_multi", {
          files: processedFilesCount,
          processed: totalPagesProcessed,
          pages: totalPages,
          count,
        }));
      } else {
        status(t("decimer.summary", {
          count,
          pages: totalPages,
          processed: totalPagesProcessed,
        }));
      }
    }

    function review(
      completedJobs,
      {
        append: appendMode = false,
        extraWarnings = [],
        cancelledPartial = false,
        keepProgress = false,
        focusClose = true,
      } = {},
    ) {
      const bodyEl = dialog.querySelector(".decimer-body");
      const prevScrollTop = appendMode && bodyEl ? bodyEl.scrollTop : 0;
      if (!keepProgress) stopProgress();
      revokePreviewUrls();
      queuedFiles = [];
      file.value = "";
      updatePickedLabel();
      if (!appendMode) {
        for (const row of rows) {
          abortRowEdit(row);
          clearFieldError(row.input);
        }
        rows = [];
        usedDefaultNames = new Set();
        $("results").replaceChildren();
        flaggedOnly = false;
        selectedSource = "all";
        selectedPage = "all";
        sortMode = "order";
        if (sortSelect) sortSelect.value = "order";
        processedFilesCount = 0;
        totalPages = 0;
        totalPagesProcessed = 0;
        accumulatedWarnings = [];
        lastFlaggedRow = null;
        clearJumpHighlight();
      }
      const newWarnings = extraWarnings.slice();
      const addedRows = [];
      for (const { job, sourceName, sourceId } of completedJobs) {
        processedFilesCount += 1;
        totalPages += job.pages || 0;
        totalPagesProcessed += job.pages_processed || 0;
        if (job.truncated) newWarnings.push(t("decimer.truncated", { n: job.structures_dropped }));
        if (Array.isArray(job.warnings) && job.warnings.length) {
          newWarnings.push(...job.warnings);
        }
        for (const result of (job.results || [])) {
          const row = makeRow(result, sourceName, sourceId);
          rows.push(row);
          addedRows.push(row);
        }
      }
      accumulatedWarnings.push(...newWarnings);
      const count = rows.length;
      updateReviewSummaryStatus({ cancelledPartial });
      $("warnings").textContent = accumulatedWarnings.join("\n");
      $("hint").classList.toggle("hidden", !count);
      toolbar.classList.toggle("hidden", !count);
      rebuildSourceFilter();
      rebuildPageFilter();
      applySortOrder();
      showReviewView({ keepProgress, focusClose });
      if (appendMode && bodyEl) {
        bodyEl.scrollTop = prevScrollTop;
      }
      validate(addedRows);
    }

    $("retry").addEventListener("click", () => validate(rows));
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
