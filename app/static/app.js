(() => {
  const state = {
    engine: "windows",
    presets: null,
    trainCsvData: null,
    trainDataset: null, // { smiles, y, names }
    trainDatasetCleaned: false,
    wavelensSnapshot: null,
    inspectTimer: null,
    systemTimer: null,
    queueTimer: null,
    isShutdown: false,
    activeTab: "tab-btn-encode",
    librariesLoaded: false,
    librariesLoadedAt: 0,
    librariesStale: false,
    lastOutputsSig: null,
    domSigs: {
      systemCards: null,
      systemModels: null,
      systemLibraries: null,
      systemOutputs: null,
      modelsDropdown: null,
      queuePanel: null,
    },
    systemOrphanedModels: [],
    systemOutputsQuery: "",
    systemOutputsOffset: 0,
    systemOutputsLimit: 25,
    systemOutputsPage: null,
    systemOutputsPending: false,
    systemOutputsTimer: null,
    manualSystemRefreshPending: false,
    egmofStatus: null,
    egmofMofs: [],
    egmofExtracted: null,
    egmofMofCsvName: null,
    lastSystem: null,
    lastSystemOk: null,
    lastInspect: null,
    lastEncodeStatus: null,
    lastTrainDatasetInfo: null,
    lastTrainStatus: null,
    lastTrainResult: null,
    lastPredictResult: null,
    encodeSelected: new Set(),
    predictSelected: new Set(),
    predictFilterTimer: null,
    lastScaffoldResult: null,
    scaffoldSelected: new Set(),
    searchSelected: new Set(),
    searchHitEntries: [],
    searchValidCount: 0,
    searchSelectedKeyCounts: new Map(),
    searchBatchEmptyOrErrorQueries: [],
    workflowChain: null,
    clusterPickedSelected: new Set(),
    clusterRepsSelected: new Set(),
    clusterPickedValidCount: 0,
    clusterRepsValidCount: 0,
    egmofMofSelected: new Set(),
    egmofLinkerSelected: new Set(),
    clusterFocusedLegend: null,
    lastEgmofMetrics: null,
    lastEgmofGenStatus: null,
    lastLibraryMolecules: null,
    molPending: false,
    molQuery: "",
    molOffset: 0,
    molLimit: 200,
    molFilterTimer: null,
    selectedQueryIndex: null,
    lastSearchStatus: null,
    lastSearchResult: null,
    lastClusterStatus: null,
    lastClusterResult: null,
    clusterBridgeSource: "picked",
    lastQueue: null,
    lastQueueNowKey: "idle",
    lastHistory: null,
    paletteHistory: null,
    paletteHistoryLoaded: false,
    paletteHistoryLoadedAt: 0,
    paletteHistoryStale: false,
    hardwareProfile: null,
    hasSavedSession: false,
    hwDefaultsAutoApplied: false,
    modelsByName: {},
    trainCsvFileName: null,
    trainTargetProfile: null,
    trainPreflight: null,
    trainPreflightLoading: false,
    trainPreflightError: null,
    predictPreflight: null,
    predictPreflightLoading: false,
    predictPreflightError: null,
    predictPreflightSig: null,
    predictPreflightTimer: null,
    savedModels: [],
    predictModelMatch: null,
    predictModelMatchSig: null,
    predictModelMatchTimer: null,
    dismissedModelSuggestionSig: null,
    predictSelectedModels: new Set(),
    predictMultiPanelOpen: false,
    maxScreeningModels: 10,
    scaffoldPreflight: null,
    scaffoldPreflightLoading: false,
    scaffoldPreflightError: null,
    scaffoldPreflightTimer: null,
    searchRec: null,
    searchQueryValidation: null,
    searchBatchPreflight: null,
    searchBatchPreflightLoading: false,
    searchBatchPreflightError: null,
    searchBatchPreflightSig: null,
    searchBatchPreflightTimer: null,
    searchBatchCount: 0,
    egmofSamplerRec: null,
    egmofCapRec: null,
    clusterRec: null,
    trainLibrarySuggestion: null,
    predictLibrarySuggestion: null,
    dismissedLibrarySuggestions: {
      train: null,
      predict: null,
    },
    manualLibraryLock: {
      train: null,
      predict: null,
    },
    dirtyFields: {
      encode: new Set(),
      train: new Set(),
      scaffold: new Set(),
      search: new Set(),
      egmof: new Set(),
      cluster: new Set(),
    },
    dismissedRecs: {
      encode: false,
      train: false,
      predict: false,
      scaffold: false,
      search: false,
      egmof: false,
      cluster: false,
    },
    storageAvailable: true,
    draftInputsOmitted: false,
    snapshotStorageAvailable: true,
    snapshotOmittedKeys: new Set(),
    spilledTextareaIds: new Set(),
    pendingSpilledTextareas: new Set(),
    sessionJustReset: false,
    savedPredModel: null,
    savedTrainLibrary: null,
    savedPredictLibrary: null,
    savedSearchLibrary: null,
    savedClusterLibrary: null,
    savedSearchQueryIndex: null,
    trainLibraryMatchState: null,
    predictLibraryMatchState: null,
    saveTimer: null,
    smilesImporters: [],
    cleanSnapshots: {
      train: null,
      predict: null,
      encode: null,
      scaffold: null,
      search: null,
    },
    jobRecovery: {
      encode: null,
      train: null,
      predict: null,
      egmof_generate: null,
      egmof_cif: null,
      search: null,
      cluster: null,
    },
    nextStepHints: {
      encode: null,
      train: null,
      predict: null,
      scaffold: null,
      egmof: null,
      search: null,
      cluster: null,
    },
    searchTriage: {
      viewMode: "grouped",
      statusFilter: "all",
      minScore: null,
      queryText: "",
      pageSize: 24,
      page: 1,
      collapsedQueries: new Set(),
    },
  };

  const STATE_STORAGE_KEY = "zao-workbench-state";
  const MAX_TEXTAREA_BYTES = 200 * 1024;
  const DRAFT_SPILLOVER_PREFIX = "draft:";
  const SNAPSHOT_DB_NAME = "zao-workbench-snapshots";
  const SNAPSHOT_DB_VERSION = 1;
  const SNAPSHOT_STORE_NAME = "snapshots";
  const MAX_SNAPSHOT_BYTES = 10 * 1024 * 1024;
  const TRAIN_SCORING_OPTIONS_BY_TASK = {
    regression: new Set(["auto", "r2", "neg_root_mean_squared_error"]),
    classification: new Set(["auto", "roc_auc", "average_precision", "f1_macro"]),
  };
  const TABLE_PAGE_SIZE = 100;
  const LINKER_CARD_PAGE_SIZE = 24;
  const CANVAS_MARK_THRESHOLD = 400;
  const CANVAS_HEATMAP_DIM_THRESHOLD = 20;
  const PERSISTED_VALUE_IDS = [
    "encode-preset-select",
    "enc-conformers",
    "enc-batch",
    "enc-chunk",
    "enc-jobs",
    "enc-prefix",
    "tr-model-name",
    "tr-task-type",
    "tr-scoring",
    "tr-trials",
    "tr-cv",
    "tr-jobs",
    "tr-batch",
    "tr-library-select",
    "pred-model-select",
    "pred-library-select",
    "pred-sort-select",
    "pred-filter-min",
    "pred-filter-max",
    "pred-filter-top-n",
    "scaf-type",
    "scaf-mode",
    "scaf-param",
    "scaf-seed",
    "egmof-target",
    "egmof-num-samples",
    "egmof-sampler",
    "egmof-steps",
    "egmof-topk",
    "egmof-wmse-target",
    "egmof-device",
    "egmof-seed",
    "egmof-timeout",
    "egmof-cif-opt",
    "egmof-cap-mode",
    "search-library",
    "search-query-index",
    "search-topk",
    "search-min-score",
    "cluster-library",
    "cluster-k",
    "cluster-pick",
    "cluster-seed",
    "cluster-max",
  ];
  const PERSISTED_CHECK_IDS = [
    "tr-use-zao",
    "tr-search-blocks",
    "tr-use-mordred",
    "pred-filter-exclude-nan",
    "egmof-dedup",
    "egmof-only-eligible",
    "search-exclude-self",
    "scaf-stratify",

    "chain-pause-toggle",
  ];
  const PERSISTED_TEXTAREA_IDS = [
    "encode-smiles-input",
    "pred-smiles-input",
    "scaffold-smiles-input",
    "egmof-mof-input",
    "search-query-smiles",
  ];
  const PERSISTED_TEXTAREA_ID_SET = new Set(PERSISTED_TEXTAREA_IDS);

  const $ = (id) => document.getElementById(id);
  const t = (key, vars) => (window.ZAO_I18N ? window.ZAO_I18N.t(key, vars) : key);
  const tx = (str) => (window.ZAO_I18N ? window.ZAO_I18N.translateBackendText(str) : str);
  const currentLang = () => (window.ZAO_I18N ? window.ZAO_I18N.getLang() : "zh");

  const announceFrames = new WeakMap();
  const savedAriaLive = new WeakMap();
  const bridgeStatusTimers = new WeakMap();
  const bridgeStatusCommitted = new WeakMap();
  let muteRestoreFrame = null;
  let muteActiveCount = 0;

  function scheduleFrame(cb) {
    if (typeof requestAnimationFrame === "function") {
      return requestAnimationFrame(cb);
    }
    return setTimeout(cb, 0);
  }

  function cancelFrame(id) {
    if (typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(id);
    } else {
      clearTimeout(id);
    }
  }

  function cancelAnnounce(el) {
    if (!el) return;
    const prevFrame = announceFrames.get(el);
    if (prevFrame) {
      cancelFrame(prevFrame);
      announceFrames.delete(el);
    }
  }

  function announceTo(el, msg) {
    if (!el) return;
    const text = msg == null ? "" : String(msg).trim();
    if (!text) return;
    cancelAnnounce(el);
    el.textContent = "";
    const id = scheduleFrame(() => {
      announceFrames.delete(el);
      el.textContent = text;
    });
    announceFrames.set(el, id);
  }

  function collectInlineLiveRegions() {
    return Array.from(
      document.querySelectorAll('[aria-live]:not(#a11y-status-announcer):not(#a11y-alert-announcer)')
    );
  }

  function muteDuring(fn) {
    const regions = collectInlineLiveRegions();
    regions.forEach((el) => {
      if (!savedAriaLive.has(el)) {
        savedAriaLive.set(el, el.getAttribute("aria-live"));
      }
      el.setAttribute("aria-live", "off");
    });
    if (muteRestoreFrame) {
      cancelFrame(muteRestoreFrame);
      muteRestoreFrame = null;
    }
    muteActiveCount += 1;
    try {
      return fn();
    } finally {
      muteActiveCount -= 1;
      if (muteActiveCount === 0) {
        muteRestoreFrame = scheduleFrame(() => {
          muteRestoreFrame = null;
          collectInlineLiveRegions().forEach((el) => {
            if (savedAriaLive.has(el)) {
              const orig = savedAriaLive.get(el);
              if (orig !== null) el.setAttribute("aria-live", orig);
              else el.removeAttribute("aria-live");
              savedAriaLive.delete(el);
            }
          });
        });
      }
    }
  }

  function setDynamicText(el, text) {
    if (!el) return;
    el.setAttribute("data-i18n-dynamic", "true");
    el.textContent = text;
  }

  function clearAnnouncers() {
    for (const id of ["a11y-status-announcer", "a11y-alert-announcer"]) {
      const el = $(id);
      if (!el) continue;
      const prevFrame = announceFrames.get(el);
      if (prevFrame) {
        cancelFrame(prevFrame);
        announceFrames.delete(el);
      }
      el.textContent = "";
    }
  }

  const ZAO_ANNOUNCE = {
    status(msg) {
      announceTo($("a11y-status-announcer"), msg);
    },
    alert(msg) {
      announceTo($("a11y-alert-announcer"), msg);
    },
    clear: clearAnnouncers,
    muteDuring,
  };
  window.ZAO_ANNOUNCE = ZAO_ANNOUNCE;

  function updateBridgeStatus(el, text, { announce = true, announceText = null, forceAnnounce = false, delay = 250 } = {}) {
    if (!el) return;
    const nextText = text == null ? "" : String(text);
    const message = (announceText == null ? nextText : String(announceText)).trim();
    el.textContent = nextText;

    const prevTimer = bridgeStatusTimers.get(el);
    if (prevTimer) {
      clearTimeout(prevTimer);
      bridgeStatusTimers.delete(el);
    }

    if (announce === false || muteActiveCount > 0) {
      bridgeStatusCommitted.set(el, message);
      return;
    }

    const committed = bridgeStatusCommitted.get(el);
    if (!message || (!forceAnnounce && message === committed)) {
      return;
    }

    const timer = setTimeout(() => {
      bridgeStatusTimers.delete(el);
      if (muteActiveCount > 0) return;
      bridgeStatusCommitted.set(el, message);
      ZAO_ANNOUNCE.status(message);
    }, delay);
    bridgeStatusTimers.set(el, timer);
  }

  function syncTableAriaSort(tableOrHead, activeTh, direction = "none") {
    if (!tableOrHead) return;
    const ariaSort = direction === "ascending" || direction === "descending" ? direction : "none";
    tableOrHead.querySelectorAll("thead th").forEach((th) => {
      if (th === activeTh) {
        th.setAttribute("aria-sort", ariaSort);
      } else {
        th.removeAttribute("aria-sort");
      }
    });
  }

  const toastState = {
    timer: null,
    remainingMs: 0,
    startedAt: 0,
    paused: false,
    persistent: false,
    hasAction: false,
    interactionBound: false,
    escBound: false,
    previousFocusEl: null,
    homeParent: null,
    homeNextSibling: null,
  };

  function syncToastHost() {
    const el = $("global-toast");
    if (!el) return;
    if (!toastState.homeParent && el.parentNode) {
      toastState.homeParent = el.parentNode;
      toastState.homeNextSibling = el.nextSibling;
    }
    const clusterDrawer = $("cluster-member-drawer");
    const historyDrawer = $("history-compare-drawer");
    const activeDrawer =
      clusterDrawer && (clusterDrawer.open || clusterDrawer.hasAttribute("open"))
        ? clusterDrawer
        : historyDrawer && (historyDrawer.open || historyDrawer.hasAttribute("open"))
          ? historyDrawer
          : null;
    if (activeDrawer) {
      if (el.parentNode !== activeDrawer) {
        activeDrawer.appendChild(el);
      }
      return;
    }
    if (toastState.homeParent && el.parentNode !== toastState.homeParent) {
      const refNode =
        toastState.homeNextSibling && toastState.homeNextSibling.parentNode === toastState.homeParent
          ? toastState.homeNextSibling
          : toastState.homeParent.firstChild;
      toastState.homeParent.insertBefore(el, refNode);
    }
  }

  function hideToast({ restoreFocus = false } = {}) {
    const el = $("global-toast");
    if (!el) return;
    clearTimeout(toastState.timer);
    toastState.timer = null;
    el._hideTimer = null;
    const focusWasInside = Boolean(document.activeElement && el.contains(document.activeElement));
    toastState.paused = false;
    toastState.persistent = false;
    toastState.hasAction = false;
    toastState.remainingMs = 0;
    toastState.startedAt = 0;
    el.classList.add("hidden");
    delete el.dataset.persistent;
    if (restoreFocus && focusWasInside) {
      const prev = toastState.previousFocusEl;
      toastState.previousFocusEl = null;
      if (prev && prev.isConnected && isElementVisibleForFocus(prev)) {
        focusProgrammatic(prev);
      } else {
        focusProgrammatic($("main-content"));
      }
    } else if (!focusWasInside) {
      toastState.previousFocusEl = null;
    }
  }

  function startToastCountdown(ms) {
    const el = $("global-toast");
    if (!el || toastState.persistent) return;
    clearTimeout(toastState.timer);
    toastState.remainingMs = Math.max(0, ms);
    toastState.startedAt = Date.now();
    toastState.paused = false;
    toastState.timer = setTimeout(() => hideToast(), toastState.remainingMs);
    el._hideTimer = toastState.timer;
  }

  function pauseToastCountdown() {
    const el = $("global-toast");
    if (!el || el.classList.contains("hidden") || toastState.persistent || toastState.paused) return;
    clearTimeout(toastState.timer);
    toastState.timer = null;
    el._hideTimer = null;
    const elapsed = Date.now() - toastState.startedAt;
    toastState.remainingMs = Math.max(1000, toastState.remainingMs - elapsed);
    toastState.paused = true;
  }

  function resumeToastCountdown() {
    const el = $("global-toast");
    if (!el || el.classList.contains("hidden") || toastState.persistent || !toastState.paused) return;
    if (el.matches(":hover") || el.contains(document.activeElement)) return;
    startToastCountdown(toastState.remainingMs);
  }

  function ensureToastListeners() {
    const el = $("global-toast");
    if (el && !toastState.interactionBound) {
      toastState.interactionBound = true;
      el.addEventListener("mouseenter", pauseToastCountdown);
      el.addEventListener("mouseleave", resumeToastCountdown);
      el.addEventListener("focusin", pauseToastCountdown);
      el.addEventListener("focusout", () => {
        setTimeout(resumeToastCountdown, 0);
      });
    }
    if (!toastState.escBound) {
      toastState.escBound = true;
      document.addEventListener("keydown", (e) => {
        if (e.key !== "Escape") return;
        const toastEl = $("global-toast");
        if (!toastEl || toastEl.classList.contains("hidden") || !toastState.persistent) return;
        const focusInToast = Boolean(document.activeElement && toastEl.contains(document.activeElement));
        if (!focusInToast && document.querySelector("dialog[open]")) return;
        e.preventDefault();
        hideToast({ restoreFocus: true });
      });
    }
  }

  function refreshToastOnLangChange() {
    const el = $("global-toast");
    if (!el || el.classList.contains("hidden")) return;
    const dismissBtn = el.querySelector(".toast-dismiss-btn");
    if (dismissBtn) {
      dismissBtn.textContent = t("toast.dismiss");
    }
  }

  function showToast(msg, type = "success", options = null) {
    const el = $("global-toast");
    if (!el) return;
    syncToastHost();
    ensureToastListeners();
    clearTimeout(toastState.timer);
    toastState.timer = null;
    el._hideTimer = null;

    if (document.activeElement && !el.contains(document.activeElement) && document.activeElement !== document.body) {
      toastState.previousFocusEl = document.activeElement;
    }

    el.innerHTML = "";
    const msgSpan = document.createElement("span");
    msgSpan.className = "toast-msg";
    msgSpan.textContent = msg;
    el.appendChild(msgSpan);

    const hasAction = Boolean(options && options.actionLabel && typeof options.onAction === "function");
    if (hasAction) {
      const actionsWrap = document.createElement("div");
      actionsWrap.className = "toast-actions";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "toast-action-btn";
      btn.textContent = options.actionLabel;
      btn.addEventListener("click", () => {
        hideToast();
        options.onAction();
      });
      actionsWrap.appendChild(btn);

      const dismissBtn = document.createElement("button");
      dismissBtn.type = "button";
      dismissBtn.className = "toast-dismiss-btn";
      dismissBtn.textContent = t("toast.dismiss");
      dismissBtn.addEventListener("click", () => {
        hideToast({ restoreFocus: true });
      });
      actionsWrap.appendChild(dismissBtn);

      el.appendChild(actionsWrap);
    }

    el.className = `toast ${type}`;
    el.classList.remove("hidden");
    toastState.hasAction = hasAction;
    if (hasAction) {
      toastState.persistent = true;
      toastState.paused = false;
      toastState.remainingMs = 0;
      el.dataset.persistent = "true";
    } else {
      toastState.persistent = false;
      el.dataset.persistent = "false";
      const duration = Number.isFinite(options?.duration) ? options.duration : 5000;
      startToastCountdown(duration);
      if (el.matches(":hover") || el.contains(document.activeElement)) {
        pauseToastCountdown();
      }
    }

    if (options?.announceMsg != null) {
      if (type === "error") {
        ZAO_ANNOUNCE.alert(options.announceMsg);
      } else {
        ZAO_ANNOUNCE.status(options.announceMsg);
      }
    } else if (type === "error") {
      ZAO_ANNOUNCE.alert(msg);
    } else {
      ZAO_ANNOUNCE.status(msg);
    }
  }

  // ---------------------------------------------------------------------------
  // Shared inline field validation helper (WCAG 2.2 3.3.1 / 1.3.1 / 3.3.3)
  // ---------------------------------------------------------------------------
  const activeFieldErrors = new Map();
  const fieldErrorListenersBound = new WeakSet();
  let fieldErrorSeq = 0;
  const FIELD_ERROR_ICON_SVG =
    '<svg class="field-error-icon" aria-hidden="true" viewBox="0 0 20 20" fill="currentColor" width="15" height="15">' +
    '<path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clip-rule="evenodd"/>' +
    "</svg>";

  function resolveFieldControl(controlOrId) {
    if (!controlOrId) return null;
    return typeof controlOrId === "string" ? $(controlOrId) : controlOrId;
  }

  function updateDescribedByToken(control, token, add) {
    if (!control || !token) return;
    const tokens = (control.getAttribute("aria-describedby") || "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    const idx = tokens.indexOf(token);
    if (add && idx === -1) {
      tokens.push(token);
    } else if (!add && idx !== -1) {
      tokens.splice(idx, 1);
    }
    if (tokens.length) {
      control.setAttribute("aria-describedby", tokens.join(" "));
    } else {
      control.removeAttribute("aria-describedby");
    }
  }

  function clearFieldError(controlOrId) {
    const control = resolveFieldControl(controlOrId);
    if (!control) return;
    const entry = activeFieldErrors.get(control);
    const errorId = entry ? entry.errorId : control.id ? `${control.id}-error` : null;
    control.removeAttribute("aria-invalid");
    if (errorId) {
      updateDescribedByToken(control, errorId, false);
      if (!entry || !entry.preserveElement) {
        const existing = document.getElementById(errorId);
        if (existing) existing.remove();
      }
    }
    if (entry) {
      if (entry.visualTarget) entry.visualTarget.classList.remove("is-invalid");
      if (entry.statusTarget) entry.statusTarget.classList.remove("field-status-invalid");
      activeFieldErrors.delete(control);
    }
  }

  function setFieldError(controlOrId, message, options = {}) {
    const control = resolveFieldControl(controlOrId);
    if (!control) return null;
    const i18nKey = options.i18nKey || null;
    const i18nVars = options.i18nVars || null;
    const text = message || (i18nKey ? t(i18nKey, i18nVars || undefined) : "");
    const existingEntry = activeFieldErrors.get(control);
    const externalErrorEl = options.errorEl || null;
    const preserveElement = Boolean(externalErrorEl);
    const errorId =
      (externalErrorEl && externalErrorEl.id) ||
      options.errorId ||
      (existingEntry && existingEntry.errorId) ||
      (control.id ? `${control.id}-error` : `field-error-${++fieldErrorSeq}`);
    const anchor = options.anchor || control;
    const visualTarget = options.visualTarget || null;
    const statusTarget = options.statusTarget || null;

    let errorEl = externalErrorEl;
    if (errorEl) {
      if (!errorEl.id) errorEl.id = errorId;
    } else {
      errorEl = document.getElementById(errorId);
      if (!errorEl) {
        errorEl = document.createElement("div");
        errorEl.className = "field-error";
        errorEl.id = errorId;
        errorEl.innerHTML = `${FIELD_ERROR_ICON_SVG}<span class="field-error-text"></span>`;
        if (anchor && anchor.parentNode) {
          anchor.insertAdjacentElement("afterend", errorEl);
        }
      } else if (anchor && anchor.nextElementSibling !== errorEl && anchor.parentNode) {
        anchor.insertAdjacentElement("afterend", errorEl);
      }

      const textSpan = errorEl.querySelector(".field-error-text");
      if (textSpan) {
        textSpan.textContent = text;
        if (i18nKey && !i18nVars) {
          textSpan.setAttribute("data-i18n", i18nKey);
        } else {
          textSpan.removeAttribute("data-i18n");
        }
      }
    }

    control.setAttribute("aria-invalid", "true");
    updateDescribedByToken(control, errorId, true);
    if (existingEntry && existingEntry.visualTarget && existingEntry.visualTarget !== visualTarget) {
      existingEntry.visualTarget.classList.remove("is-invalid");
    }
    if (existingEntry && existingEntry.statusTarget && existingEntry.statusTarget !== statusTarget) {
      existingEntry.statusTarget.classList.remove("field-status-invalid");
    }
    if (visualTarget) visualTarget.classList.add("is-invalid");
    if (statusTarget) statusTarget.classList.add("field-status-invalid");

    activeFieldErrors.set(control, {
      errorId,
      i18nKey,
      i18nVars,
      visualTarget,
      statusTarget,
      preserveElement,
    });

    if (options.autoClear !== false && !preserveElement && !fieldErrorListenersBound.has(control)) {
      fieldErrorListenersBound.add(control);
      const onEdit = () => clearFieldError(control);
      control.addEventListener("input", onEdit);
      control.addEventListener("change", onEdit);
    }

    if (options.focus !== false) {
      const focusTarget = options.focusTarget || control;
      if (focusTarget && typeof focusTarget.focus === "function") {
        focusTarget.focus();
      }
    }

    if (options.announce !== false && text) {
      ZAO_ANNOUNCE.alert(text);
    }

    return errorEl;
  }

  function refreshFieldErrorsOnLangChange() {
    activeFieldErrors.forEach((entry, control) => {
      if (!entry.i18nKey) return;
      const errorEl = document.getElementById(entry.errorId);
      if (!errorEl) {
        activeFieldErrors.delete(control);
        return;
      }
      const textSpan = errorEl.querySelector(".field-error-text");
      if (textSpan) {
        textSpan.textContent = t(entry.i18nKey, entry.i18nVars || undefined);
      }
    });
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------------------------------------------------------------------------
  // Shared Client-Side CSV Export (RFC 4180 + Formula Neutralization) & Clipboard
  // ---------------------------------------------------------------------------

  const CSV_NUMERIC_STR_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
  const CSV_FORMULA_LEADING_RE = /^[=+\-@\t\r]/;
  const CSV_FORMULA_STRIPPED_RE = /^[=+\-@]/;

  function sanitizeCsvCell(value) {
    if (value === null || value === undefined) return "";
    if (typeof value === "number") return Number.isFinite(value) ? String(value) : "";
    if (typeof value === "boolean") return String(value);
    const text = String(value);
    if (!text || CSV_NUMERIC_STR_RE.test(text)) return text;
    if (CSV_FORMULA_LEADING_RE.test(text)) return `'${text}`;
    const trimmed = text.trimStart();
    if (trimmed && CSV_FORMULA_STRIPPED_RE.test(trimmed)) return `'${text}`;
    return text;
  }

  function formatCsvCell(value) {
    const safe = sanitizeCsvCell(value);
    if (/[",\r\n]/.test(safe)) {
      return `"${safe.replace(/"/g, '""')}"`;
    }
    return safe;
  }

  function buildCsvContent(headers, rows) {
    const lines = [headers.map(formatCsvCell).join(",")];
    rows.forEach((row) => {
      lines.push(row.map(formatCsvCell).join(","));
    });
    return `${lines.join("\r\n")}\r\n`;
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportRowsToCsv({ filename, headers, rows }) {
    if (!rows || !rows.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return false;
    }
    const csvText = buildCsvContent(headers, rows);
    const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
    triggerBlobDownload(blob, filename);
    showToast(t("export.csv_done", { n: rows.length, file: filename }), "success");
    return true;
  }

  function fallbackCopyText(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    ta.style.top = "0";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    ta.setSelectionRange(0, text.length);
    let ok = false;
    try {
      ok = Boolean(document.execCommand("copy"));
    } catch (_) {
      ok = false;
    }
    ta.remove();
    return ok;
  }

  async function copyTextToClipboard(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {
        // Fall back to hidden textarea on non-secure origins or denied permissions.
      }
    }
    return fallbackCopyText(text);
  }

  async function copySmilesList(smilesList, { toastMessage = null } = {}) {
    const valid = (smilesList || []).map((s) => String(s ?? "").trim()).filter(Boolean);
    if (!valid.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return false;
    }
    const ok = await copyTextToClipboard(valid.join("\n"));
    if (ok) {
      showToast(toastMessage || t("export.copy_smiles_done", { n: valid.length }), "success");
    } else {
      showToast(t("export.copy_failed"), "error");
    }
    return ok;
  }

  const COPY_ICON_SVG =
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>';

  function renderSmilesCell(smiles) {
    const smi = String(smiles ?? "");
    if (!smi) {
      return '<td class="mono-cell">-</td>';
    }
    const esc = escapeHtml(smi);
    return `<td class="mono-cell smiles-cell" title="${esc}"><div class="smiles-cell-inner"><span class="smiles-text">${esc}</span><button type="button" class="smiles-copy-btn" data-copy-smiles="${esc}" aria-label="${escapeHtml(t("export.copy_single_aria", { smiles: smi }))}" title="${escapeHtml(t("export.copy_single_title"))}">${COPY_ICON_SVG}</button></div></td>`;
  }

  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".smiles-copy-btn[data-copy-smiles]");
    if (!btn) return;
    const smi = btn.dataset.copySmiles || "";
    if (!smi) return;
    copyTextToClipboard(smi).then((ok) => {
      if (ok) {
        showToast(t("export.copy_single_done"), "success");
      } else {
        showToast(t("export.copy_failed"), "error");
      }
    });
  });

  function syncToggleGroupPressed(container, selector, isPressedFn) {
    if (!container) return;
    container.querySelectorAll(selector).forEach((el) => {
      el.setAttribute("aria-pressed", isPressedFn(el) ? "true" : "false");
    });
  }

  function setRangeValueText(input, text) {
    if (!input) return;
    input.setAttribute("aria-valuetext", text);
  }

  function setProgressAria(barEl, options = {}) {
    if (!barEl) return;
    barEl.setAttribute("role", "progressbar");
    barEl.setAttribute("aria-valuemin", "0");
    barEl.setAttribute("aria-valuemax", "100");
    if (options.label) {
      barEl.setAttribute("aria-label", String(options.label));
    }
    if (options.indeterminate) {
      barEl.removeAttribute("aria-valuenow");
    } else {
      const raw = options.percent !== undefined ? options.percent : options.value;
      const pct = Math.round(Math.max(0, Math.min(100, Number(raw) || 0)));
      barEl.setAttribute("aria-valuenow", String(pct));
    }
    const valuetext = options.valuetext != null ? String(options.valuetext).trim() : "";
    if (valuetext) {
      barEl.setAttribute("aria-valuetext", valuetext);
    } else {
      barEl.removeAttribute("aria-valuetext");
    }
  }

  // ---------------------------------------------------------------------------
  // Shared SVG Accessibility Helpers (molecules + interactive charts)
  // ---------------------------------------------------------------------------

  const SVG_NS = "http://www.w3.org/2000/svg";

  function renderMoleculeSvg(svgMarkup, label, fallbackText = "") {
    if (!svgMarkup) {
      return fallbackText ? `<span class="muted-text">${escapeHtml(fallbackText)}</span>` : "";
    }
    const cleanLabel = String(label || "").trim();
    const safeLabel = escapeHtml(cleanLabel);
    const openRe = /<svg\b[^>]*>/i;
    const match = openRe.exec(svgMarkup);
    if (!match) return svgMarkup;

    let openTag = match[0].replace(/\s+(?:role|aria-label|focusable)\s*=\s*"[^"]*"/gi, "");
    const attrs = safeLabel
      ? ` role="img" aria-label="${safeLabel}" focusable="false"`
      : ` role="img" focusable="false"`;
    openTag = openTag.slice(0, -1) + attrs + ">";

    const rest = svgMarkup
      .slice(match.index + match[0].length)
      .replace(/^\s*<title>[\s\S]*?<\/title>/i, "");
    const titleEl = safeLabel ? `<title>${safeLabel}</title>` : "";
    return svgMarkup.slice(0, match.index) + openTag + titleEl + rest;
  }

  function setChartSemantics(svg, label, description) {
    if (!svg) return;
    const cleanLabel = String(label || "").trim();
    svg.setAttribute("role", "group");
    if (cleanLabel) {
      svg.setAttribute("aria-label", cleanLabel);
      let titleEl = svg.querySelector(":scope > title");
      if (!titleEl) {
        titleEl = document.createElementNS(SVG_NS, "title");
        svg.insertBefore(titleEl, svg.firstChild);
      }
      titleEl.textContent = cleanLabel;
    }
    if (description) {
      let descEl = svg.querySelector(":scope > desc");
      if (!descEl) {
        descEl = document.createElementNS(SVG_NS, "desc");
        const firstAfterTitle = svg.querySelector(":scope > title")?.nextSibling || svg.firstChild;
        svg.insertBefore(descEl, firstAfterTitle);
      }
      descEl.textContent = String(description);
    }
  }

  function bindAccessibleChart(svg, marks, options = {}) {
    const items = Array.from(marks || []);
    if (!svg || !items.length) return;
    svg.setAttribute("role", "group");

    const cols = Number.isInteger(options.cols) && options.cols > 0 ? options.cols : 0;
    const getLabel = typeof options.getLabel === "function" ? options.getLabel : null;
    const onActivate = typeof options.onActivate === "function" ? options.onActivate : null;
    const onDeactivate = typeof options.onDeactivate === "function" ? options.onDeactivate : null;
    const onMouseMove = typeof options.onMouseMove === "function" ? options.onMouseMove : null;
    const onEscape = typeof options.onEscape === "function" ? options.onEscape : null;
    const onSelect = typeof options.onSelect === "function" ? options.onSelect : null;

    const markIndex = new WeakMap();
    let activeIndex = 0;
    let focusedMark = null;
    let hoveredMark = null;

    function setActive(nextIdx, shouldFocus = false) {
      const clamped = Math.max(0, Math.min(items.length - 1, nextIdx));
      if (clamped !== activeIndex) {
        items[activeIndex].setAttribute("tabindex", "-1");
        items[activeIndex].classList.remove("is-focused");
        activeIndex = clamped;
      }
      items[activeIndex].setAttribute("tabindex", "0");
      if (shouldFocus) {
        items[activeIndex].focus();
      }
    }

    function resolveMark(target) {
      let node = target;
      while (node && node !== svg) {
        if (markIndex.has(node)) return node;
        node = node.parentNode;
      }
      return null;
    }

    items.forEach((mark, idx) => {
      markIndex.set(mark, idx);
      mark.classList.add("chart-mark");
      mark.setAttribute("role", "img");
      mark.setAttribute("tabindex", idx === 0 ? "0" : "-1");
      if (getLabel) {
        const lbl = getLabel(mark, idx);
        if (lbl) mark.setAttribute("aria-label", lbl);
      }
    });

    svg.addEventListener("focusin", (evt) => {
      const mark = resolveMark(evt.target);
      if (!mark) return;
      const idx = markIndex.get(mark);
      setActive(idx, false);
      if (focusedMark && focusedMark !== mark) {
        focusedMark.classList.remove("is-focused");
      }
      mark.classList.add("is-focused");
      focusedMark = mark;
      if (onActivate) onActivate(mark, idx, evt);
    });

    svg.addEventListener("focusout", (evt) => {
      const mark = resolveMark(evt.target);
      if (!mark) return;
      const idx = markIndex.get(mark);
      mark.classList.remove("is-focused");
      if (focusedMark === mark) focusedMark = null;
      if (onDeactivate) onDeactivate(mark, idx, evt);
    });

    svg.addEventListener("mouseover", (evt) => {
      const mark = resolveMark(evt.target);
      if (mark === hoveredMark) return;
      if (hoveredMark && onDeactivate) {
        onDeactivate(hoveredMark, markIndex.get(hoveredMark), evt);
      }
      hoveredMark = mark;
      if (mark && onActivate) {
        onActivate(mark, markIndex.get(mark), evt);
      }
    });

    if (onMouseMove) {
      svg.addEventListener("mousemove", (evt) => {
        const mark = resolveMark(evt.target);
        if (!mark) {
          if (hoveredMark) {
            const prev = hoveredMark;
            hoveredMark = null;
            if (onDeactivate) onDeactivate(prev, markIndex.get(prev), evt);
          }
          return;
        }
        hoveredMark = mark;
        onMouseMove(mark, markIndex.get(mark), evt);
      });
    }

    svg.addEventListener("mouseleave", (evt) => {
      if (hoveredMark) {
        const prev = hoveredMark;
        hoveredMark = null;
        if (onDeactivate) onDeactivate(prev, markIndex.get(prev), evt);
      }
    });

    if (onSelect) {
      svg.addEventListener("click", (evt) => {
        const mark = resolveMark(evt.target);
        if (!mark) return;
        const idx = markIndex.get(mark);
        setActive(idx, false);
        onSelect(mark, idx, evt);
      });
    }

    svg.addEventListener("keydown", (evt) => {
      const mark = resolveMark(evt.target);
      if (!mark) return;
      const idx = markIndex.get(mark);
      let next = null;
      if (evt.key === "ArrowRight") {
        next = idx + 1 < items.length ? idx + 1 : idx;
      } else if (evt.key === "ArrowLeft") {
        next = idx - 1 >= 0 ? idx - 1 : idx;
      } else if (evt.key === "ArrowDown") {
        next = cols ? (idx + cols < items.length ? idx + cols : idx) : (idx + 1 < items.length ? idx + 1 : idx);
      } else if (evt.key === "ArrowUp") {
        next = cols ? (idx - cols >= 0 ? idx - cols : idx) : (idx - 1 >= 0 ? idx - 1 : idx);
      } else if (evt.key === "Home") {
        next = 0;
      } else if (evt.key === "End") {
        next = items.length - 1;
      } else if ((evt.key === "Enter" || evt.key === " ") && onSelect) {
        evt.preventDefault();
        onSelect(mark, idx, evt);
        return;
      } else if (evt.key === "Escape") {
        if (onEscape) {
          evt.preventDefault();
          onEscape(mark, idx, evt);
        }
        return;
      }

      if (next !== null) {
        evt.preventDefault();
        setActive(next, true);
      }
    });
  }

  // Theme-aware colour ramp for heatmaps: interpolates --heat-lo → --heat-hi.
  function hexToRgb(hex) {
    const h = String(hex).trim().replace("#", "");
    const full = h.length === 3 ? h.split("").map((c) => c + c).join("") : h.padEnd(6, "0");
    return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16) || 0);
  }

  function getHeatEndpoints() {
    const css = getComputedStyle(document.documentElement);
    return [
      hexToRgb(css.getPropertyValue("--heat-lo") || "#eef2f6"),
      hexToRgb(css.getPropertyValue("--heat-hi") || "#b03624"),
    ];
  }

  function heatColor(t, lo, hi) {
    if (!lo || !hi) {
      [lo, hi] = getHeatEndpoints();
    }
    const k = Math.max(0, Math.min(1, t));
    const mix = lo.map((v, i) => Math.round(v + (hi[i] - v) * k));
    return `rgb(${mix[0]},${mix[1]},${mix[2]})`;
  }

  function createPaginationController({
    barId,
    prevId,
    nextId,
    infoId,
    pageSize = TABLE_PAGE_SIZE,
    infoKey = "encode.page_info",
    getItems,
    onPageChange,
  }) {
    let page = 1;

    function getSlice() {
      const items = (typeof getItems === "function" ? getItems() : []) || [];
      const total = items.length;
      const totalPages = Math.max(1, Math.ceil(total / pageSize));
      page = Math.max(1, Math.min(page, totalPages));
      const start = (page - 1) * pageSize;
      const slice = items.slice(start, start + pageSize);
      return { items, slice, page, totalPages, total, start };
    }

    function updateUi(meta) {
      const bar = $(barId);
      if (!bar) return;
      const infoEl = $(infoId);
      if (infoEl) {
        infoEl.textContent = t(infoKey, {
          page: meta.page,
          pages: meta.totalPages,
          total: meta.total,
        });
      }
      const panel = bar.closest(".tab-panel") || $("main-content");
      ZaoFocus.syncPaginationControls({
        bar,
        hidden: meta.total <= pageSize,
        prevBtn: $(prevId),
        nextBtn: $(nextId),
        prevDisabled: meta.page <= 1,
        nextDisabled: meta.page >= meta.totalPages,
        container: bar.closest(".card, .tab-panel") || bar.parentElement,
        fallbacks: [panel, $("main-content")].filter(Boolean),
      });
    }

    function render(options) {
      const meta = getSlice();
      if (typeof onPageChange === "function") {
        onPageChange(meta, options);
      }
      updateUi(meta);
      return meta;
    }

    $(prevId)?.addEventListener("click", () => {
      if (page > 1) {
        page -= 1;
        render();
      }
    });

    $(nextId)?.addEventListener("click", () => {
      const items = (typeof getItems === "function" ? getItems() : []) || [];
      const totalPages = Math.max(1, Math.ceil(items.length / pageSize));
      if (page < totalPages) {
        page += 1;
        render();
      }
    });

    return {
      render,
      getSlice,
      reset() {
        page = 1;
      },
      getPage() {
        return page;
      },
      setPage(nextPage) {
        page = Math.max(1, Number(nextPage) || 1);
      },
    };
  }

  function getCanvasChartPalette() {
    const css = getComputedStyle(document.documentElement);
    const val = (name, fallback) => {
      const v = css.getPropertyValue(name);
      return v && v.trim() ? v.trim() : fallback;
    };
    const cats = [];
    for (let i = 0; i < 8; i++) {
      cats.push(val(`--cat-${i}`, "#257de0"));
    }
    return {
      frame: val("--chart-frame", "#ffffff"),
      frameStroke: val("--chart-frame-stroke", "#cbd5e1"),
      label: val("--chart-label", "#475569"),
      labelStrong: val("--chart-label-strong", "#1e293b"),
      guide: val("--chart-guide", "#94a3b8"),
      dotRing: val("--chart-dot-ring", "#ffffff"),
      accent: val("--accent", "#b03624"),
      accentSoft: val("--accent-soft", "rgba(176, 54, 36, 0.1)"),
      warn: val("--warn", "#8a4f05"),
      cats,
      catOther: val("--cat-other", "#94a3b8"),
    };
  }

  function setupHiDpiCanvas(canvas, w, h) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(h * dpr));
    canvas.style.width = `${w}px`;
    canvas.style.height = "auto";
    canvas.style.aspectRatio = `${w} / ${h}`;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    return { ctx, dpr };
  }

  function drawRoundedRect(ctx, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + width, y, x + width, y + height, r);
    ctx.arcTo(x + width, y + height, x, y + height, r);
    ctx.arcTo(x, y + height, x, y, r);
    ctx.arcTo(x, y, x + width, y, r);
    ctx.closePath();
  }

  function buildPointSpatialIndex(coords, width, height, gridCols = 24, gridRows = 24) {
    const buckets = new Array(gridCols * gridRows);
    const invW = width > 0 ? gridCols / width : 1;
    const invH = height > 0 ? gridRows / height : 1;
    for (let i = 0; i < coords.length; i++) {
      const pt = coords[i];
      const gx = Math.max(0, Math.min(gridCols - 1, Math.floor(pt.x * invW)));
      const gy = Math.max(0, Math.min(gridRows - 1, Math.floor(pt.y * invH)));
      const key = gy * gridCols + gx;
      if (!buckets[key]) buckets[key] = [i];
      else buckets[key].push(i);
    }
    return { coords, buckets, gridCols, gridRows, invW, invH };
  }

  function queryPointSpatialIndex(index, lx, ly, maxDist = 10, priorityFn = null) {
    const { coords, buckets, gridCols, gridRows, invW, invH } = index;
    const gx = Math.max(0, Math.min(gridCols - 1, Math.floor(lx * invW)));
    const gy = Math.max(0, Math.min(gridRows - 1, Math.floor(ly * invH)));
    const maxDistSq = maxDist * maxDist;
    let bestIdx = -1;
    let bestDistSq = maxDistSq;
    let bestPriority = -1;

    for (let dy = -1; dy <= 1; dy++) {
      const ny = gy + dy;
      if (ny < 0 || ny >= gridRows) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = gx + dx;
        if (nx < 0 || nx >= gridCols) continue;
        const list = buckets[ny * gridCols + nx];
        if (!list) continue;
        for (let k = 0; k < list.length; k++) {
          const idx = list[k];
          const pt = coords[idx];
          const ddx = pt.x - lx;
          const ddy = pt.y - ly;
          const dSq = ddx * ddx + ddy * ddy;
          if (dSq > maxDistSq) continue;
          const prio = priorityFn ? (priorityFn(idx) ? 1 : 0) : 0;
          if (prio > bestPriority || (prio === bestPriority && dSq < bestDistSq)) {
            bestPriority = prio;
            bestDistSq = dSq;
            bestIdx = idx;
          }
        }
      }
    }
    return bestIdx;
  }

  function bindAccessibleCanvasChart(wrap, config) {
    const {
      width,
      height,
      ariaLabel,
      badgeText,
      count,
      cols = 0,
      ringMode = "dot",
      getPointBox,
      hitTest,
      getLabel,
      onActivate,
      onDeactivate,
      onEscape,
      onSelect,
    } = config;

    wrap.innerHTML = `
      <div class="canvas-chart-stage" data-chart-mode="canvas">
        ${badgeText ? `<span class="canvas-mode-badge">${escapeHtml(badgeText)}</span>` : ""}
        <canvas class="chart-canvas" tabindex="0" role="img" aria-label="${escapeHtml(ariaLabel || "")}"></canvas>
        <div class="canvas-focus-ring hidden ${ringMode === "cell" ? "is-cell" : "is-dot"}" aria-hidden="true"></div>
        <span class="sr-only canvas-a11y-status" aria-live="polite" aria-atomic="true"></span>
      </div>`;

    const stage = wrap.querySelector(".canvas-chart-stage");
    const canvas = stage.querySelector("canvas");
    const ring = stage.querySelector(".canvas-focus-ring");
    const statusEl = stage.querySelector(".canvas-a11y-status");
    const { ctx } = setupHiDpiCanvas(canvas, width, height);

    let activeIndex = 0;
    let hoveredIndex = -1;
    let isFocused = false;
    let rafId = 0;
    let pendingEvent = null;

    function positionRing(idx) {
      if (idx < 0 || idx >= count || typeof getPointBox !== "function") {
        ring.classList.add("hidden");
        return null;
      }
      const box = getPointBox(idx);
      if (!box) {
        ring.classList.add("hidden");
        return null;
      }
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) {
        ring.classList.add("hidden");
        return null;
      }
      const sx = rect.width / width;
      const sy = rect.height / height;
      if (ringMode === "cell") {
        ring.style.left = `${box.x * sx}px`;
        ring.style.top = `${box.y * sy}px`;
        ring.style.width = `${Math.max(4, box.w * sx)}px`;
        ring.style.height = `${Math.max(4, box.h * sy)}px`;
      } else {
        const size = Math.max(10, (box.r || 5) * 2 + 6);
        ring.style.left = `${box.x * sx}px`;
        ring.style.top = `${box.y * sy}px`;
        ring.style.width = `${size}px`;
        ring.style.height = `${size}px`;
      }
      ring.classList.remove("hidden");
      return {
        clientX: rect.left + (ringMode === "cell" ? (box.x + box.w / 2) * sx : box.x * sx),
        clientY: rect.top + (ringMode === "cell" ? (box.y + box.h / 2) * sy : box.y * sy),
      };
    }

    function activateIndex(idx, evtOrAnchor, announce = false) {
      if (idx < 0 || idx >= count) return;
      activeIndex = idx;
      const anchor = positionRing(idx);
      const label = typeof getLabel === "function" ? getLabel(idx) : "";
      if (announce && statusEl && label) {
        statusEl.textContent = label;
      }
      if (typeof onActivate === "function") {
        onActivate(idx, evtOrAnchor || anchor, label);
      }
    }

    canvas.addEventListener("focus", (evt) => {
      if (!count) return;
      isFocused = true;
      activateIndex(Math.max(0, Math.min(count - 1, activeIndex)), null, true);
    });

    canvas.addEventListener("blur", (evt) => {
      isFocused = false;
      if (hoveredIndex < 0) {
        ring.classList.add("hidden");
        if (typeof onDeactivate === "function") onDeactivate(activeIndex, evt);
      }
    });

    canvas.addEventListener("keydown", (evt) => {
      if (!count) return;
      let next = null;
      if (evt.key === "ArrowRight") {
        next = activeIndex + 1 < count ? activeIndex + 1 : activeIndex;
      } else if (evt.key === "ArrowLeft") {
        next = activeIndex - 1 >= 0 ? activeIndex - 1 : activeIndex;
      } else if (evt.key === "ArrowDown") {
        next = cols
          ? (activeIndex + cols < count ? activeIndex + cols : activeIndex)
          : (activeIndex + 1 < count ? activeIndex + 1 : activeIndex);
      } else if (evt.key === "ArrowUp") {
        next = cols
          ? (activeIndex - cols >= 0 ? activeIndex - cols : activeIndex)
          : (activeIndex - 1 >= 0 ? activeIndex - 1 : activeIndex);
      } else if (evt.key === "Home") {
        next = 0;
      } else if (evt.key === "End") {
        next = count - 1;
      } else if ((evt.key === "Enter" || evt.key === " ") && typeof onSelect === "function") {
        evt.preventDefault();
        if (activeIndex >= 0 && activeIndex < count) {
          onSelect(activeIndex, evt);
        }
        return;
      } else if (evt.key === "Escape") {
        evt.preventDefault();
        ring.classList.add("hidden");
        if (typeof onEscape === "function") onEscape(activeIndex, evt);
        return;
      }
      if (next !== null) {
        evt.preventDefault();
        activateIndex(next, null, true);
      }
    });

    function handlePointerMove(clientX, clientY) {
      if (!count || typeof hitTest !== "function") return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const lx = ((clientX - rect.left) / rect.width) * width;
      const ly = ((clientY - rect.top) / rect.height) * height;
      const hit = hitTest(lx, ly);
      if (hit >= 0 && hit < count) {
        hoveredIndex = hit;
        activateIndex(hit, { clientX, clientY }, false);
      } else if (hoveredIndex >= 0) {
        const prev = hoveredIndex;
        hoveredIndex = -1;
        if (!isFocused) {
          ring.classList.add("hidden");
          if (typeof onDeactivate === "function") onDeactivate(prev, null);
        } else {
          positionRing(activeIndex);
        }
      }
    }

    canvas.addEventListener("mousemove", (evt) => {
      pendingEvent = { clientX: evt.clientX, clientY: evt.clientY };
      if (!rafId) {
        rafId = scheduleFrame(() => {
          rafId = 0;
          if (!pendingEvent) return;
          const { clientX, clientY } = pendingEvent;
          pendingEvent = null;
          handlePointerMove(clientX, clientY);
        });
      }
    });

    if (typeof onSelect === "function") {
      canvas.addEventListener("click", (evt) => {
        if (!count || typeof hitTest !== "function") return;
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const lx = ((evt.clientX - rect.left) / rect.width) * width;
        const ly = ((evt.clientY - rect.top) / rect.height) * height;
        const hit = hitTest(lx, ly);
        if (hit >= 0 && hit < count) {
          hoveredIndex = hit;
          activateIndex(hit, { clientX: evt.clientX, clientY: evt.clientY }, true);
          onSelect(hit, evt);
        }
      });
    }

    canvas.addEventListener("mouseleave", (evt) => {
      pendingEvent = null;
      if (rafId) {
        cancelFrame(rafId);
        rafId = 0;
      }
      if (hoveredIndex >= 0) {
        const prev = hoveredIndex;
        hoveredIndex = -1;
        if (!isFocused) {
          ring.classList.add("hidden");
          if (typeof onDeactivate === "function") onDeactivate(prev, evt);
        } else {
          positionRing(activeIndex);
        }
      }
    });

    return { stage, canvas, ctx, ring };
  }

  function parseSmilesLines(text) {
    const smiles = [];
    const names = [];
    const lineIndices = [];
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.startsWith("#")) continue;
      const quoted = line.startsWith('"') && line.match(/^"((?:[^"]|"")*)"\s*,\s*(.+)$/);
      if (quoted) {
        names.push(quoted[1].replaceAll('""', '"'));
        smiles.push(quoted[2].trim());
        lineIndices.push(i);
      } else if (line.includes(",")) {
        const idx = line.indexOf(",");
        const left = line.slice(0, idx).trim();
        const right = line.slice(idx + 1).trim();
        if (left && right) {
          names.push(left);
          smiles.push(right);
          lineIndices.push(i);
        }
      } else if (/\s+/.test(line)) {
        const parts = line.split(/\s+/);
        smiles.push(parts[0]);
        names.push(parts.slice(1).join(" ") || `Mol_${smiles.length}`);
        lineIndices.push(i);
      } else {
        smiles.push(line);
        names.push(`Mol_${smiles.length}`);
        lineIndices.push(i);
      }
    }
    return { smiles, names, lineIndices };
  }

  function filterSmilesTextareaByRemovedIndices(text, removedIndices) {
    const { lineIndices } = parseSmilesLines(text);
    const dropLines = new Set();
    (removedIndices || []).forEach((idx) => {
      if (idx >= 0 && idx < lineIndices.length) {
        dropLines.add(lineIndices[idx]);
      }
    });
    if (!dropLines.size) return text;
    return text
      .split(/\r?\n/)
      .filter((_, lineIdx) => !dropLines.has(lineIdx))
      .join("\n");
  }

  function isAbortError(err) {
    return Boolean(err && (err.name === "AbortError" || err.code === 20));
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch((err) => {
      if (isAbortError(err)) throw err;
      return {};
    });
    if (!res.ok) {
      const detail = data.detail;
      const msg =
        typeof detail === "string"
          ? detail
          : detail && typeof detail === "object" && typeof detail.message === "string"
            ? detail.message
            : data.error || `HTTP ${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      err.detail = detail;
      err.data = data;
      throw err;
    }
    return data;
  }

  // ---------------------------------------------------------------------------
  // Shared pending-action & latest-request race guards
  // ---------------------------------------------------------------------------

  const activePendingControls = new Map();
  const latestScopes = new Map();

  function renderBusyControlContent(controlEl, label, entry) {
    if (entry && entry.preserveInput && entry.inputEl) {
      let busyWrap = controlEl.querySelector(":scope > .btn-busy-content");
      if (!busyWrap) {
        busyWrap = document.createElement("span");
        busyWrap.className = "btn-busy-content";
        busyWrap.style.display = "inline-flex";
        busyWrap.style.alignItems = "center";
        busyWrap.style.gap = "6px";
        controlEl.insertBefore(busyWrap, entry.inputEl);
      }
      busyWrap.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span><span>${escapeHtml(label)}</span>`;
      return;
    }
    controlEl.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span><span>${escapeHtml(label)}</span>`;
  }

  function resolveBusyLabel(entry) {
    if (entry.busyKey) return t(entry.busyKey);
    if (entry.busyLabel) return entry.busyLabel;
    return t("pending.working");
  }

  function isButtonControl(controlEl) {
    return Boolean(controlEl && controlEl.tagName === "BUTTON");
  }

  function extractControlAccessibleLabel(controlEl) {
    if (!controlEl) return "";
    const ariaLabel = controlEl.getAttribute("aria-label");
    if (ariaLabel && ariaLabel.trim()) return ariaLabel.trim();
    const clone = controlEl.cloneNode(true);
    clone.querySelectorAll("kbd, input, .btn-spinner, [aria-hidden='true']").forEach((el) => el.remove());
    return (clone.textContent || "").replace(/\s+/g, " ").trim();
  }

  function formatBusyStartAnnouncement(idleLabel, busyLabel) {
    if (idleLabel && busyLabel) {
      return t("pending.announce_start", { action: idleLabel, status: busyLabel });
    }
    return busyLabel || idleLabel || t("pending.working");
  }

  function formatBusyDoneAnnouncement(idleLabel) {
    if (idleLabel) {
      return t("pending.announce_done", { action: idleLabel });
    }
    return t("pending.done");
  }

  function findBusyActivationTarget(target) {
    let node = target instanceof Element ? target : target?.parentElement || null;
    while (node && node !== document.documentElement) {
      if (activePendingControls.has(node)) return node;
      if (
        node.getAttribute("aria-busy") === "true" &&
        (node.tagName === "BUTTON" ||
          node.getAttribute("role") === "button" ||
          node.classList.contains("is-busy"))
      ) {
        return node;
      }
      node = node.parentElement;
    }
    return null;
  }

  document.addEventListener(
    "click",
    (event) => {
      if (findBusyActivationTarget(event.target)) {
        event.preventDefault();
        event.stopImmediatePropagation();
      }
    },
    true
  );

  function setControlBusy(controlEl, busy, options = {}) {
    if (!controlEl) return;
    if (busy) {
      if (activePendingControls.has(controlEl)) {
        const existing = activePendingControls.get(controlEl);
        if (options.busyKey && existing.busyKey !== options.busyKey) {
          existing.busyKey = options.busyKey;
          existing.busyLabel = options.busyLabel || null;
          const nextBusyLabel = resolveBusyLabel(existing);
          renderBusyControlContent(controlEl, nextBusyLabel, existing);
          if (options.announce !== false) {
            ZAO_ANNOUNCE.status(formatBusyStartAnnouncement(existing.idleLabel, nextBusyLabel));
          }
        }
        return;
      }
      const inputEl =
        options.inputEl ||
        (controlEl.tagName === "LABEL" && controlEl.htmlFor ? $(controlEl.htmlFor) : null);
      const preserveInput = Boolean(inputEl && controlEl.contains(inputEl));
      const originalNodes = preserveInput
        ? Array.from(controlEl.childNodes).filter((node) => node !== inputEl)
        : null;
      const useAriaDisabled = isButtonControl(controlEl);
      const idleKey = options.idleKey || controlEl.getAttribute("data-i18n") || null;
      const idleLabel = extractControlAccessibleLabel(controlEl) || (idleKey ? t(idleKey) : "");
      const entry = {
        busyKey: options.busyKey || "pending.working",
        busyLabel: options.busyLabel || null,
        idleKey,
        idleLabel,
        announce: options.announce !== false,
        originalHtml: preserveInput ? null : controlEl.innerHTML,
        originalNodes,
        preserveInput,
        inputEl,
        useAriaDisabled,
        hasDisabledProp: "disabled" in controlEl,
        prevDisabled: "disabled" in controlEl ? Boolean(controlEl.disabled) : false,
        prevAriaDisabled: controlEl.getAttribute("aria-disabled"),
        prevInputDisabled: inputEl ? Boolean(inputEl.disabled) : false,
      };
      activePendingControls.set(controlEl, entry);
      if (entry.useAriaDisabled || !entry.hasDisabledProp) {
        controlEl.setAttribute("aria-disabled", "true");
      } else {
        controlEl.disabled = true;
      }
      if (inputEl) {
        inputEl.disabled = true;
      }
      controlEl.setAttribute("aria-busy", "true");
      controlEl.classList.add("is-busy");
      if (preserveInput && originalNodes) {
        originalNodes.forEach((node) => {
          if (node.parentNode === controlEl) controlEl.removeChild(node);
        });
      }
      const busyLabel = resolveBusyLabel(entry);
      renderBusyControlContent(controlEl, busyLabel, entry);
      if (entry.announce) {
        ZAO_ANNOUNCE.status(formatBusyStartAnnouncement(entry.idleLabel, busyLabel));
      }
      return;
    }

    const entry = activePendingControls.get(controlEl);
    if (!entry) return;
    activePendingControls.delete(controlEl);
    controlEl.classList.remove("is-busy");
    controlEl.removeAttribute("aria-busy");
    if (entry.useAriaDisabled || !entry.hasDisabledProp) {
      if (entry.prevAriaDisabled === null) {
        controlEl.removeAttribute("aria-disabled");
      } else {
        controlEl.setAttribute("aria-disabled", entry.prevAriaDisabled);
      }
    } else {
      controlEl.disabled = entry.prevDisabled;
    }
    if (entry.inputEl) {
      entry.inputEl.disabled = entry.prevInputDisabled;
    }
    if (entry.preserveInput && entry.originalNodes) {
      const busyWrap = controlEl.querySelector(":scope > .btn-busy-content");
      if (busyWrap) busyWrap.remove();
      const anchor = entry.inputEl && entry.inputEl.parentNode === controlEl ? entry.inputEl : null;
      entry.originalNodes.forEach((node) => {
        controlEl.insertBefore(node, anchor);
      });
      controlEl.querySelectorAll("[data-i18n]").forEach((child) => {
        const key = child.getAttribute("data-i18n");
        if (key) child.textContent = t(key);
      });
    } else if (entry.idleKey) {
      controlEl.textContent = t(entry.idleKey);
    } else {
      controlEl.innerHTML = entry.originalHtml;
      controlEl.querySelectorAll("[data-i18n]").forEach((child) => {
        const key = child.getAttribute("data-i18n");
        if (key) child.textContent = t(key);
      });
    }
    if (entry.announce && options.announce !== false) {
      const doneLabel = entry.idleKey ? t(entry.idleKey) : entry.idleLabel;
      ZAO_ANNOUNCE.status(formatBusyDoneAnnouncement(doneLabel));
    }
  }

  function refreshBusyControlsOnLangChange() {
    activePendingControls.forEach((entry, controlEl) => {
      if (controlEl.isConnected) {
        renderBusyControlContent(controlEl, resolveBusyLabel(entry), entry);
      }
    });
  }

  async function runPendingAction(controlEl, actionFn, options = {}) {
    if (!controlEl) {
      return await actionFn();
    }
    if (activePendingControls.has(controlEl)) {
      return undefined;
    }
    setControlBusy(controlEl, true, options);
    try {
      return await actionFn();
    } finally {
      setControlBusy(controlEl, false);
    }
  }

  function createLatestRunner(scopeKey) {
    let seq = 0;
    let activeController = null;

    const runner = {
      scopeKey,
      abort() {
        seq += 1;
        if (activeController) {
          activeController.abort();
          activeController = null;
        }
      },
      isPending() {
        return activeController !== null;
      },
      async run(taskFn) {
        const token = ++seq;
        if (activeController) {
          activeController.abort();
        }
        const controller = new AbortController();
        activeController = controller;
        const isCurrent = () => token === seq && !controller.signal.aborted;
        try {
          const result = await taskFn({ signal: controller.signal, token, isCurrent });
          return { stale: !isCurrent(), aborted: false, result };
        } catch (err) {
          if (isAbortError(err) || !isCurrent()) {
            return { stale: true, aborted: isAbortError(err), error: err };
          }
          throw err;
        } finally {
          if (activeController === controller) {
            activeController = null;
          }
        }
      },
    };

    latestScopes.set(scopeKey, runner);
    return runner;
  }

  const systemRunner = createLatestRunner("system");
  const systemModelsRunner = createLatestRunner("system-models");
  const systemOutputsRunner = createLatestRunner("system-outputs");
  const inspectRunner = createLatestRunner("inspect");
  const egmofStatusRunner = createLatestRunner("egmof-status");
  const extractLinkersRunner = createLatestRunner("extract-linkers");
  const librariesRunner = createLatestRunner("libraries");
  const libraryMoleculesRunner = createLatestRunner("library-molecules");
  const historyRunner = createLatestRunner("history");
  const paletteHistoryRunner = createLatestRunner("palette-history");
  const queueRunner = createLatestRunner("queue");
  const queueLogRunner = createLatestRunner("queue-log");
  const queueInspectLogRunner = createLatestRunner("queue-inspect-log");
  const trainPreflightRunner = createLatestRunner("train-preflight");
  const predictPreflightRunner = createLatestRunner("predict-preflight");
  const predictModelMatchRunner = createLatestRunner("predict-model-match");
  const scaffoldPreflightRunner = createLatestRunner("scaffold-preflight");
  const searchPreflightRunner = createLatestRunner("search-preflight");
  const trainAutoMatchRunner = createLatestRunner("train-auto-match");
  const predictAutoMatchRunner = createLatestRunner("predict-auto-match");
  const trainLibraryMatchRunner = createLatestRunner("train-library-match");
  const predictLibraryMatchRunner = createLatestRunner("predict-library-match");

  // ---------------------------------------------------------------------------
  // Navigation, Engine Switcher & Workbench Persistence
  // ---------------------------------------------------------------------------

  const ALL_APP_PANELS = [
    "panel-encode",
    "panel-train",
    "panel-scaffold",
    "panel-egmof",
    "panel-search",
    "panel-cluster",
    "panel-history",
    "panel-system",
  ];

  const PANEL_SNAPSHOT_KEYS = {
    "panel-encode": ["encodeResult"],
    "panel-train": ["trainDataset", "trainResult", "predictResult", "predictHoldout"],
    "panel-scaffold": ["scaffoldResult", "scaffoldTargets"],
    "panel-search": ["searchResult"],
    "panel-cluster": ["clusterResult"],
    "panel-egmof": ["egmofResult"],
    "panel-wavelens": ["wavelensState"],
  };

  const SNAPSHOT_KEY_TO_PANEL = Object.fromEntries(
    Object.entries(PANEL_SNAPSHOT_KEYS).flatMap(([panelId, keys]) => keys.map((key) => [key, panelId]))
  );

  const pendingSnapshotKeysByPanel = new Map(
    Object.entries(PANEL_SNAPSHOT_KEYS).map(([panelId, keys]) => [panelId, new Set(keys)])
  );
  const snapshotHydrationInFlight = new Map();
  let snapshotHydrationReady = false;
  let snapshotHydrationEpoch = 0;

  const dirtyTabs = {
    lang: new Set(),
    theme: new Set(),
    snapshot: new Set(Object.keys(PANEL_SNAPSHOT_KEYS)),
    preflight: new Set(),
  };

  function flushPanelPreflight(panelId) {
    if (!panelId || !dirtyTabs.preflight.has(panelId)) return;
    dirtyTabs.preflight.delete(panelId);
    if (panelId === "panel-encode") {
      if ($("encode-smiles-input")?.value.trim()) {
        runInspect();
      }
    } else if (panelId === "panel-train") {
      if ($("pred-smiles-input")?.value.trim()) {
        schedulePredictPreflight(0);
      }
    } else if (panelId === "panel-scaffold") {
      if ($("scaffold-smiles-input")?.value.trim()) {
        scheduleScaffoldPreflight(0);
      }
    } else if (panelId === "panel-search") {
      if (state.searchMode === "new" && parseSmilesLines($("search-query-smiles")?.value || "").smiles.length > 1) {
        scheduleSearchPreflight(0);
      }
    }
  }

  function getPendingSnapshotKeys(panelId) {
    const pending = pendingSnapshotKeysByPanel.get(panelId);
    return pending ? Array.from(pending) : [];
  }

  function markSnapshotKeyHydrated(key) {
    const panelId = SNAPSHOT_KEY_TO_PANEL[key];
    if (!panelId) return;
    const pending = pendingSnapshotKeysByPanel.get(panelId);
    if (pending) {
      pending.delete(key);
      if (!pending.size) {
        dirtyTabs.snapshot.delete(panelId);
      }
    }
  }

  function clearPendingSnapshotHydration() {
    snapshotHydrationEpoch += 1;
    dirtyTabs.snapshot.clear();
    pendingSnapshotKeysByPanel.forEach((set) => set.clear());
    snapshotHydrationInFlight.clear();
  }

  function activePanelId() {
    return document.querySelector(".tab-panel.active")?.id || "panel-encode";
  }

  const SYSTEM_POLL_MS = 5000;
  const QUEUE_POLL_BUSY_MS = 2000;
  const QUEUE_POLL_IDLE_MS = 10000;
  const LIBRARIES_TTL_MS = 30000;

  function clearDomSignatures() {
    state.domSigs.systemCards = null;
    state.domSigs.systemModels = null;
    state.domSigs.systemOutputs = null;
    state.domSigs.modelsDropdown = null;
    state.domSigs.queuePanel = null;
  }

  const allJobPollers = new Set();

  const TAB_BADGE_IDS = {
    "tab-btn-encode": "tab-badge-encode",
    "tab-btn-search": "tab-badge-search",
    "tab-btn-cluster": "tab-badge-cluster",
    "tab-btn-train": "tab-badge-train",
    "tab-btn-scaffold": "tab-badge-scaffold",
    "tab-btn-egmof": "tab-badge-egmof",
  };
  const tabBadgeState = new Map();
  Object.keys(TAB_BADGE_IDS).forEach((tabId) => {
    tabBadgeState.set(tabId, { running: new Set(), unread: null });
  });

  function renderTabBadges() {
    tabBadgeState.forEach((info, tabId) => {
      const badgeEl = $(TAB_BADGE_IDS[tabId]);
      if (!badgeEl) return;
      badgeEl.classList.remove("is-running", "is-done", "is-error", "hidden");
      if (info.running.size > 0) {
        badgeEl.classList.add("is-running");
        badgeEl.textContent = "";
      } else if (info.unread === "error") {
        badgeEl.classList.add("is-error");
        badgeEl.textContent = "!";
      } else if (info.unread === "done") {
        badgeEl.classList.add("is-done");
        badgeEl.textContent = "✓";
      } else {
        badgeEl.classList.add("hidden");
        badgeEl.textContent = "";
      }
    });
  }

  function updateDocumentTitle() {
    let runningCount = 0;
    let doneCount = 0;
    let errorCount = 0;
    tabBadgeState.forEach((info) => {
      runningCount += info.running.size;
      if (info.unread === "done") doneCount += 1;
      else if (info.unread === "error") errorCount += 1;
    });
    const parts = [];
    if (runningCount > 0) parts.push(t("title.running", { n: runningCount }));
    if (errorCount > 0) parts.push(t("title.error", { n: errorCount }));
    if (doneCount > 0) parts.push(t("title.done", { n: doneCount }));
    const base = t("app.title");
    document.title = parts.length ? `(${parts.join(", ")}) ${base}` : base;
  }

  function setTabRunning(tabBtnId, slotKey, isRunning) {
    const info = tabBadgeState.get(tabBtnId);
    if (!info) return;
    if (isRunning) info.running.add(slotKey);
    else info.running.delete(slotKey);
    renderTabBadges();
    updateDocumentTitle();
  }

  function markTabUnread(tabBtnId, status) {
    const info = tabBadgeState.get(tabBtnId);
    if (!info) return;
    if (status === "error" || info.unread !== "error") {
      info.unread = status === "error" ? "error" : "done";
    }
    renderTabBadges();
    updateDocumentTitle();
  }

  function clearTabUnread(tabBtnId) {
    const info = tabBadgeState.get(tabBtnId);
    if (!info || !info.unread) return;
    info.unread = null;
    renderTabBadges();
    updateDocumentTitle();
  }

  function stopPolling() {
    queueRunner.abort();
    queueLogRunner.abort();
    if (state.systemTimer !== null) {
      clearInterval(state.systemTimer);
      state.systemTimer = null;
    }
    if (state.queueTimer !== null) {
      clearTimeout(state.queueTimer);
      state.queueTimer = null;
    }
    allJobPollers.forEach((poller) => {
      if (state.isShutdown) poller.stop();
      else poller.pause();
    });
  }

  function scheduleQueuePoll(isBusy) {
    if (state.queueTimer !== null) {
      clearTimeout(state.queueTimer);
      state.queueTimer = null;
    }
    if (document.hidden || state.isShutdown) return;
    const delay = isBusy ? QUEUE_POLL_BUSY_MS : QUEUE_POLL_IDLE_MS;
    state.queueTimer = setTimeout(() => {
      state.queueTimer = null;
      if (!document.hidden && !state.isShutdown) {
        refreshQueue();
      }
    }, delay);
  }

  function startPolling() {
    if (document.hidden || state.isShutdown) return;
    if (state.systemTimer === null) {
      state.systemTimer = setInterval(() => {
        if (!document.hidden && !state.isShutdown) {
          refreshTelemetry();
        }
      }, SYSTEM_POLL_MS);
    }
  }

  function handleVisibilityChange() {
    if (state.isShutdown) return;
    if (document.hidden) {
      flushPendingSnapshots();
      stopPolling();
    } else {
      startPolling();
      refreshTelemetry();
      refreshQueue();
      allJobPollers.forEach((poller) => poller.resume());
    }
  }

  const tabLoaderInFlight = {
    libraries: false,
    history: false,
    egmofStatus: false,
  };

  function runTabLazyLoaders(tabBtnId) {
    if (tabBtnId === "tab-btn-search" || tabBtnId === "tab-btn-cluster" || tabBtnId === "tab-btn-train") {
      ensureLibrariesLoaded({ loadMolecules: tabBtnId === "tab-btn-search" });
    } else if (tabBtnId === "tab-btn-egmof") {
      if (!state.egmofStatus && !tabLoaderInFlight.egmofStatus && !egmofStatusRunner.isPending()) {
        tabLoaderInFlight.egmofStatus = true;
        Promise.resolve(refreshEgmofStatus({ silent: true })).finally(() => {
          tabLoaderInFlight.egmofStatus = false;
        });
      }
    } else if (tabBtnId === "tab-btn-history") {
      refreshQueue();
      if (!tabLoaderInFlight.history) {
        tabLoaderInFlight.history = true;
        Promise.resolve(loadHistory()).finally(() => {
          tabLoaderInFlight.history = false;
        });
      }
    } else if (tabBtnId === "tab-btn-system") {
      ensureLibrariesLoaded({ loadMolecules: false });
      loadSystemModelsHealth();
      loadSystemOutputs();
    }
  }

  function utf8ByteLength(str) {
    const len = str.length;
    let bytes = len;
    for (let i = 0; i < len; i++) {
      const code = str.charCodeAt(i);
      if (code < 0x80) continue;
      if (code < 0x800) {
        bytes += 1;
      } else if (code >= 0xd800 && code <= 0xdbff && i + 1 < len) {
        const next = str.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          bytes += 2;
          i += 1;
        } else {
          bytes += 2;
        }
      } else {
        bytes += 2;
      }
    }
    return bytes;
  }

  function updateSessionStatusIndicator() {
    const wrap = $("session-save-status");
    const textEl = $("session-save-text");
    if (!wrap || !textEl) return;
    let key = "session.saved";
    if (!state.storageAvailable) {
      key = "session.unavailable";
    } else if (!state.snapshotStorageAvailable) {
      key = "session.snapshot_unavailable";
    } else if (state.draftInputsOmitted) {
      key = "session.partial";
    } else if (state.snapshotOmittedKeys.size > 0) {
      key = "session.snapshot_partial";
    } else if (state.sessionJustReset) {
      key = "session.reset";
    }
    wrap.classList.toggle("unavailable", key !== "session.saved" && key !== "session.reset");
    textEl.dataset.i18n = key;
    const text = t(key);
    if (textEl.textContent !== text) textEl.textContent = text;
  }

  let snapshotDb = null;
  let snapshotDbPromise = null;
  const pendingSnapshotWrites = new Map();
  const snapshotWriteSeq = new Map();
  let snapshotClearGeneration = 0;
  let pendingSnapshotFlushHandle = null;
  let pendingSnapshotFlushKind = null;

  function serializeSnapshot(value) {
    const ancestors = [];
    return JSON.stringify(value, function (key, val) {
      if (val !== null && typeof val === "object") {
        if (key !== "") {
          while (ancestors.length > 0 && ancestors[ancestors.length - 1] !== this) {
            ancestors.pop();
          }
        }
        ancestors.push(val);
        return val;
      }
      if (
        typeof val === "string" &&
        (key === "path" || key.endsWith("_path"))
      ) {
        while (ancestors.length > 0 && ancestors[ancestors.length - 1] !== this) {
          ancestors.pop();
        }
        if (ancestors.length <= 13 && !Array.isArray(this)) {
          return undefined;
        }
      }
      return val;
    });
  }

  function decodeSnapshotRecord(record) {
    if (!record || typeof record !== "object") return record ?? null;
    if (record.encoding === "json" && typeof record.json === "string") {
      try {
        return JSON.parse(record.json);
      } catch (_) {
        return null;
      }
    }
    if ("data" in record) return record.data;
    return record;
  }

  function cancelScheduledSnapshotFlush() {
    if (pendingSnapshotFlushHandle === null) return;
    if (pendingSnapshotFlushKind === "idle" && typeof cancelIdleCallback === "function") {
      cancelIdleCallback(pendingSnapshotFlushHandle);
    } else {
      clearTimeout(pendingSnapshotFlushHandle);
    }
    pendingSnapshotFlushHandle = null;
    pendingSnapshotFlushKind = null;
  }

  function schedulePendingSnapshotFlush() {
    if (pendingSnapshotFlushHandle !== null) return;
    const run = () => {
      pendingSnapshotFlushHandle = null;
      pendingSnapshotFlushKind = null;
      flushPendingSnapshots();
    };
    if (typeof requestIdleCallback === "function") {
      pendingSnapshotFlushKind = "idle";
      pendingSnapshotFlushHandle = requestIdleCallback(run, { timeout: 250 });
    } else {
      pendingSnapshotFlushKind = "timeout";
      pendingSnapshotFlushHandle = setTimeout(run, 0);
    }
  }

  function openSnapshotDb() {
    let idb = null;
    try {
      idb = typeof indexedDB !== "undefined" ? indexedDB : null;
    } catch (_) {
      idb = null;
    }
    if (!idb) {
      snapshotDb = null;
      state.snapshotStorageAvailable = false;
      updateSessionStatusIndicator();
      return Promise.resolve(null);
    }
    if (snapshotDb) return Promise.resolve(snapshotDb);
    if (snapshotDbPromise) return snapshotDbPromise;
    snapshotDbPromise = new Promise((resolve) => {
      try {
        const req = idb.open(SNAPSHOT_DB_NAME, SNAPSHOT_DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(SNAPSHOT_STORE_NAME)) {
            db.createObjectStore(SNAPSHOT_STORE_NAME);
          }
        };
        req.onsuccess = () => {
          const db = req.result;
          snapshotDb = db;
          db.onclose = () => {
            if (snapshotDb === db) snapshotDb = null;
            snapshotDbPromise = null;
          };
          db.onversionchange = () => {
            if (snapshotDb === db) snapshotDb = null;
            db.close();
            snapshotDbPromise = null;
          };
          state.snapshotStorageAvailable = true;
          updateSessionStatusIndicator();
          resolve(db);
        };
        req.onerror = () => {
          snapshotDb = null;
          snapshotDbPromise = null;
          state.snapshotStorageAvailable = false;
          updateSessionStatusIndicator();
          resolve(null);
        };
        req.onblocked = () => {
          snapshotDb = null;
          snapshotDbPromise = null;
          state.snapshotStorageAvailable = false;
          updateSessionStatusIndicator();
          resolve(null);
        };
      } catch (_) {
        snapshotDb = null;
        snapshotDbPromise = null;
        state.snapshotStorageAvailable = false;
        updateSessionStatusIndicator();
        resolve(null);
      }
    });
    return snapshotDbPromise;
  }

  function deleteSnapshotFromDb(db, key) {
    if (!db) return Promise.resolve(false);
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(SNAPSHOT_STORE_NAME, "readwrite");
        tx.objectStore(SNAPSHOT_STORE_NAME).delete(key);
        if (typeof tx.commit === "function") tx.commit();
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
        tx.onabort = () => resolve(false);
      } catch (_) {
        resolve(false);
      }
    });
  }

  async function deleteSnapshot(key) {
    const pending = pendingSnapshotWrites.get(key);
    if (pending) {
      pendingSnapshotWrites.delete(key);
      pending.resolvers.forEach((resolve) => resolve(false));
      if (pendingSnapshotWrites.size === 0) cancelScheduledSnapshotFlush();
    }
    snapshotWriteSeq.set(key, (snapshotWriteSeq.get(key) || 0) + 1);
    const db = snapshotDb || (await openSnapshotDb());
    return deleteSnapshotFromDb(db, key);
  }

  async function clearAllSnapshots() {
    clearPendingSnapshotHydration();
    cancelScheduledSnapshotFlush();
    snapshotClearGeneration += 1;
    pendingSnapshotWrites.forEach((entry) => {
      entry.resolvers.forEach((resolve) => resolve(false));
    });
    pendingSnapshotWrites.clear();
    snapshotWriteSeq.clear();
    const db = snapshotDb || (await openSnapshotDb());
    if (!db) return false;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(SNAPSHOT_STORE_NAME, "readwrite");
        tx.objectStore(SNAPSHOT_STORE_NAME).clear();
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
        tx.onabort = () => resolve(false);
      } catch (_) {
        resolve(false);
      }
    });
  }

  function putSnapshotRecord(db, key, record) {
    if (!db) return Promise.resolve(false);
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(SNAPSHOT_STORE_NAME, "readwrite");
        tx.objectStore(SNAPSHOT_STORE_NAME).put(record, key);
        if (typeof tx.commit === "function") tx.commit();
        tx.oncomplete = () => {
          state.snapshotStorageAvailable = true;
          state.snapshotOmittedKeys.delete(key);
          updateSessionStatusIndicator();
          resolve(true);
        };
        const onFail = () => {
          const errName = tx.error?.name || "";
          if (errName === "QuotaExceededError") {
            state.snapshotOmittedKeys.add(key);
          } else {
            state.snapshotStorageAvailable = false;
          }
          updateSessionStatusIndicator();
          resolve(false);
        };
        tx.onerror = onFail;
        tx.onabort = onFail;
      } catch (err) {
        if (err && err.name === "QuotaExceededError") {
          state.snapshotOmittedKeys.add(key);
        } else {
          state.snapshotStorageAvailable = false;
        }
        updateSessionStatusIndicator();
        resolve(false);
      }
    });
  }

  function writeSnapshotNow(key, value, seq, clearGen) {
    const isStale = () => clearGen !== snapshotClearGeneration || snapshotWriteSeq.get(key) !== seq;
    if (isStale()) return Promise.resolve(false);

    if (value === null || value === undefined) {
      state.snapshotOmittedKeys.delete(key);
      const runDelete = (db) => {
        if (isStale()) return false;
        return deleteSnapshotFromDb(db, key).then(() => {
          if (!isStale()) updateSessionStatusIndicator();
          return true;
        });
      };
      if (snapshotDb) return runDelete(snapshotDb);
      return openSnapshotDb().then(runDelete);
    }

    let serialized;
    let oversized = false;
    try {
      serialized = serializeSnapshot(value);
      if (typeof serialized !== "string") {
        state.snapshotOmittedKeys.delete(key);
        const runDelete = (db) => {
          if (isStale()) return false;
          return deleteSnapshotFromDb(db, key).then(() => {
            if (!isStale()) updateSessionStatusIndicator();
            return true;
          });
        };
        if (snapshotDb) return runDelete(snapshotDb);
        return openSnapshotDb().then(runDelete);
      }
      if (serialized.length > MAX_SNAPSHOT_BYTES) {
        oversized = true;
      } else if (serialized.length * 3 > MAX_SNAPSHOT_BYTES) {
        oversized = utf8ByteLength(serialized) > MAX_SNAPSHOT_BYTES;
      }
    } catch (_) {
      state.snapshotOmittedKeys.add(key);
      updateSessionStatusIndicator();
      return Promise.resolve(false);
    }

    if (oversized) {
      state.snapshotOmittedKeys.add(key);
      const runDelete = (db) => {
        if (isStale()) return false;
        return deleteSnapshotFromDb(db, key).then(() => {
          if (!isStale()) updateSessionStatusIndicator();
          return false;
        });
      };
      if (snapshotDb) return runDelete(snapshotDb);
      return openSnapshotDb().then(runDelete);
    }

    const record = { updatedAt: Date.now(), encoding: "json", json: serialized };
    if (snapshotDb) {
      return putSnapshotRecord(snapshotDb, key, record);
    }
    return openSnapshotDb().then((db) => {
      if (!db || isStale()) return false;
      return putSnapshotRecord(db, key, record);
    });
  }

  function flushPendingSnapshots() {
    cancelScheduledSnapshotFlush();
    if (pendingSnapshotWrites.size === 0) return;
    const batch = Array.from(pendingSnapshotWrites.entries());
    pendingSnapshotWrites.clear();
    batch.forEach(([key, entry]) => {
      writeSnapshotNow(key, entry.value, entry.seq, entry.clearGen).then((ok) => {
        entry.resolvers.forEach((resolve) => resolve(ok));
      });
    });
  }

  function saveSnapshot(key, value) {
    markSnapshotKeyHydrated(key);
    const seq = (snapshotWriteSeq.get(key) || 0) + 1;
    snapshotWriteSeq.set(key, seq);
    const existing = pendingSnapshotWrites.get(key);
    const resolvers = existing ? existing.resolvers : [];
    const promise = new Promise((resolve) => {
      resolvers.push(resolve);
    });
    pendingSnapshotWrites.set(key, {
      value,
      seq,
      clearGen: snapshotClearGeneration,
      resolvers,
    });
    schedulePendingSnapshotFlush();
    return promise;
  }

  async function loadSnapshot(key) {
    const db = await openSnapshotDb();
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(SNAPSHOT_STORE_NAME, "readonly");
        const req = tx.objectStore(SNAPSHOT_STORE_NAME).get(key);
        req.onsuccess = () => {
          resolve(decodeSnapshotRecord(req.result));
        };
        req.onerror = () => resolve(null);
        tx.onerror = () => resolve(null);
        tx.onabort = () => resolve(null);
      } catch (_) {
        resolve(null);
      }
    });
  }

  async function loadSnapshotsByKeys(keys) {
    const keyList = Array.from(new Set(Array.isArray(keys) ? keys.filter(Boolean) : []));
    if (!keyList.length) return {};
    const db = await openSnapshotDb();
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(SNAPSHOT_STORE_NAME, "readonly");
        const store = tx.objectStore(SNAPSHOT_STORE_NAME);
        const result = {};
        let settled = false;
        const finish = (val) => {
          if (settled) return;
          settled = true;
          resolve(val);
        };
        keyList.forEach((key) => {
          const req = store.get(key);
          req.onsuccess = () => {
            const val = req.result;
            if (val !== undefined) {
              result[key] = decodeSnapshotRecord(val);
            }
          };
        });
        tx.oncomplete = () => finish(result);
        tx.onerror = () => {
          state.snapshotStorageAvailable = false;
          updateSessionStatusIndicator();
          finish(null);
        };
        tx.onabort = () => {
          state.snapshotStorageAvailable = false;
          updateSessionStatusIndicator();
          finish(null);
        };
      } catch (_) {
        state.snapshotStorageAvailable = false;
        updateSessionStatusIndicator();
        resolve(null);
      }
    });
  }

  function saveTrainDatasetSnapshot() {
    if (!state.trainDataset && !state.trainCsvData) {
      saveSnapshot("trainDataset", null);
      syncLens();
      return;
    }
    const canDeriveFromCsv = Boolean(
      state.trainCsvData &&
      Array.isArray(state.trainCsvData.rows) &&
      !state.trainDatasetCleaned
    );
    const payload = {
      trainCsvData: state.trainCsvData,
      trainCsvFileName: state.trainCsvFileName,
      lastTrainDatasetInfo: state.lastTrainDatasetInfo,
      trainTargetProfile: state.trainTargetProfile,
      smilesCol: $("train-smiles-col")?.value || null,
      targetCol: $("train-target-col")?.value || null,
      trainDatasetCleaned: Boolean(state.trainDatasetCleaned),
    };
    if (!canDeriveFromCsv) {
      payload.trainDataset = state.trainDataset;
    }
    saveSnapshot("trainDataset", payload);
    syncLens();
  }

  function savePredictHoldoutSnapshot() {
    const snap = typeof predictImporter?.exportTargetSnapshot === "function"
      ? predictImporter.exportTargetSnapshot()
      : null;
    if (!snap) {
      saveSnapshot("predictHoldout", null);
      return;
    }
    saveSnapshot("predictHoldout", snap);
  }

  function saveScaffoldTargetsSnapshot() {
    const snap = typeof scaffoldImporter?.exportTargetSnapshot === "function"
      ? scaffoldImporter.exportTargetSnapshot()
      : null;
    if (!snap) {
      saveSnapshot("scaffoldTargets", null);
      return;
    }
    saveSnapshot("scaffoldTargets", snap);
  }

  function saveEgmofSnapshot() {
    if (!state.egmofExtracted && (!state.egmofMofs || !state.egmofMofs.length)) {
      saveSnapshot("egmofResult", null);
      return;
    }
    saveSnapshot("egmofResult", {
      egmofMofs: state.egmofMofs || [],
      lastEgmofMetrics: state.lastEgmofMetrics || null,
      egmofMofCsvName: state.egmofMofCsvName || null,
      egmofExtracted: state.egmofExtracted || null,
    });
  }

  function saveWorkflowChainSnapshot() {
    if (!state.workflowChain) {
      saveSnapshot("workflowChain", null);
      return;
    }
    saveSnapshot("workflowChain", state.workflowChain);
  }

  function syncTrainScoringOptions({ notify = false, persist = false } = {}) {
    const taskEl = $("tr-task-type");
    const scoringEl = $("tr-scoring");
    if (!taskEl || !scoringEl) return false;
    const taskType = taskEl.value === "classification" ? "classification" : "regression";
    const allowed = TRAIN_SCORING_OPTIONS_BY_TASK[taskType] || TRAIN_SCORING_OPTIONS_BY_TASK.regression;
    Array.from(scoringEl.options).forEach((opt) => {
      const ok = allowed.has(opt.value);
      opt.disabled = !ok;
      opt.hidden = !ok;
    });
    const prev = scoringEl.value || "auto";
    let reset = false;
    if (!allowed.has(prev)) {
      scoringEl.value = "auto";
      reset = true;
      if (notify) {
        showToast(t("train.toast_scoring_reset", { prev }), "info");
      }
      if (persist) {
        saveWorkbenchState();
      }
    }
    return reset;
  }

  const spilledTextareaValues = new Map();

  function draftSpilloverKey(id) {
    return DRAFT_SPILLOVER_PREFIX + id;
  }

  function canUseSnapshotStorage() {
    if (!state.snapshotStorageAvailable) return false;
    try {
      return typeof indexedDB !== "undefined" && indexedDB !== null;
    } catch (_) {
      return false;
    }
  }

  function isDraftWithinSnapshotLimit(val) {
    if (typeof val !== "string") return false;
    const maxRawBytes = MAX_SNAPSHOT_BYTES - 2;
    if (val.length > maxRawBytes) return false;
    if (val.length * 3 <= maxRawBytes) return true;
    return utf8ByteLength(val) <= maxRawBytes;
  }

  function isQuotaExceededError(err) {
    if (!err) return false;
    if (err.name === "QuotaExceededError" || err.name === "NS_ERROR_DOM_QUOTA_REACHED") {
      return true;
    }
    return err.code === 22 || err.code === 1014;
  }

  function readWorkbenchState() {
    let raw;
    try {
      raw = localStorage.getItem(STATE_STORAGE_KEY);
      state.storageAvailable = true;
    } catch (_) {
      state.storageAvailable = false;
      return null;
    }
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_) {
      return null;
    }
  }

  function saveWorkbenchState() {
    clearTimeout(state.saveTimer);
    state.saveTimer = null;
    state.sessionJustReset = false;
    const activeBtn = document.querySelector(".nav-item.active");
    const fields = {};
    PERSISTED_VALUE_IDS.forEach((id) => {
      const el = $(id);
      if (!el) return;
      if (id === "pred-model-select" && state.savedPredModel) {
        fields[id] = state.savedPredModel;
      } else if (id === "tr-library-select" && state.savedTrainLibrary) {
        fields[id] = state.savedTrainLibrary;
      } else if (id === "pred-library-select" && state.savedPredictLibrary) {
        fields[id] = state.savedPredictLibrary;
      } else if (id === "search-library" && state.savedSearchLibrary) {
        fields[id] = state.savedSearchLibrary;
      } else if (id === "cluster-library" && state.savedClusterLibrary) {
        fields[id] = state.savedClusterLibrary;
      } else if (id === "search-query-index") {
        if (state.savedSearchQueryIndex !== null) {
          fields[id] = state.savedSearchQueryIndex;
        } else if (el.value !== "") {
          fields[id] = el.value;
        } else if (state.selectedQueryIndex !== null) {
          fields[id] = String(state.selectedQueryIndex);
        } else {
          fields[id] = "";
        }
      } else {
        fields[id] = el.value;
      }
    });
    const checks = {};
    PERSISTED_CHECK_IDS.forEach((id) => {
      const el = $(id);
      if (el) checks[id] = Boolean(el.checked);
    });
    const textareas = {};
    const spilledTextareas = [];
    const spillWrites = new Map();
    const spillDeletes = new Set();
    let textareaBytes = 0;
    let draftInputsOmitted = false;
    const idbAvailable = canUseSnapshotStorage();

    const queueSpillOrOmit = (id, val) => {
      if (idbAvailable && isDraftWithinSnapshotLimit(val)) {
        if (!spilledTextareas.includes(id)) spilledTextareas.push(id);
        spillWrites.set(id, val);
        spillDeletes.delete(id);
      } else {
        draftInputsOmitted = true;
        spillWrites.delete(id);
        if (state.spilledTextareaIds.has(id)) {
          spillDeletes.add(id);
        }
      }
    };

    PERSISTED_TEXTAREA_IDS.forEach((id) => {
      const el = $(id);
      if (!el) return;
      const val = el.value || "";
      if (!val && state.pendingSpilledTextareas.has(id)) {
        if (!spilledTextareas.includes(id)) spilledTextareas.push(id);
        return;
      }
      const remainingBytes = MAX_TEXTAREA_BYTES - textareaBytes;
      if (val.length > remainingBytes) {
        queueSpillOrOmit(id, val);
        return;
      }
      const bytes = utf8ByteLength(val);
      if (bytes <= remainingBytes) {
        textareas[id] = val;
        textareaBytes += bytes;
        if (state.spilledTextareaIds.has(id)) {
          spillDeletes.add(id);
        }
      } else {
        queueSpillOrOmit(id, val);
      }
    });

    const payload = {
      activeTab: activeBtn ? activeBtn.id : "tab-btn-encode",
      engine: state.engine,
      searchMode: state.searchMode,
      fields,
      checks,
      textareas,
      spilledTextareas,
      draftInputsOmitted,
      wavelens: state.wavelensSnapshot || null,
    };

    let savedOk = false;
    try {
      localStorage.setItem(STATE_STORAGE_KEY, JSON.stringify(payload));
      savedOk = true;
    } catch (err) {
      if (isQuotaExceededError(err)) {
        const inlineEntries = Object.entries(textareas);
        const hasInlineContent = inlineEntries.some(([, val]) => Boolean(val));
        if (hasInlineContent) {
          payload.textareas = {};
          inlineEntries.forEach(([id, val]) => {
            if (!val) return;
            queueSpillOrOmit(id, val);
          });
          payload.spilledTextareas = spilledTextareas;
          payload.draftInputsOmitted = draftInputsOmitted;
          try {
            localStorage.setItem(STATE_STORAGE_KEY, JSON.stringify(payload));
            savedOk = true;
          } catch (retryErr) {
            if (!isQuotaExceededError(retryErr)) {
              state.storageAvailable = false;
            } else {
              draftInputsOmitted = true;
            }
          }
        } else {
          draftInputsOmitted = true;
        }
      } else {
        state.storageAvailable = false;
      }
    }

    if (savedOk) {
      state.storageAvailable = true;
      state.draftInputsOmitted = draftInputsOmitted;
    } else if (draftInputsOmitted) {
      state.draftInputsOmitted = true;
    }

    spillDeletes.forEach((id) => {
      state.spilledTextareaIds.delete(id);
      spilledTextareaValues.delete(id);
      saveSnapshot(draftSpilloverKey(id), null);
    });
    spillWrites.forEach((val, id) => {
      state.spilledTextareaIds.add(id);
      if (spilledTextareaValues.get(id) === val) return;
      spilledTextareaValues.set(id, val);
      const key = draftSpilloverKey(id);
      saveSnapshot(key, val).then((ok) => {
        if (!ok && state.spilledTextareaIds.has(id) && spilledTextareaValues.get(id) === val) {
          spilledTextareaValues.delete(id);
          if (state.snapshotOmittedKeys.has(key) || !state.snapshotStorageAvailable) {
            state.spilledTextareaIds.delete(id);
            state.draftInputsOmitted = true;
            updateSessionStatusIndicator();
          }
        }
      });
    });

    updateSessionStatusIndicator();
  }

  function scheduleSaveWorkbenchState() {
    clearTimeout(state.saveTimer);
    state.saveTimer = setTimeout(saveWorkbenchState, 250);
  }

  function syncScaffoldParamBounds() {
    const isKfold = $("scaf-mode").value === "kfold";
    if (isKfold) {
      $("scaf-param").min = "2";
      $("scaf-param").max = "20";
      $("scaf-param").step = "1";
    } else {
      $("scaf-param").min = "0.1";
      $("scaf-param").max = "0.8";
      $("scaf-param").step = "0.05";
    }
    const seedWrap = $("scaf-seed-wrap");
    if (seedWrap) {
      const stratifyChecked = Boolean($("scaf-stratify")?.checked);
      seedWrap.classList.toggle("hidden", isKfold && !stratifyChecked);
    }
  }

  function restoreWorkbenchState() {
    const saved = readWorkbenchState();
    state.draftInputsOmitted = saved?.draftInputsOmitted === true;
    updateSessionStatusIndicator();
    if (!saved) {
      syncTrainScoringOptions({ notify: false, persist: false });
      return;
    }
    state.hasSavedSession = true;

    if (saved.engine === "windows" || saved.engine === "wsl2") {
      setEngine(saved.engine, { persist: false });
    }
    if (saved.searchMode === "library" || saved.searchMode === "new") {
      setSearchMode(saved.searchMode, { persist: false });
    }
    if (saved.fields && typeof saved.fields === "object") {
      PERSISTED_VALUE_IDS.forEach((id) => {
        const el = $(id);
        if (!el || !Object.prototype.hasOwnProperty.call(saved.fields, id)) return;
        const val = saved.fields[id];
        if (typeof val !== "string") return;
        if (id === "pred-model-select") {
          state.savedPredModel = val;
          return;
        }
        if (id === "tr-library-select") {
          state.savedTrainLibrary = val || null;
          return;
        }
        if (id === "pred-library-select") {
          state.savedPredictLibrary = val || null;
          return;
        }
        if (id === "search-library") {
          state.savedSearchLibrary = val || null;
          return;
        }
        if (id === "cluster-library") {
          state.savedClusterLibrary = val || null;
          return;
        }
        if (id === "search-query-index") {
          state.savedSearchQueryIndex = val !== "" ? val : null;
          return;
        }
        if (el.tagName === "SELECT") {
          if (Array.from(el.options).some((opt) => opt.value === val)) {
            el.value = val;
          }
        } else {
          el.value = val;
        }
      });
      syncScaffoldParamBounds();
    }
    syncTrainScoringOptions({ notify: false, persist: false });
    if (saved.checks && typeof saved.checks === "object") {
      PERSISTED_CHECK_IDS.forEach((id) => {
        const el = $(id);
        if (el && typeof saved.checks[id] === "boolean") {
          el.checked = saved.checks[id];
        }
      });
    }
    state.spilledTextareaIds.clear();
    state.pendingSpilledTextareas.clear();
    spilledTextareaValues.clear();
    PERSISTED_TEXTAREA_IDS.forEach((id) => {
      const el = $(id);
      if (!el) return;
      if (saved.textareas && typeof saved.textareas === "object" && typeof saved.textareas[id] === "string") {
        el.value = saved.textareas[id];
      } else if (saved.fields && typeof saved.fields === "object" && typeof saved.fields[id] === "string") {
        el.value = saved.fields[id];
      }
    });
    if (Array.isArray(saved.spilledTextareas)) {
      saved.spilledTextareas.forEach((id) => {
        if (typeof id === "string" && PERSISTED_TEXTAREA_ID_SET.has(id)) {
          state.spilledTextareaIds.add(id);
          state.pendingSpilledTextareas.add(id);
        }
      });
    }
    state.wavelensSnapshot = normalizeWaveLensSnapshot(saved.wavelens);
    const hash = location.hash || "";
    const isTheoryDeepLink = hash === "#theory" || hash.startsWith("#th-");
    if (!isTheoryDeepLink && typeof saved.activeTab === "string" && $(saved.activeTab)) {
      activateTab(saved.activeTab, { persist: false });
    }
  }

  function wirePersistenceListeners() {
    const flushAllPending = () => {
      if (state.saveTimer !== null) saveWorkbenchState();
      flushPendingSnapshots();
    };
    window.addEventListener("beforeunload", flushAllPending);
    window.addEventListener("pagehide", flushAllPending);
    PERSISTED_VALUE_IDS.forEach((id) => {
      const el = $(id);
      if (!el) return;
      const evt = el.tagName === "SELECT" ? "change" : "input";
      el.addEventListener(evt, scheduleSaveWorkbenchState);
    });
    PERSISTED_CHECK_IDS.forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("change", saveWorkbenchState);
    });
    PERSISTED_TEXTAREA_IDS.forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", () => {
          state.pendingSpilledTextareas.delete(id);
          scheduleSaveWorkbenchState();
        });
      }
    });
  }

  const ZaoFocus = window.ZaoFocus;
  const {
    focusProgrammatic,
    guardPanelHide,
    isElementVisibleForFocus,
    captureFocusIntent,
    restoreFocusFromIntent,
    restoreFocusAfterRemoval,
    getVisibleFocusables,
    setElementHidden,
  } = ZaoFocus;

  // ---------------------------------------------------------------------------
  // Shared inline clean-undo bar across Train, Predict, Encode, Scaffold, and Search
  // ---------------------------------------------------------------------------
  const pendingCleanFocusIntents = {
    train: null,
    predict: null,
    encode: null,
    scaffold: null,
    search: null,
  };

  const CLEAN_UNDO_PANELS = {
    train: {
      barId: "train-clean-undo-bar",
      undoBtnId: "btn-undo-train-clean",
      dismissBtnId: "btn-dismiss-train-clean-undo",
      cleanBtnId: "btn-clean-train-dataset",
      getContainer: () => $("train-rec-card") || $("panel-train"),
      getFallback: () => $("train-rec-card") || $("panel-train"),
      onUndo: () => undoTrainClean(),
    },
    predict: {
      barId: "predict-clean-undo-bar",
      undoBtnId: "btn-undo-predict-clean",
      dismissBtnId: "btn-dismiss-predict-clean-undo",
      cleanBtnId: "btn-exclude-pred-ineligible",
      getContainer: () => $("predict-rec-card") || $("card-predict"),
      getFallback: () => $("predict-rec-card") || $("pred-smiles-input") || $("card-predict"),
      onUndo: () => undoPredictClean(),
    },
    encode: {
      barId: "encode-clean-undo-bar",
      undoBtnId: "btn-undo-encode-clean",
      dismissBtnId: "btn-dismiss-encode-clean-undo",
      cleanBtnId: "btn-clean-encode",
      getContainer: () => $("encode-clean-undo-bar")?.closest(".card") || $("panel-encode"),
      getFallback: () => $("encode-clean-undo-bar")?.closest(".card") || $("encode-smiles-input") || $("panel-encode"),
      onUndo: () => undoEncodeClean(),
    },
    scaffold: {
      barId: "scaffold-clean-undo-bar",
      undoBtnId: "btn-undo-scaffold-clean",
      dismissBtnId: "btn-dismiss-scaffold-clean-undo",
      cleanBtnId: "btn-clean-scaffold",
      getContainer: () => $("scaffold-clean-undo-bar")?.closest(".card-toolbar") || $("panel-scaffold"),
      getFallback: () => $("btn-clean-scaffold") || $("scaffold-smiles-input") || $("panel-scaffold"),
      onUndo: () => undoScaffoldClean(),
    },
    search: {
      barId: "search-clean-undo-bar",
      undoBtnId: "btn-undo-search-clean",
      dismissBtnId: "btn-dismiss-search-clean-undo",
      cleanBtnId: "btn-clean-search-queries",
      getContainer: () => $("search-rec-card") || $("panel-search"),
      getFallback: () => $("search-rec-card") || $("search-query-smiles") || $("panel-search"),
      onUndo: () => undoSearchClean(),
    },
  };

  function hasCleanUndo(panel) {
    return Boolean(state.cleanSnapshots && state.cleanSnapshots[panel]);
  }

  function getCleanUndoButton(panel) {
    const cfg = CLEAN_UNDO_PANELS[panel];
    return cfg ? $(cfg.undoBtnId) : null;
  }

  function renderCleanUndoBar(panel) {
    const cfg = CLEAN_UNDO_PANELS[panel];
    if (!cfg) return;
    const bar = $(cfg.barId);
    if (!bar) return;
    const snap = state.cleanSnapshots[panel];
    if (!snap) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }

    const summaryText = snap.summaryKey
      ? t(snap.summaryKey, snap.summaryVars || {})
      : (snap.summaryText || t("clean.undo_bar_label"));

    const focusedId =
      document.activeElement && bar.contains(document.activeElement)
        ? document.activeElement.id
        : null;

    bar.innerHTML = "";
    const summaryEl = document.createElement("span");
    summaryEl.className = "clean-undo-summary";
    summaryEl.textContent = summaryText;

    const actionsEl = document.createElement("div");
    actionsEl.className = "clean-undo-actions";

    const undoBtn = document.createElement("button");
    undoBtn.type = "button";
    undoBtn.id = cfg.undoBtnId;
    undoBtn.className = "btn btn-primary btn-sm";
    undoBtn.textContent = t("clean.undo");
    undoBtn.addEventListener("click", () => {
      const intent = ZaoFocus.captureFocusIntent(undoBtn, cfg.getContainer());
      cfg.onUndo();
      ZaoFocus.restoreFocusFromIntent(intent, {
        preferredEl: $(cfg.cleanBtnId),
        container: cfg.getContainer(),
        fallbackEl: cfg.getFallback(),
      });
    });

    const dismissBtn = document.createElement("button");
    dismissBtn.type = "button";
    dismissBtn.id = cfg.dismissBtnId;
    dismissBtn.className = "btn btn-secondary btn-sm";
    dismissBtn.textContent = t("clean.dismiss");
    dismissBtn.addEventListener("click", () => {
      const intent = ZaoFocus.captureFocusIntent(dismissBtn, cfg.getContainer());
      clearCleanUndo(panel);
      ZaoFocus.restoreFocusFromIntent(intent, {
        preferredEl: $(cfg.cleanBtnId),
        container: cfg.getContainer(),
        fallbackEl: cfg.getFallback(),
      });
    });

    actionsEl.appendChild(undoBtn);
    actionsEl.appendChild(dismissBtn);
    bar.appendChild(summaryEl);
    bar.appendChild(actionsEl);
    bar.classList.remove("hidden");

    if (focusedId) {
      const restored = $(focusedId);
      if (restored && bar.contains(restored)) {
        focusProgrammatic(restored);
      }
    }
  }

  function clearCleanUndo(panel) {
    if (!Object.prototype.hasOwnProperty.call(state.cleanSnapshots, panel)) return;
    const hadSnap = Boolean(state.cleanSnapshots[panel]);
    state.cleanSnapshots[panel] = null;
    if (hadSnap || !$(CLEAN_UNDO_PANELS[panel]?.barId)?.classList.contains("hidden")) {
      renderCleanUndoBar(panel);
      if (panel === "search" && hadSnap) {
        renderSearchRecommendations();
      }
    }
  }

  function clearAllCleanUndos() {
    Object.keys(state.cleanSnapshots).forEach((k) => {
      state.cleanSnapshots[k] = null;
      renderCleanUndoBar(k);
    });
  }

  // ---------------------------------------------------------------------------
  // Shared pre-clean preview & confirmation modal across all four clean flows
  // ---------------------------------------------------------------------------
  const CLEAN_PREVIEW_MAX_ROWS = 200;
  const CLEAN_REASON_I18N = {
    empty_smiles: "clean.reason_empty_smiles",
    invalid_smiles: "clean.reason_invalid_smiles",
    mw_out_of_range: "clean.reason_mw_out_of_range",
    atoms_gt_100: "clean.reason_atoms_gt_100",
    missing_mmff94: "clean.reason_missing_mmff94",
    standardize_failed: "clean.reason_standardize_failed",
    duplicate_salt: "clean.reason_duplicate_salt",
    ineligible: "clean.reason_ineligible",
  };
  let activeCleanPreviewResolver = null;

  function cleanReasonLabel(reason) {
    const key = CLEAN_REASON_I18N[reason];
    return key ? t(key) : String(reason || t("clean.reason_ineligible"));
  }

  function openCleanPreviewModal(panel, payload = {}) {
    const dialog = $("clean-preview-dialog");
    if (!dialog) {
      return Promise.resolve(true);
    }
    if (typeof activeCleanPreviewResolver === "function") {
      activeCleanPreviewResolver(false);
    }

    const res = payload.res || {};
    const smiles = Array.isArray(payload.smiles) ? payload.smiles : [];
    const names = Array.isArray(payload.names) ? payload.names : [];
    const removedIndices = Array.isArray(payload.removedIndices) ? payload.removedIndices : [];
    const mode = payload.mode === "rdkit_only" ? "rdkit_only" : "zao";
    const removalTotal = removedIndices.length;
    const dupTotal = Math.max(0, Number(payload.duplicateCount) || 0);
    const totalRemoved = removalTotal + dupTotal;
    const remainCount = Math.max(0, Number(payload.remainCount) || 0);

    // Build bounded removal preview rows (fallback if API mock omitted removal_preview)
    let removalItems = [];
    if (removalTotal > 0) {
      if (Array.isArray(res.removal_preview) && res.removal_preview.length > 0) {
        removalItems = res.removal_preview.slice(0, CLEAN_PREVIEW_MAX_ROWS);
      } else {
        const defaultReason = mode === "rdkit_only" ? "invalid_smiles" : "ineligible";
        removalItems = removedIndices.slice(0, CLEAN_PREVIEW_MAX_ROWS).map((idx) => ({
          index: idx,
          name: (names[idx] != null && String(names[idx]).trim()) || `Mol_${idx + 1}`,
          smiles: smiles[idx] != null ? String(smiles[idx]) : "",
          reason: defaultReason,
        }));
      }
    }

    // Build bounded duplicate preview rows for Train (fallback if API mock omitted duplicate_preview)
    let dupItems = [];
    if (dupTotal > 0) {
      if (Array.isArray(res.duplicate_preview) && res.duplicate_preview.length > 0) {
        dupItems = res.duplicate_preview.slice(0, CLEAN_PREVIEW_MAX_ROWS);
      } else {
        const removedSet = new Set(removedIndices);
        const dedupSet = new Set(Array.isArray(res.dedup_indices) ? res.dedup_indices : []);
        for (let idx = 0; idx < smiles.length && dupItems.length < CLEAN_PREVIEW_MAX_ROWS; idx++) {
          if (removedSet.has(idx) || dedupSet.has(idx)) continue;
          dupItems.push({
            index: idx,
            name: (names[idx] != null && String(names[idx]).trim()) || `Mol_${idx + 1}`,
            smiles: smiles[idx] != null ? String(smiles[idx]) : "",
            parent_smiles: "",
            kept_name: "",
          });
        }
      }
    }

    const titleEl = $("clean-preview-title");
    if (titleEl) {
      const panelTitleKey = `clean.preview_title_${panel}`;
      const panelTitle = t(panelTitleKey);
      titleEl.textContent = panelTitle !== panelTitleKey ? panelTitle : t("clean.preview_title");
    }

    const summaryEl = $("clean-preview-summary");
    if (summaryEl) {
      summaryEl.textContent =
        panel === "train"
          ? t("clean.preview_summary_train", {
              total: totalRemoved,
              invalid: removalTotal,
              dup: dupTotal,
              remain: remainCount,
            })
          : t("clean.preview_summary", {
              removed: totalRemoved,
              remain: remainCount,
            });
    }

    const scopeNoteEl = $("clean-preview-scope-note");
    if (scopeNoteEl) {
      if (mode === "rdkit_only") {
        scopeNoteEl.textContent = t("clean.preview_scope_rdkit");
        scopeNoteEl.classList.remove("hidden");
      } else {
        scopeNoteEl.textContent = "";
        scopeNoteEl.classList.add("hidden");
      }
    }

    // Render reason-code breakdown badges via textContent
    const badgesEl = $("clean-preview-badges");
    if (badgesEl) {
      badgesEl.textContent = "";
      const breakdown = res.failure_breakdown && typeof res.failure_breakdown === "object"
        ? res.failure_breakdown
        : {};
      const reasonEntries = [];
      for (const [reason, rawCnt] of Object.entries(breakdown)) {
        const cnt = Number(rawCnt) || 0;
        if (cnt <= 0) continue;
        if (mode === "rdkit_only" && reason !== "empty_smiles" && reason !== "invalid_smiles") {
          continue;
        }
        reasonEntries.push([reason, cnt]);
      }
      if (reasonEntries.length === 0 && removalTotal > 0) {
        const counts = new Map();
        for (const item of removalItems) {
          const r = item.reason || (mode === "rdkit_only" ? "invalid_smiles" : "ineligible");
          counts.set(r, (counts.get(r) || 0) + 1);
        }
        if (counts.size === 1) {
          const [onlyReason] = counts.keys();
          reasonEntries.push([onlyReason, removalTotal]);
        } else {
          for (const [r, cnt] of counts.entries()) {
            reasonEntries.push([r, cnt]);
          }
        }
      }
      for (const [reason, cnt] of reasonEntries) {
        const badge = document.createElement("span");
        badge.className = "clean-preview-badge is-invalid";
        badge.dataset.reason = reason;
        badge.textContent = `${cleanReasonLabel(reason)}: ${cnt}`;
        badgesEl.appendChild(badge);
      }
      if (dupTotal > 0) {
        const dupBadge = document.createElement("span");
        dupBadge.className = "clean-preview-badge is-dup";
        dupBadge.dataset.reason = "duplicate_salt";
        dupBadge.textContent = `${cleanReasonLabel("duplicate_salt")}: ${dupTotal}`;
        badgesEl.appendChild(dupBadge);
      }
    }

    // Render ineligible / invalid rows table via textContent
    const removalSection = $("clean-preview-removal-section");
    const removalHeading = $("clean-preview-removal-heading");
    const removalTbody = $("clean-preview-removal-tbody");
    const removalTrunc = $("clean-preview-removal-truncated");
    if (removalSection && removalTbody) {
      removalTbody.textContent = "";
      if (removalTotal > 0) {
        if (removalHeading) {
          removalHeading.textContent = t("clean.preview_removal_heading", { count: removalTotal });
        }
        const frag = document.createDocumentFragment();
        for (const item of removalItems) {
          const tr = document.createElement("tr");

          const tdRow = document.createElement("td");
          tdRow.className = "clean-preview-cell-row";
          tdRow.textContent = String((Number(item.index) || 0) + 1);

          const tdName = document.createElement("td");
          tdName.className = "clean-preview-cell-name";
          tdName.textContent = String(item.name || "");

          const tdSmi = document.createElement("td");
          tdSmi.className = "clean-preview-cell-smiles";
          tdSmi.textContent = String(item.smiles || "");

          const tdReason = document.createElement("td");
          tdReason.className = "clean-preview-cell-reason";
          tdReason.textContent = cleanReasonLabel(item.reason);

          tr.appendChild(tdRow);
          tr.appendChild(tdName);
          tr.appendChild(tdSmi);
          tr.appendChild(tdReason);
          frag.appendChild(tr);
        }
        removalTbody.appendChild(frag);
        removalSection.classList.remove("hidden");
        if (removalTrunc) {
          if (removalTotal > removalItems.length) {
            removalTrunc.textContent = t("clean.preview_truncated", {
              shown: removalItems.length,
              total: removalTotal,
            });
            removalTrunc.classList.remove("hidden");
          } else {
            removalTrunc.textContent = "";
            removalTrunc.classList.add("hidden");
          }
        }
      } else {
        removalSection.classList.add("hidden");
        if (removalTrunc) {
          removalTrunc.textContent = "";
          removalTrunc.classList.add("hidden");
        }
      }
    }

    // Render duplicate salt-parent rows table via textContent
    const dupSection = $("clean-preview-duplicate-section");
    const dupHeading = $("clean-preview-duplicate-heading");
    const dupTbody = $("clean-preview-duplicate-tbody");
    const dupTrunc = $("clean-preview-duplicate-truncated");
    if (dupSection && dupTbody) {
      dupTbody.textContent = "";
      if (dupTotal > 0) {
        if (dupHeading) {
          dupHeading.textContent = t("clean.preview_dup_heading", { count: dupTotal });
        }
        const frag = document.createDocumentFragment();
        for (const item of dupItems) {
          const tr = document.createElement("tr");

          const tdRow = document.createElement("td");
          tdRow.className = "clean-preview-cell-row";
          tdRow.textContent = String((Number(item.index) || 0) + 1);

          const tdName = document.createElement("td");
          tdName.className = "clean-preview-cell-name";
          tdName.textContent = String(item.name || "");

          const tdSmi = document.createElement("td");
          tdSmi.className = "clean-preview-cell-smiles";
          tdSmi.textContent = String(item.smiles || "");

          const tdParent = document.createElement("td");
          tdParent.className = "clean-preview-cell-parent";
          if (item.parent_smiles) {
            const parentSpan = document.createElement("span");
            parentSpan.className = "clean-preview-parent-smiles";
            parentSpan.textContent = String(item.parent_smiles);
            tdParent.appendChild(parentSpan);
          }
          if (item.kept_name) {
            const keptSpan = document.createElement("span");
            keptSpan.className = "clean-preview-kept-ref";
            keptSpan.textContent = t("clean.preview_kept_ref", { kept: String(item.kept_name) });
            tdParent.appendChild(keptSpan);
          }

          tr.appendChild(tdRow);
          tr.appendChild(tdName);
          tr.appendChild(tdSmi);
          tr.appendChild(tdParent);
          frag.appendChild(tr);
        }
        dupTbody.appendChild(frag);
        dupSection.classList.remove("hidden");
        if (dupTrunc) {
          if (dupTotal > dupItems.length) {
            dupTrunc.textContent = t("clean.preview_truncated", {
              shown: dupItems.length,
              total: dupTotal,
            });
            dupTrunc.classList.remove("hidden");
          } else {
            dupTrunc.textContent = "";
            dupTrunc.classList.add("hidden");
          }
        }
      } else {
        dupSection.classList.add("hidden");
        if (dupTrunc) {
          dupTrunc.textContent = "";
          dupTrunc.classList.add("hidden");
        }
      }
    }

    const confirmBtn = $("clean-preview-confirm");
    const cancelBtn = $("clean-preview-cancel");
    const closeBtn = $("clean-preview-close");
    if (confirmBtn) {
      confirmBtn.textContent = t("clean.preview_confirm_count", { count: totalRemoved });
    }

    const bodyEl = $("clean-preview-body");
    if (bodyEl) bodyEl.scrollTop = 0;

    return new Promise((resolve) => {
      let settled = false;

      const finish = (confirmed) => {
        if (settled) return;
        settled = true;
        if (activeCleanPreviewResolver === finish) {
          activeCleanPreviewResolver = null;
        }
        confirmBtn?.removeEventListener("click", onConfirm);
        cancelBtn?.removeEventListener("click", onCancel);
        closeBtn?.removeEventListener("click", onCancel);
        dialog.removeEventListener("cancel", onDialogCancel);
        dialog.removeEventListener("click", onBackdropClick);
        if (dialog.open) {
          dialog.close(confirmed ? "confirm" : "cancel");
        }
        if (!confirmed) {
          if (pendingCleanFocusIntents[panel] === payload.focusIntent) {
            pendingCleanFocusIntents[panel] = null;
          }
          if (payload.focusIntent) {
            ZaoFocus.restoreFocusFromIntent(payload.focusIntent, {
              preferredEl: payload.triggerEl,
              container: payload.container,
              fallbackEl: payload.fallbackEl || payload.triggerEl,
              force: true,
            });
          } else if (payload.triggerEl) {
            ZaoFocus.focusProgrammatic(payload.triggerEl);
          }
        }
        resolve(Boolean(confirmed));
      };

      const onConfirm = () => finish(true);
      const onCancel = () => finish(false);
      const onDialogCancel = (e) => {
        e.preventDefault();
        finish(false);
      };
      const onBackdropClick = (e) => {
        if (e.target === dialog) {
          finish(false);
        }
      };

      activeCleanPreviewResolver = finish;
      confirmBtn?.addEventListener("click", onConfirm);
      cancelBtn?.addEventListener("click", onCancel);
      closeBtn?.addEventListener("click", onCancel);
      dialog.addEventListener("cancel", onDialogCancel);
      dialog.addEventListener("click", onBackdropClick);

      dialog.showModal();
      if (confirmBtn) {
        ZaoFocus.focusProgrammatic(confirmBtn);
      }
    });
  }

  function activateTab(tabBtnId, options = {}) {
    const btn = $(tabBtnId);
    if (!btn) return;
    const explicitFocusTarget = options.focusTarget;
    const { persist = true, skipLazyLoad = false } = options;
    const prevPanel = document.querySelector(".tab-panel.active");
    const panelId = btn.getAttribute("aria-controls");
    const panel = $(panelId);
    const focusWasInPrevPanel = guardPanelHide(prevPanel, panel);
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
      b.setAttribute("tabindex", "-1");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    btn.setAttribute("tabindex", "0");
    if (panel) {
      panel.classList.add("active");
    }
    if (dirtyTabs.lang.has(panelId)) {
      dirtyTabs.lang.delete(panelId);
      dirtyTabs.theme.delete(panelId);
      muteDuring(() => rerenderPanelForLang(panelId));
    } else if (dirtyTabs.theme.has(panelId)) {
      dirtyTabs.theme.delete(panelId);
      if (panelId === "panel-encode" && state.lastEncodeResult) {
        renderCosineHeatmap(state.lastEncodeResult.cosine);
        if ((state.lastEncodeResult.pca?.points?.length || 0) > CANVAS_MARK_THRESHOLD) {
          renderPcaPlot(state.lastEncodeResult.pca);
        }
      } else if (panelId === "panel-train" && state.lastTrainResult) {
        if ((state.lastTrainResult.parity?.length || 0) > CANVAS_MARK_THRESHOLD) {
          renderParityPlot(state.lastTrainResult.parity);
        }
      } else if (panelId === "panel-cluster" && state.lastClusterResult) {
        if ((state.lastClusterResult.pca?.points?.length || 0) > CANVAS_MARK_THRESHOLD) {
          renderClusterScatter(state.lastClusterResult, { preserveLegend: true });
        }
      }
    }

    if (snapshotHydrationReady && dirtyTabs.snapshot.has(panelId)) {
      void hydratePanelSnapshots(panelId);
    }
    if (dirtyTabs.preflight.has(panelId)) {
      flushPanelPreflight(panelId);
    }

    state.activeTab = tabBtnId;
    clearTabUnread(tabBtnId);

    if (panelId === "panel-system") {
      if (state.lastSystem && state.lastSystemOk) {
        renderSystemTab(state.lastSystem);
      }
      if (persist !== false) {
        refreshSystem(false);
      }
    } else if (panelId === "panel-history" && state.lastQueue) {
      renderQueue(state.lastQueue);
    }
    if (!skipLazyLoad) {
      runTabLazyLoaders(tabBtnId);
    }
    if (persist !== false) {
      saveWorkbenchState();
    }
    if (explicitFocusTarget === "tab") {
      btn.focus();
    } else if (explicitFocusTarget === "panel" && panel) {
      focusProgrammatic(panel);
    } else if (explicitFocusTarget === undefined && focusWasInPrevPanel && panel) {
      focusProgrammatic(panel);
    }

    window.dispatchEvent(new CustomEvent("zao-tab-change", { detail: { panelId, tabBtnId } }));
  }

  window.ZaoNav = { activateTab };

  const navList = document.querySelector(".nav-list");
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.id));
  });

  if (navList) {
    const narrow = matchMedia("(max-width: 900px)");
    const alignTabs = () => {
      navList.setAttribute("aria-orientation", narrow.matches ? "horizontal" : "vertical");
      const active = navList.querySelector(".active");
      if (!narrow.matches || !active) return;
      const { left, right } = active.getBoundingClientRect();
      const viewport = navList.getBoundingClientRect();
      if (left < viewport.left || right > viewport.right) navList.scrollLeft += left - viewport.left - 8;
    };
    alignTabs();
    narrow.addEventListener("change", alignTabs);
    window.addEventListener("zao-tab-change", alignTabs);
    navList.addEventListener("keydown", (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const currentTab = event.target.closest(".nav-item");
      if (!currentTab || !navList.contains(currentTab)) return;
      const tabs = Array.from(navList.querySelectorAll('.nav-item[role="tab"]'));
      const currentIndex = tabs.indexOf(currentTab);
      if (currentIndex === -1) return;

      let nextIndex = -1;
      if (event.key === "ArrowDown" || (narrow.matches && event.key === "ArrowRight")) {
        nextIndex = (currentIndex + 1) % tabs.length;
      } else if (event.key === "ArrowUp" || (narrow.matches && event.key === "ArrowLeft")) {
        nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
      } else if (event.key === "Home") {
        nextIndex = 0;
      } else if (event.key === "End") {
        nextIndex = tabs.length - 1;
      } else {
        return;
      }

      event.preventDefault();
      activateTab(tabs[nextIndex].id, { focusTarget: "tab" });
    });
  }

  function setEngine(eng, opts = {}) {
    state.engine = eng;
    $("eng-btn-windows").classList.toggle("active", eng === "windows");
    $("eng-btn-wsl2").classList.toggle("active", eng === "wsl2");
    syncToggleGroupPressed(document.querySelector(".engine-switch"), ".engine-btn", (btn) => btn.dataset.engine === eng);
    if (!opts.fromSystem && !state.dirtyFields.encode.has("enc-chunk")) {
      $("enc-chunk").value = eng === "wsl2" ? "200" : "500";
    }
    renderEncodeRecommendations();
    if (opts.persist !== false) {
      saveWorkbenchState();
    }
  }

  function engineLabel(engine) {
    return engine === "windows" ? t("engine.local") : engine;
  }

  $("eng-btn-windows").addEventListener("click", () => setEngine("windows"));
  $("eng-btn-wsl2").addEventListener("click", () => setEngine("wsl2"));

  // ---------------------------------------------------------------------------
  // System Telemetry & Files
  // ---------------------------------------------------------------------------

  function renderSystemTelemetry(data) {
    const version = $("zao-version-pill");
    version.textContent = data.workbench_version ? `v${data.workbench_version}` : "";
    version.hidden = !data.workbench_version;

    if (data.gpu?.apple_mps === true) {
      setDynamicText($("pill-vram"), t("gpu.mps"));
    } else if (data.gpu?.available) {
      const usedGb = (data.gpu.vram_used_mib / 1024).toFixed(1);
      const totalGb = (data.gpu.vram_total_mib / 1024).toFixed(1);
      setDynamicText($("pill-vram"), `${data.gpu.name} · ${usedGb} / ${totalGb} GB (${data.gpu.temp_c}°C)`);
    } else {
      setDynamicText($("pill-vram"), t("gpu.none"));
    }

    if (data.ram) {
      setDynamicText($("pill-ram"), t("ram.pill", { avail: data.ram.avail_gb, total: data.ram.total_gb }));
    }
  }

  // ---------------------------------------------------------------------------
  // Smart Recommendations & Dirty-Field Tracking
  // ---------------------------------------------------------------------------

  function bindDirtyTracking(panel, ids) {
    ids.forEach((id) => {
      const el = $(id);
      if (!el) return;
      const mark = () => state.dirtyFields[panel].add(id);
      el.addEventListener("input", mark);
      el.addEventListener("change", mark);
    });
  }

  bindDirtyTracking("encode", ["enc-batch", "enc-chunk", "enc-jobs"]);
  bindDirtyTracking("train", ["tr-model-name", "tr-task-type", "tr-scoring", "tr-cv", "tr-jobs", "tr-batch"]);
  bindDirtyTracking("scaffold", ["scaf-param"]);

  function sanitizeModelStem(raw, fallback = "zao_model") {
    const cleaned = String(raw || "")
      .trim()
      .replace(/[^A-Za-z0-9_.\-\u4e00-\u9fff]+/g, "_")
      .replace(/^[_.]+|[_.]+$/g, "");
    return cleaned || fallback;
  }

  function resolveUniqueModelStem(rawStem, modelsByName = state.modelsByName, fallback = "zao_model") {
    const stem = sanitizeModelStem(rawStem, fallback);
    const map = modelsByName || {};
    if (!Object.prototype.hasOwnProperty.call(map, stem)) return stem;
    const match = /^(.*)_v(\d+)$/.exec(stem);
    const base = match && match[1] ? match[1] : stem;
    let ver = match && match[1] ? Math.max(2, Number(match[2]) + 1) : 2;
    while (Object.prototype.hasOwnProperty.call(map, `${base}_v${ver}`)) {
      ver += 1;
    }
    return `${base}_v${ver}`;
  }

  function deriveContextualModelName({ fileName = "", sourceLabel = "", targetCol = "", taskType = "" } = {}) {
    let rawSource = String(fileName || sourceLabel || "").trim();
    rawSource = rawSource
      .replace(/\.(csv|tsv|txt|sdf|smi|smiles|xlsx?)$/i, "")
      .replace(/\s*[·•|]\s*(train|训练|holdout|留出集|split|划分)\b.*$/i, "")
      .trim();
    const sourceStem = sanitizeModelStem(rawSource, "");
    const rawTarget = String(targetCol || "").trim();
    const targetStem =
      rawTarget && !/^(target|y|label)$/i.test(rawTarget)
        ? sanitizeModelStem(rawTarget, "")
        : "";
    let combined = "";
    if (sourceStem && targetStem) {
      const srcLower = sourceStem.toLowerCase();
      const tgtLower = targetStem.toLowerCase();
      combined = srcLower.includes(tgtLower) ? sourceStem : `${sourceStem}_${targetStem}`;
    } else {
      combined = sourceStem || targetStem || `zao_${taskType || "model"}`;
    }
    if (combined.length > 64) {
      combined = combined.slice(0, 64).replace(/[_.]+$/g, "");
    }
    return resolveUniqueModelStem(combined, state.modelsByName, `zao_${taskType || "model"}`);
  }

  function formatModelCollisionMeta(model) {
    if (!model || typeof model !== "object") return "";
    const parts = [];
    if (model.n_samples !== undefined && model.n_samples !== null && Number(model.n_samples) > 0) {
      parts.push(t("train.conflict_meta_samples", { n: Number(model.n_samples) }));
    }
    const ts = model.created_at || model.mtime || "";
    if (ts) parts.push(String(ts));
    if (!parts.length) return "";
    return currentLang() === "zh" ? `（${parts.join(" · ")}）` : ` (${parts.join(" · ")})`;
  }

  function getTrainModelNameCollision() {
    const input = $("tr-model-name");
    if (!input) return null;
    const taskType = $("tr-task-type")?.value || "regression";
    const stem = sanitizeModelStem(input.value || "zao_model", `zao_${taskType}`);
    const existing = state.modelsByName?.[stem];
    if (!existing) return null;
    const suggestedName = resolveUniqueModelStem(stem, state.modelsByName, `zao_${taskType}`);
    return {
      stem,
      existing,
      suggestedName,
      metaText: formatModelCollisionMeta(existing),
    };
  }

  function hideTrainOverwriteGuard({ restoreFocus = false } = {}) {
    const guard = $("train-overwrite-guard");
    if (!guard) return;
    const wasOpen = !guard.classList.contains("hidden");
    ZaoFocus.setElementHidden(guard, true, {
      fallbacks: [$("tr-model-name"), $("btn-run-train"), $("panel-train")],
    });
    if (restoreFocus && wasOpen) {
      $("tr-model-name")?.focus();
    }
  }

  function showTrainOverwriteGuard(collision, { focus = true } = {}) {
    const guard = $("train-overwrite-guard");
    const textEl = $("train-overwrite-guard-text");
    const versionBtn = $("btn-train-guard-version");
    const overwriteBtn = $("btn-train-guard-overwrite");
    if (!guard || !textEl || !versionBtn || !overwriteBtn || !collision) return;
    textEl.textContent = t("train.conflict_guard_text", {
      name: collision.stem,
      meta: collision.metaText,
    });
    versionBtn.textContent = t("train.conflict_guard_version_btn", { next: collision.suggestedName });
    versionBtn.dataset.suggestedName = collision.suggestedName;
    overwriteBtn.textContent = t("train.conflict_guard_overwrite_btn", { name: collision.stem });
    overwriteBtn.dataset.overwriteName = collision.stem;
    ZaoFocus.setElementHidden(guard, false);
    if (focus) {
      focusProgrammatic(versionBtn);
    }
  }

  function renderTrainModelNameCollisionHint() {
    const hint = $("tr-model-name-hint");
    const textEl = $("tr-model-name-hint-text");
    const applyBtn = $("btn-apply-tr-model-version");
    const collision = getTrainModelNameCollision();
    if (hint && textEl && applyBtn) {
      if (collision) {
        textEl.textContent = t("train.conflict_hint", {
          name: collision.stem,
          meta: collision.metaText,
        });
        applyBtn.textContent = t("train.conflict_use_next_btn", { next: collision.suggestedName });
        applyBtn.dataset.suggestedName = collision.suggestedName;
        ZaoFocus.setElementHidden(hint, false);
      } else {
        textEl.textContent = "";
        applyBtn.textContent = "";
        delete applyBtn.dataset.suggestedName;
        ZaoFocus.setElementHidden(hint, true, {
          fallbacks: [$("tr-model-name"), $("panel-train")],
        });
      }
    }
    const guard = $("train-overwrite-guard");
    if (guard && !guard.classList.contains("hidden")) {
      if (collision) {
        showTrainOverwriteGuard(collision, { focus: false });
      } else {
        hideTrainOverwriteGuard();
      }
    }
    return collision;
  }

  function applySuggestedTrainModelName(suggestedName, { focusInput = false, notify = true } = {}) {
    const input = $("tr-model-name");
    if (!input || !suggestedName) return;
    input.value = suggestedName;
    hideTrainOverwriteGuard();
    renderTrainModelNameCollisionHint();
    renderTrainRecommendations();
    saveWorkbenchState();
    if (notify) {
      showToast(t("train.conflict_applied_toast", { name: suggestedName }));
    }
    if (focusInput) {
      input.focus();
    }
  }

  function maybeApplyContextualModelName(context, { force = false } = {}) {
    const input = $("tr-model-name");
    if (!input) return false;
    if (!force && state.dirtyFields.train.has("tr-model-name")) {
      renderTrainModelNameCollisionHint();
      renderTrainRecommendations();
      return false;
    }
    input.value = deriveContextualModelName(context);
    hideTrainOverwriteGuard();
    renderTrainModelNameCollisionHint();
    renderTrainRecommendations();
    return true;
  }
  bindDirtyTracking("search", ["search-topk", "search-min-score"]);
  bindDirtyTracking("egmof", ["egmof-steps", "egmof-cap-mode"]);
  bindDirtyTracking("cluster", ["cluster-k", "cluster-pick", "cluster-max"]);

  function formatTierLabel(hw) {
    if (!hw) return "";
    const gpuName = hw.gpu_name || `${hw.vram_gb || ""} GB GPU`.trim();
    if (hw.tier === "gpu_high") return t("rec.tier_gpu_high", { gpu: gpuName });
    if (hw.tier === "gpu_8gb") return t("rec.tier_gpu_8gb", { gpu: gpuName });
    if (hw.tier === "apple_mps") return t("rec.tier_apple_mps");
    return t("rec.tier_cpu_only");
  }

  function formatBalanceRatio(ratio) {
    if (ratio === null || ratio === undefined || ratio <= 0) return "";
    const inv = Math.max(1, Math.round(1 / ratio));
    return `1:${inv}`;
  }

  function computeClusterRecommendation(nMolecules) {
    const n = Math.max(0, Number(nMolecules) || 0);
    if (n <= 0) return null;
    const maxMolecules = Math.min(Math.max(10, n), 4000);
    const eff = Math.min(n, maxMolecules);
    let k = 2;
    if (eff > 4) {
      const rawK = Math.round(Math.sqrt(eff / 2));
      const maxK = Math.min(20, Math.max(2, Math.floor(eff / 3)));
      k = Math.max(2, Math.min(maxK, rawK));
    }
    const rawPick = Math.round(eff * 0.1);
    const pickCount = Math.max(1, Math.min(50, eff, Math.max(k, rawPick)));
    return { k, pick_count: pickCount, max_molecules: maxMolecules };
  }

  function computeScaffoldRecommendation(genericScaffolds, murckoScaffolds, scaffoldType, splitMode) {
    const genN = Math.max(0, Number(genericScaffolds) || 0);
    const murN = Math.max(0, Number(murckoScaffolds) || 0);
    const scafType = scaffoldType === "murcko" ? "murcko" : "generic";
    const mode = splitMode === "shuffle" || splitMode === "train_test" ? "shuffle" : "kfold";
    const uniqueN = scafType === "murcko" ? murN : genN;
    const feasible = uniqueN >= 2;
    if (!feasible) {
      return {
        scaffold_type: scafType,
        split_mode: mode,
        unique_scaffolds: uniqueN,
        generic_scaffolds: genN,
        murcko_scaffolds: murN,
        feasible: false,
        recommended_n_splits: 0,
        max_n_splits: 0,
        recommended_test_size: null,
        max_test_size: null,
      };
    }
    const maxNSplits = Math.min(20, uniqueN);
    const recNSplits = Math.min(5, uniqueN);
    const maxRatio = Math.min(0.8, (uniqueN - 1) / uniqueN);
    const maxTestSize = Math.max(0.1, Math.floor(maxRatio * 20) / 20);
    let recTestSize = 0.2;
    if (uniqueN === 4) recTestSize = 0.25;
    else if (uniqueN === 3) recTestSize = 0.35;
    else if (uniqueN === 2) recTestSize = 0.5;
    recTestSize = Math.round(Math.min(recTestSize, maxTestSize) * 100) / 100;
    return {
      scaffold_type: scafType,
      split_mode: mode,
      unique_scaffolds: uniqueN,
      generic_scaffolds: genN,
      murcko_scaffolds: murN,
      feasible: true,
      recommended_n_splits: recNSplits,
      max_n_splits: maxNSplits,
      recommended_test_size: recTestSize,
      max_test_size: Math.round(maxTestSize * 100) / 100,
    };
  }

  function computeSearchRecommendation(nMolecules) {
    const n = Math.max(0, Number(nMolecules) || 0);
    if (n <= 0) return null;
    let topK = 12;
    let minScore = -0.05;
    if (n <= 20) {
      topK = Math.max(1, Math.min(10, n));
      minScore = -0.05;
    } else if (n < 50) {
      topK = 12;
      minScore = -0.05;
    } else if (n < 500) {
      topK = 12;
      minScore = 0.5;
    } else if (n < 2000) {
      topK = 20;
      minScore = 0.65;
    } else {
      topK = 30;
      minScore = 0.75;
    }
    return { top_k: Math.min(200, Math.max(1, topK)), min_score: minScore };
  }

  function computeEgmofSamplerRecommendation(sampler) {
    const norm = String(sampler || "ddim").trim().toLowerCase();
    if (norm === "ddpm") {
      return { sampler: "ddpm", recommended_steps: 1000 };
    }
    return { sampler: "ddim", recommended_steps: 50 };
  }

  function computeEgmofCappingRecommendation(linkers, currentMode) {
    const list = Array.isArray(linkers) ? linkers : [];
    const mode = String(currentMode || "auto").trim().toLowerCase();
    let lowCount = 0;
    let unknownCount = 0;
    list.forEach((item) => {
      const conf = String(item?.cap_confidence || "").trim().toLowerCase();
      if (conf === "low") lowCount += 1;
      else if (conf === "unknown") unknownCount += 1;
    });
    const flagged = lowCount + unknownCount;
    if (flagged === 0) {
      return {
        needs_review: false,
        total_linkers: list.length,
        low_confidence_count: 0,
        unknown_confidence_count: 0,
        current_mode: mode,
        recommended_mode: null,
      };
    }
    const recommendedMode = mode === "h" ? "ch3" : "h";
    return {
      needs_review: true,
      total_linkers: list.length,
      low_confidence_count: lowCount,
      unknown_confidence_count: unknownCount,
      current_mode: mode,
      recommended_mode: recommendedMode,
    };
  }

  function renderHwAutoAppliedBadge() {
    const el = $("train-hw-auto-badge");
    const hw = state.hardwareProfile;
    if (!el || !hw || !state.hwDefaultsAutoApplied) {
      if (el) el.classList.add("hidden");
      return;
    }
    const txt = t("rec.hw_auto_applied", {
      batch: hw.batch_size,
      chunk: hw.chunk_size,
      jobs: hw.n_jobs,
    });
    el.innerHTML = `<span class="hw-auto-badge-dot" aria-hidden="true"></span><span>${escapeHtml(txt)}</span>`;
    el.classList.remove("hidden");
  }

  function autoApplyHardwareDefaultsIfFresh(hw) {
    if (!hw || state.hwDefaultsAutoApplied || state.hasSavedSession) return;
    const panelUpdates = {
      encode: {
        "enc-batch": hw.batch_size,
        "enc-chunk": hw.chunk_size,
        "enc-jobs": hw.n_jobs,
      },
      train: {
        "tr-batch": hw.batch_size,
        "tr-jobs": hw.n_jobs,
      },
    };
    let appliedAny = false;
    Object.entries(panelUpdates).forEach(([panel, fields]) => {
      const dirtySet = state.dirtyFields[panel];
      Object.entries(fields).forEach(([id, val]) => {
        if (val === undefined || val === null || dirtySet.has(id)) return;
        const el = $(id);
        if (el) {
          el.value = String(val);
          appliedAny = true;
        }
      });
    });
    state.hwDefaultsAutoApplied = appliedAny;
    renderHwAutoAppliedBadge();
  }

  function setRecBullets(listId, items) {
    const ul = $(listId);
    if (!ul) return;
    ul.innerHTML = items
      .map((item) => {
        const cls = item.warn
          ? "rec-bullet rec-bullet-warn"
          : item.ok
            ? "rec-bullet rec-bullet-ok"
            : "rec-bullet";
        return `<li class="${cls}">${escapeHtml(item.text)}</li>`;
      })
      .join("");
  }

  function flashAppliedButton(btnId) {
    const btn = $(btnId);
    if (!btn) return;
    btn.textContent = t("rec.applied");
    clearTimeout(btn._appliedTimer);
    btn._appliedTimer = setTimeout(() => {
      btn.textContent = t("rec.apply");
    }, 1800);
  }

  function applyPanelRecommendations(panel, updates, applyBtnId) {
    const entries = Object.entries(updates).filter(([, val]) => val !== undefined && val !== null);
    if (!entries.length) return;
    const dirtySet = state.dirtyFields[panel];
    const cleanEntries = entries.filter(([id]) => !dirtySet.has(id));
    const toApply = cleanEntries.length > 0 ? cleanEntries : entries;
    const keptCount = cleanEntries.length > 0 ? entries.length - cleanEntries.length : 0;

    toApply.forEach(([id, val]) => {
      const el = $(id);
      if (el) el.value = String(val);
      if (cleanEntries.length === 0) dirtySet.delete(id);
    });

    flashAppliedButton(applyBtnId);
    saveWorkbenchState();
    if (keptCount > 0) {
      showToast(t("rec.toast_applied_kept", { kept: keptCount }));
    } else {
      showToast(t("rec.toast_applied"));
    }
  }

  function renderEncodeRecommendations() {
    const card = $("encode-rec-card");
    const hw = state.hardwareProfile;
    if (!card || !hw || state.dismissedRecs.encode) {
      if (card) card.classList.add("hidden");
      return;
    }
    const ctx = hw.gpu_name || formatTierLabel(hw);
    $("encode-rec-title").textContent = t("rec.title_ctx", { ctx });
    const bullets = [
      {
        text: t("rec.hw_encode", {
          tier: formatTierLabel(hw),
          batch: hw.batch_size,
          chunk: hw.chunk_size,
          jobs: hw.n_jobs,
        }),
      },
    ];
    if (hw.engine === "wsl2" && state.engine !== "wsl2") {
      bullets.push({ text: t("rec.hw_wsl_tip") });
    }
    setRecBullets("encode-rec-bullets", bullets);
    card.classList.remove("hidden");
  }

  function renderTrainRecommendations() {
    const card = $("train-rec-card");
    const hw = state.hardwareProfile;
    const tp = state.trainTargetProfile;
    const pf = state.trainPreflight;
    const useZao = $("tr-use-zao")?.checked ?? true;
    const libRec =
      useZao &&
      !$("tr-library-select")?.value &&
      state.trainLibrarySuggestion &&
      state.trainLibrarySuggestion.matched > 0
        ? state.trainLibrarySuggestion
        : null;
    const collision = getTrainModelNameCollision();
    if (
      !card ||
      state.dismissedRecs.train ||
      (!hw && !tp && !pf && !libRec && !collision && !state.trainPreflightLoading && !state.trainPreflightError)
    ) {
      if (card) {
        ZaoFocus.setElementHidden(card, true, {
          fallbacks: [$("panel-train"), $("main-content")],
        });
      }
      return;
    }

    const ctxParts = [];
    if (hw) ctxParts.push(hw.gpu_name || formatTierLabel(hw));
    if (state.trainCsvFileName) ctxParts.push(state.trainCsvFileName);
    $("train-rec-title").textContent = ctxParts.length
      ? t("rec.title_ctx", { ctx: ctxParts.join(" & ") })
      : t("rec.title");

    const bullets = [];
    if (tp && tp.non_empty_count > 0) {
      if (tp.inferred_task === "classification") {
        if (tp.is_binary && tp.imbalanced) {
          bullets.push({
            text: t("rec.task_binary_imb", { ratio: formatBalanceRatio(tp.class_balance_ratio) }),
            warn: true,
          });
        } else if (tp.is_binary) {
          bullets.push({ text: t("rec.task_binary_bal", { n: tp.non_empty_count }) });
        } else {
          bullets.push({ text: t("rec.task_multiclass", { k: tp.unique_count }) });
        }
      } else {
        bullets.push({ text: t("rec.task_regression", { u: tp.unique_count }) });
      }
    }

    if (state.trainPreflightLoading) {
      bullets.push({ text: t("rec.preflight_loading") });
    } else if (state.trainPreflightError) {
      bullets.push({
        text: t("rec.preflight_error", { msg: state.trainPreflightError }),
        warn: true,
      });
    } else if (pf) {
      if (pf.salt_collision_groups > 0) {
        if (pf.target_conflicts > 0) {
          bullets.push({
            text: t("rec.preflight_salt_conflict", {
              groups: pf.salt_collision_groups,
              conflicts: pf.target_conflicts,
            }),
            warn: true,
          });
        } else {
          bullets.push({
            text: t("rec.preflight_salt_only", {
              groups: pf.salt_collision_groups,
              rows: pf.salt_collision_rows,
            }),
            warn: true,
          });
        }
      }
      if (!pf.cv_feasible) {
        bullets.push({
          text: t("rec.preflight_cv_low", { scaf: pf.generic_scaffolds }),
          warn: true,
        });
      } else if (pf.dominant_scaffold_warning) {
        bullets.push({
          text: t("rec.preflight_scaffold_dom", {
            pct: pf.max_scaffold_pct,
            scaf: pf.generic_scaffolds,
            cv: pf.recommended_cv,
          }),
          warn: true,
        });
      } else if (pf.generic_scaffolds > 0) {
        bullets.push({
          text: t("rec.preflight_scaffold_ok", {
            scaf: pf.generic_scaffolds,
            pct: pf.max_scaffold_pct,
            cv: pf.recommended_cv,
          }),
        });
      }
      if (pf.pass_rate < 100) {
        bullets.push({
          text: t("rec.preflight_domain_drop", {
            rate: pf.pass_rate,
            ok: pf.eligible_count,
            total: pf.evaluated_rows,
          }),
          warn: pf.pass_rate < 80,
        });
      }
      if (pf.sampled) {
        bullets.push({
          text: t("rec.preflight_sampled", {
            eval: pf.evaluated_rows,
            total: pf.total_rows,
          }),
        });
      }
    }

    if (collision) {
      bullets.push({
        text: t("train.conflict_rec_bullet", {
          name: collision.stem,
          meta: collision.metaText,
          next: collision.suggestedName,
        }),
        warn: true,
      });
    }

    if (hw) {
      bullets.push({
        text: t("rec.hw_train", {
          tier: formatTierLabel(hw),
          batch: hw.batch_size,
          jobs: hw.n_jobs,
        }),
      });
    }

    if (!bullets.length && !libRec && !collision && !hasCleanUndo("train")) {
      ZaoFocus.setElementHidden(card, true, {
        fallbacks: [$("panel-train"), $("main-content")],
      });
      return;
    }
    setRecBullets("train-rec-bullets", bullets);

    const cleanBar = $("train-clean-bar");
    const cleanSummary = $("train-clean-summary");
    const cleanBtn = $("btn-clean-train-dataset");
    const needsClean = Boolean(
      pf &&
      !state.trainPreflightLoading &&
      !state.trainPreflightError &&
      state.trainDataset &&
      state.trainDataset.smiles.length > 0 &&
      (pf.pass_rate < 100 || pf.salt_collision_groups > 0)
    );
    if (cleanBar && cleanSummary && cleanBtn) {
      if (needsClean) {
        const invalidCnt = Math.max(0, (pf.evaluated_rows || 0) - (pf.eligible_count || 0));
        const dupCnt = Math.max(0, (pf.eligible_count || 0) - (pf.unique_parents || 0));
        const remainCnt = pf.unique_parents || 0;
        if (pf.sampled) {
          cleanSummary.textContent = t("rec.clean_summary_sampled");
        } else if (invalidCnt > 0 && dupCnt > 0) {
          cleanSummary.textContent = t("rec.clean_summary_both", {
            invalid: invalidCnt,
            dup: dupCnt,
            remain: remainCnt,
          });
        } else if (invalidCnt > 0) {
          cleanSummary.textContent = t("rec.clean_summary_invalid", {
            invalid: invalidCnt,
            remain: remainCnt,
          });
        } else {
          cleanSummary.textContent = t("rec.clean_summary_dup", {
            dup: dupCnt,
            remain: remainCnt,
          });
        }
        cleanBtn.disabled = false;
        cleanBar.classList.remove("hidden");
        renderCleanUndoBar("train");
      } else {
        let hideIntent = pendingCleanFocusIntents.train;
        if (!hideIntent || hideIntent.consumed) {
          const syncIntent = ZaoFocus.captureFocusIntent(cleanBtn, card);
          if (syncIntent.hadFocus) hideIntent = syncIntent;
        }
        cleanBtn.disabled = true;
        cleanBar.classList.add("hidden");
        renderCleanUndoBar("train");
        if (hideIntent && !hideIntent.consumed) {
          pendingCleanFocusIntents.train = null;
          card.classList.remove("hidden");
          ZaoFocus.restoreFocusFromIntent(hideIntent, {
            preferredEl: getCleanUndoButton("train"),
            container: card,
            fallbackEl: card || $("panel-train"),
          });
        }
      }
    } else {
      renderCleanUndoBar("train");
    }
    const libBar = $("train-lib-rec-bar");
    const libSummary = $("train-lib-rec-summary");
    if (libBar && libSummary) {
      if (libRec) {
        libSummary.textContent = formatLibrarySuggestionText(libRec);
        ZaoFocus.setElementHidden(libBar, false);
      } else {
        libSummary.textContent = "";
        ZaoFocus.setElementHidden(libBar, true, {
          container: card,
        });
      }
    }
    const conflictBar = $("train-name-conflict-bar");
    const conflictSummary = $("train-name-conflict-summary");
    const conflictBtn = $("btn-apply-train-name-version");
    if (conflictBar && conflictSummary && conflictBtn) {
      if (collision) {
        conflictSummary.textContent = t("train.conflict_rec_summary", {
          name: collision.stem,
          meta: collision.metaText,
          next: collision.suggestedName,
        });
        conflictBtn.textContent = t("train.conflict_use_next_btn", { next: collision.suggestedName });
        conflictBtn.dataset.suggestedName = collision.suggestedName;
        ZaoFocus.setElementHidden(conflictBar, false);
      } else {
        conflictSummary.textContent = "";
        delete conflictBtn.dataset.suggestedName;
        ZaoFocus.setElementHidden(conflictBar, true, {
          container: card,
        });
      }
    }
    card.classList.remove("hidden");
  }

  function renderClusterRecommendations() {
    const card = $("cluster-rec-card");
    const rec = state.clusterRec;
    if (!card || !rec || state.dismissedRecs.cluster) {
      if (card) card.classList.add("hidden");
      return;
    }
    $("cluster-rec-title").textContent = t("rec.title_ctx", { ctx: rec.stem });
    setRecBullets("cluster-rec-bullets", [
      {
        text: t("rec.cluster_bullet", {
          stem: rec.stem,
          n: rec.n_molecules,
          k: rec.k,
          pick: rec.pick_count,
          max: rec.max_molecules,
        }),
      },
    ]);
    card.classList.remove("hidden");
  }

  $("btn-apply-encode-rec").addEventListener("click", () => {
    const hw = state.hardwareProfile;
    if (!hw) return;
    applyPanelRecommendations(
      "encode",
      {
        "enc-batch": hw.batch_size,
        "enc-chunk": hw.chunk_size,
        "enc-jobs": hw.n_jobs,
      },
      "btn-apply-encode-rec"
    );
  });

  function dismissRecommendationCard(key, cardId, panelId) {
    state.dismissedRecs[key] = true;
    const card = $(cardId);
    const panel = $(panelId);
    if (!card) return;
    const focusablesBefore = panel ? ZaoFocus.getVisibleFocusables(panel) : [];
    const cardIdx = focusablesBefore.findIndex((el) => card.contains(el));
    card.classList.add("hidden");
    if (panel) {
      ZaoFocus.restoreFocusAfterRemoval(panel, cardIdx >= 0 ? cardIdx : 0, panel);
    }
  }

  $("btn-dismiss-encode-rec").addEventListener("click", () => {
    dismissRecommendationCard("encode", "encode-rec-card", "panel-encode");
  });

  $("btn-apply-train-rec").addEventListener("click", () => {
    const updates = {};
    const tp = state.trainTargetProfile;
    const pf = state.trainPreflight;
    const hw = state.hardwareProfile;
    if (tp && tp.non_empty_count > 0) {
      updates["tr-task-type"] = tp.inferred_task;
      updates["tr-scoring"] = tp.recommended_scoring || "auto";
    }
    if (pf && pf.cv_feasible && pf.recommended_cv >= 2) {
      updates["tr-cv"] = pf.recommended_cv;
    }
    if (hw) {
      updates["tr-batch"] = hw.batch_size;
      updates["tr-jobs"] = hw.n_jobs;
    }
    applyPanelRecommendations("train", updates, "btn-apply-train-rec");
    syncTrainScoringOptions({ notify: false, persist: false });
    const autodetectEl = $("tr-task-autodetect");
    if (autodetectEl && updates["tr-task-type"]) {
      autodetectEl.classList.add("hidden");
    }
    if (state.trainCsvData) {
      rebuildTrainDataset({ autoDetectTask: false, notify: false });
    }
  });

  $("btn-dismiss-train-rec").addEventListener("click", () => {
    dismissRecommendationCard("train", "train-rec-card", "panel-train");
  });

  function undoTrainClean() {
    const snap = state.cleanSnapshots.train;
    if (!snap) return;
    trainPreflightRunner.abort();
    state.trainPreflightLoading = false;
    state.trainPreflightError = null;
    state.trainDataset = {
      smiles: snap.dataset.smiles.slice(),
      y: snap.dataset.y.slice(),
      names: snap.dataset.names.slice(),
    };
    state.lastTrainDatasetInfo = snap.datasetInfo ? { ...snap.datasetInfo } : null;
    state.trainTargetProfile = snap.targetProfile;
    state.trainPreflight = snap.preflight;
    state.trainDatasetCleaned = Boolean(snap.wasCleaned);
    state.cleanSnapshots.train = null;
    renderCleanUndoBar("train");
    renderTrainDatasetStatus();
    renderTrainRecommendations();
    saveWorkbenchState();
    saveTrainDatasetSnapshot();
    showToast(t("clean.undo_done"), "info");
  }

  const btnCleanTrain = $("btn-clean-train-dataset");
  if (btnCleanTrain) {
    btnCleanTrain.addEventListener("click", async () => {
      const ds = state.trainDataset;
      if (!ds || !ds.smiles || !ds.smiles.length) {
        delete pendingRecoveryClean.train;
        return;
      }
      const focusIntent = ZaoFocus.captureFocusIntent(btnCleanTrain, $("train-rec-card"));
      let auditOutcome = null;
      await runPendingAction(
        btnCleanTrain,
        async () => {
          try {
            const res = await apiJson("/api/preflight", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                smiles: ds.smiles,
                y: ds.y || null,
                names: ds.names || null,
                include_indices: true,
                include_groups: false,
                scaffolds: ["generic"],
                full_audit: true,
              }),
            });
            const dedup = Array.isArray(res.dedup_indices) ? res.dedup_indices : [];
            if (dedup.length === 0) {
              showToast(t("clean.toast_none_eligible"), "info");
              return;
            }
            if (dedup.length >= ds.smiles.length) {
              state.trainPreflight = res;
              renderTrainRecommendations();
              showToast(t("clean.toast_already_clean"), "info");
              return;
            }
            const ineligibleIndices = Array.isArray(res.ineligible_indices) ? res.ineligible_indices : [];
            const ineligibleCount = Array.isArray(res.ineligible_indices)
              ? ineligibleIndices.length
              : Math.max(0, ds.smiles.length - (res.eligible_count ?? dedup.length));
            const dupCount = Math.max(0, ds.smiles.length - dedup.length - ineligibleCount);
            auditOutcome = { res, dedup, ineligibleIndices, ineligibleCount, dupCount };
          } catch (err) {
            showToast(err.message, "error");
          }
        },
        { busyKey: "pending.cleaning" }
      );
      if (!auditOutcome) {
        delete pendingRecoveryClean.train;
        ZaoFocus.restoreFocusFromIntent(focusIntent, {
          preferredEl: btnCleanTrain,
          container: $("train-rec-card"),
          fallbackEl: $("train-rec-card") || $("panel-train"),
        });
        return;
      }

      const { res, dedup, ineligibleIndices, ineligibleCount, dupCount } = auditOutcome;
      const confirmed = await openCleanPreviewModal("train", {
        res,
        smiles: ds.smiles,
        names: ds.names,
        removedIndices: ineligibleIndices,
        duplicateCount: dupCount,
        remainCount: dedup.length,
        mode: "zao",
        focusIntent,
        triggerEl: btnCleanTrain,
        container: $("train-rec-card"),
        fallbackEl: $("train-rec-card") || $("panel-train"),
      });
      if (!confirmed) {
        delete pendingRecoveryClean.train;
        return;
      }

      pendingCleanFocusIntents.train = focusIntent;
      const summaryVars = {
        invalid: ineligibleCount,
        dup: dupCount,
        remain: dedup.length,
      };
      state.cleanSnapshots.train = {
        dataset: {
          smiles: ds.smiles.slice(),
          y: ds.y.slice(),
          names: ds.names.slice(),
        },
        datasetInfo: state.lastTrainDatasetInfo ? { ...state.lastTrainDatasetInfo } : null,
        targetProfile: state.trainTargetProfile,
        preflight: state.trainPreflight,
        wasCleaned: state.trainDatasetCleaned,
        summaryKey: "clean.train_done",
        summaryVars,
      };
      state.trainDataset = {
        smiles: dedup.map((i) => ds.smiles[i]),
        y: dedup.map((i) => ds.y[i]),
        names: dedup.map((i) => ds.names[i]),
      };
      state.trainDatasetCleaned = true;
      if (state.lastTrainDatasetInfo) {
        state.lastTrainDatasetInfo = {
          ...state.lastTrainDatasetInfo,
          count: state.trainDataset.smiles.length,
        };
      }
      const cleanCount = dedup.length;
      trainPreflightRunner.abort();
      state.trainPreflightLoading = false;
      state.trainPreflightError = null;
      state.trainPreflight = {
        total_rows: cleanCount,
        evaluated_rows: cleanCount,
        sampled: false,
        valid_rdkit: cleanCount,
        eligible_count: cleanCount,
        pass_rate: 100,
        failure_breakdown: {},
        unique_parents: cleanCount,
        salt_collision_groups: 0,
        salt_collision_rows: 0,
        salt_collision_examples: [],
        target_conflicts: 0,
        generic_scaffolds: res.generic_scaffolds ?? 0,
        murcko_scaffolds: res.murcko_scaffolds ?? 0,
        max_scaffold_count: res.max_scaffold_count ?? 0,
        max_scaffold_pct: res.max_scaffold_pct ?? 0,
        dominant_scaffold_warning: Boolean(res.dominant_scaffold_warning),
        recommended_cv: res.recommended_cv ?? 0,
        cv_feasible: Boolean(res.cv_feasible),
        elapsed_ms: res.elapsed_ms ?? 0,
      };
      if (!state.trainTargetProfile && res.target_profile) {
        state.trainTargetProfile = res.target_profile;
      }
      renderTrainDatasetStatus();
      renderCleanUndoBar("train");
      saveWorkbenchState();
      saveTrainDatasetSnapshot();
      const doneMsg = t("clean.train_done", summaryVars);
      showToast(doneMsg, "success", {
        announceMsg: t("clean.announce_with_undo", { summary: doneMsg }),
      });
      renderTrainRecommendations();
      if (completeRecoveryCleanAction("train")) {
        pendingCleanFocusIntents.train = null;
      } else if (pendingCleanFocusIntents.train === focusIntent && !focusIntent.consumed) {
        pendingCleanFocusIntents.train = null;
        ZaoFocus.restoreFocusFromIntent(focusIntent, {
          preferredEl: getCleanUndoButton("train"),
          container: $("train-rec-card"),
          fallbackEl: $("train-rec-card") || $("panel-train"),
          force: true,
        });
      }
    });
  }

  $("btn-apply-cluster-rec").addEventListener("click", () => {
    const rec = state.clusterRec;
    if (!rec) return;
    applyPanelRecommendations(
      "cluster",
      {
        "cluster-k": rec.k,
        "cluster-pick": rec.pick_count,
        "cluster-max": rec.max_molecules,
      },
      "btn-apply-cluster-rec"
    );
  });

  $("btn-dismiss-cluster-rec").addEventListener("click", () => {
    dismissRecommendationCard("cluster", "cluster-rec-card", "panel-cluster");
  });

  function formatCvSummaryMetric(model) {
    const cvScores = model?.cv_scores || {};
    const vals = Object.values(cvScores)
      .map((v) => Number(v))
      .filter((v) => Number.isFinite(v));
    if (!vals.length) return null;
    const best = Math.max(...vals);
    const scoring = String(model?.scoring || "").toLowerCase();
    let label = model?.task_type === "classification" ? "Score" : "R²";
    if (scoring === "roc_auc") label = "ROC-AUC";
    else if (scoring === "average_precision") label = "PR-AUC";
    else if (scoring === "f1_macro") label = "F1";
    else if (scoring === "neg_root_mean_squared_error") label = "RMSE";
    else if (scoring === "r2") label = "R²";
    return { metric: label, score: best.toFixed(2) };
  }

  function renderPredictModelSummary() {
    const strip = $("pred-model-summary");
    if (!strip) return;
    const modelName = $("pred-model-select")?.value;
    const model = modelName ? state.modelsByName[modelName] : null;
    if (!model) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      return;
    }
    const parts = [];
    if (model.n_samples !== null && model.n_samples !== undefined) {
      parts.push(`<span>${escapeHtml(t("predict.model_samples", { n: model.n_samples }))}</span>`);
    }
    const cvInfo = formatCvSummaryMetric(model);
    if (cvInfo) {
      parts.push(`<span class="model-summary-score">${escapeHtml(t("rec.predict_summary_cv", cvInfo))}</span>`);
    }
    if (model.mw_min !== null && model.mw_min !== undefined && model.mw_max !== null && model.mw_max !== undefined) {
      parts.push(
        `<span>${escapeHtml(
          t("rec.predict_summary_mw", {
            min: Math.round(Number(model.mw_min)),
            max: Math.round(Number(model.mw_max)),
          })
        )}</span>`
      );
    }
    if (model.generic_scaffold_count !== null && model.generic_scaffold_count !== undefined && model.generic_scaffold_count > 0) {
      parts.push(`<span>${escapeHtml(t("rec.predict_summary_scaffolds", { n: model.generic_scaffold_count }))}</span>`);
    }
    Object.entries(model.metrics || {}).forEach(([key, value]) => {
      if (value == null) return;
      parts.push(`<span class="model-summary-pill">${escapeHtml(key.toUpperCase())} <strong>${escapeHtml(value)}</strong></span>`);
    });
    const blockEntries = Object.entries(model.blocks || {}).filter(([, list]) => Array.isArray(list) && list.length);
    if (blockEntries.length) {
      const blockText = blockEntries.map(([learner, list]) => `${learner}:${list.join("+")}`).join(" · ");
      parts.push(`<span class="model-summary-pill">${escapeHtml(t("predict.model_blocks"))} <strong>${escapeHtml(blockText)}</strong></span>`);
    }
    if (!parts.length) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      return;
    }
    strip.innerHTML = `
      <span class="model-summary-label">${escapeHtml(t("rec.predict_model_summary_label"))}</span>
      <span class="model-summary-items">${parts.join('<span class="model-summary-sep" aria-hidden="true">·</span>')}</span>
    `;
    strip.classList.remove("hidden");
  }

  function renderPredictRecommendations() {
    const card = $("predict-rec-card");
    const excludeBtn = $("btn-exclude-pred-ineligible");
    if (!card) return;
    const pf = state.predictPreflight;
    const libRec =
      !$("pred-library-select")?.value &&
      state.predictLibrarySuggestion &&
      state.predictLibrarySuggestion.matched > 0
        ? state.predictLibrarySuggestion
        : null;
    const modelRec = getPredictModelRecommendation();
    if (
      state.dismissedRecs.predict ||
      (!pf && !libRec && !modelRec && !state.predictPreflightLoading && !state.predictPreflightError && !hasCleanUndo("predict"))
    ) {
      ZaoFocus.setElementHidden(card, true, {
        fallbacks: [card.closest(".tab-panel"), $("panel-train"), $("main-content")],
      });
      return;
    }
    const modelName = $("pred-model-select")?.value;
    $("predict-rec-title").textContent = modelName
      ? t("rec.title_ctx", { ctx: modelName })
      : t("rec.title");

    const bullets = [];
    let showExclude = false;

    if (state.predictPreflightLoading) {
      bullets.push({ text: t("rec.preflight_loading") });
    } else if (state.predictPreflightError) {
      bullets.push({ text: t("rec.preflight_error", { msg: state.predictPreflightError }), warn: true });
    } else if (pf) {
      const appInfo = pf.applicability || {};
      const evaluated = Number(pf.evaluated_rows || 0);
      const eligible = Number(pf.eligible_count || 0);
      const ineligible = Math.max(0, evaluated - eligible);
      const fb = pf.failure_breakdown || {};

      bullets.push({
        text: t("rec.predict_pass_summary", { ok: eligible, total: evaluated }),
        ok: ineligible === 0 && evaluated > 0,
        warn: evaluated > 0 && eligible === 0,
      });

      if (ineligible > 0) {
        const mwFail = Number(fb.mw_out_of_range || 0);
        const invalidFail = Number(fb.invalid_smiles || 0) + Number(fb.empty_smiles || 0);
        const otherFail = Math.max(0, ineligible - mwFail - invalidFail);
        if (mwFail > 0) {
          bullets.push({ text: t("rec.predict_mw_warn", { n: mwFail }), warn: true });
        }
        if (invalidFail > 0) {
          bullets.push({ text: t("rec.predict_invalid_warn", { n: invalidFail }), warn: true });
        }
        if (otherFail > 0) {
          bullets.push({ text: t("rec.predict_ineligible_warn", { n: otherFail }), warn: true });
        }
        showExclude = eligible > 0;
      }

      if (Number(appInfo.novel_scaffold_molecules || 0) > 0) {
        bullets.push({
          text: t("rec.predict_novel_scaffold", { n: appInfo.novel_scaffold_molecules }),
        });
      }

      if (pf.sampled) {
        bullets.push({
          text: t("rec.preflight_sampled", { eval: pf.evaluated_rows, total: pf.total_rows }),
        });
      }
    }

    if (!bullets.length && !libRec && !modelRec && !hasCleanUndo("predict")) {
      ZaoFocus.setElementHidden(card, true, {
        fallbacks: [card.closest(".tab-panel"), $("panel-train"), $("main-content")],
      });
      return;
    }
    setRecBullets("predict-rec-bullets", bullets);
    if (excludeBtn) {
      let hideIntent = null;
      if (!showExclude) {
        if (pendingCleanFocusIntents.predict && !pendingCleanFocusIntents.predict.consumed) {
          hideIntent = pendingCleanFocusIntents.predict;
        } else {
          const syncIntent = ZaoFocus.captureFocusIntent(excludeBtn, card);
          if (syncIntent.hadFocus) hideIntent = syncIntent;
        }
      }
      excludeBtn.classList.toggle("hidden", !showExclude);
      renderCleanUndoBar("predict");
      if (!showExclude && hideIntent && !hideIntent.consumed) {
        if (pendingCleanFocusIntents.predict === hideIntent) {
          pendingCleanFocusIntents.predict = null;
        }
        card.classList.remove("hidden");
        ZaoFocus.restoreFocusFromIntent(hideIntent, {
          preferredEl: getCleanUndoButton("predict"),
          container: card,
          fallbackEl: card || $("pred-smiles-input"),
        });
      }
    } else {
      renderCleanUndoBar("predict");
    }
    const modelBar = $("predict-model-rec-bar");
    const modelSummary = $("predict-model-rec-summary");
    const addMultiBtn = $("btn-add-predict-models-rec");
    if (modelBar && modelSummary) {
      if (modelRec) {
        const best = modelRec.best;
        const pct = Math.round((best.applicability_score || 0) * 100);
        const compatibleList = modelRec.recommended_models || [];
        if (compatibleList.length >= 2) {
          modelSummary.textContent = t("rec.model_match_multi", {
            count: compatibleList.length,
            model: best.name,
            pct,
          });
          if (addMultiBtn) {
            const topCount = Math.min(compatibleList.length, state.maxScreeningModels || 10);
            addMultiBtn.textContent = t("rec.model_screen_top_btn", { n: topCount });
            addMultiBtn.classList.remove("hidden");
          }
        } else {
          modelSummary.textContent = t("rec.model_match_better", {
            model: best.name,
            pct,
            in_domain: best.in_domain_count ?? 0,
            checked: best.checked_count ?? 0,
          });
          if (addMultiBtn) {
            addMultiBtn.classList.add("hidden");
          }
        }
        ZaoFocus.setElementHidden(modelBar, false);
      } else {
        modelSummary.textContent = "";
        if (addMultiBtn) addMultiBtn.classList.add("hidden");
        ZaoFocus.setElementHidden(modelBar, true, { container: card });
      }
    }
    const libBar = $("predict-lib-rec-bar");
    const libSummary = $("predict-lib-rec-summary");
    if (libBar && libSummary) {
      if (libRec) {
        libSummary.textContent = formatLibrarySuggestionText(libRec);
        ZaoFocus.setElementHidden(libBar, false);
      } else {
        libSummary.textContent = "";
        ZaoFocus.setElementHidden(libBar, true, {
          container: card,
        });
      }
    }
    card.classList.remove("hidden");
  }

  let predictPreflightInFlight = null;
  let predictPreflightInFlightSig = null;

  async function runPredictPreflight() {
    clearTimeout(state.predictPreflightTimer);
    state.predictPreflightTimer = null;
    const rawText = $("pred-smiles-input")?.value || "";
    const { smiles, names } = parseSmilesLines(rawText);
    const modelName = $("pred-model-select")?.value || null;
    const sig = JSON.stringify({ modelName, smiles });

    if (smiles.length && predictPreflightInFlight && predictPreflightInFlightSig === sig) {
      return predictPreflightInFlight;
    }

    if (!smiles.length) {
      predictPreflightRunner.abort();
      predictPreflightInFlight = null;
      predictPreflightInFlightSig = null;
      state.predictPreflight = null;
      state.predictPreflightLoading = false;
      state.predictPreflightError = null;
      state.predictPreflightSig = null;
      renderPredictRecommendations();
      return null;
    }

    state.predictPreflightLoading = true;
    state.predictPreflightError = null;
    state.dismissedRecs.predict = false;
    renderPredictRecommendations();

    const promise = (async () => {
      let isCurrentRef = () => false;
      try {
        const outcome = await predictPreflightRunner.run(({ signal, isCurrent }) => {
          isCurrentRef = isCurrent;
          return apiJson("/api/preflight", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              smiles,
              names,
              model_name: modelName || null,
            }),
            signal,
          });
        });
        if (outcome.stale || outcome.aborted) return null;
        const res = outcome.result;
        state.predictPreflight = res;
        state.predictPreflightSig = sig;
        return res;
      } catch (err) {
        if (isAbortError(err) || !isCurrentRef()) return null;
        state.predictPreflight = null;
        state.predictPreflightSig = null;
        state.predictPreflightError = err?.message || t("common.job_failed");
        return null;
      } finally {
        if (predictPreflightInFlight === promise) {
          predictPreflightInFlight = null;
          predictPreflightInFlightSig = null;
        }
        if (isCurrentRef()) {
          state.predictPreflightLoading = false;
          renderPredictRecommendations();
        }
      }
    })();
    predictPreflightInFlight = promise;
    predictPreflightInFlightSig = sig;
    return promise;
  }

  function schedulePredictPreflight(delay = 450) {
    dirtyTabs.preflight.delete("panel-train");
    clearTimeout(state.predictPreflightTimer);
    state.predictPreflightTimer = setTimeout(() => {
      runPredictPreflight();
    }, delay);
    schedulePredictModelMatch(delay);
  }

  function getPredictModelMatchMap() {
    const match = state.predictModelMatch;
    if (!match || !Array.isArray(match.models)) return null;
    const map = {};
    for (const item of match.models) {
      if (item && item.name) map[item.name] = item;
    }
    return map;
  }

  function formatModelCompatLabel(matchInfo) {
    if (!matchInfo || matchInfo.compatibility === "unranked" || matchInfo.applicability_score === null || matchInfo.applicability_score === undefined) {
      return t("predict.compat_unranked");
    }
    const pct = Math.round(Number(matchInfo.applicability_score) * 100);
    if (matchInfo.compatibility === "high") return t("predict.compat_high", { pct });
    if (matchInfo.compatibility === "medium") return t("predict.compat_medium", { pct });
    return t("predict.compat_low", { pct });
  }

  function getPredictModelRecommendation() {
    const match = state.predictModelMatch;
    if (!match || !match.best || !match.has_better_recommendation) return null;
    const { smiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
    if (!smiles.length) return null;
    const inputSig = computeSmilesInputSig(smiles);
    if (state.dismissedModelSuggestionSig === inputSig) return null;
    const currentModel = $("pred-model-select")?.value || "";
    const best = match.best;
    if (best.compatibility !== "high" && best.compatibility !== "medium") return null;
    const currentEntry = (match.models || []).find((m) => m.name === currentModel);
    if (
      currentModel &&
      currentEntry &&
      currentEntry.name === best.name &&
      (match.recommended_models || []).length < 2
    ) {
      return null;
    }
    if (
      currentModel &&
      currentEntry &&
      currentEntry.applicability_score !== null &&
      currentEntry.applicability_score !== undefined &&
      best.applicability_score <= currentEntry.applicability_score + 0.01 &&
      (match.recommended_models || []).length < 2
    ) {
      return null;
    }
    return match;
  }

  function schedulePredictModelMatch(delay = 450) {
    clearTimeout(state.predictModelMatchTimer);
    state.predictModelMatchTimer = setTimeout(() => {
      maybeMatchPredictModels();
    }, delay);
  }

  async function maybeMatchPredictModels() {
    clearTimeout(state.predictModelMatchTimer);
    state.predictModelMatchTimer = null;
    const { smiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
    if (!smiles.length || !state.savedModels.length) {
      predictModelMatchRunner.abort();
      if (state.predictModelMatch) {
        state.predictModelMatch = null;
        state.predictModelMatchSig = null;
        renderModelsDropdown(state.savedModels, null, true);
        renderPredictRecommendations();
      }
      return null;
    }
    const currentModel = $("pred-model-select")?.value || null;
    const sig = JSON.stringify({
      smilesSig: computeSmilesInputSig(smiles),
      currentModel,
      modelNames: state.savedModels.map((m) => m.name),
    });
    if (state.predictModelMatch && state.predictModelMatchSig === sig) {
      renderPredictRecommendations();
      return state.predictModelMatch;
    }
    try {
      const outcome = await predictModelMatchRunner.run(({ signal }) =>
        apiJson("/api/models/best-match", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            smiles,
            current_model: currentModel,
          }),
          signal,
        })
      );
      if (outcome.stale || outcome.aborted) return null;
      const res = outcome.result;
      state.predictModelMatch = res;
      state.predictModelMatchSig = sig;
      if (res && res.has_better_recommendation) {
        state.dismissedRecs.predict = false;
      }
      renderModelsDropdown(state.savedModels, null, true);
      renderPredictRecommendations();
      return res;
    } catch (_err) {
      return null;
    }
  }

  function getActivePredictModels() {
    const available = new Set(state.savedModels.map((m) => m.name));
    const selected = [];
    for (const name of state.predictSelectedModels) {
      if (available.has(name)) selected.push(name);
    }
    if (selected.length >= 2) return selected;
    const primary = $("pred-model-select")?.value || "";
    return primary && available.has(primary) ? [primary] : [];
  }

  function updatePredictRunButtonLabel() {
    const btn = $("btn-run-predict");
    if (!btn || btn.dataset.busy === "true") return;
    const span = btn.querySelector("span");
    const activeModels = getActivePredictModels();
    if (span) {
      span.textContent =
        activeModels.length >= 2
          ? t("predict.run_multi_btn", { n: activeModels.length })
          : t("predict.run_btn");
    }
    const badge = $("pred-multi-count-badge");
    if (badge) {
      if (state.predictSelectedModels.size >= 2) {
        badge.textContent = t("predict.multi_count_badge", {
          n: state.predictSelectedModels.size,
          max: state.maxScreeningModels || 10,
        });
        badge.classList.remove("hidden");
      } else {
        badge.textContent = "";
        badge.classList.add("hidden");
      }
    }
  }

  function getOrderedSavedModels() {
    const models = state.savedModels || [];
    const matchMap = getPredictModelMatchMap();
    if (!matchMap) return models;
    const rankIndex = new Map();
    (state.predictModelMatch?.models || []).forEach((item, idx) => {
      if (item && item.name) rankIndex.set(item.name, idx);
    });
    return models.slice().sort((a, b) => {
      const ia = rankIndex.has(a.name) ? rankIndex.get(a.name) : Number.MAX_SAFE_INTEGER;
      const ib = rankIndex.has(b.name) ? rankIndex.get(b.name) : Number.MAX_SAFE_INTEGER;
      return ia - ib;
    });
  }

  function renderMultiModelPicker() {
    const listEl = $("pred-multi-model-list");
    const hintEl = $("pred-multi-model-hint");
    if (hintEl) {
      hintEl.textContent = t("predict.multi_hint", { max: state.maxScreeningModels || 10 });
    }
    if (!listEl) {
      updatePredictRunButtonLabel();
      return;
    }
    const available = new Set(state.savedModels.map((m) => m.name));
    for (const name of Array.from(state.predictSelectedModels)) {
      if (!available.has(name)) state.predictSelectedModels.delete(name);
    }
    const ordered = getOrderedSavedModels();
    const matchMap = getPredictModelMatchMap();
    if (!ordered.length) {
      listEl.innerHTML = `<div class="muted-text">${escapeHtml(t("predict.no_models"))}</div>`;
      updatePredictRunButtonLabel();
      return;
    }
    listEl.innerHTML = ordered
      .map((m) => {
        const checked = state.predictSelectedModels.has(m.name);
        const matchInfo = matchMap ? matchMap[m.name] : null;
        const compat = matchInfo ? matchInfo.compatibility : "unranked";
        const compatLabel = matchInfo ? formatModelCompatLabel(matchInfo) : null;
        const metaParts = [m.task_type, engineLabel(m.engine)];
        const score = formatModelPrimaryScore(m);
        if (score) metaParts.push(score);
        if (matchInfo && matchInfo.novel_scaffold_molecules > 0) {
          metaParts.push(t("predict.compat_novel_meta", { n: matchInfo.novel_scaffold_molecules }));
        }
        if (matchInfo && matchInfo.mw_out_of_range_molecules > 0) {
          metaParts.push(t("predict.compat_mw_meta", { n: matchInfo.mw_out_of_range_molecules }));
        }
        const badgeHtml = compatLabel
          ? `<span class="compat-badge compat-${escapeHtml(compat)}">${escapeHtml(compatLabel)}</span>`
          : "";
        return `<label class="multi-model-item${checked ? " is-selected" : ""}">
          <span class="multi-model-item-main">
            <input type="checkbox" class="pred-multi-model-check" value="${escapeHtml(m.name)}"${checked ? " checked" : ""} />
            <span class="multi-model-item-name">${escapeHtml(m.name)}</span>
          </span>
          <span class="multi-model-item-badges">
            <span class="multi-model-item-meta">${escapeHtml(metaParts.join(" · "))}</span>
            ${badgeHtml}
          </span>
        </label>`;
      })
      .join("");
    updatePredictRunButtonLabel();
  }

  function applyPredictModelRecommendation() {
    const rec = getPredictModelRecommendation();
    if (!rec || !rec.best) return;
    const sel = $("pred-model-select");
    if (!sel) return;
    if (Array.from(sel.options).some((o) => o.value === rec.best.name)) {
      sel.value = rec.best.name;
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }

  function selectTopCompatibleModels() {
    const match = state.predictModelMatch;
    const maxN = state.maxScreeningModels || 10;
    const candidates =
      match && Array.isArray(match.recommended_models) && match.recommended_models.length
        ? match.recommended_models.map((m) => m.name)
        : getOrderedSavedModels().map((m) => m.name);
    const chosen = candidates.slice(0, maxN);
    state.predictSelectedModels = new Set(chosen);
    state.predictMultiPanelOpen = true;
    const panel = $("pred-multi-model-panel");
    const toggleBtn = $("btn-toggle-multi-model");
    if (panel) panel.classList.remove("hidden");
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", "true");
    if (chosen.length && $("pred-model-select")) {
      $("pred-model-select").value = chosen[0];
    }
    renderMultiModelPicker();
    renderPredictModelSummary();
    renderPredictRecommendations();
  }

  // Imported labels are positional. Filter and undo them with the same row
  // indices as the SMILES, even when the text also contains comments or blanks.
  function cleanLabeledRows(panel, textarea, importer, rawText, removedIndices) {
    if (textarea.value !== rawText) return false;
    const labels = importer.getTargetPayload(rawText);
    state.cleanSnapshots[panel] = { text: rawText, labels };
    textarea.value = filterSmilesTextareaByRemovedIndices(rawText, removedIndices);
    if (labels) {
      const removed = new Set(removedIndices);
      importer.restoreTargets(labels.target_col, labels.targets.filter((_, i) => !removed.has(i)));
    }
    return true;
  }

  function restoreLabeledRows(textarea, importer, snapshot) {
    textarea.value = snapshot.text;
    if (snapshot.labels) {
      importer.restoreTargets(snapshot.labels.target_col, snapshot.labels.targets);
    }
  }

  function undoPredictClean() {
    const snap = state.cleanSnapshots.predict;
    if (!snap) return;
    restoreLabeledRows($("pred-smiles-input"), predictImporter, snap);
    renderPredictHoldoutBadge();
    savePredictHoldoutSnapshot();
    updatePredictLibraryMatch();
    state.cleanSnapshots.predict = null;
    renderCleanUndoBar("predict");
    saveWorkbenchState();
    if (snap.preflight) {
      clearTimeout(state.predictPreflightTimer);
      state.predictPreflightTimer = null;
      predictPreflightRunner.abort();
      predictPreflightInFlight = null;
      predictPreflightInFlightSig = null;
      state.predictPreflightLoading = false;
      state.predictPreflightError = null;
      state.predictPreflight = snap.preflight;
      renderPredictRecommendations();
    } else {
      schedulePredictPreflight(0);
    }
    showToast(t("clean.undo_done"), "info");
  }

  const btnExcludePredEl = $("btn-exclude-pred-ineligible");
  if (btnExcludePredEl) {
    btnExcludePredEl.addEventListener("click", async () => {
      const rawText = $("pred-smiles-input").value;
      const { smiles, names } = parseSmilesLines(rawText);
      if (!smiles.length) {
        delete pendingRecoveryClean.predict;
        return;
      }
      const focusIntent = ZaoFocus.captureFocusIntent(btnExcludePredEl, $("predict-rec-card"));
      let auditOutcome = null;
      await runPendingAction(
        btnExcludePredEl,
        async () => {
          try {
            const res = await apiJson("/api/preflight", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                smiles,
                names,
                model_name: $("pred-model-select")?.value || null,
                include_indices: true,
                scaffolds: ["generic"],
                full_audit: true,
              }),
            });
            const ineligible = Array.isArray(res.ineligible_indices) ? res.ineligible_indices : [];
            if (ineligible.length === 0) {
              state.predictPreflight = res;
              renderPredictRecommendations();
              showToast(t("clean.toast_already_clean"), "info");
              return;
            }
            if (ineligible.length >= smiles.length) {
              showToast(t("clean.toast_none_eligible"), "info");
              return;
            }
            auditOutcome = { res, ineligible };
          } catch (err) {
            showToast(err.message, "error");
          }
        },
        { busyKey: "pending.cleaning" }
      );
      if (!auditOutcome) {
        delete pendingRecoveryClean.predict;
        ZaoFocus.restoreFocusFromIntent(focusIntent, {
          preferredEl: btnExcludePredEl,
          container: $("predict-rec-card"),
          fallbackEl: $("predict-rec-card") || $("pred-smiles-input"),
        });
        return;
      }

      const { res, ineligible } = auditOutcome;
      const confirmed = await openCleanPreviewModal("predict", {
        res,
        smiles,
        names,
        removedIndices: ineligible,
        duplicateCount: 0,
        remainCount: smiles.length - ineligible.length,
        mode: "zao",
        focusIntent,
        triggerEl: btnExcludePredEl,
        container: $("predict-rec-card"),
        fallbackEl: $("predict-rec-card") || $("pred-smiles-input"),
      });
      if (!confirmed) {
        delete pendingRecoveryClean.predict;
        return;
      }

      pendingCleanFocusIntents.predict = focusIntent;
      const prevPreflight = state.predictPreflight;
      if (!cleanLabeledRows("predict", $("pred-smiles-input"), predictImporter, rawText, ineligible)) {
        pendingCleanFocusIntents.predict = null;
        delete pendingRecoveryClean.predict;
        return;
      }
      const summaryVars = {
        removed: ineligible.length,
        remain: smiles.length - ineligible.length,
      };
      state.cleanSnapshots.predict.summaryKey = "rec.predict_excluded_toast";
      state.cleanSnapshots.predict.summaryVars = summaryVars;
      state.cleanSnapshots.predict.preflight = prevPreflight;
      renderPredictHoldoutBadge();
      savePredictHoldoutSnapshot();
      updatePredictLibraryMatch();
      renderCleanUndoBar("predict");
      saveWorkbenchState();
      schedulePredictPreflight(0);
      const doneMsg = t("rec.predict_excluded_toast", summaryVars);
      showToast(doneMsg, "success", {
        announceMsg: t("clean.announce_with_undo", { summary: doneMsg }),
      });
      if (completeRecoveryCleanAction("predict")) {
        pendingCleanFocusIntents.predict = null;
      } else if (pendingCleanFocusIntents.predict === focusIntent && !focusIntent.consumed) {
        pendingCleanFocusIntents.predict = null;
        ZaoFocus.restoreFocusFromIntent(focusIntent, {
          preferredEl: getCleanUndoButton("predict"),
          container: $("predict-rec-card"),
          fallbackEl: $("predict-rec-card") || $("pred-smiles-input"),
          force: true,
        });
      }
    });
  }

  $("btn-dismiss-predict-rec")?.addEventListener("click", () => {
    dismissRecommendationCard("predict", "predict-rec-card", "panel-train");
  });

  function renderScaffoldRecommendations() {
    const card = $("scaffold-rec-card");
    const applyBtn = $("btn-apply-scaffold-rec");
    if (!card) return;
    const pf = state.scaffoldPreflight;
    if (
      state.dismissedRecs.scaffold ||
      (!pf && !state.scaffoldPreflightLoading && !state.scaffoldPreflightError)
    ) {
      card.classList.add("hidden");
      return;
    }

    const scafType = $("scaf-type")?.value || "generic";
    const splitMode = $("scaf-mode")?.value || "kfold";
    const curParam = Number($("scaf-param")?.value);
    $("scaffold-rec-title").textContent = t("rec.title_ctx", { ctx: scafType });

    const bullets = [];
    let canApply = false;

    if (state.scaffoldPreflightLoading) {
      bullets.push({ text: t("rec.preflight_loading") });
    } else if (state.scaffoldPreflightError) {
      bullets.push({ text: t("rec.preflight_error", { msg: state.scaffoldPreflightError }), warn: true });
    } else if (pf) {
      const rec = computeScaffoldRecommendation(
        pf.generic_scaffolds,
        pf.murcko_scaffolds,
        scafType,
        splitMode
      );
      bullets.push({
        text: t("rec.scaffold_counts", { gen: rec.generic_scaffolds, mur: rec.murcko_scaffolds }),
      });
      if (!rec.feasible) {
        bullets.push({
          text: t("rec.scaffold_low_warn", { type: scafType, n: rec.unique_scaffolds }),
          warn: true,
        });
      } else if (splitMode === "kfold") {
        canApply = true;
        if (Number.isFinite(curParam) && curParam > rec.unique_scaffolds) {
          bullets.push({
            text: t("rec.scaffold_kfold_exceed", {
              cur: Math.round(curParam),
              n: rec.unique_scaffolds,
              rec: rec.recommended_n_splits,
            }),
            warn: true,
          });
        } else {
          bullets.push({
            text: t("rec.scaffold_kfold_ok", {
              type: scafType,
              n: rec.unique_scaffolds,
              rec: rec.recommended_n_splits,
              max: rec.max_n_splits,
            }),
          });
        }
      } else {
        canApply = true;
        if (Number.isFinite(curParam) && rec.max_test_size !== null && curParam > rec.max_test_size) {
          bullets.push({
            text: t("rec.scaffold_shuffle_exceed", {
              cur: curParam,
              n: rec.unique_scaffolds,
              rec: rec.recommended_test_size,
            }),
            warn: true,
          });
        } else {
          bullets.push({
            text: t("rec.scaffold_shuffle_ok", {
              type: scafType,
              n: rec.unique_scaffolds,
              rec: rec.recommended_test_size,
              max: rec.max_test_size,
            }),
          });
        }
      }
      if (pf.sampled) {
        bullets.push({
          text: t("rec.preflight_sampled", { eval: pf.evaluated_rows, total: pf.total_rows }),
        });
      }
    }

    if (!bullets.length) {
      card.classList.add("hidden");
      return;
    }
    setRecBullets("scaffold-rec-bullets", bullets);
    if (applyBtn) applyBtn.classList.toggle("hidden", !canApply);
    card.classList.remove("hidden");
  }

  async function runScaffoldPreflight() {
    const rawText = $("scaffold-smiles-input")?.value || "";
    const { smiles, names } = parseSmilesLines(rawText);
    if (!smiles.length) {
      scaffoldPreflightRunner.abort();
      state.scaffoldPreflight = null;
      state.scaffoldPreflightLoading = false;
      state.scaffoldPreflightError = null;
      renderScaffoldRecommendations();
      return;
    }
    state.scaffoldPreflightLoading = true;
    state.scaffoldPreflightError = null;
    state.dismissedRecs.scaffold = false;
    renderScaffoldRecommendations();
    let isCurrentRef = () => false;
    try {
      const outcome = await scaffoldPreflightRunner.run(({ signal, isCurrent }) => {
        isCurrentRef = isCurrent;
        return apiJson("/api/preflight", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles, names }),
          signal,
        });
      });
      if (outcome.stale || outcome.aborted) return;
      state.scaffoldPreflight = outcome.result;
    } catch (err) {
      if (isAbortError(err) || !isCurrentRef()) return;
      state.scaffoldPreflight = null;
      state.scaffoldPreflightError = err?.message || t("common.job_failed");
    } finally {
      if (isCurrentRef()) {
        state.scaffoldPreflightLoading = false;
        renderScaffoldRecommendations();
      }
    }
  }

  function scheduleScaffoldPreflight(delay = 450) {
    dirtyTabs.preflight.delete("panel-scaffold");
    clearTimeout(state.scaffoldPreflightTimer);
    state.scaffoldPreflightTimer = setTimeout(() => {
      runScaffoldPreflight();
    }, delay);
  }

  $("btn-apply-scaffold-rec")?.addEventListener("click", () => {
    const pf = state.scaffoldPreflight;
    if (!pf) return;
    const scafType = $("scaf-type")?.value || "generic";
    const splitMode = $("scaf-mode")?.value || "kfold";
    const rec = computeScaffoldRecommendation(
      pf.generic_scaffolds,
      pf.murcko_scaffolds,
      scafType,
      splitMode
    );
    if (!rec.feasible) return;
    const nextVal = splitMode === "kfold" ? rec.recommended_n_splits : rec.recommended_test_size;
    if (nextVal === null || nextVal === undefined) return;
    applyPanelRecommendations("scaffold", { "scaf-param": nextVal }, "btn-apply-scaffold-rec");
    renderScaffoldRecommendations();
  });

  $("btn-dismiss-scaffold-rec")?.addEventListener("click", () => {
    dismissRecommendationCard("scaffold", "scaffold-rec-card", "panel-scaffold");
  });

  const MAX_BATCH_SEARCH_QUERIES = 50;

  function clearSearchBatchPreflight({ render = true } = {}) {
    dirtyTabs.preflight.delete("panel-search");
    clearTimeout(state.searchBatchPreflightTimer);
    searchPreflightRunner.abort();
    state.searchBatchPreflight = null;
    state.searchBatchPreflightLoading = false;
    state.searchBatchPreflightError = null;
    state.searchBatchPreflightSig = null;
    state.searchBatchCount = 0;
    if (render) renderSearchRecommendations();
  }

  async function runSearchPreflight({ rawText } = {}) {
    const text = typeof rawText === "string" ? rawText : ($("search-query-smiles")?.value || "");
    const { smiles, names } = parseSmilesLines(text);
    if (state.searchMode !== "new" || smiles.length <= 1) {
      searchPreflightRunner.abort();
      state.searchBatchPreflight = null;
      state.searchBatchPreflightLoading = false;
      state.searchBatchPreflightError = null;
      state.searchBatchPreflightSig = null;
      state.searchBatchCount = smiles.length;
      renderSearchRecommendations();
      return null;
    }
    state.searchBatchCount = smiles.length;
    const sig = JSON.stringify(smiles);
    if (smiles.length > 5000) {
      searchPreflightRunner.abort();
      state.searchBatchPreflight = null;
      state.searchBatchPreflightLoading = false;
      state.searchBatchPreflightError = null;
      state.searchBatchPreflightSig = null;
      state.dismissedRecs.search = false;
      renderSearchRecommendations();
      return null;
    }
    state.searchBatchPreflightLoading = true;
    state.searchBatchPreflightError = null;
    state.dismissedRecs.search = false;
    renderSearchRecommendations();
    let isCurrentRef = () => false;
    try {
      const outcome = await searchPreflightRunner.run(({ signal, isCurrent }) => {
        isCurrentRef = isCurrent;
        return apiJson("/api/preflight", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles, names, scaffolds: [] }),
          signal,
        });
      });
      if (outcome.stale || outcome.aborted) return null;
      const res = outcome.result;
      state.searchBatchPreflight = res;
      state.searchBatchPreflightSig = sig;
      return res;
    } catch (err) {
      if (isAbortError(err) || !isCurrentRef()) return null;
      state.searchBatchPreflight = null;
      state.searchBatchPreflightSig = null;
      state.searchBatchPreflightError = err?.message || t("common.job_failed");
      return null;
    } finally {
      if (isCurrentRef()) {
        state.searchBatchPreflightLoading = false;
        renderSearchRecommendations();
      }
    }
  }

  function scheduleSearchPreflight(delay = 450) {
    dirtyTabs.preflight.delete("panel-search");
    clearTimeout(state.searchBatchPreflightTimer);
    const { smiles } = parseSmilesLines($("search-query-smiles")?.value || "");
    if (state.searchMode !== "new" || smiles.length <= 1) {
      clearSearchBatchPreflight();
      return;
    }
    state.searchBatchCount = smiles.length;
    if (smiles.length > MAX_BATCH_SEARCH_QUERIES) {
      state.dismissedRecs.search = false;
      renderSearchRecommendations();
    }
    state.searchBatchPreflightTimer = setTimeout(() => {
      runSearchPreflight();
    }, delay);
  }

  function renderSearchRecommendations() {
    const card = $("search-rec-card");
    const applyBtn = $("btn-apply-search-rec");
    const cleanBar = $("search-clean-bar");
    const cleanSummary = $("search-clean-summary");
    if (!card) return;
    const rec = state.searchRec;
    const qVal = state.searchQueryValidation;
    const isNewMode = state.searchMode === "new";
    const pf = isNewMode ? state.searchBatchPreflight : null;
    const pfLoading = isNewMode && state.searchBatchPreflightLoading;
    const pfError = isNewMode ? state.searchBatchPreflightError : null;
    const overLimit = isNewMode && state.searchBatchCount > MAX_BATCH_SEARCH_QUERIES;
    const hasUndo = isNewMode && hasCleanUndo("search");
    const hasBatchInfo = Boolean(pf || pfLoading || pfError || overLimit || hasUndo);
    if (state.dismissedRecs.search || (!rec && !qVal && !hasBatchInfo)) {
      if (cleanBar) cleanBar.classList.add("hidden");
      card.classList.add("hidden");
      return;
    }
    $("search-rec-title").textContent = rec?.stem
      ? t("rec.title_ctx", { ctx: rec.stem })
      : t("rec.title");

    const bullets = [];
    let cleanInvalid = 0;
    let cleanDup = 0;
    let cleanRemain = 0;
    let showCleanBar = false;
    if (rec) {
      const minScoreLabel = rec.min_score < 0 ? t("search.min_score_any") : `≥ ${rec.min_score.toFixed(2)}`;
      bullets.push({
        text: t("rec.search_lib_bullet", {
          stem: rec.stem,
          n: rec.n_molecules,
          topk: rec.top_k,
          min_score: minScoreLabel,
        }),
      });
    }
    if (qVal) {
      if (qVal.valid) {
        bullets.push({ text: t("rec.search_query_valid"), ok: true });
      } else {
        bullets.push({
          text: t("rec.search_query_invalid", { reason: tx(qVal.reason || "") }),
          warn: true,
        });
      }
    }
    if (overLimit) {
      bullets.push({
        text: t("rec.search_batch_limit_warn", { n: state.searchBatchCount, max: MAX_BATCH_SEARCH_QUERIES }),
        warn: true,
      });
    }
    if (pfLoading) {
      bullets.push({ text: t("rec.preflight_loading") });
    } else if (pfError) {
      bullets.push({ text: t("rec.preflight_error", { msg: pfError }), warn: true });
    } else if (pf) {
      const evaluated = pf.evaluated_rows ?? pf.total_rows ?? 0;
      const eligible = pf.eligible_count ?? 0;
      const invalid = Math.max(0, evaluated - eligible);
      const uniqueParents = pf.unique_parents ?? eligible;
      const dupCount = Math.max(0, eligible - uniqueParents);
      cleanInvalid = invalid;
      cleanDup = dupCount;
      cleanRemain = uniqueParents;
      if (eligible === 0) {
        bullets.push({ text: t("rec.search_batch_all_ineligible"), warn: true });
      } else if (invalid > 0) {
        bullets.push({
          text: t("rec.search_batch_ineligible_warn", { ok: eligible, total: evaluated, invalid }),
          warn: true,
        });
      } else {
        bullets.push({
          text: t("rec.search_batch_pass_summary", { ok: eligible, total: evaluated }),
          ok: true,
        });
      }
      if (dupCount > 0) {
        bullets.push({
          text: t("rec.search_batch_dup_warn", { dup: dupCount, groups: pf.salt_collision_groups || 1 }),
          warn: true,
        });
      }
      if (eligible > 0 && (invalid > 0 || dupCount > 0)) {
        showCleanBar = true;
      }
    }
    if (!bullets.length && !hasUndo) {
      if (cleanBar) cleanBar.classList.add("hidden");
      card.classList.add("hidden");
      return;
    }
    setRecBullets("search-rec-bullets", bullets);
    if (cleanBar) {
      if (showCleanBar) {
        if (cleanSummary) {
          cleanSummary.textContent = pf?.sampled
            ? t("rec.clean_summary_sampled")
            : cleanInvalid > 0 && cleanDup > 0
              ? t("rec.clean_summary_both", { invalid: cleanInvalid, dup: cleanDup, remain: cleanRemain })
              : cleanInvalid > 0
                ? t("rec.clean_summary_invalid", { invalid: cleanInvalid, remain: cleanRemain })
                : t("rec.clean_summary_dup", { dup: cleanDup, remain: cleanRemain });
        }
        cleanBar.classList.remove("hidden");
      } else {
        cleanBar.classList.add("hidden");
      }
    }
    renderCleanUndoBar("search");
    if (applyBtn) applyBtn.classList.toggle("hidden", !rec);
    card.classList.remove("hidden");
  }

  $("btn-apply-search-rec")?.addEventListener("click", () => {
    const rec = state.searchRec;
    if (!rec) return;
    applyPanelRecommendations(
      "search",
      {
        "search-topk": rec.top_k,
        "search-min-score": rec.min_score,
      },
      "btn-apply-search-rec"
    );
    updateSearchMinScoreVal();
  });

  $("btn-dismiss-search-rec")?.addEventListener("click", () => {
    dismissRecommendationCard("search", "search-rec-card", "panel-search");
  });

  function undoSearchClean() {
    const snap = state.cleanSnapshots.search;
    if (!snap) return;
    const input = $("search-query-smiles");
    if (input) input.value = snap.text;
    state.cleanSnapshots.search = null;
    state.dismissedRecs.search = false;
    renderCleanUndoBar("search");
    updateSearchQueryCount();
    saveWorkbenchState();
    runSearchPreflight({ rawText: snap.text });
    showToast(t("clean.undo_done"), "info");
  }

  const btnCleanSearch = $("btn-clean-search-queries");
  if (btnCleanSearch) {
    btnCleanSearch.addEventListener("click", async () => {
      const input = $("search-query-smiles");
      if (!input) return;
      const rawText = input.value;
      const { smiles, names } = parseSmilesLines(rawText);
      if (!smiles.length) {
        delete pendingRecoveryClean.search;
        return;
      }
      const recCard = $("search-rec-card") || $("panel-search");
      const focusIntent = ZaoFocus.captureFocusIntent(btnCleanSearch, recCard);
      pendingCleanFocusIntents.search = focusIntent;
      let cleanedSearch = false;
      await runPendingAction(
        btnCleanSearch,
        async () => {
          try {
            const res = await apiJson("/api/preflight", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                smiles,
                names,
                include_indices: true,
                include_groups: false,
                scaffolds: [],
                full_audit: true,
              }),
            });
            if (input.value !== rawText) return;
            const hasDedup = Array.isArray(res.dedup_indices);
            const ineligible = Array.isArray(res.ineligible_indices) ? res.ineligible_indices : [];
            let removedIndices = [];
            let remainCount = smiles.length;
            let invalidCount = 0;
            let dupCount = 0;
            if (hasDedup) {
              const keepSet = new Set(res.dedup_indices);
              if (keepSet.size === 0) {
                showToast(t("clean.toast_none_eligible"), "info");
                return;
              }
              removedIndices = smiles.map((_, i) => i).filter((i) => !keepSet.has(i));
              remainCount = keepSet.size;
              invalidCount = Array.isArray(res.ineligible_indices)
                ? res.ineligible_indices.length
                : Math.max(0, smiles.length - (res.eligible_count ?? remainCount));
              dupCount = Math.max(0, removedIndices.length - invalidCount);
            } else {
              removedIndices = ineligible;
              invalidCount = ineligible.length;
              remainCount = smiles.length - invalidCount;
              if (remainCount <= 0) {
                showToast(t("clean.toast_none_eligible"), "info");
                return;
              }
            }
            if (removedIndices.length === 0) {
              state.searchBatchPreflight = res;
              renderSearchRecommendations();
              showToast(t("clean.toast_already_clean"), "info");
              return;
            }
            const summaryVars = {
              invalid: invalidCount,
              dup: dupCount,
              remain: remainCount,
            };
            state.cleanSnapshots.search = {
              text: rawText,
              summaryKey: "clean.search_done",
              summaryVars,
            };
            const cleanedText = filterSmilesTextareaByRemovedIndices(rawText, removedIndices);
            input.value = cleanedText;
            state.searchQueryValidation = null;
            state.dismissedRecs.search = false;
            updateSearchQueryCount();
            renderCleanUndoBar("search");
            saveWorkbenchState();
            await runSearchPreflight({ rawText: cleanedText });
            const doneMsg = t("clean.search_done", summaryVars);
            showToast(doneMsg, "success", {
              announceMsg: t("clean.announce_with_undo", { summary: doneMsg }),
            });
            cleanedSearch = true;
          } catch (err) {
            showToast(err.message, "error");
          }
        },
        { busyKey: "pending.cleaning" }
      );
      if (cleanedSearch && completeRecoveryCleanAction("search")) {
        pendingCleanFocusIntents.search = null;
      } else {
        delete pendingRecoveryClean.search;
        if (pendingCleanFocusIntents.search === focusIntent && !focusIntent.consumed) {
          pendingCleanFocusIntents.search = null;
          ZaoFocus.restoreFocusFromIntent(focusIntent, {
            preferredEl: getCleanUndoButton("search"),
            container: recCard,
            fallbackEl: recCard || input,
          });
        }
      }
    });
  }

  function formatEgmofCapModeLabel(mode) {
    const key = `rec.egmof_cap_mode_${mode}`;
    const translated = t(key);
    return translated === key ? mode : translated;
  }

  function renderEgmofRecommendations() {
    const card = $("egmof-rec-card");
    if (!card) return;
    const samplerRec = state.egmofSamplerRec;
    const capRec = state.egmofCapRec?.needs_review ? state.egmofCapRec : null;
    if (state.dismissedRecs.egmof || (!samplerRec && !capRec)) {
      card.classList.add("hidden");
      return;
    }
    const ctx = samplerRec ? samplerRec.sampler.toUpperCase() : "EGMOF";
    $("egmof-rec-title").textContent = t("rec.title_ctx", { ctx });

    const bullets = [];
    if (samplerRec) {
      bullets.push({
        text: t("rec.egmof_sampler_steps", {
          sampler: samplerRec.sampler.toUpperCase(),
          steps: samplerRec.recommended_steps,
        }),
      });
    }
    if (capRec && capRec.recommended_mode) {
      const flagged = (capRec.low_confidence_count || 0) + (capRec.unknown_confidence_count || 0);
      bullets.push({
        text: t("rec.egmof_cap_warn", {
          flagged,
          total: capRec.total_linkers,
          mode: formatEgmofCapModeLabel(capRec.recommended_mode),
        }),
        warn: true,
      });
    }
    if (!bullets.length) {
      card.classList.add("hidden");
      return;
    }
    setRecBullets("egmof-rec-bullets", bullets);
    card.classList.remove("hidden");
  }

  $("egmof-sampler")?.addEventListener("change", () => {
    state.egmofSamplerRec = computeEgmofSamplerRecommendation($("egmof-sampler").value);
    state.dismissedRecs.egmof = false;
    renderEgmofRecommendations();
  });

  $("btn-apply-egmof-rec")?.addEventListener("click", () => {
    const updates = {};
    if (state.egmofSamplerRec) {
      updates["egmof-steps"] = state.egmofSamplerRec.recommended_steps;
    }
    const prevCapMode = $("egmof-cap-mode")?.value;
    if (state.egmofCapRec?.needs_review && state.egmofCapRec.recommended_mode) {
      updates["egmof-cap-mode"] = state.egmofCapRec.recommended_mode;
    }
    applyPanelRecommendations("egmof", updates, "btn-apply-egmof-rec");
    if (
      updates["egmof-cap-mode"] &&
      $("egmof-cap-mode")?.value !== prevCapMode &&
      parseMofTextarea($("egmof-mof-input")?.value || "").length > 0
    ) {
      runExtractLinkers();
    }
  });

  $("btn-dismiss-egmof-rec")?.addEventListener("click", () => {
    dismissRecommendationCard("egmof", "egmof-rec-card", "panel-egmof");
  });

  async function refreshTelemetry() {
    if (state.isShutdown || document.hidden || systemRunner.isPending()) return;
    if (!state.lastSystem) {
      return refreshSystem(false);
    }
    try {
      const outcome = await systemRunner.run(({ signal }) => apiJson("/api/system/telemetry", { signal }));
      if (outcome.stale) return;
      const data = outcome.result;
      state.lastSystem = {
        ...state.lastSystem,
        gpu: data.gpu,
        ram: data.ram,
        windows: {
          ...(state.lastSystem.windows || {}),
          ...(data.windows || {}),
        },
      };
      state.lastSystemOk = true;
      renderSystemTelemetry(state.lastSystem);
      if ($("panel-system")?.classList.contains("active")) {
        renderSystemCards(state.lastSystem);
      }
    } catch (err) {
      if (isAbortError(err)) return;
      const wasDisconnected = state.lastSystemOk === false;
      state.lastSystemOk = false;
      const msg = t("gpu.disconnected");
      setDynamicText($("pill-vram"), msg);
      if (!wasDisconnected) {
        ZAO_ANNOUNCE.alert(msg);
      }
    }
  }

  async function refreshSystem(refreshWsl = false, { preferredModelName = null, notifyError = false } = {}) {
    if (state.isShutdown || state.manualSystemRefreshPending) return;
    if (refreshWsl) state.manualSystemRefreshPending = true;
    try {
      const outcome = await systemRunner.run(({ signal }) =>
        apiJson(`/api/system?refresh_wsl=${refreshWsl ? "true" : "false"}`, { signal })
      );
      if (outcome.stale) return;
      const data = outcome.result;
      state.lastSystem = data;
      state.lastSystemOk = true;
      state.hardwareProfile = data.hardware_profile || null;
      autoApplyHardwareDefaultsIfFresh(state.hardwareProfile);
      renderSystemTelemetry(data);

      const wslOk = Boolean(data.wsl2 && data.wsl2.available);
      $("dot-wsl2").className = `dot ${wslOk ? "ok" : "warn"}`;
      const wslState = $("state-wsl2");
      if (wslState) {
        const key = wslOk ? "engine.status_ready" : "engine.status_unavailable";
        wslState.className = `engine-state ${wslOk ? "ok" : "warn"}`;
        wslState.setAttribute("data-i18n", key);
        wslState.textContent = t(key);
      }
      $("eng-btn-wsl2").disabled = !wslOk;
      if (!wslOk && state.engine === "wsl2") {
        setEngine("windows", { fromSystem: true });
      }

      const outputsSig = JSON.stringify(data.outputs || []);
      if (state.lastOutputsSig !== null && outputsSig !== state.lastOutputsSig) {
        state.librariesStale = true;
      }
      state.lastOutputsSig = outputsSig;

      renderSystemTab(data);
      if ($("panel-system")?.classList.contains("active")) {
        loadSystemModelsHealth();
        loadSystemOutputs();
        if (refreshWsl || state.librariesStale || !state.librariesLoaded) {
          loadLibraries(undefined, { loadMolecules: false });
        }
      }
      renderModelsDropdown(data.models || [], preferredModelName);
      renderEncodeRecommendations();
      renderTrainRecommendations();
      refreshAllSmartNextSteps();
    } catch (err) {
      const wasDisconnected = state.lastSystemOk === false;
      state.lastSystemOk = false;
      const msg = t("gpu.disconnected");
      setDynamicText($("pill-vram"), msg);
      if (notifyError) {
        showToast(err.message, "error");
      } else if (!wasDisconnected) {
        ZAO_ANNOUNCE.alert(msg);
      }
    } finally {
      if (refreshWsl) state.manualSystemRefreshPending = false;
    }
  }

  function renderSystemCards(data, force = false) {
    const panel = $("panel-system");
    if (!panel || !panel.classList.contains("active")) return;

    const cardsSig = JSON.stringify({
      lang: currentLang(),
      gpu: data.gpu,
      ram: data.ram,
      windows: data.windows,
      wsl2: data.wsl2,
      egmof: data.egmof,
    });
    if (!force && cardsSig === state.domSigs.systemCards) return;

    let gpuStr = t("system.gpu_none");
    if (data.gpu?.apple_mps === true) {
      gpuStr = t("gpu.mps");
    } else if (data.gpu?.available) {
      gpuStr = `${data.gpu.name} · ${data.gpu.vram_used_mib}/${data.gpu.vram_total_mib} MiB · ${t("system.driver")} ${data.gpu.driver}`;
    }
    const wslStr = data.wsl2?.available
      ? t("system.wsl_ok", { nv: data.wsl2.nvmolkit, zao: data.wsl2.zao })
      : t("system.wsl_no", { err: data.wsl2?.error ? tx(data.wsl2.error) : t("system.wsl_not_found") });
    const egStr = data.egmof?.binary_found
      ? t("system.egmof_ok", { models: data.egmof.models_ready ? t("system.egmof_models_ok") : t("system.egmof_models_no") })
      : t("system.egmof_no");

    $("system-cards-body").innerHTML = `
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_gpu"))}</span><span>${escapeHtml(gpuStr)}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_ram"))}</span><span>${escapeHtml(t("system.ram_val", { avail: data.ram.avail_gb, total: data.ram.total_gb, pct: data.ram.used_percent }))}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_local"))}</span><span>${escapeHtml(t("system.local_val", { torch: data.windows.torch, cuda: data.windows.cuda_available, loaded: data.windows.model_loaded ? t("system.yes") : t("system.no") }))}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_zao"))}</span><span>${escapeHtml(data.windows.zao ?? "—")}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_wsl"))}</span><span>${escapeHtml(wslStr)}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_egmof"))}</span><span>${escapeHtml(egStr)}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_hf"))}</span><span>${escapeHtml(data.windows.weights_cached ? t("system.hf_cached") : t("system.hf_uncached"))}</span></div>
    `;
    state.domSigs.systemCards = cardsSig;
  }

  function setSystemInlineError(elId, msg, onRetry) {
    const el = $(elId);
    if (!el) return;
    if (!msg) {
      ZaoFocus.setElementHidden(el, true, {
        fallbacks: [$("panel-system"), $("main-content")].filter(Boolean),
        container: el.closest(".card") || $("panel-system"),
      });
      el.innerHTML = "";
      return;
    }
    ZaoFocus.setElementHidden(el, false);
    el.innerHTML = "";
    const textSpan = document.createElement("span");
    textSpan.textContent = msg;
    el.appendChild(textSpan);
    if (typeof onRetry === "function") {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "btn btn-secondary btn-sm";
      retryBtn.dataset.sysRetry = elId;
      retryBtn.textContent = t("common.retry");
      retryBtn.addEventListener("click", () => {
        onRetry();
      });
      el.appendChild(retryBtn);
    }
    ZAO_ANNOUNCE.alert(msg);
  }

  function setSystemModelsLoading(loading) {
    const indicator = $("sys-models-loading");
    if (indicator) indicator.classList.toggle("hidden", !loading);
    const tbody = $("sys-models-tbody");
    if (tbody) {
      tbody.classList.toggle("is-loading", loading);
      tbody.setAttribute("aria-busy", loading ? "true" : "false");
    }
  }

  function syncSystemOutputsPagerControls() {
    const panel = $("panel-system");
    const pager = $("sys-outputs-pager");
    const info = $("sys-outputs-page-info");
    const prevBtn = $("sys-outputs-prev");
    const nextBtn = $("sys-outputs-next");
    if (!pager || !info || !prevBtn || !nextBtn) return;
    const page = state.systemOutputsPage;
    const files = page ? page.files : (state.lastSystem?.outputs || []);
    const total = page ? page.total : files.length;
    const offset = page ? page.offset : 0;
    const hasMore = page ? Boolean(page.has_more) : false;
    const busy = Boolean(state.systemOutputsPending);
    const showPager = Boolean(page && total > state.systemOutputsLimit);
    if (showPager) {
      const from = total ? offset + 1 : 0;
      const to = offset + files.length;
      info.textContent = t("system.outputs_page_info", { from, to, total });
    }
    ZaoFocus.syncPaginationControls({
      bar: pager,
      hidden: !showPager,
      prevBtn,
      nextBtn,
      prevDisabled: busy || offset <= 0,
      nextDisabled: busy || !hasMore || offset + state.systemOutputsLimit >= total,
      container: pager.closest(".card") || panel,
      fallbacks: [$("sys-outputs-search"), $("btn-open-outputs-dir"), panel, $("main-content")].filter(Boolean),
    });
  }

  function setSystemOutputsLoading(loading) {
    state.systemOutputsPending = Boolean(loading);
    const indicator = $("sys-outputs-loading");
    if (indicator) indicator.classList.toggle("hidden", !loading);
    const tbody = $("sys-outputs-tbody");
    if (tbody) {
      tbody.classList.toggle("is-loading", loading);
      tbody.setAttribute("aria-busy", loading ? "true" : "false");
    }
    syncSystemOutputsPagerControls();
  }

  async function loadSystemModelsHealth() {
    setSystemInlineError("sys-models-error", "");
    setSystemModelsLoading(true);
    let outcome;
    try {
      outcome = await systemModelsRunner.run(({ signal }) =>
        apiJson("/api/models", { signal })
      );
    } catch (err) {
      if (isAbortError(err)) return false;
      const detail = err?.message || t("common.failed");
      const msg = t("system.models_load_failed", { error: detail });
      setSystemInlineError("sys-models-error", msg, () => loadSystemModelsHealth());
      return false;
    } finally {
      if (!systemModelsRunner.isPending()) {
        setSystemModelsLoading(false);
      }
    }
    if (!outcome || outcome.stale) return false;
    const res = outcome.result;
    if (!res) return false;
    state.systemOrphanedModels = Array.isArray(res.orphaned_files) ? res.orphaned_files : [];
    if (Number.isFinite(Number(res.max_screening_models)) && Number(res.max_screening_models) > 0) {
      state.maxScreeningModels = Number(res.max_screening_models);
    }
    if (state.lastSystem && Array.isArray(res.models)) {
      state.lastSystem = { ...state.lastSystem, models: res.models };
      renderModelsDropdown(res.models);
    }
    renderSystemOrphanModelsBanner();
    if (state.lastSystem && $("panel-system")?.classList.contains("active")) {
      renderSystemTab(state.lastSystem, true);
    }
    return true;
  }

  async function loadSystemOutputs({ resetOffset = false, offset } = {}) {
    const requestedOffset = resetOffset
      ? 0
      : Number.isFinite(offset)
        ? Math.max(0, Math.floor(offset))
        : Math.max(0, state.systemOutputsOffset);
    const params = new URLSearchParams({
      offset: String(requestedOffset),
      limit: String(state.systemOutputsLimit),
      exclude_libraries: "true",
    });
    const q = (state.systemOutputsQuery || "").trim();
    if (q) params.set("q", q);
    setSystemInlineError("sys-outputs-error", "");
    const prevBtn = $("sys-outputs-prev");
    const nextBtn = $("sys-outputs-next");
    const pagerEl = $("sys-outputs-pager");
    const pagerOrigin =
      document.activeElement === prevBtn || document.activeElement === nextBtn
        ? document.activeElement
        : null;
    const pagerFocusIntent = pagerOrigin
      ? ZaoFocus.captureFocusIntent(pagerOrigin, pagerEl?.closest(".card") || $("panel-system"))
      : null;
    setSystemOutputsLoading(true);
    const activeAfterLoading = document.activeElement;
    const pagerHandoffEl =
      pagerOrigin &&
      activeAfterLoading &&
      activeAfterLoading !== pagerOrigin &&
      activeAfterLoading !== document.body &&
      activeAfterLoading !== document.documentElement
        ? activeAfterLoading
        : null;
    let outcome;
    try {
      outcome = await systemOutputsRunner.run(({ signal }) =>
        apiJson(`/api/outputs?${params.toString()}`, { signal })
      );
    } catch (err) {
      if (isAbortError(err)) return false;
      const detail = err?.message || t("common.failed");
      const msg = t("system.outputs_load_failed", { error: detail });
      setSystemInlineError("sys-outputs-error", msg, () =>
        loadSystemOutputs({ offset: requestedOffset })
      );
      return false;
    } finally {
      if (!systemOutputsRunner.isPending()) {
        setSystemOutputsLoading(false);
      }
    }
    if (!outcome || outcome.stale) return false;
    const res = outcome.result;
    if (res && Array.isArray(res.files)) {
      state.systemOutputsOffset = Number.isFinite(res.offset)
        ? Math.max(0, res.offset)
        : requestedOffset;
      state.systemOutputsPage = res;
      renderSystemOutputsTable(true);
      if (pagerFocusIntent && pagerFocusIntent.hadFocus && pagerOrigin) {
        const activeNow = document.activeElement;
        const stillOnHandoff = Boolean(pagerHandoffEl && activeNow === pagerHandoffEl);
        const activeIsBody = !activeNow || activeNow === document.body || activeNow === document.documentElement;
        if (activeIsBody || stillOnHandoff) {
          const sibling = pagerOrigin === prevBtn ? nextBtn : prevBtn;
          const target = !pagerOrigin.disabled && pagerOrigin.isConnected
            ? pagerOrigin
            : sibling && !sibling.disabled && sibling.isConnected
              ? sibling
              : null;
          if (target) {
            ZaoFocus.restoreFocusFromIntent(pagerFocusIntent, {
              preferredEl: target,
              container: pagerEl?.closest(".card") || $("panel-system"),
              fallbackEl: $("sys-outputs-search") || $("panel-system"),
              force: true,
            });
          }
        }
      }
      return true;
    }
    return false;
  }

  function renderSystemOrphanModelsBanner() {
    const el = $("sys-models-orphans");
    if (!el) return;
    const orphans = state.systemOrphanedModels || [];
    if (!orphans.length) {
      ZaoFocus.setElementHidden(el, true, {
        fallbacks: [$("btn-open-models-dir"), $("panel-system"), $("main-content")].filter(Boolean),
        container: el.closest(".card") || $("panel-system"),
      });
      el.innerHTML = "";
      return;
    }
    ZaoFocus.setElementHidden(el, false);
    const chips = orphans
      .map(
        (o) => `<span class="sys-orphan-chip"><span>${escapeHtml(o.name)}</span><button type="button" class="btn btn-danger-outline btn-sm" data-clean-orphan="${escapeHtml(o.stem)}" data-orphan-file="${escapeHtml(o.name)}">${escapeHtml(t("system.clean_orphan_btn"))}</button></span>`
      )
      .join("");
    el.innerHTML = `<span>${escapeHtml(t("system.orphans_warning", { n: orphans.length }))}</span>${chips}`;
  }

  function renderModelHealthBadge(m) {
    const sig = m.signature_status || (m.has_sig === false ? "missing_sig" : "valid");
    let cls = "badge-ok";
    let label = t("system.sig_valid");
    if (sig === "missing_sig") {
      cls = "badge-warn";
      label = t("system.sig_missing");
    } else if (sig === "invalid_sig") {
      cls = "badge-err";
      label = t("system.sig_invalid");
    }
    const extra = m.has_meta === false
      ? `<div class="sys-submeta">${escapeHtml(t("system.warn_missing_meta"))}</div>`
      : "";
    return `<span class="sys-health-badge ${cls}">${escapeHtml(label)}</span>${extra}`;
  }

  function renderModelProvenanceCell(m) {
    const parts = [];
    if (m.source_dataset) {
      parts.push(`<span>${escapeHtml(t("system.prov_dataset", { name: m.source_dataset }))}</span>`);
    }
    if (m.library_stem) {
      parts.push(`<span>${escapeHtml(t("system.prov_library", { name: m.library_stem }))}</span>`);
    }
    if (m.job_id) {
      parts.push(
        `<button type="button" class="sys-prov-link" data-jump-job-id="${escapeHtml(m.job_id)}">${escapeHtml(t("system.prov_job", { id: m.job_id }))}</button>`
      );
    }
    if (!parts.length) {
      return `<span class="muted-text">${escapeHtml(t("system.prov_none"))}</span>`;
    }
    return `<div class="sys-prov-list">${parts.join("")}</div>`;
  }

  function renderSystemLibrariesTable(force = false) {
    const panel = $("panel-system");
    const tbody = $("sys-libraries-tbody");
    if (!panel || !panel.classList.contains("active") || !tbody) return;
    const lang = currentLang();
    const libs = state.libraries || [];
    const sig = JSON.stringify({ lang, libs });
    if (!force && sig === state.domSigs.systemLibraries) return;
    tbody.innerHTML = libs.length
      ? libs
          .map((lib) => {
            const health = lib.health || (lib.usable ? "healthy" : "invalid");
            let badgeCls = "badge-ok";
            let badgeText = t("system.lib_healthy");
            if (health === "unpaired_npy") {
              badgeCls = "badge-warn";
              badgeText = t("system.lib_unpaired_npy");
            } else if (health === "orphaned_csv") {
              badgeCls = "badge-warn";
              badgeText = t("system.lib_orphaned_csv");
            } else if (health !== "healthy") {
              badgeCls = "badge-err";
              badgeText = t("system.lib_invalid");
            }
            const filesMeta = [lib.npy_name, lib.csv_name].filter(Boolean).join(" + ");
            const shapeTxt =
              lib.n_molecules != null && lib.dim != null
                ? t("system.lib_shape_val", { n: lib.n_molecules, dim: lib.dim })
                : lib.n_molecules != null
                  ? String(lib.n_molecules)
                  : "—";
            const actionBtns = [];
            if (lib.usable) {
              actionBtns.push(
                `<button type="button" class="btn btn-primary btn-sm" data-library="${escapeHtml(lib.stem)}" data-handoff="search">${escapeHtml(t("system.open_in_search"))}</button>`,
                `<button type="button" class="btn btn-secondary btn-sm" data-library="${escapeHtml(lib.stem)}" data-handoff="cluster">${escapeHtml(t("system.open_in_cluster"))}</button>`
              );
            }
            actionBtns.push(
              `<button type="button" class="btn btn-secondary btn-sm" data-rename-library="${escapeHtml(lib.stem)}">${escapeHtml(t("system.rename_btn"))}</button>`,
              `<button type="button" class="btn btn-danger-outline btn-sm" data-delete-library="${escapeHtml(lib.stem)}">${escapeHtml(t("system.delete_btn"))}</button>`
            );
            if (lib.npy_name) {
              actionBtns.push(
                `<a class="btn btn-secondary btn-sm" href="/api/download/outputs/${encodeURIComponent(lib.npy_name)}" download>${escapeHtml(t("common.download"))}</a>`
              );
            }
            const reasonHtml = !lib.usable && lib.reason
              ? `<div class="sys-submeta">${escapeHtml(tx(lib.reason))}</div>`
              : "";
            return `<tr>
              <td><strong>${escapeHtml(lib.stem)}</strong><div class="sys-submeta mono-cell">${escapeHtml(filesMeta)}</div></td>
              <td><div>${escapeHtml(shapeTxt)}</div><div class="sys-submeta">${escapeHtml(`${lib.size_kb ?? 0} KB · ${lib.mtime || ""}`)}</div></td>
              <td><span class="sys-health-badge ${badgeCls}">${escapeHtml(badgeText)}</span>${reasonHtml}</td>
              <td><div class="table-actions">${actionBtns.join("")}</div></td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="4" class="muted-text">${escapeHtml(t("system.no_libraries"))}</td></tr>`;
    state.domSigs.systemLibraries = sig;
  }

  function renderSystemOutputsTable(force = false) {
    const panel = $("panel-system");
    const tbody = $("sys-outputs-tbody");
    if (!panel || !panel.classList.contains("active") || !tbody) return;
    const lang = currentLang();
    const page = state.systemOutputsPage;
    const files = page ? page.files : (state.lastSystem?.outputs || []);
    const total = page ? page.total : files.length;
    const offset = page ? page.offset : 0;
    const hasMore = page ? Boolean(page.has_more) : false;
    const outputsSig = JSON.stringify({ lang, files, total, offset, hasMore });
    if (!force && outputsSig === state.domSigs.systemOutputs) return;

    tbody.innerHTML = files.length
      ? files
          .map((f) => {
            const name = String(f.name || "");
            return `<tr>
            <td class="mono-cell">${escapeHtml(name)}</td>
            <td>${f.size_kb} KB</td>
            <td>${escapeHtml(f.mtime)}</td>
            <td><div class="table-actions"><a class="btn btn-secondary btn-sm" href="/api/download/outputs/${encodeURIComponent(name)}" download>${escapeHtml(t("common.download"))}</a></div></td>
          </tr>`;
          })
          .join("")
      : `<tr><td colspan="4" class="muted-text">${escapeHtml(t("system.no_outputs"))}</td></tr>`;

    const pager = $("sys-outputs-pager");
    const info = $("sys-outputs-page-info");
    const prevBtn = $("sys-outputs-prev");
    const nextBtn = $("sys-outputs-next");
    if (pager && info && prevBtn && nextBtn) {
      const busy = Boolean(state.systemOutputsPending);
      const showPager = Boolean(page && total > state.systemOutputsLimit);
      if (showPager) {
        const from = total ? offset + 1 : 0;
        const to = offset + files.length;
        info.textContent = t("system.outputs_page_info", { from, to, total });
      }
      ZaoFocus.syncPaginationControls({
        bar: pager,
        hidden: !showPager,
        prevBtn,
        nextBtn,
        prevDisabled: busy || offset <= 0,
        nextDisabled: busy || !hasMore || offset + state.systemOutputsLimit >= total,
        container: pager.closest(".card") || panel,
        fallbacks: [$("sys-outputs-search"), $("btn-open-outputs-dir"), panel, $("main-content")].filter(Boolean),
      });
    }
    state.domSigs.systemOutputs = outputsSig;
  }

  function renderSystemTab(data, force = false) {
    const panel = $("panel-system");
    if (!panel || !panel.classList.contains("active")) return;

    renderSystemCards(data, force);
    renderSystemOrphanModelsBanner();

    const lang = currentLang();
    const models = data.models || [];
    const modelsSig = JSON.stringify({ lang, models });
    if (force || modelsSig !== state.domSigs.systemModels) {
      $("sys-models-tbody").innerHTML = models.length
        ? models
            .map((m) => {
              const metricTxt = Object.entries(m.metrics || {})
                .map(([k, v]) => `${k}=${v}`)
                .join(", ") || "-";
              const subParts = [];
              if (m.n_samples !== null && m.n_samples !== undefined) {
                subParts.push(t("system.model_samples", { n: m.n_samples }));
              }
              if (m.size_kb !== null && m.size_kb !== undefined) {
                subParts.push(`${m.size_kb} KB`);
              }
              if (m.created_at) {
                subParts.push(m.created_at);
              }
              const taskTxt = m.task_type || "—";
              const engTxt = m.engine ? engineLabel(m.engine) : "";
              return `<tr>
              <td><strong>${escapeHtml(m.name)}</strong>${subParts.length ? `<div class="sys-submeta">${escapeHtml(subParts.join(" · "))}</div>` : ""}</td>
              <td><div>${escapeHtml(taskTxt)}</div>${engTxt ? `<div class="sys-submeta"><code>${escapeHtml(engTxt)}</code></div>` : ""}</td>
              <td class="mono-cell">${escapeHtml(metricTxt)}</td>
              <td>${renderModelProvenanceCell(m)}</td>
              <td>${renderModelHealthBadge(m)}</td>
              <td><div class="table-actions"><button type="button" class="btn btn-primary btn-sm" data-model-name="${escapeHtml(m.name)}">${escapeHtml(t("system.use_in_predict"))}</button><button type="button" class="btn btn-secondary btn-sm" data-rename-model="${escapeHtml(m.name)}">${escapeHtml(t("system.rename_btn"))}</button><button type="button" class="btn btn-danger-outline btn-sm" data-delete-model="${escapeHtml(m.name)}">${escapeHtml(t("system.delete_btn"))}</button><a class="btn btn-secondary btn-sm" href="/api/download/models/${encodeURIComponent(m.filename)}" download>${escapeHtml(t("common.download"))}</a></div></td>
            </tr>`;
            })
            .join("")
        : `<tr><td colspan="6" class="muted-text">${escapeHtml(t("system.no_models"))}</td></tr>`;
      state.domSigs.systemModels = modelsSig;
    }

    renderSystemLibrariesTable(force);
    renderSystemOutputsTable(force);
  }

  let activeAssetDialogConfig = null;

  function clearAssetActionError() {
    const input = $("asset-action-input");
    const errEl = $("asset-action-error");
    if (input) clearFieldError(input);
    if (errEl) {
      errEl.classList.add("hidden");
      errEl.textContent = "";
    }
  }

  function closeAssetActionDialog({ preferredEl = null, afterDelete = false } = {}) {
    const cfg = activeAssetDialogConfig;
    activeAssetDialogConfig = null;
    clearAssetActionError();
    const dlg = $("asset-action-dialog");
    if (dlg?.open) dlg.close();
    if (!cfg) return;
    const fallbackEl = cfg.fallbackEl || $("btn-refresh-system") || $("panel-system");
    if (afterDelete && cfg.containerEl) {
      if (cfg.focusIntent) cfg.focusIntent.consumed = true;
      ZaoFocus.restoreFocusAfterRemoval(cfg.containerEl, cfg.rowIndex, fallbackEl, {
        itemSelector: "tr:has(button)",
        controlSelectors: cfg.deleteControlSelectors || ["button"],
      });
      return;
    }
    if (cfg.focusIntent) {
      ZaoFocus.restoreFocusFromIntent(cfg.focusIntent, {
        preferredEl: preferredEl || cfg.triggerEl,
        container: cfg.containerEl,
        fallbackEl,
        force: true,
      });
    } else if (preferredEl) {
      ZaoFocus.focusProgrammatic(preferredEl);
    } else if (fallbackEl) {
      ZaoFocus.focusProgrammatic(fallbackEl);
    }
  }

  function openAssetActionDialog(config) {
    const dlg = $("asset-action-dialog");
    if (!dlg) return;
    const triggerEl = config.triggerEl || document.activeElement || null;
    const containerEl = config.containerEl || null;
    const triggerRow = triggerEl?.closest?.("tr") || null;
    const rows = containerEl ? Array.from(containerEl.querySelectorAll("tr")) : [];
    const rowIndex = triggerRow ? rows.indexOf(triggerRow) : 0;
    const focusIntent = ZaoFocus.captureFocusIntent(triggerEl, containerEl);
    activeAssetDialogConfig = {
      ...config,
      triggerEl,
      containerEl,
      rowIndex: rowIndex >= 0 ? rowIndex : 0,
      focusIntent,
    };
    $("asset-action-title").textContent = config.title;
    $("asset-action-desc").textContent = config.desc;
    const inputWrap = $("asset-action-input-wrap");
    const input = $("asset-action-input");
    const confirmBtn = $("asset-action-confirm");
    clearAssetActionError();
    if (config.mode === "rename") {
      inputWrap.classList.remove("hidden");
      input.value = config.initialValue || "";
      confirmBtn.className = "btn btn-primary";
      confirmBtn.textContent = t("system.rename_btn");
    } else {
      inputWrap.classList.add("hidden");
      input.value = "";
      confirmBtn.className = "btn btn-danger-outline";
      confirmBtn.textContent = t("system.delete_btn");
    }
    ZaoFocus.setControlDisabled(confirmBtn, false);
    dlg.showModal();
    if (config.mode === "rename") {
      input.focus();
      input.select();
    } else {
      confirmBtn.focus();
    }
  }

  $("asset-action-close")?.addEventListener("click", () => closeAssetActionDialog());
  $("asset-action-cancel")?.addEventListener("click", () => closeAssetActionDialog());
  $("asset-action-dialog")?.addEventListener("cancel", (e) => {
    e.preventDefault();
    closeAssetActionDialog();
  });
  $("asset-action-input")?.addEventListener("input", () => {
    clearAssetActionError();
  });

  $("asset-action-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const cfg = activeAssetDialogConfig;
    if (!cfg) return;
    const dlg = $("asset-action-dialog");
    const errEl = $("asset-action-error");
    const confirmBtn = $("asset-action-confirm");
    const input = $("asset-action-input");
    clearAssetActionError();

    let value = "";
    if (cfg.mode === "rename") {
      value = (input.value || "").trim();
      if (!value) {
        const msg = t("system.err_empty_name");
        errEl.textContent = msg;
        errEl.classList.remove("hidden");
        setFieldError(input, msg, { errorEl: errEl, announce: false });
        return;
      }
    }

    ZaoFocus.setControlDisabled(confirmBtn, true, {
      container: dlg,
      fallbacks: [$("asset-action-cancel"), $("asset-action-close")],
    });
    try {
      const result = await cfg.onConfirm(value);
      closeAssetActionDialog({
        preferredEl: result?.preferredEl || null,
        afterDelete: cfg.mode === "delete",
      });
    } catch (err) {
      const msg = err?.message || t("common.job_failed");
      errEl.textContent = msg;
      errEl.classList.remove("hidden");
      ZaoFocus.setControlDisabled(confirmBtn, false);
      if (cfg.mode === "rename") {
        setFieldError(input, msg, { errorEl: errEl, announce: false });
      }
    }
  });

  async function afterAssetMutation({ preferredModelName = null, refreshLibs = false } = {}) {
    state.librariesStale = true;
    await refreshSystem(false, { preferredModelName });
    if (refreshLibs) {
      await loadLibraries(undefined, { loadMolecules: activePanelId() === "panel-search" });
    }
    await loadSystemOutputs();
  }

  $("sys-models-orphans")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-clean-orphan]");
    if (!btn) return;
    const stem = btn.dataset.cleanOrphan;
    const fileName = btn.dataset.orphanFile || stem;
    if (!stem) return;
    const orphansEl = $("sys-models-orphans");
    ZaoFocus.preserveFocusAcrossUpdate(
      () => runPendingAction(btn,
        async () => {
          try {
            await apiJson(`/api/models/${encodeURIComponent(stem)}`, { method: "DELETE" });
            const msg = t("system.toast_orphan_deleted", { name: fileName });
            showToast(msg);
            ZAO_ANNOUNCE.status(msg);
            await loadSystemModelsHealth();
          } catch (err) {
            showToast(err?.message || t("common.job_failed"), "error");
          }
        },
        { busyKey: "pending.deleting", idleKey: "system.clean_orphan_btn" }
      ),
      {
        triggerEl: btn,
        container: orphansEl,
        fallbackEl: $("btn-open-models-dir") || $("panel-system") || $("main-content"),
      }
    );
  });

  $("sys-models-tbody")?.addEventListener("click", (e) => {
    const jumpBtn = e.target.closest("button[data-jump-job-id]");
    if (jumpBtn) {
      const jobId = jumpBtn.dataset.jumpJobId;
      if (jobId) {
        clearTimeout(historySearchTimer);
        historySearchTimer = null;
        const searchInput = $("history-search");
        if (searchInput) searchInput.value = jobId;
        state.historyOffset = 0;
        state.historyKind = "";
        const statusEl = $("history-status");
        if (statusEl) statusEl.value = "";
        activateTab("tab-btn-history", { focusTarget: "panel", skipLazyLoad: true });
        refreshQueue();
        loadHistory();
      }
      return;
    }
    const renameBtn = e.target.closest("button[data-rename-model]");
    if (renameBtn) {
      const name = renameBtn.dataset.renameModel;
      if (!name) return;
      openAssetActionDialog({
        mode: "rename",
        title: t("system.rename_model_title"),
        desc: t("system.rename_model_desc", { name }),
        initialValue: name,
        triggerEl: renameBtn,
        containerEl: $("sys-models-tbody"),
        fallbackEl: $("btn-open-models-dir") || $("btn-refresh-system") || $("panel-system"),
        onConfirm: async (newName) => {
          const res = await apiJson(`/api/models/${encodeURIComponent(name)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ new_name: newName }),
          });
          const finalName = res.new_name || newName;
          const msg = t("system.toast_model_renamed", { name: finalName });
          showToast(msg);
          ZAO_ANNOUNCE.status(msg);
          await afterAssetMutation({ preferredModelName: finalName });
          const preferredEl =
            Array.from($("sys-models-tbody")?.querySelectorAll("button[data-rename-model]") || []).find(
              (b) => b.dataset.renameModel === finalName
            ) || null;
          return { preferredEl };
        },
      });
      return;
    }
    const deleteBtn = e.target.closest("button[data-delete-model]");
    if (deleteBtn) {
      const name = deleteBtn.dataset.deleteModel;
      if (!name) return;
      openAssetActionDialog({
        mode: "delete",
        title: t("system.delete_model_title"),
        desc: t("system.delete_model_desc", { name }),
        triggerEl: deleteBtn,
        containerEl: $("sys-models-tbody"),
        fallbackEl: $("btn-open-models-dir") || $("btn-refresh-system") || $("panel-system"),
        deleteControlSelectors: ["button[data-delete-model]", "button"],
        onConfirm: async () => {
          await apiJson(`/api/models/${encodeURIComponent(name)}`, { method: "DELETE" });
          const msg = t("system.toast_model_deleted", { name });
          showToast(msg);
          ZAO_ANNOUNCE.status(msg);
          await afterAssetMutation();
        },
      });
      return;
    }
    const btn = e.target.closest("button[data-model-name]");
    if (!btn) return;
    const modelName = btn.dataset.modelName;
    if (modelName) {
      handoffToPanel("predict", { modelName, focusInput: true });
    }
  });

  $("sys-libraries-tbody")?.addEventListener("click", (e) => {
    const renameBtn = e.target.closest("button[data-rename-library]");
    if (renameBtn) {
      const stem = renameBtn.dataset.renameLibrary;
      if (!stem) return;
      openAssetActionDialog({
        mode: "rename",
        title: t("system.rename_lib_title"),
        desc: t("system.rename_lib_desc", { name: stem }),
        initialValue: stem,
        triggerEl: renameBtn,
        containerEl: $("sys-libraries-tbody"),
        fallbackEl: $("btn-refresh-sys-libraries") || $("btn-refresh-system") || $("panel-system"),
        onConfirm: async (newName) => {
          const res = await apiJson(`/api/libraries/${encodeURIComponent(stem)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ new_name: newName }),
          });
          const finalStem = res.new_stem || newName;
          const msg = t("system.toast_lib_renamed", { name: finalStem });
          showToast(msg);
          ZAO_ANNOUNCE.status(msg);
          await afterAssetMutation({ refreshLibs: true });
          const preferredEl =
            Array.from($("sys-libraries-tbody")?.querySelectorAll("button[data-rename-library]") || []).find(
              (b) => b.dataset.renameLibrary === finalStem
            ) || null;
          return { preferredEl };
        },
      });
      return;
    }
    const deleteBtn = e.target.closest("button[data-delete-library]");
    if (deleteBtn) {
      const stem = deleteBtn.dataset.deleteLibrary;
      if (!stem) return;
      openAssetActionDialog({
        mode: "delete",
        title: t("system.delete_lib_title"),
        desc: t("system.delete_lib_desc", { name: stem }),
        triggerEl: deleteBtn,
        containerEl: $("sys-libraries-tbody"),
        fallbackEl: $("btn-refresh-sys-libraries") || $("btn-refresh-system") || $("panel-system"),
        deleteControlSelectors: ["button[data-delete-library]", "button"],
        onConfirm: async () => {
          await apiJson(`/api/libraries/${encodeURIComponent(stem)}`, { method: "DELETE" });
          const msg = t("system.toast_lib_deleted", { name: stem });
          showToast(msg);
          ZAO_ANNOUNCE.status(msg);
          await afterAssetMutation({ refreshLibs: true });
        },
      });
      return;
    }
    const btn = e.target.closest("button[data-library]");
    if (!btn) return;
    const library = btn.dataset.library;
    const target = btn.dataset.handoff;
    if (library && (target === "search" || target === "cluster")) {
      handoffToPanel(target, { library });
    }
  });

  $("sys-outputs-tbody")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-library]");
    if (!btn) return;
    const library = btn.dataset.library;
    const target = btn.dataset.handoff;
    if (library && (target === "search" || target === "cluster")) {
      handoffToPanel(target, { library });
    }
  });

  $("btn-refresh-sys-libraries")?.addEventListener("click", () =>
    runPendingAction(
      $("btn-refresh-sys-libraries"),
      () => loadLibraries(undefined, { loadMolecules: false }),
      { busyKey: "pending.refreshing" }
    )
  );

  $("sys-outputs-search")?.addEventListener("input", (e) => {
    state.systemOutputsQuery = e.target.value || "";
    clearTimeout(state.systemOutputsTimer);
    state.systemOutputsTimer = setTimeout(() => {
      loadSystemOutputs({ resetOffset: true });
    }, 180);
  });

  $("sys-outputs-prev")?.addEventListener("click", () => {
    if (systemOutputsRunner.isPending() || state.systemOutputsPending) return;
    if (state.systemOutputsOffset <= 0) return;
    const nextOffset = Math.max(0, state.systemOutputsOffset - state.systemOutputsLimit);
    loadSystemOutputs({ offset: nextOffset });
  });

  $("sys-outputs-next")?.addEventListener("click", () => {
    if (systemOutputsRunner.isPending() || state.systemOutputsPending) return;
    const total = Number.isFinite(state.systemOutputsPage?.total)
      ? state.systemOutputsPage.total
      : 0;
    const nextOffset = state.systemOutputsOffset + state.systemOutputsLimit;
    if (nextOffset < total) {
      loadSystemOutputs({ offset: nextOffset });
    }
  });

  function formatModelPrimaryScore(m) {
    const metrics = m?.metrics || {};
    const metricEntries = Object.entries(metrics).filter(([, v]) => v !== null && v !== undefined);
    if (metricEntries.length) {
      const [k, v] = metricEntries[0];
      return `${k.toUpperCase()} ${typeof v === "number" ? v.toFixed(3).replace(/\.?0+$/, "") : v}`;
    }
    const cvEntries = Object.entries(m?.cv_scores || {}).filter(([, v]) => v !== null && v !== undefined);
    if (cvEntries.length) {
      const [k, v] = cvEntries[0];
      return `CV ${k} ${typeof v === "number" ? v.toFixed(3).replace(/\.?0+$/, "") : v}`;
    }
    return "";
  }

  function reconcilePredictPreflightForModelChange(prevModel, nextModel) {
    if (nextModel === prevModel) return;
    const { smiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
    if (!smiles.length) return;
    if (activePanelId() === "panel-train") {
      const sig = JSON.stringify({ modelName: nextModel || null, smiles });
      if (state.predictPreflightSig !== sig) {
        dirtyTabs.preflight.delete("panel-train");
        schedulePredictPreflight(0);
      }
    } else {
      dirtyTabs.preflight.add("panel-train");
    }
  }

  function renderModelsDropdown(models, preferredName = null, force = false) {
    state.savedModels = Array.isArray(models) ? models : [];
    const sel = $("pred-model-select");
    const prev = sel.value;
    state.modelsByName = Object.fromEntries((models || []).map((m) => [m.name, m]));
    renderTrainModelNameCollisionHint();
    renderTrainRecommendations();
    const matchMap = getPredictModelMatchMap();
    const orderedModels = getOrderedSavedModels();
    const sig = JSON.stringify({
      lang: currentLang(),
      matchSig: state.predictModelMatchSig || null,
      models: orderedModels.map((m) => [
        m.name,
        m.task_type,
        m.engine,
        m.n_samples ?? null,
        m.mw_min ?? null,
        m.mw_max ?? null,
        m.generic_scaffold_count ?? null,
        m.cv_scores || null,
        m.metrics,
        m.blocks,
      ]),
    });
    if (!force && sig === state.domSigs.modelsDropdown) {
      if (preferredName && state.savedModels.some((m) => m.name === preferredName)) {
        sel.value = preferredName;
      }
      renderMultiModelPicker();
      renderPredictModelSummary();
      reconcilePredictPreflightForModelChange(prev, sel.value);
      return;
    }

    if (!state.savedModels.length) {
      sel.innerHTML = `<option value="">${escapeHtml(t("predict.no_models"))}</option>`;
      state.domSigs.modelsDropdown = sig;
      renderMultiModelPicker();
      renderPredictModelSummary();
      reconcilePredictPreflightForModelChange(prev, sel.value);
      return;
    }
    sel.innerHTML = orderedModels
      .map((m) => {
        const metaParts = [m.task_type, engineLabel(m.engine)];
        if (m.n_samples !== null && m.n_samples !== undefined) metaParts.push(`N=${m.n_samples}`);
        const score = formatModelPrimaryScore(m);
        if (score) metaParts.push(score);
        const matchInfo = matchMap ? matchMap[m.name] : null;
        const compatPrefix = matchInfo ? `[${formatModelCompatLabel(matchInfo)}] ` : "";
        return `<option value="${escapeHtml(m.name)}">${escapeHtml(compatPrefix)}${escapeHtml(m.name)} (${escapeHtml(metaParts.join(" · "))})</option>`;
      })
      .join("");
    const targetModel =
      preferredName && state.savedModels.some((m) => m.name === preferredName)
        ? preferredName
        : prev || state.savedPredModel;
    if (targetModel && state.savedModels.some((m) => m.name === targetModel)) {
      sel.value = targetModel;
    }
    if (sel.value) clearFieldError(sel);
    state.domSigs.modelsDropdown = sig;
    state.savedPredModel = null;
    renderMultiModelPicker();
    renderPredictModelSummary();
    reconcilePredictPreflightForModelChange(prev, sel.value);
  }


  $("btn-unload-vram").addEventListener("click", () =>
    runPendingAction(
      $("btn-unload-vram"),
      async () => {
        try {
          const res = await apiJson("/api/unload", { method: "POST" });
          showToast(res.was_loaded ? t("toast.unloaded") : t("toast.no_model_loaded"));
          refreshSystem();
        } catch (err) {
          showToast(err.message, "error");
        }
      },
      { busyKey: "pending.unloading" }
    )
  );

  $("btn-shutdown").addEventListener("click", () => {
    if (!confirm(t("confirm.shutdown"))) return;
    return runPendingAction(
      $("btn-shutdown"),
      async () => {
        try {
          await apiJson("/api/shutdown", { method: "POST" });
          state.isShutdown = true;
          stopPolling();
          systemRunner.abort();
          document.removeEventListener("visibilitychange", handleVisibilityChange);
          document.body.innerHTML = `
            <main class="shutdown-screen">
              <div class="card">
                <h2 id="shutdown-heading" tabindex="-1">${escapeHtml(t("shutdown.title"))}</h2>
                <p>${escapeHtml(t("shutdown.desc"))}</p>
              </div>
            </main>`;
          ZaoFocus.focusProgrammatic($("shutdown-heading"));
        } catch (err) {
          showToast(err.message, "error");
        }
      },
      { busyKey: "pending.shutting_down" }
    );
  });

  function openFolderAction(folder, controlEl) {
    return runPendingAction(
      controlEl,
      async () => {
        try {
          await apiJson("/api/open-folder", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ folder }),
          });
        } catch (err) {
          if (!isAbortError(err)) {
            showToast(err.message, "error");
          }
        }
      },
      { busyKey: "pending.opening" }
    );
  }

  async function resetSessionDrafts() {
    clearTimeout(state.saveTimer);
    state.saveTimer = null;
    clearTimeout(state.inspectTimer);
    state.inspectTimer = null;
    clearTimeout(state.predictPreflightTimer);
    state.predictPreflightTimer = null;
    clearTimeout(state.scaffoldPreflightTimer);
    state.scaffoldPreflightTimer = null;
    clearTimeout(predLibMatchTimer);
    predLibMatchTimer = null;

    try {
      localStorage.removeItem(STATE_STORAGE_KEY);
      state.storageAvailable = true;
    } catch (_) {
      state.storageAvailable = false;
    }
    inspectRunner.abort();
    trainPreflightRunner.abort();
    dirtyTabs.preflight.clear();
    clearTimeout(state.inspectTimer);
    clearTimeout(state.predictPreflightTimer);
    clearTimeout(state.scaffoldPreflightTimer);
    cancelTrainAutoMatch();
    cancelPredictAutoMatch();
    predictHandoffSeq += 1;
    state.trainLibrarySuggestion = state.predictLibrarySuggestion = null;
    state.manualLibraryLock = { train: null, predict: null };
    state.dismissedLibrarySuggestions = { train: null, predict: null };
    await clearAllSnapshots();
    state.workflowChain = null;
    renderWorkflowChainBanner();

    state.hasSavedSession = false;
    state.draftInputsOmitted = false;
    state.snapshotOmittedKeys.clear();
    state.spilledTextareaIds.clear();
    state.pendingSpilledTextareas.clear();
    spilledTextareaValues.clear();
    state.savedPredModel = null;
    state.savedTrainLibrary = null;
    state.savedPredictLibrary = null;
    state.savedSearchLibrary = null;
    state.savedClusterLibrary = null;
    state.savedSearchQueryIndex = null;

    PERSISTED_TEXTAREA_IDS.forEach((id) => {
      const el = $(id);
      if (el) el.value = "";
    });
    PERSISTED_VALUE_IDS.forEach((id) => {
      const el = $(id);
      if (!el) return;
      if (el.tagName === "SELECT") {
        const defaultOpt = Array.from(el.options).find((opt) => opt.defaultSelected);
        el.value = defaultOpt ? defaultOpt.value : (el.options[0]?.value ?? "");
      } else {
        el.value = el.defaultValue ?? "";
      }
    });
    PERSISTED_CHECK_IDS.forEach((id) => {
      const el = $(id);
      if (el) el.checked = Boolean(el.defaultChecked);
    });

    // Drop in-memory column mappings too. Otherwise retyping a SMILES after
    // clearing the session can silently reattach its previous holdout label.
    for (const importer of [encodeImporter, predictImporter, scaffoldImporter]) importer.reset();
    renderPredictHoldoutBadge();
    state.trainCsvData = null;
    state.trainDataset = null;
    state.trainDatasetCleaned = false;
    state.wavelensSnapshot = null;
    syncLens();
    state.trainCsvFileName = null;
    state.trainTargetProfile = null;
    state.lastTrainDatasetInfo = null;
    $("train-csv-mapper")?.classList.add("hidden");
    const trainStatusEl = $("train-dataset-status");
    if (trainStatusEl) {
      trainStatusEl.textContent = t("train.no_dataset");
      trainStatusEl.dataset.i18n = "train.no_dataset";
    }
    syncRecipeButtons();
    $("tr-task-autodetect")?.classList.add("hidden");

    state.lastInspect = null;
    state.trainPreflight = null;
    state.trainPreflightLoading = false;
    state.trainPreflightError = null;
    state.predictPreflight = null;
    state.predictPreflightLoading = false;
    state.predictPreflightError = null;
    state.predictPreflightSig = null;
    predictPreflightRunner.abort();
    predictPreflightInFlight = null;
    predictPreflightInFlightSig = null;
    state.scaffoldPreflight = null;
    state.scaffoldPreflightLoading = false;
    state.scaffoldPreflightError = null;
    scaffoldPreflightRunner.abort();
    state.searchQueryValidation = null;
    clearSearchBatchPreflight({ render: false });
    searchImporter.reset();
    clearAllCleanUndos();
    Object.keys(state.dismissedRecs).forEach((k) => {
      state.dismissedRecs[k] = false;
    });
    Object.values(state.dirtyFields).forEach((set) => set.clear());

    syncScaffoldParamBounds();
    updateScaffoldParamLabel();
    syncTrainScoringOptions({ notify: false, persist: false });
    updateSearchMinScoreVal();
    updateSearchQueryCount();
    renderEncodeRecommendations();
    renderTrainRecommendations();
    renderPredictRecommendations();
    renderScaffoldRecommendations();
    renderSearchRecommendations();
    updateTrainLibraryMatch();
    updatePredictLibraryMatch();

    state.sessionJustReset = true;
    updateSessionStatusIndicator();
    showToast(t("session.reset"));
  }

  $("btn-reset-session")?.addEventListener("click", () => {
    if (!confirm(t("confirm.reset_session"))) return;
    runPendingAction($("btn-reset-session"), () => resetSessionDrafts(), {
      busyKey: "pending.clearing",
    });
  });

  $("btn-open-outputs").addEventListener("click", () => openFolderAction("outputs", $("btn-open-outputs")));
  $("btn-open-outputs-dir").addEventListener("click", () => openFolderAction("outputs", $("btn-open-outputs-dir")));
  $("btn-open-models-dir").addEventListener("click", () => openFolderAction("models", $("btn-open-models-dir")));
  $("btn-refresh-system").addEventListener("click", () =>
    runPendingAction($("btn-refresh-system"), () => refreshSystem(true, { notifyError: true }), {
      busyKey: "pending.refreshing",
    })
  );
  $("btn-refresh-models").addEventListener("click", () =>
    runPendingAction($("btn-refresh-models"), () => refreshSystem(false, { notifyError: true }), {
      busyKey: "pending.refreshing",
    })
  );

  // ---------------------------------------------------------------------------
  // Polling, cancellation & reload reattach helpers
  // ---------------------------------------------------------------------------

  const ACTIVE_JOBS_KEY = "zao_active_jobs";
  const POLL_BASE_MS = 600;
  const POLL_MAX_RETRIES = 6;
  const activePollers = {};
  const activeJobIds = {};
  const pendingCancellations = new Set();
  const PHASE_KEYS = new Set([
    "queued",
    "starting",
    "loading_model",
    "encoding",
    "preparing",
    "fitting",
    "evaluating",
    "saving",
    "predicting",
    "encoding_query",
    "scoring",
    "clustering",
    "picking",
    "generating",
    "extracting",
    "building_cif",
    "running_wsl",
    "done",
    "cancelled",
  ]);

  function loadStoredActiveJobs() {
    try {
      const raw = sessionStorage.getItem(ACTIVE_JOBS_KEY);
      const parsed = raw ? JSON.parse(raw) : {};
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  function saveActiveJob(slot, jobId) {
    if (!slot) return;
    activeJobIds[slot] = jobId;
    try {
      const map = loadStoredActiveJobs();
      if (jobId) map[slot] = jobId;
      else delete map[slot];
      sessionStorage.setItem(ACTIVE_JOBS_KEY, JSON.stringify(map));
    } catch {
      // sessionStorage unavailable
    }
  }

  function clearActiveJob(slot) {
    if (!slot) return;
    delete activeJobIds[slot];
    try {
      const map = loadStoredActiveJobs();
      delete map[slot];
      sessionStorage.setItem(ACTIVE_JOBS_KEY, JSON.stringify(map));
    } catch {
      // ignore
    }
  }

  function normalizeJobSlot(kind) {
    if (kind === "egmof_build_cif") return "egmof_cif";
    return kind;
  }

  function jobKindToTabBtnId(kind) {
    const slot = normalizeJobSlot(kind);
    const map = {
      encode: "tab-btn-encode",
      train: "tab-btn-train",
      predict: "tab-btn-train",
      scaffold: "tab-btn-scaffold",
      search: "tab-btn-search",
      cluster: "tab-btn-cluster",
      egmof_generate: "tab-btn-egmof",
      egmof_cif: "tab-btn-egmof",
      quantum: "tab-btn-wavelens",
    };
    return map[slot] || "tab-btn-history";
  }

  function formatPhase(phase) {
    if (!phase) return "";
    return PHASE_KEYS.has(phase) ? t(`common.phase_${phase}`) : tx(phase);
  }

  function formatProgressCaption(progress, status) {
    if (status === "queued") return t("common.phase_queued");
    if (status === "cancelling") return t("common.cancelling");
    const prog = progress || {};
    const phaseText = formatPhase(prog.phase);
    if (prog.total > 0) {
      const pct = Math.round(Number(prog.percent) || 0);
      const base = t("common.progress_count", { pct, current: prog.current || 0, total: prog.total });
      return phaseText ? `${base} · ${phaseText}` : base;
    }
    if (prog.percent > 0) {
      const pct = Math.round(Number(prog.percent));
      return phaseText ? `${pct}% · ${phaseText}` : `${pct}%`;
    }
    return phaseText;
  }

  function updateProgressUI(metaEl, barEl, textEl, job) {
    if (!metaEl || !barEl || !textEl) return;
    const prog = job.progress || {};
    const status = job.status;
    const isActive = status === "queued" || status === "running" || status === "cancelling";
    const pct = Math.max(0, Math.min(100, Number(prog.percent) || 0));
    const effectivePct = status === "done" ? 100 : pct;
    const indeterminate =
      (status === "running" || status === "cancelling") && (!prog.total || pct <= 0);
    const caption = formatProgressCaption(prog, status);
    metaEl.classList.remove("hidden");
    barEl.classList.toggle("indeterminate", indeterminate);
    barEl.style.width = `${effectivePct}%`;
    textEl.textContent = caption;
    setProgressAria(barEl, {
      percent: effectivePct,
      indeterminate,
      valuetext: caption,
    });
    if (!isActive && status === "error" && pct === 0) {
      metaEl.classList.add("hidden");
    }
  }

  function applyJobBadge(badgeEl, status, queuePos, opts = {}) {
    if (!badgeEl) return;
    badgeEl.setAttribute("data-i18n-dynamic", "true");
    if (status === "queued") {
      badgeEl.className = "badge badge-warn";
      badgeEl.textContent = queuePos > 0 ? t("common.queued_pos", { pos: queuePos }) : t("common.queued");
    } else if (status === "running") {
      badgeEl.className = "badge badge-running";
      badgeEl.textContent = opts.runningLabel || t("common.running");
    } else if (status === "cancelling") {
      badgeEl.className = "badge badge-warn";
      badgeEl.textContent = t("common.cancelling");
    } else if (status === "done") {
      badgeEl.className = "badge badge-ok";
      badgeEl.textContent = opts.doneLabel || t("common.done");
    } else if (status === "cancelled") {
      badgeEl.className = "badge badge-warn";
      badgeEl.textContent = t("common.cancelled");
    } else if (status === "error") {
      badgeEl.className = "badge badge-err";
      badgeEl.textContent = t("common.failed");
    }
  }

  const CANCEL_BUTTON_FOCUS_FALLBACKS = {
    "btn-cancel-encode": ["btn-run-encode", "encode-log-box"],
    "btn-cancel-train": ["btn-run-train", "train-log-box"],
    "btn-cancel-predict": ["btn-run-predict", "predict-log-box"],
    "btn-cancel-search": ["btn-run-search", "search-log-box"],
    "btn-cancel-cluster": ["btn-run-cluster", "cluster-log-box"],
    "btn-cancel-egmof-gen": ["btn-run-egmof-gen", "egmof-gen-log-box"],
    "btn-cancel-egmof-cif": ["btn-egmof-build-cif", "egmof-cif-log-box"],
  };

  function isCancelFallbackVisible(el) {
    if (!isElementVisibleForFocus(el)) return false;
    const panel = el.closest(".tab-panel");
    if (panel && !panel.classList.contains("active")) return false;
    return true;
  }

  function focusFallbackAfterCancelHide(btnEl) {
    const preferredIds = CANCEL_BUTTON_FOCUS_FALLBACKS[btnEl.id] || [];
    for (const id of preferredIds) {
      const candidate = $(id);
      if (isCancelFallbackVisible(candidate)) {
        candidate.focus();
        return true;
      }
    }
    const container = btnEl.closest(".card") || btnEl.closest(".tab-panel");
    if (container) {
      const fallback = container.querySelector(
        '.btn-primary:not(.hidden):not(:disabled), .log-box[tabindex="0"]:not(.hidden), button:not(.hidden):not(:disabled)'
      );
      if (isCancelFallbackVisible(fallback) && fallback !== btnEl) {
        fallback.focus();
        return true;
      }
    }
    const panel = btnEl.closest(".tab-panel");
    if (panel && panel.classList.contains("active")) {
      const fallback = panel.querySelector(
        '.btn-primary:not(.hidden):not(:disabled), .log-box[tabindex="0"]:not(.hidden), button:not(.hidden):not(:disabled)'
      );
      if (isCancelFallbackVisible(fallback) && fallback !== btnEl) {
        fallback.focus();
        return true;
      }
    }
    return false;
  }

  function setCancelButtonBusyState(btnEl, busy) {
    if (!btnEl) return;
    btnEl.disabled = false;
    if (busy) {
      btnEl.setAttribute("aria-disabled", "true");
      btnEl.setAttribute("aria-busy", "true");
      btnEl.classList.add("is-busy");
    } else {
      btnEl.removeAttribute("aria-disabled");
      btnEl.removeAttribute("aria-busy");
      btnEl.classList.remove("is-busy");
    }
  }

  async function cancelJob(jobId, btnEl) {
    if (!jobId || pendingCancellations.has(jobId)) return;
    pendingCancellations.add(jobId);
    if (btnEl) {
      setCancelButtonBusyState(btnEl, true);
      ZAO_ANNOUNCE.status(t("pending.cancelling"));
    }
    let succeeded = false;
    try {
      await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      succeeded = true;
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      pendingCancellations.delete(jobId);
      if (!succeeded && btnEl) setCancelButtonBusyState(btnEl, false);
      refreshQueue();
    }
  }

  function setPanelCancelButton(btnEl, jobId, status) {
    if (!btnEl) return;
    const show = Boolean(jobId) && (status === "queued" || status === "running" || status === "cancelling");
    const wasFocused =
      !show && Boolean(document.activeElement && (document.activeElement === btnEl || btnEl.contains(document.activeElement)));
    btnEl.classList.toggle("hidden", !show);
    const isCancelling = show && (status === "cancelling" || pendingCancellations.has(jobId));
    setCancelButtonBusyState(btnEl, isCancelling);
    btnEl.textContent = status === "cancelling" ? t("common.cancelling") : t("common.cancel_job");
    if (wasFocused) {
      focusFallbackAfterCancelHide(btnEl);
    }
  }

  function pollJob(jobId, opts) {
    const slot = opts.slot || null;
    const tabBtnId = slot ? jobKindToTabBtnId(slot) : null;
    const trackerKey = `${slot || "job"}:${jobId}`;
    if (slot && activePollers[slot]) {
      activePollers[slot].stop();
    }
    if (slot) {
      saveActiveJob(slot, jobId);
    }

    let stopped = false;
    let paused = false;
    let inFlight = false;
    let retryCount = 0;
    let timerId = null;
    let lastLogText = null;

    const handle = {
      jobId,
      pause() {
        if (stopped) return;
        paused = true;
        if (timerId !== null) {
          clearTimeout(timerId);
          timerId = null;
        }
      },
      resume() {
        if (stopped || state.isShutdown || document.hidden || !paused) return;
        paused = false;
        if (!inFlight && timerId === null) {
          tick();
        }
      },
      stop() {
        stopped = true;
        paused = false;
        if (timerId !== null) {
          clearTimeout(timerId);
          timerId = null;
        }
        allJobPollers.delete(handle);
        if (tabBtnId) {
          setTabRunning(tabBtnId, trackerKey, false);
        }
        if (slot && activePollers[slot] === handle) {
          delete activePollers[slot];
        }
      },
    };
    allJobPollers.add(handle);
    if (slot) {
      activePollers[slot] = handle;
    }
    if (tabBtnId) {
      setTabRunning(tabBtnId, trackerKey, true);
    }

    const schedule = (delayMs) => {
      if (stopped || state.isShutdown) return;
      if (document.hidden) {
        paused = true;
        return;
      }
      if (timerId !== null) {
        clearTimeout(timerId);
      }
      timerId = setTimeout(() => {
        timerId = null;
        tick();
      }, delayMs);
    };

    const notifyTabCompletion = (status) => {
      if (!tabBtnId) return;
      if (state.activeTab !== tabBtnId || document.hidden) {
        markTabUnread(tabBtnId, status);
      }
    };

    const applySnapshot = (job) => {
      if (opts.logEl && Array.isArray(job.logs) && job.logs.length > 0) {
        const nextText = job.logs.join("\n");
        if (nextText !== lastLogText) {
          lastLogText = nextText;
          opts.logEl.textContent = nextText;
          opts.logEl.scrollTop = opts.logEl.scrollHeight;
        }
      }
      if (opts.onStatus) {
        opts.onStatus(job.status, job);
      }
      applyJobBadge(opts.badgeEl, job.status, Number(job.queue_position) || 0, opts);
      updateProgressUI(opts.progressMetaEl, opts.progressBarEl, opts.progressTextEl, job);
      setPanelCancelButton(opts.cancelBtn, jobId, job.status);

      if (job.status === "done") {
        markPaletteCachesStale();
        handle.stop();
        if (slot) clearActiveJob(slot);
        notifyTabCompletion("done");
        if (!opts.skipDoneSystemRefresh) {
          refreshSystem();
        }
        refreshQueue();
        if (opts.onDone) opts.onDone(job.result, job);
        return true;
      }
      if (job.status === "error") {
        markPaletteHistoryStale();
        handle.stop();
        if (slot) clearActiveJob(slot);
        notifyTabCompletion("error");
        refreshSystem();
        refreshQueue();
        if (opts.onError) opts.onError(job.error || t("common.job_failed"), { cancelled: false, job });
        return true;
      }
      if (job.status === "cancelled") {
        markPaletteHistoryStale();
        handle.stop();
        if (slot) clearActiveJob(slot);
        refreshSystem();
        refreshQueue();
        if (opts.onError) opts.onError(job.error || t("common.job_cancelled"), { cancelled: true, job });
        return true;
      }
      return false;
    };

    const tick = async () => {
      if (stopped || state.isShutdown || inFlight) return;
      if (document.hidden) {
        paused = true;
        return;
      }
      inFlight = true;
      try {
        const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        retryCount = 0;
        if (stopped) return;
        const finished = applySnapshot(job);
        if (!finished) {
          schedule(POLL_BASE_MS);
        }
      } catch (err) {
        if (stopped) return;
        const isNotFound = err && err.status === 404;
        if (!isNotFound && retryCount < POLL_MAX_RETRIES) {
          retryCount += 1;
          const reconnectMsg = t("common.reconnecting", { n: retryCount, max: POLL_MAX_RETRIES });
          if (opts.progressTextEl) {
            opts.progressTextEl.textContent = reconnectMsg;
          }
          ZAO_ANNOUNCE.status(reconnectMsg);
          const delay = Math.min(5000, Math.round(POLL_BASE_MS * Math.pow(1.6, retryCount)));
          schedule(delay);
        } else {
          handle.stop();
          if (slot) clearActiveJob(slot);
          notifyTabCompletion("error");
          applyJobBadge(opts.badgeEl, "error", 0, opts);
          const errMsg = isNotFound
            ? t("common.poll_lost")
            : t("common.poll_failed", { msg: err?.message || t("common.job_failed") });
          if (opts.progressBarEl) {
            opts.progressBarEl.classList.remove("indeterminate");
            const currentPct =
              Number(opts.progressBarEl.getAttribute("aria-valuenow")) ||
              parseFloat(opts.progressBarEl.style.width) ||
              0;
            setProgressAria(opts.progressBarEl, {
              percent: currentPct,
              indeterminate: false,
              valuetext: errMsg,
            });
          }
          if (opts.progressMetaEl) {
            opts.progressMetaEl.classList.remove("hidden");
          }
          if (opts.progressTextEl) {
            opts.progressTextEl.textContent = errMsg;
          }
          ZAO_ANNOUNCE.alert(errMsg);
          setPanelCancelButton(opts.cancelBtn, null, "error");
          if (opts.onError) opts.onError(err?.message || t("common.job_failed"), { cancelled: false, notFound: isNotFound });
        }
      } finally {
        inFlight = false;
      }
    };

    if (opts.initialJob) {
      const finished = applySnapshot(opts.initialJob);
      if (!finished) {
        schedule(POLL_BASE_MS);
      }
    } else if (document.hidden) {
      paused = true;
    } else {
      tick();
    }
    return handle;
  }

  // ---------------------------------------------------------------------------
  // Client-Side Job Failure Recovery & Smart Artifact-Aware Next-Step Bars
  // ---------------------------------------------------------------------------
  const JOB_RECOVERY_PANELS = {
    encode: {
      bannerId: "encode-recovery-banner",
      progressWrapId: "encode-progress-card",
      statusBadgeId: "encode-status-badge",
      progressMetaId: "encode-progress-meta",
      logId: "encode-log-box",
      statusKey: "lastEncodeStatus",
      tabId: "tab-btn-encode",
      cleanPanel: "encode",
      supportsHardware: true,
      supportsEngine: true,
      retry: () => submitEncodeJob(),
      getFallbackFocus: () => $("btn-run-encode") || $("encode-log-box") || $("panel-encode"),
    },
    train: {
      bannerId: "train-recovery-banner",
      progressWrapId: "train-progress-wrap",
      statusBadgeId: "train-status-badge",
      progressMetaId: "train-progress-meta",
      logId: "train-log-box",
      statusKey: "lastTrainStatus",
      tabId: "tab-btn-train",
      cleanPanel: "train",
      supportsHardware: true,
      supportsEngine: true,
      supportsCv: true,
      retry: () => submitTrainJob(),
      getFallbackFocus: () => $("btn-run-train") || $("train-log-box") || $("panel-train"),
    },
    predict: {
      bannerId: "predict-recovery-banner",
      progressWrapId: "pred-progress-wrap",
      statusBadgeId: "pred-status-badge",
      progressMetaId: "pred-progress-meta",
      logId: "pred-log-box",
      statusKey: "lastPredictStatus",
      tabId: "tab-btn-train",
      cleanPanel: "predict",
      supportsHardware: false,
      supportsEngine: true,
      supportsModel: true,
      retry: () => submitPredictJob(),
      getFallbackFocus: () => $("btn-run-predict") || $("pred-log-box") || $("card-predict"),
    },
    egmof_generate: {
      bannerId: "egmof-gen-recovery-banner",
      progressWrapId: "egmof-gen-progress-wrap",
      statusBadgeId: "egmof-gen-status-badge",
      progressMetaId: "egmof-gen-progress-meta",
      logId: "egmof-gen-log-box",
      statusKey: "lastEgmofGenStatus",
      tabId: "tab-btn-egmof",
      cleanPanel: null,
      supportsHardware: true,
      supportsEngine: false,
      retry: () => $("btn-run-egmof-gen")?.click(),
      getFallbackFocus: () => $("btn-run-egmof-gen") || $("egmof-gen-log-box") || $("panel-egmof"),
    },
    egmof_cif: {
      bannerId: "egmof-cif-recovery-banner",
      progressWrapId: "egmof-cif-progress-wrap",
      statusBadgeId: "egmof-cif-status-badge",
      progressMetaId: "egmof-cif-progress-meta",
      logId: "egmof-cif-log-box",
      statusKey: "lastEgmofCifStatus",
      tabId: "tab-btn-egmof",
      cleanPanel: null,
      supportsHardware: false,
      supportsEngine: false,
      retry: () => $("btn-egmof-build-cif")?.click(),
      getFallbackFocus: () => $("btn-egmof-build-cif") || $("egmof-cif-log-box") || $("panel-egmof"),
    },
    search: {
      bannerId: "search-recovery-banner",
      progressWrapId: "search-progress-card",
      statusBadgeId: "search-status-badge",
      progressMetaId: "search-progress-meta",
      logId: "search-log-box",
      statusKey: "lastSearchStatus",
      tabId: "tab-btn-search",
      cleanPanel: "search",
      supportsHardware: false,
      supportsEngine: true,
      retry: () => submitSearchJob(),
      getFallbackFocus: () => $("btn-run-search") || $("search-log-box") || $("panel-search"),
    },
    cluster: {
      bannerId: "cluster-recovery-banner",
      progressWrapId: "cluster-progress-card",
      statusBadgeId: "cluster-status-badge",
      progressMetaId: "cluster-progress-meta",
      logId: "cluster-log-box",
      statusKey: "lastClusterStatus",
      tabId: "tab-btn-cluster",
      cleanPanel: null,
      supportsHardware: true,
      supportsEngine: false,
      retry: () => submitClusterJob(),
      getFallbackFocus: () => $("btn-run-cluster") || $("cluster-log-box") || $("panel-cluster"),
    },
  };

  function computeSafeCvFolds() {
    const cur = Number($("tr-cv")?.value) || 5;
    if (cur > 3) return 3;
    return Math.max(2, cur - 1);
  }

  function classifyJobFailure(errMsg, panel, job = null) {
    const cfg = JOB_RECOVERY_PANELS[panel] || JOB_RECOVERY_PANELS.encode;
    const rawMsg = String(errMsg || "");
    const logTail = Array.isArray(job?.logs) ? job.logs.slice(-8).join("\n") : "";
    const combined = `${rawMsg}\n${logTail}`;
    const lower = combined.toLowerCase();

    const isOom =
      /\b(out of memory|oom|cudaerrormemoryallocation|cublas_status_alloc_failed|memoryerror)\b/i.test(lower) ||
      /mps backend out of memory|cuda.*memory|tried to allocate|显存不足|内存不足|显存溢出/i.test(combined);

    const isWsl2 =
      /\bwsl2?\b|nvmolkit/i.test(lower) ||
      /wsl2|仅支持\s*windows/i.test(combined);

    const isCvFolds =
      /\bn_splits\b|cannot have number of splits|less than.*splits|insufficient.*fold|cross[- ]?validation.*fold/i.test(lower) ||
      /交叉验证折数|独特骨架数.*少于|少于交叉验证|减少折数|折数不足/i.test(combined);

    const isMissingModel =
      /model.*not found|no such file.*\.joblib|missing model|model.*signature|cannot load model/i.test(lower) ||
      /未找到模型|模型不存在|找不到模型|模型签名/i.test(combined);

    const isInvalidSmiles =
      /\binvalid smiles\b|\bsmiles\b.*(fail|error|invalid|parse|ineligible|empty)|no valid.*(smiles|molecule)|mmff94|sanitiz/i.test(lower) ||
      /smiles\s*(无法解析|解析失败|不合格|无效)|无法解析的\s*smiles|没有有效|不符合编码域|不合格分子/i.test(combined);

    let category = "unknown";
    if (isOom) {
      category = "memory_oom";
    } else if (isWsl2) {
      category = "wsl2_engine";
    } else if (isCvFolds) {
      category = "cv_folds";
    } else if (isMissingModel) {
      category = "missing_model";
    } else if (isInvalidSmiles) {
      category = "invalid_smiles";
    }

    const actions = [];
    let badgeKey = "recovery.badge_unknown";
    let titleKey = "recovery.title_unknown";
    let detailKey = "recovery.detail_unknown";

    if (category === "memory_oom") {
      badgeKey = "recovery.badge_oom";
      titleKey = "recovery.title_oom";
      detailKey = "recovery.detail_oom";
      if (cfg.supportsHardware) {
        actions.push({ id: "apply_hardware", labelKey: "recovery.btn_apply_hw", primary: true });
      }
      actions.push({ id: "retry_job", labelKey: "recovery.btn_retry", primary: !cfg.supportsHardware });
      actions.push({ id: "copy_logs", labelKey: "recovery.btn_copy_logs", primary: false });
      actions.push({ id: "open_logs", labelKey: "recovery.btn_open_logs", primary: false });
    } else if (category === "wsl2_engine") {
      badgeKey = "recovery.badge_wsl2";
      titleKey = "recovery.title_wsl2";
      detailKey = "recovery.detail_wsl2";
      if (cfg.supportsEngine) {
        const targetEng = state.engine === "wsl2" || /wsl2|仅支持\s*windows/i.test(combined) ? "windows" : "wsl2";
        actions.push({
          id: "switch_engine",
          targetEngine: targetEng,
          labelKey: targetEng === "windows" ? "recovery.btn_switch_local" : "recovery.btn_switch_wsl2",
          primary: true,
        });
      }
      actions.push({ id: "retry_job", labelKey: "recovery.btn_retry", primary: !cfg.supportsEngine });
      actions.push({ id: "copy_logs", labelKey: "recovery.btn_copy_logs", primary: false });
      actions.push({ id: "open_logs", labelKey: "recovery.btn_open_logs", primary: false });
    } else if (category === "invalid_smiles") {
      badgeKey = "recovery.badge_smiles";
      titleKey = "recovery.title_smiles";
      detailKey = "recovery.detail_smiles";
      if (cfg.cleanPanel && CLEAN_UNDO_PANELS[cfg.cleanPanel]) {
        actions.push({ id: "clean_smiles", labelKey: "recovery.btn_clean_smiles", primary: true });
      }
      actions.push({ id: "retry_job", labelKey: "recovery.btn_retry", primary: !cfg.cleanPanel });
      actions.push({ id: "copy_logs", labelKey: "recovery.btn_copy_logs", primary: false });
      actions.push({ id: "open_logs", labelKey: "recovery.btn_open_logs", primary: false });
    } else if (category === "cv_folds") {
      badgeKey = "recovery.badge_cv";
      titleKey = "recovery.title_cv";
      detailKey = "recovery.detail_cv";
      if (cfg.supportsCv) {
        actions.push({
          id: "adjust_cv",
          folds: computeSafeCvFolds(),
          labelKey: "recovery.btn_adjust_cv",
          labelVars: { folds: computeSafeCvFolds() },
          primary: true,
        });
      }
      actions.push({ id: "retry_job", labelKey: "recovery.btn_retry", primary: !cfg.supportsCv });
      actions.push({ id: "copy_logs", labelKey: "recovery.btn_copy_logs", primary: false });
      actions.push({ id: "open_logs", labelKey: "recovery.btn_open_logs", primary: false });
    } else if (category === "missing_model") {
      badgeKey = "recovery.badge_model";
      titleKey = "recovery.title_model";
      detailKey = "recovery.detail_model";
      if (cfg.supportsModel) {
        actions.push({ id: "refresh_models", labelKey: "recovery.btn_refresh_models", primary: true });
        actions.push({ id: "open_train", labelKey: "recovery.btn_go_train", primary: false });
      }
      actions.push({ id: "retry_job", labelKey: "recovery.btn_retry", primary: !cfg.supportsModel });
      actions.push({ id: "open_logs", labelKey: "recovery.btn_open_logs", primary: false });
    } else {
      actions.push({ id: "copy_logs", labelKey: "recovery.btn_copy_logs", primary: true });
      actions.push({ id: "open_logs", labelKey: "recovery.btn_open_logs", primary: false });
      actions.push({ id: "retry_job", labelKey: "recovery.btn_retry", primary: false });
    }

    return {
      category,
      badgeKey,
      titleKey,
      detailKey,
      rawError: rawMsg,
      actions,
    };
  }

  function getRecoveryRemediationAction(diagnosis) {
    if (!diagnosis || !Array.isArray(diagnosis.actions)) return null;
    const remediationIds = new Set(["apply_hardware", "switch_engine", "clean_smiles", "adjust_cv", "refresh_models"]);
    return diagnosis.actions.find((a) => remediationIds.has(a.id)) || null;
  }

  function applySafeHardwareForRecovery(panel) {
    const hw = state.hardwareProfile || { batch_size: 8, chunk_size: 200, n_jobs: 2 };
    if (panel === "encode") {
      const batchEl = $("enc-batch");
      const chunkEl = $("enc-chunk");
      const jobsEl = $("enc-jobs");
      const curBatch = Number(batchEl?.value) || hw.batch_size || 16;
      const safeBatch = curBatch > hw.batch_size ? hw.batch_size : Math.max(4, Math.min(hw.batch_size, Math.floor(curBatch / 2) || 4));
      const curChunk = Number(chunkEl?.value) || hw.chunk_size || 500;
      const safeChunk = curChunk > hw.chunk_size ? hw.chunk_size : Math.max(50, Math.min(hw.chunk_size, Math.floor(curChunk / 2) || 100));
      const safeJobs = Math.max(1, Number(hw.n_jobs) || 2);
      if (batchEl) batchEl.value = String(safeBatch);
      if (chunkEl) chunkEl.value = String(safeChunk);
      if (jobsEl) jobsEl.value = String(safeJobs);
      state.dirtyFields.encode.delete("enc-batch");
      state.dirtyFields.encode.delete("enc-chunk");
      state.dirtyFields.encode.delete("enc-jobs");
      saveWorkbenchState();
      return { key: "recovery.applied_hw", vars: { batch: safeBatch, chunk: safeChunk, jobs: safeJobs } };
    }
    if (panel === "train") {
      const batchEl = $("tr-batch");
      const jobsEl = $("tr-jobs");
      const mordredEl = $("tr-use-mordred");
      const curBatch = Number(batchEl?.value) || hw.batch_size || 16;
      const safeBatch = curBatch > hw.batch_size ? hw.batch_size : Math.max(4, Math.min(hw.batch_size, Math.floor(curBatch / 2) || 4));
      const safeJobs = Math.max(1, Number(hw.n_jobs) || 2);
      if (batchEl) batchEl.value = String(safeBatch);
      if (jobsEl) jobsEl.value = String(safeJobs);
      if (mordredEl && mordredEl.checked) mordredEl.checked = false;
      state.dirtyFields.train.delete("tr-batch");
      state.dirtyFields.train.delete("tr-jobs");
      saveWorkbenchState();
      return { key: "recovery.applied_hw_train", vars: { batch: safeBatch, jobs: safeJobs } };
    }
    if (panel === "cluster") {
      const maxEl = $("cluster-max");
      const curMax = Number(maxEl?.value) || 4000;
      const safeMax = Math.max(200, Math.min(1000, Math.floor(curMax / 2) || 1000));
      if (maxEl) maxEl.value = String(safeMax);
      state.dirtyFields.cluster.delete("cluster-max");
      saveWorkbenchState();
      return { key: "recovery.applied_hw_cluster", vars: { max: safeMax } };
    }
    if (panel === "egmof_generate") {
      const samplesEl = $("egmof-num-samples");
      const deviceEl = $("egmof-device");
      const curSamples = Number(samplesEl?.value) || 64;
      const safeSamples = Math.max(8, Math.min(32, Math.floor(curSamples / 2) || 16));
      if (samplesEl) samplesEl.value = String(safeSamples);
      if (deviceEl) deviceEl.value = "cpu";
      saveWorkbenchState();
      return { key: "recovery.applied_hw_egmof", vars: { samples: safeSamples, device: "cpu" } };
    }
    return { key: "recovery.applied_hw", vars: { batch: hw.batch_size, chunk: hw.chunk_size, jobs: hw.n_jobs } };
  }

  const pendingRecoveryClean = Object.create(null);

  function completeRecoveryCleanAction(cleanPanel, note = null) {
    const ctx = pendingRecoveryClean[cleanPanel];
    if (!ctx) return false;
    delete pendingRecoveryClean[cleanPanel];
    const targetPanel = ctx.panel || cleanPanel;
    const cfg = JOB_RECOVERY_PANELS[targetPanel];
    const recState = state.jobRecovery[targetPanel];
    const appliedNote = note || { key: "recovery.applied_smiles", vars: {} };
    if (recState) {
      recState.appliedNote = appliedNote;
      renderJobRecoveryBanner(targetPanel);
    }
    showToast(t(appliedNote.key, appliedNote.vars || {}), "success");
    const retryEl = cfg ? $(cfg.bannerId)?.querySelector('[data-recovery-action="retry_job"]') : null;
    if (retryEl && !ctx.fromChain) {
      focusProgrammatic(retryEl);
      return true;
    }
    if (ctx.fromChain) {
      const chainRetryEl = $("btn-retry-chain");
      if (chainRetryEl) {
        focusProgrammatic(chainRetryEl);
        return true;
      }
    }
    return Boolean(recState);
  }

  function triggerPanelCleanForRecovery(panel) {
    const cleanCfg = CLEAN_UNDO_PANELS[panel];
    if (!cleanCfg) return false;
    if (state.dismissedRecs && Object.prototype.hasOwnProperty.call(state.dismissedRecs, panel)) {
      state.dismissedRecs[panel] = false;
    }
    if (panel === "train") {
      $("train-rec-card")?.classList.remove("hidden");
    } else if (panel === "predict") {
      $("predict-rec-card")?.classList.remove("hidden");
    } else if (panel === "search") {
      $("search-rec-card")?.classList.remove("hidden");
    }
    const cleanBtn = $(cleanCfg.cleanBtnId);
    if (!cleanBtn) return false;
    cleanBtn.click();
    return true;
  }

  async function copyRecoveryLogs(panel) {
    const cfg = JOB_RECOVERY_PANELS[panel];
    const logText = cfg ? ($(cfg.logId)?.textContent || "").trim() : "";
    if (!logText) {
      showToast(t("recovery.logs_empty"), "info");
      return;
    }
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(logText);
        showToast(t("recovery.logs_copied"), "success");
        return;
      }
    } catch (_) {
      // Fallback below
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = logText;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      showToast(t(ok ? "recovery.logs_copied" : "recovery.copy_failed"), ok ? "success" : "error");
    } catch (_) {
      showToast(t("recovery.copy_failed"), "error");
    }
  }

  function selectHistoryJobInList(jobId, { openLogs = true, scrollAndFocus = true } = {}) {
    if (!jobId) return false;
    const listEl = $("history-list");
    if (!listEl) return false;
    const targetEl = listEl.querySelector(`.history-item[data-id="${CSS.escape(jobId)}"]`);
    if (!targetEl) return false;
    listEl.querySelectorAll(".history-item.is-highlighted").forEach((el) => {
      if (el !== targetEl) {
        el.classList.remove("is-highlighted");
        el.removeAttribute("aria-current");
      }
    });
    targetEl.classList.add("is-highlighted");
    targetEl.setAttribute("aria-current", "true");
    const details = targetEl.querySelector("details.history-details");
    if (details) details.open = true;
    const viewLogsBtn = targetEl.querySelector("[data-view-logs]");
    if (openLogs && viewLogsBtn && viewLogsBtn.getAttribute("aria-expanded") !== "true") {
      viewLogsBtn.click();
    }
    if (scrollAndFocus) {
      if (typeof targetEl.scrollIntoView === "function") {
        targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
      }
      const focusTarget = targetEl.querySelector("summary") || viewLogsBtn || targetEl;
      focusProgrammatic(focusTarget);
    }
    return true;
  }

  async function openJobLogsViewer(panel = null, jobId = null) {
    const cfg = panel ? JOB_RECOVERY_PANELS[panel] : null;
    if (!jobId && cfg) {
      if (cfg.tabId) activateTab(cfg.tabId, { focusTarget: "panel" });
      if (cfg.progressWrapId) $(cfg.progressWrapId)?.classList.remove("hidden");
      const logEl = cfg.logId ? $(cfg.logId) : null;
      if (logEl) {
        if (typeof logEl.scrollIntoView === "function") {
          logEl.scrollIntoView({ behavior: "smooth", block: "center" });
        }
        focusProgrammatic(logEl);
        return;
      }
    }
    state.highlightedHistoryJobId = jobId || null;
    activateTab("tab-btn-history", { focusTarget: "panel" });
    refreshQueue();
    if (typeof loadHistory === "function") {
      await loadHistory();
      if (jobId) {
        let found = selectHistoryJobInList(jobId);
        if (!found) {
          const searchEl = $("history-search");
          const statusEl = $("history-status");
          const hadFilter = Boolean(
            state.historyKind ||
              state.historyOffset > 0 ||
              (searchEl && searchEl.value.trim()) ||
              (statusEl && statusEl.value)
          );
          if (hadFilter) {
            state.historyKind = "";
            state.historyOffset = 0;
            if (searchEl) searchEl.value = "";
            if (statusEl) statusEl.value = "";
            await loadHistory();
            found = selectHistoryJobInList(jobId);
          }
        }
        if (!found) {
          state.highlightedHistoryJobId = null;
        }
      }
    }
  }

  async function executeRecoveryAction(panel, action, { fromChain = false } = {}) {
    const cfg = JOB_RECOVERY_PANELS[panel];
    if (!cfg || !action) return;
    if (fromChain && cfg.tabId) {
      activateTab(cfg.tabId, { focusTarget: "panel" });
    }
    const recState = state.jobRecovery[panel];

    if (action.id === "apply_hardware") {
      const note = applySafeHardwareForRecovery(panel);
      if (recState) {
        recState.appliedNote = note;
        renderJobRecoveryBanner(panel);
      }
      showToast(t(note.key, note.vars), "success");
      const retryEl = $(cfg.bannerId)?.querySelector('[data-recovery-action="retry_job"]');
      if (retryEl && !fromChain) focusProgrammatic(retryEl);
      if (fromChain) focusProgrammatic($("btn-retry-chain"));
      return;
    }

    if (action.id === "switch_engine") {
      const targetEngine = action.targetEngine || (state.engine === "wsl2" ? "windows" : "wsl2");
      state.dirtyFields.encode.delete("enc-chunk");
      setEngine(targetEngine);
      const chunkVal = $("enc-chunk")?.value || (targetEngine === "wsl2" ? "200" : "500");
      const note = {
        key: "recovery.applied_engine",
        vars: { engine: engineLabel(targetEngine), chunk: chunkVal },
      };
      if (recState) {
        recState.appliedNote = note;
        renderJobRecoveryBanner(panel);
      }
      showToast(t(note.key, note.vars), "success");
      const retryEl = $(cfg.bannerId)?.querySelector('[data-recovery-action="retry_job"]');
      if (retryEl && !fromChain) focusProgrammatic(retryEl);
      if (fromChain) focusProgrammatic($("btn-retry-chain"));
      return;
    }

    if (action.id === "clean_smiles") {
      const cleanPanel = cfg.cleanPanel || panel;
      pendingRecoveryClean[cleanPanel] = { panel, fromChain };
      if (!triggerPanelCleanForRecovery(cleanPanel)) {
        delete pendingRecoveryClean[cleanPanel];
      }
      return;
    }

    if (action.id === "adjust_cv") {
      const folds = Number(action.folds) || computeSafeCvFolds();
      const cvEl = $("tr-cv");
      if (cvEl) cvEl.value = String(folds);
      state.dirtyFields.train.delete("tr-cv");
      saveWorkbenchState();
      const note = { key: "recovery.applied_cv", vars: { folds } };
      if (recState) {
        recState.appliedNote = note;
        renderJobRecoveryBanner(panel);
      }
      showToast(t(note.key, note.vars), "success");
      const retryEl = $(cfg.bannerId)?.querySelector('[data-recovery-action="retry_job"]');
      if (retryEl && !fromChain) focusProgrammatic(retryEl);
      if (fromChain) focusProgrammatic($("btn-retry-chain"));
      return;
    }

    if (action.id === "refresh_models") {
      await refreshSystem(false);
      const note = { key: "recovery.applied_models", vars: {} };
      if (recState) {
        recState.appliedNote = note;
        renderJobRecoveryBanner(panel);
      }
      showToast(t(note.key), "success");
      const sel = $("pred-model-select");
      if (sel) focusProgrammatic(sel);
      return;
    }

    if (action.id === "open_train") {
      activateTab("tab-btn-train", { focusTarget: "panel" });
      const runTrainBtn = $("btn-run-train");
      if (runTrainBtn) {
        runTrainBtn.scrollIntoView({ behavior: "smooth", block: "center" });
        focusProgrammatic(runTrainBtn);
      }
      return;
    }

    if (action.id === "retry_job") {
      clearJobRecoveryBanner(panel);
      if (typeof cfg.retry === "function") {
        await cfg.retry();
      }
      return;
    }

    if (action.id === "copy_logs") {
      await copyRecoveryLogs(panel);
      return;
    }

    if (action.id === "open_logs") {
      await openJobLogsViewer(panel, recState?.jobId || null);
    }
  }

  function renderJobRecoveryBanner(panel) {
    const cfg = JOB_RECOVERY_PANELS[panel];
    if (!cfg) return;
    const el = $(cfg.bannerId);
    if (!el) return;
    const recState = state.jobRecovery[panel];
    if (!recState) {
      ZaoFocus.setElementHidden(el, true, { fallbacks: [cfg.getFallbackFocus(), $("main-content")] });
      el.classList.remove("is-applied");
      el.innerHTML = "";
      return;
    }

    const diag = recState.diagnosis;
    const appliedNote = recState.appliedNote;
    el.classList.toggle("is-applied", Boolean(appliedNote));
    el.innerHTML = "";

    const header = document.createElement("div");
    header.className = "job-recovery-header";

    const titleRow = document.createElement("div");
    titleRow.className = "job-recovery-title-row";

    const badge = document.createElement("span");
    badge.className = appliedNote ? "badge badge-ok" : "badge badge-error";
    badge.textContent = t(diag.badgeKey);

    const title = document.createElement("strong");
    title.className = "job-recovery-title";
    title.textContent = t(diag.titleKey);

    titleRow.appendChild(badge);
    titleRow.appendChild(title);

    const dismissBtn = document.createElement("button");
    dismissBtn.type = "button";
    dismissBtn.className = "btn btn-secondary btn-sm job-recovery-dismiss";
    dismissBtn.dataset.recoveryAction = "dismiss";
    dismissBtn.textContent = t("recovery.btn_dismiss");
    dismissBtn.addEventListener("click", () => {
      clearJobRecoveryBanner(panel, { restoreFocus: true });
    });

    header.appendChild(titleRow);
    header.appendChild(dismissBtn);
    el.appendChild(header);

    const detail = document.createElement("p");
    detail.className = "job-recovery-detail";
    detail.textContent = t(diag.detailKey);
    el.appendChild(detail);

    if (diag.rawError) {
      const snippet = document.createElement("p");
      snippet.className = "job-recovery-error-snippet";
      snippet.setAttribute("tabindex", "0");
      snippet.setAttribute("role", "region");
      snippet.setAttribute("aria-label", t("recovery.error_snippet_label"));
      snippet.textContent = diag.rawError;
      el.appendChild(snippet);
    }

    if (appliedNote) {
      const noteEl = document.createElement("p");
      noteEl.className = "job-recovery-applied-note";
      noteEl.setAttribute("role", "status");
      noteEl.textContent = t(appliedNote.key, appliedNote.vars || {});
      el.appendChild(noteEl);
    }

    const actionsWrap = document.createElement("div");
    actionsWrap.className = "job-recovery-actions";

    diag.actions.forEach((action) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isPrimary = appliedNote ? action.id === "retry_job" : Boolean(action.primary);
      btn.className = `btn ${isPrimary ? "btn-primary" : "btn-secondary"} btn-sm`;
      btn.dataset.recoveryAction = action.id;
      btn.dataset.recoveryCategory = diag.category;
      btn.textContent = t(action.labelKey, action.labelVars || {});
      btn.addEventListener("click", () => {
        void executeRecoveryAction(panel, action);
      });
      actionsWrap.appendChild(btn);
    });

    el.appendChild(actionsWrap);
    el.dataset.recoveryCategory = diag.category;
    ZaoFocus.setElementHidden(el, false);
  }

  function showJobRecoveryBanner(panel, errMsg, job = null) {
    const cfg = JOB_RECOVERY_PANELS[panel];
    if (!cfg) return null;
    const diagnosis = classifyJobFailure(errMsg, panel, job);
    state.jobRecovery[panel] = {
      diagnosis,
      appliedNote: null,
      errMsg: String(errMsg || ""),
      jobId: job?.job_id || null,
    };
    renderJobRecoveryBanner(panel);
    if (state.workflowChain?.status === "paused" && state.workflowChain.pauseTarget === panel) {
      renderWorkflowChainBanner();
    }
    ZAO_ANNOUNCE.alert(t("recovery.announce_shown", { title: t(diagnosis.titleKey) }));

    const primaryAction = getRecoveryRemediationAction(diagnosis) || diagnosis.actions[0] || null;
    if (!primaryAction) return null;
    return {
      actionLabel: t(primaryAction.labelKey, primaryAction.labelVars || {}),
      onAction: () => {
        if (cfg.tabId) activateTab(cfg.tabId, { focusTarget: "panel" });
        void executeRecoveryAction(panel, primaryAction);
      },
    };
  }

  function handleJobSubmitFailure(panel, err, { btn = null, fromChain = false, chainId = null } = {}) {
    if (btn) setControlBusy(btn, false);
    const cfg = JOB_RECOVERY_PANELS[panel];
    const errMsg = err?.message || String(err || t("common.job_failed"));
    if (cfg) {
      if (cfg.statusKey) state[cfg.statusKey] = "error";
      if (cfg.progressWrapId) $(cfg.progressWrapId)?.classList.remove("hidden");
      if (cfg.statusBadgeId && $(cfg.statusBadgeId)) {
        applyJobBadge($(cfg.statusBadgeId), "error", 0);
      }
      if (cfg.progressMetaId) $(cfg.progressMetaId)?.classList.add("hidden");
      if (cfg.logId && $(cfg.logId)) {
        $(cfg.logId).textContent = t("common.submit_failed", { msg: errMsg });
      }
    }
    const toastOpts = showJobRecoveryBanner(panel, errMsg, null);
    if (fromChain && isChainActive(chainId) && state.workflowChain.waitingForSlot === panel) {
      pauseWorkflowChain(errMsg || t("common.job_failed"));
    }
    showToast(errMsg, "error", toastOpts);
    return null;
  }

  function clearJobRecoveryBanner(panel, { restoreFocus = false } = {}) {
    if (!Object.prototype.hasOwnProperty.call(state.jobRecovery, panel)) return;
    const hadState = Boolean(state.jobRecovery[panel]);
    state.jobRecovery[panel] = null;
    if (hadState || !$(JOB_RECOVERY_PANELS[panel]?.bannerId)?.classList.contains("hidden")) {
      renderJobRecoveryBanner(panel);
      if (restoreFocus) {
        const fb = JOB_RECOVERY_PANELS[panel]?.getFallbackFocus?.();
        if (fb) focusProgrammatic(fb);
      }
    }
  }

  function rerenderAllRecoveryBanners() {
    Object.keys(JOB_RECOVERY_PANELS).forEach((panel) => {
      if (state.jobRecovery[panel]) {
        renderJobRecoveryBanner(panel);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Smart Artifact-Aware Next-Step Recommendations for Standalone Results
  // ---------------------------------------------------------------------------
  const SMART_NEXT_STEP_PANELS = {
    encode: {
      barId: "encode-bridge-bar",
      hintId: "encode-next-step-hint",
      buttonIds: ["btn-encode-to-search", "btn-encode-to-cluster"],
    },
    train: {
      barId: "train-bridge-bar",
      hintId: "train-next-step-hint",
      buttonIds: ["btn-train-to-predict"],
    },
    predict: {
      barId: "pred-bridge-bar",
      hintId: "predict-next-step-hint",
      buttonIds: [
        "btn-pred-to-encode",
        "btn-pred-to-scaffold",
        "btn-pred-to-cluster",
        "btn-pred-to-search",
        "btn-pred-to-wavelens",
        "btn-pred-to-studio",
      ],
    },
    scaffold: {
      barId: "scaffold-bridge-bar",
      hintId: "scaffold-next-step-hint",
      buttonIds: [
        "btn-scaffold-train-holdout",
        "btn-scaffold-to-train",
        "btn-scaffold-to-predict",
        "btn-scaffold-to-encode",
        "btn-scaffold-to-wavelens",
        "btn-scaffold-to-studio",
      ],
    },
    egmof: {
      barId: "egmof-linker-bridge-bar",
      hintId: "egmof-next-step-hint",
      buttonIds: [
        "btn-send-zao-encode",
        "btn-send-zao-encode-predict",
        "btn-send-zao-predict",
        "btn-send-zao-scaffold",
        "btn-send-zao-wavelens",
        "btn-send-zao-studio",
      ],
    },
    search: {
      barId: "search-bridge-bar",
      hintId: "search-next-step-hint",
      buttonIds: [
        "btn-search-to-predict",
        "btn-search-to-encode",
        "btn-search-to-scaffold",
        "btn-search-to-wavelens",
        "btn-search-to-studio",
      ],
    },
    cluster: {
      barId: "cluster-bridge-bar",
      hintId: "cluster-next-step-hint",
      buttonIds: [
        "btn-cluster-to-predict",
        "btn-cluster-to-encode",
        "btn-cluster-to-scaffold",
        "btn-cluster-to-wavelens",
        "btn-cluster-to-studio",
      ],
    },
  };

  function hasSavedModelsAvailable() {
    const models = state.lastSystem?.models;
    if (Array.isArray(models) && models.length > 0) return true;
    const sel = $("pred-model-select");
    return Boolean(sel && Array.from(sel.options || []).some((opt) => Boolean(opt.value)));
  }

  function evaluateSmartNextStep(panel, res) {
    if (!res) return null;
    const hasModels = hasSavedModelsAvailable();

    if (panel === "encode") {
      const stem = (res.output_npy_name || "").replace(/\.npy$/i, "");
      const valid = Number(res.valid_count) || 0;
      if (!stem || valid <= 0) return null;
      if (valid >= 12) {
        return {
          buttonId: "btn-encode-to-cluster",
          reasonKey: "next_step.encode_cluster",
          reasonVars: { valid, stem },
        };
      }
      return {
        buttonId: "btn-encode-to-search",
        reasonKey: "next_step.encode_search",
        reasonVars: { valid, stem },
      };
    }

    if (panel === "train") {
      return {
        buttonId: "btn-train-to-predict",
        reasonKey: "next_step.train_predict",
        reasonVars: { name: res.model_name || "-" },
      };
    }

    if (panel === "predict") {
      const count = getVisiblePredictRows().filter((r) => state.predictSelected.has(r.index)).length;
      if (count >= 8 && evaluateRecipeReadiness("predict_encode_cluster").ready) {
        return {
          buttonId: "btn-pred-to-cluster",
          reasonKey: "next_step.predict_cluster",
          reasonVars: { count },
        };
      }
      if (count > 0) {
        return {
          buttonId: "btn-pred-to-encode",
          reasonKey: "next_step.predict_encode",
          reasonVars: { count },
        };
      }
      return null;
    }

    if (panel === "scaffold") {
      const rows = Array.isArray(res.rows) ? res.rows : [];
      const total = Number(res.total_molecules) || rows.length;
      if (evaluateRecipeReadiness("scaffold_train_holdout").ready) {
        return {
          buttonId: "btn-scaffold-train-holdout",
          reasonKey: "next_step.scaffold_holdout",
          reasonVars: { total },
        };
      }
      const visibleRows = getVisibleScaffoldRows();
      const selectedRows = visibleRows.filter((r) => state.scaffoldSelected.has(r.index));
      const selectedCount = selectedRows.length;
      if (selectedCount <= 0) return null;
      const selectedHasTargets = selectedRows.some((r) => hasNonEmptyTarget(r.target));
      if (selectedHasTargets) {
        return {
          buttonId: "btn-scaffold-to-train",
          reasonKey: "next_step.scaffold_train",
          reasonVars: { total: selectedCount },
        };
      }
      return {
        buttonId: "btn-scaffold-to-encode",
        reasonKey: "next_step.scaffold_encode",
        reasonVars: { total: selectedCount },
      };
    }

    if (panel === "egmof") {
      const linkers = Array.isArray(res.linkers) ? res.linkers : [];
      const onlyEligible = Boolean($("egmof-only-eligible")?.checked);
      const pool = onlyEligible ? linkers.filter((item) => item.inspection?.eligible) : linkers;
      const selectedInPool = pool.filter((item) => state.egmofLinkerSelected.has(item.index));
      const selectedTotal = selectedInPool.length;
      if (selectedTotal <= 0) return null;
      const eligible = selectedInPool.filter((item) => item.inspection?.eligible).length;
      if (eligible > 0 && hasModels && evaluateRecipeReadiness("egmof_encode_predict").ready) {
        return {
          buttonId: "btn-send-zao-encode-predict",
          reasonKey: "next_step.egmof_chain",
          reasonVars: { eligible },
        };
      }
      if (eligible > 0) {
        return {
          buttonId: "btn-send-zao-encode",
          reasonKey: "next_step.egmof_encode",
          reasonVars: { eligible },
        };
      }
      return {
        buttonId: "btn-send-zao-scaffold",
        reasonKey: "next_step.egmof_scaffold",
        reasonVars: { total: selectedTotal },
      };
    }

    if (panel === "search") {
      const selectedCount = state.searchSelected.size;
      if (selectedCount <= 0) return null;
      if (hasModels) {
        return {
          buttonId: "btn-search-to-predict",
          reasonKey: "next_step.search_predict",
          reasonVars: { returned: selectedCount },
        };
      }
      return {
        buttonId: "btn-search-to-scaffold",
        reasonKey: "next_step.search_scaffold",
        reasonVars: { returned: selectedCount },
      };
    }

    if (panel === "cluster") {
      const src = state.clusterBridgeSource || "picked";
      const selCount = src === "reps" ? state.clusterRepsSelected.size : state.clusterPickedSelected.size;
      if (selCount <= 0) return null;
      if (hasModels) {
        return {
          buttonId: "btn-cluster-to-predict",
          reasonKey: "next_step.cluster_predict",
          reasonVars: { picked: selCount },
        };
      }
      return {
        buttonId: "btn-cluster-to-scaffold",
        reasonKey: "next_step.cluster_scaffold",
        reasonVars: { picked: selCount },
      };
    }

    return null;
  }

  function renderSmartNextStepBar(panel, res) {
    const cfg = SMART_NEXT_STEP_PANELS[panel];
    if (!cfg) return;
    const hintEl = $(cfg.hintId);
    const rec = evaluateSmartNextStep(panel, res);
    state.nextStepHints[panel] = rec;

    cfg.buttonIds.forEach((btnId) => {
      const btn = $(btnId);
      if (!btn) return;
      const isRec = Boolean(rec && btnId === rec.buttonId);
      btn.classList.toggle("btn-primary", isRec);
      btn.classList.toggle("btn-secondary", !isRec);
      btn.classList.toggle("is-recommended-next-step", isRec);
      if (isRec) {
        btn.dataset.recommendedNextStep = "true";
      } else {
        delete btn.dataset.recommendedNextStep;
      }
    });

    if (!hintEl) return;
    if (!rec) {
      hintEl.classList.add("hidden");
      hintEl.innerHTML = "";
      return;
    }

    hintEl.innerHTML = "";
    const badge = document.createElement("span");
    badge.className = "next-step-badge";
    badge.textContent = t("next_step.badge");

    const text = document.createElement("span");
    text.className = "next-step-text";
    text.textContent = t(rec.reasonKey, rec.reasonVars || {});

    hintEl.appendChild(badge);
    hintEl.appendChild(text);
    hintEl.classList.remove("hidden");
  }

  function getLoadedNextStepResult(panel) {
    if (panel === "encode") {
      const res = state.lastEncodeResult;
      if (!res) return null;
      const stem = (res.output_npy_name || "").replace(/\.npy$/i, "");
      return stem && Number(res.valid_count) > 0 ? res : null;
    }
    if (panel === "train") return state.lastTrainResult || null;
    if (panel === "predict") return state.lastPredictResult || null;
    if (panel === "scaffold") return state.lastScaffoldResult || null;
    if (panel === "egmof") {
      const res = state.egmofExtracted;
      return res && Array.isArray(res.linkers) && res.linkers.length > 0 ? res : null;
    }
    if (panel === "search") return state.lastSearchResult || null;
    if (panel === "cluster") return state.lastClusterResult || null;
    return null;
  }

  function refreshAllSmartNextSteps() {
    Object.keys(SMART_NEXT_STEP_PANELS).forEach((panel) => {
      const res = getLoadedNextStepResult(panel);
      if (res) {
        renderSmartNextStepBar(panel, res);
      } else if (state.nextStepHints[panel]) {
        renderSmartNextStepBar(panel, null);
      }
    });
    syncRecipeButtons();
  }

  // ---------------------------------------------------------------------------
  // Tab 1: Encode & Explore
  // ---------------------------------------------------------------------------

  function renderInspectResult(res) {
    state.lastInspect = res;
    const okCount = res.items.filter((x) => x.eligible).length;
    $("inspect-summary").textContent = t("encode.inspect_summary", {
      inspected: res.inspected,
      total: res.total_received,
      ok: okCount,
    });
    const cleanEncodeBtn = $("btn-clean-encode");
    if (cleanEncodeBtn) {
      const hasIneligible = res.items.some((x) => !x.eligible) || res.total_received > res.inspected;
      const encodeCard = cleanEncodeBtn.closest(".card") || $("panel-encode");
      let hideIntent = null;
      if (!hasIneligible) {
        if (pendingCleanFocusIntents.encode && !pendingCleanFocusIntents.encode.consumed) {
          hideIntent = pendingCleanFocusIntents.encode;
        } else {
          const syncIntent = ZaoFocus.captureFocusIntent(cleanEncodeBtn, encodeCard);
          if (syncIntent.hadFocus) hideIntent = syncIntent;
        }
      }
      cleanEncodeBtn.classList.toggle("hidden", !hasIneligible);
      if (!hasIneligible && hideIntent && !hideIntent.consumed) {
        if (pendingCleanFocusIntents.encode === hideIntent) {
          pendingCleanFocusIntents.encode = null;
        }
        ZaoFocus.restoreFocusFromIntent(hideIntent, {
          preferredEl: getCleanUndoButton("encode"),
          container: encodeCard,
          fallbackEl: encodeCard || $("encode-smiles-input"),
        });
      }
    }
    $("inspect-grid").innerHTML = res.items
      .map((item) => {
        const badgeCls = item.eligible ? "badge-ok" : "badge-err";
        const svgHtml = renderMoleculeSvg(
          item.svg,
          t("a11y.mol_structure", { name: item.name }),
          t("common.cannot_draw")
        );
        const meta =
          item.mw !== null
            ? t("encode.inspect_meta", { mw: item.mw, atoms: item.atoms_with_h })
            : t("encode.invalid_smiles");
        return `
          <div class="mol-card">
            <div class="mol-svg-box">${svgHtml}</div>
            <div class="mol-title" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
            <div class="mol-meta">${escapeHtml(meta)}</div>
            <div><span class="badge ${badgeCls}">${escapeHtml(tx(item.reason))}</span></div>
          </div>`;
      })
      .join("");
  }

  function setInspectLoading(loading) {
    const ind = $("inspect-loading");
    if (ind) ind.classList.toggle("hidden", !loading);
    const grid = $("inspect-grid");
    if (grid) grid.classList.toggle("is-loading", loading);
  }

  async function runInspect() {
    syncRecipeButtons();
    dirtyTabs.preflight.delete("panel-encode");
    const { smiles, names } = parseSmilesLines($("encode-smiles-input").value);
    if (!smiles.length) {
      inspectRunner.abort();
      setInspectLoading(false);
      state.lastInspect = null;
      const cleanEncodeBtn = $("btn-clean-encode");
      if (cleanEncodeBtn) cleanEncodeBtn.classList.add("hidden");
      $("inspect-summary").textContent = t("encode.inspect_waiting");
      $("inspect-grid").innerHTML = `<div class="empty-state">${escapeHtml(t("encode.inspect_empty"))}</div>`;
      return;
    }
    setInspectLoading(true);
    try {
      const outcome = await inspectRunner.run(({ signal }) =>
        apiJson("/api/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles, names }),
          signal,
        })
      );
      if (outcome.stale) return;
      renderInspectResult(outcome.result);
    } catch (err) {
      if (isAbortError(err)) return;
      $("inspect-summary").textContent = t("encode.inspect_err", { msg: err.message });
    } finally {
      if (!inspectRunner.isPending()) {
        setInspectLoading(false);
      }
    }
  }

  $("encode-smiles-input").addEventListener("input", () => {
    dirtyTabs.preflight.delete("panel-encode");
    clearCleanUndo("encode");
    syncRecipeButtons();
    clearTimeout(state.inspectTimer);
    state.inspectTimer = setTimeout(runInspect, 450);
  });

  function undoEncodeClean() {
    const snap = state.cleanSnapshots.encode;
    if (!snap) return;
    $("encode-smiles-input").value = snap.text;
    state.cleanSnapshots.encode = null;
    renderCleanUndoBar("encode");
    const cleanEncodeBtn = $("btn-clean-encode");
    if (cleanEncodeBtn) cleanEncodeBtn.classList.remove("hidden");
    saveWorkbenchState();
    runInspect();
    showToast(t("clean.undo_done"), "info");
  }

  const btnCleanEncode = $("btn-clean-encode");
  if (btnCleanEncode) {
    btnCleanEncode.addEventListener("click", async () => {
      const rawText = $("encode-smiles-input").value;
      const { smiles, names } = parseSmilesLines(rawText);
      if (!smiles.length) {
        delete pendingRecoveryClean.encode;
        setFieldError($("encode-smiles-input"), t("encode.toast_no_smiles"), {
          i18nKey: "encode.toast_no_smiles",
        });
        return;
      }
      clearFieldError($("encode-smiles-input"));
      const encodeCard = btnCleanEncode.closest(".card") || $("panel-encode");
      const focusIntent = ZaoFocus.captureFocusIntent(btnCleanEncode, encodeCard);
      let auditOutcome = null;
      await runPendingAction(
        btnCleanEncode,
        async () => {
          try {
            const res = await apiJson("/api/preflight", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                smiles,
                names,
                include_indices: true,
                include_groups: false,
                scaffolds: [],
                full_audit: true,
              }),
            });
            const ineligible = Array.isArray(res.ineligible_indices) ? res.ineligible_indices : [];
            if (ineligible.length === 0) {
              if (smiles.length <= 36) {
                btnCleanEncode.classList.add("hidden");
              }
              showToast(t("clean.toast_already_clean"), "info");
              return;
            }
            if (ineligible.length >= smiles.length) {
              showToast(t("clean.toast_none_eligible"), "info");
              return;
            }
            auditOutcome = { res, ineligible };
          } catch (err) {
            showToast(err.message, "error");
          }
        },
        { busyKey: "pending.cleaning" }
      );
      if (!auditOutcome) {
        delete pendingRecoveryClean.encode;
        ZaoFocus.restoreFocusFromIntent(focusIntent, {
          preferredEl: btnCleanEncode,
          container: encodeCard,
          fallbackEl: encodeCard || $("encode-smiles-input"),
        });
        return;
      }

      const { res, ineligible } = auditOutcome;
      const confirmed = await openCleanPreviewModal("encode", {
        res,
        smiles,
        names,
        removedIndices: ineligible,
        duplicateCount: 0,
        remainCount: smiles.length - ineligible.length,
        mode: "zao",
        focusIntent,
        triggerEl: btnCleanEncode,
        container: encodeCard,
        fallbackEl: encodeCard || $("encode-smiles-input"),
      });
      if (!confirmed) {
        delete pendingRecoveryClean.encode;
        return;
      }

      pendingCleanFocusIntents.encode = focusIntent;
      const summaryVars = {
        removed: ineligible.length,
        remain: smiles.length - ineligible.length,
      };
      state.cleanSnapshots.encode = {
        text: rawText,
        summaryKey: "clean.encode_done",
        summaryVars,
      };
      $("encode-smiles-input").value = filterSmilesTextareaByRemovedIndices(rawText, ineligible);
      renderCleanUndoBar("encode");
      saveWorkbenchState();
      runInspect();
      const doneMsg = t("clean.encode_done", summaryVars);
      showToast(doneMsg, "success", {
        announceMsg: t("clean.announce_with_undo", { summary: doneMsg }),
      });
      if (completeRecoveryCleanAction("encode")) {
        pendingCleanFocusIntents.encode = null;
      } else if (pendingCleanFocusIntents.encode === focusIntent && !focusIntent.consumed) {
        pendingCleanFocusIntents.encode = null;
        ZaoFocus.restoreFocusFromIntent(focusIntent, {
          preferredEl: getCleanUndoButton("encode"),
          container: encodeCard,
          fallbackEl: encodeCard || $("encode-smiles-input"),
          force: true,
        });
      }
    });
  }

  function isAcceptedFile(file, acceptAttr) {
    if (!file) return false;
    const raw = String(acceptAttr || "").trim();
    if (!raw) return true;
    const name = String(file.name || "").toLowerCase();
    const tokens = raw
      .split(",")
      .map((tok) => tok.trim().toLowerCase())
      .filter(Boolean);
    if (!tokens.length) return true;
    return tokens.some((tok) => {
      if (tok.startsWith(".")) return name.endsWith(tok);
      if (tok.endsWith("/*")) return String(file.type || "").toLowerCase().startsWith(tok.slice(0, -1));
      return String(file.type || "").toLowerCase() === tok;
    });
  }

  function attachFileDropzone(targetEl, fileInput, onFile) {
    if (!targetEl || !fileInput || typeof onFile !== "function") return;
    let dragDepth = 0;

    function isBusyOrDisabled() {
      if (fileInput.disabled) return true;
      const labelEl = fileInput.id ? document.querySelector(`label[for="${fileInput.id}"]`) : null;
      return Boolean(labelEl && (activePendingControls.has(labelEl) || labelEl.classList.contains("is-busy")));
    }

    function hasDraggedFiles(e) {
      const dt = e.dataTransfer;
      if (!dt) return false;
      if (dt.files && dt.files.length > 0) return true;
      if (dt.types && Array.from(dt.types).includes("Files")) return true;
      return false;
    }

    targetEl.addEventListener("dragenter", (e) => {
      if (!hasDraggedFiles(e)) return;
      e.preventDefault();
      dragDepth += 1;
      if (!isBusyOrDisabled()) {
        targetEl.classList.add("is-drag-over");
      }
    });

    targetEl.addEventListener("dragover", (e) => {
      if (!hasDraggedFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) {
        e.dataTransfer.dropEffect = isBusyOrDisabled() ? "none" : "copy";
      }
      if (!isBusyOrDisabled()) {
        targetEl.classList.add("is-drag-over");
      }
    });

    targetEl.addEventListener("dragleave", (e) => {
      if (!targetEl.classList.contains("is-drag-over") && dragDepth <= 0) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0 || !targetEl.contains(e.relatedTarget)) {
        dragDepth = 0;
        targetEl.classList.remove("is-drag-over");
      }
    });

    targetEl.addEventListener("drop", (e) => {
      if (!hasDraggedFiles(e)) return;
      e.preventDefault();
      e.stopPropagation();
      dragDepth = 0;
      targetEl.classList.remove("is-drag-over");
      document.querySelectorAll(".is-drag-over").forEach((el) => el.classList.remove("is-drag-over"));
      if (isBusyOrDisabled()) return;
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      const acceptAttr = fileInput.getAttribute("accept") || fileInput.accept || "";
      if (!isAcceptedFile(file, acceptAttr)) {
        showToast(t("upload.unsupported_type", { name: file.name || "file", accept: acceptAttr }), "error");
        return;
      }
      onFile(file);
    });
  }

  function attachSmilesFileImport({
    fileInputId,
    mapperId,
    infoId,
    smilesColId,
    nameColId,
    targetColId = null,
    targetNoneKey = "scaffold.target_none",
    textareaId,
    infoKey,
    alwaysShowMapper = false,
    reconcileBySmiles = false,
    onApplied = null,
  }) {
    const fileInput = $(fileInputId);
    const mapper = $(mapperId);
    const infoEl = $(infoId);
    const smilesSel = $(smilesColId);
    const nameSel = $(nameColId);
    const targetSel = targetColId ? $(targetColId) : null;
    const textarea = $(textareaId);
    if (!fileInput || !mapper || !smilesSel || !nameSel || !textarea) {
      return {
        reset() {},
        getTargetPayload() { return null; },
        restoreTargets() {},
        exportTargetSnapshot() { return null; },
      };
    }

    const ctx = {
      data: null,
      fileName: "",
      appliedCount: 0,
      targetCol: "",
      targets: null,
      labelEntries: null,
      lastText: "",
    };

    function renderInfo() {
      if (!ctx.data || !infoEl) return;
      if (infoKey === "encode.csv_loaded") {
        infoEl.textContent = t("encode.csv_loaded", { name: ctx.fileName, rows: ctx.data.row_count });
      } else {
        infoEl.textContent = t(infoKey, { name: ctx.fileName, n: ctx.appliedCount });
      }
      const autoOpt = nameSel.querySelector('option[value=""]');
      if (autoOpt) autoOpt.textContent = t("encode.auto_number");
      if (targetSel) {
        const noneOpt = targetSel.querySelector('option[value=""]');
        if (noneOpt) noneOpt.textContent = t(targetNoneKey);
      }
    }

    function applyColumns(notify = false) {
      if (!ctx.data) return;
      const sCol = smilesSel.value;
      const nCol = nameSel.value;
      const tCol = targetSel ? targetSel.value : "";
      const molecules = ctx.data.rows
        .map((r, i) => {
          const smi = String(r[sCol] ?? "").trim();
          if (!smi) return null;
          const nm = nCol && r[nCol] ? String(r[nCol]).trim() : `Mol_${i + 1}`;
          const rawTarget = tCol ? (r[tCol] ?? "") : null;
          return { name: nm, smiles: smi, target: rawTarget };
        })
        .filter(Boolean);
      ctx.appliedCount = molecules.length;
      ctx.targetCol = tCol;
      ctx.targets = tCol ? molecules.map((m) => String(m.target ?? "").trim()) : null;
      ctx.labelEntries = tCol ? molecules.map((m, i) => [m.smiles, ctx.targets[i]]) : null;
      textarea.value = formatMoleculeLines(molecules);
      if (molecules.length) clearFieldError(textarea);
      ctx.lastText = textarea.value;
      renderInfo();
      if (typeof onApplied === "function") onApplied();
      saveWorkbenchState();
      if (notify) {
        showToast(t("encode.toast_imported", { n: molecules.length }));
      }
    }

    const labelEl = document.querySelector(`label[for="${fileInputId}"]`);

    function handleSmilesFile(file) {
      if (!file) return;
      return runPendingAction(
        labelEl,
        async () => {
          const fd = new FormData();
          fd.append("file", file);
          try {
            const data = await apiJson("/api/parse-csv", { method: "POST", body: fd });
            ctx.data = data;
            ctx.fileName = file.name;
            smilesSel.innerHTML = data.columns
              .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
              .join("");
            smilesSel.value = data.smiles_col;
            const nameOpts = [`<option value="">${escapeHtml(t("encode.auto_number"))}</option>`].concat(
              data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
            );
            nameSel.innerHTML = nameOpts.join("");
            const guessName = data.columns.find((c) => /name|id|compound|mol/i.test(c) && c !== data.smiles_col) || "";
            nameSel.value = guessName;
            if (targetSel) {
              const targetOpts = [`<option value="">${escapeHtml(t(targetNoneKey))}</option>`].concat(
                data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
              );
              targetSel.innerHTML = targetOpts.join("");
              const candidates = (data.target_candidates || data.columns.filter((c) => c !== data.smiles_col));
              const guessTarget = candidates.find((c) => c !== guessName && c !== data.smiles_col) || "";
              targetSel.value = guessTarget;
            }
            if (alwaysShowMapper || data.columns.length > 1) {
              mapper.classList.remove("hidden");
            } else {
              mapper.classList.add("hidden");
            }
            applyColumns(true);
          } catch (err) {
            showToast(err.message, "error");
          } finally {
            fileInput.value = "";
          }
        },
        { busyKey: "pending.importing", inputEl: fileInput }
      );
    }

    fileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      return handleSmilesFile(file);
    });

    attachFileDropzone(labelEl, fileInput, handleSmilesFile);
    attachFileDropzone(textarea, fileInput, handleSmilesFile);

    smilesSel.addEventListener("change", () => applyColumns(false));
    nameSel.addEventListener("change", () => applyColumns(false));
    if (targetSel) {
      targetSel.addEventListener("change", () => applyColumns(false));
    }

    state.smilesImporters.push({ rerender: renderInfo });

    return {
      reset() {
        ctx.data = null;
        ctx.fileName = "";
        ctx.appliedCount = 0;
        ctx.targetCol = "";
        ctx.targets = null;
        ctx.labelEntries = null;
        ctx.lastText = "";
        if (targetSel) targetSel.innerHTML = "";
        mapper.classList.add("hidden");
        if (infoEl) infoEl.textContent = "";
      },
      getTargetPayload(currentText) {
        if (!ctx.targetCol) return null;
        if (reconcileBySmiles) {
          if (!Array.isArray(ctx.labelEntries) || !ctx.labelEntries.length) return null;
          const text = typeof currentText === "string" ? currentText : textarea.value;
          const { smiles } = parseSmilesLines(text);
          if (!smiles.length) return null;
          const buckets = new Map();
          for (let i = 0; i < ctx.labelEntries.length; i++) {
            const entry = ctx.labelEntries[i];
            if (!Array.isArray(entry) || entry.length < 2) continue;
            const smi = String(entry[0] ?? "").trim();
            if (!smi) continue;
            const val = String(entry[1] ?? "").trim();
            let list = buckets.get(smi);
            if (!list) {
              list = [];
              buckets.set(smi, list);
            }
            list.push(val);
          }
          const cursors = new Map();
          const reconciled = [];
          let matchedCount = 0;
          for (let i = 0; i < smiles.length; i++) {
            const smi = smiles[i];
            const list = buckets.get(smi);
            const idx = cursors.get(smi) || 0;
            if (list && idx < list.length) {
              const val = list[idx];
              cursors.set(smi, idx + 1);
              reconciled.push(val);
              if (val !== "") matchedCount++;
            } else {
              reconciled.push("");
            }
          }
          if (matchedCount === 0) return null;
          const totalCount = smiles.length;
          return {
            targets: reconciled,
            target_col: ctx.targetCol,
            matchedCount,
            totalCount,
            unlabeledCount: totalCount - matchedCount,
          };
        }
        if (!Array.isArray(ctx.targets)) return null;
        if (typeof currentText === "string" && currentText !== ctx.lastText) return null;
        return { targets: ctx.targets.slice(), target_col: ctx.targetCol };
      },
      restoreTargets(column, values, entries = null) {
        ctx.targetCol = column ? String(column) : "";
        ctx.targets = Array.isArray(values) ? values.map((v) => String(v ?? "").trim()) : null;
        ctx.lastText = textarea.value;
        if (Array.isArray(entries)) {
          ctx.labelEntries = entries
            .filter((e) => Array.isArray(e) && e.length >= 2 && typeof e[0] === "string" && e[0].trim())
            .map(([smi, val]) => [smi.trim(), String(val ?? "").trim()]);
        } else if (ctx.targetCol && Array.isArray(ctx.targets)) {
          const { smiles } = parseSmilesLines(textarea.value);
          ctx.labelEntries = smiles.map((smi, i) => [smi, ctx.targets[i] ?? ""]);
        } else {
          ctx.labelEntries = null;
        }
      },
      exportTargetSnapshot() {
        if (!ctx.targetCol || !Array.isArray(ctx.labelEntries) || !ctx.labelEntries.length) return null;
        return {
          targetCol: ctx.targetCol,
          entries: ctx.labelEntries.map(([smi, val]) => [smi, val]),
        };
      },
    };
  }

  const encodeImporter = attachSmilesFileImport({
    fileInputId: "encode-file-input",
    mapperId: "encode-csv-mapper",
    infoId: "encode-csv-info",
    smilesColId: "encode-csv-smiles-col",
    nameColId: "encode-csv-name-col",
    textareaId: "encode-smiles-input",
    infoKey: "encode.csv_loaded",
    alwaysShowMapper: true,
    onApplied: () => {
      clearCleanUndo("encode");
      runInspect();
    },
  });

  $("btn-load-encode-preset").addEventListener("click", () => {
    if (!state.presets) return;
    const key = $("encode-preset-select").value;
    const preset = state.presets.encode_presets[key];
    if (!preset) return;
    clearCleanUndo("encode");
    $("encode-smiles-input").value = formatMoleculeLines(preset.items);
    clearFieldError($("encode-smiles-input"));
    encodeImporter.reset();
    runInspect();
    saveWorkbenchState();
  });

  function attachEncodeJob(jobId, initialJob = null) {
    const btn = $("btn-run-encode");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    clearJobRecoveryBanner("encode");
    $("encode-progress-card").classList.remove("hidden");
    $("encode-results").classList.add("hidden");
    pollJob(jobId, {
      slot: "encode",
      logEl: $("encode-log-box"),
      badgeEl: $("encode-status-badge"),
      cancelBtn: $("btn-cancel-encode"),
      progressMetaEl: $("encode-progress-meta"),
      progressBarEl: $("encode-progress-bar"),
      progressTextEl: $("encode-progress-text"),
      initialJob,
      onStatus: (status, job) => {
        state.lastEncodeStatus = status;
        state.lastEncodeQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        setControlBusy(btn, false);
        clearJobRecoveryBanner("encode");
        state.lastEncodeStatus = "done";
        renderEncodeResults(res);
        if (isChainBoundToJob("encode", jobId)) {
          handleEncodeChainDone(res, jobId);
        } else {
          showToast(t("encode.toast_done", { valid: res.valid_count, total: res.total_count }));
        }
      },
      onError: (errMsg, info) => {
        setControlBusy(btn, false);
        const cancelled = Boolean(info && info.cancelled);
        state.lastEncodeStatus = cancelled ? "cancelled" : "error";
        const failedJob = info?.job || (jobId ? { job_id: jobId } : null);
        if (cancelled) {
          clearJobRecoveryBanner("encode");
          if (isChainBoundToJob("encode", jobId)) {
            clearWorkflowChain();
          }
          showToast(errMsg, "info");
        } else {
          const toastOpts = showJobRecoveryBanner("encode", errMsg, failedJob);
          if (isChainBoundToJob("encode", jobId)) {
            pauseWorkflowChain(errMsg || t("common.job_failed"), { job: failedJob });
          }
          showToast(errMsg, "error", toastOpts);
        }
      },
    });
  }

  $("btn-cancel-encode").addEventListener("click", () => cancelJob(activeJobIds.encode, $("btn-cancel-encode")));

  async function submitEncodeJob({ fromChain = false, chainId = null } = {}) {
    if (fromChain && !isChainActive(chainId)) return null;
    if (isSlotBusy("encode")) {
      if (fromChain) {
        showToast(t("chain.slot_busy", { slot: chainStepLabel("encode") }), "error");
      }
      return null;
    }
    const { smiles, names } = parseSmilesLines($("encode-smiles-input").value);
    if (!smiles.length) {
      setFieldError($("encode-smiles-input"), t("encode.toast_no_smiles"), {
        i18nKey: "encode.toast_no_smiles",
      });
      return null;
    }
    clearFieldError($("encode-smiles-input"));

    const btn = $("btn-run-encode");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    if (fromChain && isChainActive(chainId)) {
      state.workflowChain.pendingSubmission = true;
      saveWorkflowChainSnapshot();
    }
    state.lastEncodeStatus = "queued";
    $("encode-progress-card").classList.remove("hidden");
    $("encode-results").classList.add("hidden");
    applyJobBadge($("encode-status-badge"), "queued", 0);
    $("encode-log-box").textContent = t("encode.submitting");

    try {
      const { job_id } = await apiJson("/api/encode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine: state.engine,
          smiles,
          names,
          num_conformers: Number($("enc-conformers").value) || 10,
          batch_size: Number($("enc-batch").value) || 16,
          chunk_size: Number($("enc-chunk").value) || 200,
          n_jobs: Number($("enc-jobs").value) || 4,
          save_prefix: $("enc-prefix").value || "zao_embeddings",
        }),
      });
      refreshQueue();
      if (fromChain) {
        if (isChainActive(chainId) && state.workflowChain.waitingForSlot === "encode") {
          state.workflowChain.activeJobId = job_id;
          state.workflowChain.pendingSubmission = false;
          saveWorkflowChainSnapshot();
          attachEncodeJob(job_id);
          return job_id;
        }
        attachEncodeJob(job_id);
        cancelJob(job_id);
        return null;
      }
      attachEncodeJob(job_id);
      return job_id;
    } catch (err) {
      return handleJobSubmitFailure("encode", err, { btn, fromChain, chainId });
    }
  }

  $("btn-run-encode").addEventListener("click", () => submitEncodeJob());

  function getVisibleEncodeRows() {
    const rows = state.lastEncodeResult?.rows || [];
    const statusFilter = $("encode-status-filter")?.value || "all";
    const query = ($("encode-search-input")?.value || "").trim().toLowerCase();
    return rows.filter((r) => {
      if (statusFilter === "valid" && !r.ok) return false;
      if (statusFilter === "nan" && r.ok) return false;
      if (query) {
        const name = String(r.name ?? "").toLowerCase();
        const smiles = String(r.smiles ?? "").toLowerCase();
        if (!name.includes(query) && !smiles.includes(query)) return false;
      }
      return true;
    });
  }

  function updateEncodeSelectionUi(visibleRows = null) {
    const rows = visibleRows || getVisibleEncodeRows();
    const selCount = rows.filter((r) => state.encodeSelected.has(r.index)).length;
    const metaEl = $("encode-selection-meta");
    if (metaEl) {
      metaEl.textContent = t("encode.selection_meta", { sel: selCount, total: rows.length });
    }
    const headerCb = $("encode-select-all");
    if (headerCb) {
      headerCb.checked = rows.length > 0 && selCount === rows.length;
      headerCb.indeterminate = selCount > 0 && selCount < rows.length;
    }
    refreshAllSmartNextSteps();
  }

  const encodePager = createPaginationController({
    barId: "encode-pagination",
    prevId: "btn-encode-prev",
    nextId: "btn-encode-next",
    infoId: "encode-page-info",
    getItems: getVisibleEncodeRows,
    onPageChange: drawEncodeTablePage,
  });

  function renderEncodeTablePage(options) {
    encodePager.render(options);
  }

  function drawEncodeTablePage({ slice, items: rows }) {
    if (!slice.length) {
      $("encode-result-tbody").innerHTML = `<tr><td colspan="7" class="muted-text" style="text-align:center;padding:16px;">${escapeHtml(t("encode.empty_filtered"))}</td></tr>`;
    } else {
      $("encode-result-tbody").innerHTML = slice
        .map((r) => {
          const checked = state.encodeSelected.has(r.index) ? " checked" : "";
          const st = r.ok ? `<span class="badge badge-ok">${escapeHtml(t("common.success"))}</span>` : `<span class="badge badge-err">NaN</span>`;
          const prev = r.preview.length ? r.preview.join(", ") : "-";
          return `<tr>
            <td class="col-check"><input type="checkbox" class="encode-row-check" data-idx="${r.index}" aria-label="${escapeHtml(t("encode.select_row_aria", { name: r.name }))}"${checked} /></td>
            <td>${r.index + 1}</td>
            <td>${escapeHtml(r.name)}</td>
            ${renderSmilesCell(r.smiles)}
            <td>${st}</td>
            <td class="mono-cell">${r.norm ?? "-"}</td>
            <td class="mono-cell">${escapeHtml(prev)}</td>
          </tr>`;
        })
        .join("");
    }

    updateEncodeSelectionUi(rows);
  }

  $("encode-status-filter")?.addEventListener("change", () => {
    encodePager.reset();
    if (state.lastEncodeResult) renderEncodeTablePage();
  });

  $("encode-search-input")?.addEventListener("input", () => {
    encodePager.reset();
    if (state.lastEncodeResult) renderEncodeTablePage();
  });

  $("encode-result-tbody")?.addEventListener("change", (e) => {
    const cb = e.target.closest(".encode-row-check");
    if (!cb) return;
    const idx = Number(cb.dataset.idx);
    if (cb.checked) state.encodeSelected.add(idx);
    else state.encodeSelected.delete(idx);
    updateEncodeSelectionUi();
  });

  $("encode-select-all")?.addEventListener("change", (e) => {
    const checked = e.target.checked;
    getVisibleEncodeRows().forEach((r) => {
      if (checked) state.encodeSelected.add(r.index);
      else state.encodeSelected.delete(r.index);
    });
    renderEncodeTablePage();
  });

  $("btn-encode-select-all")?.addEventListener("click", () => {
    getVisibleEncodeRows().forEach((r) => state.encodeSelected.add(r.index));
    renderEncodeTablePage();
  });

  $("btn-encode-clear")?.addEventListener("click", () => {
    state.encodeSelected.clear();
    renderEncodeTablePage();
  });

  function getSelectedEncodeRows() {
    return getVisibleEncodeRows().filter((r) => state.encodeSelected.has(r.index));
  }

  $("btn-encode-export-csv")?.addEventListener("click", () => {
    const selected = getSelectedEncodeRows();
    const stem = (state.lastEncodeResult?.output_npy_name || "encode").replace(/\.npy$/i, "");
    exportRowsToCsv({
      filename: `${stem}_selected.csv`,
      headers: ["index", "name", "smiles", "status", "l2_norm", "preview"],
      rows: selected.map((r) => [
        r.index + 1,
        r.name ?? "",
        r.smiles ?? "",
        r.ok ? "OK" : "NaN",
        r.norm ?? "",
        Array.isArray(r.preview) ? r.preview.join(", ") : "",
      ]),
    });
  });

  $("btn-encode-copy-smiles")?.addEventListener("click", () => {
    const selected = getSelectedEncodeRows();
    copySmilesList(selected.map((r) => r.smiles));
  });

  function sendEncodeSelectedTo(target) {
    const selected = getSelectedEncodeRows().filter((r) => r.smiles);
    if (!selected.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    const npyName = state.lastEncodeResult?.output_npy_name || "";
    const encodeStem = npyName ? npyName.replace(/\.npy$/i, "") : "";
    handoffToPanel(target, {
      molecules: selected.map((r) => ({ name: r.name, smiles: r.smiles })),
      library: target === "predict" && encodeStem ? encodeStem : undefined,
      returnTarget: target === "studio" || target === "wavelens" ? "encode" : undefined,
    });
  }

  $("btn-encode-to-predict")?.addEventListener("click", () => sendEncodeSelectedTo("predict"));
  $("btn-encode-to-scaffold")?.addEventListener("click", () => sendEncodeSelectedTo("scaffold"));
  $("btn-encode-to-wavelens")?.addEventListener("click", () => sendEncodeSelectedTo("wavelens"));
  $("btn-encode-to-studio")?.addEventListener("click", () => sendEncodeSelectedTo("studio"));

  function renderEncodeResults(res, { resetPage = true, refreshLibraries = true, preserveSelection = false, persist = true } = {}) {
    $("encode-results").classList.remove("hidden");
    $("res-enc-valid").textContent = `${res.valid_count} / ${res.total_count}`;
    $("res-enc-dim").textContent = String(res.dim);
    $("res-enc-time").textContent = `${res.elapsed_sec}s`;
    $("res-enc-vram").textContent = `${res.peak_vram_mib} MiB`;
    $("res-enc-backend").textContent = `${engineLabel(res.engine)} (${res.conformer_backend.toUpperCase()})`;
    $("dl-enc-npy").href = `/api/download/outputs/${encodeURIComponent(res.output_npy_name)}`;
    $("dl-enc-csv").href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;

    state.lastEncodeResult = res;
    if (!preserveSelection) {
      state.encodeSelected = new Set((res.rows || []).map((r) => r.index));
      const statusEl = $("encode-status-filter");
      if (statusEl) statusEl.value = "all";
      const searchEl = $("encode-search-input");
      if (searchEl) searchEl.value = "";
    }
    if (persist) saveSnapshot("encodeResult", res);
    if (resetPage) encodePager.reset();
    const stem = (res.output_npy_name || "").replace(/\.npy$/i, "");
    const bridgeBar = $("encode-bridge-bar");
    if (bridgeBar) {
      const hasLib = Boolean(stem && res.valid_count > 0);
      bridgeBar.classList.toggle("hidden", !hasLib);
      if (hasLib) {
        $("encode-bridge-meta").textContent = t("encode.bridge_meta", { stem, valid: res.valid_count });
      }
      renderSmartNextStepBar("encode", hasLib ? res : null);
    }
    if (refreshLibraries && stem && (activePanelId() === "panel-search" || activePanelId() === "panel-cluster")) {
      loadLibraries(stem).catch((err) => showToast(err.message, "error"));
    }

    renderCosineHeatmap(res.cosine);
    renderPcaPlot(res.pca);
    renderEncodeTablePage();
  }

  function renderCosineHeatmap(cosine) {
    const wrap = $("cosine-svg-wrap");
    const names = cosine?.names || [];
    const mat = cosine?.matrix || [];
    const n = names.length;
    if (!n) {
      wrap.innerHTML = `<div class="muted-text">${escapeHtml(t("encode.heatmap_empty"))}</div>`;
      return;
    }
    const padLeft = 82;
    const padTop = 18;
    const cell = Math.max(12, Math.min(34, Math.floor(280 / n)));
    const w = padLeft + n * cell + 20;
    const h = padTop + n * cell + 76;
    const [lo, hi] = getHeatEndpoints();

    if (n > CANVAS_HEATMAP_DIM_THRESHOLD) {
      const palette = getCanvasChartPalette();
      const labelStep = Math.max(1, Math.ceil(n / 15));
      const { ctx } = bindAccessibleCanvasChart(wrap, {
        width: w,
        height: h,
        ariaLabel: t("encode.heatmap_aria"),
        badgeText: t("chart.canvas_grid", { n }),
        count: n * n,
        cols: n,
        ringMode: "cell",
        getPointBox: (idx) => {
          const i = Math.floor(idx / n);
          const j = idx % n;
          return { x: padLeft + j * cell, y: padTop + i * cell, w: Math.max(2, cell - 1), h: Math.max(2, cell - 1) };
        },
        hitTest: (lx, ly) => {
          const j = Math.floor((lx - padLeft) / cell);
          const i = Math.floor((ly - padTop) / cell);
          if (i >= 0 && i < n && j >= 0 && j < n) return i * n + j;
          return -1;
        },
        getLabel: (idx) => {
          const i = Math.floor(idx / n);
          const j = idx % n;
          return `${names[i]} vs ${names[j]} : cos = ${Number(mat[i][j]).toFixed(4)}`;
        },
        onActivate: (_idx, _anchor, label) => {
          $("cos-hover-info").textContent = label;
        },
      });
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);
      const cellSize = Math.max(1, cell - 1);
      for (let i = 0; i < n; i++) {
        const y = padTop + i * cell;
        for (let j = 0; j < n; j++) {
          const val = mat[i][j];
          const tVal = Math.max(0, Math.min(1, (val + 0.1) / 1.1));
          ctx.fillStyle = heatColor(tVal, lo, hi);
          ctx.fillRect(padLeft + j * cell, y, cellSize, cellSize);
        }
      }
      ctx.fillStyle = palette.label;
      ctx.font = "10.5px sans-serif";
      for (let i = 0; i < n; i += labelStep) {
        const shortName = names[i].length > 10 ? names[i].slice(0, 9) + "…" : names[i];
        ctx.textAlign = "right";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(shortName, padLeft - 6, padTop + i * cell + cell * 0.68);
        ctx.save();
        ctx.translate(padLeft + i * cell + cell / 2, padTop + n * cell + 12);
        ctx.rotate((-40 * Math.PI) / 180);
        ctx.fillText(shortName, 0, 0);
        ctx.restore();
      }
      return;
    }

    let rects = "";
    let labels = "";
    for (let i = 0; i < n; i++) {
      const shortName = names[i].length > 10 ? names[i].slice(0, 9) + "…" : names[i];
      labels += `<text x="${padLeft - 6}" y="${padTop + i * cell + cell * 0.68}" text-anchor="end" font-size="10.5" class="chart-label">${escapeHtml(shortName)}</text>`;
      labels += `<text x="${padLeft + i * cell + cell / 2}" y="${padTop + n * cell + 12}" text-anchor="end" transform="rotate(-40 ${padLeft + i * cell + cell / 2} ${padTop + n * cell + 12})" font-size="10.5" class="chart-label">${escapeHtml(shortName)}</text>`;
      for (let j = 0; j < n; j++) {
        const val = mat[i][j];
        const tVal = Math.max(0, Math.min(1, (val + 0.1) / 1.1));
        rects += `<rect x="${padLeft + j * cell}" y="${padTop + i * cell}" width="${cell - 1}" height="${cell - 1}" rx="3" fill="${heatColor(tVal, lo, hi)}" data-i="${i}" data-j="${j}" data-v="${val.toFixed(4)}"></rect>`;
      }
    }

    wrap.innerHTML = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${rects}${labels}</svg>`;
    const svg = wrap.querySelector("svg");
    setChartSemantics(svg, t("encode.heatmap_aria"));
    bindAccessibleChart(svg, svg.querySelectorAll("rect"), {
      cols: n,
      getLabel: (rect) => {
        const i = Number(rect.dataset.i);
        const j = Number(rect.dataset.j);
        return `${names[i]} vs ${names[j]} : cos = ${rect.dataset.v}`;
      },
      onActivate: (rect) => {
        const i = Number(rect.dataset.i);
        const j = Number(rect.dataset.j);
        $("cos-hover-info").textContent = `${names[i]} vs ${names[j]} : cos = ${rect.dataset.v}`;
      },
    });
  }

  function renderPcaPlot(pca) {
    const wrap = $("pca-svg-wrap");
    const pts = pca?.points || [];
    if (!pts.length) {
      wrap.innerHTML = `<div class="muted-text">${escapeHtml(t("encode.pca_empty"))}</div>`;
      return;
    }
    const w = 440;
    const h = 300;
    const pad = 42;
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const rawSpanX = maxX - minX > 1e-6 ? maxX - minX : 1;
    const rawSpanY = maxY - minY > 1e-6 ? maxY - minY : 1;
    const padMinX = minX - rawSpanX * 0.1;
    const padSpanX = rawSpanX * 1.2;
    const padMinY = minY - rawSpanY * 0.1;
    const padSpanY = rawSpanY * 1.2;

    const mapX = (x) => pad + ((x - padMinX) / padSpanX) * (w - pad * 2);
    const mapY = (y) => h - pad - ((y - padMinY) / padSpanY) * (h - pad * 2);

    const r0 = ((pca.explained_ratio?.[0] || 0) * 100).toFixed(1);
    const r1 = ((pca.explained_ratio?.[1] || 0) * 100).toFixed(1);

    if (pts.length > CANVAS_MARK_THRESHOLD) {
      const palette = getCanvasChartPalette();
      const dotR = pts.length > 1500 ? 3 : 4;
      const coords = pts.map((p) => ({ x: mapX(p.x), y: mapY(p.y) }));
      const spatialIndex = buildPointSpatialIndex(coords, w, h);
      const { ctx } = bindAccessibleCanvasChart(wrap, {
        width: w,
        height: h,
        ariaLabel: t("encode.pca_aria"),
        badgeText: t("chart.canvas_pts", { n: pts.length.toLocaleString() }),
        count: pts.length,
        ringMode: "dot",
        getPointBox: (idx) => ({ x: coords[idx].x, y: coords[idx].y, r: dotR }),
        hitTest: (lx, ly) => queryPointSpatialIndex(spatialIndex, lx, ly, Math.max(9, dotR + 5)),
        getLabel: (idx) => {
          const p = pts[idx];
          return `${p.name} (L2=${p.norm?.toFixed(2) ?? "-"})`;
        },
        onActivate: (_idx, _anchor, label) => {
          $("pca-hover-info").textContent = label;
        },
      });
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);
      drawRoundedRect(ctx, pad, pad, w - pad * 2, h - pad * 2, 10);
      ctx.fillStyle = palette.frame;
      ctx.fill();
      ctx.strokeStyle = palette.frameStroke;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = palette.label;
      ctx.font = "11.5px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`PC1 (${r0}%)`, w / 2, h - 10);
      ctx.save();
      ctx.translate(14, h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(`PC2 (${r1}%)`, 0, 0);
      ctx.restore();

      ctx.fillStyle = palette.accent;
      ctx.strokeStyle = palette.dotRing;
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.85;
      for (let i = 0; i < coords.length; i++) {
        const pt = coords[i];
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, dotR, 0, Math.PI * 2);
        ctx.fill();
        if (pts.length <= 1500) ctx.stroke();
      }
      ctx.globalAlpha = 1;
      return;
    }

    let circles = "";
    pts.forEach((p) => {
      const cxNum = mapX(p.x);
      const cyNum = mapY(p.y);
      const cx = cxNum.toFixed(1);
      const cy = cyNum.toFixed(1);
      const shortName = p.name.length > 12 ? p.name.slice(0, 11) + "…" : p.name;
      circles += `<circle cx="${cx}" cy="${cy}" r="6" class="chart-dot" stroke-width="1.5" data-name="${escapeHtml(p.name)}" data-smi="${escapeHtml(p.smiles)}" data-norm="${p.norm?.toFixed(2) ?? '-'}"></circle>`;
      if (pts.length <= 25) {
        const flipLeft = cxNum > w - pad - 72;
        const tx = (flipLeft ? cxNum - 9 : cxNum + 9).toFixed(1);
        const anchor = flipLeft ? "end" : "start";
        circles += `<text x="${tx}" y="${(cyNum + 3.5).toFixed(1)}" text-anchor="${anchor}" font-size="10.5" class="chart-label strong">${escapeHtml(shortName)}</text>`;
      }
    });

    wrap.innerHTML = `
      <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
        <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" rx="10" class="chart-frame"></rect>
        <text x="${w / 2}" y="${h - 10}" text-anchor="middle" font-size="11.5" class="chart-label">PC1 (${r0}%)</text>
        <text x="14" y="${h / 2}" text-anchor="middle" transform="rotate(-90 14 ${h / 2})" font-size="11.5" class="chart-label">PC2 (${r1}%)</text>
        ${circles}
      </svg>`;

    const svg = wrap.querySelector("svg");
    setChartSemantics(svg, t("encode.pca_aria"));
    bindAccessibleChart(svg, svg.querySelectorAll("circle"), {
      getLabel: (c) => `${c.dataset.name} (L2=${c.dataset.norm})`,
      onActivate: (c) => {
        $("pca-hover-info").textContent = `${c.dataset.name} (L2=${c.dataset.norm})`;
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Tab 2: Train & Predict
  // ---------------------------------------------------------------------------

  function renderTrainDatasetStatus({ refreshMatch = true } = {}) {
    syncRecipeButtons();
    const statusEl = $("train-dataset-status");
    const info = state.lastTrainDatasetInfo;
    if (!statusEl || !info) return;
    statusEl.classList.remove("status-warn");
    if (info.mode === "esol") {
      statusEl.textContent = t("train.esol_loaded", { n: info.count });
    } else if (info.mode === "csv_loaded") {
      statusEl.textContent = t("train.csv_loaded", { name: info.fileName, rows: info.rowCount });
    } else if (info.mode === "ready") {
      if (info.skipped > 0) {
        statusEl.textContent = t("train.data_ready_skipped", {
          n: info.count,
          skipped: info.skipped,
          sCol: info.sCol,
          tCol: info.tCol,
        });
        statusEl.classList.add("status-warn");
      } else {
        statusEl.textContent = t("train.data_ready", { n: info.count, sCol: info.sCol, tCol: info.tCol });
      }
    } else if (info.mode === "handoff") {
      statusEl.textContent = t("train.handoff_loaded", {
        n: info.count,
        source: info.source || t("nav.scaffold"),
        tCol: info.tCol || "target",
      });
    } else if (info.mode === "replay") {
      statusEl.textContent = t("train.replay_loaded", { n: info.count });
    } else if (info.mode === "missing") {
      statusEl.textContent = t("train.no_dataset");
    }
    if (refreshMatch) {
      updateTrainLibraryMatch();
    }
  }

  let trainAutoMatchPromise = null;
  let predAutoMatchPromise = null;
  let predictHandoffSeq = 0;
  let predLibMatchTimer = null;
  const AUTO_MATCH_SUBMIT_WAIT_MS = 1500;

  function cancelTrainAutoMatch() {
    trainAutoMatchRunner.abort();
    trainAutoMatchPromise = null;
  }

  function cancelPredictAutoMatch() {
    predictAutoMatchRunner.abort();
    predAutoMatchPromise = null;
  }

  async function awaitPendingAutoMatch(panel, timeoutMs = AUTO_MATCH_SUBMIT_WAIT_MS) {
    const isTrain = panel === "train";
    const runner = isTrain ? trainAutoMatchRunner : predictAutoMatchRunner;
    const activePromise = isTrain ? trainAutoMatchPromise : predAutoMatchPromise;
    if (!runner.isPending() || !activePromise) return { waited: false, timedOut: false };
    let timedOut = false;
    await Promise.race([
      activePromise.catch(() => null),
      new Promise((resolve) => {
        setTimeout(() => {
          timedOut = true;
          resolve();
        }, timeoutMs);
      }),
    ]);
    return { waited: true, timedOut: timedOut && runner.isPending() };
  }

  function computeSmilesInputSig(smiles) {
    if (!Array.isArray(smiles) || !smiles.length) return "";
    return `${smiles.length}:${smiles.join("\n")}`;
  }

  function formatLibrarySuggestionText(libRec) {
    if (!libRec) return "";
    if (libRec.matched >= libRec.total && libRec.total > 0) {
      return t("rec.lib_match_all", {
        library: libRec.library,
        matched: libRec.matched,
        total: libRec.total,
      });
    }
    const pct = Math.max(1, Math.round((libRec.coverage || (libRec.total ? libRec.matched / libRec.total : 0)) * 100));
    return t("rec.lib_match_partial", {
      library: libRec.library,
      matched: libRec.matched,
      total: libRec.total,
      pct,
    });
  }

  async function maybeAutoMatchTrainLibrary() {
    const useZao = $("tr-use-zao")?.checked ?? true;
    const sel = $("tr-library-select");
    const statusEl = $("tr-library-match-status");
    const smiles = state.trainDataset?.smiles || [];
    if (!useZao || !sel || sel.value || !smiles.length) {
      cancelTrainAutoMatch();
      if (state.trainLibrarySuggestion) {
        state.trainLibrarySuggestion = null;
        renderTrainRecommendations();
      }
      return;
    }
    const sig = computeSmilesInputSig(smiles);
    if (state.dismissedLibrarySuggestions.train === sig || state.manualLibraryLock.train === sig) {
      cancelTrainAutoMatch();
      if (state.trainLibrarySuggestion) {
        state.trainLibrarySuggestion = null;
        renderTrainRecommendations();
      }
      return;
    }
    if (state.trainLibrarySuggestion && state.trainLibrarySuggestion.inputSig === sig) {
      renderTrainRecommendations();
      return;
    }
    applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
      key: "train.reuse_library_checking",
      cls: "is-checking",
    });
    const runPromise = (async () => {
      try {
        const outcome = await trainAutoMatchRunner.run(({ signal }) =>
          apiJson("/api/libraries/best-match", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ smiles }),
            signal,
          })
        );
        if (outcome.stale || outcome.aborted) return;
        const res = outcome.result;
        if (!($("tr-use-zao")?.checked ?? true)) return;
        if ($("tr-library-select")?.value) return;
        const currentSig = computeSmilesInputSig(state.trainDataset?.smiles || []);
        if (
          currentSig !== sig ||
          state.dismissedLibrarySuggestions.train === sig ||
          state.manualLibraryLock.train === sig
        ) {
          return;
        }
        const truncated = Boolean(res?.truncated);
        if (res && res.library && Number(res.matched || 0) > 0) {
          const matched = Number(res.matched);
          const total = Number(res.total || smiles.length);
          state.trainLibrarySuggestion = {
            library: res.library,
            matched,
            total,
            unmatched: Number(res.unmatched || 0),
            coverage: Number(res.coverage || 0),
            dim: res.dim || 2048,
            truncated,
            inputSig: sig,
          };
          state.dismissedRecs.train = false;
          applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
            key: truncated ? "train.reuse_library_auto_found_truncated" : "train.reuse_library_auto_found",
            vars: { library: res.library, matched, total },
            cls: truncated ? "is-partial" : "is-matched",
          });
        } else {
          state.trainLibrarySuggestion = null;
          applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
            key: truncated ? "train.reuse_library_auto_truncated" : "train.reuse_library_hint",
            cls: truncated ? "is-partial" : null,
          });
        }
        renderTrainRecommendations();
      } catch (err) {
        if (!($("tr-use-zao")?.checked ?? true) || $("tr-library-select")?.value) return;
        const currentSig = computeSmilesInputSig(state.trainDataset?.smiles || []);
        if (currentSig !== sig) return;
        if (state.trainLibrarySuggestion) {
          state.trainLibrarySuggestion = null;
          renderTrainRecommendations();
        }
        applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
          key: "train.reuse_library_error",
          rawMsg: err?.message || "",
          cls: "is-error",
        });
      }
    })();
    trainAutoMatchPromise = runPromise;
    try {
      await runPromise;
    } finally {
      if (trainAutoMatchPromise === runPromise) {
        trainAutoMatchPromise = null;
      }
    }
  }

  async function maybeAutoMatchPredictLibrary() {
    const sel = $("pred-library-select");
    const statusEl = $("pred-library-match-status");
    const { smiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
    if (!sel || sel.value || !smiles.length) {
      cancelPredictAutoMatch();
      if (state.predictLibrarySuggestion) {
        state.predictLibrarySuggestion = null;
        renderPredictRecommendations();
      }
      return;
    }
    const sig = computeSmilesInputSig(smiles);
    if (state.dismissedLibrarySuggestions.predict === sig || state.manualLibraryLock.predict === sig) {
      cancelPredictAutoMatch();
      if (state.predictLibrarySuggestion) {
        state.predictLibrarySuggestion = null;
        renderPredictRecommendations();
      }
      return;
    }
    if (state.predictLibrarySuggestion && state.predictLibrarySuggestion.inputSig === sig) {
      renderPredictRecommendations();
      return;
    }
    applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
      key: "predict.reuse_library_checking",
      cls: "is-checking",
    });
    const runPromise = (async () => {
      try {
        const outcome = await predictAutoMatchRunner.run(({ signal }) =>
          apiJson("/api/libraries/best-match", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ smiles }),
            signal,
          })
        );
        if (outcome.stale || outcome.aborted) return;
        const res = outcome.result;
        if ($("pred-library-select")?.value) return;
        const currentSmiles = parseSmilesLines($("pred-smiles-input")?.value || "").smiles;
        const currentSig = computeSmilesInputSig(currentSmiles);
        if (
          currentSig !== sig ||
          state.dismissedLibrarySuggestions.predict === sig ||
          state.manualLibraryLock.predict === sig
        ) {
          return;
        }
        const truncated = Boolean(res?.truncated);
        if (res && res.library && Number(res.matched || 0) > 0) {
          const matched = Number(res.matched);
          const total = Number(res.total || smiles.length);
          state.predictLibrarySuggestion = {
            library: res.library,
            matched,
            total,
            unmatched: Number(res.unmatched || 0),
            coverage: Number(res.coverage || 0),
            dim: res.dim || 2048,
            truncated,
            inputSig: sig,
          };
          state.dismissedRecs.predict = false;
          applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
            key: truncated ? "predict.reuse_library_auto_found_truncated" : "predict.reuse_library_auto_found",
            vars: { library: res.library, matched, total },
            cls: truncated ? "is-partial" : "is-matched",
          });
        } else {
          state.predictLibrarySuggestion = null;
          applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
            key: truncated ? "predict.reuse_library_auto_truncated" : "predict.reuse_library_hint",
            cls: truncated ? "is-partial" : null,
          });
        }
        renderPredictRecommendations();
      } catch (err) {
        if ($("pred-library-select")?.value) return;
        const currentSmiles = parseSmilesLines($("pred-smiles-input")?.value || "").smiles;
        if (computeSmilesInputSig(currentSmiles) !== sig) return;
        if (state.predictLibrarySuggestion) {
          state.predictLibrarySuggestion = null;
          renderPredictRecommendations();
        }
        applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
          key: "predict.reuse_library_error",
          rawMsg: err?.message || "",
          cls: "is-error",
        });
      }
    })();
    predAutoMatchPromise = runPromise;
    try {
      await runPromise;
    } finally {
      if (predAutoMatchPromise === runPromise) {
        predAutoMatchPromise = null;
      }
    }
  }

  async function applyLibrarySuggestion(panel) {
    const isTrain = panel === "train";
    const suggestion = isTrain ? state.trainLibrarySuggestion : state.predictLibrarySuggestion;
    const sel = $(isTrain ? "tr-library-select" : "pred-library-select");
    if (!suggestion || !suggestion.library || !sel) return;
    const triggerBtn = $(isTrain ? "btn-apply-train-lib-rec" : "btn-apply-predict-lib-rec");
    const card = $(isTrain ? "train-rec-card" : "predict-rec-card");
    const panelEl = card?.closest(".tab-panel") || $("panel-train");
    const focusIntent = ZaoFocus.captureFocusIntent(triggerBtn, card || panelEl);
    const stem = suggestion.library;
    if (!Array.from(sel.options).some((o) => o.value === stem)) {
      await ensureLibrariesLoaded({ loadMolecules: false });
      if (!Array.from(sel.options).some((o) => o.value === stem)) {
        await loadLibraries(undefined, { loadMolecules: false });
      }
    }
    if (!Array.from(sel.options).some((o) => o.value === stem)) return;
    const inputs = isTrain ? state.trainDataset?.smiles : parseSmilesLines($("pred-smiles-input").value).smiles;
    const currentSuggestion = isTrain ? state.trainLibrarySuggestion : state.predictLibrarySuggestion;
    if (sel.value || suggestion.inputSig !== computeSmilesInputSig(inputs) ||
        !currentSuggestion || currentSuggestion.library !== stem || currentSuggestion.inputSig !== suggestion.inputSig) return;
    sel.value = stem;
    saveWorkbenchState();
    ZaoFocus.restoreFocusFromIntent(focusIntent, {
      preferredEl: sel,
      container: card || panelEl,
      fallbackEl: panelEl || $("main-content"),
    });
    if (isTrain) {
      cancelTrainAutoMatch();
      state.trainLibrarySuggestion = null;
      renderTrainRecommendations();
      updateTrainLibraryMatch();
    } else {
      cancelPredictAutoMatch();
      state.predictLibrarySuggestion = null;
      renderPredictRecommendations();
      updatePredictLibraryMatch();
    }
  }

  function dismissLibrarySuggestion(panel) {
    const isTrain = panel === "train";
    const smiles = isTrain
      ? state.trainDataset?.smiles || []
      : parseSmilesLines($("pred-smiles-input")?.value || "").smiles;
    const sig = computeSmilesInputSig(smiles);
    if (isTrain) {
      cancelTrainAutoMatch();
      state.dismissedLibrarySuggestions.train = sig;
      state.trainLibrarySuggestion = null;
      renderTrainRecommendations();
    } else {
      cancelPredictAutoMatch();
      state.dismissedLibrarySuggestions.predict = sig;
      state.predictLibrarySuggestion = null;
      renderPredictRecommendations();
    }
  }

  function renderLibraryMatchStatus(statusEl, matchState) {
    if (!statusEl || !matchState) return;
    statusEl.classList.remove("is-matched", "is-partial", "is-checking", "is-error");
    if (matchState.cls) statusEl.classList.add(matchState.cls);
    const vars = matchState.rawMsg !== undefined
      ? { msg: matchState.rawMsg ? tx(matchState.rawMsg) : t("common.failed") }
      : matchState.vars;
    statusEl.textContent = t(matchState.key, vars);
  }

  function applyLibraryMatchStatus(statusEl, stateKey, matchState) {
    state[stateKey] = matchState;
    renderLibraryMatchStatus(statusEl, matchState);
  }

  function renderReuseLibraryDropdowns({ refreshMatch = true } = {}) {
    const usableLibs = (state.libraries || []).filter((l) => l.usable);
    for (const [selId, noneKey, savedStem] of [
      ["tr-library-select", "train.reuse_library_none", state.savedTrainLibrary],
      ["pred-library-select", "predict.reuse_library_none", state.savedPredictLibrary],
    ]) {
      const sel = $(selId);
      if (!sel) continue;
      const keep = sel.value || savedStem;
      const opts = [`<option value="">${escapeHtml(t(noneKey))}</option>`];
      for (const lib of usableLibs) {
        const label = t("train.reuse_library_option", {
          stem: lib.stem,
          n: lib.n_molecules ?? "?",
          dim: lib.dim ?? 2048,
        });
        opts.push(`<option value="${escapeHtml(lib.stem)}">${escapeHtml(label)}</option>`);
      }
      sel.innerHTML = opts.join("");
      if (keep && usableLibs.some((l) => l.stem === keep)) {
        sel.value = keep;
      } else {
        sel.value = "";
      }
    }
    if (state.librariesLoaded) {
      state.savedTrainLibrary = null;
      state.savedPredictLibrary = null;
    }
    if (refreshMatch) {
      updateTrainLibraryMatch();
      updatePredictLibraryMatch();
    }
  }

  async function updateTrainLibraryMatch() {
    const sel = $("tr-library-select");
    const statusEl = $("tr-library-match-status");
    const useZao = $("tr-use-zao")?.checked ?? true;
    if (!sel || !statusEl) {
      trainLibraryMatchRunner.abort();
      return;
    }
    sel.disabled = !useZao;
    if (!useZao) {
      trainLibraryMatchRunner.abort();
      cancelTrainAutoMatch();
      if (state.trainLibrarySuggestion) {
        state.trainLibrarySuggestion = null;
        renderTrainRecommendations();
      }
      applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
        key: "train.reuse_library_zao_off",
        cls: null,
      });
      return;
    }
    const stem = sel.value;
    const smiles = state.trainDataset?.smiles || [];
    if (!stem || !smiles.length) {
      trainLibraryMatchRunner.abort();
      applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
        key: "train.reuse_library_hint",
        cls: null,
      });
      if (!stem && smiles.length) {
        maybeAutoMatchTrainLibrary();
      } else {
        cancelTrainAutoMatch();
        if (state.trainLibrarySuggestion) {
          state.trainLibrarySuggestion = null;
          renderTrainRecommendations();
        }
      }
      return;
    }
    cancelTrainAutoMatch();
    if (state.trainLibrarySuggestion) {
      state.trainLibrarySuggestion = null;
      renderTrainRecommendations();
    }
    applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
      key: "train.reuse_library_checking",
      cls: "is-checking",
    });
    let isCurrentRef = () => false;
    try {
      const outcome = await trainLibraryMatchRunner.run(({ signal, isCurrent }) => {
        isCurrentRef = isCurrent;
        return apiJson(`/api/libraries/${encodeURIComponent(stem)}/match`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles }),
          signal,
        });
      });
      if (outcome.stale || outcome.aborted || sel.value !== stem || !($("tr-use-zao")?.checked ?? true)) return;
      const res = outcome.result;
      if (res.matched === res.total && res.total > 0) {
        applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
          key: "train.reuse_library_all",
          vars: { matched: res.matched, total: res.total },
          cls: "is-matched",
        });
      } else if (res.matched > 0) {
        applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
          key: "train.reuse_library_partial",
          vars: { matched: res.matched, total: res.total, unmatched: res.unmatched },
          cls: "is-partial",
        });
      } else {
        applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
          key: "train.reuse_library_none_matched",
          vars: { total: res.total },
          cls: null,
        });
      }
    } catch (err) {
      if (isAbortError(err) || !isCurrentRef() || sel.value !== stem || !($("tr-use-zao")?.checked ?? true)) return;
      applyLibraryMatchStatus(statusEl, "trainLibraryMatchState", {
        key: "train.reuse_library_error",
        rawMsg: err?.message || "",
        cls: "is-error",
      });
    }
  }

  async function updatePredictLibraryMatch() {
    const sel = $("pred-library-select");
    const statusEl = $("pred-library-match-status");
    if (!sel || !statusEl) {
      predictLibraryMatchRunner.abort();
      return;
    }
    const stem = sel.value;
    const { smiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
    if (!stem || !smiles.length) {
      predictLibraryMatchRunner.abort();
      applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
        key: "predict.reuse_library_hint",
        cls: null,
      });
      if (!stem && smiles.length) {
        maybeAutoMatchPredictLibrary();
      } else {
        cancelPredictAutoMatch();
        if (state.predictLibrarySuggestion) {
          state.predictLibrarySuggestion = null;
          renderPredictRecommendations();
        }
      }
      return;
    }
    cancelPredictAutoMatch();
    if (state.predictLibrarySuggestion) {
      state.predictLibrarySuggestion = null;
      renderPredictRecommendations();
    }
    applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
      key: "predict.reuse_library_checking",
      cls: "is-checking",
    });
    let isCurrentRef = () => false;
    try {
      const outcome = await predictLibraryMatchRunner.run(({ signal, isCurrent }) => {
        isCurrentRef = isCurrent;
        return apiJson(`/api/libraries/${encodeURIComponent(stem)}/match`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles }),
          signal,
        });
      });
      if (outcome.stale || outcome.aborted || sel.value !== stem) return;
      const res = outcome.result;
      if (res.matched === res.total && res.total > 0) {
        applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
          key: "predict.reuse_library_all",
          vars: { matched: res.matched, total: res.total },
          cls: "is-matched",
        });
      } else if (res.matched > 0) {
        applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
          key: "predict.reuse_library_partial",
          vars: { matched: res.matched, total: res.total, unmatched: res.unmatched },
          cls: "is-partial",
        });
      } else {
        applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
          key: "predict.reuse_library_none_matched",
          vars: { total: res.total },
          cls: null,
        });
      }
    } catch (err) {
      if (isAbortError(err) || !isCurrentRef() || sel.value !== stem) return;
      applyLibraryMatchStatus(statusEl, "predictLibraryMatchState", {
        key: "predict.reuse_library_error",
        rawMsg: err?.message || "",
        cls: "is-error",
      });
    }
  }

  $("tr-library-select")?.addEventListener("change", () => {
    state.savedTrainLibrary = null;
    state.manualLibraryLock.train = computeSmilesInputSig(state.trainDataset?.smiles || []);
    state.trainLibrarySuggestion = null;
    cancelTrainAutoMatch();
    renderTrainRecommendations();
    updateTrainLibraryMatch();
  });
  $("tr-use-zao")?.addEventListener("change", () => updateTrainLibraryMatch());
  $("pred-library-select")?.addEventListener("change", () => {
    predictHandoffSeq += 1;
    state.savedPredictLibrary = null;
    const { smiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
    state.manualLibraryLock.predict = computeSmilesInputSig(smiles);
    state.predictLibrarySuggestion = null;
    cancelPredictAutoMatch();
    renderPredictRecommendations();
    updatePredictLibraryMatch();
  });
  $("pred-smiles-input")?.addEventListener("input", () => {
    predictHandoffSeq += 1;
    cancelPredictAutoMatch();
    clearTimeout(predLibMatchTimer);
    predLibMatchTimer = setTimeout(() => {
      predLibMatchTimer = null;
      updatePredictLibraryMatch();
    }, 250);
  });
  $("btn-apply-train-lib-rec")?.addEventListener("click", () => applyLibrarySuggestion("train"));
  $("btn-dismiss-train-lib-rec")?.addEventListener("click", () => dismissLibrarySuggestion("train"));
  $("btn-apply-predict-lib-rec")?.addEventListener("click", () => applyLibrarySuggestion("predict"));
  $("btn-dismiss-predict-lib-rec")?.addEventListener("click", () => dismissLibrarySuggestion("predict"));

  $("btn-apply-predict-model-rec")?.addEventListener("click", () => applyPredictModelRecommendation());
  $("btn-add-predict-models-rec")?.addEventListener("click", () => selectTopCompatibleModels());
  $("btn-dismiss-predict-model-rec")?.addEventListener("click", () => {
    const { smiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
    state.dismissedModelSuggestionSig = computeSmilesInputSig(smiles);
    renderPredictRecommendations();
  });

  $("btn-toggle-multi-model")?.addEventListener("click", () => {
    const panel = $("pred-multi-model-panel");
    const btn = $("btn-toggle-multi-model");
    if (!panel || !btn) return;
    const willOpen = panel.classList.contains("hidden");
    state.predictMultiPanelOpen = willOpen;
    panel.classList.toggle("hidden", !willOpen);
    btn.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) {
      const primary = $("pred-model-select")?.value;
      if (primary && state.predictSelectedModels.size === 0) {
        state.predictSelectedModels.add(primary);
      }
      renderMultiModelPicker();
    }
  });

  $("pred-multi-model-list")?.addEventListener("change", (e) => {
    const cb = e.target.closest(".pred-multi-model-check");
    if (!cb) return;
    const name = cb.value;
    const maxN = state.maxScreeningModels || 10;
    if (cb.checked) {
      if (state.predictSelectedModels.size >= maxN) {
        cb.checked = false;
        showToast(t("predict.multi_limit_toast", { max: maxN }), "error");
        return;
      }
      state.predictSelectedModels.add(name);
    } else {
      state.predictSelectedModels.delete(name);
    }
    cb.closest(".multi-model-item")?.classList.toggle("is-selected", cb.checked);
    updatePredictRunButtonLabel();
  });

  $("btn-pred-multi-select-top")?.addEventListener("click", () => selectTopCompatibleModels());
  $("btn-pred-multi-clear")?.addEventListener("click", () => {
    state.predictSelectedModels.clear();
    const panel = $("pred-multi-model-panel");
    const btn = $("btn-toggle-multi-model");
    state.predictMultiPanelOpen = false;
    if (panel) panel.classList.add("hidden");
    if (btn) btn.setAttribute("aria-expanded", "false");
    renderMultiModelPicker();
  });

  const CLIENT_IMBALANCE_RATIO_THRESHOLD = 0.35;

  function inferClientTargetProfile(values, column = "") {
    const cleaned = [];
    for (let i = 0; i < (values || []).length; i++) {
      const v = values[i];
      if (v === undefined || v === null) continue;
      const s = String(v).trim();
      if (!s) continue;
      const lower = s.toLowerCase();
      if (lower === "nan" || lower === "none" || lower === "null" || lower === "na") continue;
      cleaned.push(s);
    }
    const n = cleaned.length;
    if (n === 0) {
      return {
        column,
        inferred_task: "regression",
        unique_count: 0,
        non_empty_count: 0,
        is_binary: false,
        class_balance_ratio: null,
        imbalanced: false,
        recommended_scoring: "r2",
      };
    }

    const counts = new Map();
    for (let i = 0; i < n; i++) {
      const s = cleaned[i];
      counts.set(s, (counts.get(s) || 0) + 1);
    }
    const uniqueCount = counts.size;

    const parsedUnique = [];
    let allNumeric = true;
    for (const s of counts.keys()) {
      const val = Number(s);
      if (!Number.isFinite(val)) {
        allNumeric = false;
        break;
      }
      parsedUnique.push(val);
    }

    let inferredTask = "regression";
    const allIntegers = allNumeric && parsedUnique.every((v) => Number.isInteger(v));
    if (!allNumeric) {
      inferredTask = "classification";
    } else if (uniqueCount <= 2 && (allIntegers || n > uniqueCount)) {
      inferredTask = "classification";
    } else if (uniqueCount <= 10 && n >= 20 && uniqueCount / n <= 0.2 && allIntegers) {
      inferredTask = "classification";
    }

    if (inferredTask === "regression") {
      return {
        column,
        inferred_task: "regression",
        unique_count: uniqueCount,
        non_empty_count: n,
        is_binary: false,
        class_balance_ratio: null,
        imbalanced: false,
        recommended_scoring: "r2",
      };
    }

    const isBinary = uniqueCount === 2;
    let balanceRatio = null;
    let imbalanced = false;
    if (uniqueCount >= 2) {
      let minCount = Infinity;
      let maxCount = 0;
      counts.forEach((cnt) => {
        if (cnt < minCount) minCount = cnt;
        if (cnt > maxCount) maxCount = cnt;
      });
      balanceRatio = maxCount > 0 ? Math.round((minCount / maxCount) * 10000) / 10000 : null;
      imbalanced = Boolean(balanceRatio !== null && balanceRatio < CLIENT_IMBALANCE_RATIO_THRESHOLD);
    }
    const recommendedScoring = isBinary
      ? imbalanced
        ? "average_precision"
        : "roc_auc"
      : "f1_macro";

    return {
      column,
      inferred_task: "classification",
      unique_count: uniqueCount,
      non_empty_count: n,
      is_binary: isBinary,
      class_balance_ratio: balanceRatio,
      imbalanced,
      recommended_scoring: recommendedScoring,
    };
  }

  function applyInferredTrainTargetProfile(profile, { notifyScoring = false, reformatDataset = true } = {}) {
    if (!profile || !profile.non_empty_count || !profile.inferred_task) return;
    if (state.dirtyFields.train.has("tr-task-type")) return;
    const taskEl = $("tr-task-type");
    if (!taskEl) return;
    const targetTask = profile.inferred_task === "classification" ? "classification" : "regression";
    const changed = taskEl.value !== targetTask;
    taskEl.value = targetTask;
    const autodetectEl = $("tr-task-autodetect");
    if (autodetectEl) {
      autodetectEl.classList.toggle("hidden", targetTask !== "classification");
    }
    syncTrainScoringOptions({ notify: notifyScoring, persist: false });
    if (changed && reformatDataset) {
      if (state.trainCsvData) {
        rebuildTrainDataset({ autoDetectTask: false, notify: false });
      } else if (state.trainDataset && Array.isArray(state.trainDataset.y)) {
        if (targetTask === "classification") {
          state.trainDataset.y = state.trainDataset.y.map((v) => String(v).trim());
        } else {
          const nextSmiles = [];
          const nextY = [];
          const nextNames = [];
          for (let i = 0; i < state.trainDataset.smiles.length; i++) {
            const num = Number(String(state.trainDataset.y[i]).trim());
            if (!Number.isFinite(num)) continue;
            nextSmiles.push(state.trainDataset.smiles[i]);
            nextY.push(num);
            nextNames.push(state.trainDataset.names[i]);
          }
          state.trainDataset = { smiles: nextSmiles, y: nextY, names: nextNames };
        }
        syncRecipeButtons();
        saveWorkbenchState();
        saveTrainDatasetSnapshot();
      }
    }
  }

  async function runTrainPreflight(smiles, y, names) {
    state.trainPreflight = null;
    state.trainPreflightError = null;
    state.trainPreflightLoading = Boolean(smiles?.length);
    state.dismissedRecs.train = false;
    if (!state.trainPreflightLoading) {
      trainPreflightRunner.abort();
      renderTrainRecommendations();
      return { ok: false, stale: true };
    }
    renderTrainRecommendations();
    let isCurrentRef = () => false;
    try {
      const outcome = await trainPreflightRunner.run(({ signal, isCurrent }) => {
        isCurrentRef = isCurrent;
        return apiJson("/api/preflight", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles, y: y || null, names: names || null, scaffolds: ["generic"] }),
          signal,
        });
      });
      if (outcome.stale) return { ok: false, stale: true };
      const res = outcome.result;
      state.trainPreflight = res;
      if (res.target_profile) {
        state.trainTargetProfile = res.target_profile;
        applyInferredTrainTargetProfile(res.target_profile, { notifyScoring: false, reformatDataset: true });
      }
      state.trainPreflightLoading = false;
      renderTrainRecommendations();
      return { ok: true, result: res };
    } catch (err) {
      if (isAbortError(err) || !isCurrentRef()) return { ok: false, stale: true };
      state.trainPreflight = null;
      const errMsg = err?.message || t("common.job_failed");
      state.trainPreflightError = errMsg;
      state.trainPreflightLoading = false;
      renderTrainRecommendations();
      showToast(t("rec.preflight_error", { msg: errMsg }), "error");
      return { ok: false, error: errMsg };
    }
  }

  function buildTrainDatasetFromCsv(csvData, sCol, tCol, taskType) {
    const smiles = [];
    const y = [];
    let skipped = 0;
    const isReg = taskType === "regression";
    const rows = Array.isArray(csvData?.rows) ? csvData.rows : [];
    rows.forEach((r) => {
      const smi = String(r[sCol] ?? "").trim();
      const rawY = String(r[tCol] ?? "").trim();
      if (!smi || rawY === "") return;
      if (isReg) {
        const num = Number(rawY);
        if (!Number.isFinite(num)) {
          skipped += 1;
          return;
        }
        smiles.push(smi);
        y.push(num);
      } else {
        smiles.push(smi);
        y.push(rawY);
      }
    });
    return {
      dataset: { smiles, y, names: smiles.map((_, i) => `Row_${i + 1}`) },
      skipped,
    };
  }

  function rebuildTrainDataset({ autoDetectTask = false, notify = false } = {}) {
    if (!state.trainCsvData) return;
    const sCol = $("train-smiles-col").value;
    const tCol = $("train-target-col").value;
    state.trainTargetProfile = state.trainCsvData.target_profiles?.[tCol] || null;
    const autodetectEl = $("tr-task-autodetect");
    let autoSwitched = false;

    if (autoDetectTask) {
      let hasNonNumeric = false;
      for (let i = 0; i < state.trainCsvData.rows.length; i++) {
        const r = state.trainCsvData.rows[i];
        const smi = String(r[sCol] ?? "").trim();
        const rawY = String(r[tCol] ?? "").trim();
        if (!smi || rawY === "") continue;
        if (!Number.isFinite(Number(rawY))) {
          hasNonNumeric = true;
          break;
        }
      }
      if (hasNonNumeric) {
        $("tr-task-type").value = "classification";
        if (autodetectEl) autodetectEl.classList.remove("hidden");
        autoSwitched = true;
        showToast(t("train.toast_autodetect_clf", { col: tCol }));
      } else if (autodetectEl) {
        autodetectEl.classList.add("hidden");
      }
    }
    syncTrainScoringOptions({ notify: autoSwitched, persist: false });

    const { dataset, skipped } = buildTrainDatasetFromCsv(
      state.trainCsvData,
      sCol,
      tCol,
      $("tr-task-type").value
    );

    clearCleanUndo("train");
    state.trainDataset = dataset;
    state.trainDatasetCleaned = false;
    if (dataset.smiles.length) clearFieldError($("train-file-input"));
    state.lastTrainDatasetInfo = { mode: "ready", count: dataset.smiles.length, skipped, sCol, tCol };
    renderTrainDatasetStatus();
    saveWorkbenchState();
    saveTrainDatasetSnapshot();
    if (notify && !autoSwitched) {
      showToast(t("train.data_ready_toast", { n: dataset.smiles.length }));
    }
  }

  function triggerTrainCsvPreflight({ autoDetectTask = false, notify = false, updateModelName = false } = {}) {
    if (!state.trainCsvData) return;
    const sCol = $("train-smiles-col").value;
    const tCol = $("train-target-col").value;
    state.trainTargetProfile = state.trainCsvData.target_profiles?.[tCol] || null;
    const rawSmiles = [];
    const rawY = [];
    const rawNames = [];
    state.trainCsvData.rows.forEach((r, idx) => {
      const smi = String(r[sCol] ?? "").trim();
      const val = String(r[tCol] ?? "").trim();
      if (!smi) return;
      rawSmiles.push(smi);
      rawY.push(val);
      rawNames.push(`Row_${idx + 1}`);
    });
    rebuildTrainDataset({ autoDetectTask, notify });
    if (updateModelName) {
      maybeApplyContextualModelName({
        fileName: state.trainCsvFileName,
        targetCol: tCol,
        taskType: $("tr-task-type").value,
      });
      saveWorkbenchState();
    }
    runTrainPreflight(rawSmiles, rawY, rawNames);
  }

  $("btn-load-esol-demo").addEventListener("click", () => {
    if (!state.presets) return;
    const rows = state.presets.train_demo_esol;
    state.trainCsvData = null;
    state.trainDatasetCleaned = false;
    state.trainCsvFileName = "esol_demo_24.csv";
    state.trainTargetProfile = null;
    state.trainPreflight = null;
    cancelTrainAutoMatch();
    state.trainLibrarySuggestion = null;
    clearCleanUndo("train");
    state.trainDataset = {
      smiles: rows.map((r) => r.smiles),
      y: rows.map((r) => r.logS),
      names: rows.map((r) => r.name),
    };
    renderTrainRecommendations();
    $("tr-task-type").value = "regression";
    $("tr-scoring").value = "auto";
    syncTrainScoringOptions({ notify: false, persist: false });
    if (!state.dirtyFields.train.has("tr-model-name")) {
      $("tr-model-name").value = resolveUniqueModelStem("esol_solubility_model");
    }
    hideTrainOverwriteGuard();
    renderTrainModelNameCollisionHint();
    renderTrainRecommendations();
    $("tr-cv").value = "5";
    $("train-csv-mapper").classList.add("hidden");
    const autodetectEl = $("tr-task-autodetect");
    if (autodetectEl) autodetectEl.classList.add("hidden");
    state.lastTrainDatasetInfo = { mode: "esol", count: rows.length };
    clearFieldError($("train-file-input"));
    renderTrainDatasetStatus();
    saveWorkbenchState();
    saveTrainDatasetSnapshot();
    showToast(t("train.esol_toast"));
    runTrainPreflight(state.trainDataset.smiles, state.trainDataset.y, state.trainDataset.names);
  });

  const trainFileInput = $("train-file-input");
  const trainFileLabel = document.querySelector('label[for="train-file-input"]');

  function handleTrainFile(file) {
    if (!file) return;
    return runPendingAction(
      trainFileLabel,
      async () => {
        const fd = new FormData();
        fd.append("file", file);
        try {
          const data = await apiJson("/api/parse-csv", { method: "POST", body: fd });
          state.trainCsvData = data;
          syncLens();
          state.trainCsvFileName = file.name;
          state.trainPreflight = null;
          state.dismissedRecs.train = false;
          $("train-smiles-col").innerHTML = data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
          $("train-smiles-col").value = data.smiles_col;
          $("train-target-col").innerHTML = data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
          if (data.target_candidates.length) {
            $("train-target-col").value = data.target_candidates[0];
          }
          $("train-csv-mapper").classList.remove("hidden");
          triggerTrainCsvPreflight({ autoDetectTask: true, notify: true, updateModelName: true });
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          if (trainFileInput) trainFileInput.value = "";
        }
      },
      { busyKey: "pending.importing", inputEl: trainFileInput }
    );
  }

  trainFileInput?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    return handleTrainFile(file);
  });

  attachFileDropzone(trainFileLabel, trainFileInput, handleTrainFile);
  attachFileDropzone(trainFileLabel?.closest(".toolbar-row"), trainFileInput, handleTrainFile);

  $("train-smiles-col").addEventListener("change", () => triggerTrainCsvPreflight({ autoDetectTask: false, notify: false }));
  $("train-target-col").addEventListener("change", () => triggerTrainCsvPreflight({ autoDetectTask: true, notify: false, updateModelName: true }));
  $("tr-model-name")?.addEventListener("input", () => {
    hideTrainOverwriteGuard();
    renderTrainModelNameCollisionHint();
    renderTrainRecommendations();
  });
  $("tr-model-name")?.addEventListener("change", () => {
    hideTrainOverwriteGuard();
    renderTrainModelNameCollisionHint();
    renderTrainRecommendations();
  });
  $("btn-apply-tr-model-version")?.addEventListener("click", () => {
    const next = $("btn-apply-tr-model-version")?.dataset.suggestedName || getTrainModelNameCollision()?.suggestedName;
    if (next) applySuggestedTrainModelName(next, { focusInput: true });
  });
  $("btn-apply-train-name-version")?.addEventListener("click", () => {
    const next = $("btn-apply-train-name-version")?.dataset.suggestedName || getTrainModelNameCollision()?.suggestedName;
    if (next) applySuggestedTrainModelName(next, { focusInput: true });
  });
  $("btn-train-guard-version")?.addEventListener("click", () => {
    const next = $("btn-train-guard-version")?.dataset.suggestedName || getTrainModelNameCollision()?.suggestedName;
    if (next) {
      applySuggestedTrainModelName(next, { notify: false });
    }
    void submitTrainJob({ onConflict: "version" });
  });
  $("btn-train-guard-overwrite")?.addEventListener("click", () => {
    hideTrainOverwriteGuard();
    void submitTrainJob({ onConflict: "overwrite" });
  });
  $("btn-train-guard-cancel")?.addEventListener("click", () => {
    hideTrainOverwriteGuard({ restoreFocus: true });
  });
  $("tr-task-type").addEventListener("change", () => {
    const autodetectEl = $("tr-task-autodetect");
    if (autodetectEl) autodetectEl.classList.add("hidden");
    syncTrainScoringOptions({ notify: true, persist: false });
    rebuildTrainDataset({ autoDetectTask: false, notify: false });
    saveWorkbenchState();
  });

  function attachTrainJob(jobId, initialJob = null) {
    const btn = $("btn-run-train");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    clearJobRecoveryBanner("train");
    $("train-progress-wrap").classList.remove("hidden");
    $("train-results").classList.add("hidden");
    pollJob(jobId, {
      slot: "train",
      logEl: $("train-log-box"),
      badgeEl: $("train-status-badge"),
      cancelBtn: $("btn-cancel-train"),
      progressMetaEl: $("train-progress-meta"),
      progressBarEl: $("train-progress-bar"),
      progressTextEl: $("train-progress-text"),
      runningLabel: t("train.status_training"),
      doneLabel: t("train.status_done"),
      skipDoneSystemRefresh: true,
      initialJob,
      onStatus: (status, job) => {
        state.lastTrainStatus = status;
        state.lastTrainQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        setControlBusy(btn, false);
        clearJobRecoveryBanner("train");
        state.lastTrainStatus = "done";
        renderTrainResults(res);
        if (isChainBoundToJob("train", jobId)) {
          handleTrainChainDone(res, jobId);
        } else {
          refreshSystem(false, { preferredModelName: res.model_name });
          showToast(t("train.toast_saved", { name: res.model_name }));
        }
      },
      onError: (errMsg, info) => {
        setControlBusy(btn, false);
        const cancelled = Boolean(info && info.cancelled);
        state.lastTrainStatus = cancelled ? "cancelled" : "error";
        const failedJob = info?.job || (jobId ? { job_id: jobId } : null);
        if (cancelled) {
          clearJobRecoveryBanner("train");
          if (isChainBoundToJob("train", jobId)) {
            clearWorkflowChain();
          }
          showToast(errMsg, "info");
        } else {
          const toastOpts = showJobRecoveryBanner("train", errMsg, failedJob);
          if (isChainBoundToJob("train", jobId)) {
            pauseWorkflowChain(errMsg || t("common.job_failed"), { job: failedJob });
          }
          showToast(errMsg, "error", toastOpts);
        }
      },
    });
  }

  $("btn-cancel-train").addEventListener("click", () => cancelJob(activeJobIds.train, $("btn-cancel-train")));

  async function submitTrainJob({ fromChain = false, chainId = null, autoRun = false, onConflict = null } = {}) {
    if (fromChain && !isChainActive(chainId)) return null;
    if (isSlotBusy("train")) {
      if (fromChain) {
        showToast(t("chain.slot_busy", { slot: chainStepLabel("train") }), "error");
      }
      return null;
    }
    if (!state.trainDataset || !state.trainDataset.smiles.length) {
      const fileInput = $("train-file-input");
      setFieldError(fileInput, t("train.toast_need_data"), {
        i18nKey: "train.toast_need_data",
        anchor: fileInput.closest(".toolbar-row"),
        visualTarget: document.querySelector('label[for="train-file-input"]'),
        statusTarget: $("train-dataset-status"),
      });
      return null;
    }
    clearFieldError($("train-file-input"));
    const isAuto = Boolean(fromChain || autoRun);
    const conflictPolicy = onConflict || (isAuto ? "version" : null);
    if (!conflictPolicy) {
      const collision = getTrainModelNameCollision();
      if (collision) {
        showTrainOverwriteGuard(collision, { focus: true });
        return null;
      }
    }
    hideTrainOverwriteGuard();
    const resolvedConflictPolicy = conflictPolicy || "version";
    const btn = $("btn-run-train");
    const useZaoNow = $("tr-use-zao").checked;
    if (useZaoNow && !$("tr-library-select")?.value && trainAutoMatchRunner.isPending()) {
      setControlBusy(btn, true, { busyKey: "pending.checking" });
      const waitInfo = await awaitPendingAutoMatch("train", AUTO_MATCH_SUBMIT_WAIT_MS);
      if (fromChain && !isChainActive(chainId)) {
        setControlBusy(btn, false);
        return null;
      }
      if (waitInfo.timedOut) {
        applyLibraryMatchStatus($("tr-library-match-status"), "trainLibraryMatchState", {
          key: "train.reuse_library_auto_timeout",
          cls: "is-partial",
        });
      } else if (
        !$("tr-library-select")?.value &&
        state.trainLibrarySuggestion &&
        state.trainLibrarySuggestion.matched > 0
      ) {
        await applyLibrarySuggestion("train");
      }
    }
    setControlBusy(btn, true, { busyKey: "pending.running" });
    const scoringVal = $("tr-scoring").value;
    const trainLibrary = $("tr-use-zao").checked ? ($("tr-library-select")?.value || null) : null;
    if (fromChain && isChainActive(chainId)) {
      state.workflowChain.pendingSubmission = true;
      state.workflowChain.trainLibrary = trainLibrary || "";
      saveWorkflowChainSnapshot();
    }
    state.lastTrainStatus = "queued";
    $("train-progress-wrap").classList.remove("hidden");
    $("train-results").classList.add("hidden");
    applyJobBadge($("train-status-badge"), "queued", 0);
    $("train-log-box").textContent = t("train.log_start");

    const sourceDataset =
      state.lastTrainDatasetInfo?.mode === "esol"
        ? "ESOL Demo"
        : state.lastTrainDatasetInfo?.mode === "handoff" && state.lastTrainDatasetInfo?.source
          ? String(state.lastTrainDatasetInfo.source)
          : state.trainCsvFileName || null;

    try {
      const trainResp = await apiJson("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine: state.engine,
          smiles: state.trainDataset.smiles,
          y: state.trainDataset.y,
          task_type: $("tr-task-type").value,
          model_name: $("tr-model-name").value || "zao_model",
          on_conflict: resolvedConflictPolicy,
          n_trials: Number($("tr-trials").value) || 10,
          cv: Number($("tr-cv").value) || 5,
          scoring: scoringVal && scoringVal !== "auto" ? scoringVal : null,
          search_blocks: $("tr-search-blocks").checked,
          use_zao: $("tr-use-zao").checked,
          use_mordred: $("tr-use-mordred").checked,
          batch_size: Number($("tr-batch").value) || 16,
          chunk_size: Number(state.hardwareProfile?.chunk_size) || (state.engine === "wsl2" ? 200 : 500),
          n_jobs: Number($("tr-jobs").value) || 4,
          library: trainLibrary,
          source_dataset: sourceDataset,
        }),
      });
      const job_id = trainResp.job_id;
      if (trainResp.model_name && $("tr-model-name") && $("tr-model-name").value !== trainResp.model_name) {
        $("tr-model-name").value = trainResp.model_name;
        renderTrainModelNameCollisionHint();
        renderTrainRecommendations();
        saveWorkbenchState();
      }
      if (trainResp.conflict_resolved && trainResp.model_name && !fromChain) {
        showToast(t("train.conflict_autoversion_toast", { name: trainResp.model_name }), "info");
      }
      refreshQueue();
      if (fromChain) {
        if (isChainActive(chainId) && state.workflowChain.waitingForSlot === "train") {
          state.workflowChain.activeJobId = job_id;
          state.workflowChain.pendingSubmission = false;
          saveWorkflowChainSnapshot();
          attachTrainJob(job_id);
          return job_id;
        }
        attachTrainJob(job_id);
        cancelJob(job_id);
        return null;
      }
      attachTrainJob(job_id);
      return job_id;
    } catch (err) {
      return handleJobSubmitFailure("train", err, { btn, fromChain, chainId });
    }
  }

  $("btn-run-train").addEventListener("click", () => submitTrainJob());

  const MAX_CLF_MATRIX_CLASSES = 8;

  function truncateSmilesLabel(smi, maxLen = 32) {
    const s = String(smi || "").trim();
    if (!s) return "";
    return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
  }

  function formatParityPointTip(p) {
    const actual = Number(p.actual);
    const pred = Number(p.predicted);
    const resid = pred - actual;
    const residStr = `${resid >= 0 ? "+" : ""}${resid.toFixed(2)}`;
    const smi = truncateSmilesLabel(p.smiles);
    if (smi) {
      return t("train.parity_tip_smiles", {
        smiles: smi,
        actual: actual.toFixed(2),
        pred: pred.toFixed(2),
        resid: residStr,
      });
    }
    return t("train.parity_tip_resid", {
      actual: actual.toFixed(2),
      pred: pred.toFixed(2),
      resid: residStr,
    });
  }

  function renderParityPointActions(point) {
    const bar = $("parity-point-actions");
    if (!bar) return;
    const smi = String(point?.smiles || "").trim();
    if (!smi) {
      bar.innerHTML = "";
      bar.classList.add("hidden");
      return;
    }
    bar.innerHTML = `
      <span class="parity-point-smiles" title="${escapeHtml(smi)}">${escapeHtml(truncateSmilesLabel(smi, 40))}</span>
      <button type="button" class="btn btn-secondary btn-xs" data-parity-action="copy">${escapeHtml(t("train.parity_action_copy"))}</button>
      <button type="button" class="btn btn-secondary btn-xs" data-parity-action="studio">${escapeHtml(t("train.parity_action_studio"))}</button>
      <button type="button" class="btn btn-secondary btn-xs" data-parity-action="search">${escapeHtml(t("train.parity_action_search"))}</button>
    `;
    bar.classList.remove("hidden");
    bar.querySelector('[data-parity-action="copy"]')?.addEventListener("click", async () => {
      await copyTextToClipboard(smi);
      showToast(t("train.parity_copied", { smiles: truncateSmilesLabel(smi, 28) }), "ok");
    });
    bar.querySelector('[data-parity-action="studio"]')?.addEventListener("click", () => {
      handoffToPanel("studio", {
        molecules: [{ name: truncateSmilesLabel(smi, 24), smiles: smi }],
      });
    });
    bar.querySelector('[data-parity-action="search"]')?.addEventListener("click", () => {
      handoffToPanel("search", {
        molecules: [{ name: truncateSmilesLabel(smi, 24), smiles: smi }],
        querySmiles: smi,
        queryName: truncateSmilesLabel(smi, 24),
      });
    });
  }

  async function handleParityPointSelect(point, label) {
    const parityInfo = $("parity-hover-info");
    if (parityInfo && label) parityInfo.textContent = label;
    renderParityPointActions(point);
    const smi = String(point?.smiles || "").trim();
    if (smi) {
      try {
        await copyTextToClipboard(smi);
        showToast(t("train.parity_copied", { smiles: truncateSmilesLabel(smi, 28) }), "ok");
      } catch {
        // Clipboard may be unavailable in restricted contexts; action bar remains usable.
      }
    }
  }

  function renderClassificationSummaryHtml(summary, { maxClasses = MAX_CLF_MATRIX_CLASSES } = {}) {
    if (!summary || !Array.isArray(summary.labels) || !summary.labels.length || !Array.isArray(summary.confusion_matrix)) {
      return "";
    }
    const allLabels = summary.labels;
    const allMatrix = summary.confusion_matrix;
    const allPerClass = Array.isArray(summary.per_class) ? summary.per_class : [];
    const totalClasses = allLabels.length;

    let selectedIdx = allLabels.map((_, idx) => idx);
    let capped = false;
    if (totalClasses > maxClasses) {
      capped = true;
      const bySupport = selectedIdx
        .map((idx) => ({
          idx,
          support: Number(allPerClass[idx]?.support ?? (allMatrix[idx] || []).reduce((acc, v) => acc + Number(v || 0), 0)),
        }))
        .sort((a, b) => (b.support !== a.support ? b.support - a.support : a.idx - b.idx))
        .slice(0, maxClasses)
        .map((item) => item.idx)
        .sort((a, b) => a - b);
      selectedIdx = bySupport;
    }

    const shownLabels = selectedIdx.map((i) => String(allLabels[i]));
    const matrixHeaders = shownLabels.map((lbl) => `<th scope="col">${escapeHtml(lbl)}</th>`).join("");
    const matrixRows = selectedIdx
      .map((rIdx, pos) => {
        const rowVals = selectedIdx.map((cIdx) => Number(allMatrix[rIdx]?.[cIdx] ?? 0));
        const rowSum = rowVals.reduce((acc, v) => acc + v, 0);
        const cells = rowVals
          .map((cnt, cPos) => {
            const isDiag = cPos === pos;
            const ratio = rowSum > 0 ? cnt / rowSum : 0;
            let cls = "clf-cell-zero";
            let style = "";
            if (cnt > 0) {
              cls = isDiag ? "clf-cell-diag" : "clf-cell-off";
              const pct = Math.round(12 + ratio * 34);
              const colorVar = isDiag ? "var(--accent)" : "var(--warn)";
              style = ` style="background: color-mix(in srgb, ${colorVar} ${pct}%, transparent);"`;
            }
            return `<td class="${cls}"${style}>${cnt}</td>`;
          })
          .join("");
        return `<tr><th scope="row">${escapeHtml(shownLabels[pos])}</th>${cells}</tr>`;
      })
      .join("");

    const perClassRows = selectedIdx
      .map((idx, pos) => {
        const item = allPerClass[idx] || {};
        const prec = item.precision !== undefined ? Number(item.precision).toFixed(3) : "-";
        const rec = item.recall !== undefined ? Number(item.recall).toFixed(3) : "-";
        const f1 = item.f1 !== undefined ? Number(item.f1).toFixed(3) : "-";
        const sup = item.support !== undefined ? Number(item.support) : "-";
        return `<tr>
          <th scope="row">${escapeHtml(shownLabels[pos])}</th>
          <td>${prec}</td>
          <td>${rec}</td>
          <td>${f1}</td>
          <td>${sup}</td>
        </tr>`;
      })
      .join("");

    const capNote = capped
      ? `<div class="clf-cap-note">${escapeHtml(t("train.clf_matrix_capped", { shown: selectedIdx.length, total: totalClasses }))}</div>`
      : "";

    return `
      <div class="clf-summary-wrap" data-clf-summary="true">
        <div>
          <div class="clf-section-title">${escapeHtml(t("train.clf_matrix_title"))}</div>
          <div class="clf-table-scroll" tabindex="0" role="region" aria-label="${escapeHtml(t("train.clf_matrix_title"))}">
            <table class="clf-matrix-table">
              <caption class="sr-only">${escapeHtml(t("train.clf_matrix_caption"))}</caption>
              <thead>
                <tr>
                  <th scope="col">${escapeHtml(t("train.clf_matrix_axis"))}</th>
                  ${matrixHeaders}
                </tr>
              </thead>
              <tbody>${matrixRows}</tbody>
            </table>
          </div>
          ${capNote}
        </div>
        <div>
          <div class="clf-section-title">${escapeHtml(t("train.clf_per_class_title"))}</div>
          <div class="clf-table-scroll" tabindex="0" role="region" aria-label="${escapeHtml(t("train.clf_per_class_title"))}">
            <table class="clf-metrics-table">
              <caption class="sr-only">${escapeHtml(t("train.clf_per_class_caption"))}</caption>
              <thead>
                <tr>
                  <th scope="col">${escapeHtml(t("train.clf_col_class"))}</th>
                  <th scope="col">${escapeHtml(t("train.clf_col_precision"))}</th>
                  <th scope="col">${escapeHtml(t("train.clf_col_recall"))}</th>
                  <th scope="col">${escapeHtml(t("train.clf_col_f1"))}</th>
                  <th scope="col">${escapeHtml(t("train.clf_col_support"))}</th>
                </tr>
              </thead>
              <tbody>${perClassRows}</tbody>
            </table>
          </div>
        </div>
      </div>
    `;
  }

  function detectTrainOverfitting(res) {
    if (!res || !res.metrics || !res.cv_scores) return null;
    const cvVals = Object.values(res.cv_scores)
      .map((v) => Number(v))
      .filter((v) => Number.isFinite(v));
    if (!cvVals.length) return null;
    const bestCv = Math.max(...cvVals);
    const taskType = res.task_type || (res.metrics.r2 !== undefined ? "regression" : "classification");

    if (taskType === "classification") {
      const inSample = Number(res.metrics.f1_weighted ?? res.metrics.accuracy);
      if (!Number.isFinite(inSample) || bestCv < 0 || bestCv > 1.05) return null;
      const gap = inSample - bestCv;
      if (gap >= 0.12) {
        return {
          descKey: "train.overfit_desc_clf",
          vars: { train: inSample.toFixed(3), cv: bestCv.toFixed(3), gap: gap.toFixed(3) },
        };
      }
      return null;
    }

    if (bestCv < 0) {
      const cvErr = Math.abs(bestCv);
      const inSampleErr = Number(res.metrics.rmse ?? res.metrics.mae);
      if (Number.isFinite(inSampleErr) && inSampleErr >= 0 && cvErr > 0) {
        const ratio = inSampleErr > 1e-9 ? cvErr / inSampleErr : Infinity;
        if (ratio >= 1.5 && cvErr - inSampleErr >= 0.05) {
          return {
            descKey: "train.overfit_desc_err",
            vars: { train: inSampleErr.toFixed(3), cv: cvErr.toFixed(3) },
          };
        }
      }
      return null;
    }

    const inSampleR2 = Number(res.metrics.r2);
    if (Number.isFinite(inSampleR2) && bestCv <= 1.05) {
      const gap = inSampleR2 - bestCv;
      if (gap >= 0.15) {
        return {
          descKey: "train.overfit_desc_r2",
          vars: { train: inSampleR2.toFixed(3), cv: bestCv.toFixed(3), gap: gap.toFixed(3) },
        };
      }
    }
    return null;
  }

  function renderTrainDiagnostics(res) {
    const wrap = $("train-diagnostics-wrap");
    if (!wrap) return;
    const overfit = detectTrainOverfitting(res);
    if (!overfit) {
      wrap.innerHTML = "";
      wrap.classList.add("hidden");
      return;
    }
    wrap.innerHTML = `
      <div class="callout callout-warn" role="status">
        <strong>${escapeHtml(t("train.overfit_title"))}</strong>
        <div>${escapeHtml(t(overfit.descKey, overfit.vars))}</div>
        <div class="muted-text" style="margin-top: 4px;">${escapeHtml(t("train.overfit_next_steps"))}</div>
        <div class="train-diag-actions">
          <button type="button" class="btn btn-secondary btn-xs" data-train-diag-action="predict">${escapeHtml(t("train.overfit_action_predict"))}</button>
          <button type="button" class="btn btn-secondary btn-xs" data-train-diag-action="cv">${escapeHtml(t("train.overfit_action_cv"))}</button>
        </div>
      </div>
    `;
    wrap.classList.remove("hidden");
    wrap.querySelector('[data-train-diag-action="predict"]')?.addEventListener("click", () => {
      $("btn-train-to-predict")?.click();
    });
    wrap.querySelector('[data-train-diag-action="cv"]')?.addEventListener("click", () => {
      const cvEl = $("tr-cv");
      if (cvEl) {
        cvEl.focus();
        cvEl.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    });
  }

  function renderParityPlot(parity, res = state.lastTrainResult) {
    const wrap = $("parity-svg-wrap");
    const parityInfo = $("parity-hover-info");
    const pointActions = $("parity-point-actions");
    if (pointActions) {
      pointActions.innerHTML = "";
      pointActions.classList.add("hidden");
    }
    if (parity && parity.length) {
      const pts = parity;
      const w = 380;
      const h = 250;
      const pad = 38;
      const vals = pts.flatMap((p) => [p.actual, p.predicted]);
      const lo = Math.min(...vals);
      const hi = Math.max(...vals);
      const span = hi - lo > 1e-6 ? hi - lo : 1;
      const mx = (v) => pad + ((v - lo) / span) * (w - pad * 2);
      const my = (v) => h - pad - ((v - lo) / span) * (h - pad * 2);

      if (parityInfo) {
        parityInfo.classList.remove("hidden");
        parityInfo.textContent = t("train.parity_hover");
      }

      if (pts.length > CANVAS_MARK_THRESHOLD) {
        const palette = getCanvasChartPalette();
        const dotR = pts.length > 1500 ? 2.8 : 3.5;
        const coords = pts.map((p) => ({ x: mx(p.actual), y: my(p.predicted) }));
        const spatialIndex = buildPointSpatialIndex(coords, w, h);
        const { ctx } = bindAccessibleCanvasChart(wrap, {
          width: w,
          height: h,
          ariaLabel: t("train.parity_aria"),
          badgeText: t("chart.canvas_pts", { n: pts.length.toLocaleString() }),
          count: pts.length,
          ringMode: "dot",
          getPointBox: (idx) => ({ x: coords[idx].x, y: coords[idx].y, r: dotR }),
          hitTest: (lx, ly) => queryPointSpatialIndex(spatialIndex, lx, ly, Math.max(9, dotR + 5)),
          getLabel: (idx) => formatParityPointTip(pts[idx]),
          onActivate: (_idx, _anchor, label) => {
            if (parityInfo) parityInfo.textContent = label;
          },
          onSelect: (idx) => {
            const p = pts[idx];
            if (p) handleParityPointSelect(p, formatParityPointTip(p));
          },
        });
        if (!ctx) return;
        ctx.clearRect(0, 0, w, h);
        drawRoundedRect(ctx, pad, pad, w - pad * 2, h - pad * 2, 10);
        ctx.fillStyle = palette.frame;
        ctx.fill();
        ctx.strokeStyle = palette.frameStroke;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = palette.guide;
        ctx.lineWidth = 1.2;
        ctx.moveTo(pad, h - pad);
        ctx.lineTo(w - pad, pad);
        ctx.stroke();
        ctx.restore();

        ctx.fillStyle = palette.label;
        ctx.font = "11px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(t("train.parity_x"), w / 2, h - 10);
        ctx.save();
        ctx.translate(14, h / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(t("train.parity_y"), 0, 0);
        ctx.restore();

        ctx.fillStyle = palette.accent;
        ctx.globalAlpha = 0.68;
        for (let i = 0; i < coords.length; i++) {
          const pt = coords[i];
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, dotR, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalAlpha = 1;
        return;
      }

      const dots = pts
        .map((p, idx) => {
          const tipText = formatParityPointTip(p);
          return `<circle cx="${mx(p.actual).toFixed(1)}" cy="${my(p.predicted).toFixed(1)}" r="4.5" class="chart-dot soft" data-idx="${idx}" data-tip="${escapeHtml(tipText)}"><title>${escapeHtml(tipText)}</title></circle>`;
        })
        .join("");

      wrap.innerHTML = `
        <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
          <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" rx="10" class="chart-frame"></rect>
          <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" class="chart-guide" stroke-dasharray="4 4"></line>
          <text x="${w / 2}" y="${h - 10}" text-anchor="middle" font-size="11" class="chart-label">${escapeHtml(t("train.parity_x"))}</text>
          <text x="14" y="${h / 2}" text-anchor="middle" transform="rotate(-90 14 ${h / 2})" font-size="11" class="chart-label">${escapeHtml(t("train.parity_y"))}</text>
          ${dots}
        </svg>`;

      const svg = wrap.querySelector("svg");
      setChartSemantics(svg, t("train.parity_aria"));
      bindAccessibleChart(svg, svg.querySelectorAll("circle"), {
        getLabel: (c) => c.dataset.tip,
        onActivate: (c) => {
          if (parityInfo) parityInfo.textContent = c.dataset.tip;
        },
        onSelect: (c) => {
          const p = pts[Number(c.dataset.idx)];
          if (p) handleParityPointSelect(p, c.dataset.tip);
        },
      });
    } else if (res?.classification_summary) {
      if (parityInfo) parityInfo.classList.add("hidden");
      wrap.innerHTML = renderClassificationSummaryHtml(res.classification_summary);
    } else {
      if (parityInfo) parityInfo.classList.add("hidden");
      wrap.innerHTML = `<div class="muted-text">${escapeHtml(t("train.clf_done"))}</div>`;
    }
  }

  function renderTrainResults(res, { persist = true } = {}) {
    state.lastTrainResult = res;
    if (persist) saveSnapshot("trainResult", res);
    $("train-results").classList.remove("hidden");
    const trainBridgeMeta = $("train-bridge-meta");
    if (trainBridgeMeta) {
      trainBridgeMeta.textContent = t("train.bridge_meta", { name: res.model_name || "-" });
    }
    renderSmartNextStepBar("train", res);
    const metricItems = [
      `<div class="metric-box"><span class="metric-label">${escapeHtml(t("train.metric_elapsed"))}</span><strong>${res.elapsed_sec}s</strong></div>`,
      `<div class="metric-box"><span class="metric-label">CV (SVM / LGB)</span><strong>${res.cv_scores?.kernel ?? "-"} / ${res.cv_scores?.trees ?? "-"}</strong></div>`,
    ];
    Object.entries(res.metrics || {}).forEach(([k, v]) => {
      metricItems.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(k.toUpperCase())}</span><strong>${v}</strong></div>`);
    });
    $("train-metrics-strip").innerHTML = metricItems.join("");

    renderTrainDiagnostics(res);

    const blockLines = Object.entries(res.blocks || {}).map(([learner, list]) =>
      t("train.blocks_selected", {
        learner: escapeHtml(learner),
        blocks: list.map((b) => `<code>${escapeHtml(b)}</code>`).join(" "),
      })
    );
    $("train-blocks-wrap").innerHTML = blockLines.join("<br>");

    renderParityPlot(res.parity, res);
  }

  const PREDICT_FILTER_DEBOUNCE_MS = 150;
  let predictVisibleCache = null;

  function isPredictNaN(val) {
    if (val === null || val === undefined || val === "") return true;
    if (typeof val === "number") return !Number.isFinite(val);
    return String(val).trim().toLowerCase() === "nan";
  }

  function ensurePredictRowMeta(res) {
    if (!res || res._predMetaReady) return;
    const rows = res.rows || [];
    let sortedByIndex = true;
    const absResids = [];
    let hasActual = false;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const nan = isPredictNaN(r.prediction);
      r._isNaN = nan;
      const num = nan ? NaN : Number(r.prediction);
      r._num = num;
      r._isNum = !nan && Number.isFinite(num);
      if (r.actual !== undefined) hasActual = true;
      const hasResid = r.residual !== null && r.residual !== undefined && r.residual !== "" && Number.isFinite(Number(r.residual));
      r._hasResid = hasResid;
      r._residNum = hasResid ? Number(r.residual) : NaN;
      r._residAbs = hasResid ? Math.abs(r._residNum) : NaN;
      if (hasResid) absResids.push(r._residAbs);
      if (i > 0 && r.index < rows[i - 1].index) {
        sortedByIndex = false;
      }
    }
    res._isSortedByIndex = sortedByIndex;
    res._hasHoldout = Boolean(res.target_col || hasActual);
    if (res.task_type !== "classification") {
      const metricThresh = Number(res.metrics?.rmse ?? res.metrics?.mae);
      if (Number.isFinite(metricThresh) && metricThresh > 0) {
        res._defaultHighResid = metricThresh;
      } else if (absResids.length) {
        const sortedAbs = absResids.slice().sort((a, b) => a - b);
        res._defaultHighResid = sortedAbs[Math.floor(sortedAbs.length * 0.75)] || 0;
      } else {
        res._defaultHighResid = 0;
      }
    } else {
      res._defaultHighResid = 1;
    }
    res._predMetaReady = true;
  }

  function readPredictFilterState() {
    return {
      sortMode: $("pred-sort-select")?.value || "raw",
      excludeNaN: Boolean($("pred-filter-exclude-nan")?.checked),
      applicabilityFilter: $("pred-filter-applicability")?.value || "all",
      errorFilter: $("pred-filter-error")?.value || "all",
      rawResidMin: ($("pred-filter-resid-min")?.value ?? "").trim(),
      rawMin: ($("pred-filter-min")?.value ?? "").trim(),
      rawMax: ($("pred-filter-max")?.value ?? "").trim(),
      rawTopN: ($("pred-filter-top-n")?.value ?? "").trim(),
    };
  }

  function isPredictVisibleCacheCurrent(rows, filters = readPredictFilterState()) {
    return Boolean(
      predictVisibleCache &&
      predictVisibleCache.rowsRef === rows &&
      predictVisibleCache.sortMode === filters.sortMode &&
      predictVisibleCache.excludeNaN === filters.excludeNaN &&
      predictVisibleCache.applicabilityFilter === filters.applicabilityFilter &&
      predictVisibleCache.errorFilter === filters.errorFilter &&
      predictVisibleCache.rawResidMin === filters.rawResidMin &&
      predictVisibleCache.rawMin === filters.rawMin &&
      predictVisibleCache.rawMax === filters.rawMax &&
      predictVisibleCache.rawTopN === filters.rawTopN
    );
  }

  function getVisiblePredictRows() {
    const res = state.lastPredictResult;
    const rows = res?.rows || [];
    const filters = readPredictFilterState();
    const {
      sortMode,
      excludeNaN,
      applicabilityFilter,
      errorFilter,
      rawResidMin,
      rawMin,
      rawMax,
      rawTopN,
    } = filters;

    if (isPredictVisibleCacheCurrent(rows, filters)) {
      return predictVisibleCache.visibleRows;
    }

    if (res) ensurePredictRowMeta(res);

    const isMulti = res?.mode === "multi";
    const hasHoldout = !isMulti && Boolean(res?._hasHoldout);
    const isClf = !isMulti && res?.task_type === "classification";
    const residMinVal =
      hasHoldout && !isClf && rawResidMin !== "" && Number.isFinite(Number(rawResidMin))
        ? Math.max(0, Number(rawResidMin))
        : null;
    const minVal = !isMulti && rawMin !== "" && Number.isFinite(Number(rawMin)) ? Number(rawMin) : null;
    const maxVal = !isMulti && rawMax !== "" && Number.isFinite(Number(rawMax)) ? Number(rawMax) : null;
    const topNVal = rawTopN !== "" && Number.isFinite(Number(rawTopN)) && Math.floor(Number(rawTopN)) > 0
      ? Math.floor(Number(rawTopN))
      : null;

    const activeErrorFilter = hasHoldout && (errorFilter === "errors_only" || residMinVal !== null);

    let filtered;
    if ((!excludeNaN || isMulti) && applicabilityFilter === "all" && !activeErrorFilter && minVal === null && maxVal === null) {
      filtered = rows;
    } else {
      filtered = rows.filter((r) => {
        if (isMulti) {
          const worstApp = r.worst_applicability || "unknown";
          if (applicabilityFilter === "in_domain") {
            if (worstApp !== "in_domain") return false;
          } else if (applicabilityFilter === "novel_only") {
            if (!r.any_warning && worstApp !== "novel_scaffold") return false;
          }
          return true;
        }
        const nan = r._isNaN !== undefined ? r._isNaN : isPredictNaN(r.prediction);
        if (excludeNaN && nan) return false;
        if (applicabilityFilter === "in_domain") {
          if (r.applicability !== "in_domain") return false;
        } else if (applicabilityFilter === "novel_only") {
          if (r.applicability !== "novel_scaffold" && r.novel_scaffold !== true) return false;
        }
        if (activeErrorFilter) {
          if (!r._hasResid) return false;
          if (isClf) {
            if (r._residNum === 0) return false;
          } else {
            const thresh = residMinVal !== null ? residMinVal : Number(res?._defaultHighResid || 0);
            if (r._residAbs < thresh) return false;
          }
        }
        if (minVal !== null || maxVal !== null) {
          if (nan) return false;
          const isNum = r._isNum !== undefined ? r._isNum : Number.isFinite(Number(r.prediction));
          if (!isNum) return false;
          const num = r._num !== undefined ? r._num : Number(r.prediction);
          if (minVal !== null && num < minVal) return false;
          if (maxVal !== null && num > maxVal) return false;
        }
        return true;
      });
    }

    if (sortMode === "pred_desc" || sortMode === "pred_asc") {
      const dir = sortMode === "pred_desc" ? -1 : 1;
      filtered = filtered.slice().sort((a, b) => {
        const aNaN = a._isNaN;
        const bNaN = b._isNaN;
        if (aNaN && bNaN) return a.index - b.index;
        if (aNaN) return 1;
        if (bNaN) return -1;
        if (a._isNum && b._isNum) {
          if (a._num !== b._num) return (a._num - b._num) * dir;
          return a.index - b.index;
        }
        const cmp = String(a.prediction).localeCompare(String(b.prediction));
        return cmp !== 0 ? cmp * dir : a.index - b.index;
      });
    } else if (hasHoldout && (sortMode === "resid_abs_desc" || sortMode === "resid_abs_asc")) {
      const dir = sortMode === "resid_abs_desc" ? -1 : 1;
      filtered = filtered.slice().sort((a, b) => {
        if (!a._hasResid && !b._hasResid) return a.index - b.index;
        if (!a._hasResid) return 1;
        if (!b._hasResid) return -1;
        if (a._residAbs !== b._residAbs) return (a._residAbs - b._residAbs) * dir;
        return a.index - b.index;
      });
    } else if (!res?._isSortedByIndex) {
      filtered = filtered.slice().sort((a, b) => a.index - b.index);
    }

    if (topNVal !== null && filtered.length > topNVal) {
      filtered = filtered.slice(0, topNVal);
    }

    predictVisibleCache = {
      rowsRef: rows,
      sortMode,
      excludeNaN,
      applicabilityFilter,
      errorFilter,
      rawResidMin,
      rawMin,
      rawMax,
      rawTopN,
      visibleRows: filtered,
    };
    return filtered;
  }

  function getPredictSortAnnouncement(sortMode) {
    const labelKey =
      sortMode === "pred_desc"
        ? "predict.sort_desc"
        : sortMode === "pred_asc"
          ? "predict.sort_asc"
          : sortMode === "resid_abs_desc"
            ? "predict.sort_resid_desc"
            : sortMode === "resid_abs_asc"
              ? "predict.sort_resid_asc"
              : "predict.sort_raw";
    return t("predict.sort_announced", { mode: t(labelKey) });
  }

  function updatePredictSelectionUi(visibleRows = null, { announce = true, announceSort = false } = {}) {
    const rows = visibleRows || getVisiblePredictRows();
    let selCount = 0;
    for (let i = 0; i < rows.length; i++) {
      if (state.predictSelected.has(rows[i].index)) selCount++;
    }
    const metaEl = $("pred-bridge-meta");
    if (metaEl) {
      const visibleText = t("predict.bridge_meta", { sel: selCount, total: rows.length });
      const sortMode = $("pred-sort-select")?.value || "raw";
      const announceText = !rows.length
        ? t("predict.empty_filtered")
        : announceSort
          ? getPredictSortAnnouncement(sortMode)
          : visibleText;
      updateBridgeStatus(metaEl, visibleText, {
        announce,
        announceText,
        forceAnnounce: Boolean(announceSort && rows.length),
      });
    }
    const headerCb = $("pred-select-all");
    if (headerCb) {
      headerCb.checked = rows.length > 0 && selCount === rows.length;
      headerCb.indeterminate = selCount > 0 && selCount < rows.length;
    }
    refreshAllSmartNextSteps();
  }

  function renderPredictHoldoutBadge() {
    const wrap = $("pred-holdout-badge");
    const textEl = $("pred-holdout-badge-text");
    if (!wrap || !textEl) return;
    const tp = predictImporter.getTargetPayload($("pred-smiles-input").value);
    const matched = tp ? (tp.matchedCount ?? tp.targets.length) : 0;
    const total = tp ? (tp.totalCount ?? tp.targets.length) : 0;
    const unlabeled = tp ? (tp.unlabeledCount ?? Math.max(0, total - matched)) : 0;
    if (tp && matched > 0) {
      if (unlabeled > 0) {
        textEl.textContent = t("predict.holdout_badge_partial", {
          col: tp.target_col,
          matched,
          total,
          unlabeled,
        });
        textEl.classList.remove("badge-info");
        textEl.classList.add("badge-warn");
      } else {
        textEl.textContent = t("predict.holdout_badge", { col: tp.target_col, n: matched });
        textEl.classList.remove("badge-warn");
        textEl.classList.add("badge-info");
      }
      wrap.classList.remove("hidden");
    } else {
      textEl.textContent = "";
      textEl.classList.remove("badge-warn");
      textEl.classList.add("badge-info");
      wrap.classList.add("hidden");
    }
  }

  const predPager = createPaginationController({
    barId: "pred-pagination",
    prevId: "btn-pred-prev",
    nextId: "btn-pred-next",
    infoId: "pred-page-info",
    getItems: getVisiblePredictRows,
    onPageChange: drawPredictTable,
  });

  function renderPredictTable(options) {
    predPager.render(options);
  }

  function renderPredictApplicabilityBadge(row) {
    const status = row?.applicability || (row?.novel_scaffold ? "novel_scaffold" : "unknown");
    if (status === "in_domain") {
      return `<span class="badge badge-ok" data-applicability="in_domain">${escapeHtml(t("predict.applicability_badge_in_domain"))}</span>`;
    }
    if (status === "novel_scaffold") {
      return `<span class="badge badge-warn" data-applicability="novel_scaffold">${escapeHtml(t("predict.applicability_badge_novel_scaffold"))}</span>`;
    }
    if (status === "mw_out_of_range") {
      return `<span class="badge badge-err" data-applicability="mw_out_of_range">${escapeHtml(t("predict.applicability_badge_mw_out_of_range"))}</span>`;
    }
    return `<span class="badge badge-muted" data-applicability="unknown">${escapeHtml(t("predict.applicability_badge_unknown"))}</span>`;
  }

  function countActivePredictFilters() {
    let count = 0;
    const sortVal = $("pred-sort-select")?.value || "raw";
    if (sortVal !== "raw") count++;
    if ($("pred-filter-exclude-nan")?.checked) count++;
    const errorVal = $("pred-filter-error")?.value || "all";
    if (errorVal !== "all") count++;
    if (($("pred-filter-resid-min")?.value ?? "").trim() !== "") count++;
    const appVal = $("pred-filter-applicability")?.value || "all";
    if (appVal !== "all") count++;
    if (($("pred-filter-min")?.value ?? "").trim() !== "") count++;
    if (($("pred-filter-max")?.value ?? "").trim() !== "") count++;
    if (($("pred-filter-top-n")?.value ?? "").trim() !== "") count++;
    return count;
  }

  function updatePredictFilterResetUi() {
    const count = countActivePredictFilters();
    const resetBtn = $("btn-pred-reset-filters");
    if (resetBtn) {
      ZaoFocus.setControlDisabled(resetBtn, count === 0, {
        fallbacks: [
          $("pred-sort-select"),
          $("pred-filter-exclude-nan"),
          $("pred-filter-applicability"),
          $("pred-filter-min"),
        ],
        container: $("pred-filter-bar"),
        focusOptions: { preventScroll: true },
      });
    }
    const countEl = $("pred-active-filter-count");
    if (countEl) {
      countEl.classList.toggle("hidden", count === 0);
      countEl.textContent = count > 0 ? t("predict.active_filters_count", { n: count }) : "";
    }
  }

  function resetPredictTriage({ redraw = false, announce = true } = {}) {
    if (state.predictFilterTimer) {
      clearTimeout(state.predictFilterTimer);
      state.predictFilterTimer = null;
    }
    predictVisibleCache = null;

    const sortEl = $("pred-sort-select");
    if (sortEl) sortEl.value = "raw";
    const excludeNanEl = $("pred-filter-exclude-nan");
    if (excludeNanEl) excludeNanEl.checked = false;
    const errorEl = $("pred-filter-error");
    if (errorEl) errorEl.value = "all";
    const residMinEl = $("pred-filter-resid-min");
    if (residMinEl) residMinEl.value = "";
    const appEl = $("pred-filter-applicability");
    if (appEl) appEl.value = "all";
    const minEl = $("pred-filter-min");
    if (minEl) minEl.value = "";
    const maxEl = $("pred-filter-max");
    if (maxEl) maxEl.value = "";
    const topNEl = $("pred-filter-top-n");
    if (topNEl) topNEl.value = "";

    updatePredictFilterResetUi();
    scheduleSaveWorkbenchState();

    if (redraw && state.lastPredictResult) {
      predPager.reset();
      renderPredictTable({ announce });
    }
  }

  const validationPanel = window.createHoldoutValidation?.({
    $, t, apiJson, escapeHtml, buildCsvContent, exportRowsToCsv, triggerBlobDownload,
    createPaginationController, handoffToPanel,
  });

  function displayPrediction(value, regression) {
    if (regression && typeof value === "number") {
      return escapeHtml(Number(value.toPrecision(6)));
    }
    return escapeHtml(value);
  }

  const DEFAULT_PREDICT_THEAD_HTML = `<tr><th scope="col" class="col-check"><input type="checkbox" id="pred-select-all" checked title="全选/取消全选" aria-label="全选/取消全选" data-i18n-title="egmof.select_all_title" data-i18n-aria-label="egmof.select_all_title" /></th><th scope="col" data-i18n="common.col_idx">#</th><th scope="col" data-i18n="common.col_name">名称</th><th scope="col" data-i18n="common.col_smiles">SMILES</th><th scope="col" id="pred-col-prediction" aria-sort="none" data-i18n="predict.col_pred">预测结果</th><th scope="col" id="pred-applicability-th" data-i18n="predict.col_applicability">适用域</th><th scope="col" id="pred-actual-th" class="hidden" data-i18n="predict.col_actual">实际值</th><th scope="col" id="pred-residual-th" class="hidden" data-i18n="predict.col_residual">残差</th></tr>`;

  function bindPredictSelectAllCheckbox() {
    const headerCb = $("pred-select-all");
    if (!headerCb || headerCb.dataset.bound === "true") return;
    headerCb.dataset.bound = "true";
    headerCb.addEventListener("change", (e) => {
      const checked = e.target.checked;
      const visibleRows = getVisiblePredictRows();
      for (let i = 0; i < visibleRows.length; i++) {
        if (checked) state.predictSelected.add(visibleRows[i].index);
        else state.predictSelected.delete(visibleRows[i].index);
      }
      $("pred-result-tbody").querySelectorAll(".pred-row-check").forEach((cb) => {
        cb.checked = checked;
      });
      updatePredictSelectionUi(visibleRows);
    });
  }

  function renderPredictMultiSummary(res) {
    const wrap = $("pred-multi-summary");
    if (!wrap) return;
    if (res?.mode !== "multi") {
      wrap.innerHTML = "";
      wrap.classList.add("hidden");
      return;
    }
    const allModels = Array.isArray(res.models) ? res.models : [];
    const completed = Array.isArray(res.completed_models) ? res.completed_models : [];
    const failed = Array.isArray(res.failed_models) ? res.failed_models : [];
    const pills = allModels
      .map((m) => {
        if (m.status === "error") {
          return `<span class="badge badge-err" title="${escapeHtml(m.error || "")}">${escapeHtml(m.name)} · ${escapeHtml(t("predict.multi_failed_badge"))}${m.error ? `: ${escapeHtml(m.error)}` : ""}</span>`;
        }
        const sec = m.elapsed_sec !== null && m.elapsed_sec !== undefined ? ` (${m.elapsed_sec}s)` : "";
        return `<span class="badge badge-ok">${escapeHtml(m.name)}${escapeHtml(sec)}</span>`;
      })
      .join("");
    wrap.innerHTML = `
      <div class="pred-multi-summary-head">
        <strong>${escapeHtml(t("predict.multi_summary_title"))}</strong>
        <span class="muted-text">${escapeHtml(t("predict.multi_summary_counts", { ok: completed.length, total: completed.length + failed.length }))}</span>
      </div>
      <div class="pred-multi-summary-pills">${pills}</div>
    `;
    wrap.classList.remove("hidden");
  }

  function drawPredictTable({ slice, items: visibleRows }, { announce = true, announceSort = false } = {}) {
    const res = state.lastPredictResult;
    const isMulti = res?.mode === "multi";
    const thead = $("pred-result-thead");
    const tbody = $("pred-result-tbody");

    if (isMulti) {
      const completedModels = (res.models || []).filter((m) => m.status !== "error");
      if (thead && thead.dataset.mode !== `multi:${completedModels.map((m) => m.name).join(",")}`) {
        const modelCols = completedModels
          .map(
            (m) =>
              `<th scope="col">${escapeHtml(m.name)}</th><th scope="col">${escapeHtml(m.name)} · ${escapeHtml(t("predict.multi_col_app"))}</th>`
          )
          .join("");
        thead.innerHTML = `<tr><th scope="col" class="col-check"><input type="checkbox" id="pred-select-all" checked title="${escapeHtml(t("egmof.select_all_title"))}" aria-label="${escapeHtml(t("egmof.select_all_title"))}" /></th><th scope="col">${escapeHtml(t("common.col_idx"))}</th><th scope="col">${escapeHtml(t("common.col_name"))}</th><th scope="col">${escapeHtml(t("common.col_smiles"))}</th>${modelCols}</tr>`;
        thead.dataset.mode = `multi:${completedModels.map((m) => m.name).join(",")}`;
        bindPredictSelectAllCheckbox();
      }
      const totalCols = 4 + completedModels.length * 2;
      if (!visibleRows.length) {
        const hasActiveFilters = countActivePredictFilters() > 0;
        const resetBtnHtml = hasActiveFilters
          ? ` <button type="button" class="btn btn-secondary btn-sm pred-empty-reset-btn" data-action="reset-predict-filters">${escapeHtml(t("predict.reset_filters"))}</button>`
          : "";
        tbody.innerHTML = `<tr><td colspan="${totalCols}" class="muted-text pred-empty-filtered-cell"><div class="pred-empty-filtered-wrap"><span>${escapeHtml(t("predict.empty_filtered"))}</span>${resetBtnHtml}</div></td></tr>`;
      } else {
        tbody.innerHTML = slice
          .map((r) => {
            const checked = state.predictSelected.has(r.index) ? " checked" : "";
            const predsMap = r.predictions || {};
            const modelCells = completedModels
              .map((m) => {
                const cell = predsMap[m.name] || {};
                const predTxt = isPredictNaN(cell.prediction)
                  ? "NaN"
                  : displayPrediction(cell.prediction, m.task_type !== "classification");
                const probHtml =
                  cell.probability !== null && cell.probability !== undefined
                    ? `<span class="pred-multi-cell-prob">${escapeHtml(t("predict.multi_prob_label", { p: Number(cell.probability).toFixed(2) }))}</span>`
                    : "";
                return `<td class="mono-cell"><strong>${predTxt}</strong>${probHtml}</td><td>${renderPredictApplicabilityBadge(cell)}</td>`;
              })
              .join("");
            return `<tr>
              <td class="col-check"><input type="checkbox" class="pred-row-check" data-idx="${r.index}" aria-label="${escapeHtml(t("predict.select_row_aria", { name: r.name }))}"${checked} /></td>
              <td>${r.index + 1}</td>
              <td>${escapeHtml(r.name)}</td>
              ${renderSmilesCell(r.smiles)}
              ${modelCells}
            </tr>`;
          })
          .join("");
      }
      updatePredictFilterResetUi();
      updatePredictSelectionUi(visibleRows, { announce, announceSort });
      return;
    }

    if (thead && thead.dataset.mode && thead.dataset.mode !== "single") {
      thead.innerHTML = DEFAULT_PREDICT_THEAD_HTML;
      thead.dataset.mode = "single";
      if (window.ZAO_I18N?.applyDom) window.ZAO_I18N.applyDom(thead);
      bindPredictSelectAllCheckbox();
    }

    const sortMode = $("pred-sort-select")?.value || "raw";
    const isResidSort = sortMode === "resid_abs_desc" || sortMode === "resid_abs_asc";
    const sortDir =
      sortMode === "pred_desc" || sortMode === "resid_abs_desc"
        ? "descending"
        : sortMode === "pred_asc" || sortMode === "resid_abs_asc"
          ? "ascending"
          : "none";
    const predTable = $("pred-results")?.querySelector("table");
    const predTh = isResidSort
      ? $("pred-residual-th")
      : ($("pred-col-prediction") || predTable?.querySelector("thead th:last-child"));
    syncTableAriaSort(predTable, predTh, sortDir);

    const hasHoldout = Boolean(res?.target_col || (res?.rows || []).some((r) => r.actual !== undefined));
    const isClf = res?.task_type === "classification";
    const actualTh = $("pred-actual-th");
    const residTh = $("pred-residual-th");
    if (actualTh) {
      actualTh.classList.toggle("hidden", !hasHoldout);
      if (hasHoldout) {
        actualTh.textContent = res?.target_col ? `${t("predict.col_actual")} (${res.target_col})` : t("predict.col_actual");
      }
    }
    if (residTh) {
      residTh.classList.toggle("hidden", !hasHoldout);
      if (hasHoldout) {
        residTh.textContent = isClf ? t("predict.col_match") : t("predict.col_residual");
      }
    }
    if (!visibleRows.length) {
      const hasActiveFilters = countActivePredictFilters() > 0;
      const resetBtnHtml = hasActiveFilters
        ? ` <button type="button" class="btn btn-secondary btn-sm pred-empty-reset-btn" data-action="reset-predict-filters">${escapeHtml(t("predict.reset_filters"))}</button>`
        : "";
      tbody.innerHTML = `<tr><td colspan="${hasHoldout ? 8 : 6}" class="muted-text pred-empty-filtered-cell"><div class="pred-empty-filtered-wrap"><span>${escapeHtml(t("predict.empty_filtered"))}</span>${resetBtnHtml}</div></td></tr>`;
    } else {
      tbody.innerHTML = slice
        .map((r) => {
          const checked = state.predictSelected.has(r.index) ? " checked" : "";
          const predTxt = (r._isNaN !== undefined ? r._isNaN : isPredictNaN(r.prediction)) ? "NaN" : displayPrediction(r.prediction, hasHoldout && !isClf);
          let holdoutCells = "";
          if (hasHoldout) {
            const actualTxt = r.actual === null || r.actual === undefined || r.actual === "" ? "-" : displayPrediction(r.actual, !isClf);
            let residTxt = "-";
            if (r.residual !== null && r.residual !== undefined && r.residual !== "") {
              if (isClf) {
                residTxt = Number(r.residual) === 0 ? "✓" : "✗";
              } else {
                residTxt = displayPrediction(r.residual, true);
              }
            }
            holdoutCells = `<td class="mono-cell">${actualTxt}</td><td class="mono-cell">${residTxt}</td>`;
          }
          return `<tr>
            <td class="col-check"><input type="checkbox" class="pred-row-check" data-idx="${r.index}" aria-label="${escapeHtml(t("predict.select_row_aria", { name: r.name }))}"${checked} /></td>
            <td>${r.index + 1}</td>
            <td>${escapeHtml(r.name)}</td>
            ${renderSmilesCell(r.smiles)}
            <td class="mono-cell"><strong>${predTxt}</strong></td>
            <td>${renderPredictApplicabilityBadge(r)}</td>
            ${holdoutCells}
          </tr>`;
        })
        .join("");
    }


    updatePredictFilterResetUi();
    updatePredictSelectionUi(visibleRows, { announce, announceSort });
  }

  function renderPredictResults(res, { preserveSelection = false, resetPage = true, persist = true } = {}) {
    if (state.predictFilterTimer) {
      clearTimeout(state.predictFilterTimer);
      state.predictFilterTimer = null;
    }
    const isNewResult = res !== state.lastPredictResult;
    state.lastPredictResult = res;
    ensurePredictRowMeta(res);
    if (isNewResult) {
      predictVisibleCache = null;
      if (!preserveSelection) {
        resetPredictTriage();
      } else {
        const appFilterEl = $("pred-filter-applicability");
        const hasKnownApplicability = (res?.rows || []).some(
          (r) => r.applicability && r.applicability !== "unknown"
        );
        if (appFilterEl && !hasKnownApplicability) {
          appFilterEl.value = "all";
        }
      }
    }
    if (persist) saveSnapshot("predictResult", res);
    if (!preserveSelection) {
      state.predictSelected = new Set((res.rows || []).map((r) => r.index));
    }
    if (resetPage) {
      predPager.reset();
    }
    $("pred-results").classList.remove("hidden");
    renderPredictMultiSummary(res);
    $("dl-pred-csv").href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
    $("dl-pred-csv").classList.remove("hidden");
    renderSmartNextStepBar("predict", res);

    const hasHoldout = Boolean(res?._hasHoldout);
    const isClf = res?.task_type === "classification";
    const sortSelectEl = $("pred-sort-select");
    if (sortSelectEl) {
      sortSelectEl.querySelectorAll('option[data-holdout-only="true"]').forEach((opt) => {
        opt.hidden = !hasHoldout;
        opt.disabled = !hasHoldout;
      });
      if (!hasHoldout && (sortSelectEl.value === "resid_abs_desc" || sortSelectEl.value === "resid_abs_asc")) {
        sortSelectEl.value = "raw";
      }
    }
    const holdoutFilterGroup = $("pred-holdout-filter-group");
    const errorSelectEl = $("pred-filter-error");
    const residMinEl = $("pred-filter-resid-min");
    if (holdoutFilterGroup) {
      holdoutFilterGroup.classList.toggle("hidden", !hasHoldout);
    }
    if (errorSelectEl) {
      if (!hasHoldout) {
        errorSelectEl.value = "all";
      }
      const errOpt = errorSelectEl.querySelector('option[value="errors_only"]');
      if (errOpt) {
        errOpt.textContent = hasHoldout
          ? t(isClf ? "predict.filter_error_misclassified" : "predict.filter_error_high_resid")
          : t("predict.filter_error_only");
      }
    }
    if (residMinEl) {
      residMinEl.classList.toggle("hidden", !hasHoldout || isClf);
      if (!hasHoldout || isClf) {
        residMinEl.value = "";
      }
    }

    validationPanel?.setPrediction(hasHoldout ? res : null);
    const metricsStrip = $("pred-holdout-metrics");
    if (metricsStrip) {
      if (res.metrics && Object.keys(res.metrics).length) {
        const items = [
          `<div class="metric-box"><span class="metric-label">${escapeHtml(t("predict.holdout_target_label"))}</span><strong>${escapeHtml(res.target_col || "target")}</strong></div>`,
          `<div class="metric-box"><span class="metric-label">${escapeHtml(t("predict.holdout_eval_count"))}</span><strong>${res.n_evaluated ?? 0} / ${(res.rows || []).length}</strong></div>`,
        ];
        Object.entries(res.metrics).forEach(([k, v]) => {
          items.push(
            `<div class="metric-box"><span class="metric-label">${escapeHtml(k.toUpperCase())}</span><strong>${v === null || v === undefined ? "-" : escapeHtml(v)}</strong></div>`
          );
        });
        metricsStrip.innerHTML = items.join("");
        metricsStrip.classList.remove("hidden");
      } else {
        metricsStrip.innerHTML = "";
        metricsStrip.classList.add("hidden");
      }
    }
    const clfSummaryWrap = $("pred-holdout-clf-summary");
    if (clfSummaryWrap) {
      if (res.classification_summary) {
        clfSummaryWrap.innerHTML = renderClassificationSummaryHtml(res.classification_summary);
        clfSummaryWrap.classList.remove("hidden");
      } else {
        clfSummaryWrap.innerHTML = "";
        clfSummaryWrap.classList.add("hidden");
      }
    }
    renderPredictTable({ announce: false });
  }

  function sendPredictTo(target) {
    const visibleRows = getVisiblePredictRows();
    const selected = visibleRows.filter((r) => state.predictSelected.has(r.index) && r.smiles);
    if (!selected.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    const molecules = selected.map((r) => ({ name: r.name, smiles: r.smiles }));
    if (target === "search") {
      if (molecules.length > 1) {
        handoffToPanel("search", {
          molecules,
          toast: t("predict.toast_sent_search_batch", { n: molecules.length }),
        });
      } else {
        handoffToPanel("search", {
          molecules,
          querySmiles: molecules[0].smiles,
          queryName: molecules[0].name,
          toast: t("predict.toast_sent_search", { n: molecules.length, name: molecules[0].name || molecules[0].smiles }),
        });
      }
    } else if (target === "cluster") {
      runWorkflowRecipe("predict_encode_cluster", { molecules });
    } else {
      handoffToPanel(target, {
        molecules,
        prefix: target === "encode" ? "predict_selected" : undefined,
        returnTarget: target === "studio" || target === "wavelens" ? "pred" : undefined,
      });
    }
  }

  function applyPredictFilterNow(event) {
    const hadPendingTimer = Boolean(state.predictFilterTimer);
    if (state.predictFilterTimer) {
      clearTimeout(state.predictFilterTimer);
      state.predictFilterTimer = null;
    }
    updatePredictFilterResetUi();
    if (!state.lastPredictResult) return;
    if (
      !hadPendingTimer &&
      event?.type === "change" &&
      event?.target?.tagName === "INPUT" &&
      event?.target?.type !== "checkbox" &&
      isPredictVisibleCacheCurrent(state.lastPredictResult.rows || [])
    ) {
      return;
    }
    predPager.reset();
    renderPredictTable({ announce: true, announceSort: event?.target.id === "pred-sort-select" });
  }

  ["pred-sort-select", "pred-filter-exclude-nan", "pred-filter-applicability", "pred-filter-error"].forEach((id) => {
    $(id)?.addEventListener("change", applyPredictFilterNow);
  });
  ["pred-filter-min", "pred-filter-max", "pred-filter-top-n", "pred-filter-resid-min"].forEach((id) => {
    const el = $(id);
    el?.addEventListener("input", () => {
      updatePredictFilterResetUi();
      if (!state.lastPredictResult) return;
      if (state.predictFilterTimer) {
        clearTimeout(state.predictFilterTimer);
        state.predictFilterTimer = null;
      }
      const totalRows = state.lastPredictResult.rows?.length || 0;
      if (totalRows <= TABLE_PAGE_SIZE) {
        predPager.reset();
        renderPredictTable({ announce: true });
      } else {
        state.predictFilterTimer = setTimeout(() => {
          state.predictFilterTimer = null;
          if (!state.lastPredictResult) return;
          predPager.reset();
          renderPredictTable({ announce: true });
        }, PREDICT_FILTER_DEBOUNCE_MS);
      }
    });
    el?.addEventListener("change", applyPredictFilterNow);
  });

  $("btn-pred-reset-filters")?.addEventListener("click", () => {
    resetPredictTriage({ redraw: true });
  });

  $("pred-result-tbody").addEventListener("click", (e) => {
    const resetBtn = e.target.closest('[data-action="reset-predict-filters"]');
    if (!resetBtn) return;
    resetPredictTriage({ redraw: true });
    $("pred-sort-select")?.focus();
  });

  $("pred-result-tbody").addEventListener("change", (e) => {
    const cb = e.target.closest(".pred-row-check");
    if (!cb) return;
    const idx = Number(cb.dataset.idx);
    if (cb.checked) state.predictSelected.add(idx);
    else state.predictSelected.delete(idx);
    updatePredictSelectionUi(getVisiblePredictRows());
  });

  bindPredictSelectAllCheckbox();

  $("btn-pred-select-all").addEventListener("click", () => {
    const visibleRows = getVisiblePredictRows();
    for (let i = 0; i < visibleRows.length; i++) {
      state.predictSelected.add(visibleRows[i].index);
    }
    $("pred-result-tbody").querySelectorAll(".pred-row-check").forEach((cb) => {
      cb.checked = true;
    });
    updatePredictSelectionUi(visibleRows);
  });

  $("btn-pred-clear").addEventListener("click", () => {
    const visibleRows = getVisiblePredictRows();
    state.predictSelected.clear();
    $("pred-result-tbody").querySelectorAll(".pred-row-check").forEach((cb) => {
      cb.checked = false;
    });
    updatePredictSelectionUi(visibleRows);
  });

  $("btn-pred-export-csv")?.addEventListener("click", () => {
    const selected = getVisiblePredictRows().filter((r) => state.predictSelected.has(r.index));
    const res = state.lastPredictResult;
    const baseName = (res?.output_csv_name || "predict.csv").replace(/\.csv$/i, "");
    if (res?.mode === "multi") {
      const completedModels = (res.models || []).filter((m) => m.status !== "error");
      const headers = ["index", "name", "smiles"];
      completedModels.forEach((m) => {
        headers.push(`${m.name}_prediction`);
        if (m.has_probabilities) headers.push(`${m.name}_probability`);
        if (m.has_applicability) headers.push(`${m.name}_applicability`);
      });
      exportRowsToCsv({
        filename: `${baseName}_selected.csv`,
        headers,
        rows: selected.map((r) => {
          const base = [r.index + 1, r.name ?? "", r.smiles ?? ""];
          const predsMap = r.predictions || {};
          completedModels.forEach((m) => {
            const cell = predsMap[m.name] || {};
            base.push(isPredictNaN(cell.prediction) ? "NaN" : cell.prediction);
            if (m.has_probabilities) {
              base.push(cell.probability ?? "");
            }
            if (m.has_applicability) {
              base.push(cell.applicability ?? "unknown");
            }
          });
          return base;
        }),
      });
      return;
    }
    const hasHoldout = Boolean(res?.target_col || (res?.rows || []).some((r) => r.actual !== undefined));
    const hasApplicability = Boolean((res?.rows || []).some((r) => r.applicability !== undefined));
    const headers = hasHoldout
      ? ["index", "name", "smiles", "prediction", "actual", "residual"]
      : ["index", "name", "smiles", "prediction"];
    if (hasApplicability) {
      headers.push("applicability");
    }
    exportRowsToCsv({
      filename: `${baseName}_selected.csv`,
      headers,
      rows: selected.map((r) => {
        const base = [
          r.index + 1,
          r.name ?? "",
          r.smiles ?? "",
          isPredictNaN(r.prediction) ? "NaN" : r.prediction,
        ];
        if (hasHoldout) {
          base.push(r.actual ?? "", r.residual ?? "");
        }
        if (hasApplicability) {
          base.push(r.applicability ?? "unknown");
        }
        return base;
      }),
    });
  });

  $("btn-pred-copy-smiles")?.addEventListener("click", () => {
    const selected = getVisiblePredictRows().filter((r) => state.predictSelected.has(r.index));
    copySmilesList(selected.map((r) => r.smiles));
  });

  $("btn-pred-to-encode").addEventListener("click", () => sendPredictTo("encode"));
  $("btn-pred-to-scaffold").addEventListener("click", () => sendPredictTo("scaffold"));
  $("btn-pred-to-cluster").addEventListener("click", () => sendPredictTo("cluster"));
  $("btn-pred-to-search").addEventListener("click", () => sendPredictTo("search"));
  $("btn-pred-to-wavelens")?.addEventListener("click", () => sendPredictTo("wavelens"));
  $("btn-pred-to-studio")?.addEventListener("click", () => sendPredictTo("studio"));

  function attachPredictJob(jobId, initialJob = null) {
    const btn = $("btn-run-predict");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    clearJobRecoveryBanner("predict");
    $("pred-progress-wrap").classList.remove("hidden");
    $("pred-results").classList.add("hidden");
    pollJob(jobId, {
      slot: "predict",
      logEl: $("pred-log-box"),
      badgeEl: $("pred-status-badge"),
      cancelBtn: $("btn-cancel-predict"),
      progressMetaEl: $("pred-progress-meta"),
      progressBarEl: $("pred-progress-bar"),
      progressTextEl: $("pred-progress-text"),
      initialJob,
      onStatus: (status, job) => {
        state.lastPredictStatus = status;
        state.lastPredictQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        setControlBusy(btn, false);
        clearJobRecoveryBanner("predict");
        state.lastPredictStatus = "done";
        if (isChainBoundToJob("predict", jobId)) {
          completeWorkflowChain({
            target: "predict",
            jobId,
            artifactName: res?.output_csv_name || $("pred-model-select")?.value || "",
          });
        }
        renderPredictResults(res);
        updatePredictRunButtonLabel();
        if (res?.mode === "multi") {
          const okCount = (res.completed_models || []).length;
          const totalCount = okCount + (res.failed_models || []).length;
          showToast(t("predict.toast_multi_done", { ok: okCount, total: totalCount, sec: res.elapsed_sec }));
        } else {
          showToast(t("predict.toast_done", { sec: res.elapsed_sec }));
        }
      },
      onError: (errMsg, info) => {
        setControlBusy(btn, false);
        const cancelled = Boolean(info && info.cancelled);
        state.lastPredictStatus = cancelled ? "cancelled" : "error";
        const failedJob = info?.job || (jobId ? { job_id: jobId } : null);
        if (cancelled) {
          clearJobRecoveryBanner("predict");
          if (isChainBoundToJob("predict", jobId)) {
            clearWorkflowChain();
          }
          showToast(errMsg, "info");
        } else {
          const toastOpts = showJobRecoveryBanner("predict", errMsg, failedJob);
          if (isChainBoundToJob("predict", jobId)) {
            pauseWorkflowChain(errMsg || t("common.job_failed"), { job: failedJob });
          }
          showToast(errMsg, "error", toastOpts);
        }
      },
    });
  }

  $("btn-cancel-predict").addEventListener("click", () => cancelJob(activeJobIds.predict, $("btn-cancel-predict")));

  $("pred-model-select").addEventListener("change", () => {
    dirtyTabs.preflight.delete("panel-train");
    renderPredictModelSummary();
    if (parseSmilesLines($("pred-smiles-input").value).smiles.length > 0) {
      schedulePredictPreflight(0);
    }
  });

  $("pred-smiles-input").addEventListener("input", () => {
    dirtyTabs.preflight.delete("panel-train");
    schedulePredictPreflight(450);
  });

  async function submitPredictJob({ fromChain = false, chainId = null } = {}) {
    if (fromChain && !isChainActive(chainId)) return null;
    if (isSlotBusy("predict")) {
      if (fromChain) {
        const msg = t("chain.slot_busy_paused", { slot: chainStepLabel("predict") });
        pauseWorkflowChain(msg, { i18nKey: "chain.slot_busy_paused", i18nVars: { slotKey: "chain.step_predict" } });
        showToast(msg, "error");
      }
      return null;
    }
    const btn = $("btn-run-predict");
    const activeModels = fromChain ? [$("pred-model-select").value].filter(Boolean) : getActivePredictModels();
    const isMultiRun = !fromChain && activeModels.length >= 2;
    const modelName = activeModels[0] || $("pred-model-select").value;
    if (!modelName) {
      setFieldError($("pred-model-select"), t("predict.toast_need_model"), {
        i18nKey: "predict.toast_need_model",
      });
      return null;
    }
    clearFieldError($("pred-model-select"));
    const rawText = $("pred-smiles-input").value;
    const { smiles, names } = parseSmilesLines(rawText);
    if (!smiles.length) {
      setFieldError($("pred-smiles-input"), t("predict.toast_need_smiles"), {
        i18nKey: "predict.toast_need_smiles",
      });
      return null;
    }
    clearFieldError($("pred-smiles-input"));
    if (fromChain && isChainActive(chainId)) {
      state.workflowChain.pendingSubmission = true;
      saveWorkflowChainSnapshot();
    }
    const sig = JSON.stringify({ modelName, smiles });
    let pf = state.predictPreflightSig === sig ? state.predictPreflight : null;
    if (!pf) {
      setControlBusy(btn, true, { busyKey: "pending.checking" });
      pf = await runPredictPreflight();
      if ((fromChain && !isChainActive(chainId)) || $("pred-smiles-input").value !== rawText || $("pred-model-select").value !== modelName) {
        setControlBusy(btn, false);
        return null;
      }
      if (!pf) {
        setControlBusy(btn, false);
        const pfErr = state.predictPreflightError || t("common.job_failed");
        if (state.predictPreflightError) {
          state.dismissedRecs.predict = false;
          renderPredictRecommendations();
          showToast(t("rec.preflight_error", { msg: state.predictPreflightError }), "error");
        }
        if (fromChain && isChainActive(chainId)) {
          pauseWorkflowChain(pfErr);
        }
        return null;
      }
    }
    if (Number(pf.evaluated_rows || 0) > 0 && Number(pf.eligible_count || 0) === 0) {
      setControlBusy(btn, false);
      state.dismissedRecs.predict = false;
      renderPredictRecommendations();
      const msg = t("rec.predict_all_ineligible");
      if (fromChain && isChainActive(chainId)) {
        pauseWorkflowChain(msg, { i18nKey: "rec.predict_all_ineligible" });
      }
      showToast(msg, "error");
      return null;
    }
    // The preflight owns this button's busy state. Only a reattached job
    // can take the slot while we await the check.
    if (activeJobIds.predict) {
      if (fromChain && isChainActive(chainId)) {
        const msg = t("chain.slot_busy_paused", { slot: chainStepLabel("predict") });
        pauseWorkflowChain(msg, { i18nKey: "chain.slot_busy_paused", i18nVars: { slotKey: "chain.step_predict" } });
        showToast(msg, "error");
      }
      return null;
    }
    const targetPayload = predictImporter.getTargetPayload(rawText);
    const reqBody = { model_name: modelName, smiles, names };
    if (targetPayload && targetPayload.targets.length === smiles.length) {
      reqBody.targets = targetPayload.targets;
      reqBody.target_col = targetPayload.target_col;
    }
    if (!$("pred-library-select")?.value) {
      if (predLibMatchTimer) {
        clearTimeout(predLibMatchTimer);
        predLibMatchTimer = null;
        maybeAutoMatchPredictLibrary();
      }
      if (predictAutoMatchRunner.isPending()) {
        setControlBusy(btn, true, { busyKey: "pending.checking" });
        const waitInfo = await awaitPendingAutoMatch("predict", AUTO_MATCH_SUBMIT_WAIT_MS);
        if ((fromChain && !isChainActive(chainId)) || $("pred-smiles-input").value !== rawText || $("pred-model-select").value !== modelName) {
          setControlBusy(btn, false);
          return null;
        }
        if (waitInfo.timedOut) {
          applyLibraryMatchStatus($("pred-library-match-status"), "predictLibraryMatchState", {
            key: "predict.reuse_library_auto_timeout",
            cls: "is-partial",
          });
        } else if (
          !$("pred-library-select")?.value &&
          state.predictLibrarySuggestion &&
          state.predictLibrarySuggestion.matched > 0
        ) {
          await applyLibrarySuggestion("predict");
        }
      }
    }
    setControlBusy(btn, true, { busyKey: "pending.running" });
    state.lastPredictStatus = "queued";
    $("pred-progress-wrap").classList.remove("hidden");
    $("pred-results").classList.add("hidden");
    applyJobBadge($("pred-status-badge"), "queued", 0);
    $("pred-log-box").textContent = t("predict.log_loading");

    const predLibrary = $("pred-library-select")?.value || null;
    const endpoint = isMultiRun ? "/api/predict/batch" : "/api/predict";
    const postPayload = isMultiRun
      ? { model_names: activeModels, smiles, names, library: predLibrary }
      : { ...reqBody, library: predLibrary };
    try {
      const { job_id } = await apiJson(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(postPayload),
      });
      refreshQueue();
      if (fromChain) {
        if (isChainActive(chainId) && state.workflowChain.waitingForSlot === "predict") {
          state.workflowChain.activeJobId = job_id;
          state.workflowChain.pendingSubmission = false;
          saveWorkflowChainSnapshot();
          attachPredictJob(job_id);
          return job_id;
        }
        attachPredictJob(job_id);
        cancelJob(job_id);
        return null;
      }
      attachPredictJob(job_id);
      return job_id;
    } catch (err) {
      return handleJobSubmitFailure("predict", err, { btn, fromChain, chainId });
    }
  }

  $("btn-run-predict").addEventListener("click", () => submitPredictJob());

  const predictImporter = attachSmilesFileImport({
    fileInputId: "pred-file-input",
    mapperId: "pred-csv-mapper",
    infoId: "pred-file-status",
    smilesColId: "pred-csv-smiles-col",
    nameColId: "pred-csv-name-col",
    targetColId: "pred-csv-target-col",
    textareaId: "pred-smiles-input",
    infoKey: "predict.file_loaded",
    alwaysShowMapper: false,
    reconcileBySmiles: true,
    onApplied: () => {
      clearCleanUndo("predict");
      schedulePredictPreflight(100);
      renderPredictHoldoutBadge();
      savePredictHoldoutSnapshot();
      updatePredictLibraryMatch();
    },
  });
  $("pred-smiles-input").addEventListener("input", () => {
    clearCleanUndo("predict");
    renderPredictHoldoutBadge();
  });
  $("btn-pred-clear-holdout")?.addEventListener("click", () => {
    predictImporter.reset();
    renderPredictHoldoutBadge();
    savePredictHoldoutSnapshot();
  });

  // ---------------------------------------------------------------------------
  // Tab 3: Scaffold Split
  // ---------------------------------------------------------------------------

  const scaffoldImporter = attachSmilesFileImport({
    fileInputId: "scaffold-file-input",
    mapperId: "scaffold-csv-mapper",
    infoId: "scaffold-file-status",
    smilesColId: "scaffold-csv-smiles-col",
    nameColId: "scaffold-csv-name-col",
    targetColId: "scaffold-csv-target-col",
    textareaId: "scaffold-smiles-input",
    infoKey: "scaffold.file_loaded",
    alwaysShowMapper: false,
    onApplied: () => {
      clearCleanUndo("scaffold");
      scheduleScaffoldPreflight(100);
      saveScaffoldTargetsSnapshot();
    },
  });

  const searchImporter = attachSmilesFileImport({
    fileInputId: "search-file-input",
    mapperId: "search-csv-mapper",
    infoId: "search-file-status",
    smilesColId: "search-csv-smiles-col",
    nameColId: "search-csv-name-col",
    textareaId: "search-query-smiles",
    infoKey: "search.file_loaded",
    alwaysShowMapper: false,
    onApplied: () => {
      clearCleanUndo("search");
      state.searchQueryValidation = null;
      updateSearchQueryCount();
      scheduleSearchPreflight(100);
    },
  });

  const PANEL_SMILES_TEXTAREAS = {
    encode: "encode-smiles-input",
    pred: "pred-smiles-input",
    scaffold: "scaffold-smiles-input",
    search: "search-query-smiles",
  };

  function getPanelSmilesTextarea(target) {
    return $(PANEL_SMILES_TEXTAREAS[target] || (target + "-smiles-input"));
  }

  // Reviewed imports preserve manual edits and existing per-row scaffold targets.
  function appendReviewed(target, molecules) {
    const importer = { encode: encodeImporter, pred: predictImporter, scaffold: scaffoldImporter, search: searchImporter }[target];
    const textarea = getPanelSmilesTextarea(target);
    if (!textarea) return;
    const original = textarea.value;
    const targets = importer ? importer.getTargetPayload(original) : null;
    const names = new Set(parseSmilesLines(original).names);
    const additions = molecules.map(({ name, smiles }) => {
      let unique = name;
      for (let n = 2; names.has(unique); n++) unique = name + "_" + n;
      names.add(unique);
      return { name: unique, smiles };
    });
    const separator = original && !original.endsWith("\n") ? "\n" : "";
    textarea.value = original + separator + formatMoleculeLines(additions);
    if (additions.length) clearFieldError(textarea);
    if (importer) importer.reset();
    if (importer && targets) {
      importer.restoreTargets(targets.target_col, targets.targets.concat(additions.map(() => "")));
    }
    if (target === "encode") runInspect();
    if (target === "pred") {
      renderPredictHoldoutBadge();
      savePredictHoldoutSnapshot();
      updatePredictLibraryMatch();
      schedulePredictPreflight(100);
    }
    if (target === "scaffold") {
      saveScaffoldTargetsSnapshot();
      scheduleScaffoldPreflight(100);
    }
    if (target === "search") {
      if (state.searchMode !== "new") setSearchMode("new", { persist: false });
      state.searchQueryValidation = null;
      updateSearchQueryCount();
      scheduleSearchPreflight(100);
    }
    saveWorkbenchState();
    showToast(t("decimer.appended", { n: additions.length }));
  }

  function replaceReviewed(target, molecules, { toastMessage = null } = {}) {
    const importer = { encode: encodeImporter, pred: predictImporter, scaffold: scaffoldImporter, search: searchImporter }[target];
    const textarea = getPanelSmilesTextarea(target);
    if (!textarea) return;
    textarea.value = formatMoleculeLines(molecules);
    if (molecules.length) clearFieldError(textarea);
    if (importer) importer.reset();
    if (target === "encode") runInspect();
    if (target === "pred") {
      renderPredictHoldoutBadge();
      savePredictHoldoutSnapshot();
      updatePredictLibraryMatch();
      schedulePredictPreflight(100);
    }
    if (target === "scaffold") {
      saveScaffoldTargetsSnapshot();
      scheduleScaffoldPreflight(100);
    }
    if (target === "search") {
      if (state.searchMode !== "new") setSearchMode("new", { persist: false });
      state.searchQueryValidation = null;
      updateSearchQueryCount();
      scheduleSearchPreflight(100);
    }
    saveWorkbenchState();
    showToast(toastMessage || t("studio.replaced", { n: molecules.length }));
  }

  // Isolate large editors in a lazy, same-origin page, keeping the current
  // training state and active jobs alive. Molecules never go into URLs.
  const studio = $("studio-shell");
  const studioFrame = $("studio-frame");
  const studioEntryDialog = $("studio-entry-dialog");
  const studioParkedDialog = $("studio-parked-dialog");
  const studioParkedPill = $("studio-parked-pill");
  const studioPanels = ["encode", "pred", "scaffold", "search"];
  const STUDIO_BATCH_LIMIT = 200;
  let studioSource = null;
  let studioFullMolecules = null;
  let studioPendingEntry = null;
  let studioParkedPending = null;
  let studioDirty = false;
  function uniformSampleMolecules(items, limit = STUDIO_BATCH_LIMIT) {
    if (items.length <= limit) return items.slice();
    const out = [];
    const step = (items.length - 1) / (limit - 1);
    for (let i = 0; i < limit; i++) out.push(items[Math.round(i * step)]);
    return out;
  }
  function openStudioModal({ target, molecules, subset = null, fullMolecules = null, pendingQmRows = null }) {
    if (studioParked) {
      studioParked = false;
      syncStudioParkedUi();
      syncLens();
    }
    studioFullMolecules = fullMolecules;
    studioSource = { target, molecules, subset, ...(pendingQmRows ? { pendingQmRows } : {}) };
    studioDirty = false;
    const params = new URLSearchParams({
      lang: document.documentElement.dataset.lang,
    });
    studioFrame.src = "/static/studio.html?" + params;
    studio.showModal();
  }
  function launchStudioEntry(mode) {
    const pending = studioPendingEntry;
    studioPendingEntry = null;
    if (studioEntryDialog.open) studioEntryDialog.close();
    if (!pending) return;
    const { target, molecules: all } = pending;
    const total = all.length;
    if (mode === "slice") {
      const chunk = all.slice(0, STUDIO_BATCH_LIMIT);
      openStudioModal({
        target,
        molecules: chunk,
        subset: { mode: "slice", offset: 0, limit: STUDIO_BATCH_LIMIT, total, originalCount: chunk.length },
        fullMolecules: all,
      });
    } else if (mode === "sample") {
      const sampled = uniformSampleMolecules(all, STUDIO_BATCH_LIMIT);
      openStudioModal({
        target,
        molecules: sampled,
        subset: { mode: "sample", offset: 0, limit: sampled.length, total },
        fullMolecules: all,
      });
    } else {
      openStudioModal({
        target,
        molecules: [],
        subset: { mode: "empty", offset: 0, limit: 0, total },
        fullMolecules: all,
      });
    }
  }
  $("studio-entry-slice").addEventListener("click", () => launchStudioEntry("slice"));
  $("studio-entry-sample").addEventListener("click", () => launchStudioEntry("sample"));
  $("studio-entry-empty").addEventListener("click", () => launchStudioEntry("empty"));
  $("studio-entry-cancel").addEventListener("click", () => studioEntryDialog.close());
  studioEntryDialog.addEventListener("close", () => { studioPendingEntry = null; });
  let studioParked = false;
  function syncStudioParkedUi() {
    if (studioParkedPill) studioParkedPill.classList.toggle("hidden", !studioParked);
  }
  function discardParkedStudio({ silent = false } = {}) {
    if (!studioParked) return;
    studioParked = false;
    studioSource = null;
    studioFullMolecules = null;
    studioDirty = false;
    studioFrame.removeAttribute("src");
    syncStudioParkedUi();
    syncLens();
    if (!silent) showToast(t("studio.parked_discarded"));
  }
  function getParkedStudioMolecules() {
    return Array.isArray(studioFullMolecules) && studioFullMolecules.length
      ? studioFullMolecules
      : (studioSource?.molecules || []);
  }
  function parkedStudioMatchesPanel(target, panelMolecules) {
    if (studioSource?.target !== target) return false;
    const parkedMols = getParkedStudioMolecules();
    if (parkedMols.length !== panelMolecules.length) return false;
    return parkedMols.every((m, i) => String(m?.smiles || "").trim() === String(panelMolecules[i]?.smiles || "").trim());
  }
  function studioPanelLabel(target) {
    if (target === "encode") return t("nav.encode");
    if (target === "pred") return t("nav.train");
    if (target === "scaffold") return t("nav.scaffold");
    if (target === "search") return t("nav.search");
    return target;
  }
  $("btn-studio-parked-resume")?.addEventListener("click", () => resumeStudio());
  $("btn-studio-parked-discard")?.addEventListener("click", () => discardParkedStudio());
  $("studio-parked-opt-resume")?.addEventListener("click", () => {
    studioParkedPending = null;
    if (studioParkedDialog?.open) studioParkedDialog.close();
    resumeStudio();
  });
  $("studio-parked-opt-replace")?.addEventListener("click", () => {
    const pending = studioParkedPending;
    studioParkedPending = null;
    if (studioParkedDialog?.open) studioParkedDialog.close();
    discardParkedStudio({ silent: true });
    if (pending) openStudio(pending.target, pending.molecules);
  });
  $("studio-parked-cancel")?.addEventListener("click", () => studioParkedDialog?.close());
  studioParkedDialog?.addEventListener("close", () => { studioParkedPending = null; });
  const lens = $("wavelens-frame");
  let lensReady = false;
  let wavelensOriginPanel = null;
  let lensHandoffOpening = false;
  const lensMessages = [];
  let lensRequestSeq = 0;
  const pendingLensResultAcks = new Map();
  const LENS_RESULT_ACK_TIMEOUT_MS = 10000;
  let lensGeometrySeq = 0;
  const lensGeometryAcks = new Map();
  function waitForLensGeometryAck(requestId, timeoutMs = 1500) {
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        lensGeometryAcks.delete(requestId);
        resolve({ status: "timeout", requestId });
      }, timeoutMs);
      lensGeometryAcks.set(requestId, (ack) => {
        clearTimeout(timer);
        lensGeometryAcks.delete(requestId);
        resolve(ack);
      });
    });
  }
  function hasTrainData() {
    return Boolean(state.trainCsvData || state.trainDataset);
  }
  function normalizeWaveLensDatasetRef(ref) {
    if (!ref || typeof ref !== "object") return null;
    if (ref.kind === "job" && typeof ref.jobId === "string") {
      const jobId = ref.jobId.trim();
      if (jobId.length >= 1 && jobId.length <= 128 && /^[A-Za-z0-9._:-]+$/.test(jobId)) {
        return { kind: "job", jobId };
      }
      return null;
    }
    if (ref.kind === "sample" && typeof ref.sample === "string") {
      const sample = ref.sample.trim();
      if (/^[a-z0-9_-]{1,64}$/.test(sample)) {
        return { kind: "sample", sample };
      }
      return null;
    }
    return null;
  }
  function normalizeWaveLensBatchRun(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    if (!Array.isArray(raw.rows) || !raw.rows.length) return null;
    const allowedMethods = ["HF", "PBE0", "B3LYP"];
    const allowedBases = ["sto-3g", "6-31g*", "def2-svp"];
    const method = allowedMethods.includes(raw.method) ? raw.method : "HF";
    const basis = allowedBases.includes(raw.basis) ? raw.basis : "6-31g*";
    const esp = Boolean(raw.esp);
    const rows = [];
    for (let i = 0; i < Math.min(raw.rows.length, 12); i++) {
      const r = raw.rows[i];
      if (!r || typeof r !== "object" || Array.isArray(r)) continue;
      const smiles = typeof r.smiles === "string" ? r.smiles.trim() : "";
      if (!/^[^,\s\x00-\x1f]{1,2048}$/.test(smiles)) continue;
      const rawName = typeof r.name === "string" ? r.name.replace(/[\r\n\0]/g, " ").trim().slice(0, 128) : "";
      const name = rawName || `Mol_${i + 1}`;
      const status = typeof r.status === "string" ? r.status.replace(/[\r\n\0]/g, " ").trim().slice(0, 256) : "";
      const skipped = Boolean(r.skipped);
      const rawJobId = typeof r.jobId === "string" ? r.jobId.trim() : "";
      const jobId =
        !skipped && rawJobId.length >= 1 && rawJobId.length <= 128 && /^[A-Za-z0-9._:-]+$/.test(rawJobId)
          ? rawJobId
          : null;
      const rawCharge = Number(r.charge);
      const charge = Number.isFinite(rawCharge) ? Math.max(-5, Math.min(5, Math.trunc(rawCharge))) : 0;
      const rawRad = Number(r.radicalElectrons ?? r.radical_electrons ?? 0);
      const radicalElectrons = Number.isFinite(rawRad) ? Math.max(0, Math.min(6, Math.trunc(rawRad))) : 0;
      const normalizedRes = !skipped && r.result ? normalizeWaveLensQmRows([r.result]) : null;
      const result = normalizedRes ? normalizedRes[0] : null;
      rows.push({
        name,
        smiles,
        status,
        skipped,
        jobId,
        charge,
        radicalElectrons,
        result,
      });
    }
    if (!rows.length) return null;
    return { method, basis, esp, rows };
  }
  function normalizeWaveLensSnapshot(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const seen = new Set();
    const refKey = (r) => (r.kind === "job" ? "job:" + r.jobId : "sample:" + r.sample);
    const datasets = [];
    if (Array.isArray(raw.datasets)) {
      for (const item of raw.datasets) {
        if (datasets.length >= 16) break;
        const ref = normalizeWaveLensDatasetRef(item);
        if (!ref) continue;
        const k = refKey(ref);
        if (seen.has(k)) continue;
        seen.add(k);
        datasets.push(ref);
      }
    }
    const activeRef = normalizeWaveLensDatasetRef(raw.activeRef);
    if (activeRef && !seen.has(refKey(activeRef)) && datasets.length < 16) {
      seen.add(refKey(activeRef));
      datasets.push(activeRef);
    }
    const otherRef = normalizeWaveLensDatasetRef(raw.otherRef);
    if (otherRef && !seen.has(refKey(otherRef)) && datasets.length < 16) {
      seen.add(refKey(otherRef));
      datasets.push(otherRef);
    }
    const batchRows = Array.isArray(raw.lastBatchResults) && raw.lastBatchResults.length
      ? (normalizeWaveLensQmRows(raw.lastBatchResults) || [])
      : [];
    const batchRun = normalizeWaveLensBatchRun(raw.batchRun);
    if (!datasets.length && !batchRows.length && !batchRun) return null;
    const validModes = ["single", "split", "diff", "slice", "map"];
    const mode = validModes.includes(raw.mode) ? raw.mode : "single";
    const fieldA = typeof raw.fieldA === "string" ? raw.fieldA.slice(0, 32) : "";
    const fieldB = typeof raw.fieldB === "string" ? raw.fieldB.slice(0, 32) : "";
    const spin = raw.spin === "β" ? "β" : "α";
    return {
      datasets,
      activeRef: activeRef || datasets[0] || null,
      otherRef,
      mode,
      fieldA,
      fieldB,
      spin,
      lastBatchResults: batchRows,
      batchRun,
    };
  }
  function sendLens(message) {
    if (!lensReady) {
      if (message) lensMessages.push(message);
      if (!lens.hasAttribute("src")) {
        const params = new URLSearchParams({ lang: currentLang() });
        lens.src = "/static/wavelens.html?" + params;
      }
      return;
    }
    if (message) lens.contentWindow.postMessage(message, location.origin);
  }
  function sendLensResultWithAck(payload, timeoutMs = LENS_RESULT_ACK_TIMEOUT_MS) {
    const requestId = `wl-res-${++lensRequestSeq}-${Date.now()}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        if (!pendingLensResultAcks.has(requestId)) return;
        pendingLensResultAcks.delete(requestId);
        resolve({ ok: false, timeout: true, error: t("history.reopen_timeout") });
      }, timeoutMs);
      pendingLensResultAcks.set(requestId, {
        resolve: (ack) => {
          clearTimeout(timer);
          pendingLensResultAcks.delete(requestId);
          resolve(ack);
        },
      });
      sendLens({ ...payload, requestId });
    });
  }
  function syncLens(extra = {}) {
    if (lensReady) {
      const payload = {
        kind: "wl-settings",
        lang: currentLang(),
        studioParked,
        trainHasData: hasTrainData(),
      };
      if (extra && typeof extra === "object" && "hasSnapshot" in extra) {
        payload.hasSnapshot = Boolean(extra.hasSnapshot);
      }
      sendLens(payload);
    }
  }
  function showLens(message, { origin = null } = {}) {
    wavelensOriginPanel = typeof origin === "string" && origin ? origin : null;
    lensHandoffOpening = true;
    try {
      activateTab("tab-btn-wavelens", { focusTarget: "panel" });
    } finally {
      lensHandoffOpening = false;
    }
    sendLens(message);
  }
  function resumeStudio() {
    if (!studioParked) return;
    studioParked = false;
    syncStudioParkedUi();
    syncLens();
    studio.showModal();
  }
  function normalizeWaveLensQmRows(rows) {
    if (!Array.isArray(rows) || !rows.length || rows.length > 12) return null;
    const normalized = [];
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (!r || typeof r !== "object") return null;
      const smiles = typeof r.smiles === "string" ? r.smiles.trim() : "";
      const qmSource = typeof r.qm_source === "string" ? r.qm_source.trim() : "";
      if (
        !/^[^,\s\x00-\x1f]{1,2048}$/.test(smiles) ||
        !qmSource ||
        qmSource.length > 512 ||
        !Number.isFinite(r.qm_homo) ||
        !Number.isFinite(r.qm_lumo) ||
        !Number.isFinite(r.qm_gap)
      ) {
        return null;
      }
      const rawName = typeof r.name === "string" ? r.name.replace(/[\r\n\0]/g, " ").trim().slice(0, 128) : "";
      normalized.push({
        name: rawName || `Mol_${i + 1}`,
        smiles,
        qm_source: qmSource,
        qm_homo: r.qm_homo,
        qm_lumo: r.qm_lumo,
        qm_gap: r.qm_gap,
      });
    }
    return normalized;
  }
  function openStudio(target, molecules) {
    if (!studioPanels.includes(target) || !Array.isArray(molecules)) return;
    if (molecules.length > STUDIO_BATCH_LIMIT) {
      studioPendingEntry = { target, molecules };
      $("studio-entry-summary").textContent = t("studio.entry_summary", { n: molecules.length });
      $("studio-entry-sample-desc").textContent = t("studio.entry_sample_desc", { n: molecules.length });
      studioEntryDialog.showModal();
      return;
    }
    openStudioModal({ target, molecules });
  }
  window.addEventListener("zao-tab-change", ({detail}) => {
    if (detail.panelId === "panel-wavelens") {
      if (!lensHandoffOpening) wavelensOriginPanel = null;
      sendLens();
      syncLens();
    }
  });
  new MutationObserver(() => syncLens()).observe(document.documentElement, {
    attributes: true, attributeFilter: ["data-lang"],
  });
  window.addEventListener("message", event => {
    if (!lens.hasAttribute("src") || event.origin !== location.origin || event.source !== lens.contentWindow) return;
    const msg = event.data;
    if (msg?.kind === "wl-ready") {
      lensReady = true;
      const sendInitial = () => {
        const snap = state.wavelensSnapshot;
        syncLens({ hasSnapshot: Boolean(snap) });
        if (snap) {
          sendLens({ kind: "wl-snapshot", snapshot: snap });
        }
        lensMessages.splice(0).forEach(sendLens);
      };
      if (!state.wavelensSnapshot && dirtyTabs.snapshot.has("panel-wavelens")) {
        hydratePanelSnapshots("panel-wavelens").finally(sendInitial);
      } else {
        sendInitial();
      }
    } else if (msg?.kind === "wl-geometry-ack") {
      if (msg.requestId && lensGeometryAcks.has(msg.requestId)) {
        lensGeometryAcks.get(msg.requestId)(msg);
      }
    } else if (msg?.kind === "wl-snapshot") {
      const normalized = normalizeWaveLensSnapshot(msg.snapshot);
      state.wavelensSnapshot = normalized;
      saveSnapshot("wavelensState", normalized);
      scheduleSaveWorkbenchState();
    } else if (msg?.kind === "wl-queue") {
      refreshQueue();
    } else if (msg?.kind === "wl-result-ack" && typeof msg.requestId === "string") {
      const pending = pendingLensResultAcks.get(msg.requestId);
      if (pending) {
        pending.resolve({
          ok: Boolean(msg.ok),
          error: typeof msg.error === "string" ? msg.error : "",
        });
      }
    } else if (state.activeTab === "tab-btn-wavelens" && !studio.open) {
      if (msg?.kind === "wl-back") return resumeStudio();
      if (msg?.kind === "wl-properties") {
        const qmRows = normalizeWaveLensQmRows(msg.rows);
        if (!qmRows) return;
        if (studioParked) {
          studioFrame.contentWindow.postMessage({ kind: "studio-properties", rows: qmRows }, location.origin);
          return resumeStudio();
        }
        const molecules = qmRows.map((r, i) => ({
          name: r.name || `Mol_${i + 1}`,
          smiles: r.smiles,
        }));
        const returnTarget = studioPanels.includes(wavelensOriginPanel) ? wavelensOriginPanel : "encode";
        openStudioModal({
          target: returnTarget,
          molecules,
          pendingQmRows: qmRows,
        });
        return;
      }
      if (msg?.kind === "wl-jump" && Number.isInteger(msg.digit) && msg.digit >= 0 && msg.digit <= 9) {
        return activateTab(WORKFLOW_TAB_IDS[(msg.digit+9)%10], { focusTarget: "tab" });
      }
      if (
        msg?.kind === "wl-shortcut" &&
        !$("decimer-dialog").open &&
        !$("history-compare-drawer")?.open &&
        !$("cluster-member-drawer")?.open &&
        !studio.open
      ) {
        const paletteOpen = Boolean(commandPalette.dialog?.open);
        const popover = $("shortcut-popover");
        const popoverOpen = Boolean(popover && !popover.classList.contains("hidden"));
        if (msg.action === "palette") {
          if (!paletteOpen && !popoverOpen) openCommandPalette();
          return;
        }
        if (msg.action === "run") {
          if (!paletteOpen && !popoverOpen) {
            const targetBtn = getActivePrimaryRunButton();
            if (isCommandButtonAvailable(targetBtn)) {
              targetBtn.click();
            }
          }
          return;
        }
        if (msg.action === "shortcuts") {
          if (!paletteOpen && popover) {
            const open = popover.classList.contains("hidden");
            setShortcutPopoverOpen(open);
            if (!open) $("btn-shortcuts-help")?.focus();
          }
          return;
        }
        return;
      }
      if (!Array.isArray(msg?.molecules) || !msg.molecules.length || msg.molecules.length > 16 ||
          !msg.molecules.every(m=>m && typeof m.name==="string" && m.name.length<=128 && !/[\r\n\0]/.test(m.name)
            && typeof m.smiles==="string" && /^[^,\s\x00-\x1f]{1,2048}$/.test(m.smiles))) return;
      if (msg.kind === "wl-append" && studioPanels.includes(msg.target)) {
        appendReviewed(msg.target, msg.molecules);
        activateTab("tab-btn-"+(msg.target==="pred"?"train":msg.target), {focusTarget:"none"});
        if (msg.target === "search" && state.searchMode !== "new") setSearchMode("new", { persist: false });
        getPanelSmilesTextarea(msg.target)?.focus();
      } else if (msg.kind === "wl-targets" && msg.molecules.length >= 2 &&
                 ["HOMO_eV","LUMO_eV","gap_eV","dipole_D"].includes(msg.targetCol) &&
                 msg.molecules.every(m=>Number.isFinite(m.target))) {
        handoffToPanel("train", {molecules:msg.molecules, targetCol:msg.targetCol,
          sourceLabel:"WaveLens · "+String(msg.method).slice(0,120)});
      }
    }
  });
  function isValidStudioMolecules(molecules) {
    return Array.isArray(molecules) && molecules.length > 0 && molecules.length <= STUDIO_BATCH_LIMIT &&
      molecules.every(m => m && typeof m.name === "string" &&
        typeof m.smiles === "string" && /^[^,\s\x00-\x1f]{1,2048}$/.test(m.smiles));
  }
  function patchStudioSlice(molecules, slice = null) {
    if (!Array.isArray(studioFullMolecules) || !studioFullMolecules.length) return null;
    const srcSubset = studioSource?.subset?.mode === "slice"
      ? studioSource.subset
      : (slice?.mode === "slice" ? slice : null);
    if (!srcSubset) return null;
    const offset = Number(srcSubset.offset);
    const originalCount = Number.isInteger(srcSubset.originalCount)
      ? srcSubset.originalCount
      : Math.min(Number(srcSubset.limit) || STUDIO_BATCH_LIMIT, Math.max(0, studioFullMolecules.length - offset));
    if (!Number.isInteger(offset) || offset < 0 || offset > studioFullMolecules.length) return null;
    const deleteCount = Math.max(0, Math.min(originalCount, studioFullMolecules.length - offset));
    const merged = studioFullMolecules.slice();
    merged.splice(offset, deleteCount, ...molecules.map(m => ({ name: m.name, smiles: m.smiles })));
    return { merged, offset, deleteCount, insertedCount: molecules.length };
  }
  function receiveStudio({ target, molecules, mode = "append", subset = null }) {
    if (!studioPanels.includes(target) || !isValidStudioMolecules(molecules)) return;
    const handoffMode = mode === "patch-slice" ? "patch-slice" : (mode === "replace" ? "replace" : "append");
    const patched = handoffMode === "patch-slice" && studioSource?.target === target
      ? patchStudioSlice(molecules, subset)
      : null;
    studioDirty = false;
    studio.close();
    if (patched) {
      replaceReviewed(target, patched.merged, {
        toastMessage: t("studio.patched_slice", {
          start: patched.offset + 1,
          end: patched.offset + patched.insertedCount,
          total: patched.merged.length,
        }),
      });
    } else if (handoffMode === "replace") {
      replaceReviewed(target, molecules);
    } else {
      appendReviewed(target, molecules);
    }
    activateTab("tab-btn-" + (target === "pred" ? "train" : target), { focusTarget: "none" });
    if (target === "search" && state.searchMode !== "new") setSearchMode("new", { persist: false });
    getPanelSmilesTextarea(target)?.focus();
  }
  function requestOpenStudio(target, molecules) {
    if (!studioPanels.includes(target) || !Array.isArray(molecules)) return false;
    if (studioParked) {
      if (parkedStudioMatchesPanel(target, molecules)) {
        resumeStudio();
        return true;
      }
      if (studioParkedDialog) {
        studioParkedPending = { target, molecules };
        const parkedCount = getParkedStudioMolecules().length;
        $("studio-parked-summary").textContent = t("studio.parked_prompt_summary", {
          parked: parkedCount,
          panel: studioPanelLabel(target),
          n: molecules.length,
        });
        $("studio-parked-opt-replace-desc").textContent = t("studio.parked_opt_replace_desc", {
          n: molecules.length,
        });
        studioParkedDialog.showModal();
        return true;
      }
      resumeStudio();
      return true;
    }
    openStudio(target, molecules);
    return true;
  }
  studioPanels.forEach(target => {
    $("btn-studio-" + target).addEventListener("click", () => {
      const textarea = getPanelSmilesTextarea(target);
      const { names, smiles } = parseSmilesLines(textarea ? textarea.value : "");
      const panelMolecules = smiles.map((value, i) => ({ name: names[i], smiles: value }));
      requestOpenStudio(target, panelMolecules);
    });
  });

  window.ZAO_DECIMER?.init({
    apiJson,
    createLatestRunner,
    t,
    tx,
    append: appendReviewed,
    openStudio: requestOpenStudio,
    getPanelSmiles: (panel) => {
      const textarea = getPanelSmilesTextarea(panel);
      return textarea ? parseSmilesLines(textarea.value).smiles : [];
    },
    setFieldError,
    clearFieldError,
  });
  studio.addEventListener("cancel", (event) => {
    if (studioDirty && !confirm(t("studio.confirm_discard"))) {
      event.preventDefault();
    }
  });
  studio.addEventListener("close", () => {
    if (studioParked || studio.open) return;
    studioSource = null;
    studioFullMolecules = null;
    studioDirty = false;
    studioFrame.removeAttribute("src");
  });
  window.addEventListener("message", event => {
    if (!studio.open || event.origin !== location.origin || event.source !== studioFrame.contentWindow) return;
    const message = event.data;
    if (message?.kind === "studio-ready") {
      event.source.postMessage({kind: "studio-start", ...studioSource}, location.origin);
      if (studioSource?.pendingQmRows) studioSource = { ...studioSource, pendingQmRows: null };

    } else if (message?.kind === "studio-dirty") {
      studioDirty = Boolean(message.dirty);
    } else if (message?.kind === "studio-chunk") {
      if (!Array.isArray(studioFullMolecules) || !studioFullMolecules.length) return;
      const limit = Math.max(1, Math.min(STUDIO_BATCH_LIMIT, Number(message.limit) || STUDIO_BATCH_LIMIT));
      let requested = Number(message.offset);
      if (!Number.isInteger(requested) || requested < 0) return;
      if (message.patch && isValidStudioMolecules(message.patch.molecules) && studioSource?.subset?.mode === "slice") {
        const patched = patchStudioSlice(message.patch.molecules, message.patch.subset);
        if (patched) {
          studioFullMolecules = patched.merged;
          if (studioSource?.target && studioPanels.includes(studioSource.target)) {
            replaceReviewed(studioSource.target, studioFullMolecules, {
              toastMessage: t("studio.patched_slice", {
                start: patched.offset + 1,
                end: patched.offset + patched.insertedCount,
                total: studioFullMolecules.length,
              }),
            });
          }
          if (requested >= patched.offset + patched.deleteCount) {
            requested = Math.max(0, requested + (patched.insertedCount - patched.deleteCount));
          }
        }
      }
      const total = studioFullMolecules.length;
      if (!total) return;
      if (requested >= total) requested = Math.max(0, total - limit);
      const chunk = studioFullMolecules.slice(requested, requested + limit);
      const subset = { mode: "slice", offset: requested, limit, total, originalCount: chunk.length };
      studioSource = { ...studioSource, molecules: chunk, subset };
      event.source.postMessage({ kind: "studio-batch", molecules: chunk, subset }, location.origin);
    } else if (message?.kind === "studio-quantum") {
      studioParked = true;
      studio.close();
      syncStudioParkedUi();
      syncLens();
      const isBatch = Array.isArray(message.batch) && message.batch.length > 0;
      const requestId = "wl-geo-" + ++lensGeometrySeq;
      const ackPromise = waitForLensGeometryAck(requestId, lensReady ? 1500 : 2500);
      showLens({ ...message, kind: "wl-geometry", requestId });
      ackPromise.then((ack) => {
        if (ack?.status === "queued") {
          if (isBatch) {
            showToast(t("handoff.toast_wavelens_batch_queued", { n: message.batch.length }));
          } else {
            showToast(t("handoff.toast_wavelens_single_queued", { name: message.name || message.smiles || "Molecule" }));
          }
        }
      });
    } else if (message?.kind === "studio-close") {
      studioDirty = false;
      studio.close();
    }
    else if (message?.kind === "studio-import") receiveStudio(message);
  });

  function updateScaffoldParamLabel() {
    const isKfold = $("scaf-mode").value === "kfold";
    $("scaf-param-label").textContent = isKfold ? t("scaffold.param_folds") : t("scaffold.param_ratio");
  }

  $("scaf-mode").addEventListener("change", () => {
    const isKfold = $("scaf-mode").value === "kfold";
    updateScaffoldParamLabel();
    syncScaffoldParamBounds();
    $("scaf-param").value = isKfold ? "4" : "0.25";
    saveWorkbenchState();
    renderScaffoldRecommendations();
  });

  $("scaf-type").addEventListener("change", () => {
    renderScaffoldRecommendations();
  });

  $("scaf-param").addEventListener("input", () => {
    renderScaffoldRecommendations();
  });

  $("scaf-stratify")?.addEventListener("change", () => {
    syncScaffoldParamBounds();
    saveWorkbenchState();
  });

  $("scaffold-smiles-input").addEventListener("input", () => {
    dirtyTabs.preflight.delete("panel-scaffold");
    clearCleanUndo("scaffold");
    scheduleScaffoldPreflight(450);
  });

  $("btn-load-scaffold-preset").addEventListener("click", () => {
    if (!state.presets) return;
    clearCleanUndo("scaffold");
    $("scaffold-smiles-input").value = formatMoleculeLines(state.presets.scaffold_preset);
    clearFieldError($("scaffold-smiles-input"));
    scaffoldImporter.reset();
    saveScaffoldTargetsSnapshot();
    saveWorkbenchState();
    scheduleScaffoldPreflight(0);
    showToast(t("scaffold.preset_toast"));
  });

  let scaffoldVisibleCache = null;

  function getVisibleScaffoldRows() {
    const rows = state.lastScaffoldResult?.rows || [];
    const splitVal = $("scaffold-split-filter")?.value || "";
    if (
      scaffoldVisibleCache &&
      scaffoldVisibleCache.rowsRef === rows &&
      scaffoldVisibleCache.splitVal === splitVal
    ) {
      return scaffoldVisibleCache.visibleRows;
    }
    const visibleRows = splitVal ? rows.filter((r) => r.split === splitVal) : rows;
    scaffoldVisibleCache = { rowsRef: rows, splitVal, visibleRows };
    return visibleRows;
  }

  function hasNonEmptyTarget(val) {
    return val !== undefined && val !== null && String(val).trim() !== "";
  }

  function cleanScaffoldTargetValue(val) {
    if (val === undefined || val === null) return null;
    const s = String(val).trim();
    if (!s) return null;
    const lower = s.toLowerCase();
    if (lower === "nan" || lower === "none" || lower === "null" || lower === "na") return null;
    return s;
  }

  const CLIENT_REGRESSION_MEAN_SHIFT_THRESHOLD = 0.5;

  function sortScaffoldClassLabels(labels) {
    const parsed = [];
    for (let i = 0; i < labels.length; i++) {
      const n = Number(labels[i]);
      if (!Number.isFinite(n)) {
        return [...labels].sort((a, b) => a.localeCompare(b));
      }
      parsed.push({ num: n, label: labels[i] });
    }
    parsed.sort((a, b) => a.num - b.num || a.label.localeCompare(b.label));
    return parsed.map((item) => item.label);
  }

  function orderScaffoldSplitNames(rows) {
    const seen = [];
    const seenSet = new Set();
    for (let i = 0; i < rows.length; i++) {
      const s = String(rows[i]?.split || "");
      if (s && !seenSet.has(s)) {
        seenSet.add(s);
        seen.push(s);
      }
    }
    if (seenSet.has("Train") || seenSet.has("Test")) {
      const ordered = ["Train", "Test"].filter((s) => seenSet.has(s));
      seen.forEach((s) => {
        if (s !== "Train" && s !== "Test") ordered.push(s);
      });
      return ordered;
    }
    if (seen.length && seen.every((s) => /^Fold \d+$/.test(s))) {
      return [...seen].sort((a, b) => Number(a.slice(5)) - Number(b.slice(5)));
    }
    return seen;
  }

  function getScaffoldDiagnostics(res = state.lastScaffoldResult) {
    if (!res) return null;
    if (Array.isArray(res.split_stats) && res.target_profile) {
      return {
        target_profile: res.target_profile,
        split_stats: res.split_stats,
        warnings: Array.isArray(res.warnings) ? res.warnings : [],
      };
    }
    const rows = res.rows || [];
    const hasTargets = Boolean(res.target_col) || rows.some((r) => hasNonEmptyTarget(r?.target));
    if (!hasTargets || !rows.length) return null;

    const allTargets = rows.map((r) => r?.target);
    const profile = inferClientTargetProfile(allTargets, res.target_col || "target");
    const splitOrder = orderScaffoldSplitNames(rows);
    const bySplit = new Map(splitOrder.map((name) => [name, []]));
    for (let i = 0; i < rows.length; i++) {
      const splitName = String(rows[i]?.split || "");
      if (bySplit.has(splitName)) bySplit.get(splitName).push(rows[i]?.target);
    }

    const splitStats = [];
    const warnings = [];

    if (profile.inferred_task === "classification") {
      const allClassesSet = new Set();
      for (let i = 0; i < allTargets.length; i++) {
        const c = cleanScaffoldTargetValue(allTargets[i]);
        if (c !== null) allClassesSet.add(c);
      }
      const datasetClasses = sortScaffoldClassLabels([...allClassesSet]);
      profile.classes = datasetClasses;

      splitOrder.forEach((splitName) => {
        const rawVals = bySplit.get(splitName) || [];
        const counts = new Map();
        let labeledCount = 0;
        for (let i = 0; i < rawVals.length; i++) {
          const c = cleanScaffoldTargetValue(rawVals[i]);
          if (c !== null) {
            labeledCount++;
            counts.set(c, (counts.get(c) || 0) + 1);
          }
        }
        const classCounts = {};
        const classProportions = {};
        const presentClasses = [];
        const missingClasses = [];
        datasetClasses.forEach((cls) => {
          const cnt = counts.get(cls) || 0;
          classCounts[cls] = cnt;
          classProportions[cls] = labeledCount > 0 ? Math.round((cnt / labeledCount) * 10000) / 10000 : 0;
          if (cnt > 0) presentClasses.push(cls);
          else missingClasses.push(cls);
        });
        const presentClassCount = presentClasses.length;
        const classCollapse = datasetClasses.length > 0 && presentClassCount < 2;
        let balanceRatio = null;
        let imbalanced = false;
        if (presentClassCount >= 2) {
          const pCounts = presentClasses.map((cls) => classCounts[cls]);
          const minC = Math.min(...pCounts);
          const maxC = Math.max(...pCounts);
          balanceRatio = maxC > 0 ? Math.round((minC / maxC) * 10000) / 10000 : null;
          imbalanced = Boolean(balanceRatio !== null && balanceRatio < CLIENT_IMBALANCE_RATIO_THRESHOLD);
        } else if (missingClasses.length > 0 && labeledCount > 0) {
          balanceRatio = 0;
        }
        splitStats.push({
          split: splitName,
          total_count: rawVals.length,
          labeled_count: labeledCount,
          class_counts: classCounts,
          class_proportions: classProportions,
          present_class_count: presentClassCount,
          missing_classes: missingClasses,
          class_collapse: classCollapse,
          class_balance_ratio: balanceRatio,
          imbalanced,
        });
        const isTest = splitName.trim().toLowerCase() === "test";
        if (classCollapse) {
          warnings.push({
            code: "class_collapse",
            severity: isTest ? "warning" : "error",
            split: splitName,
            labeled_count: labeledCount,
            present_classes: presentClasses,
            missing_classes: missingClasses,
          });
        }
        if (isTest && missingClasses.length > 0) {
          warnings.push({
            code: "missing_holdout_classes",
            severity: "warning",
            split: splitName,
            labeled_count: labeledCount,
            present_classes: presentClasses,
            missing_classes: missingClasses,
          });
        } else if (!classCollapse && missingClasses.length > 0) {
          warnings.push({
            code: "missing_classes",
            severity: "warning",
            split: splitName,
            labeled_count: labeledCount,
            present_classes: presentClasses,
            missing_classes: missingClasses,
          });
        }
        if (imbalanced) {
          warnings.push({
            code: "severe_class_imbalance",
            severity: "warning",
            split: splitName,
            labeled_count: labeledCount,
            class_balance_ratio: balanceRatio,
          });
        }
      });
    } else {
      const parseNums = (vals) => {
        const out = [];
        for (let i = 0; i < vals.length; i++) {
          const c = cleanScaffoldTargetValue(vals[i]);
          if (c === null) continue;
          const n = Number(c);
          if (Number.isFinite(n)) out.push(n);
        }
        return out;
      };
      const calcMean = (arr) => arr.reduce((acc, v) => acc + v, 0) / arr.length;
      const calcPstdev = (arr, mean) => Math.sqrt(arr.reduce((acc, v) => acc + (v - mean) ** 2, 0) / arr.length);
      const calcMedian = (arr) => {
        const s = [...arr].sort((a, b) => a - b);
        const mid = Math.floor(s.length / 2);
        return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
      };
      const round4 = (v) => Math.round(v * 10000) / 10000;

      const datasetNums = parseNums(allTargets);
      let datasetMean = null;
      let datasetStd = null;
      if (datasetNums.length > 0) {
        datasetMean = calcMean(datasetNums);
        datasetStd = calcPstdev(datasetNums, datasetMean);
        profile.mean = round4(datasetMean);
        profile.std = round4(datasetStd);
        profile.median = round4(calcMedian(datasetNums));
        profile.min = round4(Math.min(...datasetNums));
        profile.max = round4(Math.max(...datasetNums));
      }

      splitOrder.forEach((splitName) => {
        const rawVals = bySplit.get(splitName) || [];
        const nums = parseNums(rawVals);
        if (nums.length > 0) {
          const sMean = calcMean(nums);
          const sStd = calcPstdev(nums, sMean);
          const sMed = calcMedian(nums);
          const sMin = Math.min(...nums);
          const sMax = Math.max(...nums);
          const meanShiftZ =
            datasetMean !== null && datasetStd !== null && datasetStd > 0
              ? round4(Math.abs(sMean - datasetMean) / datasetStd)
              : datasetMean !== null
                ? 0
                : null;
          const targetShift = Boolean(
            datasetStd !== null && datasetStd > 0 && meanShiftZ !== null && meanShiftZ >= CLIENT_REGRESSION_MEAN_SHIFT_THRESHOLD
          );
          splitStats.push({
            split: splitName,
            total_count: rawVals.length,
            labeled_count: nums.length,
            mean: round4(sMean),
            std: round4(sStd),
            median: round4(sMed),
            min: round4(sMin),
            max: round4(sMax),
            mean_shift_z: meanShiftZ,
            target_shift: targetShift,
          });
          if (targetShift && datasetMean !== null && meanShiftZ !== null) {
            warnings.push({
              code: "regression_mean_shift",
              severity: "warning",
              split: splitName,
              labeled_count: nums.length,
              split_mean: round4(sMean),
              dataset_mean: round4(datasetMean),
              mean_shift_z: meanShiftZ,
            });
          }
        } else {
          splitStats.push({
            split: splitName,
            total_count: rawVals.length,
            labeled_count: 0,
            mean: null,
            std: null,
            median: null,
            min: null,
            max: null,
            mean_shift_z: null,
            target_shift: false,
          });
        }
      });
    }

    return {
      target_profile: profile,
      split_stats: splitStats,
      warnings,
    };
  }

  function formatScaffoldWarningText(w) {
    if (!w) return "";
    const noneLabel = t("scaffold.warn_none_label");
    const present = Array.isArray(w.present_classes) && w.present_classes.length ? w.present_classes.join(", ") : noneLabel;
    const missing = Array.isArray(w.missing_classes) && w.missing_classes.length ? w.missing_classes.join(", ") : noneLabel;
    if (w.code === "class_collapse") {
      return t("scaffold.warn_class_collapse", { split: w.split, present, missing });
    }
    if (w.code === "missing_holdout_classes") {
      return t("scaffold.warn_missing_holdout_classes", { split: w.split, missing });
    }
    if (w.code === "missing_classes") {
      return t("scaffold.warn_missing_classes", { split: w.split, missing });
    }
    if (w.code === "severe_class_imbalance") {
      const ratio = typeof w.class_balance_ratio === "number" ? w.class_balance_ratio.toFixed(2) : "-";
      return t("scaffold.warn_severe_imbalance", { split: w.split, ratio });
    }
    if (w.code === "regression_mean_shift") {
      const splitMean = typeof w.split_mean === "number" ? Number(w.split_mean).toPrecision(4) : "-";
      const datasetMean = typeof w.dataset_mean === "number" ? Number(w.dataset_mean).toPrecision(4) : "-";
      const z = typeof w.mean_shift_z === "number" ? w.mean_shift_z.toFixed(2) : "-";
      return t("scaffold.warn_regression_shift", { split: w.split, splitMean, datasetMean, z });
    }
    return w.message || "";
  }

  function renderScaffoldDiagnostics(res) {
    const card = $("scaffold-diagnostics-card");
    const badgeEl = $("scaffold-diag-badge");
    const bannerEl = $("scaffold-warnings-banner");
    const recoveryEl = $("scaffold-diag-recovery");
    const recoverBtn = $("btn-scaffold-stratify-recover");
    const stratifyNoteEl = $("scaffold-stratify-note");
    const theadEl = $("scaffold-split-stats-thead");
    const tbodyEl = $("scaffold-split-stats-tbody");
    if (!card || !theadEl || !tbodyEl) return null;

    const diag = getScaffoldDiagnostics(res);
    if (!diag || !diag.split_stats || !diag.split_stats.length) {
      card.classList.add("hidden");
      if (bannerEl) {
        bannerEl.classList.add("hidden");
        bannerEl.innerHTML = "";
      }
      if (recoveryEl) {
        recoveryEl.classList.add("hidden");
        recoveryEl.classList.remove("is-success", "is-warn");
      }
      if (recoverBtn) recoverBtn.classList.add("hidden");
      if (stratifyNoteEl) {
        stratifyNoteEl.classList.add("hidden");
        stratifyNoteEl.textContent = "";
      }
      theadEl.innerHTML = "";
      tbodyEl.innerHTML = "";
      return null;
    }

    card.classList.remove("hidden");
    const profile = diag.target_profile || {};
    const isClf = profile.inferred_task === "classification";
    const colName = res.target_col || profile.column || "target";
    const isStratified = Boolean(res.stratified);
    if (badgeEl) {
      const baseBadge = isClf
        ? t("scaffold.diag_task_clf", { col: colName })
        : t("scaffold.diag_task_reg", { col: colName });
      badgeEl.textContent = isStratified
        ? `${baseBadge} · ${t("scaffold.diag_badge_stratified")}`
        : baseBadge;
    }

    const warnings = diag.warnings || [];
    if (bannerEl) {
      if (warnings.length > 0) {
        const hasError = warnings.some((w) => w.severity === "error");
        bannerEl.classList.remove("hidden");
        bannerEl.classList.toggle("has-error", hasError);
        bannerEl.innerHTML = warnings
          .map((w) => {
            const sevClass = w.severity === "error" ? "badge-err" : "badge-warn";
            const sevText =
              w.code === "class_collapse"
                ? t("scaffold.status_collapse")
                : w.code === "missing_holdout_classes" || w.code === "missing_classes"
                  ? t("scaffold.status_missing")
                  : w.code === "severe_class_imbalance"
                    ? t("scaffold.status_imbalanced")
                    : w.code === "regression_mean_shift"
                      ? t("scaffold.status_shift")
                      : w.code;
            return `<div class="scaffold-warning-item"><span class="badge ${sevClass}">${escapeHtml(sevText)}</span><span>${escapeHtml(formatScaffoldWarningText(w))}</span></div>`;
          })
          .join("");
      } else {
        bannerEl.classList.add("hidden");
        bannerEl.classList.remove("has-error");
        bannerEl.innerHTML = "";
      }
    }

    if (recoveryEl) {
      const showRecoverBtn = warnings.length > 0 && !isStratified;
      const stratStatus = String(res.stratification_status || "");
      let noteText = "";
      let toneClass = "";
      if (showRecoverBtn) {
        noteText = t("scaffold.stratify_recover_hint");
      } else if (isStratified && warnings.length === 0) {
        noteText = t("scaffold.stratify_applied_ok");
        toneClass = "is-success";
      } else if (isStratified && warnings.length > 0) {
        noteText = t("scaffold.stratify_applied_residual");
        toneClass = "is-warn";
      } else if (stratStatus.startsWith("fallback_")) {
        toneClass = "is-warn";
        if (stratStatus === "fallback_no_targets") {
          noteText = t("scaffold.stratify_fallback_no_targets");
        } else if (stratStatus === "fallback_unlabeled") {
          noteText = t("scaffold.stratify_fallback_unlabeled");
        } else if (
          stratStatus === "fallback_insufficient_classes" ||
          stratStatus === "fallback_insufficient_bins"
        ) {
          noteText = t("scaffold.stratify_fallback_insufficient");
        } else {
          noteText = t("scaffold.stratify_fallback_generic");
        }
      }

      recoveryEl.classList.remove("is-success", "is-warn");
      if (toneClass) recoveryEl.classList.add(toneClass);

      if (stratifyNoteEl) {
        stratifyNoteEl.textContent = noteText;
        stratifyNoteEl.classList.toggle("hidden", !noteText);
      }
      if (recoverBtn) {
        if (!activePendingControls.has(recoverBtn)) {
          recoverBtn.textContent = t("scaffold.stratify_recover_btn");
        }
        recoverBtn.classList.toggle("hidden", !showRecoverBtn);
      }
      recoveryEl.classList.toggle("hidden", !showRecoverBtn && !noteText);
    }

    const fmtNum = (val) => (typeof val === "number" && Number.isFinite(val) ? Number(val.toFixed(3)).toString() : "-");

    if (isClf) {
      theadEl.innerHTML = `<tr>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_split"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_count"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_classes"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_ratio"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_status"))}</th>
      </tr>`;

      tbodyEl.innerHTML = diag.split_stats
        .map((st) => {
          const classes = Object.keys(st.class_counts || {});
          const pills = classes
            .map((cls) => {
              const cnt = st.class_counts[cls] || 0;
              const prop = st.class_proportions?.[cls] ?? 0;
              const pct = Math.round(prop * 100);
              const missingCls = cnt === 0 ? " is-missing" : "";
              return `<span class="scaffold-class-pill${missingCls}">${escapeHtml(cls)}: ${cnt} (${pct}%)</span>`;
            })
            .join("");
          const ratioStr =
            typeof st.class_balance_ratio === "number" && Number.isFinite(st.class_balance_ratio)
              ? st.class_balance_ratio.toFixed(2)
              : "-";
          let statusBadge = `<span class="badge badge-ok">${escapeHtml(t("scaffold.status_ok"))}</span>`;
          if (st.labeled_count === 0) {
            statusBadge = `<span class="badge badge-warn">${escapeHtml(t("scaffold.status_unlabeled"))}</span>`;
          } else if (st.class_collapse) {
            const cls = String(st.split || "").trim().toLowerCase() === "test" ? "badge-warn" : "badge-err";
            statusBadge = `<span class="badge ${cls}">${escapeHtml(t("scaffold.status_collapse"))}</span>`;
          } else if (Array.isArray(st.missing_classes) && st.missing_classes.length > 0) {
            statusBadge = `<span class="badge badge-warn">${escapeHtml(t("scaffold.status_missing"))}</span>`;
          } else if (st.imbalanced) {
            statusBadge = `<span class="badge badge-warn">${escapeHtml(t("scaffold.status_imbalanced"))}</span>`;
          }
          return `<tr>
            <td><span class="badge badge-ok">${escapeHtml(st.split)}</span></td>
            <td class="mono-cell">${st.total_count} (${st.labeled_count})</td>
            <td><div class="scaffold-class-pills">${pills || "-"}</div></td>
            <td class="mono-cell">${escapeHtml(ratioStr)}</td>
            <td>${statusBadge}</td>
          </tr>`;
        })
        .join("");
    } else {
      theadEl.innerHTML = `<tr>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_split"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_count"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_mean_sd"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_median"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_range"))}</th>
        <th scope="col">${escapeHtml(t("scaffold.diag_col_status"))}</th>
      </tr>`;

      tbodyEl.innerHTML = diag.split_stats
        .map((st) => {
          const meanSd = st.labeled_count > 0 ? `${fmtNum(st.mean)} ± ${fmtNum(st.std)}` : "-";
          const med = st.labeled_count > 0 ? fmtNum(st.median) : "-";
          const range = st.labeled_count > 0 ? `${fmtNum(st.min)} – ${fmtNum(st.max)}` : "-";
          let statusBadge = `<span class="badge badge-ok">${escapeHtml(t("scaffold.status_ok"))}</span>`;
          if (st.labeled_count === 0) {
            statusBadge = `<span class="badge badge-warn">${escapeHtml(t("scaffold.status_unlabeled"))}</span>`;
          } else if (st.target_shift) {
            statusBadge = `<span class="badge badge-warn">${escapeHtml(t("scaffold.status_shift"))}</span>`;
          }
          return `<tr>
            <td><span class="badge badge-ok">${escapeHtml(st.split)}</span></td>
            <td class="mono-cell">${st.total_count} (${st.labeled_count})</td>
            <td class="mono-cell">${escapeHtml(meanSd)}</td>
            <td class="mono-cell">${escapeHtml(med)}</td>
            <td class="mono-cell">${escapeHtml(range)}</td>
            <td>${statusBadge}</td>
          </tr>`;
        })
        .join("");
    }
    return diag;
  }

  function getScaffoldTrainHoldoutPartitions(res = state.lastScaffoldResult) {
    const rows = res?.rows || [];
    const trainRows = [];
    const testRows = [];
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (!r || !r.smiles || cleanScaffoldTargetValue(r.target) === null) continue;
      const splitName = String(r.split || "").trim().toLowerCase();
      if (splitName === "train") trainRows.push(r);
      else if (splitName === "test") testRows.push(r);
    }
    const ready = trainRows.length > 0 && testRows.length > 0;
    const diag = ready ? getScaffoldDiagnostics(res) : null;
    const isClassification = diag?.target_profile?.inferred_task === "classification";
    let trainCollapsed = false;
    let testMissingClasses = [];
    if (ready && isClassification) {
      const trainStat = (diag.split_stats || []).find((s) => String(s.split || "").trim().toLowerCase() === "train");
      const testStat = (diag.split_stats || []).find((s) => String(s.split || "").trim().toLowerCase() === "test");
      if (trainStat) {
        trainCollapsed = Boolean(trainStat.class_collapse || (trainStat.present_class_count ?? 0) < 2);
      } else {
        const trainClasses = new Set(trainRows.map((r) => cleanScaffoldTargetValue(r.target)).filter(Boolean));
        trainCollapsed = trainClasses.size < 2;
      }
      if (testStat && Array.isArray(testStat.missing_classes)) {
        testMissingClasses = testStat.missing_classes;
      }
    }
    return {
      trainRows,
      testRows,
      targetCol: res?.target_col || "target",
      ready,
      isClassification,
      trainCollapsed,
      testMissingClasses,
    };
  }

  function updateScaffoldSelectionUi(visibleRows = null, { announce = true } = {}) {
    const rows = visibleRows || getVisibleScaffoldRows();
    let selCount = 0;
    let hasTargets = false;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (state.scaffoldSelected.has(r.index)) {
        selCount++;
        if (!hasTargets && hasNonEmptyTarget(r.target)) hasTargets = true;
      }
    }
    const metaEl = $("scaffold-bridge-meta");
    if (metaEl) {
      updateBridgeStatus(metaEl, t("scaffold.bridge_meta", { sel: selCount, total: rows.length }), {
        announce,
      });
    }
    const headerCb = $("scaffold-select-all");
    if (headerCb) {
      headerCb.checked = rows.length > 0 && selCount === rows.length;
      headerCb.indeterminate = selCount > 0 && selCount < rows.length;
    }
    const trainBtn = $("btn-scaffold-to-train");
    const trainHint = $("scaffold-train-hint");
    if (trainBtn) {
      const disabledReason = t("scaffold.send_train_disabled");
      if (trainHint) {
        trainHint.textContent = disabledReason;
      }
      trainBtn.disabled = false;
      if (!hasTargets) {
        trainBtn.setAttribute("aria-disabled", "true");
        if (trainHint) trainBtn.setAttribute("aria-describedby", "scaffold-train-hint");
        trainBtn.title = disabledReason;
      } else {
        trainBtn.removeAttribute("aria-disabled");
        trainBtn.removeAttribute("aria-describedby");
        trainBtn.removeAttribute("title");
      }
    }
    refreshAllSmartNextSteps();
  }

  const scaffoldPager = createPaginationController({
    barId: "scaffold-pagination",
    prevId: "btn-scaffold-prev",
    nextId: "btn-scaffold-next",
    infoId: "scaffold-page-info",
    getItems: getVisibleScaffoldRows,
    onPageChange: drawScaffoldTable,
  });

  function renderScaffoldTable(options) {
    scaffoldPager.render(options);
  }

  function drawScaffoldTable({ slice, items: visibleRows }, { announce = true } = {}) {
    const res = state.lastScaffoldResult;
    if (!res) return;
    const hasTargetCol = Boolean(res.target_col);
    const targetTh = $("scaffold-target-th");
    if (targetTh) {
      targetTh.classList.toggle("hidden", !hasTargetCol);
      targetTh.textContent = hasTargetCol ? res.target_col : t("scaffold.col_target");
    }

    $("scaffold-result-tbody").innerHTML = slice
      .map((r) => {
        const checked = state.scaffoldSelected.has(r.index) ? " checked" : "";
        const targetCell = hasTargetCol
          ? `<td class="mono-cell">${hasNonEmptyTarget(r.target) ? escapeHtml(r.target) : "-"}</td>`
          : "";
        return `<tr>
          <td class="col-check"><input type="checkbox" class="scaffold-row-check" data-idx="${r.index}" aria-label="${escapeHtml(t("scaffold.select_row_aria", { name: r.name }))}"${checked} /></td>
          <td>${r.index + 1}</td>
          <td>${escapeHtml(r.name)}</td>
          ${renderSmilesCell(r.smiles)}
          <td class="mono-cell">${escapeHtml(tx(r.scaffold))}</td>
          <td><span class="badge badge-ok">${escapeHtml(r.split)}</span></td>
          ${targetCell}
        </tr>`;
      })
      .join("");


    updateScaffoldSelectionUi(visibleRows, { announce });
  }

  function renderScaffoldResults(res, { preserveSelection = false, resetPage = true, persist = true } = {}) {
    const isNewResult = res !== state.lastScaffoldResult;
    state.lastScaffoldResult = res;
    if (isNewResult) {
      scaffoldVisibleCache = null;
    }
    if (persist) saveSnapshot("scaffoldResult", res);
    const rows = Array.isArray(res.rows) ? res.rows : [];
    const topScaffolds = Array.isArray(res.top_scaffolds) ? res.top_scaffolds : [];
    const totalMolecules = res.total_molecules ?? res.total ?? rows.length;
    const uniqueScaffolds =
      res.unique_scaffolds ??
      res.n_scaffolds ??
      new Set(rows.map((r) => r.scaffold).filter(Boolean)).size;
    const maxClusterCount = res.max_cluster_count ?? (topScaffolds[0]?.count ?? 0);
    const maxClusterPct =
      res.max_cluster_pct ??
      (totalMolecules ? Number(((100 * maxClusterCount) / totalMolecules).toFixed(1)) : 0);
    if (!preserveSelection) {
      state.scaffoldSelected = new Set(rows.map((r) => r.index));
    }
    if (resetPage) {
      scaffoldPager.reset();
    }
    $("scaffold-results").classList.remove("hidden");
    $("scaf-stat-total").textContent = String(totalMolecules);
    $("scaf-stat-unique").textContent = String(uniqueScaffolds);
    $("scaf-stat-max").textContent = t("scaffold.max_val", { cnt: maxClusterCount, pct: maxClusterPct });
    const dlScafCsv = $("dl-scaf-csv");
    if (dlScafCsv) {
      if (res.output_csv_name) {
        dlScafCsv.href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
        dlScafCsv.classList.remove("hidden");
      } else {
        dlScafCsv.removeAttribute("href");
        dlScafCsv.classList.add("hidden");
      }
    }
    renderSmartNextStepBar("scaffold", res);

    const diag = renderScaffoldDiagnostics(res);
    const statBySplit = new Map();
    if (diag && Array.isArray(diag.split_stats)) {
      diag.split_stats.forEach((st) => statBySplit.set(st.split, st));
    }

    const splitSel = $("scaffold-split-filter");
    if (splitSel) {
      const prevVal = preserveSelection ? splitSel.value : "";
      const splitCounts = new Map();
      rows.forEach((r) => {
        splitCounts.set(r.split, (splitCounts.get(r.split) || 0) + 1);
      });
      const opts = [`<option value="">${escapeHtml(t("scaffold.split_all", { n: rows.length }))}</option>`];
      splitCounts.forEach((cnt, splitName) => {
        const st = statBySplit.get(splitName);
        let label;
        if (st && st.class_collapse) {
          label = t("scaffold.split_opt_collapse", { split: splitName, n: cnt });
        } else if (st && Array.isArray(st.missing_classes) && st.missing_classes.length > 0) {
          label = t("scaffold.split_opt_missing", { split: splitName, n: cnt });
        } else {
          label = t("scaffold.split_opt", { split: splitName, n: cnt });
        }
        opts.push(`<option value="${escapeHtml(splitName)}">${escapeHtml(label)}</option>`);
      });
      splitSel.innerHTML = opts.join("");
      splitSel.value = prevVal && splitCounts.has(prevVal) ? prevVal : "";
    }

    $("scaffold-svg-grid").innerHTML = topScaffolds
      .map(
        (s) => `
        <div class="mol-card">
          <div class="mol-svg-box">${renderMoleculeSvg(s.svg, t("a11y.scaffold_structure", { name: tx(s.label) }), t("scaffold.acyclic"))}</div>
          <div class="mol-title" title="${escapeHtml(tx(s.label))}">${escapeHtml(tx(s.label))}</div>
          <div class="mol-meta">${escapeHtml(t("scaffold.mol_count", { cnt: s.count }))}</div>
        </div>`
      )
      .join("");

    renderScaffoldTable({ announce: false });
  }

  function sendScaffoldTo(target) {
    if (target === "train" && $("btn-scaffold-to-train")?.getAttribute("aria-disabled") === "true") {
      showToast(t("scaffold.send_train_disabled"), "error");
      return;
    }
    const visibleRows = getVisibleScaffoldRows();
    const selected = visibleRows.filter((r) => state.scaffoldSelected.has(r.index) && r.smiles);
    if (!selected.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    const splitVal = $("scaffold-split-filter")?.value || "";
    if (target === "train") {
      if (!selected.some((r) => hasNonEmptyTarget(r.target))) {
        showToast(t("scaffold.send_train_disabled"), "error");
        return;
      }
      handoffToPanel("train", {
        molecules: selected.map((r) => ({ name: r.name, smiles: r.smiles, target: r.target })),
        targetCol: state.lastScaffoldResult?.target_col || "target",
        sourceLabel: splitVal ? `${t("nav.scaffold")} · ${splitVal}` : t("nav.scaffold"),
      });
    } else if (target === "predict") {
      const targetCol = state.lastScaffoldResult?.target_col;
      const hasTargets = Boolean(
        targetCol &&
          selected.some((r) => r.target !== undefined && r.target !== null && String(r.target).trim() !== "")
      );
      handoffToPanel("predict", {
        molecules: selected.map((r) => ({ name: r.name, smiles: r.smiles })),
        targets: hasTargets ? selected.map((r) => r.target ?? "") : undefined,
        targetCol: hasTargets ? targetCol : undefined,
        toast: hasTargets ? t("predict.toast_sent_holdout", { n: selected.length, col: targetCol }) : undefined,
      });
    } else {
      handoffToPanel(target, {
        molecules: selected.map((r) => ({ name: r.name, smiles: r.smiles })),
        prefix: target === "encode" ? `scaffold_${(splitVal || "selected").toLowerCase().replace(/\s+/g, "_")}` : undefined,
        returnTarget: target === "studio" || target === "wavelens" ? "scaffold" : undefined,
      });
    }
  }

  $("scaffold-split-filter").addEventListener("change", () => {
    if (!state.lastScaffoldResult) return;
    scaffoldPager.reset();
    renderScaffoldTable();
  });

  $("scaffold-result-tbody").addEventListener("change", (e) => {
    const cb = e.target.closest(".scaffold-row-check");
    if (!cb) return;
    const idx = Number(cb.dataset.idx);
    if (cb.checked) state.scaffoldSelected.add(idx);
    else state.scaffoldSelected.delete(idx);
    updateScaffoldSelectionUi(getVisibleScaffoldRows());
  });

  $("scaffold-select-all").addEventListener("change", (e) => {
    const checked = e.target.checked;
    const visibleRows = getVisibleScaffoldRows();
    for (let i = 0; i < visibleRows.length; i++) {
      if (checked) state.scaffoldSelected.add(visibleRows[i].index);
      else state.scaffoldSelected.delete(visibleRows[i].index);
    }
    $("scaffold-result-tbody").querySelectorAll(".scaffold-row-check").forEach((cb) => {
      cb.checked = checked;
    });
    updateScaffoldSelectionUi(visibleRows);
  });

  $("btn-scaffold-select-all").addEventListener("click", () => {
    const visibleRows = getVisibleScaffoldRows();
    for (let i = 0; i < visibleRows.length; i++) {
      state.scaffoldSelected.add(visibleRows[i].index);
    }
    $("scaffold-result-tbody").querySelectorAll(".scaffold-row-check").forEach((cb) => {
      cb.checked = true;
    });
    updateScaffoldSelectionUi(visibleRows);
  });

  $("btn-scaffold-clear").addEventListener("click", () => {
    const visibleRows = getVisibleScaffoldRows();
    state.scaffoldSelected.clear();
    $("scaffold-result-tbody").querySelectorAll(".scaffold-row-check").forEach((cb) => {
      cb.checked = false;
    });
    updateScaffoldSelectionUi(visibleRows);
  });

  $("btn-scaffold-export-csv")?.addEventListener("click", () => {
    const res = state.lastScaffoldResult;
    const selected = getVisibleScaffoldRows().filter((r) => state.scaffoldSelected.has(r.index));
    const hasTargetCol = Boolean(res?.target_col);
    const headers = hasTargetCol
      ? ["index", "name", "smiles", "scaffold", "split", res.target_col]
      : ["index", "name", "smiles", "scaffold", "split"];
    const baseName = (res?.output_csv_name || "scaffold.csv").replace(/\.csv$/i, "");
    exportRowsToCsv({
      filename: `${baseName}_selected.csv`,
      headers,
      rows: selected.map((r) => {
        const row = [r.index + 1, r.name ?? "", r.smiles ?? "", r.scaffold ?? "", r.split ?? ""];
        if (hasTargetCol) row.push(hasNonEmptyTarget(r.target) ? r.target : "");
        return row;
      }),
    });
  });

  $("btn-scaffold-copy-smiles")?.addEventListener("click", () => {
    const selected = getVisibleScaffoldRows().filter((r) => state.scaffoldSelected.has(r.index));
    copySmilesList(selected.map((r) => r.smiles));
  });

  async function runScaffoldTrainHoldoutChain() {
    return runWorkflowRecipe("scaffold_train_holdout");
  }

  $("btn-scaffold-train-holdout")?.addEventListener("click", () => runScaffoldTrainHoldoutChain());
  $("btn-scaffold-to-train").addEventListener("click", () => sendScaffoldTo("train"));
  $("btn-scaffold-to-predict").addEventListener("click", () => sendScaffoldTo("predict"));
  $("btn-scaffold-to-encode").addEventListener("click", () => sendScaffoldTo("encode"));
  $("btn-scaffold-to-wavelens")?.addEventListener("click", () => sendScaffoldTo("wavelens"));
  $("btn-scaffold-to-studio")?.addEventListener("click", () => sendScaffoldTo("studio"));

  function undoScaffoldClean() {
    const snap = state.cleanSnapshots.scaffold;
    if (!snap) return;
    restoreLabeledRows($("scaffold-smiles-input"), scaffoldImporter, snap);
    saveScaffoldTargetsSnapshot();
    scheduleScaffoldPreflight(0);
    state.cleanSnapshots.scaffold = null;
    renderCleanUndoBar("scaffold");
    saveWorkbenchState();
    showToast(t("clean.undo_done"), "info");
  }

  async function cleanScaffoldInvalidSmiles({ fromActionToast = false } = {}) {
    const btnCleanScaffold = $("btn-clean-scaffold");
    const rawText = $("scaffold-smiles-input").value;
    const { smiles, names } = parseSmilesLines(rawText);
    if (!smiles.length) {
      setFieldError($("scaffold-smiles-input"), t("scaffold.toast_no_smiles"), {
        i18nKey: "scaffold.toast_no_smiles",
      });
      return;
    }
    clearFieldError($("scaffold-smiles-input"));
    const toolbar = btnCleanScaffold?.closest(".card-toolbar") || $("panel-scaffold");
    const focusIntent = ZaoFocus.captureFocusIntent(btnCleanScaffold, toolbar);
    if (fromActionToast) {
      focusIntent.hadFocus = true;
    }
    let auditOutcome = null;
    const doAudit = async () => {
      try {
        const res = await apiJson("/api/preflight", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            smiles,
            names,
            mode: "rdkit_only",
            include_indices: true,
            include_groups: false,
            scaffolds: [],
            full_audit: true,
          }),
        });
        const rdkitInvalid = Array.isArray(res.rdkit_invalid_indices)
          ? res.rdkit_invalid_indices
          : Array.isArray(res.ineligible_indices)
            ? res.ineligible_indices
            : [];
        if (rdkitInvalid.length === 0) {
          showToast(t("clean.toast_already_clean"), "info");
          return;
        }
        if (rdkitInvalid.length >= smiles.length) {
          showToast(t("clean.toast_none_eligible"), "info");
          return;
        }
        auditOutcome = { res, rdkitInvalid };
      } catch (err) {
        showToast(err.message, "error");
      }
    };
    if (btnCleanScaffold) {
      await runPendingAction(btnCleanScaffold, doAudit, { busyKey: "pending.cleaning" });
    } else {
      await doAudit();
    }
    if (!auditOutcome) {
      ZaoFocus.restoreFocusFromIntent(focusIntent, {
        preferredEl: btnCleanScaffold,
        container: toolbar,
        fallbackEl: btnCleanScaffold || $("scaffold-smiles-input"),
      });
      return;
    }

    const { res, rdkitInvalid } = auditOutcome;
    const confirmed = await openCleanPreviewModal("scaffold", {
      res,
      smiles,
      names,
      removedIndices: rdkitInvalid,
      duplicateCount: 0,
      remainCount: smiles.length - rdkitInvalid.length,
      mode: "rdkit_only",
      focusIntent,
      triggerEl: btnCleanScaffold,
      container: toolbar,
      fallbackEl: btnCleanScaffold || $("scaffold-smiles-input"),
    });
    if (!confirmed) return;

    pendingCleanFocusIntents.scaffold = focusIntent;
    if (!cleanLabeledRows("scaffold", $("scaffold-smiles-input"), scaffoldImporter, rawText, rdkitInvalid)) {
      pendingCleanFocusIntents.scaffold = null;
      return;
    }
    saveScaffoldTargetsSnapshot();
    const summaryVars = {
      removed: rdkitInvalid.length,
      remain: smiles.length - rdkitInvalid.length,
    };
    state.cleanSnapshots.scaffold.summaryKey = "clean.scaffold_done";
    state.cleanSnapshots.scaffold.summaryVars = summaryVars;
    renderCleanUndoBar("scaffold");
    saveWorkbenchState();
    scheduleScaffoldPreflight(0);
    const doneMsg = t("clean.scaffold_done", summaryVars);
    showToast(doneMsg, "success", {
      announceMsg: t("clean.announce_with_undo", { summary: doneMsg }),
    });
    if (pendingCleanFocusIntents.scaffold === focusIntent && !focusIntent.consumed) {
      pendingCleanFocusIntents.scaffold = null;
      ZaoFocus.restoreFocusFromIntent(focusIntent, {
        preferredEl: getCleanUndoButton("scaffold"),
        container: toolbar,
        fallbackEl: btnCleanScaffold || $("scaffold-smiles-input"),
        force: true,
      });
    }
  }

  const btnCleanScaffoldEl = $("btn-clean-scaffold");
  if (btnCleanScaffoldEl) {
    btnCleanScaffoldEl.addEventListener("click", () => cleanScaffoldInvalidSmiles());
  }

  function runScaffoldSplit({ controlEl = $("btn-run-scaffold"), fromRecovery = false } = {}) {
    const rawText = $("scaffold-smiles-input").value;
    const { smiles, names } = parseSmilesLines(rawText);
    if (!smiles.length) {
      setFieldError($("scaffold-smiles-input"), t("scaffold.toast_no_smiles"), {
        i18nKey: "scaffold.toast_no_smiles",
      });
      return;
    }
    clearFieldError($("scaffold-smiles-input"));
    const mode = $("scaf-mode").value;
    const paramVal = Number($("scaf-param").value);
    const stratifyTargets = Boolean($("scaf-stratify")?.checked);
    const targetPayload = scaffoldImporter.getTargetPayload(rawText);
    const reqBody = {
      smiles,
      names,
      scaffold_type: $("scaf-type").value,
      split_mode: mode,
      n_splits: mode === "kfold" ? Math.round(paramVal) : 5,
      test_size: mode === "shuffle" ? paramVal : 0.2,
      stratify_targets: stratifyTargets,
    };
    if (mode === "shuffle" || stratifyTargets) {
      const rawSeed = Number($("scaf-seed")?.value);
      reqBody.seed = Number.isInteger(rawSeed) && rawSeed >= 0 ? rawSeed : 42;
    }
    if (targetPayload && targetPayload.targets.length === smiles.length) {
      reqBody.targets = targetPayload.targets;
      reqBody.target_col = targetPayload.target_col;
    }
    return runPendingAction(
      controlEl,
      async () => {
        try {
          const res = await apiJson("/api/scaffold", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(reqBody),
          });
          renderScaffoldResults(res);
          if (fromRecovery && res.stratified) {
            const cleared = !Array.isArray(res.warnings) || res.warnings.length === 0;
            showToast(
              t(cleared ? "scaffold.toast_stratified_recovered" : "scaffold.toast_stratified_residual"),
              cleared ? "success" : "info"
            );
          } else {
            showToast(t("scaffold.toast_done", { total: res.total_molecules, unique: res.unique_scaffolds }));
          }
          refreshSystem();
        } catch (err) {
          if (err && err.status === 400) {
            showToast(err.message, "error", {
              actionLabel: t("scaffold.clean_btn"),
              onAction: () => cleanScaffoldInvalidSmiles({ fromActionToast: true }),
            });
          } else {
            showToast(err.message, "error");
          }
        }
      },
      { busyKey: "pending.splitting" }
    );
  }

  $("btn-run-scaffold").addEventListener("click", () => {
    return runScaffoldSplit({ controlEl: $("btn-run-scaffold") });
  });

  $("btn-scaffold-stratify-recover")?.addEventListener("click", () => {
    const cb = $("scaf-stratify");
    if (cb) {
      cb.checked = true;
      syncScaffoldParamBounds();
      saveWorkbenchState();
    }
    return runScaffoldSplit({ controlEl: $("btn-scaffold-stratify-recover"), fromRecovery: true });
  });

  // ---------------------------------------------------------------------------
  // Tab 4: EGMOF Inverse Design & ZAO 4D Bridge
  // ---------------------------------------------------------------------------

  function parseMofTextarea(text) {
    const mofs = [];
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.startsWith("#")) continue;
      if (i === 0 && /^filename\s*,/i.test(line)) continue;
      if (line.includes(",")) {
        const parts = line.split(",").map((p) => p.trim());
        const filename = parts[0];
        if (!filename) continue;
        const wmse = parts[1] !== undefined && parts[1] !== "" && !Number.isNaN(Number(parts[1])) ? Number(parts[1]) : null;
        const pred_value = parts[2] !== undefined && parts[2] !== "" && !Number.isNaN(Number(parts[2])) ? Number(parts[2]) : null;
        mofs.push({ filename, wmse, pred_value });
      } else {
        mofs.push({ filename: line, wmse: null, pred_value: null });
      }
    }
    return mofs;
  }

  function formatMofTextarea(mofs) {
    return (mofs || [])
      .map((m) => {
        if (m.wmse === null && m.pred_value === null) return m.filename;
        const w = m.wmse === null || m.wmse === undefined ? "" : Number(m.wmse).toFixed(4);
        const p = m.pred_value === null || m.pred_value === undefined ? "" : Number(m.pred_value).toFixed(4);
        return `${m.filename},${w},${p}`;
      })
      .join("\n");
  }

  function renderEgmofStatusPills(status) {
    setDynamicText($("egmof-catalog-pill"), t("egmof.catalog_pill", { count: status.catalog_organic_count ?? 0 }));

    setDynamicText(
      $("egmof-pill-bin"),
      status.binary_found
        ? t("egmof.bin_ready", { ver: status.binary_version || "CLI" })
        : t("egmof.bin_missing")
    );
    setDynamicText(
      $("egmof-pill-models"),
      status.models_ready
        ? t("egmof.models_ready", { rf: status.has_rf_model ? " (+RF)" : "" })
        : t("egmof.models_missing", { n: (status.missing_model_files || []).length })
    );
    setDynamicText(
      $("egmof-pill-selfies"),
      status.selfies_installed ? t("egmof.selfies_ok") : t("egmof.selfies_no")
    );
    setDynamicText(
      $("egmof-pill-cif"),
      status.cif_builder_ready ? t("egmof.cif_ok") : t("egmof.cif_no")
    );
  }

  function renderEgmofStatus(status) {
    state.egmofStatus = status;
    renderEgmofStatusPills(status);

    const cfg = status.config || {};
    $("cfg-egmof-bin").value = cfg.egmof_rs_bin || status.binary_path || "";
    $("cfg-egmof-models").value = cfg.models_dir || status.models_dir || "";
    $("cfg-egmof-repo").value = cfg.egmof_repo_dir || status.egmof_repo_dir || "";
    $("cfg-egmof-python").value = cfg.egmof_python_bin || status.egmof_python_bin || "";

    const devSel = $("egmof-device");
    const prevDev = devSel.value;
    const devs = status.available_devices || ["auto", "cpu"];
    devSel.innerHTML = devs.map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`).join("");
    devSel.value = devs.includes(prevDev) ? prevDev : status.default_device || "auto";

    const genBtn = $("btn-run-egmof-gen");
    if (!activePendingControls.has(genBtn)) {
      genBtn.disabled = !(status.binary_found && status.models_ready);
    }
    genBtn.title =
      status.binary_found && status.models_ready ? t("egmof.gen_title_ok") : t("egmof.gen_title_no");

    const cifBtn = $("btn-egmof-build-cif");
    if (!activePendingControls.has(cifBtn)) {
      cifBtn.disabled = !status.cif_builder_ready;
    }
    cifBtn.title = status.cif_builder_ready ? t("egmof.cif_title_ok") : t("egmof.cif_title_no");
  }

  async function refreshEgmofStatus({ silent = true } = {}) {
    try {
      const outcome = await egmofStatusRunner.run(({ signal }) =>
        apiJson("/api/egmof/status", { signal })
      );
      if (outcome.stale) return false;
      renderEgmofStatus(outcome.result);
      return true;
    } catch (err) {
      if (isAbortError(err)) return false;
      if (!silent) throw err;
      return false;
    }
  }

  $("btn-egmof-refresh").addEventListener("click", () =>
    runPendingAction(
      $("btn-egmof-refresh"),
      async () => {
        try {
          const updated = await refreshEgmofStatus({ silent: false });
          if (updated) {
            showToast(t("egmof.toast_refreshed"));
          }
        } catch (err) {
          if (!isAbortError(err)) {
            showToast(err.message, "error");
          }
        }
      },
      { busyKey: "pending.checking" }
    )
  );

  $("btn-save-egmof-config").addEventListener("click", () =>
    runPendingAction(
      $("btn-save-egmof-config"),
      async () => {
        try {
          const status = await apiJson("/api/egmof/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              egmof_rs_bin: $("cfg-egmof-bin").value.trim(),
              models_dir: $("cfg-egmof-models").value.trim(),
              egmof_repo_dir: $("cfg-egmof-repo").value.trim(),
              egmof_python_bin: $("cfg-egmof-python").value.trim(),
            }),
          });
          renderEgmofStatus(status);
          showToast(t("egmof.toast_saved"));
        } catch (err) {
          showToast(err.message, "error");
        }
      },
      { busyKey: "pending.saving" }
    )
  );

  const EGMOF_SVG_PREVIEW_LIMIT = 36;

  function updateEgmofMofSelectAllUi() {
    const headerCb = $("egmof-select-all-mofs");
    if (!headerCb) return;
    const total = state.egmofMofs.length;
    const selCount = state.egmofMofs.filter((m, i) => state.egmofMofSelected.has(m.index ?? i)).length;
    headerCb.checked = total > 0 && selCount === total;
    headerCb.indeterminate = selCount > 0 && selCount < total;
  }

  const egmofMofPager = createPaginationController({
    barId: "egmof-mof-pagination",
    prevId: "btn-egmof-mof-prev",
    nextId: "btn-egmof-mof-next",
    infoId: "egmof-mof-page-info",
    getItems: () => state.egmofMofs || [],
    onPageChange: drawEgmofMofTablePage,
  });

  function renderEgmofMofTablePage(options) {
    egmofMofPager.render(options);
  }

  function drawEgmofMofTablePage({ slice, start }) {
    $("egmof-mof-tbody").innerHTML = slice
      .map((m, offset) => {
        const mofIdx = m.index ?? (start + offset);
        const metals = [...(m.metal_sbus || []), ...(m.direct_edges || [])].join(", ") || "-";
        const organics = (m.organic_labels || []).join(", ") || "-";
        const wmseTxt = m.wmse === null || m.wmse === undefined ? "-" : Number(m.wmse).toFixed(4);
        const predTxt = m.pred_value === null || m.pred_value === undefined ? "-" : Number(m.pred_value).toFixed(2);
        const checked = state.egmofMofSelected.has(mofIdx) ? " checked" : "";
        return `<tr>
          <td><input type="checkbox" class="egmof-mof-check" data-mof-idx="${mofIdx}" data-filename="${escapeHtml(m.filename)}" aria-label="${escapeHtml(t("egmof.select_mof_aria", { name: m.filename }))}"${checked} /></td>
          <td>${mofIdx + 1}</td>
          <td class="mono-cell" title="${escapeHtml(m.filename)}">${escapeHtml(m.filename)}</td>
          <td><code>${escapeHtml(m.topology || "-")}</code></td>
          <td class="mono-cell">${escapeHtml(metals)}</td>
          <td class="mono-cell">${escapeHtml(organics)}</td>
          <td class="mono-cell">${wmseTxt}</td>
          <td class="mono-cell">${predTxt}</td>
        </tr>`;
      })
      .join("");

    updateEgmofMofSelectAllUi();
  }

  function renderEgmofMofs(mofs, metrics = null, mofCsvName = null, { preserveSelection = false, resetPage = true, persist = true } = {}) {
    state.egmofMofs = (mofs || []).map((m, i) => (m.index === undefined ? { ...m, index: i } : m));
    state.lastEgmofMetrics = metrics;
    state.egmofMofCsvName = mofCsvName;
    if (persist) saveEgmofSnapshot();
    if (!state.egmofMofs.length) {
      state.egmofMofSelected.clear();
      egmofMofPager.reset();
      $("egmof-mof-results").classList.add("hidden");
      return;
    }
    if (!preserveSelection) {
      state.egmofMofSelected = new Set(state.egmofMofs.map((m, i) => m.index ?? i));
    }
    if (resetPage) egmofMofPager.reset();
    $("egmof-mof-results").classList.remove("hidden");

    const metricBoxes = [
      `<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_mofs"))}</span><strong>${state.egmofMofs.length}</strong></div>`,
    ];
    if (metrics && metrics.total_gen_sec !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_gen_sec"))}</span><strong>${metrics.total_gen_sec}s</strong></div>`);
    }
    if (metrics && metrics.passed !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_wmse"))}</span><strong>${metrics.passed} / ${metrics.total}</strong></div>`);
    }
    if (metrics && metrics.pred_mean !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_pred_mean"))}</span><strong>${metrics.pred_mean} ± ${metrics.pred_std}</strong></div>`);
    }
    $("egmof-mof-metrics").innerHTML = metricBoxes.join("");

    if (mofCsvName) {
      $("dl-egmof-mof-csv").href = `/api/download/outputs/${encodeURIComponent(mofCsvName)}`;
      $("dl-egmof-mof-csv").classList.remove("hidden");
    } else {
      $("dl-egmof-mof-csv").classList.add("hidden");
    }

    renderEgmofMofTablePage();
  }

  function egmofCapConfidenceBadge(item) {
    if (item.cap_confidence === "high") {
      return `<span class="badge badge-ok" title="${escapeHtml(t("egmof.cap_high_title"))}">${escapeHtml(t("egmof.cap_high"))}</span>`;
    }
    if (item.cap_confidence === "low" || item.cap_confidence === "unknown") {
      const label = item.cap_confidence === "low" ? t("egmof.cap_low") : t("egmof.cap_unknown");
      return `<span class="badge badge-warn" title="${escapeHtml(tx(item.cap_note || ""))}">${escapeHtml(label)}</span>`;
    }
    return "";
  }

  const egmofLinkerCardPager = createPaginationController({
    barId: "egmof-linker-grid-pagination",
    prevId: "btn-egmof-linker-grid-prev",
    nextId: "btn-egmof-linker-grid-next",
    infoId: "egmof-linker-grid-page-info",
    pageSize: LINKER_CARD_PAGE_SIZE,
    getItems: () => state.egmofExtracted?.linkers || [],
    onPageChange: ({ slice }) => {
      $("egmof-linker-grid").innerHTML = slice
        .map((item) => {
          const insp = item.inspection || {};
          const svgHtml = renderMoleculeSvg(
            insp.svg,
            t("a11y.mol_structure", { name: item.linker_id }),
            t("common.cannot_draw")
          );
          const srcBadge = item.is_novel
            ? `<span class="badge badge-info">${escapeHtml(t("egmof.badge_novel"))}</span>`
            : `<span class="badge badge-running">${escapeHtml(t("egmof.badge_known"))}</span>`;
          const zaoBadge = insp.eligible
            ? `<span class="badge badge-ok">${escapeHtml(t("egmof.badge_zao_ok"))}</span>`
            : `<span class="badge badge-warn">${escapeHtml(tx(insp.reason || "") || t("egmof.badge_unverified"))}</span>`;
          const metaParts = [`CN=${item.cn}`, `${item.caps_applied || ""}`];
          if (insp.mw !== null && insp.mw !== undefined) metaParts.push(`MW ${insp.mw}`);
          const wmseTxt = item.best_wmse !== null && item.best_wmse !== undefined ? `WMSE ${item.best_wmse.toFixed(3)}` : "";
          const checked = state.egmofLinkerSelected.has(item.index) ? " checked" : "";
          return `
            <div class="mol-card has-select">
              <label class="card-select-wrap"><input type="checkbox" class="egmof-linker-card-check" data-linker-idx="${item.index}" aria-label="${escapeHtml(t("egmof.select_linker_aria", { name: item.linker_id }))}"${checked} /></label>
              <div class="mol-svg-box">${svgHtml}</div>
              <div class="mol-title" title="${escapeHtml(item.linker_id)}">${escapeHtml(item.linker_id)} (${item.mof_count} MOF)</div>
              <div class="mol-meta">${escapeHtml(metaParts.filter(Boolean).join(" · "))}</div>
              <div class="mol-meta">${escapeHtml(wmseTxt || item.capped_smiles)}</div>
              <div style="display:flex;gap:4px;flex-wrap:wrap;">${srcBadge}${zaoBadge}${egmofCapConfidenceBadge(item)}</div>
            </div>`;
        })
        .join("");
      syncEgmofLinkerCheckboxes({ announce: false });
    },
  });

  function getActiveEgmofLinkerPool() {
    const linkers = state.egmofExtracted?.linkers || [];
    const onlyEligible = Boolean($("egmof-only-eligible")?.checked);
    return onlyEligible ? linkers.filter((item) => item.inspection?.eligible) : linkers;
  }

  function updateEgmofLinkerSelectionUi({ announce = true } = {}) {
    const pool = getActiveEgmofLinkerPool();
    const selInPool = pool.filter((item) => state.egmofLinkerSelected.has(item.index)).length;
    const metaEl = $("egmof-linker-bridge-meta");
    if (metaEl) {
      updateBridgeStatus(metaEl, t("egmof.bridge_meta_sel", { sel: selInPool, total: pool.length }), { announce });
    }
    const headerCb = $("egmof-select-all-linkers");
    if (headerCb) {
      headerCb.disabled = pool.length === 0;
      headerCb.checked = pool.length > 0 && selInPool === pool.length;
      headerCb.indeterminate = selInPool > 0 && selInPool < pool.length;
    }
    refreshAllSmartNextSteps();
  }

  function syncEgmofLinkerCheckboxes({ announce = true } = {}) {
    const linkers = state.egmofExtracted?.linkers || [];
    const onlyEligible = Boolean($("egmof-only-eligible")?.checked);
    const eligibleByIdx = new Map(linkers.map((item) => [item.index, Boolean(item.inspection?.eligible)]));
    if (onlyEligible) {
      linkers.forEach((item) => {
        if (!item.inspection?.eligible) {
          state.egmofLinkerSelected.delete(item.index);
        }
      });
    }
    document.querySelectorAll(".egmof-linker-card-check, .egmof-linker-check").forEach((cb) => {
      const idx = Number(cb.dataset.linkerIdx);
      const isIneligible = !eligibleByIdx.get(idx);
      const disabled = onlyEligible && isIneligible;
      cb.disabled = disabled;
      cb.checked = !disabled && state.egmofLinkerSelected.has(idx);
      const container = cb.closest(".mol-card, tr");
      if (container) {
        container.classList.toggle("is-ineligible-dimmed", disabled);
      }
    });
    updateEgmofLinkerSelectionUi({ announce });
  }

  const egmofLinkerTablePager = createPaginationController({
    barId: "egmof-linker-table-pagination",
    prevId: "btn-egmof-linker-table-prev",
    nextId: "btn-egmof-linker-table-next",
    infoId: "egmof-linker-table-page-info",
    getItems: () => state.egmofExtracted?.linkers || [],
    onPageChange: drawEgmofLinkerTablePage,
  });

  function renderEgmofLinkerTablePage(options) {
    egmofLinkerTablePager.render(options);
  }

  function drawEgmofLinkerTablePage({ slice }) {
    $("egmof-linker-tbody").innerHTML = slice
      .map((item) => {
        const insp = item.inspection || {};
        const srcLabel = item.is_novel
          ? `<span class="badge badge-info">${escapeHtml(t("egmof.badge_novel"))}</span>`
          : `<span class="badge badge-running">${escapeHtml(t("egmof.badge_known"))}</span>`;
        const zaoLabel = insp.eligible
          ? `<span class="badge badge-ok">${escapeHtml(t("egmof.badge_pass_mw", { mw: insp.mw ?? "-" }))}</span>`
          : `<span class="badge badge-warn">${escapeHtml(tx(insp.reason || "") || t("egmof.badge_fail"))}</span>`;
        const topSrc = (item.source_mofs || [])[0];
        const provTxt = topSrc
          ? t("egmof.prov_fmt", {
              cnt: item.mof_count,
              fn: topSrc.filename,
              wmse: topSrc.wmse !== null ? `, WMSE=${topSrc.wmse.toFixed(3)}` : "",
              pred: topSrc.pred_value !== null ? `, pred=${topSrc.pred_value.toFixed(2)}` : "",
            })
          : "-";
        const checked = state.egmofLinkerSelected.has(item.index) ? " checked" : "";
        return `<tr data-eligible="${insp.eligible ? "true" : "false"}">
          <td class="col-check"><input type="checkbox" class="egmof-linker-check" data-linker-idx="${item.index}" aria-label="${escapeHtml(t("egmof.select_linker_aria", { name: item.linker_id }))}"${checked} /></td>
          <td>${item.index + 1}</td>
          <td><strong>${escapeHtml(item.linker_id)}</strong></td>
          <td>${srcLabel}</td>
          <td>${item.cn}</td>
          <td class="mono-cell">${escapeHtml(item.caps_applied || "-")} ${egmofCapConfidenceBadge(item)}</td>
          ${renderSmilesCell(item.capped_smiles)}
          <td class="mono-cell" title="${escapeHtml(provTxt)}">${escapeHtml(provTxt)}</td>
          <td>${zaoLabel}</td>
        </tr>`;
      })
      .join("");

    syncEgmofLinkerCheckboxes({ announce: false });
  }

  function renderEgmofExtraction(data, metrics = null, mofCsvName = null, { preserveSelection = false, resetPage = true, persist = true } = {}) {
    state.egmofExtracted = data;
    renderEgmofMofs(data.mofs || [], metrics, mofCsvName, { preserveSelection, resetPage, persist: false });
    if (persist) saveEgmofSnapshot();

    const linkers = data.linkers || [];
    if (!preserveSelection) {
      state.egmofLinkerSelected = new Set(getActiveEgmofLinkerPool().map((item) => item.index));
    }
    if (resetPage) {
      egmofLinkerCardPager.reset();
      egmofLinkerTablePager.reset();
    }
    const sum = data.summary || {};
    $("egmof-linker-empty").classList.toggle("hidden", linkers.length > 0);
    $("egmof-linker-results").classList.toggle("hidden", linkers.length === 0);

    if (!linkers.length) {
      $("egmof-linker-preview-note")?.classList.add("hidden");
      renderSmartNextStepBar("egmof", null);
      syncRecipeButtons();
      if ((data.errors || []).length) {
        showToast(t("egmof.toast_extract_err", { n: data.errors.length, err: tx(data.errors[0].error) }), "error");
      }
      return;
    }

    $("egmof-stat-mofs").textContent = String(sum.total_mofs ?? 0);
    $("egmof-stat-linkers").textContent = String(sum.unique_linkers ?? 0);
    $("egmof-stat-novel").textContent = `${sum.known_linkers ?? 0} / ${sum.novel_linkers ?? 0}`;
    $("egmof-stat-eligible").textContent = `${sum.zao_eligible_count ?? 0} / ${sum.unique_linkers ?? 0}`;
    renderSmartNextStepBar("egmof", data);

    if (data.output_linkers_csv_name) {
      $("dl-egmof-linkers-csv").href = `/api/download/outputs/${encodeURIComponent(data.output_linkers_csv_name)}`;
      $("dl-egmof-linkers-csv").classList.remove("hidden");
    } else {
      $("dl-egmof-linkers-csv").classList.add("hidden");
    }

    const previewLimit = Math.max(1, Number(sum.svg_preview_limit) || EGMOF_SVG_PREVIEW_LIMIT);
    const previewCount = Math.min(linkers.length, sum.svg_preview_count ?? previewLimit);
    const previewNoteEl = $("egmof-linker-preview-note");
    const previewNoteTextEl = $("egmof-linker-preview-note-text");
    if (previewNoteEl && previewNoteTextEl) {
      const isCapped = linkers.length > previewCount;
      previewNoteEl.classList.toggle("hidden", !isCapped);
      if (isCapped) {
        previewNoteTextEl.textContent = t("egmof.preview_cap_note", {
          shown: previewCount,
          total: linkers.length,
        });
      }
    }

    egmofLinkerCardPager.render();
    renderEgmofLinkerTablePage();
    state.egmofCapRec = computeEgmofCappingRecommendation(linkers, $("egmof-cap-mode")?.value || "auto");
    if (state.egmofCapRec.needs_review) {
      state.dismissedRecs.egmof = false;
    }
    renderEgmofRecommendations();
  }

  async function runExtractLinkers(metrics = null, mofCsvName = null) {
    const mofs = parseMofTextarea($("egmof-mof-input").value);
    if (!mofs.length) {
      extractLinkersRunner.abort();
      $("egmof-linker-grid")?.classList.remove("is-loading");
      setFieldError($("egmof-mof-input"), t("egmof.toast_need_mofs"), {
        i18nKey: "egmof.toast_need_mofs",
      });
      return;
    }
    clearFieldError($("egmof-mof-input"));
    $("egmof-linker-grid")?.classList.add("is-loading");
    try {
      const outcome = await extractLinkersRunner.run(({ signal }) =>
        apiJson("/api/egmof/extract-linkers", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mofs,
            capping_mode: $("egmof-cap-mode").value,
            deduplicate: $("egmof-dedup").checked,
            save_csv: true,
          }),
          signal,
        })
      );
      if (outcome.stale) return;
      const data = outcome.result;
      renderEgmofExtraction(data, metrics, mofCsvName);
      refreshSystem();
      showToast(
        t("egmof.toast_extracted", {
          unique: data.summary.unique_linkers,
          eligible: data.summary.zao_eligible_count,
        })
      );
    } catch (err) {
      if (isAbortError(err)) return;
      showToast(err.message, "error");
    } finally {
      if (!extractLinkersRunner.isPending()) {
        $("egmof-linker-grid")?.classList.remove("is-loading");
      }
    }
  }

  $("btn-load-egmof-demo").addEventListener("click", () =>
    runPendingAction(
      $("btn-load-egmof-demo"),
      async () => {
        try {
          const data = await apiJson("/api/egmof/demo");
          $("egmof-mof-input").value = formatMofTextarea(data.mofs || []);
          if ((data.mofs || []).length) clearFieldError($("egmof-mof-input"));
          saveWorkbenchState();
          await runExtractLinkers();
        } catch (err) {
          if (!isAbortError(err)) showToast(err.message, "error");
        }
      },
      { busyKey: "pending.loading" }
    )
  );

  const egmofFileInput = $("egmof-file-input");
  const egmofFileLabel = document.querySelector('label[for="egmof-file-input"]');

  function handleEgmofFile(file) {
    if (!file) return;
    return runPendingAction(
      egmofFileLabel,
      async () => {
        const fd = new FormData();
        fd.append("file", file);
        try {
          const data = await apiJson("/api/egmof/parse-mof-csv", { method: "POST", body: fd });
          $("egmof-mof-input").value = formatMofTextarea(data.mofs || []);
          if ((data.mofs || []).length) clearFieldError($("egmof-mof-input"));
          saveWorkbenchState();
          await runExtractLinkers();
        } catch (err) {
          if (!isAbortError(err)) showToast(err.message, "error");
        } finally {
          if (egmofFileInput) egmofFileInput.value = "";
        }
      },
      { busyKey: "pending.importing", inputEl: egmofFileInput }
    );
  }

  egmofFileInput?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    return handleEgmofFile(file);
  });

  attachFileDropzone(egmofFileLabel, egmofFileInput, handleEgmofFile);
  attachFileDropzone($("egmof-mof-input"), egmofFileInput, handleEgmofFile);

  $("btn-extract-linkers").addEventListener("click", () =>
    runPendingAction($("btn-extract-linkers"), () => runExtractLinkers(), {
      busyKey: "pending.extracting",
    })
  );
  $("egmof-cap-mode").addEventListener("change", () => {
    if ($("egmof-mof-input").value.trim()) {
      runExtractLinkers(null, state.egmofMofCsvName);
    }
  });
  $("egmof-dedup").addEventListener("change", () => {
    if ($("egmof-mof-input").value.trim()) {
      runExtractLinkers(null, state.egmofMofCsvName);
    }
  });

  $("egmof-mof-tbody").addEventListener("change", (e) => {
    const cb = e.target.closest(".egmof-mof-check");
    if (!cb) return;
    const idx = Number(cb.dataset.mofIdx);
    if (cb.checked) state.egmofMofSelected.add(idx);
    else state.egmofMofSelected.delete(idx);
    updateEgmofMofSelectAllUi();
  });

  $("egmof-select-all-mofs").addEventListener("change", (e) => {
    const checked = e.target.checked;
    if (checked) {
      state.egmofMofSelected = new Set(state.egmofMofs.map((m, i) => m.index ?? i));
    } else {
      state.egmofMofSelected.clear();
    }
    document.querySelectorAll(".egmof-mof-check").forEach((cb) => {
      cb.checked = checked;
    });
    updateEgmofMofSelectAllUi();
  });

  // Cancellable EGMOF subprocess jobs: POST /api/jobs/{id}/cancel kills the whole process tree.
  $("btn-cancel-egmof-gen").addEventListener("click", () =>
    cancelJob(activeJobIds.egmof_generate, $("btn-cancel-egmof-gen"))
  );
  $("btn-cancel-egmof-cif").addEventListener("click", () =>
    cancelJob(activeJobIds.egmof_cif, $("btn-cancel-egmof-cif"))
  );

  function attachEgmofGenJob(jobId, initialJob = null) {
    const btn = $("btn-run-egmof-gen");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    clearJobRecoveryBanner("egmof_generate");
    $("egmof-gen-progress-wrap").classList.remove("hidden");
    pollJob(jobId, {
      slot: "egmof_generate",
      logEl: $("egmof-gen-log-box"),
      badgeEl: $("egmof-gen-status-badge"),
      cancelBtn: $("btn-cancel-egmof-gen"),
      progressMetaEl: $("egmof-gen-progress-meta"),
      progressBarEl: $("egmof-gen-progress-bar"),
      progressTextEl: $("egmof-gen-progress-text"),
      initialJob,
      onStatus: (status, job) => {
        state.lastEgmofGenStatus = status;
        state.lastEgmofGenQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        setControlBusy(btn, false);
        clearJobRecoveryBanner("egmof_generate");
        state.lastEgmofGenStatus = "done";
        $("egmof-mof-input").value = formatMofTextarea(res.raw_mofs || res.mofs || []);
        saveWorkbenchState();
        renderEgmofExtraction(res, res.metrics || null, res.mof_csv_name || null);
        showToast(
          t("egmof.toast_gen_done", {
            mofs: res.mofs_count,
            linkers: res.summary?.unique_linkers ?? 0,
          })
        );
      },
      onError: (errMsg, info) => {
        setControlBusy(btn, false);
        const cancelled = Boolean(info && info.cancelled);
        state.lastEgmofGenStatus = cancelled ? "cancelled" : "error";
        if (cancelled) {
          clearJobRecoveryBanner("egmof_generate");
          showToast(errMsg, "info");
        } else {
          const toastOpts = showJobRecoveryBanner("egmof_generate", errMsg, info?.job);
          showToast(errMsg, "error", toastOpts);
        }
      },
    });
  }

  function attachEgmofCifJob(jobId, initialJob = null) {
    const btn = $("btn-egmof-build-cif");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    clearJobRecoveryBanner("egmof_cif");
    $("egmof-cif-progress-wrap").classList.remove("hidden");
    pollJob(jobId, {
      slot: "egmof_cif",
      logEl: $("egmof-cif-log-box"),
      badgeEl: $("egmof-cif-status-badge"),
      cancelBtn: $("btn-cancel-egmof-cif"),
      progressMetaEl: $("egmof-cif-progress-meta"),
      progressBarEl: $("egmof-cif-progress-bar"),
      progressTextEl: $("egmof-cif-progress-text"),
      initialJob,
      onStatus: (status, job) => {
        state.lastEgmofCifStatus = status;
        state.lastEgmofCifQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        setControlBusy(btn, false);
        clearJobRecoveryBanner("egmof_cif");
        $("dl-egmof-cif-zip").href = `/api/download/outputs/${encodeURIComponent(res.zip_filename)}`;
        $("dl-egmof-cif-zip").classList.remove("hidden");
        showToast(t("egmof.toast_cif_done", { ok: res.success_count, req: res.requested_count }));
      },
      onError: (errMsg, info) => {
        setControlBusy(btn, false);
        const cancelled = Boolean(info && info.cancelled);
        state.lastEgmofCifStatus = cancelled ? "cancelled" : "error";
        if (cancelled) {
          clearJobRecoveryBanner("egmof_cif");
          showToast(errMsg, "info");
        } else {
          const toastOpts = showJobRecoveryBanner("egmof_cif", errMsg, info?.job);
          showToast(errMsg, "error", toastOpts);
        }
      },
    });
  }

  $("btn-run-egmof-gen").addEventListener("click", async () => {
    const btn = $("btn-run-egmof-gen");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    state.lastEgmofGenStatus = "queued";
    $("egmof-gen-progress-wrap").classList.remove("hidden");
    applyJobBadge($("egmof-gen-status-badge"), "queued", 0);
    $("egmof-gen-log-box").textContent = t("egmof.gen_log_prep");
    $("dl-egmof-cif-zip").classList.add("hidden");

    try {
      const { job_id } = await apiJson("/api/egmof/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target: Number($("egmof-target").value) || 25.0,
          num_samples: Number($("egmof-num-samples").value) || 64,
          sampler: $("egmof-sampler").value,
          steps: Number($("egmof-steps").value) || 50,
          topk: Number($("egmof-topk").value) || 5,
          wmse_target: Number($("egmof-wmse-target").value) || 0.5,
          device: $("egmof-device").value || "auto",
          seed: Number($("egmof-seed").value) || 42,
          capping_mode: $("egmof-cap-mode").value,
          deduplicate: $("egmof-dedup").checked,
          timeout_sec: Number($("egmof-timeout").value) || 1800,
        }),
      });
      refreshQueue();
      attachEgmofGenJob(job_id);
    } catch (err) {
      handleJobSubmitFailure("egmof_generate", err, { btn });
    }
  });

  $("btn-egmof-build-cif").addEventListener("click", async () => {
    const selected = state.egmofMofs
      .filter((m, i) => state.egmofMofSelected.has(m.index ?? i))
      .map((m) => m.filename)
      .filter(Boolean);
    if (!selected.length) {
      showToast(t("egmof.toast_need_cif_sel"), "error");
      return;
    }

    const btn = $("btn-egmof-build-cif");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    $("egmof-cif-progress-wrap").classList.remove("hidden");
    state.lastEgmofCifStatus = "queued";
    state.lastEgmofCifQueuePos = 0;
    applyJobBadge($("egmof-cif-status-badge"), "queued", 0);
    $("egmof-cif-log-box").textContent = t("egmof.cif_log_start", { n: selected.length });
    $("dl-egmof-cif-zip").classList.add("hidden");

    try {
      const { job_id } = await apiJson("/api/egmof/build-cif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mof_names: selected,
          opt_engine: $("egmof-cif-opt").value || "mmff",
          timeout_sec: Number($("egmof-timeout").value) || 1800,
        }),
      });
      refreshQueue();
      attachEgmofCifJob(job_id);
    } catch (err) {
      handleJobSubmitFailure("egmof_cif", err, { btn });
    }
  });

  // ---------------------------------------------------------------------------
  // Shared: cross-panel handoff router
  // ---------------------------------------------------------------------------

  function formatMoleculeLines(molecules) {
    return (molecules || [])
      .filter((m) => m && m.smiles)
      .map((m, idx) => {
        const name = String(m.name || "").replace(/[\r\n]+/g, " ").trim() || `Mol_${idx + 1}`;
        const field = /[",]/.test(name) || name.startsWith("#") ? `"${name.replaceAll('"', '""')}"` : name;
        return `${field},${m.smiles}`;
      })
      .join("\n");
  }

  const CHAIN_SLOT_BUTTON_IDS = {
    encode: "btn-run-encode",
    cluster: "btn-run-cluster",
    train: "btn-run-train",
    predict: "btn-run-predict",
    search: "btn-run-search",
  };
  let workflowChainSeq = 0;

  function isSlotBusy(slot) {
    if (!slot) return false;
    if (activeJobIds[slot]) return true;
    const btnId = CHAIN_SLOT_BUTTON_IDS[slot];
    const btn = btnId ? $(btnId) : null;
    if (!btn) return false;
    return Boolean(
      activePendingControls.has(btn) ||
        btn.disabled ||
        btn.classList.contains("is-busy") ||
        btn.getAttribute("aria-busy") === "true"
    );
  }

  function isChainActive(chainId) {
    return Boolean(state.workflowChain && chainId && state.workflowChain.chainId === chainId);
  }

  function isChainBlockingNewStart() {
    return Boolean(state.workflowChain && state.workflowChain.status !== "completed");
  }

  function isChainBoundToJob(slot, jobId) {
    return Boolean(
      state.workflowChain &&
        state.workflowChain.status === "running" &&
        slot &&
        jobId &&
        state.workflowChain.waitingForSlot === slot &&
        state.workflowChain.activeJobId === jobId
    );
  }

  function chainStepLabel(target) {
    if (target === "encode") return t("chain.step_encode");
    if (target === "cluster") return t("chain.step_cluster");
    if (target === "train") return t("chain.step_train");
    if (target === "predict") return t("chain.step_predict");
    if (target === "search") return t("chain.step_search");
    return target;
  }

  function chainStepTabId(target) {
    if (target === "encode") return "tab-btn-encode";
    if (target === "cluster") return "tab-btn-cluster";
    if (target === "train" || target === "predict") return "tab-btn-train";
    if (target === "search") return "tab-btn-search";
    return "tab-btn-encode";
  }

  function resolveChainPauseReason(chain) {
    if (!chain) return "";
    const info = chain.pauseReasonI18n;
    if (info && info.key) {
      const vars = { ...(info.vars || {}) };
      if (vars.slotKey) {
        vars.slot = t(vars.slotKey);
        delete vars.slotKey;
      }
      if (vars.stepKey) {
        vars.step = t(vars.stepKey);
        delete vars.stepKey;
      }
      return t(info.key, vars);
    }
    return chain.pauseReason || t("common.job_failed");
  }

  function recordChainStepResult(chain, { target, jobId = null, status = "done", artifactName = "" } = {}) {
    if (!chain || !target) return;
    if (!Array.isArray(chain.stepResults)) chain.stepResults = [];
    const entry = {
      target,
      jobId: jobId || null,
      status,
      artifactName: String(artifactName || "").trim(),
      tabId: chainStepTabId(target),
    };
    const idx = chain.currentIndex;
    if (Number.isInteger(idx) && idx >= 0) {
      chain.stepResults[idx] = entry;
    } else {
      chain.stepResults.push(entry);
    }
  }

  function markCurrentChainStepHandoffApplied(chainId, target) {
    if (!isChainActive(chainId)) return;
    const step = state.workflowChain.steps?.[state.workflowChain.currentIndex];
    if (step && step.target === target) {
      step.handoffApplied = true;
      saveWorkflowChainSnapshot();
    }
  }

  function renderWorkflowChainBanner() {
    const banner = $("workflow-chain-banner");
    const badgeEl = $("workflow-chain-badge");
    const textEl = $("workflow-chain-text");
    const stepsEl = $("workflow-chain-steps");
    const pauseToggleWrap = $("chain-pause-toggle-wrap");
    const pauseToggle = $("chain-pause-toggle");
    const continueBtn = $("btn-continue-chain");
    const remediateBtn = $("btn-chain-remediate");
    const retryBtn = $("btn-retry-chain");
    const dismissBtn = $("btn-dismiss-chain");
    const cancelBtn = $("btn-cancel-chain");
    if (!banner || !textEl) return;
    if (!state.workflowChain) {
      ZaoFocus.setElementHidden(banner, true, {
        fallbacks: [document.querySelector(".tab-panel.active"), $("main-content")],
      });
      banner.classList.remove("is-paused", "is-checkpoint", "is-completed");
      textEl.textContent = "";
      if (stepsEl) {
        stepsEl.innerHTML = "";
        stepsEl.classList.add("hidden");
      }
      if (pauseToggleWrap) pauseToggleWrap.classList.remove("hidden");
      if (continueBtn) continueBtn.classList.add("hidden");
      if (remediateBtn) {
        remediateBtn.classList.add("hidden");
        remediateBtn._recoveryAction = null;
        remediateBtn._recoveryPanel = null;
      }
      if (retryBtn) retryBtn.classList.add("hidden");
      if (dismissBtn) dismissBtn.classList.add("hidden");
      if (cancelBtn) cancelBtn.classList.remove("hidden");
      refreshAllSmartNextSteps();
      return;
    }
    const { steps, currentIndex, status, stepResults } = state.workflowChain;
    const isPaused = status === "paused";
    const isCheckpoint = status === "checkpoint";
    const isCompleted = status === "completed";
    const isRunning = !isPaused && !isCheckpoint && !isCompleted;
    const active = chainStepLabel(steps[currentIndex]?.target || "");
    const nextStep = steps[currentIndex + 1];
    const activePanel = document.querySelector(".tab-panel.active");

    banner.classList.toggle("is-paused", isPaused);
    banner.classList.toggle("is-checkpoint", isCheckpoint);
    banner.classList.toggle("is-completed", isCompleted);

    if (pauseToggle && typeof state.workflowChain.pauseBetweenSteps === "boolean") {
      pauseToggle.checked = state.workflowChain.pauseBetweenSteps;
    }

    if (badgeEl) {
      if (isPaused) {
        badgeEl.className = "badge badge-warn";
        badgeEl.textContent = t("chain.badge_paused");
      } else if (isCheckpoint) {
        badgeEl.className = "badge badge-info";
        badgeEl.textContent = t("chain.badge_checkpoint");
      } else if (isCompleted) {
        badgeEl.className = "badge badge-ok";
        badgeEl.textContent = t("chain.badge_completed");
      } else {
        badgeEl.className = "badge badge-info";
        badgeEl.textContent = t("chain.badge");
      }
    }

    const pausedTarget = state.workflowChain.pauseTarget || steps[currentIndex]?.target || state.workflowChain.waitingForSlot || null;
    const pauseReason = isPaused ? resolveChainPauseReason(state.workflowChain) : "";
    const cachedPausedRec = pausedTarget ? state.jobRecovery[pausedTarget] : null;
    const canReuseCachedDiag = Boolean(
      cachedPausedRec?.diagnosis &&
        !state.workflowChain.pauseReasonI18n &&
        (!cachedPausedRec.errMsg || !pauseReason || cachedPausedRec.errMsg === pauseReason)
    );
    const pausedDiag = isPaused && pausedTarget && JOB_RECOVERY_PANELS[pausedTarget]
      ? (canReuseCachedDiag
          ? cachedPausedRec.diagnosis
          : classifyJobFailure(pauseReason, pausedTarget, state.workflowChain.pauseJob || null))
      : null;
    const pausedRemAction = pausedDiag ? getRecoveryRemediationAction(pausedDiag) : null;
    if (remediateBtn) {
      if (isPaused && pausedRemAction) {
        remediateBtn.textContent = t(pausedRemAction.labelKey, pausedRemAction.labelVars || {});
        remediateBtn._recoveryAction = pausedRemAction;
        remediateBtn._recoveryPanel = pausedTarget;
        remediateBtn.dataset.recoveryAction = pausedRemAction.id;
        remediateBtn.dataset.recoveryCategory = pausedDiag.category;
      } else {
        remediateBtn._recoveryAction = null;
        remediateBtn._recoveryPanel = null;
        delete remediateBtn.dataset.recoveryAction;
        delete remediateBtn.dataset.recoveryCategory;
      }
    }

    // Show the buttons for this state first, then hide the rest through ZaoFocus so a
    // focused button that disappears hands focus to a visible one (never to <body>).
    ZaoFocus.setElementHidden(banner, false);
    const shownChainButtons = [];
    if (continueBtn && isCheckpoint) shownChainButtons.push(continueBtn);
    if (remediateBtn && isPaused && pausedRemAction) shownChainButtons.push(remediateBtn);
    if (retryBtn && isPaused) shownChainButtons.push(retryBtn);
    if (dismissBtn && !isRunning) shownChainButtons.push(dismissBtn);
    if (cancelBtn && isRunning) shownChainButtons.push(cancelBtn);
    shownChainButtons.forEach((btn) => ZaoFocus.setElementHidden(btn, false));
    const chainButtonFallbacks = [...shownChainButtons, activePanel, $("main-content")];
    if (continueBtn && !isCheckpoint) {
      ZaoFocus.setElementHidden(continueBtn, true, { fallbacks: chainButtonFallbacks });
    }
    if (remediateBtn && !(isPaused && pausedRemAction)) {
      ZaoFocus.setElementHidden(remediateBtn, true, { fallbacks: chainButtonFallbacks });
    }
    if (retryBtn && !isPaused) {
      ZaoFocus.setElementHidden(retryBtn, true, { fallbacks: chainButtonFallbacks });
    }
    if (dismissBtn && isRunning) {
      ZaoFocus.setElementHidden(dismissBtn, true, { fallbacks: chainButtonFallbacks });
    }
    if (cancelBtn && !isRunning) {
      ZaoFocus.setElementHidden(cancelBtn, true, { fallbacks: chainButtonFallbacks });
    }
    if (pauseToggleWrap) {
      ZaoFocus.setElementHidden(pauseToggleWrap, isCompleted, { fallbacks: chainButtonFallbacks });
    }

    if (stepsEl) {
      const hadStepFocus = Boolean(
        document.activeElement && stepsEl.contains(document.activeElement)
      );
      const focusedStepIdx = hadStepFocus ? document.activeElement?.dataset?.chainStepIndex : null;
      stepsEl.innerHTML = "";
      stepsEl.setAttribute("aria-label", t("chain.steps_group_aria"));
      const resultsArr = Array.isArray(stepResults) ? stepResults : [];
      const totalSteps = Math.max(steps.length, isCompleted ? resultsArr.filter(Boolean).length : 0);
      stepsEl.classList.toggle("hidden", totalSteps === 0);

      for (let idx = 0; idx < totalSteps; idx++) {
        if (idx > 0) {
          const sep = document.createElement("span");
          sep.className = "workflow-chain-step-sep";
          sep.setAttribute("aria-hidden", "true");
          sep.textContent = "→";
          stepsEl.appendChild(sep);
        }
        const result = resultsArr[idx] || null;
        const stepSpec = steps[idx] || null;
        const target = result?.target || stepSpec?.target || "";
        const label = chainStepLabel(target);
        const isStepDone = Boolean(result && result.target) || isCompleted;

        if (isStepDone) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "workflow-chain-step-link is-done";
          btn.dataset.chainTab = result?.tabId || chainStepTabId(target);
          btn.dataset.chainTarget = target;
          btn.dataset.chainStepIndex = String(idx);
          if (result?.jobId) btn.dataset.chainJobId = result.jobId;
          btn.textContent = result?.artifactName
            ? `${idx + 1}. ${label}: ${result.artifactName}`
            : `${idx + 1}. ${label}`;
          stepsEl.appendChild(btn);
        } else if (idx === currentIndex) {
          const chip = document.createElement("span");
          const stateClass = isPaused ? "is-paused" : isCheckpoint ? "is-checkpoint" : "is-running";
          const stateLabel = isPaused
            ? t("chain.step_state_paused")
            : isCheckpoint
              ? t("chain.step_state_checkpoint")
              : t("chain.step_state_running");
          chip.className = `workflow-chain-step-chip is-current ${stateClass}`;
          chip.setAttribute("aria-current", "step");
          chip.dataset.chainTarget = target;
          const titleSpan = document.createElement("span");
          titleSpan.textContent = `${idx + 1}. ${label}`;
          const stateSpan = document.createElement("span");
          stateSpan.className = "workflow-chain-step-state";
          stateSpan.textContent = `· ${stateLabel}`;
          chip.appendChild(titleSpan);
          chip.appendChild(stateSpan);
          stepsEl.appendChild(chip);
        } else if (idx < currentIndex) {
          const chip = document.createElement("span");
          chip.className = "workflow-chain-step-chip is-muted";
          chip.dataset.chainTarget = target;
          chip.textContent = `${idx + 1}. ${label}`;
          stepsEl.appendChild(chip);
        } else {
          const chip = document.createElement("span");
          chip.className = "workflow-chain-step-chip is-pending";
          chip.dataset.chainTarget = target;
          const titleSpan = document.createElement("span");
          titleSpan.textContent = `${idx + 1}. ${label}`;
          const stateSpan = document.createElement("span");
          stateSpan.className = "workflow-chain-step-state";
          stateSpan.textContent = `· ${t("chain.step_state_pending")}`;
          chip.appendChild(titleSpan);
          chip.appendChild(stateSpan);
          stepsEl.appendChild(chip);
        }
      }

      if (hadStepFocus) {
        const nextFocusTarget =
          (focusedStepIdx != null &&
            stepsEl.querySelector(`.workflow-chain-step-link[data-chain-step-index="${focusedStepIdx}"]`)) ||
          stepsEl.querySelector(".workflow-chain-step-link") ||
          shownChainButtons[0] ||
          activePanel ||
          $("main-content");
        if (nextFocusTarget && typeof nextFocusTarget.focus === "function") {
          nextFocusTarget.focus();
        }
      }
    }

    if (isPaused) {
      textEl.textContent = t("chain.paused_text", {
        current: currentIndex + 1,
        total: steps.length,
        active,
        reason: resolveChainPauseReason(state.workflowChain),
      });
    } else if (isCheckpoint) {
      textEl.textContent = t("chain.checkpoint_text", {
        current: currentIndex + 1,
        total: steps.length,
        active,
      });
    } else if (isCompleted) {
      const results = (Array.isArray(stepResults) ? stepResults : []).filter(Boolean);
      const count = results.length || steps.length;
      textEl.textContent = t("chain.completed_text", { total: count });
    } else {
      textEl.textContent = nextStep
        ? t("chain.running_next", {
            current: currentIndex + 1,
            total: steps.length,
            active,
            next: chainStepLabel(nextStep.target),
          })
        : t("chain.running_final", {
            current: currentIndex + 1,
            total: steps.length,
            active,
          });
    }
    refreshAllSmartNextSteps();
  }

  function clearWorkflowChain({ notify = false, toastKey = "chain.toast_cancelled" } = {}) {
    state.workflowChain = null;
    saveWorkflowChainSnapshot();
    renderWorkflowChainBanner();
    if (notify) {
      showToast(t(toastKey), "info");
    }
  }

  function pauseWorkflowChain(reason, { i18nKey = null, i18nVars = null, job = null } = {}) {
    if (!state.workflowChain) return;
    const stepTarget = state.workflowChain.steps?.[state.workflowChain.currentIndex]?.target || state.workflowChain.waitingForSlot || null;
    state.workflowChain.status = "paused";
    state.workflowChain.activeJobId = null;
    state.workflowChain.pendingSubmission = false;
    state.workflowChain.pauseReason = reason || t("common.job_failed");
    state.workflowChain.pauseReasonI18n = i18nKey ? { key: i18nKey, vars: i18nVars || null } : null;
    state.workflowChain.pauseTarget = stepTarget;
    state.workflowChain.pauseJob =
      job && typeof job === "object"
        ? {
            job_id: job.job_id || null,
            error: job.error || null,
            logs: Array.isArray(job.logs) ? job.logs.slice(-8) : [],
          }
        : null;
    saveWorkflowChainSnapshot();
    renderWorkflowChainBanner();
  }

  function checkpointWorkflowChain() {
    if (!state.workflowChain) return;
    state.workflowChain.status = "checkpoint";
    state.workflowChain.activeJobId = null;
    state.workflowChain.pendingSubmission = false;
    state.workflowChain.pauseReason = null;
    state.workflowChain.pauseReasonI18n = null;
    state.workflowChain.pauseJob = null;
    saveWorkflowChainSnapshot();
    renderWorkflowChainBanner();
  }

  function completeWorkflowChain(finalStep = null) {
    if (!state.workflowChain) return;
    if (finalStep && finalStep.target) {
      recordChainStepResult(state.workflowChain, finalStep);
    }
    state.workflowChain.status = "completed";
    state.workflowChain.activeJobId = null;
    state.workflowChain.pendingSubmission = false;
    state.workflowChain.waitingForSlot = null;
    state.workflowChain.pauseReason = null;
    state.workflowChain.pauseReasonI18n = null;
    state.workflowChain.pauseJob = null;
    saveWorkflowChainSnapshot();
    renderWorkflowChainBanner();
  }

  function startWorkflowChain(steps, { recipeId = null, pauseBetweenSteps = null } = {}) {
    const chainId = `chain_${++workflowChainSeq}`;
    const pausePref =
      typeof pauseBetweenSteps === "boolean"
        ? pauseBetweenSteps
        : Boolean($("chain-pause-toggle")?.checked);
    state.workflowChain = {
      chainId,
      recipeId: typeof recipeId === "string" && recipeId ? recipeId : null,
      pauseBetweenSteps: pausePref,
      steps,
      stepResults: [],
      currentIndex: 0,
      waitingForSlot: steps[0]?.target || null,
      activeJobId: null,
      pendingSubmission: false,
      status: "running",
      pauseReason: null,
      pauseReasonI18n: null,
      pauseJob: null,
    };
    saveWorkflowChainSnapshot();
    renderWorkflowChainBanner();
    return chainId;
  }

  async function cancelWorkflowChain() {
    const chain = state.workflowChain;
    if (!chain) return;
    const activeJobId = chain.activeJobId;
    clearWorkflowChain({ notify: true, toastKey: "chain.toast_cancelled" });
    if (activeJobId) {
      await cancelJob(activeJobId);
    }
  }

  function dismissWorkflowChain() {
    if (!state.workflowChain) return;
    clearWorkflowChain({ notify: true, toastKey: "chain.toast_dismissed" });
  }

  const WORKFLOW_RECIPES = {
    predict_encode_cluster: {
      id: "predict_encode_cluster",
      labelKey: "chain.recipe_predict_encode_cluster",
      sourcePanel: "panel-train",
      sourceTabId: "tab-btn-train",
      sourceFocusId: "card-predict",
      keywords: "predict encode cluster recipe chain 预测 编码 聚类 配方",
      steps: [
        { target: "encode", autoRun: true },
        {
          target: "cluster",
          autoRun: true,
          mapInput: (res, _chain, prevPayload) => {
            const stem = (res?.output_npy_name || "").replace(/\.npy$/i, "");
            return {
              ...(prevPayload || {}),
              library: stem,
              validCount: res?.valid_count || 0,
              toast: t("chain.toast_handing_off", { stem }),
            };
          },
        },
      ],
      checkReadiness: (options = {}) => {
        const count = Array.isArray(options.molecules)
          ? options.molecules.length
          : getVisiblePredictRows().filter((r) => state.predictSelected.has(r.index)).length;
        if (count > 0) {
          return { ready: true, status: "ready", reasonKey: null, reason: "", shortReasonKey: null, shortReason: "" };
        }
        return {
          ready: false,
          status: "missing",
          reasonKey: "chain.recipe_need_predict_selection",
          reason: t("chain.recipe_need_predict_selection"),
          shortReasonKey: "chain.recipe_short_predict_selection",
          shortReason: t("chain.recipe_short_predict_selection"),
        };
      },
      prepare: (options = {}) => {
        let molecules = Array.isArray(options.molecules) ? options.molecules : null;
        if (!molecules) {
          const rows = getVisiblePredictRows().filter((r) => state.predictSelected.has(r.index));
          molecules = rows.map((r) => ({ name: r.name, smiles: r.smiles }));
        }
        if (!molecules.length) {
          showToast(t("chain.recipe_need_predict_selection"), "error");
          return null;
        }
        return {
          target: "encode",
          payload: {
            molecules,
            prefix: options.prefix || "predict_cluster",
            autoRun: true,
            recipeId: "predict_encode_cluster",
            chain: [{ target: "cluster", autoRun: true }],
            toast: t("predict.toast_chain_cluster", { n: molecules.length }),
          },
        };
      },
    },

    scaffold_train_holdout: {
      id: "scaffold_train_holdout",
      labelKey: "chain.recipe_scaffold_train_holdout",
      sourcePanel: "panel-scaffold",
      sourceTabId: "tab-btn-scaffold",
      keywords: "scaffold train holdout predict recipe chain 骨架 训练 留出 预测 配方",
      steps: [
        { target: "train", autoRun: true },
        {
          target: "predict",
          autoRun: true,
          mapInput: (res, chain, prevPayload) => {
            const modelName = res?.model_name || "";
            const trainLibrary = typeof chain?.trainLibrary === "string" ? chain.trainLibrary : "";
            return {
              ...(prevPayload || {}),
              modelName,
              library: trainLibrary,
              toast: t("chain.toast_handing_off_predict", { name: modelName }),
            };
          },
        },
      ],
      checkReadiness: (options = {}) => {
        const partitions = options.partitions || getScaffoldTrainHoldoutPartitions();
        if (!partitions || !partitions.ready) {
          return {
            ready: false,
            status: "missing",
            reasonKey: "scaffold.train_holdout_disabled",
            reason: t("scaffold.train_holdout_disabled"),
            shortReasonKey: "chain.recipe_short_scaffold_split",
            shortReason: t("chain.recipe_short_scaffold_split"),
          };
        }
        if (!options.partitions && partitions.trainCollapsed) {
          return {
            ready: false,
            status: "missing",
            reasonKey: "scaffold.train_holdout_collapsed_hint",
            reason: t("scaffold.train_holdout_collapsed_hint"),
            shortReasonKey: "chain.recipe_short_scaffold_collapsed",
            shortReason: t("chain.recipe_short_scaffold_collapsed"),
          };
        }
        if (!options.partitions && partitions.testMissingClasses.length > 0) {
          const missing = partitions.testMissingClasses.join(", ");
          return {
            ready: true,
            status: "ready",
            warning: true,
            reasonKey: "scaffold.train_holdout_missing_test_hint",
            reason: t("scaffold.train_holdout_missing_test_hint", { missing }),
            shortReasonKey: null,
            shortReason: "",
          };
        }
        return { ready: true, status: "ready", reasonKey: null, reason: "", shortReasonKey: null, shortReason: "" };
      },
      prepare: (options = {}) => {
        const partitions = options.partitions || getScaffoldTrainHoldoutPartitions();
        if (!partitions || !partitions.ready) {
          showToast(t("scaffold.train_holdout_disabled"), "error");
          return null;
        }
        if (!options.partitions) {
          if (partitions.trainCollapsed) {
            showToast(t("scaffold.train_holdout_collapsed_hint"), "error");
            return null;
          }
          if (partitions.testMissingClasses.length > 0 && !options.confirmMissingClasses) {
            const ok = confirm(
              t("scaffold.confirm_holdout_missing_classes", {
                missing: partitions.testMissingClasses.join(", "),
              })
            );
            if (!ok) return null;
          }
        }
        return {
          target: "train",
          payload: {
            molecules: partitions.trainRows.map((r) => ({ name: r.name, smiles: r.smiles, target: r.target })),
            targetCol: partitions.targetCol,
            sourceLabel: `${t("nav.scaffold")} · Train`,
            sourceDatasetName: state.scaffoldCsvFileName || "",
            autoRun: true,
            recipeId: "scaffold_train_holdout",
            chain: [
              {
                target: "predict",
                autoRun: true,
                payload: {
                  molecules: partitions.testRows.map((r) => ({ name: r.name, smiles: r.smiles })),
                  targets: partitions.testRows.map((r) => r.target ?? ""),
                  targetCol: partitions.targetCol,
                },
              },
            ],
            toast: t("scaffold.toast_chain_train_holdout", {
              train: partitions.trainRows.length,
              test: partitions.testRows.length,
            }),
          },
        };
      },
    },

    encode_to_search: {
      id: "encode_to_search",
      labelKey: "chain.recipe_encode_to_search",
      sourcePanel: "panel-encode",
      sourceTabId: "tab-btn-encode",
      keywords: "encode search similarity recipe chain 编码 相似性 检索 配方",
      steps: [
        { target: "encode", autoRun: true },
        {
          target: "search",
          autoRun: true,
          mapInput: (res, _chain, prevPayload) => {
            const stem = (res?.output_npy_name || "").replace(/\.npy$/i, "");
            return {
              ...(prevPayload || {}),
              library: stem,
              queryIndex: prevPayload?.queryIndex ?? 0,
              toast: t("chain.toast_handing_off_search", { stem }),
            };
          },
        },
      ],
      checkReadiness: (options = {}) => {
        const lines = typeof options.lines === "string" ? options.lines : ($("encode-smiles-input")?.value || "");
        const { smiles } = parseSmilesLines(lines);
        if (smiles.length > 0) {
          return { ready: true, status: "ready", reasonKey: null, reason: "", shortReasonKey: null, shortReason: "" };
        }
        return {
          ready: false,
          status: "missing",
          reasonKey: "chain.recipe_need_encode_smiles",
          reason: t("chain.recipe_need_encode_smiles"),
          shortReasonKey: "chain.recipe_short_encode_smiles",
          shortReason: t("chain.recipe_short_encode_smiles"),
        };
      },
      prepare: (options = {}) => {
        const lines = typeof options.lines === "string" ? options.lines : ($("encode-smiles-input")?.value || "");
        const { smiles } = parseSmilesLines(lines);
        if (!smiles.length) {
          showToast(t("chain.recipe_need_encode_smiles"), "error");
          return null;
        }
        const queryIndex =
          Number.isInteger(options.queryIndex) && options.queryIndex >= 0
            ? options.queryIndex
            : 0;
        return {
          target: "encode",
          payload: {
            lines,
            prefix: options.prefix || $("enc-prefix")?.value || "zao_embeddings",
            autoRun: true,
            recipeId: "encode_to_search",
            chain: [{ target: "search", autoRun: true, payload: { queryIndex } }],
            toast: t("chain.toast_recipe_encode_search"),
          },
        };
      },
    },

    train_to_predict: {
      id: "train_to_predict",
      labelKey: "chain.recipe_train_to_predict",
      sourcePanel: "panel-train",
      sourceTabId: "tab-btn-train",
      keywords: "train predict model recipe chain 训练 预测 模型 配方",
      steps: [
        { target: "train", autoRun: true },
        {
          target: "predict",
          autoRun: true,
          mapInput: (res, chain, prevPayload) => {
            const modelName = res?.model_name || "";
            const trainLibrary = typeof chain?.trainLibrary === "string" ? chain.trainLibrary : "";
            const existingSmiles = ($("pred-smiles-input")?.value || "").trim();
            const hasPredictSmiles = Boolean(
              existingSmiles ||
                (prevPayload?.lines && String(prevPayload.lines).trim()) ||
                (Array.isArray(prevPayload?.molecules) && prevPayload.molecules.length)
            );
            return {
              ...(prevPayload || {}),
              modelName,
              library: trainLibrary,
              focusInput: !hasPredictSmiles,
              requireCheckpoint: !hasPredictSmiles,
              toast: t("chain.toast_handing_off_predict", { name: modelName }),
            };
          },
        },
      ],
      checkReadiness: (options = {}) => {
        const ds = options.dataset || state.trainDataset;
        if (ds && Array.isArray(ds.smiles) && ds.smiles.length > 0) {
          return { ready: true, status: "ready", reasonKey: null, reason: "", shortReasonKey: null, shortReason: "" };
        }
        return {
          ready: false,
          status: "missing",
          reasonKey: "chain.recipe_need_train_data",
          reason: t("chain.recipe_need_train_data"),
          shortReasonKey: "chain.recipe_short_train_data",
          shortReason: t("chain.recipe_short_train_data"),
        };
      },
      prepare: (options = {}) => {
        const ds = options.dataset || state.trainDataset;
        if (!ds || !Array.isArray(ds.smiles) || !ds.smiles.length) {
          showToast(t("chain.recipe_need_train_data"), "error");
          return null;
        }
        const molecules = ds.smiles.map((smi, i) => ({
          name: ds.names?.[i] || `Mol_${i + 1}`,
          smiles: smi,
          target: ds.y?.[i],
        }));
        const targetCol = state.lastTrainDatasetInfo?.tCol || state.trainTargetProfile?.column || "target";
        const sourceLabel = state.trainCsvFileName || state.lastTrainDatasetInfo?.source || t("nav.train");
        return {
          target: "train",
          payload: {
            molecules,
            targetCol,
            sourceLabel,
            autoRun: true,
            recipeId: "train_to_predict",
            chain: [{ target: "predict", autoRun: true, payload: {} }],
            toast: t("chain.toast_recipe_train_predict"),
          },
        };
      },
    },

    egmof_encode_predict: {
      id: "egmof_encode_predict",
      labelKey: "chain.recipe_egmof_encode_predict",
      sourcePanel: "panel-egmof",
      sourceTabId: "tab-btn-egmof",
      keywords: "egmof linker mof encode predict recipe chain 配体 编码 预测 配方",
      steps: [
        { target: "encode", autoRun: true },
        {
          target: "predict",
          autoRun: true,
          mapInput: (res, _chain, prevPayload) => {
            const stem = (res?.output_npy_name || "").replace(/\.npy$/i, "");
            const modelName = prevPayload?.modelName || $("pred-model-select")?.value || "";
            return {
              ...(prevPayload || {}),
              library: stem,
              modelName,
              requireCheckpoint: !modelName,
              toast: modelName
                ? t("chain.toast_handing_off_predict", { name: modelName })
                : t("chain.toast_checkpoint", { step: chainStepLabel("predict") }),
            };
          },
        },
      ],
      checkReadiness: (options = {}) => {
        let count = 0;
        if (Array.isArray(options.molecules)) {
          count = options.molecules.length;
        } else {
          const linkers = state.egmofExtracted?.linkers || [];
          const onlyEligible = Boolean($("egmof-only-eligible")?.checked);
          const pool = onlyEligible ? linkers.filter((item) => item.inspection?.eligible) : linkers;
          count = pool.filter((item) => state.egmofLinkerSelected.has(item.index)).length;
        }
        if (count > 0) {
          return { ready: true, status: "ready", reasonKey: null, reason: "", shortReasonKey: null, shortReason: "" };
        }
        return {
          ready: false,
          status: "missing",
          reasonKey: "chain.recipe_need_egmof_linkers",
          reason: t("chain.recipe_need_egmof_linkers"),
          shortReasonKey: "chain.recipe_short_egmof_linkers",
          shortReason: t("chain.recipe_short_egmof_linkers"),
        };
      },
      prepare: (options = {}) => {
        let molecules = Array.isArray(options.molecules) ? options.molecules : null;
        if (!molecules) {
          const linkers = state.egmofExtracted?.linkers || [];
          const onlyEligible = Boolean($("egmof-only-eligible")?.checked);
          const pool = onlyEligible ? linkers.filter((item) => item.inspection?.eligible) : linkers;
          const filtered = pool.filter((item) => state.egmofLinkerSelected.has(item.index));
          molecules = filtered.map((item) => ({ name: item.linker_id, smiles: item.capped_smiles }));
        }
        if (!molecules.length) {
          showToast(t("chain.recipe_need_egmof_linkers"), "error");
          return null;
        }
        const modelName =
          options.modelName !== undefined
            ? String(options.modelName || "")
            : ($("pred-model-select")?.value || "");
        return {
          target: "encode",
          payload: {
            molecules,
            prefix: options.prefix || "egmof_linkers_zao",
            autoRun: true,
            recipeId: "egmof_encode_predict",
            chain: [
              {
                target: "predict",
                autoRun: true,
                payload: {
                  molecules,
                  modelName,
                },
              },
            ],
            toast: t("chain.toast_recipe_egmof_encode_predict", { n: molecules.length }),
          },
        };
      },
    },
  };

  const RECIPE_BUTTON_BINDINGS = [
    {
      recipeId: "encode_to_search",
      buttonId: "btn-encode-chain-search",
      hintId: "encode-chain-search-hint",
      defaultHintKey: "chain.recipe_need_encode_smiles",
    },
    {
      recipeId: "train_to_predict",
      buttonId: "btn-train-chain-predict",
      hintId: "train-chain-predict-hint",
      defaultHintKey: "chain.recipe_need_train_data",
    },
    {
      recipeId: "egmof_encode_predict",
      buttonId: "btn-send-zao-encode-predict",
      hintId: "egmof-encode-predict-hint",
      defaultHintKey: "chain.recipe_need_egmof_linkers",
    },
    {
      recipeId: "scaffold_train_holdout",
      buttonId: "btn-scaffold-train-holdout",
      hintId: "scaffold-train-holdout-hint",
      defaultHintKey: "scaffold.train_holdout_disabled",
    },
    {
      recipeId: "predict_encode_cluster",
      buttonId: "btn-pred-to-cluster",
      hintId: "predict-encode-cluster-hint",
      defaultHintKey: "chain.recipe_need_predict_selection",
    },
  ];

  function evaluateRecipeReadiness(recipeId, options = {}) {
    const recipe = WORKFLOW_RECIPES[recipeId];
    if (!recipe) {
      return {
        ready: false,
        blocked: false,
        status: "missing",
        warning: false,
        reasonKey: null,
        reason: "",
        shortReasonKey: null,
        shortReason: "",
      };
    }
    if (isChainBlockingNewStart()) {
      return {
        ready: false,
        blocked: true,
        status: "blocked",
        warning: false,
        reasonKey: "chain.already_active",
        reason: t("chain.already_active"),
        shortReasonKey: "chain.recipe_short_blocked",
        shortReason: t("chain.recipe_short_blocked"),
      };
    }
    const check = typeof recipe.checkReadiness === "function" ? recipe.checkReadiness(options) : null;
    const ready = check ? Boolean(check.ready) : true;
    return {
      ready,
      blocked: false,
      status: check?.status || (ready ? "ready" : "missing"),
      warning: Boolean(check?.warning),
      reasonKey: check?.reasonKey || null,
      reason: check?.reason || "",
      shortReasonKey: check?.shortReasonKey || null,
      shortReason: check?.shortReason || "",
    };
  }

  function syncRecipeButtons() {
    RECIPE_BUTTON_BINDINGS.forEach(({ recipeId, buttonId, hintId, defaultHintKey }) => {
      const btn = $(buttonId);
      if (!btn) return;
      const hintEl = hintId ? $(hintId) : null;
      const readiness = evaluateRecipeReadiness(recipeId);
      btn.disabled = false;
      if (!readiness.ready) {
        const reason = readiness.reason || t(defaultHintKey);
        if (hintEl) hintEl.textContent = reason;
        btn.setAttribute("aria-disabled", "true");
        if (hintEl) btn.setAttribute("aria-describedby", hintId);
        btn.title = reason;
      } else if (readiness.warning && readiness.reason) {
        if (hintEl) hintEl.textContent = readiness.reason;
        btn.removeAttribute("aria-disabled");
        if (hintEl) btn.setAttribute("aria-describedby", hintId);
        btn.title = readiness.reason;
      } else {
        if (hintEl && defaultHintKey) hintEl.textContent = t(defaultHintKey);
        btn.removeAttribute("aria-disabled");
        btn.removeAttribute("aria-describedby");
        btn.removeAttribute("title");
      }
    });
  }

  let activeRecipeReviewState = null;

  function buildEncodeReviewParams() {
    const chunk = Number($("enc-chunk")?.value) || 200;
    const jobs = Number($("enc-jobs")?.value) || 4;
    return [
      t("chain.review_param_chunk", { v: chunk }),
      t("chain.review_param_jobs", { v: jobs }),
    ];
  }

  function buildEncodeReviewFields(defaultPrefix) {
    return [
      {
        id: "prefix",
        kind: "text",
        label: t("chain.review_field_prefix"),
        value: defaultPrefix,
        domId: "enc-prefix",
        optionKey: "prefix",
      },
      {
        id: "enc-conformers",
        kind: "number",
        label: t("chain.review_field_conformers"),
        value: String(Number($("enc-conformers")?.value) || 10),
        min: 1,
        max: 50,
        step: 1,
        domId: "enc-conformers",
      },
      {
        id: "enc-batch",
        kind: "number",
        label: t("chain.review_field_batch"),
        value: String(Number($("enc-batch")?.value) || 16),
        min: 1,
        max: 256,
        step: 1,
        domId: "enc-batch",
      },
    ];
  }

  function buildTrainReviewFields() {
    return [
      {
        id: "tr-model-name",
        kind: "text",
        label: t("chain.review_field_model_name"),
        value: $("tr-model-name")?.value || "zao_model",
        domId: "tr-model-name",
      },
      {
        id: "tr-trials",
        kind: "number",
        label: t("chain.review_field_trials"),
        value: String(Number($("tr-trials")?.value) || 10),
        min: 1,
        max: 200,
        step: 1,
        domId: "tr-trials",
      },
      {
        id: "tr-cv",
        kind: "number",
        label: t("chain.review_field_cv"),
        value: String(Number($("tr-cv")?.value) || 5),
        min: 2,
        max: 20,
        step: 1,
        domId: "tr-cv",
      },
    ];
  }

  function buildTrainReviewParams(inferredTask = null) {
    const taskRaw = inferredTask || $("tr-task-type")?.value || "regression";
    const taskLabel =
      taskRaw === "classification"
        ? t("chain.review_val_classification")
        : t("chain.review_val_regression");
    const scoringRaw = $("tr-scoring")?.value || "auto";
    const scoringLabel = scoringRaw === "auto" ? t("chain.review_val_auto") : scoringRaw;
    const useZao = Boolean($("tr-use-zao")?.checked);
    const useMordred = Boolean($("tr-use-mordred")?.checked);
    const featParts = [];
    if (useZao) featParts.push("ZAO");
    if (useMordred) featParts.push("Mordred");
    const featLabel = featParts.length ? featParts.join("+") : t("chain.review_val_none");
    const searchBlocks = $("tr-search-blocks")?.checked
      ? t("chain.review_val_on")
      : t("chain.review_val_off");
    const batch = Number($("tr-batch")?.value) || 16;
    const jobs = Number($("tr-jobs")?.value) || 4;
    const lib = useZao ? ($("tr-library-select")?.value || "") : "";
    const params = [
      t("chain.review_param_task", { v: taskLabel }),
      t("chain.review_param_scoring", { v: scoringLabel }),
      t("chain.review_param_features", { v: featLabel }),
      t("chain.review_param_search_blocks", { v: searchBlocks }),
      t("chain.review_param_batch", { v: batch }),
      t("chain.review_param_jobs", { v: jobs }),
    ];
    if (lib) {
      params.push(t("chain.review_param_library", { v: lib }));
    }
    return params;
  }

  function buildRecipeReviewModel(recipeId, options = {}, readiness = null) {
    const recipe = WORKFLOW_RECIPES[recipeId];
    if (!recipe) return null;
    const title = t(recipe.labelKey);
    const stepFlow = recipe.steps.map((s) => chainStepLabel(s.target)).join(" → ");
    const summary = t("chain.review_summary_flow", {
      steps: recipe.steps.length,
      flow: stepFlow,
    });
    const warnings = [];
    const steps = [];

    if (recipeId === "predict_encode_cluster") {
      const count = Array.isArray(options.molecules)
        ? options.molecules.length
        : getVisiblePredictRows().filter((r) => state.predictSelected.has(r.index)).length;
      const defaultPrefix = options.prefix || "predict_cluster";
      steps.push({
        index: 1,
        target: "encode",
        title: t("chain.review_step_heading", { index: 1, step: chainStepLabel("encode") }),
        inputSummary: t("chain.review_input_molecules", { n: count }),
        fields: buildEncodeReviewFields(defaultPrefix),
        params: buildEncodeReviewParams(),
      });
      steps.push({
        index: 2,
        target: "cluster",
        title: t("chain.review_step_heading", { index: 2, step: chainStepLabel("cluster") }),
        inputSummary: t("chain.review_input_encoded_lib"),
        fields: [
          {
            id: "cluster-k",
            kind: "number",
            label: t("chain.review_field_cluster_k"),
            value: String(Number($("cluster-k")?.value) || 6),
            min: 2,
            max: 100,
            step: 1,
            domId: "cluster-k",
          },
          {
            id: "cluster-pick",
            kind: "number",
            label: t("chain.review_field_cluster_pick"),
            value: String(Number($("cluster-pick")?.value) || 12),
            min: 1,
            max: 500,
            step: 1,
            domId: "cluster-pick",
          },
        ],
        params: [
          t("chain.review_param_seed", { v: Number($("cluster-seed")?.value) || 0 }),
          t("chain.review_param_max", { v: Number($("cluster-max")?.value) || 4000 }),
        ],
      });
    } else if (recipeId === "scaffold_train_holdout") {
      const partitions = options.partitions || getScaffoldTrainHoldoutPartitions();
      const trainCount = partitions?.trainRows?.length || 0;
      const testCount = partitions?.testRows?.length || 0;
      const targetCol = partitions?.targetCol || "target";
      const sourceLabel = `${t("nav.scaffold")} · Train`;
      const inferredTask = partitions?.trainRows?.length
        ? inferClientTargetProfile(
            partitions.trainRows.map((r) => r.target),
            targetCol
          )?.inferred_task
        : null;
      if (readiness?.warning && readiness?.reason) {
        warnings.push({ level: "warn", text: readiness.reason });
      }
      steps.push({
        index: 1,
        target: "train",
        title: t("chain.review_step_heading", { index: 1, step: chainStepLabel("train") }),
        inputSummary: t("chain.review_input_train", {
          n: trainCount,
          target: targetCol,
          source: sourceLabel,
        }),
        fields: buildTrainReviewFields(),
        params: buildTrainReviewParams(inferredTask),
      });
      steps.push({
        index: 2,
        target: "predict",
        title: t("chain.review_step_heading", { index: 2, step: chainStepLabel("predict") }),
        inputSummary: t("chain.review_input_holdout", { n: testCount, target: targetCol }),
        fields: [],
        params: [],
      });
    } else if (recipeId === "encode_to_search") {
      const lines = typeof options.lines === "string" ? options.lines : ($("encode-smiles-input")?.value || "");
      const { smiles } = parseSmilesLines(lines);
      const defaultPrefix = options.prefix || $("enc-prefix")?.value || "zao_embeddings";
      const defaultQueryIdx =
        Number.isInteger(options.queryIndex) && options.queryIndex >= 0 ? options.queryIndex : 0;
      steps.push({
        index: 1,
        target: "encode",
        title: t("chain.review_step_heading", { index: 1, step: chainStepLabel("encode") }),
        inputSummary: t("chain.review_input_molecules", { n: smiles.length }),
        fields: buildEncodeReviewFields(defaultPrefix),
        params: buildEncodeReviewParams(),
      });
      steps.push({
        index: 2,
        target: "search",
        title: t("chain.review_step_heading", { index: 2, step: chainStepLabel("search") }),
        inputSummary: t("chain.review_input_encoded_lib"),
        fields: [
          {
            id: "queryIndex",
            kind: "number",
            label: t("chain.review_field_query_index"),
            value: String(defaultQueryIdx),
            min: 0,
            max: Math.max(0, smiles.length - 1),
            step: 1,
            optionKey: "queryIndex",
          },
          {
            id: "search-topk",
            kind: "number",
            label: t("chain.review_field_topk"),
            value: String(Number($("search-topk")?.value) || 12),
            min: 1,
            max: 200,
            step: 1,
            domId: "search-topk",
          },
          {
            id: "search-min-score",
            kind: "number",
            label: t("chain.review_field_min_score"),
            value: String($("search-min-score")?.value ?? "-1"),
            min: -1,
            max: 1,
            step: 0.05,
            domId: "search-min-score",
          },
          {
            id: "search-exclude-self",
            kind: "checkbox",
            label: t("chain.review_field_exclude_self"),
            checked: Boolean($("search-exclude-self")?.checked),
            domId: "search-exclude-self",
          },
        ],
        params: [],
      });
    } else if (recipeId === "train_to_predict") {
      const ds = options.dataset || state.trainDataset;
      const count = Array.isArray(ds?.smiles) ? ds.smiles.length : 0;
      const targetCol = state.lastTrainDatasetInfo?.tCol || state.trainTargetProfile?.column || "target";
      const sourceLabel = state.trainCsvFileName || state.lastTrainDatasetInfo?.source || t("nav.train");
      const existingPredRaw = ($("pred-smiles-input")?.value || "").trim();
      const existingPredCount = existingPredRaw ? parseSmilesLines(existingPredRaw).smiles.length : 0;
      const predFields = [];
      if (existingPredCount > 0) {
        warnings.push({
          level: "warn",
          text: t("chain.review_warn_stale_pred_smiles", { n: existingPredCount }),
        });
        predFields.push({
          id: "clearPredSmiles",
          kind: "checkbox",
          label: t("chain.review_clear_pred_smiles", { n: existingPredCount }),
          checked: false,
          action: "clearPredSmiles",
        });
      } else {
        warnings.push({
          level: "info",
          text: t("chain.review_note_empty_pred_smiles"),
        });
      }
      steps.push({
        index: 1,
        target: "train",
        title: t("chain.review_step_heading", { index: 1, step: chainStepLabel("train") }),
        inputSummary: t("chain.review_input_train", {
          n: count,
          target: targetCol,
          source: sourceLabel,
        }),
        fields: buildTrainReviewFields(),
        params: buildTrainReviewParams(),
      });
      steps.push({
        index: 2,
        target: "predict",
        title: t("chain.review_step_heading", { index: 2, step: chainStepLabel("predict") }),
        inputSummary: t("chain.review_input_new_model"),
        fields: predFields,
        params: [],
      });
    } else if (recipeId === "egmof_encode_predict") {
      let count = 0;
      if (Array.isArray(options.molecules)) {
        count = options.molecules.length;
      } else {
        const linkers = state.egmofExtracted?.linkers || [];
        const onlyEligible = Boolean($("egmof-only-eligible")?.checked);
        const pool = onlyEligible ? linkers.filter((item) => item.inspection?.eligible) : linkers;
        count = pool.filter((item) => state.egmofLinkerSelected.has(item.index)).length;
      }
      const defaultPrefix = options.prefix || "egmof_linkers_zao";
      const predSel = $("pred-model-select");
      const currentModel =
        options.modelName !== undefined ? String(options.modelName || "") : (predSel?.value || "");
      const modelOptions = [{ value: "", label: t("chain.review_model_choose") }];
      if (predSel) {
        Array.from(predSel.options).forEach((opt) => {
          if (opt.value) {
            modelOptions.push({ value: opt.value, label: opt.textContent || opt.value });
          }
        });
      }
      if (currentModel && !modelOptions.some((o) => o.value === currentModel)) {
        modelOptions.push({ value: currentModel, label: currentModel });
      }
      if (currentModel) {
        warnings.push({
          level: "warn",
          text: t("chain.review_warn_preselected_model", { model: currentModel }),
        });
      } else {
        warnings.push({
          level: "info",
          text: t("chain.review_warn_no_pred_model"),
        });
      }
      steps.push({
        index: 1,
        target: "encode",
        title: t("chain.review_step_heading", { index: 1, step: chainStepLabel("encode") }),
        inputSummary: t("chain.review_input_linkers", { n: count }),
        fields: buildEncodeReviewFields(defaultPrefix),
        params: buildEncodeReviewParams(),
      });
      steps.push({
        index: 2,
        target: "predict",
        title: t("chain.review_step_heading", { index: 2, step: chainStepLabel("predict") }),
        inputSummary: t("chain.review_input_encoded_linkers", { n: count }),
        fields: [
          {
            id: "modelName",
            kind: "select",
            label: t("chain.review_field_target_model"),
            value: currentModel,
            options: modelOptions,
            wide: true,
            domId: "pred-model-select",
            optionKey: "modelName",
          },
        ],
        params: [],
      });
    }

    return { recipeId, title, summary, warnings, steps };
  }

  function renderRecipeReviewDialog(model) {
    const titleEl = $("recipe-review-title");
    const summaryEl = $("recipe-review-summary");
    const warningsEl = $("recipe-review-warnings");
    const stepsEl = $("recipe-review-steps");
    if (!model || !stepsEl) return;

    if (titleEl) titleEl.textContent = model.title;
    if (summaryEl) summaryEl.textContent = model.summary;

    if (warningsEl) {
      warningsEl.innerHTML = "";
      if (model.warnings.length) {
        model.warnings.forEach((w) => {
          const item = document.createElement("div");
          item.className = `recipe-review-warning${w.level === "info" ? " is-info" : ""}`;
          item.textContent = w.text;
          warningsEl.appendChild(item);
        });
        warningsEl.classList.remove("hidden");
      } else {
        warningsEl.classList.add("hidden");
      }
    }

    stepsEl.innerHTML = "";
    model.steps.forEach((step) => {
      const card = document.createElement("section");
      card.className = "recipe-review-step";
      card.dataset.reviewStepTarget = step.target;

      const head = document.createElement("div");
      head.className = "recipe-review-step-head";
      const h3 = document.createElement("h3");
      h3.className = "recipe-review-step-title";
      h3.textContent = step.title;
      const inputSpan = document.createElement("span");
      inputSpan.className = "recipe-review-step-input";
      inputSpan.textContent = step.inputSummary;
      head.appendChild(h3);
      head.appendChild(inputSpan);
      card.appendChild(head);

      if (step.fields && step.fields.length) {
        const fieldsWrap = document.createElement("div");
        fieldsWrap.className = "recipe-review-fields";
        step.fields.forEach((field) => {
          const inputId = `recipe-review-field-${field.id}`;
          if (field.kind === "checkbox") {
            const label = document.createElement("label");
            label.className = "recipe-review-check-field";
            label.htmlFor = inputId;
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.id = inputId;
            cb.checked = Boolean(field.checked);
            cb.dataset.reviewFieldId = field.id;
            const span = document.createElement("span");
            span.textContent = field.label;
            label.appendChild(cb);
            label.appendChild(span);
            fieldsWrap.appendChild(label);
            return;
          }
          const wrap = document.createElement("div");
          wrap.className = `recipe-review-field${field.wide ? " is-wide" : ""}`;
          const label = document.createElement("label");
          label.htmlFor = inputId;
          label.textContent = field.label;
          wrap.appendChild(label);

          if (field.kind === "select") {
            const sel = document.createElement("select");
            sel.id = inputId;
            sel.className = "input-select";
            sel.dataset.reviewFieldId = field.id;
            (field.options || []).forEach((opt) => {
              const o = document.createElement("option");
              o.value = opt.value;
              o.textContent = opt.label;
              sel.appendChild(o);
            });
            sel.value = field.value ?? "";
            wrap.appendChild(sel);
          } else {
            const inp = document.createElement("input");
            inp.type = field.kind === "number" ? "number" : "text";
            inp.id = inputId;
            inp.className = "input-text";
            inp.dataset.reviewFieldId = field.id;
            inp.value = field.value ?? "";
            if (field.min !== undefined) inp.min = String(field.min);
            if (field.max !== undefined) inp.max = String(field.max);
            if (field.step !== undefined) inp.step = String(field.step);
            inp.autocomplete = "off";
            wrap.appendChild(inp);
          }
          fieldsWrap.appendChild(wrap);
        });
        card.appendChild(fieldsWrap);
      }

      if (step.params && step.params.length) {
        const paramsWrap = document.createElement("div");
        paramsWrap.className = "recipe-review-params";
        step.params.forEach((pText) => {
          const chip = document.createElement("span");
          chip.className = "recipe-review-param-chip";
          chip.textContent = pText;
          paramsWrap.appendChild(chip);
        });
        card.appendChild(paramsWrap);
      }

      stepsEl.appendChild(card);
    });
  }

  function applyRecipeReviewOverrides(model) {
    const overrides = { confirmMissingClasses: true };
    if (!model) return overrides;
    let shouldSaveState = false;

    model.steps.forEach((step) => {
      (step.fields || []).forEach((field) => {
        const el = $(`recipe-review-field-${field.id}`);
        if (!el) return;
        if (field.action === "clearPredSmiles") {
          if (el.checked) {
            const predInput = $("pred-smiles-input");
            if (predInput) {
              predInput.value = "";
              predictImporter.reset();
              renderPredictHoldoutBadge();
              savePredictHoldoutSnapshot();
              shouldSaveState = true;
            }
          }
          return;
        }
        if (field.kind === "checkbox") {
          const checked = Boolean(el.checked);
          if (field.domId && $(field.domId)) {
            $(field.domId).checked = checked;
            shouldSaveState = true;
          }
          return;
        }
        const rawVal = el.value;
        if (field.optionKey === "prefix") {
          const trimmed = rawVal.trim();
          if (trimmed) {
            overrides.prefix = trimmed;
            if (field.domId && $(field.domId)) {
              $(field.domId).value = trimmed;
              shouldSaveState = true;
            }
          }
          return;
        }
        if (field.optionKey === "queryIndex") {
          const parsed = Number.parseInt(rawVal, 10);
          overrides.queryIndex = Number.isInteger(parsed) && parsed >= 0 ? parsed : 0;
          return;
        }
        if (field.optionKey === "modelName") {
          overrides.modelName = rawVal || "";
          if (field.domId && $(field.domId)) {
            const domSel = $(field.domId);
            if (!rawVal || Array.from(domSel.options).some((o) => o.value === rawVal)) {
              domSel.value = rawVal || "";
              shouldSaveState = true;
            }
          }
          return;
        }
        if (field.domId && $(field.domId)) {
          const targetEl = $(field.domId);
          const prevVal = targetEl.value;
          const nextVal = field.kind === "number" ? rawVal.trim() : rawVal.trim();
          if (nextVal !== "" && nextVal !== prevVal) {
            targetEl.value = nextVal;
            if (field.domId === "tr-cv") {
              state.dirtyFields.train.add("tr-cv");
            }
            shouldSaveState = true;
          }
        }
      });
    });

    if (shouldSaveState) {
      saveWorkbenchState();
    }
    return overrides;
  }

  function openRecipeReviewDialog(recipeId, options = {}, readiness = null) {
    const dialog = $("recipe-review-dialog");
    const form = $("recipe-review-form");
    const closeBtn = $("recipe-review-close");
    const cancelBtn = $("recipe-review-cancel");
    const confirmBtn = $("recipe-review-confirm");
    const pauseToggle = $("recipe-review-pause-toggle");
    if (!dialog) {
      return Promise.resolve({
        overrides: { confirmMissingClasses: true },
        pauseBetweenSteps: Boolean($("chain-pause-toggle")?.checked),
      });
    }

    if (activeRecipeReviewState?.finish) {
      activeRecipeReviewState.finish(null);
    }

    const triggerEl = options.triggerEl || (document.activeElement instanceof HTMLElement ? document.activeElement : null);
    const containerEl = triggerEl?.closest?.(".card, .tab-panel") || document.querySelector(".tab-panel.active");
    const focusIntent = ZaoFocus.captureFocusIntent(triggerEl, containerEl);

    const model = buildRecipeReviewModel(recipeId, options, readiness);
    if (!model) return Promise.resolve(null);
    renderRecipeReviewDialog(model);

    if (pauseToggle) {
      const initialPause =
        typeof options.pauseBetweenSteps === "boolean"
          ? options.pauseBetweenSteps
          : Boolean($("chain-pause-toggle")?.checked);
      pauseToggle.checked = initialPause;
    }

    return new Promise((resolve) => {
      let settled = false;

      const finish = (confirmed) => {
        if (settled) return;
        settled = true;
        const currentModel = activeRecipeReviewState?.model || model;
        if (activeRecipeReviewState?.finish === finish) {
          activeRecipeReviewState = null;
        }
        form?.removeEventListener("submit", onSubmit);
        cancelBtn?.removeEventListener("click", onCancel);
        closeBtn?.removeEventListener("click", onCancel);
        dialog.removeEventListener("cancel", onDialogCancel);
        dialog.removeEventListener("click", onBackdropClick);

        let result = null;
        if (confirmed) {
          const pauseBetweenSteps = Boolean(pauseToggle?.checked);
          const bannerToggle = $("chain-pause-toggle");
          if (bannerToggle) {
            bannerToggle.checked = pauseBetweenSteps;
          }
          const overrides = applyRecipeReviewOverrides(currentModel);
          saveWorkbenchState();
          result = { overrides, pauseBetweenSteps };
        }

        if (dialog.open) {
          dialog.close(confirmed ? "confirm" : "cancel");
        }

        if (!confirmed) {
          if (focusIntent) {
            ZaoFocus.restoreFocusFromIntent(focusIntent, {
              preferredEl: triggerEl,
              container: containerEl,
              fallbackEl: triggerEl || document.querySelector(".tab-panel.active") || $("main-content"),
              force: true,
            });
          } else if (triggerEl) {
            ZaoFocus.focusProgrammatic(triggerEl);
          }
        }
        resolve(result);
      };

      const onSubmit = (e) => {
        e.preventDefault();
        finish(true);
      };
      const onCancel = () => finish(false);
      const onDialogCancel = (e) => {
        e.preventDefault();
        finish(false);
      };
      const onBackdropClick = (e) => {
        if (e.target === dialog) {
          finish(false);
        }
      };

      activeRecipeReviewState = {
        recipeId,
        options,
        readiness,
        model,
        finish,
      };

      form?.addEventListener("submit", onSubmit);
      cancelBtn?.addEventListener("click", onCancel);
      closeBtn?.addEventListener("click", onCancel);
      dialog.addEventListener("cancel", onDialogCancel);
      dialog.addEventListener("click", onBackdropClick);

      if (typeof dialog.showModal === "function") {
        dialog.showModal();
      } else {
        dialog.setAttribute("open", "");
      }
      if (confirmBtn) {
        ZaoFocus.focusProgrammatic(confirmBtn);
      }
    });
  }

  function rerenderOpenRecipeReviewDialog() {
    const dialog = $("recipe-review-dialog");
    if (!dialog?.open || !activeRecipeReviewState) return;
    const { recipeId, options, readiness } = activeRecipeReviewState;
    const nextModel = buildRecipeReviewModel(recipeId, options, readiness);
    if (!nextModel) return;
    activeRecipeReviewState.model = nextModel;
    renderRecipeReviewDialog(nextModel);
  }

  async function runWorkflowRecipe(recipeId, options = {}) {
    const recipe = WORKFLOW_RECIPES[recipeId];
    if (!recipe) return false;
    const readiness = evaluateRecipeReadiness(recipeId, options);
    if (!readiness.ready) {
      showToast(readiness.reason || t("chain.already_active"), "error");
      return false;
    }

    let effectiveOptions = options;
    let pauseBetweenSteps =
      typeof options.pauseBetweenSteps === "boolean" ? options.pauseBetweenSteps : null;

    if (options.skipReview !== true) {
      const reviewResult = await openRecipeReviewDialog(recipeId, options, readiness);
      if (!reviewResult) return false;
      effectiveOptions = { ...options, ...reviewResult.overrides };
      pauseBetweenSteps = reviewResult.pauseBetweenSteps;
    }

    const spec = recipe.prepare(effectiveOptions);
    if (!spec || !spec.target) return false;
    const payload = { ...spec.payload };
    if (typeof pauseBetweenSteps === "boolean") {
      payload.pauseBetweenSteps = pauseBetweenSteps;
    }
    return handoffToPanel(spec.target, payload);
  }

  async function runChainedTrainPreflightAndSubmit(smiles, y, names, { fromChain = false, chainId = null } = {}) {
    const pfOutcome = await runTrainPreflight(smiles, y, names);
    if (chainId && !isChainActive(chainId)) return false;
    if (!pfOutcome || !pfOutcome.ok) {
      const reason = pfOutcome?.error || state.trainPreflightError || t("chain.paused_interrupted");
      if (chainId && isChainActive(chainId)) {
        pauseWorkflowChain(
          reason,
          pfOutcome?.stale ? { i18nKey: "chain.paused_interrupted" } : {}
        );
      }
      return false;
    }
    const pf = pfOutcome.result || state.trainPreflight;
    if (pf && Number(pf.evaluated_rows || 0) > 0 && Number(pf.eligible_count || 0) === 0) {
      const msg = t("chain.preflight_all_ineligible");
      if (chainId && isChainActive(chainId)) {
        pauseWorkflowChain(msg, { i18nKey: "chain.preflight_all_ineligible" });
      }
      showToast(msg, "error");
      return false;
    }
    if (pf && pf.cv_feasible === false) {
      const scaf = pf.generic_scaffolds ?? 0;
      const msg = t("rec.preflight_cv_low", { scaf });
      if (chainId && isChainActive(chainId)) {
        pauseWorkflowChain(msg, { i18nKey: "rec.preflight_cv_low", i18nVars: { scaf } });
      }
      showToast(msg, "error");
      return false;
    }
    if (pf && pf.cv_feasible !== false && Number(pf.recommended_cv) >= 2 && !state.dirtyFields.train.has("tr-cv")) {
      const cvEl = $("tr-cv");
      if (cvEl) {
        cvEl.value = String(pf.recommended_cv);
        saveWorkbenchState();
      }
    }
    const jobId = await submitTrainJob({ fromChain, chainId, autoRun: true });
    if (!jobId) {
      if (chainId && isChainActive(chainId) && state.workflowChain.status !== "paused") {
        pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("train") }), {
          i18nKey: "chain.step_failed",
          i18nVars: { stepKey: "chain.step_train" },
        });
      }
      return false;
    }
    return true;
  }

  async function executeCurrentChainStep({ expectedStatus = "paused" } = {}) {
    const chain = state.workflowChain;
    if (!chain || chain.status !== expectedStatus) return false;
    const step = chain.steps?.[chain.currentIndex];
    if (!step || !step.target) {
      clearWorkflowChain();
      return false;
    }
    const chainId = chain.chainId;
    if (isSlotBusy(step.target)) {
      const msg = t("chain.slot_busy_paused", { slot: chainStepLabel(step.target) });
      pauseWorkflowChain(msg, {
        i18nKey: "chain.slot_busy_paused",
        i18nVars: { slotKey: `chain.step_${step.target}` },
      });
      showToast(msg, "error");
      return false;
    }
    chain.status = "running";
    chain.pauseReason = null;
    chain.pauseReasonI18n = null;
    chain.waitingForSlot = step.target;
    chain.activeJobId = null;
    chain.pendingSubmission = false;
    saveWorkflowChainSnapshot();
    renderWorkflowChainBanner();

    const stepPayload = step.payload || {};
    const panelReady = step.handoffApplied !== false;

    if (step.target === "cluster") {
      if (panelReady && $("cluster-library")?.value) {
        activateTab("tab-btn-cluster", { focusTarget: "panel" });
        const jobId = await submitClusterJob({ fromChain: true, chainId });
        if (!jobId && isChainActive(chainId) && state.workflowChain.status !== "paused") {
          pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("cluster") }), {
            i18nKey: "chain.step_failed",
            i18nVars: { stepKey: "chain.step_cluster" },
          });
        }
        return Boolean(jobId);
      }
      const kInput = $("cluster-k");
      if (kInput && stepPayload.validCount >= 2 && Number(kInput.value) > stepPayload.validCount) {
        kInput.value = String(stepPayload.validCount);
      }
      const ok = await handoffToPanel("cluster", {
        ...stepPayload,
        autoRun: true,
        fromChain: true,
        chainId,
      });
      if (!ok && isChainActive(chainId) && state.workflowChain.status !== "paused") {
        pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("cluster") }), {
          i18nKey: "chain.step_failed",
          i18nVars: { stepKey: "chain.step_cluster" },
        });
      }
      return ok;
    }

    if (step.target === "predict") {
      if (panelReady && $("pred-smiles-input")?.value.trim() && $("pred-model-select")?.value) {
        activateTab("tab-btn-train", { focusTarget: "panel" });
        const predCard = $("card-predict");
        if (predCard && typeof predCard.scrollIntoView === "function") {
          predCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
        const jobId = await submitPredictJob({ fromChain: true, chainId });
        if (!jobId && isChainActive(chainId) && state.workflowChain.status !== "paused") {
          pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("predict") }), {
            i18nKey: "chain.step_failed",
            i18nVars: { stepKey: "chain.step_predict" },
          });
        }
        return Boolean(jobId);
      }
      const ok = await handoffToPanel("predict", {
        ...stepPayload,
        autoRun: true,
        fromChain: true,
        chainId,
      });
      if (!ok && isChainActive(chainId) && state.workflowChain.status !== "paused") {
        pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("predict") }), {
          i18nKey: "chain.step_failed",
          i18nVars: { stepKey: "chain.step_predict" },
        });
      }
      return ok;
    }

    if (step.target === "search") {
      if (panelReady && $("search-library")?.value) {
        activateTab("tab-btn-search", { focusTarget: "panel" });
        const jobId = await submitSearchJob({ fromChain: true, chainId });
        if (!jobId && isChainActive(chainId) && state.workflowChain.status !== "paused") {
          pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("search") }), {
            i18nKey: "chain.step_failed",
            i18nVars: { stepKey: "chain.step_search" },
          });
        }
        return Boolean(jobId);
      }
      const ok = await handoffToPanel("search", {
        ...stepPayload,
        autoRun: true,
        fromChain: true,
        chainId,
      });
      if (!ok && isChainActive(chainId) && state.workflowChain.status !== "paused") {
        pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("search") }), {
          i18nKey: "chain.step_failed",
          i18nVars: { stepKey: "chain.step_search" },
        });
      }
      return ok;
    }

    if (step.target === "train") {
      if (state.trainDataset && Array.isArray(state.trainDataset.smiles) && state.trainDataset.smiles.length) {
        activateTab("tab-btn-train", { focusTarget: "panel" });
        return runChainedTrainPreflightAndSubmit(
          state.trainDataset.smiles,
          state.trainDataset.y,
          state.trainDataset.names,
          { fromChain: true, chainId }
        );
      }
      if (Array.isArray(stepPayload.molecules) && stepPayload.molecules.length) {
        return handoffToPanel("train", {
          ...stepPayload,
          autoRun: true,
          fromChain: true,
          chainId,
        });
      }
      activateTab("tab-btn-train", { focusTarget: "panel" });
      const fileInput = $("train-file-input");
      if (fileInput) {
        setFieldError(fileInput, t("train.toast_need_data"), {
          i18nKey: "train.toast_need_data",
          anchor: fileInput.closest(".toolbar-row"),
          visualTarget: document.querySelector('label[for="train-file-input"]'),
          statusTarget: $("train-dataset-status"),
        });
      }
      pauseWorkflowChain(t("train.toast_need_data"), { i18nKey: "train.toast_need_data" });
      return false;
    }

    if (step.target === "encode") {
      if ($("encode-smiles-input")?.value.trim()) {
        activateTab("tab-btn-encode", { focusTarget: "panel" });
        const jobId = await submitEncodeJob({ fromChain: true, chainId });
        if (!jobId && isChainActive(chainId) && state.workflowChain.status !== "paused") {
          pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("encode") }), {
            i18nKey: "chain.step_failed",
            i18nVars: { stepKey: "chain.step_encode" },
          });
        }
        return Boolean(jobId);
      }
      if (stepPayload.lines || (Array.isArray(stepPayload.molecules) && stepPayload.molecules.length)) {
        return handoffToPanel("encode", {
          ...stepPayload,
          autoRun: true,
          fromChain: true,
          chainId,
        });
      }
      activateTab("tab-btn-encode", { focusTarget: "panel" });
      const encodeInput = $("encode-smiles-input");
      if (encodeInput) {
        setFieldError(encodeInput, t("encode.toast_no_smiles"), {
          i18nKey: "encode.toast_no_smiles",
        });
      }
      pauseWorkflowChain(t("encode.toast_no_smiles"), { i18nKey: "encode.toast_no_smiles" });
      return false;
    }
    return false;
  }

  async function retryWorkflowChainStep() {
    return executeCurrentChainStep({ expectedStatus: "paused" });
  }

  async function continueWorkflowChainStep() {
    return executeCurrentChainStep({ expectedStatus: "checkpoint" });
  }

  async function advanceWorkflowChain(completedTarget, res, jobId, artifactName) {
    const chain = state.workflowChain;
    if (!chain) return;
    const chainId = chain.chainId;
    recordChainStepResult(chain, {
      target: completedTarget,
      jobId,
      status: "done",
      artifactName,
    });
    const nextIndex = chain.currentIndex + 1;
    const nextStep = chain.steps[nextIndex];
    if (!nextStep) {
      completeWorkflowChain();
      return;
    }

    const recipe = chain.recipeId ? WORKFLOW_RECIPES[chain.recipeId] : null;
    const recipeStep = recipe?.steps?.[nextIndex];
    let mappedPayload = { ...(nextStep.payload || {}) };
    if (recipeStep && typeof recipeStep.mapInput === "function") {
      mappedPayload = recipeStep.mapInput(res, chain, mappedPayload);
    } else if (completedTarget === "encode" && nextStep.target === "cluster") {
      const stem = (res?.output_npy_name || "").replace(/\.npy$/i, "");
      mappedPayload = {
        ...mappedPayload,
        library: stem,
        validCount: res?.valid_count || 0,
        toast: t("chain.toast_handing_off", { stem }),
      };
    } else if (completedTarget === "encode" && nextStep.target === "search") {
      const stem = (res?.output_npy_name || "").replace(/\.npy$/i, "");
      mappedPayload = {
        ...mappedPayload,
        library: stem,
        queryIndex: mappedPayload.queryIndex ?? 0,
        toast: t("chain.toast_handing_off_search", { stem }),
      };
    } else if (completedTarget === "train" && nextStep.target === "predict") {
      const modelName = res?.model_name || "";
      const trainLibrary = typeof chain.trainLibrary === "string" ? chain.trainLibrary : "";
      mappedPayload = {
        ...mappedPayload,
        modelName,
        library: trainLibrary,
        toast: t("chain.toast_handing_off_predict", { name: modelName }),
      };
    }

    const requireCheckpoint = Boolean(mappedPayload.requireCheckpoint);
    const toastMsg = mappedPayload.toast;
    const persistedPayload = { ...mappedPayload };
    delete persistedPayload.requireCheckpoint;
    delete persistedPayload.toast;
    nextStep.payload = persistedPayload;
    nextStep.handoffApplied = false;

    chain.currentIndex = nextIndex;
    chain.waitingForSlot = nextStep.target;
    chain.activeJobId = null;
    chain.pendingSubmission = false;
    saveWorkflowChainSnapshot();

    const shouldCheckpoint = Boolean(
      chain.pauseBetweenSteps ||
        $("chain-pause-toggle")?.checked ||
        nextStep.autoRun === false ||
        requireCheckpoint
    );

    if (shouldCheckpoint) {
      if (nextStep.target === "cluster") {
        const kInput = $("cluster-k");
        if (kInput && persistedPayload.validCount >= 2 && Number(kInput.value) > persistedPayload.validCount) {
          kInput.value = String(persistedPayload.validCount);
        }
      }
      const ok = await handoffToPanel(nextStep.target, {
        ...persistedPayload,
        autoRun: false,
        fromChain: true,
        chainId,
        silent: true,
      });
      if (!isChainActive(chainId)) return;
      if (!ok && state.workflowChain.status !== "paused") {
        pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel(nextStep.target) }), {
          i18nKey: "chain.step_failed",
          i18nVars: { stepKey: `chain.step_${nextStep.target}` },
        });
        return;
      }
      if (ok) {
        checkpointWorkflowChain();
        showToast(t("chain.toast_checkpoint", { step: chainStepLabel(nextStep.target) }), "info");
      }
      return;
    }

    if (isSlotBusy(nextStep.target)) {
      const msg = t("chain.slot_busy_paused", { slot: chainStepLabel(nextStep.target) });
      pauseWorkflowChain(msg, {
        i18nKey: "chain.slot_busy_paused",
        i18nVars: { slotKey: `chain.step_${nextStep.target}` },
      });
      showToast(msg, "error");
      return;
    }

    renderWorkflowChainBanner();
    if (nextStep.target === "cluster") {
      const kInput = $("cluster-k");
      if (kInput && persistedPayload.validCount >= 2 && Number(kInput.value) > persistedPayload.validCount) {
        kInput.value = String(persistedPayload.validCount);
      }
    }
    const ok = await handoffToPanel(nextStep.target, {
      ...persistedPayload,
      autoRun: true,
      fromChain: true,
      chainId,
      toast: toastMsg,
    });
    if (!ok && isChainActive(chainId) && state.workflowChain.status !== "paused") {
      pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel(nextStep.target) }), {
        i18nKey: "chain.step_failed",
        i18nVars: { stepKey: `chain.step_${nextStep.target}` },
      });
    }
  }

  async function handleEncodeChainDone(res, jobId) {
    if (!isChainBoundToJob("encode", jobId)) return;
    const stem = (res?.output_npy_name || "").replace(/\.npy$/i, "");
    if (!stem || !res?.valid_count || res.valid_count <= 0) {
      const msg = t("chain.paused_zero_valid");
      pauseWorkflowChain(msg, { i18nKey: "chain.paused_zero_valid" });
      showToast(msg, "error");
      return;
    }
    await advanceWorkflowChain("encode", res, jobId, stem);
  }

  async function handleTrainChainDone(res, jobId) {
    if (!isChainBoundToJob("train", jobId)) return;
    const chainId = state.workflowChain.chainId;
    const modelName = res?.model_name;
    if (!modelName) {
      const msg = t("chain.paused_no_model");
      pauseWorkflowChain(msg, { i18nKey: "chain.paused_no_model" });
      showToast(msg, "error");
      return;
    }
    const hasNext = Boolean(state.workflowChain.steps[state.workflowChain.currentIndex + 1]);
    if (!hasNext) {
      await refreshSystem(false, { preferredModelName: modelName });
      if (isChainActive(chainId)) {
        completeWorkflowChain({ target: "train", jobId, artifactName: modelName });
      }
      showToast(t("train.toast_saved", { name: modelName }));
      return;
    }
    state.workflowChain.activeJobId = null;
    state.workflowChain.pendingSubmission = true;
    saveWorkflowChainSnapshot();
    await refreshSystem(false, { preferredModelName: modelName });
    if (!isChainActive(chainId)) return;
    await advanceWorkflowChain("train", res, jobId, modelName);
  }

  $("btn-cancel-chain")?.addEventListener("click", () => cancelWorkflowChain());
  $("btn-chain-remediate")?.addEventListener("click", () => {
    const btn = $("btn-chain-remediate");
    if (btn && btn._recoveryAction && btn._recoveryPanel) {
      void executeRecoveryAction(btn._recoveryPanel, btn._recoveryAction, { fromChain: true });
    }
  });
  $("btn-retry-chain")?.addEventListener("click", () => retryWorkflowChainStep());
  $("btn-continue-chain")?.addEventListener("click", () => continueWorkflowChainStep());
  $("btn-dismiss-chain")?.addEventListener("click", () => dismissWorkflowChain());
  $("chain-pause-toggle")?.addEventListener("change", (e) => {
    const checked = Boolean(e.target.checked);
    if (state.workflowChain) {
      state.workflowChain.pauseBetweenSteps = checked;
      saveWorkflowChainSnapshot();
      renderWorkflowChainBanner();
    }
    saveWorkbenchState();
  });
  $("workflow-chain-steps")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".workflow-chain-step-link");
    if (!btn) return;
    const tabId = btn.dataset.chainTab;
    const target = btn.dataset.chainTarget;
    if (tabId) {
      activateTab(tabId, { focusTarget: "panel" });
    }
    if (target === "predict") {
      const predCard = $("card-predict");
      if (predCard && typeof predCard.scrollIntoView === "function") {
        predCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  });
  $("btn-encode-chain-search")?.addEventListener("click", () => runWorkflowRecipe("encode_to_search"));
  $("btn-train-chain-predict")?.addEventListener("click", () => runWorkflowRecipe("train_to_predict"));
  $("btn-send-zao-encode-predict")?.addEventListener("click", () => runWorkflowRecipe("egmof_encode_predict"));

  async function handoffToPanel(target, payload = {}) {
    const molecules = (payload.molecules || []).filter((m) => m && m.smiles);
    const lines = typeof payload.lines === "string" ? payload.lines : formatMoleculeLines(molecules);
    const count = payload.count ?? molecules.length;

    if (target === "encode") {
      if (!lines.trim()) {
        showToast(t("handoff.toast_empty"), "error");
        return false;
      }
      const startingChain = Array.isArray(payload.chain) && payload.chain.length > 0;
      if (startingChain && isChainBlockingNewStart()) {
        showToast(t("chain.already_active"), "error");
        return false;
      }
      if ((startingChain || payload.autoRun || payload.fromChain) && isSlotBusy("encode")) {
        showToast(t("chain.slot_busy", { slot: chainStepLabel("encode") }), "error");
        return false;
      }
      dirtyTabs.preflight.delete("panel-encode");
      clearCleanUndo("encode");
      $("encode-smiles-input").value = lines;
      encodeImporter.reset();
      if (payload.prefix) $("enc-prefix").value = payload.prefix;
      activateTab("tab-btn-encode", { focusTarget: "panel" });
      runInspect();
      let chainId = payload.chainId || null;
      if (startingChain) {
        chainId = startWorkflowChain(
          [
            { target: "encode", autoRun: Boolean(payload.autoRun), handoffApplied: true, payload: { lines, prefix: payload.prefix || "" } },
            ...payload.chain,
          ],
          {
            recipeId: payload.recipeId || null,
            pauseBetweenSteps: typeof payload.pauseBetweenSteps === "boolean" ? payload.pauseBetweenSteps : null,
          }
        );
      } else if (payload.fromChain && chainId) {
        markCurrentChainStepHandoffApplied(chainId, "encode");
      }
      if (!payload.silent) {
        showToast(payload.toast || t("handoff.toast_encode", { n: count }));
      }
      if (payload.autoRun) {
        const jobId = await submitEncodeJob({ fromChain: Boolean(startingChain || payload.fromChain), chainId });
        if (!jobId) {
          if (chainId && isChainActive(chainId) && state.workflowChain.status !== "paused") {
            pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("encode") }), {
              i18nKey: "chain.step_failed",
              i18nVars: { stepKey: "chain.step_encode" },
            });
          }
          return false;
        }
      }
      return true;
    }

    if (target === "predict") {
      const startingChain = Array.isArray(payload.chain) && payload.chain.length > 0;
      if (startingChain && isChainBlockingNewStart()) {
        showToast(t("chain.already_active"), "error");
        return false;
      }
      if ((startingChain || payload.autoRun || payload.fromChain) && isSlotBusy("predict")) {
        const key = payload.fromChain ? "chain.slot_busy_paused" : "chain.slot_busy";
        const msg = t(key, { slot: chainStepLabel("predict") });
        if (payload.fromChain && isChainActive(payload.chainId)) {
          pauseWorkflowChain(msg, { i18nKey: "chain.slot_busy_paused", i18nVars: { slotKey: "chain.step_predict" } });
        }
        showToast(msg, "error");
        return false;
      }
      if (lines.trim()) {
        clearCleanUndo("predict");
        $("pred-smiles-input").value = lines;
        predictImporter.reset();
        if (payload.targetCol && Array.isArray(payload.targets) && payload.targets.length === molecules.length) {
          predictImporter.restoreTargets(payload.targetCol, payload.targets);
        }
        renderPredictHoldoutBadge();
        savePredictHoldoutSnapshot();
        saveWorkbenchState();
        schedulePredictPreflight(100);
      } else if (!payload.modelName) {
        showToast(t("handoff.toast_empty"), "error");
        return false;
      }
      const handoffSeq = ++predictHandoffSeq;
      const hasExplicitLibrary = payload.library !== undefined;
      activateTab("tab-btn-train", {
        focusTarget: payload.focusInput ? "none" : "panel",
        skipLazyLoad: hasExplicitLibrary,
      });
      if (hasExplicitLibrary && $("pred-library-select")) {
        const libSel = $("pred-library-select");
        const desiredLib = payload.library || "";
        await ensureLibrariesLoaded({ loadMolecules: false });
        if (desiredLib && !Array.from(libSel.options).some((o) => o.value === desiredLib)) {
          await loadLibraries(undefined, { loadMolecules: false });
        }
        if (handoffSeq !== predictHandoffSeq || (payload.fromChain && !isChainActive(payload.chainId))) return false;
        state.savedPredictLibrary = null;
        if (desiredLib && Array.from(libSel.options).some((o) => o.value === desiredLib)) {
          libSel.value = desiredLib;
        } else {
          libSel.value = "";
          if (!desiredLib) {
            const { smiles: curSmiles } = parseSmilesLines($("pred-smiles-input")?.value || "");
            state.manualLibraryLock.predict = computeSmilesInputSig(curSmiles);
          }
        }
        state.predictLibrarySuggestion = null;
        cancelPredictAutoMatch();
        renderPredictRecommendations();
        updatePredictLibraryMatch();
        saveWorkbenchState();
      } else if (lines.trim()) {
        updatePredictLibraryMatch();
      }
      if (payload.modelName) {
        const sel = $("pred-model-select");
        if (Array.from(sel.options).some((o) => o.value === payload.modelName)) {
          sel.value = payload.modelName;
        } else {
          await refreshSystem(false, { preferredModelName: payload.modelName });
          if (payload.fromChain && !isChainActive(payload.chainId)) return false;
        }
        if (sel.value !== payload.modelName) {
          const msg = t("handoff.model_missing", { name: payload.modelName });
          if (payload.fromChain && isChainActive(payload.chainId)) {
            pauseWorkflowChain(msg, { i18nKey: "handoff.model_missing", i18nVars: { name: payload.modelName } });
          }
          showToast(msg, "error");
          return false;
        }
        saveWorkbenchState();
      }
      const predCard = $("card-predict");
      if (predCard && typeof predCard.scrollIntoView === "function") {
        predCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      if (payload.focusInput) {
        $("pred-smiles-input").focus();
      }
      let chainId = payload.chainId || null;
      if (startingChain) {
        chainId = startWorkflowChain(
          [{ target: "predict", autoRun: Boolean(payload.autoRun), handoffApplied: true }, ...payload.chain],
          {
            recipeId: payload.recipeId || null,
            pauseBetweenSteps: typeof payload.pauseBetweenSteps === "boolean" ? payload.pauseBetweenSteps : null,
          }
        );
      } else if (payload.fromChain && chainId) {
        markCurrentChainStepHandoffApplied(chainId, "predict");
      }
      if (!payload.silent) {
        showToast(
          payload.toast ||
            (payload.modelName && !lines.trim()
              ? t("handoff.toast_predict_model", { name: payload.modelName })
              : t("handoff.toast_predict", { n: count }))
        );
      }
      if (payload.autoRun) {
        const jobId = await submitPredictJob({ fromChain: Boolean(startingChain || payload.fromChain), chainId });
        if (!jobId) {
          if (chainId && isChainActive(chainId) && state.workflowChain.status !== "paused") {
            pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("predict") }), {
              i18nKey: "chain.step_failed",
              i18nVars: { stepKey: "chain.step_predict" },
            });
          }
          return false;
        }
      }
      return true;
    }

    if (target === "scaffold") {
      if (!lines.trim()) {
        showToast(t("handoff.toast_empty"), "error");
        return false;
      }
      clearCleanUndo("scaffold");
      $("scaffold-smiles-input").value = lines;
      scaffoldImporter.reset();
      if (payload.targetCol && Array.isArray(payload.targets) && payload.targets.length === molecules.length) {
        scaffoldImporter.restoreTargets(payload.targetCol, payload.targets);
      }
      saveScaffoldTargetsSnapshot();
      scheduleScaffoldPreflight(100);
      activateTab("tab-btn-scaffold", { focusTarget: "panel" });
      if (!payload.silent) {
        showToast(payload.toast || t("handoff.toast_scaffold", { n: count }));
      }
      return true;
    }

    if (target === "train") {
      const labeled = molecules.filter(
        (m) => m.target !== undefined && m.target !== null && String(m.target).trim() !== ""
      );
      if (!labeled.length) {
        showToast(t("handoff.toast_train_no_targets"), "error");
        return false;
      }
      const startingChain = Array.isArray(payload.chain) && payload.chain.length > 0;
      if (startingChain && isChainBlockingNewStart()) {
        showToast(t("chain.already_active"), "error");
        return false;
      }
      if ((startingChain || payload.autoRun || payload.fromChain) && isSlotBusy("train")) {
        showToast(t("chain.slot_busy", { slot: chainStepLabel("train") }), "error");
        return false;
      }
      const tCol = payload.targetCol || "target";
      const profile = inferClientTargetProfile(
        labeled.map((m) => m.target),
        tCol
      );
      state.dirtyFields.train.delete("tr-task-type");
      const autodetectEl = $("tr-task-autodetect");
      $("tr-task-type").value = profile.inferred_task;
      if (autodetectEl) {
        autodetectEl.classList.toggle("hidden", profile.inferred_task !== "classification");
      }
      syncTrainScoringOptions({ notify: !payload.autoRun, persist: false });
      const isReg = $("tr-task-type").value === "regression";
      const smiles = labeled.map((m) => m.smiles);
      const names = labeled.map((m, i) => m.name || `Mol_${i + 1}`);
      const y = labeled.map((m) => (isReg ? Number(String(m.target).trim()) : String(m.target).trim()));
      const source = payload.sourceLabel || t("nav.scaffold");

      state.trainCsvData = null;
      state.trainDatasetCleaned = false;
      state.trainCsvFileName = source;
      state.trainTargetProfile = profile;
      state.trainPreflight = null;
      clearCleanUndo("train");
      state.trainDataset = { smiles, y, names };
      $("train-csv-mapper")?.classList.add("hidden");
      state.lastTrainDatasetInfo = { mode: "handoff", count: smiles.length, tCol, source };
      if (payload.modelName && !state.dirtyFields.train.has("tr-model-name")) {
        $("tr-model-name").value = resolveUniqueModelStem(String(payload.modelName));
      } else {
        maybeApplyContextualModelName({
          fileName: payload.sourceDatasetName || "",
          sourceLabel: source,
          targetCol: tCol,
          taskType: $("tr-task-type").value,
        });
      }
      hideTrainOverwriteGuard();
      renderTrainModelNameCollisionHint();
      renderTrainDatasetStatus();
      saveWorkbenchState();
      saveTrainDatasetSnapshot();
      activateTab("tab-btn-train", { focusTarget: "panel" });
      let chainId = payload.chainId || null;
      if (startingChain) {
        chainId = startWorkflowChain(
          [
            {
              target: "train",
              autoRun: Boolean(payload.autoRun),
              handoffApplied: true,
              payload: { molecules: labeled, targetCol: tCol, sourceLabel: source },
            },
            ...payload.chain,
          ],
          {
            recipeId: payload.recipeId || null,
            pauseBetweenSteps: typeof payload.pauseBetweenSteps === "boolean" ? payload.pauseBetweenSteps : null,
          }
        );
      } else if (payload.fromChain && chainId) {
        markCurrentChainStepHandoffApplied(chainId, "train");
      }
      if (!payload.silent) {
        showToast(payload.toast || t("handoff.toast_train", { n: smiles.length }));
      }
      if (payload.autoRun) {
        return runChainedTrainPreflightAndSubmit(smiles, y, names, {
          fromChain: Boolean(startingChain || payload.fromChain),
          chainId,
        });
      }
      runTrainPreflight(smiles, y, names);
      return true;
    }

    if (target === "search") {
      if ((payload.autoRun || payload.fromChain) && isSlotBusy("search")) {
        const key = payload.fromChain ? "chain.slot_busy_paused" : "chain.slot_busy";
        const msg = t(key, { slot: chainStepLabel("search") });
        if (payload.fromChain && isChainActive(payload.chainId)) {
          pauseWorkflowChain(msg, { i18nKey: "chain.slot_busy_paused", i18nVars: { slotKey: "chain.step_search" } });
        }
        showToast(msg, "error");
        return false;
      }
      const hasIndex = payload.queryIndex !== undefined && payload.queryIndex !== null && payload.queryIndex !== "";
      const queryIndex = hasIndex ? Number(payload.queryIndex) : NaN;
      const hasValidQueryIndex = Boolean(payload.library) && Number.isInteger(queryIndex) && queryIndex >= 0;
      const willLoadLibraries = Boolean(payload.library) || !state.libraries || !state.libraries.length;
      activateTab("tab-btn-search", { focusTarget: "panel", skipLazyLoad: willLoadLibraries });
      if (payload.library) {
        await loadLibraries(payload.library, { loadMolecules: !hasValidQueryIndex });
        if (payload.fromChain && !isChainActive(payload.chainId)) return false;
        if ($("search-library").value !== payload.library) {
          const msg = t("handoff.library_missing", { name: payload.library });
          if (payload.fromChain && isChainActive(payload.chainId)) {
            pauseWorkflowChain(msg, { i18nKey: "handoff.library_missing", i18nVars: { name: payload.library } });
          }
          showToast(msg, "error");
          return false;
        }
      } else if (!state.libraries || !state.libraries.length) {
        await loadLibraries();
        if (payload.fromChain && !isChainActive(payload.chainId)) return false;
      }
      if (payload.library && hasIndex) {
        setSearchMode("library");
        const sel = $("search-query-index");
        if (hasValidQueryIndex &&
            (state.lastLibraryMolecules?.library !== payload.library ||
             !state.lastLibraryMolecules?.molecules.some((m) => m.index === queryIndex && m.ok))) {
          resetLibraryMoleculeSelection();
          await loadLibraryMolecules({ offset: Math.floor(queryIndex / state.molLimit) * state.molLimit });
          if (payload.fromChain && !isChainActive(payload.chainId)) return false;
        }
        const firstEnabledOpt = Array.from(sel.options).find((o) => o.value !== "" && !o.disabled);
        if ($("search-library").value === payload.library && !state.molPending &&
            Array.from(sel.options).some((o) => o.value === String(queryIndex) && !o.disabled)) {
          sel.value = String(queryIndex);
          state.selectedQueryIndex = queryIndex;
        } else if ($("search-library").value === payload.library && !state.molPending && firstEnabledOpt) {
          sel.value = firstEnabledOpt.value;
          state.selectedQueryIndex = Number(firstEnabledOpt.value);
        } else if (payload.querySmiles) {
          setSearchMode("new");
          clearCleanUndo("search");
          $("search-query-smiles").value = payload.querySmiles;
          updateSearchQueryCount();
        } else {
          sel.value = "";
          state.selectedQueryIndex = null;
          const msg = t("handoff.query_missing", { index: queryIndex + 1 });
          if (payload.fromChain && isChainActive(payload.chainId)) {
            pauseWorkflowChain(msg, { i18nKey: "handoff.query_missing", i18nVars: { index: queryIndex + 1 } });
          }
          showToast(msg, "error");
          return false;
        }
      } else if (molecules.length > 1) {
        setSearchMode("new");
        clearCleanUndo("search");
        $("search-query-smiles").value = formatMoleculeLines(molecules);
        updateSearchQueryCount();
        scheduleSearchPreflight(100);
      } else if (payload.querySmiles) {
        setSearchMode("new");
        clearCleanUndo("search");
        $("search-query-smiles").value = payload.querySmiles;
        updateSearchQueryCount();
        clearSearchBatchPreflight();
      } else if (molecules.length === 1) {
        setSearchMode("new");
        clearCleanUndo("search");
        $("search-query-smiles").value = molecules[0].smiles;
        updateSearchQueryCount();
        clearSearchBatchPreflight();
      }
      if (payload.fromChain && payload.chainId) {
        markCurrentChainStepHandoffApplied(payload.chainId, "search");
      }
      if (!payload.silent) {
        const msg =
          payload.toast ||
          (molecules.length > 1
            ? t("handoff.toast_search_batch", { n: molecules.length })
            : payload.queryName || payload.querySmiles
              ? t("handoff.toast_search_mol", { name: payload.queryName || payload.querySmiles })
              : t("handoff.toast_search_lib", { stem: payload.library || $("search-library").value || "" }));
        showToast(msg);
      }
      if (payload.autoRun) {
        const jobId = await submitSearchJob({ fromChain: Boolean(payload.fromChain), chainId: payload.chainId || null });
        if (!jobId) {
          if (payload.chainId && isChainActive(payload.chainId) && state.workflowChain.status !== "paused") {
            pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("search") }), {
              i18nKey: "chain.step_failed",
              i18nVars: { stepKey: "chain.step_search" },
            });
          }
          return false;
        }
      }
      return true;
    }

    if (target === "cluster") {
      if ((payload.autoRun || payload.fromChain) && isSlotBusy("cluster")) {
        const key = payload.fromChain ? "chain.slot_busy_paused" : "chain.slot_busy";
        const msg = t(key, { slot: chainStepLabel("cluster") });
        if (payload.fromChain && isChainActive(payload.chainId)) {
          pauseWorkflowChain(msg, { i18nKey: "chain.slot_busy_paused", i18nVars: { slotKey: "chain.step_cluster" } });
        }
        showToast(msg, "error");
        return false;
      }
      const willLoadLibraries = Boolean(payload.library) || !state.libraries || !state.libraries.length;
      activateTab("tab-btn-cluster", { focusTarget: "panel", skipLazyLoad: willLoadLibraries });
      if (payload.library) {
        await loadLibraries(payload.library, { loadMolecules: false });
        if (payload.fromChain && !isChainActive(payload.chainId)) return false;
        if ($("cluster-library").value !== payload.library) {
          const msg = t("handoff.library_missing", { name: payload.library });
          if (payload.fromChain && isChainActive(payload.chainId)) {
            pauseWorkflowChain(msg, { i18nKey: "handoff.library_missing", i18nVars: { name: payload.library } });
          }
          showToast(msg, "error");
          return false;
        }
      } else if (!state.libraries || !state.libraries.length) {
        await loadLibraries(undefined, { loadMolecules: false });
        if (payload.fromChain && !isChainActive(payload.chainId)) return false;
      }
      if (payload.fromChain && payload.chainId) {
        markCurrentChainStepHandoffApplied(payload.chainId, "cluster");
      }
      if (!payload.silent) {
        showToast(payload.toast || t("handoff.toast_cluster_lib", { stem: payload.library || $("cluster-library").value || "" }));
      }
      if (payload.autoRun) {
        const jobId = await submitClusterJob({ fromChain: Boolean(payload.fromChain), chainId: payload.chainId || null });
        if (!jobId) {
          if (payload.chainId && isChainActive(payload.chainId) && state.workflowChain.status !== "paused") {
            pauseWorkflowChain(t("chain.step_failed", { step: chainStepLabel("cluster") }), {
              i18nKey: "chain.step_failed",
              i18nVars: { stepKey: "chain.step_cluster" },
            });
          }
          return false;
        }
      }
      return true;
    }

    if (target === "wavelens") {
      const WAVELENS_BATCH_LIMIT = 12;
      const cleaned = molecules
        .map((m, i) => ({
          name: String(m.name || `Mol_${i + 1}`).replace(/[\r\n\0]/g, " ").trim().slice(0, 128) || `Mol_${i + 1}`,
          smiles: String(m.smiles || "").trim(),
        }))
        .filter((m) => m.smiles);
      if (!cleaned.length) {
        showToast(t("handoff.toast_empty"), "error");
        return false;
      }
      if (cleaned.length > WAVELENS_BATCH_LIMIT) {
        showToast(
          t("handoff.toast_wavelens_limit", { n: cleaned.length, max: WAVELENS_BATCH_LIMIT }),
          "error",
          {
            actionLabel: t("handoff.wavelens_send_first_12", { max: WAVELENS_BATCH_LIMIT }),
            onAction: () => handoffToPanel("wavelens", { ...payload, molecules: cleaned.slice(0, WAVELENS_BATCH_LIMIT) }),
            duration: 10000,
          }
        );
        return false;
      }
      const tabToOrigin = {
        "tab-btn-encode": "encode",
        "tab-btn-train": "pred",
        "tab-btn-scaffold": "scaffold",
        "tab-btn-search": "search",
        "tab-btn-cluster": "cluster",
        "tab-btn-egmof": "egmof",
      };
      const origin = payload.returnTarget || tabToOrigin[state.activeTab] || null;
      const isSingle = cleaned.length === 1;
      const requestId = "wl-geo-" + ++lensGeometrySeq;
      const ackPromise = waitForLensGeometryAck(requestId, lensReady ? 1500 : 2500);
      const geoPayload = isSingle
        ? { kind: "wl-geometry", requestId, name: cleaned[0].name, smiles: cleaned[0].smiles }
        : { kind: "wl-geometry", requestId, name: cleaned[0].name, smiles: cleaned[0].smiles, batch: cleaned };
      showLens(geoPayload, { origin });
      const ack = await ackPromise;
      if (!payload.silent) {
        if (ack?.status === "queued") {
          showToast(
            isSingle
              ? t("handoff.toast_wavelens_single_queued", { name: cleaned[0].name || cleaned[0].smiles })
              : t("handoff.toast_wavelens_batch_queued", { n: cleaned.length })
          );
        } else if (ack?.status !== "error") {
          showToast(
            payload.toast ||
              (isSingle
                ? t("handoff.toast_wavelens_single", { name: cleaned[0].name || cleaned[0].smiles })
                : t("handoff.toast_wavelens_batch", { n: cleaned.length }))
          );
        }
      }
      return ack?.status !== "error";
    }

    if (target === "studio") {
      if (!molecules.length) {
        showToast(t("handoff.toast_none_selected"), "error");
        return false;
      }
      if (molecules.length > STUDIO_BATCH_LIMIT) {
        showToast(
          t("handoff.toast_studio_limit", { n: molecules.length, limit: STUDIO_BATCH_LIMIT }),
          "error"
        );
        return false;
      }
      const returnTarget = studioPanels.includes(payload.returnTarget) ? payload.returnTarget : "encode";
      return requestOpenStudio(
        returnTarget,
        molecules.map((m, i) => ({
          name: (m.name && String(m.name).trim()) || `Mol_${i + 1}`,
          smiles: String(m.smiles).trim(),
        }))
      );
    }

    return false;
  }

  function sendLinkersToZao(targetMode) {
    const linkers = state.egmofExtracted?.linkers || [];
    if (!linkers.length) {
      showToast(t("egmof.toast_need_extract"), "error");
      return;
    }
    const onlyEligible = $("egmof-only-eligible").checked;
    const pool = onlyEligible
      ? linkers.filter((item) => item.inspection?.eligible)
      : linkers;
    if (!pool.length) {
      showToast(t("egmof.toast_none_eligible"), "error");
      return;
    }
    const filtered = pool.filter((item) => state.egmofLinkerSelected.has(item.index));
    if (!filtered.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    const molecules = filtered.map((item) => ({ name: item.linker_id, smiles: item.capped_smiles }));
    if (targetMode === "studio") {
      handoffToPanel("studio", { molecules, returnTarget: "encode" });
      return;
    }
    const toastKey =
      targetMode === "encode"
        ? "egmof.toast_sent_encode"
        : targetMode === "predict"
          ? "egmof.toast_sent_predict"
          : targetMode === "scaffold"
            ? "egmof.toast_sent_scaffold"
            : null;
    handoffToPanel(targetMode, {
      molecules,
      prefix: targetMode === "encode" ? "egmof_linkers_zao" : undefined,
      toast: toastKey ? t(toastKey, { n: filtered.length }) : undefined,
    });
  }

  function handleEgmofLinkerCheckChange(e) {
    const cb = e.target.closest(".egmof-linker-card-check, .egmof-linker-check");
    if (!cb || cb.disabled) return;
    const idx = Number(cb.dataset.linkerIdx);
    const checked = cb.checked;
    if (checked) state.egmofLinkerSelected.add(idx);
    else state.egmofLinkerSelected.delete(idx);
    const idxStr = String(idx);
    document
      .querySelectorAll(
        `.egmof-linker-card-check[data-linker-idx="${idxStr}"], .egmof-linker-check[data-linker-idx="${idxStr}"]`
      )
      .forEach((el) => {
        if (el !== cb) el.checked = checked;
      });
    updateEgmofLinkerSelectionUi();
  }

  $("egmof-linker-grid").addEventListener("change", handleEgmofLinkerCheckChange);
  $("egmof-linker-tbody").addEventListener("change", handleEgmofLinkerCheckChange);
  $("egmof-only-eligible").addEventListener("change", () => syncEgmofLinkerCheckboxes());
  $("egmof-select-all-linkers").addEventListener("change", (e) => {
    const pool = getActiveEgmofLinkerPool();
    if (e.target.checked) {
      state.egmofLinkerSelected = new Set(pool.map((item) => item.index));
    } else {
      state.egmofLinkerSelected.clear();
    }
    syncEgmofLinkerCheckboxes();
  });
  $("btn-egmof-linker-select-all").addEventListener("click", () => {
    const pool = getActiveEgmofLinkerPool();
    state.egmofLinkerSelected = new Set(pool.map((item) => item.index));
    syncEgmofLinkerCheckboxes();
  });
  $("btn-egmof-linker-clear").addEventListener("click", () => {
    state.egmofLinkerSelected.clear();
    syncEgmofLinkerCheckboxes();
  });

  $("btn-egmof-export-csv")?.addEventListener("click", () => {
    const selected = getActiveEgmofLinkerPool().filter((item) => state.egmofLinkerSelected.has(item.index));
    const baseName = (state.egmofExtracted?.output_linkers_csv_name || "egmof_linkers.csv").replace(/\.csv$/i, "");
    exportRowsToCsv({
      filename: `${baseName}_selected.csv`,
      headers: ["index", "linker_id", "source_type", "cn", "caps_applied", "capped_smiles", "mof_count", "mw", "zao_eligible", "zao_reason"],
      rows: selected.map((item) => [
        item.index + 1,
        item.linker_id ?? "",
        item.is_novel ? "novel" : "known",
        item.cn ?? "",
        item.caps_applied ?? "",
        item.capped_smiles ?? "",
        item.mof_count ?? "",
        item.inspection?.mw ?? "",
        item.inspection?.eligible ? "true" : "false",
        item.inspection?.reason ?? "",
      ]),
    });
  });

  $("btn-egmof-copy-smiles")?.addEventListener("click", () => {
    const selected = getActiveEgmofLinkerPool().filter((item) => state.egmofLinkerSelected.has(item.index));
    copySmilesList(selected.map((item) => item.capped_smiles));
  });

  $("btn-send-zao-encode").addEventListener("click", () => sendLinkersToZao("encode"));
  $("btn-send-zao-predict").addEventListener("click", () => sendLinkersToZao("predict"));
  $("btn-send-zao-scaffold").addEventListener("click", () => sendLinkersToZao("scaffold"));
  $("btn-send-zao-wavelens")?.addEventListener("click", () => sendLinkersToZao("wavelens"));
  $("btn-send-zao-studio")?.addEventListener("click", () => sendLinkersToZao("studio"));

  $("btn-encode-to-search").addEventListener("click", () => {
    const stem = (state.lastEncodeResult?.output_npy_name || "").replace(/\.npy$/i, "");
    if (!stem) return;
    handoffToPanel("search", { library: stem });
  });
  $("btn-encode-to-cluster").addEventListener("click", () => {
    const stem = (state.lastEncodeResult?.output_npy_name || "").replace(/\.npy$/i, "");
    if (!stem) return;
    handoffToPanel("cluster", { library: stem });
  });
  $("btn-train-to-predict").addEventListener("click", () => {
    const modelName = state.lastTrainResult?.model_name || $("pred-model-select").value;
    handoffToPanel("predict", { modelName, focusInput: true });
  });

  // ---------------------------------------------------------------------------
  // Shared: embedding libraries
  // ---------------------------------------------------------------------------

  const CAT_SLOTS = 8; // validated categorical slots (--cat-0 … --cat-7); beyond that → "其他"

  function catVar(id) {
    return id < CAT_SLOTS ? `var(--cat-${id})` : "var(--cat-other)";
  }

  function catShapeSvg(id, cx, cy, r, attrs = "") {
    const slot = id < CAT_SLOTS ? id : -1;
    const fill = catVar(id);
    const x = cx.toFixed(1);
    const y = cy.toFixed(1);
    const f = (v) => v.toFixed(1);
    const common = `stroke="var(--chart-dot-ring)" stroke-width="1.4" stroke-linejoin="round" ${attrs}`;
    switch (slot) {
      case 0: // Circle
        return `<circle cx="${x}" cy="${y}" r="${f(r)}" fill="${fill}" ${common}></circle>`;
      case 1: { // Square
        const s = r * 1.7;
        return `<rect x="${f(cx - s / 2)}" y="${f(cy - s / 2)}" width="${f(s)}" height="${f(s)}" rx="1" fill="${fill}" ${common}></rect>`;
      }
      case 2: { // Diamond
        const d = r * 1.25;
        const pts = `${f(cx)},${f(cy - d)} ${f(cx + d)},${f(cy)} ${f(cx)},${f(cy + d)} ${f(cx - d)},${f(cy)}`;
        return `<polygon points="${pts}" fill="${fill}" ${common}></polygon>`;
      }
      case 3: { // Triangle up
        const h = r * 1.25;
        const w = r * 1.15;
        const pts = `${f(cx)},${f(cy - h)} ${f(cx + w)},${f(cy + h * 0.8)} ${f(cx - w)},${f(cy + h * 0.8)}`;
        return `<polygon points="${pts}" fill="${fill}" ${common}></polygon>`;
      }
      case 4: { // Triangle down
        const h = r * 1.25;
        const w = r * 1.15;
        const pts = `${f(cx - w)},${f(cy - h * 0.8)} ${f(cx + w)},${f(cy - h * 0.8)} ${f(cx)},${f(cy + h)}`;
        return `<polygon points="${pts}" fill="${fill}" ${common}></polygon>`;
      }
      case 5: { // Plus / Cross
        const a = r * 1.18;
        const b = r * 0.42;
        const d = [
          `M${f(cx - b)},${f(cy - a)} H${f(cx + b)} V${f(cy - b)} H${f(cx + a)}`,
          `V${f(cy + b)} H${f(cx + b)} V${f(cy + a)} H${f(cx - b)}`,
          `V${f(cy + b)} H${f(cx - a)} V${f(cy - b)} H${f(cx - b)} Z`,
        ].join(" ");
        return `<path d="${d}" fill="${fill}" ${common}></path>`;
      }
      case 6: { // 4-point Star
        const o = r * 1.32;
        const k = r * 0.48;
        const pts = [
          `${f(cx)},${f(cy - o)}`, `${f(cx + k)},${f(cy - k)}`,
          `${f(cx + o)},${f(cy)}`, `${f(cx + k)},${f(cy + k)}`,
          `${f(cx)},${f(cy + o)}`, `${f(cx - k)},${f(cy + k)}`,
          `${f(cx - o)},${f(cy)}`, `${f(cx - k)},${f(cy - k)}`,
        ].join(" ");
        return `<polygon points="${pts}" fill="${fill}" ${common}></polygon>`;
      }
      case 7: { // Hexagon
        const a = r * 1.15;
        const b = a * 0.866;
        const c = a * 0.5;
        const pts = [
          `${f(cx)},${f(cy - a)}`, `${f(cx + b)},${f(cy - c)}`,
          `${f(cx + b)},${f(cy + c)}`, `${f(cx)},${f(cy + a)}`,
          `${f(cx - b)},${f(cy + c)}`, `${f(cx - b)},${f(cy - c)}`,
        ].join(" ");
        return `<polygon points="${pts}" fill="${fill}" ${common}></polygon>`;
      }
      default: { // "other": hollow ring
        return `<circle cx="${x}" cy="${y}" r="${f(r * 0.92)}" fill="var(--chart-dot-ring)" stroke="${fill}" stroke-width="2.2" pointer-events="all" ${attrs}></circle>`;
      }
    }
  }

  function catSwatchHtml(id) {
    return `<span class="swatch" aria-hidden="true"><svg viewBox="0 0 14 14">${catShapeSvg(id, 7, 7, 4.6)}</svg></span>`;
  }

  function fmtScore(v) {
    return v === null || v === undefined ? "-" : Number(v).toFixed(3);
  }

  function libLabel(lib) {
    const n = lib.n_molecules ?? "?";
    return lib.usable
      ? t("search.lib_option_ok", { stem: lib.stem, n })
      : t("search.lib_option_bad", { stem: lib.stem, reason: tx(lib.reason) });
  }

  function renderLibraryDropdowns(selectedStem) {
    const previousSearchLibrary = $("search-library").value;
    for (const selId of ["search-library", "cluster-library"]) {
      const sel = $(selId);
      const savedStem = selId === "search-library" ? state.savedSearchLibrary : state.savedClusterLibrary;
      const keep = selectedStem || sel.value || savedStem;
      if (!state.libraries || !state.libraries.length) {
        sel.innerHTML = `<option value="">${escapeHtml(t("search.lib_empty"))}</option>`;
        continue;
      }
      sel.innerHTML = state.libraries
        .map((lib) => `<option value="${escapeHtml(lib.stem)}" ${lib.usable ? "" : "disabled"}>${escapeHtml(libLabel(lib))}</option>`)
        .join("");
      const firstUsable = state.libraries.find((l) => l.usable);
      const target = state.libraries.find((l) => l.stem === keep && l.usable) || firstUsable;
      if (target) {
        sel.value = target.stem;
        clearFieldError(sel);
      }
    }
    if (state.librariesLoaded) {
      state.savedSearchLibrary = null;
      state.savedClusterLibrary = null;
    }
    if ($("search-library").value !== previousSearchLibrary) resetLibraryMoleculeSelection();
    updateLibraryMeta("search");
    updateLibraryMeta("cluster");
    renderReuseLibraryDropdowns();
  }

  async function loadLibraries(selectedStem, { loadMolecules = activePanelId() === "panel-search", silent = false } = {}) {
    let outcome;
    try {
      outcome = await librariesRunner.run(({ signal }) => apiJson("/api/libraries", { signal }));
    } catch (err) {
      if (isAbortError(err)) return;
      if (!silent) showToast(t("search.err_read_libs", { msg: err.message }), "error");
      return;
    }
    if (outcome.stale) return;
    state.libraries = outcome.result.libraries || [];
    state.librariesLoaded = true;
    state.librariesLoadedAt = Date.now();
    state.librariesStale = false;
    renderLibraryDropdowns(selectedStem);
    renderSystemLibrariesTable(true);
    if (loadMolecules) {
      await loadLibraryMolecules();
    }
  }

  let librariesLoadPromise = null;

  async function ensureLibrariesLoaded({ loadMolecules = true, silent = false } = {}) {
    if (librariesLoadPromise) {
      await librariesLoadPromise;
      if (loadMolecules && !state.molPending && !state.lastLibraryMolecules && $("search-library").value) {
        await loadLibraryMolecules();
      }
      return;
    }
    const needsLibs =
      !state.librariesLoaded ||
      state.librariesStale ||
      Date.now() - state.librariesLoadedAt > LIBRARIES_TTL_MS;
    if (needsLibs) {
      tabLoaderInFlight.libraries = true;
      librariesLoadPromise = (async () => {
        try {
          await loadLibraries(undefined, { loadMolecules, silent });
        } finally {
          tabLoaderInFlight.libraries = false;
          librariesLoadPromise = null;
        }
      })();
      await librariesLoadPromise;
    } else if (loadMolecules && !state.molPending && !state.lastLibraryMolecules && $("search-library").value) {
      await loadLibraryMolecules();
    }
  }

  function updateLibraryMeta(prefix) {
    const stem = $(`${prefix}-library`).value;
    const lib = (state.libraries || []).find((l) => l.stem === stem);
    $(`${prefix}-library-meta`).textContent = lib
      ? t("search.lib_meta", { n: lib.n_molecules, dim: lib.dim, size: lib.size_kb, mtime: lib.mtime })
      : "";
    if (prefix === "search") {
      if (lib && lib.usable && lib.n_molecules > 0) {
        const rec = computeSearchRecommendation(lib.n_molecules);
        state.searchRec = rec ? { stem: lib.stem, n_molecules: lib.n_molecules, ...rec } : null;
      } else {
        state.searchRec = null;
      }
      renderSearchRecommendations();
    }
    if (prefix === "cluster") {
      if (lib && lib.usable && lib.n_molecules > 0) {
        const rec = computeClusterRecommendation(lib.n_molecules);
        state.clusterRec = rec ? { stem: lib.stem, n_molecules: lib.n_molecules, ...rec } : null;
      } else {
        state.clusterRec = null;
      }
      renderClusterRecommendations();
    }
  }

  function updateMoleculePager(data) {
    const summaryEl = $("search-mol-summary");
    const prevBtn = $("search-mol-prev");
    const nextBtn = $("search-mol-next");
    if (!summaryEl || !prevBtn || !nextBtn) return;
    const pager = $("search-mol-pager");
    const panel = $("panel-search");
    const container = pager?.closest(".card, .form-group") || panel;
    const fallbacks = [$("search-query-index"), $("search-query-filter"), panel, $("main-content")].filter(Boolean);
    if (state.molPending) {
      summaryEl.textContent = t("common.loading");
      ZaoFocus.syncPaginationControls({
        prevBtn,
        nextBtn,
        prevDisabled: true,
        nextDisabled: true,
        container,
        fallbacks,
      });
      return;
    }
    if (!data) {
      summaryEl.textContent = "";
      ZaoFocus.syncPaginationControls({
        prevBtn,
        nextBtn,
        prevDisabled: true,
        nextDisabled: true,
        container,
        fallbacks,
      });
      return;
    }
    const total = Number(data.total ?? data.molecules.length);
    const filtered = Number(data.filtered_total ?? data.molecules.length);
    const offset = Number(data.offset ?? 0);
    const count = data.molecules.length;
    if (count === 0) {
      summaryEl.textContent = total > 0 ? t("search.mol_summary_empty", { total }) : "";
    } else {
      const start = offset + 1;
      const end = offset + count;
      const isFiltered = Boolean(state.molQuery) || filtered !== total;
      summaryEl.textContent = isFiltered
        ? t("search.mol_summary_filtered", { start, end, filtered, total })
        : t("search.mol_summary", { start, end, total });
    }
    ZaoFocus.syncPaginationControls({
      prevBtn,
      nextBtn,
      prevDisabled: offset <= 0,
      nextDisabled: !data.has_more,
      container,
      fallbacks,
    });
  }

  function renderLibraryMolecules(data) {
    state.lastLibraryMolecules = data;
    const sel = $("search-query-index");
    const prev = state.selectedQueryIndex !== null
      ? String(state.selectedQueryIndex)
      : (state.savedSearchQueryIndex !== null ? String(state.savedSearchQueryIndex) : "");
    if (!data.molecules.length) {
      sel.innerHTML = `<option value="" disabled selected>${escapeHtml(t("search.mol_no_match"))}</option>`;
      sel.value = "";
      state.selectedQueryIndex = null;
      state.savedSearchQueryIndex = null;
      sel.disabled = true;
      updateMoleculePager(data);
      return;
    }
    sel.innerHTML = data.molecules
      .map(
        (m) =>
          `<option value="${m.index}" ${m.ok ? "" : "disabled"}>#${m.index + 1}  ${escapeHtml(m.name)}${m.ok ? "" : escapeHtml(t("search.mol_failed"))}</option>`
      )
      .join("");
    if (prev && data.molecules.some((m) => String(m.index) === prev && m.ok)) {
      sel.value = prev;
      state.selectedQueryIndex = Number(prev);
    } else {
      const firstOk = data.molecules.find((m) => m.ok);
      if (firstOk) {
        sel.value = String(firstOk.index);
        state.selectedQueryIndex = firstOk.index;
      } else {
        sel.value = "";
        state.selectedQueryIndex = null;
      }
    }
    state.savedSearchQueryIndex = null;
    sel.disabled = state.molPending || sel.value === "";
    updateMoleculePager(data);
  }

  function setLibraryMoleculesPending(pending) {
    state.molPending = pending;
    const select = $("search-query-index");
    select.disabled = pending || select.value === "";
    select.setAttribute("aria-busy", String(pending));
    if (pending) updateMoleculePager(null);
  }

  function resetLibraryMoleculeSelection() {
    clearTimeout(state.molFilterTimer);
    libraryMoleculesRunner.abort();
    state.lastLibraryMolecules = null;
    state.molQuery = "";
    state.molOffset = 0;
    state.selectedQueryIndex = null;
    $("search-query-filter").value = "";
    $("search-query-index").replaceChildren();
    setLibraryMoleculesPending(false);
    updateMoleculePager(null);
  }

  async function loadLibraryMolecules({ offset = state.molOffset } = {}) {
    clearTimeout(state.molFilterTimer);
    const stem = $("search-library").value;
    const sel = $("search-query-index");
    if (!stem) {
      resetLibraryMoleculeSelection();
      return;
    }
    if (state.savedSearchQueryIndex !== null && offset === 0 && !state.molQuery) {
      const savedIdx = Number(state.savedSearchQueryIndex);
      if (Number.isInteger(savedIdx) && savedIdx >= state.molLimit) {
        offset = Math.floor(savedIdx / state.molLimit) * state.molLimit;
      }
    }
    setLibraryMoleculesPending(true);
    const params = new URLSearchParams({
      offset: String(offset),
      limit: String(state.molLimit),
    });
    if (state.molQuery) {
      params.set("q", state.molQuery);
    }
    try {
      const outcome = await libraryMoleculesRunner.run(({ signal }) =>
        apiJson(`/api/libraries/${encodeURIComponent(stem)}/molecules?${params.toString()}`, { signal })
      );
      if (outcome.stale || stem !== $("search-library").value) return;
      const data = outcome.result;
      if (data.molecules.length === 0 && data.offset > 0 && data.filtered_total > 0) {
        await loadLibraryMolecules({ offset: 0 });
        return;
      }
      state.molOffset = Number(data.offset ?? offset);
      setLibraryMoleculesPending(false);
      renderLibraryMolecules(data);
      if ($("search-query-index").value !== "") clearFieldError($("search-query-index"));
    } catch (err) {
      if (isAbortError(err)) return;
      state.lastLibraryMolecules = null;
      sel.innerHTML = `<option value="">${escapeHtml(err.message)}</option>`;
      setLibraryMoleculesPending(false);
      updateMoleculePager(null);
    }
  }

  // ---------------------------------------------------------------------------
  // Tab: Similarity search
  // ---------------------------------------------------------------------------

  state.searchMode = "library";

  function setSearchMode(mode, { persist = true } = {}) {
    state.searchMode = mode;
    $("search-mode-lib").classList.toggle("active", mode === "library");
    $("search-mode-new").classList.toggle("active", mode === "new");
    syncToggleGroupPressed($("search-mode-lib").closest(".segmented"), "button", (btn) => btn.dataset.mode === mode);
    $("search-query-lib-wrap").classList.toggle("hidden", mode !== "library");
    $("search-query-new-wrap").classList.toggle("hidden", mode !== "new");
    $("search-exclude-self").closest(".switch-row").classList.toggle("hidden", mode !== "library");
    clearFieldError($("search-query-index"));
    clearFieldError($("search-query-smiles"));
    if (mode === "new") {
      scheduleSearchPreflight(100);
    } else {
      clearCleanUndo("search");
      clearSearchBatchPreflight();
    }
    if (persist) saveWorkbenchState();
  }

  function updateSearchMinScoreVal() {
    const input = $("search-min-score");
    const v = Number(input.value);
    const text = v < 0 ? t("search.min_score_any") : `≥ ${v.toFixed(2)}`;
    $("search-min-score-val").textContent = text;
    setRangeValueText(input, text);
  }

  $("search-mode-lib").addEventListener("click", () => setSearchMode("library"));
  $("search-mode-new").addEventListener("click", () => setSearchMode("new"));
  $("search-library").addEventListener("change", () => {
    state.savedSearchLibrary = null;
    state.savedSearchQueryIndex = null;
    state.dismissedRecs.search = false;
    updateLibraryMeta("search");
    resetLibraryMoleculeSelection();
    loadLibraryMolecules();
  });
  $("search-query-smiles").addEventListener("input", () => {
    dirtyTabs.preflight.delete("panel-search");
    clearCleanUndo("search");
    if (state.searchQueryValidation) {
      state.searchQueryValidation = null;
      renderSearchRecommendations();
    }
    scheduleSearchPreflight(450);
  });
  $("search-query-index").addEventListener("change", () => {
    const raw = $("search-query-index").value;
    state.savedSearchQueryIndex = null;
    state.selectedQueryIndex = raw === "" ? null : Number(raw);
  });
  $("search-query-filter").addEventListener("input", (e) => {
    const nextQuery = e.target.value.trim();
    if (nextQuery === state.molQuery) return;
    state.molQuery = nextQuery;
    clearTimeout(state.molFilterTimer);
    libraryMoleculesRunner.abort();
    setLibraryMoleculesPending(true);
    state.molFilterTimer = setTimeout(() => {
      loadLibraryMolecules({ offset: 0 });
    }, 200);
  });
  $("search-mol-prev").addEventListener("click", () => {
    if (state.molPending || state.molOffset <= 0) return;
    loadLibraryMolecules({ offset: Math.max(0, state.molOffset - state.molLimit) });
  });
  $("search-mol-next").addEventListener("click", () => {
    if (state.molPending || !state.lastLibraryMolecules?.has_more) return;
    loadLibraryMolecules({ offset: state.molOffset + state.molLimit });
  });
  $("cluster-library").addEventListener("change", () => {
    state.savedClusterLibrary = null;
    state.dismissedRecs.cluster = false;
    updateLibraryMeta("cluster");
  });
  $("btn-refresh-libraries").addEventListener("click", () =>
    runPendingAction($("btn-refresh-libraries"), () => loadLibraries(), {
      busyKey: "pending.refreshing",
    })
  );

  function updateSearchQueryCount() {
    const countEl = $("search-query-count");
    if (!countEl) return;
    const { smiles } = parseSmilesLines($("search-query-smiles")?.value || "");
    if (smiles.length > 1) {
      countEl.textContent = t("search.query_batch_count", { n: smiles.length });
      countEl.classList.remove("hidden");
    } else {
      countEl.textContent = "";
      countEl.classList.add("hidden");
    }
  }

  $("search-query-smiles")?.addEventListener("input", updateSearchQueryCount);
  $("search-min-score").addEventListener("input", updateSearchMinScoreVal);

  function hitCard(h, opts = {}) {
    const pct = Math.max(0, Math.min(1, Number(h.score))) * 100;
    const plate = renderMoleculeSvg(
      h.svg,
      t("a11y.mol_structure", { name: h.name }),
      h.smiles ? t("search.not_rendered") : t("search.no_struct")
    );
    const bar = opts.hideScore
      ? `<div class="muted-text" style="font-size:12px;">${opts.extra || ""}</div>`
      : `<div class="sim-bar"><div class="track"><div class="fill" style="width:${pct.toFixed(1)}%"></div></div><span class="val">${fmtScore(h.score)}</span></div>`;
    const libAttr = opts.library ? ` data-library="${escapeHtml(opts.library)}"` : "";
    const idxAttr = h.index !== undefined && h.index !== null ? ` data-index="${escapeHtml(h.index)}"` : "";
    const actions = h.smiles
      ? `<div class="hit-card-actions">
          <button type="button" class="hit-card-action" data-card-action="search" data-smiles="${escapeHtml(h.smiles)}" data-name="${escapeHtml(h.name || "")}"${libAttr}${idxAttr} title="${escapeHtml(t("handoff.card_search_title"))}">${escapeHtml(t("handoff.card_search"))}</button>
          <button type="button" class="hit-card-action" data-card-action="predict" data-smiles="${escapeHtml(h.smiles)}" data-name="${escapeHtml(h.name || "")}"${libAttr} title="${escapeHtml(t("handoff.card_predict_title"))}">${escapeHtml(t("handoff.card_predict"))}</button>
        </div>`
      : "";
    const selIndicesAttr = opts.selIndices ? ` data-sel-indices="${escapeHtml(opts.selIndices)}"` : "";
    const selectHtml = opts.selectable
      ? `<label class="card-select-wrap"><input type="checkbox" class="${escapeHtml(opts.checkClass || "hit-card-check")}" data-sel-idx="${escapeHtml(opts.selIdx)}"${selIndicesAttr} aria-label="${escapeHtml(opts.checkAria || h.name)}"${opts.checked ? " checked" : ""} /></label>`
      : "";
    const unionBadgeHtml = opts.unionBadge
      ? `<div class="hit-union-badge">${escapeHtml(opts.unionBadge)}</div>`
      : "";
    return `
      <div class="mol-card hit-card${opts.selectable ? " has-select" : ""}" title="${escapeHtml(h.smiles)}">
        <span class="hit-rank">#${h.rank}</span>
        ${selectHtml}
        <div class="paper-plate">${plate}</div>
        <div class="hit-name">${escapeHtml(h.name)}</div>
        <div class="hit-smiles">${escapeHtml(h.smiles)}</div>
        ${bar}
        ${unionBadgeHtml}
        ${actions}
      </div>`;
  }

  function handleMoleculeCardAction(e) {
    const btn = e.target.closest("[data-card-action]");
    if (!btn) return;
    const action = btn.dataset.cardAction;
    const smiles = btn.dataset.smiles || "";
    const name = btn.dataset.name || "";
    if (!smiles) return;
    if (action === "search") {
      handoffToPanel("search", {
        library: btn.dataset.library || undefined,
        queryIndex: btn.dataset.index !== undefined && btn.dataset.index !== "" ? Number(btn.dataset.index) : undefined,
        querySmiles: smiles,
        queryName: name || smiles,
      });
    } else if (action === "predict") {
      handoffToPanel("predict", {
        molecules: [{ name: name || "Mol_1", smiles }],
        library: btn.dataset.library || undefined,
        focusInput: false,
      });
    }
  }

  $("search-hit-grid").addEventListener("click", handleMoleculeCardAction);
  $("cluster-pick-grid").addEventListener("click", handleMoleculeCardAction);
  $("cluster-list").addEventListener("click", handleMoleculeCardAction);

  function getAllSearchHits(res = state.lastSearchResult) {
    if (!res) return [];
    if (res === state.lastSearchResult && state.searchHitEntries.length) {
      return state.searchHitEntries.map((entry) => entry.hit);
    }
    if (res.batch && Array.isArray(res.queries)) {
      const flat = [];
      res.queries.forEach((q, qPos) => {
        const qIndex = q.query_index ?? qPos;
        const qName = q.query_name ?? q.query_label ?? "";
        const qSmiles = q.query_smiles ?? "";
        (q.hits || []).forEach((h) =>
          flat.push({
            ...h,
            query_index: qIndex,
            query_name: qName,
            query_smiles: qSmiles,
          })
        );
      });
      return flat;
    }
    return res.hits || [];
  }

  function getSearchHitDedupeKey(hit) {
    if (hit && hit.index !== undefined && hit.index !== null && hit.index !== "") {
      return `idx:${hit.index}`;
    }
    const smi = String(hit?.smiles ?? "").trim();
    return smi ? `smi:${smi}` : null;
  }

  function buildSearchHitIndex(res) {
    const entries = [];
    const emptyOrErrorQueries = [];
    let validCount = 0;
    if (!res) return { entries, emptyOrErrorQueries, validCount };
    if (res.batch && Array.isArray(res.queries)) {
      // Large batch payloads ship each structure once in svg_by_index (keyed by
      // library index) instead of repeating it on every hit.
      const svgByIndex = res.svg_by_index && typeof res.svg_by_index === "object" ? res.svg_by_index : null;
      const resolveSvg = (h) => {
        if (h.svg || !svgByIndex || h.index === undefined || h.index === null) return h.svg;
        const key = String(h.index);
        return Object.prototype.hasOwnProperty.call(svgByIndex, key) ? svgByIndex[key] : h.svg;
      };
      res.queries.forEach((q, qPos) => {
        const qIndex = q.query_index ?? qPos;
        const qName = q.query_name ?? q.query_label ?? "";
        const qSmiles = q.query_smiles ?? "";
        const qHits = q.hits || [];
        if (!qHits.length) {
          emptyOrErrorQueries.push({ q, qPos });
          return;
        }
        qHits.forEach((h) => {
          const hit = {
            ...h,
            svg: resolveSvg(h),
            query_index: qIndex,
            query_name: qName,
            query_smiles: qSmiles,
          };
          const hasSmiles = Boolean(hit.smiles);
          if (hasSmiles) validCount += 1;
          entries.push({
            hit,
            selIdx: entries.length,
            qPos,
            dedupeKey: hasSmiles ? getSearchHitDedupeKey(hit) : null,
          });
        });
      });
    } else {
      (res.hits || []).forEach((h) => {
        const hasSmiles = Boolean(h.smiles);
        if (hasSmiles) validCount += 1;
        entries.push({
          hit: h,
          selIdx: entries.length,
          qPos: -1,
          dedupeKey: hasSmiles ? getSearchHitDedupeKey(h) : null,
        });
      });
    }
    return { entries, emptyOrErrorQueries, validCount };
  }

  function dedupeSearchHits(selectedHits) {
    const byKey = new Map();
    const order = [];
    for (const hit of selectedHits) {
      const key = getSearchHitDedupeKey(hit);
      if (!key) continue;
      const prev = byKey.get(key);
      if (!prev) {
        byKey.set(key, hit);
        order.push(key);
      } else {
        const prevScore = Number(prev.score);
        const nextScore = Number(hit.score);
        if (Number.isFinite(nextScore) && (!Number.isFinite(prevScore) || nextScore > prevScore)) {
          byKey.set(key, hit);
        }
      }
    }
    const unique = order.map((key) => byKey.get(key));
    return {
      unique,
      removed: Math.max(0, selectedHits.length - unique.length),
    };
  }

  // Keeps state.searchSelectedKeyCounts in step with state.searchSelected so the
  // bridge bar can show the unique count without rescanning every hit.
  function setSearchHitSelected(idx, on) {
    const key = state.searchHitEntries[idx]?.dedupeKey;
    if (on) {
      if (state.searchSelected.has(idx)) return;
      state.searchSelected.add(idx);
      if (key) state.searchSelectedKeyCounts.set(key, (state.searchSelectedKeyCounts.get(key) || 0) + 1);
    } else if (state.searchSelected.delete(idx) && key) {
      const next = (state.searchSelectedKeyCounts.get(key) || 0) - 1;
      if (next > 0) state.searchSelectedKeyCounts.set(key, next);
      else state.searchSelectedKeyCounts.delete(key);
    }
  }

  function updateSearchBridgeBar({ announce = true } = {}) {
    const searchBridge = $("search-bridge-bar");
    if (!searchBridge) return;
    const hasHits = state.searchHitEntries.length > 0;
    searchBridge.classList.toggle("hidden", !hasHits);
    if (hasHits) {
      const selCount = state.searchSelected.size;
      const totalValid = state.searchValidCount;
      const uniqueCount = state.searchSelectedKeyCounts.size;
      const metaText =
        uniqueCount < selCount
          ? t("search.bridge_meta_sel_unique", { sel: selCount, total: totalValid, unique: uniqueCount })
          : t("search.bridge_meta_sel", { sel: selCount, total: totalValid });
      updateBridgeStatus($("search-bridge-meta"), metaText, {
        announce,
      });
    }
    refreshAllSmartNextSteps();
  }

  const SEARCH_DEFAULT_PAGE_SIZE = 24;
  const SEARCH_FILTER_DEBOUNCE_MS = 150;
  let searchBatchIndexCache = null;
  let searchTriageViewCache = null;
  let searchTriageFilterTimer = null;
  let searchTriageCollapsedVersion = 0;

  function clearSearchTriageFilterTimer() {
    if (searchTriageFilterTimer) {
      clearTimeout(searchTriageFilterTimer);
      searchTriageFilterTimer = null;
    }
  }

  function invalidateSearchTriageCaches() {
    searchBatchIndexCache = null;
    searchTriageViewCache = null;
  }

  function getBatchSearchIndex(res = state.lastSearchResult) {
    if (!res || !res.batch || !Array.isArray(res.queries)) {
      return {
        res,
        hitEntriesRef: null,
        hitEntriesLen: 0,
        indexedQueries: [],
        byQueryIdx: new Map(),
        allIndexedHits: [],
        allMembersByKey: new Map(),
      };
    }
    const isCurrentRes = res === state.lastSearchResult;
    const hitEntriesRef = isCurrentRes ? state.searchHitEntries : null;
    const hitEntriesLen = hitEntriesRef ? hitEntriesRef.length : 0;
    if (
      searchBatchIndexCache &&
      searchBatchIndexCache.res === res &&
      searchBatchIndexCache.hitEntriesRef === hitEntriesRef &&
      searchBatchIndexCache.hitEntriesLen === hitEntriesLen
    ) {
      return searchBatchIndexCache;
    }

    const useResolvedEntries = Boolean(isCurrentRes && res.svg_by_index && hitEntriesLen);
    const indexedQueries = [];
    const byQueryIdx = new Map();
    const allIndexedHits = [];
    const allMembersByKey = new Map();
    let entryPos = 0;
    let flatCursor = 0;

    for (let qPos = 0; qPos < res.queries.length; qPos++) {
      const q = res.queries[qPos];
      const qIndex = q.query_index ?? qPos;
      const qName = q.query_name ?? q.query_label ?? "";
      const qSmiles = q.query_smiles ?? "";
      const rawHits = q.hits || [];
      const indexedHits = new Array(rawHits.length);
      const selectableIndices = [];

      for (let hPos = 0; hPos < rawHits.length; hPos++) {
        let hit;
        if (useResolvedEntries) {
          const entry = state.searchHitEntries[entryPos++];
          hit = { ...entry.hit, flatIdx: entry.selIdx };
        } else {
          const h = rawHits[hPos];
          const flatIdx = flatCursor++;
          hit = {
            ...h,
            flatIdx,
            query_index: qIndex,
            query_name: qName,
            query_smiles: qSmiles,
          };
        }
        indexedHits[hPos] = hit;
        allIndexedHits.push(hit);
        if (hit.smiles) selectableIndices.push(hit.flatIdx);

        const key = getSearchHitDedupeKey(hit);
        if (key) {
          let memberEntry = allMembersByKey.get(key);
          if (!memberEntry) {
            memberEntry = { memberIndices: [], allQueries: new Set() };
            allMembersByKey.set(key, memberEntry);
          }
          if (hit.smiles) memberEntry.memberIndices.push(hit.flatIdx);
          memberEntry.allQueries.add(hit.query_index);
        }
      }

      const indexedQuery = {
        ...q,
        query_index: qIndex,
        query_name: qName,
        query_smiles: qSmiles,
        indexedHits,
        selectableIndices,
      };
      indexedQueries.push(indexedQuery);
      byQueryIdx.set(String(qIndex), indexedQuery);
    }

    searchBatchIndexCache = {
      res,
      hitEntriesRef,
      hitEntriesLen,
      indexedQueries,
      byQueryIdx,
      allIndexedHits,
      allMembersByKey,
    };
    return searchBatchIndexCache;
  }

  function getIndexedBatchQueries(res = state.lastSearchResult) {
    return getBatchSearchIndex(res).indexedQueries;
  }

  function matchesSearchHitFilters(hit, { minScore, queryText }) {
    if (minScore !== null && Number.isFinite(minScore)) {
      const s = Number(hit.score);
      if (!Number.isFinite(s) || s < minScore) return false;
    }
    if (queryText) {
      const hay = `${hit.name || ""} ${hit.smiles || ""}`.toLowerCase();
      if (!hay.includes(queryText)) return false;
    }
    return true;
  }

  function buildUnionSearchHits(filteredHits, allIndexedHits, cachedMembersByKey = null) {
    let allMembersByKey = cachedMembersByKey;
    if (!allMembersByKey) {
      allMembersByKey = new Map();
      for (const hit of allIndexedHits) {
        const key = getSearchHitDedupeKey(hit);
        if (!key) continue;
        let entry = allMembersByKey.get(key);
        if (!entry) {
          entry = { memberIndices: [], allQueries: new Set() };
          allMembersByKey.set(key, entry);
        }
        if (hit.smiles) entry.memberIndices.push(hit.flatIdx);
        entry.allQueries.add(hit.query_index);
      }
    }

    const useAllQueriesCount = filteredHits === allIndexedHits;
    let filteredQueriesByKey = null;
    if (!useAllQueriesCount) {
      filteredQueriesByKey = new Map();
      for (const hit of filteredHits) {
        const key = getSearchHitDedupeKey(hit);
        if (!key) continue;
        let qSet = filteredQueriesByKey.get(key);
        if (!qSet) {
          qSet = new Set();
          filteredQueriesByKey.set(key, qSet);
        }
        qSet.add(hit.query_index);
      }
    }

    const { unique } = dedupeSearchHits(filteredHits);
    const enriched = unique.map((hit, orderIdx) => {
      const key = getSearchHitDedupeKey(hit);
      const memberEntry = key ? allMembersByKey.get(key) : null;
      const filteredQueries = useAllQueriesCount
        ? memberEntry?.allQueries || null
        : key
          ? filteredQueriesByKey.get(key)
          : null;
      return {
        ...hit,
        _orderIdx: orderIdx,
        matchCount: filteredQueries ? filteredQueries.size : 1,
        memberIndices: memberEntry ? memberEntry.memberIndices : [hit.flatIdx],
        rank: 0,
      };
    });

    enriched.sort((a, b) => {
      const sa = Number(a.score);
      const sb = Number(b.score);
      const fa = Number.isFinite(sa);
      const fb = Number.isFinite(sb);
      if (fa && fb && sb !== sa) return sb - sa;
      if (fa !== fb) return fb ? 1 : -1;
      return a._orderIdx - b._orderIdx;
    });

    for (let i = 0; i < enriched.length; i++) {
      enriched[i].rank = i + 1;
    }
    return enriched;
  }

  function syncSearchTriageControls() {
    const triage = state.searchTriage;
    const groupedBtn = $("search-view-grouped");
    const unionBtn = $("search-view-union");
    if (groupedBtn && unionBtn) {
      groupedBtn.classList.toggle("active", triage.viewMode === "grouped");
      unionBtn.classList.toggle("active", triage.viewMode === "union");
      syncToggleGroupPressed(groupedBtn.closest(".segmented"), "button", (btn) => btn.dataset.view === triage.viewMode);
    }
    const statusSel = $("search-filter-status");
    if (statusSel) {
      statusSel.value = triage.statusFilter;
      statusSel.disabled = triage.viewMode === "union";
    }
    const minScoreInput = $("search-triage-min-score");
    if (minScoreInput) {
      minScoreInput.value = triage.minScore !== null && Number.isFinite(triage.minScore) ? String(triage.minScore) : "";
    }
    const queryInput = $("search-triage-query");
    if (queryInput) {
      queryInput.value = triage.queryText || "";
    }
    const pageSizeSel = $("search-page-size");
    if (pageSizeSel) {
      pageSizeSel.value = String(triage.pageSize || SEARCH_DEFAULT_PAGE_SIZE);
    }
  }

  function resetSearchTriage() {
    clearSearchTriageFilterTimer();
    searchTriageViewCache = null;
    searchTriageCollapsedVersion += 1;
    const pageSizeVal = Number($("search-page-size")?.value || SEARCH_DEFAULT_PAGE_SIZE);
    state.searchTriage = {
      viewMode: "grouped",
      statusFilter: "all",
      minScore: null,
      queryText: "",
      pageSize: Number.isFinite(pageSizeVal) && pageSizeVal > 0 ? pageSizeVal : SEARCH_DEFAULT_PAGE_SIZE,
      page: 1,
      collapsedQueries: new Set(),
    };
    syncSearchTriageControls();
  }

  function updateSearchPaginationBar({ page, totalPages, total, pageSize }) {
    const bar = $("search-pagination");
    if (!bar) return;
    const infoEl = $("search-page-info");
    if (infoEl) {
      infoEl.textContent = t("search.page_info_cards", {
        page,
        pages: totalPages,
        total,
      });
    }
    const panel = $("panel-search");
    ZaoFocus.syncPaginationControls({
      bar,
      hidden: total <= pageSize,
      prevBtn: $("btn-search-page-prev"),
      nextBtn: $("btn-search-page-next"),
      prevDisabled: page <= 1,
      nextDisabled: page >= totalPages,
      container: bar.closest(".card") || panel,
      fallbacks: [panel, $("main-content")].filter(Boolean),
    });
  }

  function updateBatchQuerySelectionCounters() {
    const res = state.lastSearchResult;
    if (!res || !res.batch || !Array.isArray(res.queries)) return;
    if (state.searchTriage.viewMode === "union") return;
    const groupEls = $("search-hit-grid")?.querySelectorAll(".search-batch-group[data-query-idx]");
    if (!groupEls || !groupEls.length) return;
    const { byQueryIdx } = getBatchSearchIndex(res);
    groupEls.forEach((groupEl) => {
      const q = byQueryIdx.get(groupEl.dataset.queryIdx);
      if (!q) return;
      const selectableIndices = q.selectableIndices;
      const total = selectableIndices.length;
      if (total <= 0) return;
      let selCount = 0;
      for (let i = 0; i < total; i++) {
        if (state.searchSelected.has(selectableIndices[i])) selCount += 1;
      }
      const metaEl = groupEl.querySelector(".search-batch-sel-meta");
      if (metaEl) {
        metaEl.textContent = t("search.group_sel_meta", { sel: selCount, total });
      }
    });
  }

  function renderSearchResultsView() {
    const res = state.lastSearchResult;
    if (!res) return;
    const isBatch = Boolean(res.batch && Array.isArray(res.queries));
    const gridEl = $("search-hit-grid");
    const triageBar = $("search-triage-bar");
    const triage = state.searchTriage;
    const pageSize = Math.max(1, Number(triage.pageSize) || SEARCH_DEFAULT_PAGE_SIZE);

    if (triageBar) triageBar.classList.toggle("hidden", !isBatch);

    if (!isBatch) {
      gridEl.classList.remove("is-batch");
      const hits = getAllSearchHits(res);
      const total = hits.length;
      const totalPages = Math.max(1, Math.ceil(total / pageSize));
      triage.page = Math.max(1, Math.min(triage.page, totalPages));
      const start = (triage.page - 1) * pageSize;
      const slice = hits.slice(start, start + pageSize);
      updateSearchPaginationBar({ page: triage.page, totalPages, total, pageSize });
      gridEl.innerHTML = slice.length
        ? slice
            .map((h, offset) => {
              const i = start + offset;
              return hitCard(h, {
                library: res.library,
                selectable: Boolean(h.smiles),
                checkClass: "search-hit-check",
                selIdx: i,
                checked: state.searchSelected.has(i),
                checkAria: t("search.select_hit_aria", { name: h.name || `#${h.rank}` }),
              });
            })
            .join("")
        : `<div class="empty-state">${escapeHtml(t("search.no_hits"))}</div>`;
      return;
    }

    syncSearchTriageControls();
    const batchIndex = getBatchSearchIndex(res);
    const { indexedQueries, allIndexedHits, allMembersByKey, hitEntriesRef } = batchIndex;
    const minScoreKey = triage.minScore !== null && Number.isFinite(triage.minScore) ? triage.minScore : null;
    const queryTextKey = String(triage.queryText || "").trim().toLowerCase();
    const filterOpts = {
      minScore: minScoreKey,
      queryText: queryTextKey,
    };
    const hasHitFilter = Boolean(minScoreKey !== null || queryTextKey);

    if (triage.viewMode === "union") {
      gridEl.classList.remove("is-batch");
      let unionHits;
      if (
        searchTriageViewCache &&
        searchTriageViewCache.res === res &&
        searchTriageViewCache.hitEntriesRef === hitEntriesRef &&
        searchTriageViewCache.viewMode === "union" &&
        searchTriageViewCache.minScore === minScoreKey &&
        searchTriageViewCache.queryText === queryTextKey
      ) {
        unionHits = searchTriageViewCache.unionHits;
      } else {
        const filteredHits = hasHitFilter
          ? allIndexedHits.filter((h) => matchesSearchHitFilters(h, filterOpts))
          : allIndexedHits;
        unionHits = buildUnionSearchHits(filteredHits, allIndexedHits, allMembersByKey);
        searchTriageViewCache = {
          res,
          hitEntriesRef,
          viewMode: "union",
          minScore: minScoreKey,
          queryText: queryTextKey,
          unionHits,
        };
      }
      const total = unionHits.length;
      const totalPages = Math.max(1, Math.ceil(total / pageSize));
      triage.page = Math.max(1, Math.min(triage.page, totalPages));
      const start = (triage.page - 1) * pageSize;
      const slice = unionHits.slice(start, start + pageSize);
      updateSearchPaginationBar({ page: triage.page, totalPages, total, pageSize });
      gridEl.innerHTML = slice.length
        ? slice
            .map((h) => {
              const memberIndices = h.memberIndices || [h.flatIdx];
              const checked = memberIndices.some((idx) => state.searchSelected.has(idx));
              return hitCard(h, {
                library: res.library,
                selectable: Boolean(h.smiles),
                checkClass: "search-hit-check",
                selIdx: h.flatIdx,
                selIndices: memberIndices.join(","),
                checked,
                checkAria: t("search.select_hit_aria", { name: h.name || `#${h.rank}` }),
                unionBadge: t("search.union_match_count", { n: h.matchCount }),
              });
            })
            .join("")
        : `<div class="empty-state">${escapeHtml(hasHitFilter ? t("search.no_filtered_hits") : t("search.no_hits"))}</div>`;
      return;
    }

    gridEl.classList.add("is-batch");
    const statusFilter = triage.statusFilter || "all";
    let visibleQueries;
    let pageItems;
    if (
      searchTriageViewCache &&
      searchTriageViewCache.res === res &&
      searchTriageViewCache.hitEntriesRef === hitEntriesRef &&
      searchTriageViewCache.viewMode === "grouped" &&
      searchTriageViewCache.statusFilter === statusFilter &&
      searchTriageViewCache.minScore === minScoreKey &&
      searchTriageViewCache.queryText === queryTextKey
    ) {
      visibleQueries = searchTriageViewCache.visibleQueries;
      if (
        searchTriageViewCache.pageItems &&
        searchTriageViewCache.collapsedVersion === searchTriageCollapsedVersion
      ) {
        pageItems = searchTriageViewCache.pageItems;
      }
    } else {
      visibleQueries = [];
      for (const q of indexedQueries) {
        const rawHits = q.indexedHits;
        const filteredHits = hasHitFilter
          ? rawHits.filter((h) => matchesSearchHitFilters(h, filterOpts))
          : rawHits;
        if (statusFilter === "matched") {
          if (!q.ok || rawHits.length === 0) continue;
          if (hasHitFilter && filteredHits.length === 0) continue;
        } else if (statusFilter === "empty") {
          if (!q.ok || rawHits.length > 0) continue;
        } else if (statusFilter === "failed") {
          if (q.ok) continue;
        } else if (hasHitFilter && filteredHits.length === 0) {
          continue;
        }
        visibleQueries.push({ ...q, filteredHits });
      }
      searchTriageViewCache = {
        res,
        hitEntriesRef,
        viewMode: "grouped",
        statusFilter,
        minScore: minScoreKey,
        queryText: queryTextKey,
        visibleQueries,
        pageItems: null,
        collapsedVersion: -1,
      };
    }

    if (!pageItems) {
      pageItems = [];
      for (const q of visibleQueries) {
        const isCollapsed = triage.collapsedQueries.has(q.query_index);
        if (isCollapsed || q.filteredHits.length === 0) {
          pageItems.push({ type: "group-only", q, isCollapsed });
        } else {
          for (let posInQuery = 0; posInQuery < q.filteredHits.length; posInQuery++) {
            pageItems.push({ type: "hit", q, h: q.filteredHits[posInQuery], posInQuery, isCollapsed: false });
          }
        }
      }
      searchTriageViewCache.pageItems = pageItems;
      searchTriageViewCache.collapsedVersion = searchTriageCollapsedVersion;
    }

    const total = pageItems.length;
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    triage.page = Math.max(1, Math.min(triage.page, totalPages));
    const start = (triage.page - 1) * pageSize;
    const slice = pageItems.slice(start, start + pageSize);
    updateSearchPaginationBar({ page: triage.page, totalPages, total, pageSize });

    if (!slice.length) {
      gridEl.innerHTML = `<div class="empty-state">${escapeHtml(t("search.no_filtered_hits"))}</div>`;
      return;
    }

    const groupsOnPage = [];
    for (const item of slice) {
      let grp = groupsOnPage.length ? groupsOnPage[groupsOnPage.length - 1] : null;
      if (!grp || grp.q.query_index !== item.q.query_index) {
        grp = { q: item.q, isCollapsed: item.isCollapsed, hits: [], firstPos: item.posInQuery ?? 0 };
        groupsOnPage.push(grp);
      }
      if (item.type === "hit") {
        grp.hits.push(item.h);
      }
    }

    gridEl.innerHTML = groupsOnPage
      .map(({ q, isCollapsed, hits: pageHits, firstPos }) => {
        const selectableIndices = q.selectableIndices || [];
        let selCount = 0;
        for (let i = 0; i < selectableIndices.length; i++) {
          if (state.searchSelected.has(selectableIndices[i])) selCount += 1;
        }
        const plate =
          !isCollapsed && q.query_svg
            ? `<div class="paper-plate">${renderMoleculeSvg(q.query_svg, t("a11y.mol_structure", { name: q.query_label || q.query_name }), "")}</div>`
            : "";
        const metaLine = !q.ok
          ? `<span class="badge badge-err">${escapeHtml(tx(q.error || ""))}</span>`
          : q.filteredHits.length
            ? `<span class="muted-text">${escapeHtml(t("search.batch_query_meta", { returned: q.filteredHits.length, score: fmtScore(q.top_score) }))}${
                !isCollapsed && pageHits.length < q.filteredHits.length
                  ? ` · ${escapeHtml(
                      t("search.group_range_meta", {
                        start: firstPos + 1,
                        end: firstPos + pageHits.length,
                        total: q.filteredHits.length,
                      })
                    )}`
                  : ""
              }</span>`
            : `<span class="muted-text">${escapeHtml(t("search.batch_query_empty"))}</span>`;
        const perQuerySelHtml =
          selectableIndices.length > 0
            ? `<span class="search-batch-sel-meta">${escapeHtml(
                t("search.group_sel_meta", { sel: selCount, total: selectableIndices.length })
              )}</span>
              <span class="bridge-sel-actions">
                <button type="button" class="bridge-link-btn" data-query-action="select-all" data-query-idx="${escapeHtml(q.query_index)}">${escapeHtml(t("handoff.select_all"))}</button>
                <span class="bridge-sep" aria-hidden="true">|</span>
                <button type="button" class="bridge-link-btn muted" data-query-action="clear" data-query-idx="${escapeHtml(q.query_index)}">${escapeHtml(t("handoff.clear_sel"))}</button>
              </span>`
            : "";
        const toggleBtnHtml =
          q.filteredHits.length > 0
            ? `<button type="button" class="btn btn-secondary btn-sm search-batch-toggle" data-query-toggle="${escapeHtml(q.query_index)}" aria-expanded="${isCollapsed ? "false" : "true"}">${escapeHtml(
                isCollapsed ? t("search.group_expand") : t("search.group_collapse")
              )}</button>`
            : "";
        const cardsHtml =
          !isCollapsed && pageHits.length
            ? `<div class="hit-grid">${pageHits
                .map((h) =>
                  hitCard(h, {
                    library: res.library,
                    selectable: Boolean(h.smiles),
                    checkClass: "search-hit-check",
                    selIdx: h.flatIdx,
                    checked: state.searchSelected.has(h.flatIdx),
                    checkAria: t("search.select_hit_aria", { name: h.name || `#${h.rank}` }),
                  })
                )
                .join("")}</div>`
            : "";
        return `
          <div class="search-batch-group${isCollapsed ? " is-collapsed" : ""}" data-query-idx="${escapeHtml(q.query_index)}">
            <div class="search-batch-header">
              ${plate}
              <div class="search-batch-meta">
                <div class="search-batch-title">#${(q.query_index ?? 0) + 1} · ${escapeHtml(q.query_name || q.query_label || "")}</div>
                <div class="search-batch-smiles" title="${escapeHtml(q.query_smiles || "")}">${escapeHtml(q.query_smiles || "")}</div>
                <div style="margin-top:4px;">${metaLine}</div>
              </div>
              <div class="search-batch-actions">
                ${perQuerySelHtml}
                ${toggleBtnHtml}
              </div>
            </div>
            ${cardsHtml}
          </div>`;
      })
      .join("");
  }

  function renderSearchResults(res, { preserveSelection = false, resetPage = !preserveSelection, persist = true } = {}) {
    clearSearchTriageFilterTimer();
    const isSameResult = state.lastSearchResult === res;
    state.lastSearchResult = res;
    if (persist) saveSnapshot("searchResult", res);
    const isBatch = Boolean(res.batch && Array.isArray(res.queries));
    if (!preserveSelection || !isSameResult) {
      invalidateSearchTriageCaches();
      const indexed = buildSearchHitIndex(res);
      state.searchHitEntries = indexed.entries;
      state.searchBatchEmptyOrErrorQueries = indexed.emptyOrErrorQueries;
      state.searchValidCount = indexed.validCount;
      if (!preserveSelection) {
        const nextSel = new Set();
        const nextCounts = new Map();
        for (const entry of indexed.entries) {
          if (!entry.hit.smiles) continue;
          nextSel.add(entry.selIdx);
          if (entry.dedupeKey) {
            nextCounts.set(entry.dedupeKey, (nextCounts.get(entry.dedupeKey) || 0) + 1);
          }
        }
        state.searchSelected = nextSel;
        state.searchSelectedKeyCounts = nextCounts;
      } else {
        const nextCounts = new Map();
        for (const idx of state.searchSelected) {
          const entry = indexed.entries[idx];
          if (!entry || !entry.dedupeKey) continue;
          nextCounts.set(entry.dedupeKey, (nextCounts.get(entry.dedupeKey) || 0) + 1);
        }
        state.searchSelectedKeyCounts = nextCounts;
      }
    }
    if (!preserveSelection) resetSearchTriage();
    else if (resetPage) state.searchTriage.page = 1;
    $("search-results").classList.remove("hidden");
    renderSmartNextStepBar("search", res);

    if (isBatch) {
      const qCount = res.query_count ?? res.queries.length;
      $("search-query-strip").innerHTML = `
        <div>
          <div class="eyebrow">${escapeHtml(t("search.batch_tag"))}</div>
          <div class="q-title">${escapeHtml(t("search.batch_title", { q: qCount, returned: res.returned ?? state.searchHitEntries.length }))}</div>
          <div class="muted-text" style="margin-top:4px;">${escapeHtml(t("search.batch_summary", { lib: res.library, size: res.library_size }))}</div>
        </div>`;
      $("search-result-meta").textContent = res.top_score !== null && res.top_score !== undefined ? t("search.top_score", { score: fmtScore(res.top_score) }) : "";
    } else {
      $("search-query-strip").innerHTML = `
        <div class="paper-plate">${renderMoleculeSvg(res.query_svg, t("a11y.mol_structure", { name: res.query_label }), "")}</div>
        <div>
          <div class="eyebrow">${escapeHtml(res.query_is_new ? t("search.query_new_tag") : t("search.query_lib_tag"))}</div>
          <div class="q-title">${escapeHtml(res.query_label)}</div>
          <div class="muted-text" style="margin-top:4px;">${escapeHtml(t("search.result_summary", { lib: res.library, size: res.library_size, returned: res.returned }))}</div>
        </div>`;
      $("search-result-meta").textContent = res.top_score !== null ? t("search.top_score", { score: fmtScore(res.top_score) }) : "";
    }
    updateSearchBridgeBar({ announce: false });
    renderSearchResultsView();

    const dl = $("dl-search-csv");
    if (res.output_csv_name) {
      dl.href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
      dl.classList.remove("hidden");
    } else {
      dl.classList.add("hidden");
    }
  }

  $("search-hit-grid").addEventListener("change", (e) => {
    const cb = e.target.closest(".search-hit-check");
    if (!cb) return;
    const indices = cb.dataset.selIndices
      ? cb.dataset.selIndices
          .split(",")
          .map((v) => Number(v))
          .filter((v) => Number.isFinite(v))
      : [Number(cb.dataset.selIdx)];
    indices.forEach((idx) => setSearchHitSelected(idx, cb.checked));
    updateBatchQuerySelectionCounters();
    updateSearchBridgeBar();
  });

  $("search-hit-grid").addEventListener("click", (e) => {
    const toggleBtn = e.target.closest("[data-query-toggle]");
    if (toggleBtn) {
      const qIdx = Number(toggleBtn.dataset.queryToggle);
      if (Number.isFinite(qIdx)) {
        const gridEl = $("search-hit-grid");
        ZaoFocus.preserveFocusAcrossUpdate(
          () => {
            clearSearchTriageFilterTimer();
            if (state.searchTriage.collapsedQueries.has(qIdx)) {
              state.searchTriage.collapsedQueries.delete(qIdx);
            } else {
              state.searchTriage.collapsedQueries.add(qIdx);
            }
            searchTriageCollapsedVersion += 1;
            renderSearchResultsView();
          },
          {
            triggerEl: toggleBtn,
            container: gridEl,
            fallbackEl: $("panel-search") || $("main-content"),
            resolveTarget: () => gridEl?.querySelector(`button[data-query-toggle="${qIdx}"]`) || null,
          }
        );
      }
      return;
    }
    const actionBtn = e.target.closest("[data-query-action]");
    if (actionBtn) {
      const action = actionBtn.dataset.queryAction;
      const { byQueryIdx } = getBatchSearchIndex();
      const q = byQueryIdx.get(String(actionBtn.dataset.queryIdx));
      if (!q) return;
      const selectableIndices = q.selectableIndices;
      const indexSet = new Set(selectableIndices);
      if (action === "select-all") {
        for (let i = 0; i < selectableIndices.length; i++) {
          setSearchHitSelected(selectableIndices[i], true);
        }
      } else if (action === "clear") {
        for (let i = 0; i < selectableIndices.length; i++) {
          setSearchHitSelected(selectableIndices[i], false);
        }
      }
      $("search-hit-grid")
        .querySelectorAll(".search-hit-check")
        .forEach((cb) => {
          const idx = Number(cb.dataset.selIdx);
          if (indexSet.has(idx)) cb.checked = action === "select-all";
        });
      updateBatchQuerySelectionCounters();
      updateSearchBridgeBar();
    }
  });

  function parseSearchTriageMinScore(value) {
    const raw = String(value ?? "").trim();
    const num = raw === "" ? null : Number(raw);
    return num !== null && Number.isFinite(num) ? num : null;
  }

  function scheduleSearchTriageFilterRender() {
    clearSearchTriageFilterTimer();
    if (!state.lastSearchResult) return;
    if (state.searchHitEntries.length <= SEARCH_DEFAULT_PAGE_SIZE) {
      renderSearchResultsView();
      return;
    }
    searchTriageFilterTimer = setTimeout(() => {
      searchTriageFilterTimer = null;
      if (!state.lastSearchResult) return;
      renderSearchResultsView();
    }, SEARCH_FILTER_DEBOUNCE_MS);
  }

  $("search-view-grouped")?.addEventListener("click", () => {
    if (state.searchTriage.viewMode === "grouped") return;
    clearSearchTriageFilterTimer();
    state.searchTriage.viewMode = "grouped";
    state.searchTriage.page = 1;
    renderSearchResultsView();
  });

  $("search-view-union")?.addEventListener("click", () => {
    if (state.searchTriage.viewMode === "union") return;
    clearSearchTriageFilterTimer();
    state.searchTriage.viewMode = "union";
    state.searchTriage.page = 1;
    renderSearchResultsView();
  });

  $("search-filter-status")?.addEventListener("change", (e) => {
    clearSearchTriageFilterTimer();
    state.searchTriage.statusFilter = e.target.value || "all";
    state.searchTriage.page = 1;
    renderSearchResultsView();
  });

  $("search-triage-min-score")?.addEventListener("input", (e) => {
    state.searchTriage.minScore = parseSearchTriageMinScore(e.target.value);
    state.searchTriage.page = 1;
    scheduleSearchTriageFilterRender();
  });

  $("search-triage-min-score")?.addEventListener("change", (e) => {
    state.searchTriage.minScore = parseSearchTriageMinScore(e.target.value);
    state.searchTriage.page = 1;
    clearSearchTriageFilterTimer();
    renderSearchResultsView();
  });

  $("search-triage-query")?.addEventListener("input", (e) => {
    state.searchTriage.queryText = e.target.value || "";
    state.searchTriage.page = 1;
    scheduleSearchTriageFilterRender();
  });

  $("search-triage-query")?.addEventListener("change", (e) => {
    state.searchTriage.queryText = e.target.value || "";
    state.searchTriage.page = 1;
    clearSearchTriageFilterTimer();
    renderSearchResultsView();
  });

  $("search-page-size")?.addEventListener("change", (e) => {
    const nextSize = Number(e.target.value);
    if (Number.isFinite(nextSize) && nextSize > 0) {
      clearSearchTriageFilterTimer();
      state.searchTriage.pageSize = nextSize;
      state.searchTriage.page = 1;
      renderSearchResultsView();
    }
  });

  $("btn-search-page-prev")?.addEventListener("click", () => {
    clearSearchTriageFilterTimer();
    if (state.searchTriage.page > 1) {
      state.searchTriage.page -= 1;
      renderSearchResultsView();
    }
  });

  $("btn-search-page-next")?.addEventListener("click", () => {
    clearSearchTriageFilterTimer();
    state.searchTriage.page += 1;
    renderSearchResultsView();
  });

  $("btn-search-select-all").addEventListener("click", () => {
    const nextSel = new Set();
    const nextCounts = new Map();
    for (const entry of state.searchHitEntries) {
      if (!entry.hit.smiles) continue;
      nextSel.add(entry.selIdx);
      if (entry.dedupeKey) {
        nextCounts.set(entry.dedupeKey, (nextCounts.get(entry.dedupeKey) || 0) + 1);
      }
    }
    state.searchSelected = nextSel;
    state.searchSelectedKeyCounts = nextCounts;
    $("search-hit-grid").querySelectorAll(".search-hit-check").forEach((cb) => {
      cb.checked = true;
    });
    updateBatchQuerySelectionCounters();
    updateSearchBridgeBar();
  });

  $("btn-search-clear").addEventListener("click", () => {
    state.searchSelected.clear();
    state.searchSelectedKeyCounts.clear();
    $("search-hit-grid").querySelectorAll(".search-hit-check").forEach((cb) => {
      cb.checked = false;
    });
    updateBatchQuerySelectionCounters();
    updateSearchBridgeBar();
  });

  function sendSearchHitsTo(target) {
    const hits = getAllSearchHits();
    const selected = hits.filter((h, i) => h.smiles && state.searchSelected.has(i));
    if (!selected.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    const { unique, removed } = dedupeSearchHits(selected);
    const molecules = unique.map((h) => ({ name: h.name, smiles: h.smiles }));
    const targetLabel =
      {
        predict: t("nav.train"),
        encode: t("nav.encode"),
        scaffold: t("nav.scaffold"),
        studio: t("studio.open"),
        wavelens: t("nav.wavelens"),
      }[target] || target;
    const toast =
      removed > 0
        ? t("search.handoff_dedup_toast", { n: molecules.length, removed, target: targetLabel })
        : undefined;
    handoffToPanel(target, {
      molecules,
      library: target === "predict" ? (state.lastSearchResult?.library || undefined) : undefined,
      prefix: target === "encode" ? `${state.lastSearchResult?.library || "search"}_hits` : undefined,
      returnTarget: target === "studio" || target === "wavelens" ? "search" : undefined,
      toast,
    });
  }

  $("btn-search-export-csv")?.addEventListener("click", () => {
    const res = state.lastSearchResult;
    const isBatch = Boolean(res?.batch && Array.isArray(res.queries));
    const hits = getAllSearchHits(res);
    const selected = hits.filter((h, i) => h.smiles && state.searchSelected.has(i));
    const baseName = (res?.output_csv_name || "search_hits.csv").replace(/\.csv$/i, "");
    const headers = isBatch
      ? ["query_index", "query_name", "query_smiles", "rank", "index", "name", "smiles", "score"]
      : ["rank", "index", "name", "smiles", "score"];
    const rows = isBatch
      ? selected.map((h) => [
          h.query_index ?? "",
          h.query_name ?? "",
          h.query_smiles ?? "",
          h.rank ?? "",
          h.index ?? "",
          h.name ?? "",
          h.smiles ?? "",
          h.score ?? "",
        ])
      : selected.map((h) => [h.rank ?? "", h.index ?? "", h.name ?? "", h.smiles ?? "", h.score ?? ""]);
    exportRowsToCsv({
      filename: `${baseName}_selected.csv`,
      headers,
      rows,
    });
  });

  $("btn-search-copy-smiles")?.addEventListener("click", () => {
    const hits = getAllSearchHits();
    const selected = hits.filter((h, i) => h.smiles && state.searchSelected.has(i));
    const { unique, removed } = dedupeSearchHits(selected);
    const toastMessage =
      removed > 0 ? t("search.copy_dedup_toast", { n: unique.length, removed }) : null;
    copySmilesList(
      unique.map((h) => h.smiles),
      { toastMessage }
    );
  });

  $("btn-search-to-predict").addEventListener("click", () => sendSearchHitsTo("predict"));
  $("btn-search-to-encode").addEventListener("click", () => sendSearchHitsTo("encode"));
  $("btn-search-to-scaffold").addEventListener("click", () => sendSearchHitsTo("scaffold"));
  $("btn-search-to-wavelens")?.addEventListener("click", () => sendSearchHitsTo("wavelens"));
  $("btn-search-to-studio")?.addEventListener("click", () => sendSearchHitsTo("studio"));

  function attachSearchJob(jobId, initialJob = null) {
    const btn = $("btn-run-search");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    clearJobRecoveryBanner("search");
    $("search-progress-card").classList.remove("hidden");
    pollJob(jobId, {
      slot: "search",
      logEl: $("search-log-box"),
      badgeEl: $("search-status-badge"),
      cancelBtn: $("btn-cancel-search"),
      progressMetaEl: $("search-progress-meta"),
      progressBarEl: $("search-progress-bar"),
      progressTextEl: $("search-progress-text"),
      doneLabel: t("common.complete"),
      initialJob,
      onStatus: (status, job) => {
        state.lastSearchStatus = status;
        state.lastSearchQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        setControlBusy(btn, false);
        clearJobRecoveryBanner("search");
        state.lastSearchStatus = "done";
        if (isChainBoundToJob("search", jobId)) {
          completeWorkflowChain({
            target: "search",
            jobId,
            artifactName: res?.output_csv_name || res?.library || $("search-library")?.value || "",
          });
        }
        renderSearchResults(res);
        if (res.batch && Array.isArray(res.queries)) {
          showToast(t("search.toast_batch_done", { q: res.query_count ?? res.queries.length, returned: res.returned }));
        } else {
          showToast(t("search.toast_done", { returned: res.returned }));
        }
      },
      onError: (msg, info) => {
        setControlBusy(btn, false);
        const cancelled = Boolean(info && info.cancelled);
        state.lastSearchStatus = cancelled ? "cancelled" : "error";
        const failedJob = info?.job || (jobId ? { job_id: jobId } : null);
        if (cancelled) {
          clearJobRecoveryBanner("search");
          if (isChainBoundToJob("search", jobId)) {
            clearWorkflowChain();
          }
          showToast(msg, "info");
        } else {
          const toastOpts = showJobRecoveryBanner("search", msg, failedJob);
          if (isChainBoundToJob("search", jobId)) {
            pauseWorkflowChain(msg || t("common.job_failed"), { job: failedJob });
          }
          showToast(msg, "error", toastOpts);
        }
      },
    });
  }

  $("btn-cancel-search").addEventListener("click", () => cancelJob(activeJobIds.search, $("btn-cancel-search")));

  async function submitSearchJob({ fromChain = false, chainId = null } = {}) {
    if (fromChain && !isChainActive(chainId)) return null;
    const btn = $("btn-run-search");
    if (isSlotBusy("search")) {
      if (fromChain) {
        const msg = t("chain.slot_busy_paused", { slot: chainStepLabel("search") });
        pauseWorkflowChain(msg, { i18nKey: "chain.slot_busy_paused", i18nVars: { slotKey: "chain.step_search" } });
        showToast(msg, "error");
      }
      return null;
    }
    if (activePendingControls.has(btn)) return null;
    const library = $("search-library").value;
    if (!library) {
      setFieldError($("search-library"), t("search.toast_no_lib"), {
        i18nKey: "search.toast_no_lib",
      });
      return null;
    }
    clearFieldError($("search-library"));
    const payload = {
      library,
      top_k: Number($("search-topk").value) || 12,
      min_score: Math.max(-1, Number($("search-min-score").value)),
      exclude_self: $("search-exclude-self").checked,
    };
    if (state.searchMode === "new") {
      const rawQuery = $("search-query-smiles").value;
      const { smiles, names } = parseSmilesLines(rawQuery);
      if (!smiles.length) {
        setFieldError($("search-query-smiles"), t("search.toast_no_smi"), {
          i18nKey: "search.toast_no_smi",
        });
        return null;
      }
      clearFieldError($("search-query-smiles"));
      if (smiles.length === 1) {
        setControlBusy(btn, true, { busyKey: "pending.checking" });
        try {
          const insp = await apiJson("/api/inspect", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ smiles, names: ["Query"] }),
          });
          if ((fromChain && !isChainActive(chainId)) || $("search-query-smiles").value !== rawQuery || state.searchMode !== "new") {
            setControlBusy(btn, false);
            return null;
          }
          const item = insp?.items?.[0];
          if (!item || !item.eligible) {
            const reason = item?.reason || "invalid_smiles";
            state.searchQueryValidation = { valid: false, reason };
            state.dismissedRecs.search = false;
            renderSearchRecommendations();
            const msg = t("rec.search_query_invalid", { reason: tx(reason) });
            if (fromChain && isChainActive(chainId)) {
              pauseWorkflowChain(msg);
            }
            showToast(msg, "error");
            setControlBusy(btn, false);
            return null;
          }
          state.searchQueryValidation = { valid: true, reason: null };
          renderSearchRecommendations();
        } catch (err) {
          setControlBusy(btn, false);
          if (fromChain && isChainActive(chainId)) {
            pauseWorkflowChain(err.message || t("common.job_failed"));
          }
          showToast(err.message, "error");
          return null;
        }
      }
      if (smiles.length > 1) {
        if (smiles.length > MAX_BATCH_SEARCH_QUERIES) {
          state.searchBatchCount = smiles.length;
          state.dismissedRecs.search = false;
          renderSearchRecommendations();
          const msg = t("rec.search_batch_limit_warn", { n: smiles.length, max: MAX_BATCH_SEARCH_QUERIES });
          setFieldError($("search-query-smiles"), msg);
          if (fromChain && isChainActive(chainId)) {
            pauseWorkflowChain(msg);
          }
          showToast(msg, "error");
          return null;
        }
        const sig = JSON.stringify(smiles);
        let pf = state.searchBatchPreflightSig === sig ? state.searchBatchPreflight : null;
        if (!pf) {
          clearTimeout(state.searchBatchPreflightTimer);
          setControlBusy(btn, true, { busyKey: "pending.checking" });
          pf = await runSearchPreflight({ rawText: rawQuery });
          if ((fromChain && !isChainActive(chainId)) || $("search-query-smiles").value !== rawQuery || state.searchMode !== "new") {
            setControlBusy(btn, false);
            return null;
          }
          if (!pf) {
            setControlBusy(btn, false);
            const errMsg = state.searchBatchPreflightError || t("common.job_failed");
            if (fromChain && isChainActive(chainId)) {
              pauseWorkflowChain(errMsg);
            }
            showToast(errMsg, "error");
            return null;
          }
        }
        const eligible = pf.eligible_count ?? 0;
        const evaluated = pf.evaluated_rows ?? smiles.length;
        const invalid = Math.max(0, evaluated - eligible);
        if (eligible === 0) {
          state.dismissedRecs.search = false;
          renderSearchRecommendations();
          const msg = t("rec.search_batch_all_ineligible");
          if (fromChain && isChainActive(chainId)) {
            pauseWorkflowChain(msg, { i18nKey: "rec.search_batch_all_ineligible" });
          }
          showToast(msg, "error");
          setControlBusy(btn, false);
          return null;
        }
        if (invalid > 0) {
          showToast(t("rec.search_batch_submit_warn", { invalid, ok: eligible }), "info");
        }
        payload.query_smiles_list = smiles;
        payload.query_names = names;
      } else {
        payload.query_smiles = smiles[0];
      }
    } else {
      const queryIndexEl = $("search-query-index");
      const rawIdx = queryIndexEl.value;
      const focusTarget = queryIndexEl.disabled ? $("search-query-filter") : queryIndexEl;
      if (state.molPending) {
        setFieldError(queryIndexEl, t("search.mol_loading"), {
          i18nKey: "search.mol_loading",
          focusTarget,
        });
        return null;
      }
      if (rawIdx === "" || !Number.isFinite(Number(rawIdx))) {
        setFieldError(queryIndexEl, t("search.toast_no_mol"), {
          i18nKey: "search.toast_no_mol",
          focusTarget,
        });
        return null;
      }
      clearFieldError(queryIndexEl);
      payload.query_index = Number(rawIdx);
    }
    if (payload.min_score < 0) payload.min_score = -1;

    setControlBusy(btn, true, { busyKey: "pending.running" });
    if (fromChain && isChainActive(chainId)) {
      state.workflowChain.pendingSubmission = true;
      saveWorkflowChainSnapshot();
    }
    state.lastSearchStatus = "queued";
    $("search-progress-card").classList.remove("hidden");
    applyJobBadge($("search-status-badge"), "queued", 0);
    $("search-log-box").textContent = t("common.loading");
    try {
      const { job_id } = await apiJson("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      refreshQueue();
      if (fromChain) {
        if (isChainActive(chainId) && state.workflowChain.waitingForSlot === "search") {
          state.workflowChain.activeJobId = job_id;
          state.workflowChain.pendingSubmission = false;
          saveWorkflowChainSnapshot();
          attachSearchJob(job_id);
          return job_id;
        }
        attachSearchJob(job_id);
        cancelJob(job_id);
        return null;
      }
      attachSearchJob(job_id);
      return job_id;
    } catch (err) {
      return handleJobSubmitFailure("search", err, { btn, fromChain, chainId });
    }
  }

  $("btn-run-search").addEventListener("click", () => submitSearchJob());

  // ---------------------------------------------------------------------------
  // Tab: Clustering & diversity picking
  // ---------------------------------------------------------------------------

  const tip = document.createElement("div");
  tip.className = "chart-tip hidden";
  tip.setAttribute("role", "tooltip");
  document.body.appendChild(tip);

  let tipHideTimer = null;
  let tipActiveKey = null;
  let tipWidth = 0;
  let tipHeight = 0;
  let tipRafId = 0;

  function cancelHideTip() {
    if (tipHideTimer) {
      clearTimeout(tipHideTimer);
      tipHideTimer = null;
    }
  }

  function showTip(anchorOrEvt, htmlText, key) {
    cancelHideTip();
    const nextKey = key !== undefined ? key : htmlText;
    if (tip.classList.contains("hidden") || tipActiveKey !== nextKey) {
      tipActiveKey = nextKey;
      tip.innerHTML = htmlText;
      tip.classList.remove("hidden");
      const rect = tip.getBoundingClientRect();
      tipWidth = rect.width;
      tipHeight = rect.height;
    }
    const pad = 14;
    let baseX;
    let baseY;
    if (anchorOrEvt && typeof anchorOrEvt.clientX === "number" && typeof anchorOrEvt.clientY === "number") {
      baseX = anchorOrEvt.clientX;
      baseY = anchorOrEvt.clientY;
    } else if (anchorOrEvt && typeof anchorOrEvt.getBoundingClientRect === "function") {
      const targetRect = anchorOrEvt.getBoundingClientRect();
      baseX = targetRect.left + targetRect.width / 2;
      baseY = targetRect.top + targetRect.height / 2;
    } else {
      baseX = pad;
      baseY = pad;
    }
    let x = baseX + pad;
    let y = baseY + pad;
    if (x + tipWidth > window.innerWidth - 8) x = baseX - tipWidth - pad;
    if (y + tipHeight > window.innerHeight - 8) y = baseY - tipHeight - pad;
    x = Math.max(8, x);
    y = Math.max(8, y);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTip(immediate = false) {
    if (tipRafId) {
      cancelFrame(tipRafId);
      tipRafId = 0;
    }
    cancelHideTip();
    if (immediate) {
      tipActiveKey = null;
      tip.classList.add("hidden");
      return;
    }
    tipHideTimer = setTimeout(() => {
      tipActiveKey = null;
      tip.classList.add("hidden");
      tipHideTimer = null;
    }, 120);
  }

  tip.addEventListener("mouseenter", cancelHideTip);
  tip.addEventListener("mouseleave", () => hideTip(false));
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && !tip.classList.contains("hidden")) {
      hideTip(true);
    }
  });

  function clusterName(id) {
    return id < CAT_SLOTS
      ? t("cluster.name", { num: id + 1 })
      : t("cluster.name_other", { num: id + 1 });
  }

  function drawCatShapeCanvas(ctx, id, cx, cy, r, palette) {
    const slot = id < CAT_SLOTS ? id : -1;
    const fill = slot >= 0 ? palette.cats[slot] : palette.catOther;
    ctx.beginPath();
    switch (slot) {
      case 0:
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        break;
      case 1: {
        const s = r * 1.7;
        ctx.rect(cx - s / 2, cy - s / 2, s, s);
        break;
      }
      case 2: {
        const d = r * 1.25;
        ctx.moveTo(cx, cy - d);
        ctx.lineTo(cx + d, cy);
        ctx.lineTo(cx, cy + d);
        ctx.lineTo(cx - d, cy);
        ctx.closePath();
        break;
      }
      case 3: {
        const h = r * 1.25;
        const w = r * 1.15;
        ctx.moveTo(cx, cy - h);
        ctx.lineTo(cx + w, cy + h * 0.8);
        ctx.lineTo(cx - w, cy + h * 0.8);
        ctx.closePath();
        break;
      }
      case 4: {
        const h = r * 1.25;
        const w = r * 1.15;
        ctx.moveTo(cx - w, cy - h * 0.8);
        ctx.lineTo(cx + w, cy - h * 0.8);
        ctx.lineTo(cx, cy + h);
        ctx.closePath();
        break;
      }
      case 5: {
        const a = r * 1.18;
        const b = r * 0.42;
        ctx.moveTo(cx - b, cy - a);
        ctx.lineTo(cx + b, cy - a);
        ctx.lineTo(cx + b, cy - b);
        ctx.lineTo(cx + a, cy - b);
        ctx.lineTo(cx + a, cy + b);
        ctx.lineTo(cx + b, cy + b);
        ctx.lineTo(cx + b, cy + a);
        ctx.lineTo(cx - b, cy + a);
        ctx.lineTo(cx - b, cy + b);
        ctx.lineTo(cx - a, cy + b);
        ctx.lineTo(cx - a, cy - b);
        ctx.lineTo(cx - b, cy - b);
        ctx.closePath();
        break;
      }
      case 6: {
        const o = r * 1.32;
        const k = r * 0.48;
        ctx.moveTo(cx, cy - o);
        ctx.lineTo(cx + k, cy - k);
        ctx.lineTo(cx + o, cy);
        ctx.lineTo(cx + k, cy + k);
        ctx.lineTo(cx, cy + o);
        ctx.lineTo(cx - k, cy + k);
        ctx.lineTo(cx - o, cy);
        ctx.lineTo(cx - k, cy - k);
        ctx.closePath();
        break;
      }
      case 7: {
        const a = r * 1.15;
        const b = a * 0.866;
        const c = a * 0.5;
        ctx.moveTo(cx, cy - a);
        ctx.lineTo(cx + b, cy - c);
        ctx.lineTo(cx + b, cy + c);
        ctx.lineTo(cx, cy + a);
        ctx.lineTo(cx - b, cy + c);
        ctx.lineTo(cx - b, cy - c);
        ctx.closePath();
        break;
      }
      default: {
        ctx.arc(cx, cy, r * 0.92, 0, Math.PI * 2);
        ctx.fillStyle = palette.dotRing;
        ctx.fill();
        ctx.strokeStyle = fill;
        ctx.lineWidth = 1.8;
        ctx.stroke();
        return;
      }
    }
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = palette.dotRing;
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  function drawClusterSpecialOverlayCanvas(ctx, p, cx, cy, r, palette, isSelected = false) {
    if (p.pick) {
      const d = Math.max(r * 1.95, r + 4);
      ctx.beginPath();
      ctx.moveTo(cx, cy - d);
      ctx.lineTo(cx + d, cy);
      ctx.lineTo(cx, cy + d);
      ctx.lineTo(cx - d, cy);
      ctx.closePath();
      ctx.strokeStyle = palette.warn;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    if (p.rep) {
      const ringR = Math.max(r * 1.85, r + 3.5);
      ctx.beginPath();
      ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
      ctx.strokeStyle = palette.dotRing;
      ctx.lineWidth = 3.2;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
      ctx.strokeStyle = palette.labelStrong;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
    if (isSelected) {
      const selR = Math.max(r * 2.4, r + 6.5);
      ctx.beginPath();
      ctx.arc(cx, cy, selR, 0, Math.PI * 2);
      ctx.strokeStyle = palette.accent;
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }
  }

  function clusterPointRoleBadgesHtml(p) {
    const badges = [];
    if (p.rep || p.is_representative) {
      badges.push(`<span class="member-role-badge is-rep">${escapeHtml(t("cluster.role_rep"))}</span>`);
    }
    if (p.pick || p.is_maxmin_pick) {
      badges.push(`<span class="member-role-badge is-pick">${escapeHtml(t("cluster.role_pick"))}</span>`);
    }
    return badges.join("");
  }

  function hideClusterPointDetail() {
    const detail = $("cluster-point-detail");
    if (!detail) return;
    detail.classList.add("hidden");
    detail.innerHTML = "";
    state.clusterSelectedPointIdx = null;
  }

  function renderClusterPointDetail(p, res) {
    const detail = $("cluster-point-detail");
    if (!detail || !p) return;
    const cLabel = clusterName(p.c);
    const hasCsv = Boolean(res?.output_csv_name);
    const hasSmiles = Boolean(p.smiles);
    const idxAttr = p.index !== undefined && p.index !== null ? ` data-index="${escapeHtml(p.index)}"` : "";
    const smilesHtml = hasSmiles
      ? `<div class="cluster-point-detail-smiles" title="${escapeHtml(p.smiles)}">${escapeHtml(p.smiles)}</div>`
      : `<div class="muted-text" style="font-size:11.5px;">${escapeHtml(t("cluster.point_no_smiles"))}</div>`;
    const openClusterDisabled = hasCsv ? "" : ` disabled aria-disabled="true" title="${escapeHtml(t("cluster.inspect_no_csv_hint"))}"`;
    detail.innerHTML = `
      <div class="cluster-point-detail-head">
        <div class="cluster-point-detail-title">
          ${catSwatchHtml(p.c)}
          <span>${escapeHtml(p.name || "")}</span>
          <span class="muted-text" style="font-weight:400;">· ${escapeHtml(cLabel)}</span>
          ${clusterPointRoleBadgesHtml(p)}
        </div>
        <button type="button" class="btn btn-secondary btn-sm" id="btn-cluster-point-close" aria-label="${escapeHtml(t("cluster.point_close_aria"))}">×</button>
      </div>
      ${smilesHtml}
      <div class="cluster-point-detail-actions">
        ${
          hasSmiles
            ? `<button type="button" class="hit-card-action" data-card-action="search" data-smiles="${escapeHtml(p.smiles)}" data-name="${escapeHtml(p.name || "")}" data-library="${escapeHtml(res?.library || "")}"${idxAttr} title="${escapeHtml(t("handoff.card_search_title"))}">${escapeHtml(t("handoff.card_search"))}</button>
               <button type="button" class="hit-card-action" data-card-action="predict" data-smiles="${escapeHtml(p.smiles)}" data-name="${escapeHtml(p.name || "")}" data-library="${escapeHtml(res?.library || "")}" title="${escapeHtml(t("handoff.card_predict_title"))}">${escapeHtml(t("handoff.card_predict"))}</button>`
            : ""
        }
        <button type="button" class="hit-card-action cluster-inspect-btn" data-inspect-cluster="${p.c}"${openClusterDisabled}>${escapeHtml(t("cluster.point_open_cluster"))}</button>
      </div>`;
    detail.classList.remove("hidden");
  }

  function renderClusterScatter(res, { preserveLegend = false } = {}) {
    const wrap = $("cluster-svg-wrap");
    const pts = res.pca.points || [];
    const w = 460;
    const h = 320;
    const pad = 36;
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const minY = Math.min(...ys);
    const spanX = Math.max(Math.max(...xs) - minX, 1e-6);
    const spanY = Math.max(Math.max(...ys) - minY, 1e-6);
    const mx = (x) => pad + ((x - minX + spanX * 0.06) / (spanX * 1.12)) * (w - pad * 2);
    const my = (y) => h - pad - ((y - minY + spanY * 0.06) / (spanY * 1.12)) * (h - pad * 2);
    const r = pts.length > 800 ? 3.2 : pts.length > 200 ? 4.2 : 5.5;
    const r0 = ((res.pca.explained_ratio?.[0] || 0) * 100).toFixed(1);
    const r1 = ((res.pca.explained_ratio?.[1] || 0) * 100).toFixed(1);

    // Draw regular points first (other -> named), then MaxMin picks, then cluster representatives on top.
    const roleTier = (i) => (pts[i].rep ? 2 : pts[i].pick ? 1 : 0);
    const isOther = (i) => (pts[i].c >= CAT_SLOTS ? 0 : 1);
    const order = pts
      .map((_p, i) => i)
      .sort((a, b) => roleTier(a) - roleTier(b) || isOther(a) - isOther(b));

    let focused = preserveLegend ? state.clusterFocusedLegend : null;
    state.clusterFocusedLegend = focused;
    let selectedPointIdx = null;
    state.clusterSelectedPointIdx = null;
    const matchesLegend = (cid, key) => (key === "other" ? cid >= CAT_SLOTS : String(cid) === key);

    let onLegendChange = null;
    let onSelectionChange = null;
    hideTip(true);
    hideClusterPointDetail();

    const scatterKeyEl = $("cluster-scatter-key");
    if (scatterKeyEl) {
      const hasRep = pts.some((p) => p.rep);
      const hasPick = pts.some((p) => p.pick);
      if (hasRep || hasPick) {
        const items = [];
        if (hasRep) {
          items.push(
            `<span class="cluster-scatter-key-item"><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><circle cx="7" cy="7" r="5.2" fill="none" stroke="currentColor" stroke-width="1.8"></circle><circle cx="7" cy="7" r="2.6" fill="var(--accent)"></circle></svg>${escapeHtml(t("cluster.key_rep"))}</span>`
          );
        }
        if (hasPick) {
          items.push(
            `<span class="cluster-scatter-key-item"><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><polygon points="7,1.2 12.8,7 7,12.8 1.2,7" fill="none" stroke="var(--warn)" stroke-width="1.8"></polygon><circle cx="7" cy="7" r="2.2" fill="var(--warn)"></circle></svg>${escapeHtml(t("cluster.key_pick"))}</span>`
          );
        }
        scatterKeyEl.innerHTML = items.join("");
        scatterKeyEl.classList.remove("hidden");
      } else {
        scatterKeyEl.classList.add("hidden");
        scatterKeyEl.innerHTML = "";
      }
    }

    const formatPointTooltip = (p, cLabel) => {
      const tags = [];
      if (p.rep) tags.push(escapeHtml(t("cluster.role_rep")));
      if (p.pick) tags.push(escapeHtml(t("cluster.role_pick")));
      const roleSuffix = tags.length ? ` · ${tags.join(" / ")}` : "";
      return `<b>${escapeHtml(p.name)}</b><br><small>${escapeHtml(cLabel)}${roleSuffix}</small>`;
    };

    const selectPoint = (idx) => {
      const p = pts[idx];
      if (!p) return;
      selectedPointIdx = idx;
      state.clusterSelectedPointIdx = idx;
      renderClusterPointDetail(p, res);
      if (onSelectionChange) onSelectionChange();
    };

    if (pts.length > CANVAS_MARK_THRESHOLD) {
      const palette = getCanvasChartPalette();
      const coords = pts.map((p) => ({ x: mx(p.x), y: my(p.y) }));
      const spatialIndex = buildPointSpatialIndex(coords, w, h);

      const { ctx } = bindAccessibleCanvasChart(wrap, {
        width: w,
        height: h,
        ariaLabel: t("cluster.scatter_aria"),
        badgeText: t("chart.canvas_pts", { n: pts.length.toLocaleString() }),
        count: pts.length,
        ringMode: "dot",
        getPointBox: (idx) => ({ x: coords[idx].x, y: coords[idx].y, r }),
        hitTest: (lx, ly) =>
          queryPointSpatialIndex(
            spatialIndex,
            lx,
            ly,
            Math.max(9, r + 5),
            focused !== null ? (idx) => matchesLegend(pts[idx].c, focused) : null
          ),
        getLabel: (idx) => {
          const p = pts[idx];
          return `${p.name} · ${clusterName(p.c)}`;
        },
        onActivate: (idx, anchor, label) => {
          const p = pts[idx];
          if (!p) return;
          const cLabel = clusterName(p.c);
          showTip(anchor, formatPointTooltip(p, cLabel), `${idx}:${cLabel}`);
          $("cluster-hover-info").textContent = label;
        },
        onSelect: (idx) => {
          selectPoint(idx);
        },
        onDeactivate: () => {
          hideTip(false);
        },
        onEscape: () => {
          hideTip(true);
        },
      });

      const drawClusterCanvas = () => {
        if (!ctx) return;
        ctx.clearRect(0, 0, w, h);
        drawRoundedRect(ctx, pad, pad / 2, w - pad * 2, h - pad * 1.5, 10);
        ctx.fillStyle = palette.frame;
        ctx.fill();
        ctx.strokeStyle = palette.frameStroke;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = palette.label;
        ctx.font = "11px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`PC1 (${r0}%)`, w / 2, h - 8);
        ctx.save();
        ctx.translate(12, h / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(`PC2 (${r1}%)`, 0, 0);
        ctx.restore();

        const drawPoint = (idx, scale) => {
          const p = pts[idx];
          const ptR = r * scale * (p.rep ? 1.35 : p.pick ? 1.2 : 1);
          drawCatShapeCanvas(ctx, p.c, coords[idx].x, coords[idx].y, ptR, palette);
          if (p.rep || p.pick || idx === selectedPointIdx) {
            drawClusterSpecialOverlayCanvas(ctx, p, coords[idx].x, coords[idx].y, ptR, palette, idx === selectedPointIdx);
          }
        };

        if (focused === null) {
          ctx.globalAlpha = 0.92;
          for (let k = 0; k < order.length; k++) {
            drawPoint(order[k], 1);
          }
        } else {
          ctx.globalAlpha = 0.14;
          for (let k = 0; k < order.length; k++) {
            const idx = order[k];
            if (!matchesLegend(pts[idx].c, focused)) {
              drawPoint(idx, 1);
            }
          }
          ctx.globalAlpha = 1;
          for (let k = 0; k < order.length; k++) {
            const idx = order[k];
            if (matchesLegend(pts[idx].c, focused)) {
              drawPoint(idx, 1.12);
            }
          }
        }
        ctx.globalAlpha = 1;
      };

      drawClusterCanvas();
      onLegendChange = drawClusterCanvas;
      onSelectionChange = drawClusterCanvas;
    } else {
      const f = (v) => v.toFixed(1);
      const dots = order
        .map((i) => {
          const p = pts[i];
          const cx = mx(p.x);
          const cy = my(p.y);
          const extraClasses = `${p.rep ? " is-rep" : ""}${p.pick ? " is-pick" : ""}`;
          const extraAttrs = `data-c="${p.c}" data-i="${i}"${p.rep ? ' data-rep="1"' : ""}${p.pick ? ' data-pick="1"' : ""}`;
          if (!p.rep && !p.pick) {
            return catShapeSvg(p.c, cx, cy, r, `class="scatter-mark" ${extraAttrs}`);
          }
          const ptR = r * (p.rep ? 1.35 : 1.2);
          let overlay = "";
          if (p.pick) {
            const d = Math.max(ptR * 1.9, ptR + 4);
            const poly = `${f(cx)},${f(cy - d)} ${f(cx + d)},${f(cy)} ${f(cx)},${f(cy + d)} ${f(cx - d)},${f(cy)}`;
            overlay += `<polygon points="${poly}" fill="none" stroke="var(--warn)" stroke-width="2" class="scatter-pick-ring"></polygon>`;
          }
          if (p.rep) {
            const ringR = Math.max(ptR * 1.8, ptR + 3.5);
            overlay += `<circle cx="${f(cx)}" cy="${f(cy)}" r="${f(ringR)}" fill="none" stroke="var(--chart-dot-ring)" stroke-width="3.2"></circle>`;
            overlay += `<circle cx="${f(cx)}" cy="${f(cy)}" r="${f(ringR)}" fill="none" stroke="var(--chart-label-strong)" stroke-width="1.8" class="scatter-rep-ring"></circle>`;
          }
          return `<g class="scatter-mark${extraClasses}" ${extraAttrs}>${catShapeSvg(p.c, cx, cy, ptR)}${overlay}</g>`;
        })
        .join("");

      wrap.innerHTML = `
        <svg class="scatter-svg" width="100%" viewBox="0 0 ${w} ${h}">
          <rect x="${pad}" y="${pad / 2}" width="${w - pad * 2}" height="${h - pad * 1.5}" rx="10" class="chart-frame"></rect>
          <text x="${w / 2}" y="${h - 8}" text-anchor="middle" font-size="11" class="chart-label">PC1 (${r0}%)</text>
          <text x="12" y="${h / 2}" text-anchor="middle" transform="rotate(-90 12 ${h / 2})" font-size="11" class="chart-label">PC2 (${r1}%)</text>
          ${dots}
        </svg>`;

      const svg = wrap.querySelector("svg");
      setChartSemantics(svg, t("cluster.scatter_aria"));
      let pendingMove = null;
      const activateClusterMark = (c, evt) => {
        const idx = Number(c.dataset.i);
        const p = pts[idx];
        if (!p) return;
        const label = clusterName(p.c);
        const anchor = evt && typeof evt.clientX === "number" ? evt : c;
        showTip(anchor, formatPointTooltip(p, label), `${idx}:${label}`);
        $("cluster-hover-info").textContent = `${p.name} · ${label}`;
      };
      bindAccessibleChart(svg, svg.querySelectorAll(".scatter-mark"), {
        getLabel: (c) => {
          const p = pts[Number(c.dataset.i)];
          return `${p.name} · ${clusterName(p.c)}`;
        },
        onActivate: (c, _idx, evt) => activateClusterMark(c, evt),
        onSelect: (c) => {
          selectPoint(Number(c.dataset.i));
        },
        onMouseMove: (c, _idx, evt) => {
          pendingMove = { c, clientX: evt.clientX, clientY: evt.clientY };
          if (!tipRafId) {
            tipRafId = scheduleFrame(() => {
              tipRafId = 0;
              if (!pendingMove) return;
              const { c: mark, clientX, clientY } = pendingMove;
              activateClusterMark(mark, { clientX, clientY });
            });
          }
        },
        onDeactivate: () => {
          pendingMove = null;
          hideTip(false);
        },
        onEscape: () => {
          pendingMove = null;
          hideTip(true);
        },
      });
      onLegendChange = () => {
        svg.classList.toggle("focus", focused !== null);
        svg.querySelectorAll(".scatter-mark").forEach((c) => {
          const cid = Number(c.dataset.c);
          c.classList.toggle("on", focused !== null && matchesLegend(cid, focused));
        });
      };
      onSelectionChange = () => {
        svg.querySelectorAll(".scatter-mark").forEach((c) => {
          c.classList.toggle("is-selected", selectedPointIdx !== null && Number(c.dataset.i) === selectedPointIdx);
        });
      };
      if (focused !== null) onLegendChange();
    }

    // Legend: one entry per non-empty cluster, in cluster-id order (colour follows the entity).
    const ids = [...new Set(res.clusters.map((c) => c.id))].sort((a, b) => a - b);
    const sizes = Object.fromEntries(res.clusters.map((c) => [c.id, c.size]));
    const named = ids.filter((id) => id < CAT_SLOTS);
    const otherIds = ids.filter((id) => id >= CAT_SLOTS);
    let legend = named
      .map((id) => `<button type="button" data-c="${id}" aria-pressed="false">${catSwatchHtml(id)}${escapeHtml(t("cluster.name", { num: id + 1 }))} <small class="muted-text">${sizes[id]}</small></button>`)
      .join("");
    if (otherIds.length) {
      const n = otherIds.reduce((s, id) => s + sizes[id], 0);
      legend += `<button type="button" data-c="other" aria-pressed="false">${catSwatchHtml(CAT_SLOTS)}${escapeHtml(t("cluster.legend_other", { count: otherIds.length }))} <small class="muted-text">${n}</small></button>`;
    }
    const legendEl = $("cluster-legend");
    legendEl.innerHTML = legend;
    const syncLegendUi = () => {
      legendEl.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.c === focused));
      syncToggleGroupPressed(legendEl, "button", (x) => x.dataset.c === focused);
      document.querySelectorAll(".cluster-row").forEach((row) => {
        const cid = Number(row.dataset.c);
        row.classList.toggle("hl", focused !== null && matchesLegend(cid, focused));
      });
      const inspectBar = $("cluster-legend-inspect-bar");
      const inspectBtn = $("btn-legend-inspect-cluster");
      const noCsvHint = $("cluster-legend-no-csv-hint");
      if (inspectBar && inspectBtn) {
        if (focused !== null && focused !== "other") {
          const cid = Number(focused);
          const hasCsv = Boolean(res.output_csv_name);
          inspectBtn.dataset.inspectCluster = String(cid);
          inspectBtn.textContent = t("cluster.inspect_legend_btn", {
            cluster: clusterName(cid),
            n: sizes[cid] ?? 0,
          });
          inspectBtn.disabled = !hasCsv;
          inspectBtn.setAttribute("aria-disabled", hasCsv ? "false" : "true");
          if (noCsvHint) noCsvHint.classList.toggle("hidden", hasCsv);
          inspectBar.classList.remove("hidden");
        } else {
          inspectBar.classList.add("hidden");
        }
      }
    };
    syncLegendUi();
    legendEl.querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        const key = b.dataset.c;
        focused = focused === key ? null : key;
        state.clusterFocusedLegend = focused;
        syncLegendUi();
        if (onLegendChange) onLegendChange();
      });
    });
  }

  function getClusterBridgeMolecules(source, { onlySelected = true } = {}) {
    const res = state.lastClusterResult;
    if (!res) return [];
    if (source === "reps") {
      return (res.clusters || [])
        .map((c, idx) => ({ rep: c.representative, idx }))
        .filter(({ rep, idx }) => rep && rep.smiles && (!onlySelected || state.clusterRepsSelected.has(idx)))
        .map(({ rep }) => ({ name: rep.name, smiles: rep.smiles }));
    }
    return (res.picked || [])
      .map((p, idx) => ({ p, idx }))
      .filter(({ p, idx }) => p && p.smiles && (!onlySelected || state.clusterPickedSelected.has(idx)))
      .map(({ p }) => ({ name: p.name, smiles: p.smiles }));
  }

  function updateClusterBridgeBar({ announce = true } = {}) {
    const res = state.lastClusterResult;
    const bar = $("cluster-bridge-bar");
    if (!bar || !res) return;
    const src = state.clusterBridgeSource || "picked";
    const selCount = src === "reps" ? state.clusterRepsSelected.size : state.clusterPickedSelected.size;
    const totalCount = src === "reps" ? state.clusterRepsValidCount : state.clusterPickedValidCount;
    $("cluster-bridge-src-picked").classList.toggle("active", src === "picked");
    $("cluster-bridge-src-reps").classList.toggle("active", src === "reps");
    $("cluster-picks-card")?.classList.toggle("is-bridge-source", src === "picked");
    $("cluster-reps-card")?.classList.toggle("is-bridge-source", src === "reps");
    $("cluster-picks-source-badge")?.classList.toggle("hidden", src !== "picked");
    $("cluster-reps-source-badge")?.classList.toggle("hidden", src !== "reps");
    syncToggleGroupPressed(
      $("cluster-bridge-src-picked").closest(".segmented"),
      "button",
      (btn) => btn.dataset.src === src
    );
    const statusText =
      src === "reps"
        ? t("cluster.bridge_meta_reps_sel", { sel: selCount, total: totalCount })
        : t("cluster.bridge_meta_picked_sel", { sel: selCount, total: totalCount });
    updateBridgeStatus($("cluster-bridge-meta"), statusText, { announce });
    refreshAllSmartNextSteps();
  }

  $("cluster-bridge-src-picked").addEventListener("click", () => {
    state.clusterBridgeSource = "picked";
    updateClusterBridgeBar();
  });
  $("cluster-bridge-src-reps").addEventListener("click", () => {
    state.clusterBridgeSource = "reps";
    updateClusterBridgeBar();
  });

  $("cluster-pick-grid").addEventListener("change", (e) => {
    const cb = e.target.closest(".cluster-pick-check");
    if (!cb) return;
    const idx = Number(cb.dataset.selIdx);
    if (cb.checked) state.clusterPickedSelected.add(idx);
    else state.clusterPickedSelected.delete(idx);
    state.clusterBridgeSource = "picked";
    updateClusterBridgeBar();
  });

  $("cluster-list").addEventListener("change", (e) => {
    const cb = e.target.closest(".cluster-rep-check");
    if (!cb) return;
    const idx = Number(cb.dataset.selIdx);
    if (cb.checked) state.clusterRepsSelected.add(idx);
    else state.clusterRepsSelected.delete(idx);
    state.clusterBridgeSource = "reps";
    updateClusterBridgeBar();
  });

  $("btn-cluster-select-all").addEventListener("click", () => {
    const res = state.lastClusterResult;
    if (!res) return;
    const src = state.clusterBridgeSource || "picked";
    if (src === "reps") {
      state.clusterRepsSelected = new Set(
        (res.clusters || []).map((c, idx) => (c.representative?.smiles ? idx : -1)).filter((i) => i >= 0)
      );
      $("cluster-list").querySelectorAll(".cluster-rep-check").forEach((cb) => {
        cb.checked = true;
      });
    } else {
      state.clusterPickedSelected = new Set(
        (res.picked || []).map((p, idx) => (p?.smiles ? idx : -1)).filter((i) => i >= 0)
      );
      $("cluster-pick-grid").querySelectorAll(".cluster-pick-check").forEach((cb) => {
        cb.checked = true;
      });
    }
    updateClusterBridgeBar();
  });

  $("btn-cluster-clear").addEventListener("click", () => {
    const src = state.clusterBridgeSource || "picked";
    if (src === "reps") {
      state.clusterRepsSelected.clear();
      $("cluster-list").querySelectorAll(".cluster-rep-check").forEach((cb) => {
        cb.checked = false;
      });
    } else {
      state.clusterPickedSelected.clear();
      $("cluster-pick-grid").querySelectorAll(".cluster-pick-check").forEach((cb) => {
        cb.checked = false;
      });
    }
    updateClusterBridgeBar();
  });

  function sendClusterMoleculesTo(target) {
    const src = state.clusterBridgeSource || "picked";
    const molecules = getClusterBridgeMolecules(src, { onlySelected: true });
    if (!molecules.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    handoffToPanel(target, {
      molecules,
      library: target === "predict" ? (state.lastClusterResult?.library || undefined) : undefined,
      prefix:
        target === "encode"
          ? `${state.lastClusterResult?.library || "cluster"}_${src === "reps" ? "reps" : "picks"}`
          : undefined,
      returnTarget: target === "studio" ? "encode" : (target === "wavelens" ? "cluster" : undefined),
    });
  }

  $("btn-cluster-export-csv")?.addEventListener("click", () => {
    const res = state.lastClusterResult;
    const src = state.clusterBridgeSource || "picked";
    const baseName = (res?.output_csv_name || "cluster.csv").replace(/\.csv$/i, "");
    if (src === "reps") {
      const selected = (res?.clusters || []).filter((c, idx) => c.representative?.smiles && state.clusterRepsSelected.has(idx));
      exportRowsToCsv({
        filename: `${baseName}_reps_selected.csv`,
        headers: ["cluster", "size", "share", "mean_similarity", "name", "smiles"],
        rows: selected.map((c) => [
          c.id,
          c.size ?? "",
          c.share ?? "",
          c.mean_similarity ?? "",
          c.representative.name ?? "",
          c.representative.smiles ?? "",
        ]),
      });
    } else {
      const selected = (res?.picked || []).filter((p, idx) => p?.smiles && state.clusterPickedSelected.has(idx));
      exportRowsToCsv({
        filename: `${baseName}_picked_selected.csv`,
        headers: ["rank", "index", "cluster", "name", "smiles"],
        rows: selected.map((p) => [p.rank ?? "", p.index ?? "", p.cluster ?? "", p.name ?? "", p.smiles ?? ""]),
      });
    }
  });

  $("btn-cluster-copy-smiles")?.addEventListener("click", () => {
    const src = state.clusterBridgeSource || "picked";
    const molecules = getClusterBridgeMolecules(src, { onlySelected: true });
    copySmilesList(molecules.map((m) => m.smiles));
  });

  $("btn-cluster-to-predict").addEventListener("click", () => sendClusterMoleculesTo("predict"));
  $("btn-cluster-to-encode").addEventListener("click", () => sendClusterMoleculesTo("encode"));
  $("btn-cluster-to-scaffold").addEventListener("click", () => sendClusterMoleculesTo("scaffold"));
  $("btn-cluster-to-wavelens")?.addEventListener("click", () => sendClusterMoleculesTo("wavelens"));
  $("btn-cluster-to-studio")?.addEventListener("click", () => sendClusterMoleculesTo("studio"));

  const clusterPickPager = createPaginationController({
    barId: "cluster-pick-pagination",
    prevId: "btn-cluster-pick-prev",
    nextId: "btn-cluster-pick-next",
    infoId: "cluster-pick-page-info",
    pageSize: LINKER_CARD_PAGE_SIZE,
    getItems: () => state.lastClusterResult?.picked || [],
    onPageChange: ({ slice, start }) => {
      const res = state.lastClusterResult;
      const gridEl = $("cluster-pick-grid");
      if (!gridEl || !res) return;
      gridEl.innerHTML = slice
        .map((p, offset) => {
          const idx = start + offset;
          return hitCard(p, {
            hideScore: true,
            library: res.library,
            extra: `${catSwatchHtml(p.cluster)} ${escapeHtml(clusterName(p.cluster))}`,
            selectable: Boolean(p?.smiles),
            checkClass: "cluster-pick-check",
            selIdx: idx,
            checked: state.clusterPickedSelected.has(idx),
            checkAria: t("cluster.select_pick_aria", { name: p.name || `#${p.rank}` }),
          });
        })
        .join("");
    },
  });

  function renderClusterResults(res, { preserveSelection = false, resetPage = !preserveSelection, persist = true } = {}) {
    const isSameResult = state.lastClusterResult === res;
    state.lastClusterResult = res;
    if (persist) saveSnapshot("clusterResult", res);
    if (!preserveSelection || !isSameResult) {
      const picked = res.picked || [];
      const clusters = res.clusters || [];
      let pickedValid = 0;
      let repsValid = 0;
      const nextPickedSel = preserveSelection ? null : new Set();
      const nextRepsSel = preserveSelection ? null : new Set();
      for (let idx = 0; idx < picked.length; idx++) {
        if (picked[idx]?.smiles) {
          pickedValid += 1;
          if (nextPickedSel) nextPickedSel.add(idx);
        }
      }
      for (let idx = 0; idx < clusters.length; idx++) {
        if (clusters[idx]?.representative?.smiles) {
          repsValid += 1;
          if (nextRepsSel) nextRepsSel.add(idx);
        }
      }
      state.clusterPickedValidCount = pickedValid;
      state.clusterRepsValidCount = repsValid;
      if (!preserveSelection) {
        closeClusterMemberDrawer();
        hideClusterPointDetail();
        state.clusterPickedSelected = nextPickedSel;
        state.clusterRepsSelected = nextRepsSel;
      }
    }
    if (resetPage) clusterPickPager.reset();
    $("cluster-results").classList.remove("hidden");
    $("res-cl-n").textContent = res.n_molecules < res.library_size ? `${res.n_molecules} / ${res.library_size}` : res.n_molecules;
    $("res-cl-k").textContent = res.clusters.length;
    $("res-cl-sil").textContent = res.silhouette === null ? "n/a" : res.silhouette.toFixed(3);
    $("res-cl-sil").title = res.silhouette === null ? t("cluster.sil_na_title") : t("cluster.sil_ok_title");
    $("res-cl-spread").textContent = res.pick_spread?.min_distance === null ? "-" : res.pick_spread.min_distance.toFixed(3);

    updateClusterBridgeBar({ announce: false });
    renderSmartNextStepBar("cluster", res);
    renderClusterScatter(res);

    const hasCsv = Boolean(res.output_csv_name);
    $("cluster-no-csv-hint")?.classList.toggle("hidden", hasCsv);

    $("cluster-list").innerHTML = res.clusters
      .map((c, idx) => {
        const rep = c.representative;
        const repIdxAttr = rep && rep.index !== undefined && rep.index !== null ? ` data-index="${escapeHtml(rep.index)}"` : "";
        const repChecked = state.clusterRepsSelected.has(idx) ? " checked" : "";
        const repCheckHtml = rep?.smiles
          ? `<div class="cluster-row-select"><input type="checkbox" class="cluster-rep-check" data-sel-idx="${idx}" aria-label="${escapeHtml(t("cluster.select_rep_aria", { name: rep.name || clusterName(c.id) }))}"${repChecked} /></div>`
          : `<div class="cluster-row-select"></div>`;
        const inspectDisabled = hasCsv ? "" : ` disabled aria-disabled="true" title="${escapeHtml(t("cluster.inspect_no_csv_hint"))}"`;
        const inspectBtnHtml = `<button type="button" class="hit-card-action cluster-inspect-btn" data-inspect-cluster="${c.id}" aria-label="${escapeHtml(t("cluster.inspect_members_aria", { cluster: clusterName(c.id), n: c.size }))}"${inspectDisabled}>${escapeHtml(t("cluster.inspect_members_btn", { n: c.size }))}</button>`;
        const repBtnsHtml = rep?.smiles
          ? `<button type="button" class="hit-card-action" data-card-action="search" data-smiles="${escapeHtml(rep.smiles)}" data-name="${escapeHtml(rep.name || "")}" data-library="${escapeHtml(res.library || "")}"${repIdxAttr} title="${escapeHtml(t("handoff.card_search_title"))}">${escapeHtml(t("handoff.card_search"))}</button>
             <button type="button" class="hit-card-action" data-card-action="predict" data-smiles="${escapeHtml(rep.smiles)}" data-name="${escapeHtml(rep.name || "")}" data-library="${escapeHtml(res.library || "")}" title="${escapeHtml(t("handoff.card_predict_title"))}">${escapeHtml(t("handoff.card_predict"))}</button>`
          : "";
        const repActions = `<div class="cluster-row-actions">${inspectBtnHtml}${repBtnsHtml}</div>`;
        return `
          <div class="cluster-row has-select" data-c="${c.id}">
            ${repCheckHtml}
            <div class="paper-plate">${renderMoleculeSvg(rep?.svg, t("a11y.mol_structure", { name: rep?.name || clusterName(c.id) }), "")}</div>
            <div style="min-width:0;">
              <div class="c-head">${catSwatchHtml(c.id)}${escapeHtml(clusterName(c.id))}<span class="muted-text" style="font-weight:400;">${escapeHtml(t("cluster.row_size", { size: c.size, pct: (c.share * 100).toFixed(1) }))}</span></div>
              <div class="c-sub" title="${escapeHtml(rep?.smiles || "")}">${escapeHtml(t("cluster.row_rep", { name: rep?.name || "-", sim: fmtScore(c.mean_similarity) }))}</div>
              <div class="share-bar"><span style="width:${(c.share * 100).toFixed(1)}%;background:${catVar(c.id)}"></span></div>
              ${repActions}
            </div>
          </div>`;
      })
      .join("");

    $("cluster-pick-meta").textContent = t("cluster.pick_meta", {
      n: res.n_picked,
      min: fmtScore(res.pick_spread?.min_distance),
      mean: fmtScore(res.pick_spread?.mean_distance),
    });
    clusterPickPager.render();

    const dl = $("dl-cluster-csv");
    if (res.output_csv_name) {
      dl.href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
      dl.classList.remove("hidden");
    } else {
      dl.classList.add("hidden");
    }
  }

  // -------------------------------------------------------------------------
  // Cluster Member Drawer (lazy paginated fetch from outputs/cluster_*.csv)
  // -------------------------------------------------------------------------
  const clusterMemberDrawer = {
    open: false,
    csvName: null,
    library: "",
    clusterId: null,
    q: "",
    offset: 0,
    limit: 24,
    renderSvg: true,
    total: 0,
    clusterTotal: 0,
    items: [],
    selectAllMode: true,
    selectedKeys: new Set(),
    excludedKeys: new Set(),
    itemsByKey: new Map(),
    reqSeq: 0,
    searchTimer: null,
    returnFocus: null,
    restoreOnClose: true,
    bulkActionBusy: false,
    bulkAbortController: null,
  };

  const CLUSTER_DRAWER_BULK_BUTTON_IDS = [
    "btn-cluster-member-export-csv",
    "btn-cluster-member-copy-smiles",
    "btn-cluster-member-to-predict",
    "btn-cluster-member-to-encode",
    "btn-cluster-member-to-scaffold",
    "btn-cluster-member-to-wavelens",
    "btn-cluster-member-to-studio",
  ];

  function abortClusterDrawerBulkAction() {
    const controller = clusterMemberDrawer.bulkAbortController;
    clusterMemberDrawer.bulkAbortController = null;
    if (controller) {
      controller.abort();
    }
  }

  function clusterMemberKey(item) {
    return `${item.index}:${item.smiles || ""}`;
  }

  function isClusterMemberSelected(item) {
    const key = clusterMemberKey(item);
    return clusterMemberDrawer.selectAllMode
      ? !clusterMemberDrawer.excludedKeys.has(key)
      : clusterMemberDrawer.selectedKeys.has(key);
  }

  function getClusterMemberSelectedCount() {
    if (clusterMemberDrawer.selectAllMode) {
      return Math.max(0, clusterMemberDrawer.total - clusterMemberDrawer.excludedKeys.size);
    }
    return clusterMemberDrawer.selectedKeys.size;
  }

  function updateClusterMemberDrawerBar({ announce = true } = {}) {
    const sel = getClusterMemberSelectedCount();
    const total = clusterMemberDrawer.total;
    updateBridgeStatus(
      $("cluster-member-sel-meta"),
      t("cluster.drawer_sel_meta", { sel, total }),
      { announce }
    );
  }

  function renderClusterMemberDrawerRows() {
    const body = $("cluster-member-drawer-body");
    if (!body) return;
    const { items, renderSvg, library, offset, limit, total } = clusterMemberDrawer;
    if (!items.length) {
      body.innerHTML = `<div class="cluster-member-empty">${escapeHtml(t("cluster.drawer_empty"))}</div>`;
    } else {
      body.innerHTML = items
        .map((item) => {
          const key = clusterMemberKey(item);
          const checked = isClusterMemberSelected(item) ? " checked" : "";
          const svgCol = renderSvg
            ? `<div class="paper-plate">${renderMoleculeSvg(item.svg, t("a11y.mol_structure", { name: item.name }), "")}</div>`
            : "";
          const idxAttr = item.index !== undefined && item.index !== null ? ` data-index="${escapeHtml(item.index)}"` : "";
          const idxTag =
            item.index !== undefined && item.index !== null
              ? `<span class="muted-text" style="font-weight:400;font-size:11px;">${escapeHtml(t("cluster.drawer_mol_index", { idx: item.index + 1 }))}</span>`
              : "";
          return `
            <div class="cluster-member-row${renderSvg ? " has-svg" : ""}">
              <input type="checkbox" class="cluster-member-check" data-member-key="${escapeHtml(key)}" aria-label="${escapeHtml(t("cluster.drawer_select_member_aria", { name: item.name }))}"${checked} />
              ${svgCol}
              <div class="cluster-member-info">
                <div class="cluster-member-head">
                  <span>${escapeHtml(item.name)}</span>
                  ${clusterPointRoleBadgesHtml(item)}
                  ${idxTag}
                </div>
                <div class="cluster-member-smiles" title="${escapeHtml(item.smiles || "")}">${escapeHtml(item.smiles || "")}</div>
              </div>
              <div class="cluster-member-actions">
                <button type="button" class="hit-card-action" data-card-action="search" data-smiles="${escapeHtml(item.smiles || "")}" data-name="${escapeHtml(item.name || "")}" data-library="${escapeHtml(library || "")}"${idxAttr} title="${escapeHtml(t("handoff.card_search_title"))}">${escapeHtml(t("handoff.card_search"))}</button>
                <button type="button" class="hit-card-action" data-card-action="predict" data-smiles="${escapeHtml(item.smiles || "")}" data-name="${escapeHtml(item.name || "")}" data-library="${escapeHtml(library || "")}" title="${escapeHtml(t("handoff.card_predict_title"))}">${escapeHtml(t("handoff.card_predict"))}</button>
              </div>
            </div>`;
        })
        .join("");
    }

    const totalPages = Math.max(1, Math.ceil(total / limit));
    const currentPage = Math.min(totalPages, Math.floor(offset / limit) + 1);
    const pageInfo = $("cluster-member-page-info");
    if (pageInfo) {
      pageInfo.textContent = t("cluster.drawer_page_info", {
        page: currentPage,
        pages: totalPages,
        total,
      });
    }
    const prevBtn = $("btn-cluster-member-prev");
    const nextBtn = $("btn-cluster-member-next");
    const closeBtn = $("btn-cluster-member-close");
    const drawerEl = $("cluster-member-drawer");
    const disablePrev = offset <= 0;
    const disableNext = offset + items.length >= total;
    if (prevBtn && !disablePrev) {
      ZaoFocus.setControlDisabled(prevBtn, false, { container: drawerEl });
    }
    if (nextBtn && !disableNext) {
      ZaoFocus.setControlDisabled(nextBtn, false, { container: drawerEl });
    }
    if (prevBtn && disablePrev) {
      ZaoFocus.setControlDisabled(prevBtn, true, {
        fallbacks: [!disableNext ? nextBtn : null, closeBtn].filter(Boolean),
        container: drawerEl,
      });
    }
    if (nextBtn && disableNext) {
      ZaoFocus.setControlDisabled(nextBtn, true, {
        fallbacks: [!disablePrev ? prevBtn : null, closeBtn].filter(Boolean),
        container: drawerEl,
      });
    }
  }

  async function fetchClusterMembersPage({ resetSelection = false } = {}) {
    const body = $("cluster-member-drawer-body");
    if (!body || !clusterMemberDrawer.csvName || clusterMemberDrawer.clusterId === null) return;
    const seq = ++clusterMemberDrawer.reqSeq;
    abortClusterDrawerBulkAction();
    body.innerHTML = `<div class="cluster-member-empty">${escapeHtml(t("cluster.drawer_loading"))}</div>`;

    const params = new URLSearchParams({
      csv_name: clusterMemberDrawer.csvName,
      cluster_id: String(clusterMemberDrawer.clusterId),
      q: clusterMemberDrawer.q,
      offset: String(clusterMemberDrawer.offset),
      limit: String(clusterMemberDrawer.limit),
      render_svg: clusterMemberDrawer.renderSvg ? "true" : "false",
    });

    try {
      const data = await apiJson(`/api/cluster/members?${params.toString()}`);
      if (seq !== clusterMemberDrawer.reqSeq) return;
      clusterMemberDrawer.items = data.items || [];
      clusterMemberDrawer.total = Number(data.total ?? clusterMemberDrawer.items.length);
      clusterMemberDrawer.clusterTotal = Number(data.cluster_total ?? clusterMemberDrawer.total);
      clusterMemberDrawer.items.forEach((item) => {
        clusterMemberDrawer.itemsByKey.set(clusterMemberKey(item), item);
      });
      if (resetSelection) {
        clusterMemberDrawer.selectAllMode = true;
        clusterMemberDrawer.selectedKeys.clear();
        clusterMemberDrawer.excludedKeys.clear();
      }
      const titleEl = $("cluster-member-drawer-title");
      if (titleEl) {
        titleEl.innerHTML = `${catSwatchHtml(clusterMemberDrawer.clusterId)} ${escapeHtml(
          t("cluster.drawer_title", {
            cluster: clusterName(clusterMemberDrawer.clusterId),
            total: clusterMemberDrawer.clusterTotal,
          })
        )}`;
      }
      renderClusterMemberDrawerRows();
      updateClusterMemberDrawerBar({ announce: false });
    } catch (err) {
      if (seq !== clusterMemberDrawer.reqSeq) return;
      body.innerHTML = `<div class="cluster-member-empty">${escapeHtml(
        t("cluster.drawer_error", { msg: err?.message || String(err) })
      )}</div>`;
    }
  }

  function cleanupClusterMemberDrawerState() {
    if (clusterMemberDrawer.open) {
      clusterMemberDrawer.open = false;
      clearTimeout(clusterMemberDrawer.searchTimer);
      clusterMemberDrawer.reqSeq += 1;
      abortClusterDrawerBulkAction();
    }
    syncToastHost();
  }

  function handleClusterMemberDrawerClose() {
    cleanupClusterMemberDrawerState();
    const prev = clusterMemberDrawer.returnFocus;
    const shouldRestore = clusterMemberDrawer.restoreOnClose;
    clusterMemberDrawer.returnFocus = null;
    clusterMemberDrawer.restoreOnClose = true;
    if (!shouldRestore) return;
    if (prev && prev.isConnected && isElementVisibleForFocus(prev)) {
      ZaoFocus.focusProgrammatic(prev);
      return;
    }
    const firstInspect = Array.from($("cluster-list")?.querySelectorAll("[data-inspect-cluster]") || []).find(
      isElementVisibleForFocus
    );
    if (firstInspect) {
      ZaoFocus.focusProgrammatic(firstInspect);
      return;
    }
    const legendInspect = $("btn-legend-inspect-cluster");
    if (isElementVisibleForFocus(legendInspect)) {
      ZaoFocus.focusProgrammatic(legendInspect);
      return;
    }
    const panel = $("panel-cluster");
    if (panel) {
      ZaoFocus.focusProgrammatic(panel);
    }
  }

  function openClusterMemberDrawer(clusterId) {
    const res = state.lastClusterResult;
    const drawer = $("cluster-member-drawer");
    if (!drawer || drawer.open || drawer.hasAttribute("open") || !res || !res.output_csv_name) return;
    clusterMemberDrawer.returnFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    clusterMemberDrawer.restoreOnClose = true;
    clusterMemberDrawer.open = true;
    clusterMemberDrawer.csvName = res.output_csv_name;
    clusterMemberDrawer.library = res.library || "";
    clusterMemberDrawer.clusterId = Number(clusterId);
    clusterMemberDrawer.q = "";
    clusterMemberDrawer.offset = 0;
    clusterMemberDrawer.renderSvg = Boolean($("cluster-member-svg-toggle")?.checked ?? true);
    clusterMemberDrawer.items = [];
    clusterMemberDrawer.total = 0;
    clusterMemberDrawer.clusterTotal = 0;
    clusterMemberDrawer.selectAllMode = true;
    clusterMemberDrawer.selectedKeys.clear();
    clusterMemberDrawer.excludedKeys.clear();
    clusterMemberDrawer.itemsByKey.clear();

    const searchInput = $("cluster-member-search");
    if (searchInput) searchInput.value = "";
    const titleEl = $("cluster-member-drawer-title");
    if (titleEl) {
      titleEl.innerHTML = `${catSwatchHtml(clusterMemberDrawer.clusterId)} ${escapeHtml(
        clusterName(clusterMemberDrawer.clusterId)
      )}`;
    }
    if (typeof drawer.showModal === "function") {
      drawer.showModal();
    } else {
      drawer.setAttribute("open", "");
    }
    $("btn-cluster-member-close")?.focus();
    fetchClusterMembersPage({ resetSelection: true });
  }

  function closeClusterMemberDrawer(opts) {
    const drawer = $("cluster-member-drawer");
    if (!drawer || (!drawer.open && !drawer.hasAttribute("open"))) return;
    const restoreFocus =
      opts && typeof opts === "object" && "restoreFocus" in opts ? Boolean(opts.restoreFocus) : true;
    clusterMemberDrawer.restoreOnClose = restoreFocus;
    if (typeof drawer.close === "function") {
      drawer.close();
      cleanupClusterMemberDrawerState();
    } else {
      drawer.removeAttribute("open");
      handleClusterMemberDrawerClose();
    }
  }

  const CLUSTER_BULK_FETCH_CONCURRENCY = 4;

  function getCachedSelectedClusterMembers() {
    const selectedCount = getClusterMemberSelectedCount();
    if (selectedCount <= 0) return [];
    if (!clusterMemberDrawer.selectAllMode) {
      const cached = [];
      let allCached = true;
      clusterMemberDrawer.selectedKeys.forEach((key) => {
        const item = clusterMemberDrawer.itemsByKey.get(key);
        if (item) cached.push(item);
        else allCached = false;
      });
      if (allCached) return cached;
    } else if (clusterMemberDrawer.offset === 0 && clusterMemberDrawer.items.length >= clusterMemberDrawer.total) {
      return clusterMemberDrawer.items.filter((item) => !clusterMemberDrawer.excludedKeys.has(clusterMemberKey(item)));
    }
    return null;
  }

  async function resolveSelectedClusterMembers({ signal } = {}) {
    const cached = getCachedSelectedClusterMembers();
    if (cached !== null) return cached;

    // A close, page change or new query invalidates pending multi-page actions.
    const seq = clusterMemberDrawer.reqSeq;
    const batchLimit = 5000;
    const knownTotal = Math.max(0, Number(clusterMemberDrawer.total) || 0);
    const pageCount = Math.max(1, Math.ceil(knownTotal / batchLimit));
    const offsets = Array.from({ length: pageCount }, (_, idx) => idx * batchLimit);
    const pageResults = new Array(pageCount);

    const internalController = typeof AbortController === "function" ? new AbortController() : null;
    const onExternalAbort = () => {
      internalController?.abort();
    };
    if (signal) {
      if (signal.aborted) {
        internalController?.abort();
        return null;
      }
      signal.addEventListener("abort", onExternalAbort, { once: true });
    }
    const effectiveSignal = internalController ? internalController.signal : signal;

    const fetchPage = async (offset) => {
      const params = new URLSearchParams({
        csv_name: clusterMemberDrawer.csvName,
        cluster_id: String(clusterMemberDrawer.clusterId),
        q: clusterMemberDrawer.q,
        offset: String(offset),
        limit: String(batchLimit),
        render_svg: "false",
      });
      return apiJson(
        `/api/cluster/members?${params.toString()}`,
        effectiveSignal ? { signal: effectiveSignal } : undefined
      );
    };

    try {
      let nextTaskIdx = 0;
      let firstError = null;
      const workerCount = Math.min(CLUSTER_BULK_FETCH_CONCURRENCY, offsets.length);
      const workers = Array.from({ length: workerCount }, async () => {
        while (true) {
          if (firstError || signal?.aborted || seq !== clusterMemberDrawer.reqSeq) return;
          const idx = nextTaskIdx++;
          if (idx >= offsets.length) return;
          try {
            const data = await fetchPage(offsets[idx]);
            if (signal?.aborted || seq !== clusterMemberDrawer.reqSeq) return;
            pageResults[idx] = data;
          } catch (err) {
            if (!firstError) {
              firstError = err;
              internalController?.abort();
            }
            return;
          }
        }
      });
      await Promise.all(workers);

      if (signal?.aborted) {
        if (firstError && isAbortError(firstError)) throw firstError;
        return null;
      }
      if (firstError) throw firstError;
      if (seq !== clusterMemberDrawer.reqSeq) return null;

      const allItems = [];
      let lastData = null;
      for (let i = 0; i < pageResults.length; i += 1) {
        const data = pageResults[i];
        if (!data) continue;
        lastData = data;
        const pageItems = data.items || [];
        allItems.push(...pageItems);
        if (!data.has_more || !pageItems.length) break;
      }

      while (lastData && lastData.has_more && (lastData.items || []).length > 0) {
        if (signal?.aborted || seq !== clusterMemberDrawer.reqSeq) return null;
        const data = await fetchPage(allItems.length);
        if (signal?.aborted || seq !== clusterMemberDrawer.reqSeq) return null;
        const pageItems = data.items || [];
        allItems.push(...pageItems);
        lastData = data;
        if (!data.has_more || !pageItems.length) break;
      }

      return allItems.filter((item) => isClusterMemberSelected(item));
    } finally {
      if (signal) {
        signal.removeEventListener("abort", onExternalAbort);
      }
    }
  }

  async function runClusterDrawerBulkAction(controlEl, actionFn, options = {}) {
    if (clusterMemberDrawer.bulkActionBusy) return undefined;
    clusterMemberDrawer.bulkActionBusy = true;
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    clusterMemberDrawer.bulkAbortController = controller;
    if (controlEl) {
      setControlBusy(controlEl, true, options);
    }
    const siblingStates = [];
    CLUSTER_DRAWER_BULK_BUTTON_IDS.forEach((id) => {
      const btn = $(id);
      if (!btn || btn === controlEl) return;
      siblingStates.push({ btn, prevDisabled: Boolean(btn.disabled) });
      btn.disabled = true;
    });
    try {
      return await actionFn({ signal: controller ? controller.signal : undefined });
    } catch (err) {
      if (isAbortError(err)) {
        showToast(t("cluster.drawer_bulk_aborted"), "info");
        return undefined;
      }
      showToast(err?.message || String(err), "error");
      return undefined;
    } finally {
      if (clusterMemberDrawer.bulkAbortController === controller) {
        clusterMemberDrawer.bulkAbortController = null;
      }
      clusterMemberDrawer.bulkActionBusy = false;
      if (controlEl) {
        setControlBusy(controlEl, false);
      }
      siblingStates.forEach(({ btn, prevDisabled }) => {
        btn.disabled = prevDisabled;
      });
    }
  }

  async function sendClusterDrawerMembersTo(target, controlEl = null) {
    const selectedCount = getClusterMemberSelectedCount();
    if (selectedCount <= 0) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    if (target === "studio" && selectedCount > STUDIO_BATCH_LIMIT) {
      showToast(
        t("handoff.toast_studio_limit", { n: selectedCount, limit: STUDIO_BATCH_LIMIT }),
        "error"
      );
      return;
    }
    return runClusterDrawerBulkAction(controlEl, async ({ signal }) => {
      const selected = await resolveSelectedClusterMembers({ signal });
      if (!selected) {
        showToast(t("cluster.drawer_bulk_aborted"), "info");
        return;
      }
      const molecules = selected.filter((m) => m.smiles).map((m) => ({ name: m.name, smiles: m.smiles }));
      if (!molecules.length) {
        showToast(t("handoff.toast_none_selected"), "error");
        return;
      }
      if (target === "studio") {
        if (molecules.length > STUDIO_BATCH_LIMIT) {
          showToast(
            t("handoff.toast_studio_limit", { n: molecules.length, limit: STUDIO_BATCH_LIMIT }),
            "error"
          );
          return;
        }
        closeClusterMemberDrawer({ restoreFocus: false });
        await handoffToPanel("studio", {
          molecules,
          returnTarget: "encode",
        });
        return;
      }
      closeClusterMemberDrawer({ restoreFocus: false });
      handoffToPanel(target, {
        molecules,
        library: target === "predict" ? clusterMemberDrawer.library || undefined : undefined,
        prefix:
          target === "encode"
            ? `${clusterMemberDrawer.library || "cluster"}_c${clusterMemberDrawer.clusterId + 1}`
            : undefined,
        returnTarget: target === "wavelens" ? "cluster" : undefined,
      });
    });
  }

  function handleInspectClusterClick(e) {
    const btn = e.target.closest("[data-inspect-cluster]");
    if (!btn || btn.disabled) return;
    openClusterMemberDrawer(Number(btn.dataset.inspectCluster));
  }

  $("cluster-list")?.addEventListener("click", handleInspectClusterClick);
  $("cluster-legend-inspect-bar")?.addEventListener("click", handleInspectClusterClick);
  $("cluster-point-detail")?.addEventListener("click", (e) => {
    if (e.target.closest("#btn-cluster-point-close")) {
      hideClusterPointDetail();
      return;
    }
    handleInspectClusterClick(e);
    handleMoleculeCardAction(e);
  });

  $("cluster-member-drawer-body")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-card-action]");
    if (!btn) return;
    closeClusterMemberDrawer({ restoreFocus: false });
    handleMoleculeCardAction(e);
  });

  $("cluster-member-drawer-body")?.addEventListener("change", (e) => {
    const cb = e.target.closest(".cluster-member-check");
    if (!cb) return;
    const key = cb.dataset.memberKey;
    if (!key) return;
    if (clusterMemberDrawer.selectAllMode) {
      if (cb.checked) clusterMemberDrawer.excludedKeys.delete(key);
      else clusterMemberDrawer.excludedKeys.add(key);
    } else {
      if (cb.checked) clusterMemberDrawer.selectedKeys.add(key);
      else clusterMemberDrawer.selectedKeys.delete(key);
    }
    updateClusterMemberDrawerBar();
  });

  $("btn-cluster-member-select-all")?.addEventListener("click", () => {
    clusterMemberDrawer.selectAllMode = true;
    clusterMemberDrawer.selectedKeys.clear();
    clusterMemberDrawer.excludedKeys.clear();
    $("cluster-member-drawer-body")?.querySelectorAll(".cluster-member-check").forEach((cb) => {
      cb.checked = true;
    });
    updateClusterMemberDrawerBar();
  });

  $("btn-cluster-member-clear")?.addEventListener("click", () => {
    clusterMemberDrawer.selectAllMode = false;
    clusterMemberDrawer.selectedKeys.clear();
    clusterMemberDrawer.excludedKeys.clear();
    $("cluster-member-drawer-body")?.querySelectorAll(".cluster-member-check").forEach((cb) => {
      cb.checked = false;
    });
    updateClusterMemberDrawerBar();
  });

  $("cluster-member-search")?.addEventListener("input", (e) => {
    const nextQ = e.target.value || "";
    if (clusterMemberDrawer.searchTimer) clearTimeout(clusterMemberDrawer.searchTimer);
    clusterMemberDrawer.searchTimer = setTimeout(() => {
      clusterMemberDrawer.q = nextQ;
      clusterMemberDrawer.offset = 0;
      fetchClusterMembersPage({ resetSelection: true });
    }, 220);
  });

  $("cluster-member-svg-toggle")?.addEventListener("change", (e) => {
    clusterMemberDrawer.renderSvg = Boolean(e.target.checked);
    fetchClusterMembersPage({ resetSelection: false });
  });

  $("btn-cluster-member-prev")?.addEventListener("click", () => {
    if (clusterMemberDrawer.offset <= 0) return;
    clusterMemberDrawer.offset = Math.max(0, clusterMemberDrawer.offset - clusterMemberDrawer.limit);
    fetchClusterMembersPage({ resetSelection: false });
  });

  $("btn-cluster-member-next")?.addEventListener("click", () => {
    if (clusterMemberDrawer.offset + clusterMemberDrawer.items.length >= clusterMemberDrawer.total) return;
    clusterMemberDrawer.offset += clusterMemberDrawer.limit;
    fetchClusterMembersPage({ resetSelection: false });
  });

  $("btn-cluster-member-export-csv")?.addEventListener("click", (e) => {
    const selectedCount = getClusterMemberSelectedCount();
    if (selectedCount <= 0) {
      showToast(t("handoff.toast_none_selected"), "error");
      return;
    }
    const baseName = (clusterMemberDrawer.csvName || "cluster.csv").replace(/\.csv$/i, "");
    const filename = `${baseName}_c${clusterMemberDrawer.clusterId + 1}_members.csv`;
    const cached = getCachedSelectedClusterMembers();
    if (cached !== null) {
      if (!cached.length) {
        showToast(t("handoff.toast_none_selected"), "error");
        return;
      }
      exportRowsToCsv({
        filename,
        headers: ["name", "smiles", "cluster", "is_representative", "is_maxmin_pick", "library_index"],
        rows: cached.map((m) => [
          m.name ?? "",
          m.smiles ?? "",
          m.cluster ?? clusterMemberDrawer.clusterId,
          m.is_representative ? 1 : 0,
          m.is_maxmin_pick ? 1 : 0,
          m.index ?? "",
        ]),
      });
      return;
    }

    runClusterDrawerBulkAction(e.currentTarget, async ({ signal }) => {
      const seq = clusterMemberDrawer.reqSeq;
      const res = await fetch("/api/cluster/members/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          csv_name: clusterMemberDrawer.csvName,
          cluster_id: clusterMemberDrawer.clusterId,
          q: clusterMemberDrawer.q,
          select_all: clusterMemberDrawer.selectAllMode,
          selected_keys: clusterMemberDrawer.selectAllMode ? [] : Array.from(clusterMemberDrawer.selectedKeys),
          excluded_keys: clusterMemberDrawer.selectAllMode ? Array.from(clusterMemberDrawer.excludedKeys) : [],
        }),
        signal,
      });
      if (signal?.aborted || seq !== clusterMemberDrawer.reqSeq) {
        showToast(t("cluster.drawer_bulk_aborted"), "info");
        return;
      }
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        const err = new Error(errData.detail || errData.error || `HTTP ${res.status}`);
        err.status = res.status;
        throw err;
      }
      const blob = await res.blob();
      if (signal?.aborted || seq !== clusterMemberDrawer.reqSeq) {
        showToast(t("cluster.drawer_bulk_aborted"), "info");
        return;
      }
      triggerBlobDownload(blob, filename);
      showToast(t("export.csv_done", { n: selectedCount, file: filename }), "success");
    });
  });

  $("btn-cluster-member-copy-smiles")?.addEventListener("click", (e) =>
    runClusterDrawerBulkAction(e.currentTarget, async ({ signal }) => {
      const selected = await resolveSelectedClusterMembers({ signal });
      if (!selected) {
        showToast(t("cluster.drawer_bulk_aborted"), "info");
        return;
      }
      const smilesList = selected.map((m) => m.smiles).filter(Boolean);
      if (!smilesList.length) {
        showToast(t("handoff.toast_none_selected"), "error");
        return;
      }
      const copied = await copySmilesList(smilesList);
      if (!copied) {
        showToast(t("cluster.drawer_copy_retry_notice", { n: smilesList.length }), "error", {
          actionLabel: t("cluster.drawer_copy_retry_btn"),
          onAction: () => {
            copySmilesList(smilesList);
          },
        });
      }
    })
  );

  $("btn-cluster-member-to-predict")?.addEventListener("click", (e) =>
    sendClusterDrawerMembersTo("predict", e.currentTarget)
  );
  $("btn-cluster-member-to-encode")?.addEventListener("click", (e) =>
    sendClusterDrawerMembersTo("encode", e.currentTarget)
  );
  $("btn-cluster-member-to-scaffold")?.addEventListener("click", (e) =>
    sendClusterDrawerMembersTo("scaffold", e.currentTarget)
  );
  $("btn-cluster-member-to-wavelens")?.addEventListener("click", (e) =>
    sendClusterDrawerMembersTo("wavelens", e.currentTarget)
  );
  $("btn-cluster-member-to-studio")?.addEventListener("click", (e) =>
    sendClusterDrawerMembersTo("studio", e.currentTarget)
  );

  $("btn-cluster-member-close")?.addEventListener("click", closeClusterMemberDrawer);
  $("cluster-member-drawer")?.addEventListener("close", handleClusterMemberDrawerClose);
  $("cluster-member-drawer")?.addEventListener("click", (e) => {
    if (e.target === $("cluster-member-drawer")) closeClusterMemberDrawer();
  });

  function attachClusterJob(jobId, initialJob = null) {
    const btn = $("btn-run-cluster");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    clearJobRecoveryBanner("cluster");
    $("cluster-progress-card").classList.remove("hidden");
    pollJob(jobId, {
      slot: "cluster",
      logEl: $("cluster-log-box"),
      badgeEl: $("cluster-status-badge"),
      cancelBtn: $("btn-cancel-cluster"),
      progressMetaEl: $("cluster-progress-meta"),
      progressBarEl: $("cluster-progress-bar"),
      progressTextEl: $("cluster-progress-text"),
      doneLabel: t("common.complete"),
      initialJob,
      onStatus: (status, job) => {
        state.lastClusterStatus = status;
        state.lastClusterQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        setControlBusy(btn, false);
        clearJobRecoveryBanner("cluster");
        state.lastClusterStatus = "done";
        if (isChainBoundToJob("cluster", jobId)) {
          completeWorkflowChain({
            target: "cluster",
            jobId,
            artifactName: res?.output_csv_name || res?.library || "",
          });
        }
        renderClusterResults(res);
        showToast(t("cluster.toast_done", { k: res.clusters.length, picked: res.n_picked }));
      },
      onError: (msg, info) => {
        setControlBusy(btn, false);
        const cancelled = Boolean(info && info.cancelled);
        state.lastClusterStatus = cancelled ? "cancelled" : "error";
        const failedJob = info?.job || (jobId ? { job_id: jobId } : null);
        if (cancelled) {
          clearJobRecoveryBanner("cluster");
          if (isChainBoundToJob("cluster", jobId)) {
            clearWorkflowChain();
          }
          showToast(msg, "info");
        } else {
          const toastOpts = showJobRecoveryBanner("cluster", msg, failedJob);
          if (isChainBoundToJob("cluster", jobId)) {
            pauseWorkflowChain(msg || t("common.job_failed"), { job: failedJob });
          }
          showToast(msg, "error", toastOpts);
        }
      },
    });
  }

  $("btn-cancel-cluster").addEventListener("click", () => cancelJob(activeJobIds.cluster, $("btn-cancel-cluster")));

  async function submitClusterJob({ fromChain = false, chainId = null } = {}) {
    if (fromChain && !isChainActive(chainId)) return null;
    if (isSlotBusy("cluster")) {
      if (fromChain) {
        const msg = t("chain.slot_busy_paused", { slot: chainStepLabel("cluster") });
        pauseWorkflowChain(msg, { i18nKey: "chain.slot_busy_paused", i18nVars: { slotKey: "chain.step_cluster" } });
        showToast(msg, "error");
      }
      return null;
    }
    const library = $("cluster-library").value;
    if (!library) {
      setFieldError($("cluster-library"), t("cluster.toast_no_lib"), {
        i18nKey: "cluster.toast_no_lib",
      });
      return null;
    }
    clearFieldError($("cluster-library"));
    const btn = $("btn-run-cluster");
    setControlBusy(btn, true, { busyKey: "pending.running" });
    if (fromChain && isChainActive(chainId)) {
      state.workflowChain.pendingSubmission = true;
      saveWorkflowChainSnapshot();
    }
    state.lastClusterStatus = "queued";
    $("cluster-progress-card").classList.remove("hidden");
    applyJobBadge($("cluster-status-badge"), "queued", 0);
    $("cluster-log-box").textContent = t("common.loading");
    try {
      const { job_id } = await apiJson("/api/cluster", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          library,
          k: Number($("cluster-k").value) || 6,
          pick_count: Number($("cluster-pick").value) || 12,
          seed: Number($("cluster-seed").value) || 0,
          max_molecules: Number($("cluster-max").value) || 4000,
        }),
      });
      refreshQueue();
      if (fromChain) {
        if (isChainActive(chainId) && state.workflowChain.waitingForSlot === "cluster") {
          state.workflowChain.activeJobId = job_id;
          state.workflowChain.pendingSubmission = false;
          saveWorkflowChainSnapshot();
          attachClusterJob(job_id);
          return job_id;
        }
        attachClusterJob(job_id);
        cancelJob(job_id);
        return null;
      }
      attachClusterJob(job_id);
      return job_id;
    } catch (err) {
      return handleJobSubmitFailure("cluster", err, { btn, fromChain, chainId });
    }
  }

  $("btn-run-cluster").addEventListener("click", () => submitClusterJob());

  // ---------------------------------------------------------------------------
  // Tab: Queue & history
  // ---------------------------------------------------------------------------

  const KIND_KEYS = ["encode", "train", "predict", "search", "cluster", "egmof_generate", "egmof_cif", "scaffold", "quantum"];
  function kindLabel(k) {
    return KIND_KEYS.includes(k) ? t(`history.kind_${k}`) : tx(k);
  }
  function statusBadge(status) {
    if (status === "done") return ["badge-ok", t("common.success")];
    if (status === "error") return ["badge-err", t("common.failed")];
    if (status === "cancelled") return ["badge-warn", t("common.cancelled")];
    return ["badge-muted", status];
  }
  state.historyKind = "";

  function fmtDuration(sec) {
    if (sec === null || sec === undefined) return "-";
    if (sec < 60) return `${sec.toFixed(1)} s`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return m < 60 ? `${m}m ${s}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
  }

  function attachJobByKind(kind, jobId, initialJob = null, opts = {}) {
    const slot = normalizeJobSlot(kind);
    if (slot === "quantum") return sendLens({ kind: "wl-job", job: jobId, showLogs: Boolean(opts.showLogs) });
    if (slot === "encode") return attachEncodeJob(jobId, initialJob);
    if (slot === "train") return attachTrainJob(jobId, initialJob);
    if (slot === "predict") return attachPredictJob(jobId, initialJob);
    if (slot === "search") return attachSearchJob(jobId, initialJob);
    if (slot === "cluster") return attachClusterJob(jobId, initialJob);
    if (slot === "egmof_generate") return attachEgmofGenJob(jobId, initialJob);
    if (slot === "egmof_cif") return attachEgmofCifJob(jobId, initialJob);
  }

  function jobKindToLogElements(kind) {
    const slot = normalizeJobSlot(kind);
    const map = {
      encode: { wrapEl: $("encode-progress-card"), logEl: $("encode-log-box") },
      train: { wrapEl: $("train-progress-wrap"), logEl: $("train-log-box") },
      predict: { wrapEl: $("pred-progress-wrap"), logEl: $("pred-log-box") },
      search: { wrapEl: $("search-progress-card"), logEl: $("search-log-box") },
      cluster: { wrapEl: $("cluster-progress-card"), logEl: $("cluster-log-box") },
      egmof_generate: { wrapEl: $("egmof-gen-progress-wrap"), logEl: $("egmof-gen-log-box") },
      egmof_cif: { wrapEl: $("egmof-cif-progress-wrap"), logEl: $("egmof-cif-log-box") },
    };
    return map[slot] || { wrapEl: null, logEl: null };
  }

  function closeQueueInspectLogCard() {
    queueInspectLogRunner.abort();
    const card = $("queue-inspect-log-card");
    if (card) {
      card.classList.add("hidden");
      card.dataset.jobId = "";
      card.dataset.logText = "";
    }
  }

  async function inspectQueueJobLogReadOnly(jobId, kind) {
    const card = $("queue-inspect-log-card");
    const titleEl = $("queue-inspect-log-title");
    const box = $("queue-inspect-log-box");
    if (!card || !box) return;
    card.dataset.jobId = jobId;
    card.dataset.logText = "";
    if (titleEl) {
      titleEl.textContent = t("queue.inspect_readonly_title", { id: jobId, kind: kindLabel(kind) });
    }
    box.textContent = t("common.loading");
    box.setAttribute("aria-busy", "true");
    card.classList.remove("hidden");
    try {
      const outcome = await queueInspectLogRunner.run(({ signal }) =>
        apiJson(`/api/jobs/${encodeURIComponent(jobId)}`, { signal })
      );
      if (outcome.stale || card.dataset.jobId !== jobId) return;
      const lines = Array.isArray(outcome.result?.logs) ? outcome.result.logs : [];
      const text = lines.length ? lines.join("\n") : t("common.log_empty");
      box.textContent = text;
      card.dataset.logText = lines.length ? text : "";
      box.scrollTop = box.scrollHeight;
    } catch (err) {
      if (isAbortError(err) || card.dataset.jobId !== jobId) return;
      const msg = t("queue.log_fetch_failed", { msg: err?.message || t("common.job_failed") });
      box.textContent = msg;
      showToast(msg, "error");
    } finally {
      if (!queueInspectLogRunner.isPending()) {
        box.setAttribute("aria-busy", "false");
      }
    }
  }

  async function inspectQueueJobLog(jobId, kind) {
    const slot = normalizeJobSlot(kind);
    const slotOwnedByOther = Boolean(slot && activePollers[slot] && activePollers[slot].jobId !== jobId);
    if (slotOwnedByOther) {
      await inspectQueueJobLogReadOnly(jobId, kind);
      return;
    }
    const tabBtnId = jobKindToTabBtnId(kind);
    activateTab(tabBtnId, { focusTarget: "panel" });
    if (slot === "quantum") {
      sendLens({ kind: "wl-job", job: jobId, showLogs: true });
      return;
    }
    if (!activePollers[slot] || activePollers[slot].jobId !== jobId) {
      const { wrapEl, logEl } = jobKindToLogElements(kind);
      if (wrapEl) wrapEl.classList.remove("hidden");
      if (logEl) {
        logEl.textContent = t("common.loading");
        logEl.setAttribute("aria-busy", "true");
      }
      try {
        const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (slot && activePollers[slot] && activePollers[slot].jobId !== jobId) {
          await inspectQueueJobLogReadOnly(jobId, job.kind || kind);
          return;
        }
        attachJobByKind(job.kind || kind, jobId, job);
      } catch (err) {
        if (!isAbortError(err)) {
          const msg = t("queue.log_fetch_failed", { msg: err?.message || t("common.job_failed") });
          if (logEl) logEl.textContent = msg;
          showToast(msg, "error");
        }
      } finally {
        if (logEl) logEl.setAttribute("aria-busy", "false");
      }
    }
  }

  async function loadQueueRunningLog(jobId, { showLoading = false } = {}) {
    if (queueLogRunner.isPending()) return;
    const initialBox = $("queue-running-log-box");
    if (initialBox) {
      const curText = initialBox.textContent.trim();
      if (showLoading || !curText || curText === t("common.log_empty")) {
        initialBox.textContent = t("common.loading");
      }
      initialBox.setAttribute("aria-busy", "true");
    }
    try {
      const outcome = await queueLogRunner.run(({ signal }) =>
        apiJson(`/api/jobs/${encodeURIComponent(jobId)}`, { signal })
      );
      if (outcome.stale || state.queueLogOpenJobId !== jobId) return;
      const box = $("queue-running-log-box");
      if (box) {
        const lines = outcome.result.logs || [];
        const text = lines.length ? lines.join("\n") : t("common.log_empty");
        if (box.textContent !== text) {
          const atBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 2;
          box.textContent = text;
          if (atBottom) box.scrollTop = box.scrollHeight;
        }
      }
    } catch (err) {
      if (isAbortError(err) || state.queueLogOpenJobId !== jobId) return;
      const errMsg = t("queue.log_fetch_failed", { msg: err?.message || t("common.job_failed") });
      const box = $("queue-running-log-box");
      if (box) {
        box.textContent = errMsg;
      }
      ZAO_ANNOUNCE.alert(errMsg);
    } finally {
      const box = $("queue-running-log-box");
      if (box && !queueLogRunner.isPending()) {
        box.setAttribute("aria-busy", "false");
      }
    }
  }

  function renderQueueHeader(snap) {
    const background = snap.background || [];
    const waiting = snap.queued.length;
    const active = snap.active_total ?? snap.total;
    const pill = $("btn-queue-pill");
    pill.classList.toggle("busy", active > 0);
    setDynamicText(
      $("queue-pill-text"),
      snap.running
        ? tx(snap.running.label)
        : background.length ? t("history.background_title") : t("queue.idle")
    );
    const others = waiting + background.length;
    $("queue-pill-count").textContent = snap.running && others ? `+${others}` : String(active);
    $("queue-progress").classList.toggle("active", active > 0);
    const badge = $("nav-queue-badge");
    badge.textContent = String(active);
    badge.classList.toggle("hidden", active === 0);
  }

  function updateQueueLiveDetails(snap) {
    if (snap.running) {
      const prog = snap.running.progress || {};
      const status = snap.running.job_status || "running";
      const pct = Math.max(0, Math.min(100, Number(prog.percent) || 0));
      const indeterminate = !prog.total && pct <= 0;
      const caption = formatProgressCaption(prog, status) || t("common.running");
      const fill = $("queue-now-fill");
      if (fill) {
        fill.classList.toggle("indeterminate", indeterminate);
        fill.style.width = `${pct}%`;
        setProgressAria(fill, {
          percent: pct,
          indeterminate,
          valuetext: caption,
          label: t("a11y.progress_queue"),
        });
      }
      $("queue-now-caption").textContent = caption;
      $("queue-now-time").textContent = fmtDuration(snap.running.running_sec);
      if (state.queueLogOpenJobId === snap.running.job_id) loadQueueRunningLog(snap.running.job_id);
    }
    $("queue-list").querySelectorAll(".qi-waiting").forEach((el, idx) => {
      el.textContent = t("history.waited", { dur: fmtDuration(snap.queued[idx].waiting_sec) });
    });
    $("queue-background-list").querySelectorAll(".qi-background-status").forEach((el, idx) => {
      const job = snap.background[idx];
      el.textContent = formatProgressCaption(job.progress, job.job_status) || t("common.running");
    });
  }

  function renderQueue(snap, options = {}) {
    state.lastQueue = snap;
    renderQueueHeader(snap);
    const busy = Boolean(snap.running);
    const waiting = snap.queued.length;
    const nextCancelSig = JSON.stringify([
      snap.running ? [snap.running.job_id, snap.running.job_status, snap.running.cancellable] : null,
      (snap.queued || []).map((j) => [j.job_id, j.job_status, j.cancellable]),
      (snap.background || []).map((j) => [j.job_id, j.job_status, j.cancellable]),
    ]);
    const prevCancelSig = state.lastQueueCancelSig ?? "[null,[],[]]";
    state.lastQueueCancelSig = nextCancelSig;
    if (nextCancelSig !== prevCancelSig && commandPalette.dialog?.open) {
      renderCommandPaletteList({ preserveSelection: true });
    }

    const historyPanel = $("panel-history");
    if (!historyPanel || !historyPanel.classList.contains("active")) return;

    const background = snap.background || [];
    const stableJob = (job) => [job.job_id, job.kind, job.label, job.job_status, job.cancellable, job.position];
    const queueSig = JSON.stringify([
      snap.running && stableJob(snap.running), snap.queued.map(stableJob), background.map(stableJob),
    ]);
    if (queueSig === state.domSigs.queuePanel && !options.forceStatusUpdate) {
      updateQueueLiveDetails(snap);
      return;
    }

    setDynamicText($("queue-meta"), busy ? t("history.queue_busy", { waiting }) : t("history.idle"));
    const now = $("queue-now");
    now.classList.toggle("busy", busy);
    const statusEl = $("queue-now-status");
    const timeEl = $("queue-now-time");
    const metaEl = $("queue-now-meta");
    const detailsEl = $("queue-now-details");
    const nextNowKey = busy ? `job:${snap.running.job_id}:${snap.running.job_status || "running"}` : "idle";
    const currentJobId = snap.running?.job_id;
    if (state.queueLogOpenJobId && state.queueLogOpenJobId !== currentJobId) {
      state.queueLogOpenJobId = null;
      queueLogRunner.abort();
    }

    if (busy) {
      const r = snap.running;
      const isCancelling = r.job_status === "cancelling";
      const logOpen = state.queueLogOpenJobId === r.job_id;
      const logText = logOpen ? $("queue-running-log-box")?.textContent : "";
      const statusEyebrow = isCancelling
        ? `${t("common.cancelling")} · ${kindLabel(r.kind)}`
        : `${t("history.now_running")} · ${kindLabel(r.kind)}`;

      if (statusEl && (nextNowKey !== state.lastQueueNowKey || options.forceStatusUpdate)) {
        state.lastQueueNowKey = nextNowKey;
        statusEl.innerHTML = `
          <div class="qn-status-label">
            <span class="qn-dot"></span>
            <span class="eyebrow">${escapeHtml(statusEyebrow)}</span>
          </div>
          <span class="qn-title">${escapeHtml(tx(r.label))}</span>`;
      }
      if (timeEl) {
        timeEl.classList.remove("hidden");
      }
      if (metaEl) {
        metaEl.className = "qn-job-id";
        metaEl.textContent = t("history.job_id", { id: r.job_id });
      }
      if (detailsEl) {
        detailsEl.classList.remove("hidden");
        detailsEl.innerHTML = `
          <div class="job-progress-wrap" style="margin-bottom: 0;">
            <div class="job-progress-track">
              <div class="job-progress-fill" id="queue-now-fill" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-label="${escapeHtml(t("a11y.progress_queue"))}"></div>
            </div>
            <div class="job-progress-caption" id="queue-now-caption"></div>
          </div>
          <div class="qn-actions">
            <button type="button" class="qn-log-toggle" id="btn-queue-toggle-log" aria-controls="queue-running-log-box" aria-expanded="${logOpen}">
              <span aria-hidden="true">${logOpen ? "▴" : "▾"}</span>
              <span>${escapeHtml(logOpen ? t("common.hide_log") : t("common.inspect_log"))}</span>
            </button>
            <div class="qn-actions-group">
              <button type="button" class="btn btn-secondary btn-sm" id="btn-queue-copy-log">${escapeHtml(t("history.copy_logs"))}</button>
              <button type="button" class="btn btn-secondary btn-sm" id="btn-queue-jump-panel">${escapeHtml(t("queue.jump_to_panel"))}</button>
              ${
                r.cancellable !== false
                  ? `<button type="button" class="btn btn-danger-outline btn-sm" id="btn-queue-cancel-running" ${isCancelling || pendingCancellations.has(r.job_id) ? "disabled" : ""}>${escapeHtml(isCancelling ? t("common.cancelling") : t("common.cancel_job"))}</button>`
                  : ""
              }
            </div>
          </div>
          <pre id="queue-running-log-box" class="qn-log-box${logOpen ? "" : " hidden"}" tabindex="0">${escapeHtml(logText || t("common.log_empty"))}</pre>
        `;

        const toggleBtn = $("btn-queue-toggle-log");
        if (toggleBtn) {
          toggleBtn.addEventListener("click", () => {
            const open = state.queueLogOpenJobId !== r.job_id;
            state.queueLogOpenJobId = open ? r.job_id : null;
            toggleBtn.setAttribute("aria-expanded", String(open));
            toggleBtn.firstElementChild.textContent = open ? "▴" : "▾";
            toggleBtn.lastElementChild.textContent = t(open ? "common.hide_log" : "common.inspect_log");
            $("queue-running-log-box").classList.toggle("hidden", !open);
            if (open) loadQueueRunningLog(r.job_id, { showLoading: true });
            else queueLogRunner.abort();
          });
        }
        const copyLogBtn = $("btn-queue-copy-log");
        if (copyLogBtn) {
          copyLogBtn.addEventListener("click", () =>
            runPendingAction(
              copyLogBtn,
              async () => {
                let text = "";
                const box = $("queue-running-log-box");
                const cur = box ? box.textContent.trim() : "";
                if (cur && cur !== t("common.log_empty") && cur !== t("common.loading")) {
                  text = box.textContent;
                } else {
                  try {
                    const job = await apiJson(`/api/jobs/${encodeURIComponent(r.job_id)}`);
                    const lines = Array.isArray(job?.logs) ? job.logs : [];
                    text = lines.join("\n");
                    if (box && lines.length) {
                      box.textContent = text;
                    }
                  } catch (err) {
                    if (!isAbortError(err)) {
                      showToast(t("queue.log_fetch_failed", { msg: err?.message || t("common.job_failed") }), "error");
                    }
                    return;
                  }
                }
                if (!text) {
                  showToast(t("common.log_empty"), "info");
                  return;
                }
                const ok = await copyTextToClipboard(text);
                showToast(t(ok ? "history.logs_copied" : "export.copy_failed"), ok ? "success" : "error");
              },
              { busyKey: "pending.loading", idleKey: "history.copy_logs" }
            )
          );
        }
        const jumpPanelBtn = $("btn-queue-jump-panel");
        if (jumpPanelBtn) {
          jumpPanelBtn.addEventListener("click", () => {
            const tabBtnId = jobKindToTabBtnId(r.kind);
            activateTab(tabBtnId, { focusTarget: "panel" });
          });
        }
        const cancelRunBtn = $("btn-queue-cancel-running");
        if (cancelRunBtn) {
          cancelRunBtn.addEventListener("click", () => cancelJob(r.job_id, cancelRunBtn));
        }
      }
    } else {
      state.queueLogOpenJobId = null;
      if (statusEl && (nextNowKey !== state.lastQueueNowKey || options.forceStatusUpdate)) {
        state.lastQueueNowKey = nextNowKey;
        statusEl.innerHTML = `<span class="eyebrow">${escapeHtml(t("history.now_running"))}</span><span class="qn-title">${escapeHtml(t("history.idle"))}</span>`;
      }
      if (timeEl) {
        timeEl.textContent = "";
        timeEl.classList.add("hidden");
      }
      if (metaEl) {
        metaEl.className = "muted-text";
        metaEl.textContent = t("history.now_idle_hint");
      }
      if (detailsEl) {
        detailsEl.classList.add("hidden");
        detailsEl.innerHTML = "";
      }
    }

    const listEl = $("queue-list");
    listEl.innerHTML = waiting
      ? snap.queued
          .map(
            (q) => `
            <div class="queue-item">
              <div class="qi-main">
                <span class="qi-pos">#${q.position}</span>
                <div class="qi-info">
                  <span class="qi-title">${escapeHtml(tx(q.label))} <span class="muted-text">· ${escapeHtml(kindLabel(q.kind))}</span></span>
                  <span class="qi-meta qi-waiting"></span>
                </div>
              </div>
              <div class="qi-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-queue-inspect="${escapeHtml(q.job_id)}" data-queue-kind="${escapeHtml(q.kind)}">${escapeHtml(t("common.log_short"))}</button>
                ${
                  q.cancellable !== false
                    ? `<button type="button" class="btn btn-danger-outline btn-sm" data-queue-cancel="${escapeHtml(q.job_id)}" ${pendingCancellations.has(q.job_id) ? "disabled" : ""}>${escapeHtml(t("common.cancel"))}</button>`
                    : ""
                }
              </div>
            </div>`
          )
          .join("")
      : `<div class="empty-state">${escapeHtml(t("history.queue_empty"))}</div>`;
    const backgroundList = $("queue-background-list");
    $("queue-background").classList.toggle("hidden", background.length === 0);
    backgroundList.innerHTML = background.map((job) => `
      <div class="queue-item">
        <div class="qi-main">
          <div class="qi-info">
            <span class="qi-title">${escapeHtml(tx(job.label))} <span class="muted-text">· ${escapeHtml(kindLabel(job.kind))}</span></span>
            <span class="qi-meta qi-background-status"></span>
          </div>
        </div>
        <div class="qi-actions">
          <button type="button" class="btn btn-secondary btn-sm" data-queue-inspect="${escapeHtml(job.job_id)}" data-queue-kind="${escapeHtml(job.kind)}">${escapeHtml(t("common.log_short"))}</button>
          ${job.cancellable !== false ? `<button type="button" class="btn btn-danger-outline btn-sm" data-queue-cancel="${escapeHtml(job.job_id)}" ${job.job_status === "cancelling" || pendingCancellations.has(job.job_id) ? "disabled" : ""}>${escapeHtml(t(job.job_status === "cancelling" ? "common.cancelling" : "common.cancel"))}</button>` : ""}
        </div>
      </div>`).join("");
    state.domSigs.queuePanel = queueSig;
    updateQueueLiveDetails(snap);

    historyPanel.querySelectorAll("[data-queue-cancel]").forEach((btn) =>
      btn.addEventListener("click", () => cancelJob(btn.dataset.queueCancel, btn))
    );
    historyPanel.querySelectorAll("[data-queue-inspect]").forEach((btn) =>
      btn.addEventListener("click", () => inspectQueueJobLog(btn.dataset.queueInspect, btn.dataset.queueKind))
    );
  }

  async function refreshQueue() {
    if (state.queueTimer !== null) {
      clearTimeout(state.queueTimer);
      state.queueTimer = null;
    }
    if (state.isShutdown || document.hidden) return;
    let outcome;
    try {
      outcome = await queueRunner.run(({ signal }) => apiJson("/api/queue", { signal }));
    } catch {
      scheduleQueuePoll(false);
      return;
    }
    if (outcome.stale) return;
    const snap = outcome.result;
    renderQueue(snap);
    const active = snap.active_total ?? snap.total;

    // A job just left the queue → the history probably has a new row and outputs may have changed.
    if (state.lastQueueTotal !== undefined && active < state.lastQueueTotal) {
      markPaletteCachesStale();
      if ($("panel-history").classList.contains("active")) {
        loadHistory();
      }
    }
    state.lastQueueTotal = active;
    scheduleQueuePoll(active > 0);
  }

  state.historyOffset = 0;
  state.historyLimit = 50;
  state.historyQuery = "";
  state.historyTotal = 0;
  state.historySelected = new Map();
  let historyCompareReturnFocus = null;
  let historyCompareRestoreOnClose = true;

  function recordHasReplay(rec) {
    if (!rec || typeof rec !== "object") return false;
    return Boolean(rec.has_replay) || Boolean(rec.replay && typeof rec.replay === "object" && Object.keys(rec.replay).length);
  }

  function historyItem(rec, batchCounts = null) {
    const [cls, label] = statusBadge(rec.status);
    const batchId = rec.params?.batch_id ? String(rec.params.batch_id) : "";
    const batchLabel = rec.params?.batch_label ? String(rec.params.batch_label) : batchId;
    const batchCount = batchId && batchCounts ? batchCounts.get(batchId) || 1 : 0;
    const batchBadge = batchId
      ? `<span class="badge badge-batch" data-batch-id="${escapeHtml(batchId)}" title="${escapeHtml(batchId)}">${escapeHtml(t("history.batch_badge", { label: batchLabel, n: batchCount }))}</span>`
      : "";
    const summary = Object.entries(rec.summary || {})
      .map(([k, v]) => `<span><b>${escapeHtml(tx(k))}</b>${escapeHtml(formatCompareValue(v, k))}</span>`)
      .join("");
    const params = Object.entries(rec.params || {})
      .map(([k, v]) => `<dt>${escapeHtml(tx(k))}</dt><dd>${escapeHtml(typeof v === "object" ? JSON.stringify(v) : tx(v))}</dd>`)
      .join("");
    const files = (rec.outputs || [])
      .map((o) => `<a class="btn btn-secondary btn-sm" href="/api/download/${encodeURIComponent(o.folder)}/${encodeURIComponent(o.name)}" download>${escapeHtml(o.name)}</a>`)
      .join("");
    const hasReplay = recordHasReplay(rec);
    const canViewResult = rec.status === "done";
    const canViewLogs = Boolean(rec.has_logs) || rec.status === "error" || rec.status === "cancelled";
    const viewResultBtn = canViewResult
      ? `<button type="button" class="btn btn-secondary btn-sm" data-view-result="${escapeHtml(rec.job_id)}">${escapeHtml(t("history.view_results"))}</button>`
      : "";
    const viewLogsBtn = canViewLogs
      ? `<button type="button" class="btn btn-secondary btn-sm" data-view-logs="${escapeHtml(rec.job_id)}" aria-expanded="false">${escapeHtml(t("history.view_logs"))}</button>`
      : "";
    const batchBtns =
      batchId && rec.kind === "quantum"
        ? `<button type="button" class="btn btn-secondary btn-sm" data-select-batch="${escapeHtml(batchId)}">${escapeHtml(t("history.batch_select", { n: batchCount }))}</button>
           <button type="button" class="btn btn-secondary btn-sm" data-replay-batch="${escapeHtml(rec.job_id)}" data-batch-id="${escapeHtml(batchId)}">${escapeHtml(t("history.batch_replay", { n: batchCount }))}</button>`
        : "";
    const replayBtns = hasReplay
      ? `<button type="button" class="btn btn-secondary btn-sm" data-replay-load="${escapeHtml(rec.job_id)}">${escapeHtml(t("history.replay_load"))}</button>
         <button type="button" class="btn btn-primary btn-sm" data-replay-run="${escapeHtml(rec.job_id)}">${escapeHtml(t("history.replay_run"))}</button>`
      : "";
    const logsPanel = canViewLogs
      ? `<div class="history-logs-panel hidden" data-logs-panel="${escapeHtml(rec.job_id)}">
              <div class="history-logs-head">
                <span class="eyebrow">${escapeHtml(t("history.logs_hdr"))}</span>
                <button type="button" class="btn btn-secondary btn-sm hidden" data-copy-logs="${escapeHtml(rec.job_id)}">${escapeHtml(t("history.copy_logs"))}</button>
              </div>
              <pre class="history-log-pre" tabindex="0"></pre>
            </div>`
      : "";
    const checked = state.historySelected.has(rec.job_id) ? " checked" : "";
    return `
      <div class="history-item" data-id="${escapeHtml(rec.job_id)}"${batchId ? ` data-batch-id="${escapeHtml(batchId)}"` : ""}>
        <input type="checkbox" class="history-select-cb" data-select-id="${escapeHtml(rec.job_id)}" data-select-kind="${escapeHtml(rec.kind || "")}" aria-label="${escapeHtml(t("history.select_run_aria", { id: rec.job_id }))}"${checked} />
        <details class="history-details">
          <summary>
            <span class="h-time">${escapeHtml(rec.finished_text || "")}</span>
            <span class="h-kind">${escapeHtml(kindLabel(rec.kind || rec.kind_label))}</span>
            <span><span class="badge ${cls}">${escapeHtml(label)}</span></span>
            <span class="h-summary">${batchBadge}${summary || (!batchBadge ? '<span class="muted-text">—</span>' : "")}</span>
            <span class="h-dur">${fmtDuration(rec.duration_sec)}</span>
          </summary>
          <div class="history-body">
            <div>
              <div class="eyebrow" style="margin-top:12px;">${escapeHtml(t("history.params_hdr"))}</div>
              <dl class="kv-list">${params || "<dt>—</dt><dd></dd>"}<dt>${escapeHtml(t("history.engine"))}</dt><dd>${escapeHtml(engineLabel(rec.engine || "-"))}</dd><dt>${escapeHtml(t("history.task_id"))}</dt><dd>${escapeHtml(rec.job_id)}</dd></dl>
            </div>
            <div>
              <div class="eyebrow" style="margin-top:12px;">${escapeHtml(t("history.outputs_hdr"))}</div>
              <div class="file-links">${files || `<span class="muted-text">${escapeHtml(t("history.no_outputs"))}</span>`}</div>
              <div class="history-actions">
                ${viewResultBtn}
                ${viewLogsBtn}
                ${batchBtns}
                ${replayBtns}
                <button type="button" class="btn btn-danger-outline btn-sm" data-del="${escapeHtml(rec.job_id)}">${escapeHtml(t("history.delete_one"))}</button>
              </div>
            </div>
            ${rec.error ? `<div class="history-err">${escapeHtml(rec.error)}</div>` : ""}
            ${logsPanel}
          </div>
        </details>
      </div>`;
  }

  async function reopenHistoryResult(rec) {
    if (!rec || !rec.job_id) return;
    let payload;
    try {
      payload = await apiJson(`/api/history/${encodeURIComponent(rec.job_id)}/result`);
    } catch (err) {
      if (!isAbortError(err)) {
        showToast(t("history.toast_reopen_failed", { msg: err?.message || t("common.job_failed") }), "error");
      }
      return;
    }
    const kind = payload.kind || rec.kind;
    const res = payload.result;
    if (!res || typeof res !== "object") {
      showToast(t("history.toast_reopen_failed", { msg: t("common.job_failed") }), "error");
      return;
    }
    if (kind === "egmof_generate") {
      const hasMofs = Array.isArray(res.mofs) && res.mofs.length > 0;
      const hasLinkers = Array.isArray(res.linkers) && res.linkers.length > 0;
      if (!hasMofs && !hasLinkers) {
        showToast(t("history.toast_reopen_failed", { msg: t("history.reopen_incomplete") }), "error");
        return;
      }
    } else if (kind === "egmof_cif") {
      if (!res.zip_filename) {
        showToast(t("history.toast_reopen_failed", { msg: t("history.reopen_incomplete") }), "error");
        return;
      }
    }
    const missingFiles = Array.isArray(payload.missing_files) ? payload.missing_files.filter(Boolean) : [];
    const tabBtnId = jobKindToTabBtnId(kind);
    activateTab(tabBtnId, { focusTarget: "panel" });
    const targetPanel = document.querySelector(".tab-panel.active");
    if (targetPanel) {
      const prevBanner = targetPanel.querySelector(".history-missing-banner");
      if (prevBanner) prevBanner.remove();
      if (missingFiles.length) {
        const banner = document.createElement("div");
        banner.className = "history-missing-banner";
        banner.setAttribute("role", "status");
        banner.innerHTML = `<span>${escapeHtml(t("history.missing_files_banner", { files: missingFiles.join(", ") }))}</span><button type="button" class="btn btn-secondary btn-sm">${escapeHtml(t("common.close"))}</button>`;
        banner.querySelector("button")?.addEventListener("click", () => banner.remove());
        const header = targetPanel.querySelector(".panel-header");
        if (header && header.nextSibling) {
          targetPanel.insertBefore(banner, header.nextSibling);
        } else {
          targetPanel.prepend(banner);
        }
      }
    }
    if (kind === "quantum") {
      const ack = await sendLensResultWithAck({ kind: "wl-result", job: rec.job_id, result: res });
      if (!ack.ok) {
        const errMsg = ack.error || t("common.job_failed");
        const toastMsg = t("history.toast_reopen_failed", { msg: errMsg });
        showToast(toastMsg, "error");
        ZAO_ANNOUNCE.alert(toastMsg);
        return;
      }
    } else if (kind === "encode") {
      renderEncodeResults(res, { resetPage: true, refreshLibraries: false });
    } else if (kind === "train") {
      renderTrainResults(res);
    } else if (kind === "predict") {
      renderPredictResults(res);
      const predCard = $("card-predict");
      if (predCard && typeof predCard.scrollIntoView === "function") {
        predCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    } else if (kind === "scaffold") {
      renderScaffoldResults(res);
    } else if (kind === "search") {
      renderSearchResults(res);
    } else if (kind === "cluster") {
      renderClusterResults(res);
    } else if (kind === "egmof_generate") {
      if (Array.isArray(res.raw_mofs)) {
        $("egmof-mof-input").value = formatMofTextarea(res.raw_mofs);
      }
      renderEgmofExtraction(res, res.metrics || null, res.mof_csv_name || null);
    } else if (kind === "egmof_cif") {
      if (res.zip_filename) {
        const mofResultsEl = $("egmof-mof-results");
        if (mofResultsEl) mofResultsEl.classList.remove("hidden");
        const dlLink = $("dl-egmof-cif-zip");
        if (dlLink) {
          dlLink.href = `/api/download/outputs/${encodeURIComponent(res.zip_filename)}`;
          dlLink.classList.remove("hidden");
          if (typeof dlLink.scrollIntoView === "function") {
            dlLink.scrollIntoView({ behavior: "smooth", block: "nearest" });
          }
        }
      }
    }
    if (missingFiles.length) {
      const msg = t("history.toast_reopened_missing", { panel: kindLabel(kind) });
      showToast(msg, "info");
      ZAO_ANNOUNCE.status(msg);
    } else {
      showToast(t("history.toast_reopened", { panel: kindLabel(kind) }));
    }
  }

  function updateHistoryCompareBar() {
    const bar = $("history-compare-bar");
    if (!bar) return;
    const selected = Array.from(state.historySelected.values());
    if (!selected.length) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    const kinds = new Set(selected.map((r) => r.kind));
    const sameKind = kinds.size === 1;
    const canCompare = selected.length >= 2 && sameKind;
    $("history-compare-count").textContent = t("history.compare_selected", { n: selected.length });
    const hintEl = $("history-compare-hint");
    if (!sameKind) {
      hintEl.textContent = t("history.compare_mixed_kind");
    } else if (selected.length < 2) {
      hintEl.textContent = t("history.compare_need_two");
    } else {
      hintEl.textContent = kindLabel(selected[0].kind);
    }
    const btn = $("btn-history-compare");
    btn.textContent = t("history.compare_btn", { n: selected.length });
    btn.disabled = !canCompare;
  }

  function parseNumericValue(v) {
    if (typeof v === "number" && Number.isFinite(v)) return v;
    if (typeof v === "string") {
      const m = v.trim().match(/^(-?\d+(?:\.\d+)?)/);
      if (m) {
        const parsed = Number(m[1]);
        if (Number.isFinite(parsed)) return parsed;
      }
    }
    return null;
  }

  const COMPARE_METRIC_UNITS = {
    energy: "Ha",
    homo_ev: "eV",
    lumo_ev: "eV",
    gap_ev: "eV",
  };

  function getCompareMetricUnit(metricKey) {
    const raw = String(metricKey || "").trim();
    const lower = raw.toLowerCase();
    return COMPARE_METRIC_UNITS[raw] || COMPARE_METRIC_UNITS[lower] || "";
  }

  function formatCompareValue(v, metricKey = "") {
    if (v === null || v === undefined || v === "") return "—";
    if (typeof v === "object") return JSON.stringify(v);
    const unit = getCompareMetricUnit(metricKey);
    if (unit && typeof v === "number" && Number.isFinite(v)) {
      return `${Number(v.toFixed(4))} ${unit}`;
    }
    return String(tx(v));
  }

  const COMPARE_HIGHER_BETTER = new Set([
    "r2",
    "accuracy",
    "f1_weighted",
    "f1_macro",
    "roc_auc",
    "roc_auc_ovr",
    "roc_auc_ovo",
    "roc_auc_ovr_weighted",
    "roc_auc_ovo_weighted",
    "average_precision",
    "最高相似度",
    "轮廓系数",
    "gap_ev",
  ]);

  const COMPARE_LOWER_BETTER = new Set([
    "duration_sec",
    "耗时",
    "峰值显存",
    "rmse",
    "mae",
    "loss",
    "mse",
    "energy",
    "s2",
  ]);

  function getCompareMetricPolarity(metricKey) {
    const raw = String(metricKey || "").trim();
    const lower = raw.toLowerCase();
    if (COMPARE_HIGHER_BETTER.has(raw) || COMPARE_HIGHER_BETTER.has(lower)) return "higher";
    if (COMPARE_LOWER_BETTER.has(raw) || COMPARE_LOWER_BETTER.has(lower)) return "lower";
    return "neutral";
  }

  function formatCompareDeltaText(baseVal, curVal, metricKey) {
    const a = parseNumericValue(baseVal);
    const b = parseNumericValue(curVal);
    if (a === null || b === null) return null;
    const diff = b - a;
    if (Math.abs(diff) < 1e-9) return null;
    const sign = diff > 0 ? "+" : "";
    const polarity = getCompareMetricPolarity(metricKey);
    let cls = "neutral";
    if (polarity === "higher") {
      cls = diff > 0 ? "better" : "worse";
    } else if (polarity === "lower") {
      cls = diff < 0 ? "better" : "worse";
    }
    const unit = getCompareMetricUnit(metricKey);
    const text = `${sign}${Number(diff.toFixed(4))}${unit ? ` ${unit}` : ""}`;
    return { cls, text };
  }

  function formatCompareDelta(baseVal, curVal, metricKey) {
    const info = formatCompareDeltaText(baseVal, curVal, metricKey);
    if (!info) return "";
    return `<span class="compare-delta ${info.cls}">${escapeHtml(info.text)}</span>`;
  }

  function getHistoryRecordDisplayName(rec) {
    if (!rec || typeof rec !== "object") return "";
    const s = rec.summary || {};
    const p = rec.params || {};
    const candidates = [
      s.name,
      p.name,
      s["模型"],
      p.model_name,
      p["模型"],
      s["库"],
      p.library,
      p["库"],
      p.save_prefix,
      p["前缀"],
      p.source_csv,
      s["查询"],
      p.query_label,
      p.batch_label,
    ];
    for (const c of candidates) {
      if (c !== null && c !== undefined && String(c).trim()) {
        return String(tx(c)).trim();
      }
    }
    return kindLabel(rec.kind || rec.kind_label) || rec.job_id || "";
  }

  function buildHistoryCompareModel() {
    const runs = Array.from(state.historySelected.values());
    const kinds = new Set(runs.map((r) => r.kind));
    if (runs.length < 2 || kinds.size !== 1) return null;
    const diffOnly = Boolean($("history-compare-diff-only")?.checked);
    const metaKeys = ["status", "engine", "duration_sec"];
    const metaGetters = (r, k) => {
      if (k === "status") return statusBadge(r.status)[1];
      if (k === "engine") return engineLabel(r.engine || "-");
      if (k === "duration_sec") return r.duration_sec !== null && r.duration_sec !== undefined ? `${r.duration_sec} s` : "—";
      return r[k];
    };
    const metricKeySet = new Set();
    runs.forEach((r) => Object.keys(r.summary || {}).forEach((k) => metricKeySet.add(k)));
    const paramKeySet = new Set();
    runs.forEach((r) => Object.keys(r.params || {}).forEach((k) => paramKeySet.add(k)));
    const sections = [
      { title: t("history.compare_sec_meta"), keys: metaKeys, getVal: metaGetters, showDelta: true },
      { title: t("history.compare_sec_metrics"), keys: Array.from(metricKeySet), getVal: (r, k) => r.summary?.[k], showDelta: true },
      { title: t("history.compare_sec_params"), keys: Array.from(paramKeySet), getVal: (r, k) => r.params?.[k], showDelta: false },
    ].map((sec) => {
      const rows = [];
      for (const key of sec.keys) {
        const rawVals = runs.map((r) => sec.getVal(r, key));
        const strVals = rawVals.map((v) => formatCompareValue(v, key));
        const hasDiff = new Set(strVals).size > 1;
        if (diffOnly && !hasDiff) continue;
        const deltas = rawVals.map((val, idx) =>
          sec.showDelta && idx > 0 ? formatCompareDeltaText(rawVals[0], val, key) : null
        );
        rows.push({ key, label: String(tx(key)), rawVals, strVals, deltas, hasDiff });
      }
      return { title: sec.title, rows };
    });
    return { runs, diffOnly, sections };
  }

  function exportHistoryCompareCsv() {
    const model = buildHistoryCompareModel();
    if (!model) return false;
    const headers = [
      t("history.compare_field"),
      ...model.runs.map((r) => `${getHistoryRecordDisplayName(r)} (${r.job_id})`),
    ];
    const rows = [];
    model.sections.forEach((sec) => {
      sec.rows.forEach((row) => {
        rows.push([
          `${sec.title} · ${row.label}`,
          ...row.strVals.map((s, idx) => (row.deltas[idx] ? `${s} (${row.deltas[idx].text})` : s)),
        ]);
      });
    });
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    return exportRowsToCsv({
      filename: `compare-${model.runs[0].kind || "runs"}-${stamp}.csv`,
      headers,
      rows,
    });
  }

  function exportHistoryCompareMarkdown() {
    const model = buildHistoryCompareModel();
    if (!model) return false;
    const mdCell = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
    const headers = [
      t("history.compare_field"),
      ...model.runs.map((r) => `${getHistoryRecordDisplayName(r)} (\`${r.job_id}\`)`),
    ];
    const lines = [
      `| ${headers.map(mdCell).join(" | ")} |`,
      `| ${headers.map(() => "---").join(" | ")} |`,
    ];
    model.sections.forEach((sec) => {
      sec.rows.forEach((row) => {
        const vals = row.strVals.map((s, idx) => (row.deltas[idx] ? `${s} (${row.deltas[idx].text})` : s));
        lines.push(`| ${mdCell(row.label)} | ${vals.map(mdCell).join(" | ")} |`);
      });
    });
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    const filename = `compare-${model.runs[0].kind || "runs"}-${stamp}.md`;
    const blob = new Blob([`${lines.join("\n")}\n`], { type: "text/markdown;charset=utf-8;" });
    triggerBlobDownload(blob, filename);
    showToast(t("history.toast_export_md", { file: filename }), "success");
    return true;
  }

  function exportSelectedHistoryCsv() {
    const selected = Array.from(state.historySelected.values());
    if (!selected.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return false;
    }
    const summaryKeys = [];
    const paramKeys = [];
    selected.forEach((r) => {
      Object.keys(r.summary || {}).forEach((k) => {
        if (!summaryKeys.includes(k)) summaryKeys.push(k);
      });
      Object.keys(r.params || {}).forEach((k) => {
        if (!paramKeys.includes(k)) paramKeys.push(k);
      });
    });
    const baseHeaders = ["job_id", "kind", "name", "status", "engine", "finished_text", "duration_sec"];
    const headers = [
      ...baseHeaders,
      ...summaryKeys.map((k) => (baseHeaders.includes(k) ? `summary.${k}` : k)),
      ...paramKeys.map((k) => (baseHeaders.includes(k) || summaryKeys.includes(k) ? `param.${k}` : k)),
    ];
    const rows = selected.map((r) => [
      r.job_id || "",
      r.kind || "",
      getHistoryRecordDisplayName(r),
      r.status || "",
      r.engine || "",
      r.finished_text || "",
      r.duration_sec ?? "",
      ...summaryKeys.map((k) => {
        const v = r.summary?.[k];
        return v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : v;
      }),
      ...paramKeys.map((k) => {
        const v = r.params?.[k];
        return v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : v;
      }),
    ]);
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    return exportRowsToCsv({
      filename: `history-selected-${stamp}.csv`,
      headers,
      rows,
    });
  }

  function exportSelectedHistoryJson() {
    const selected = Array.from(state.historySelected.values());
    if (!selected.length) {
      showToast(t("handoff.toast_none_selected"), "error");
      return false;
    }
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    const filename = `history-selected-${stamp}.json`;
    const blob = new Blob([`${JSON.stringify(selected, null, 2)}\n`], { type: "application/json;charset=utf-8;" });
    triggerBlobDownload(blob, filename);
    showToast(t("history.toast_export_json", { n: selected.length, file: filename }), "success");
    return true;
  }

  function renderHistoryCompareDrawer() {
    const drawer = $("history-compare-drawer");
    const body = $("history-compare-body");
    const titleEl = $("history-compare-title");
    if (!drawer || !body || !titleEl) return;
    const model = buildHistoryCompareModel();
    if (!model) {
      closeHistoryCompareDrawer();
      return;
    }
    const { runs, sections } = model;
    titleEl.textContent = t("history.compare_title", { kind: kindLabel(runs[0].kind) });

    const colHeaders = runs
      .map((r, idx) => {
        const isBaseline = idx === 0;
        const hasReplay = recordHasReplay(r);
        const canViewResult = r.status === "done";
        const displayName = getHistoryRecordDisplayName(r);
        const baselineEl = isBaseline
          ? `<span class="compare-baseline-badge">${escapeHtml(t("history.compare_baseline"))}</span>`
          : `<button type="button" class="compare-col-btn" data-compare-baseline="${escapeHtml(r.job_id)}">${escapeHtml(t("history.compare_set_baseline"))}</button>`;
        const viewBtn = canViewResult
          ? `<button type="button" class="compare-col-btn" data-compare-view-result="${escapeHtml(r.job_id)}">${escapeHtml(t("history.view_results"))}</button>`
          : "";
        const loadBtn = hasReplay
          ? `<button type="button" class="compare-col-btn" data-compare-load-params="${escapeHtml(r.job_id)}">${escapeHtml(t("history.compare_load_params"))}</button>`
          : "";
        return `
          <th>
            <div class="compare-col-head">
              ${displayName && displayName !== r.job_id ? `<span class="compare-col-title" title="${escapeHtml(displayName)}">${escapeHtml(displayName)}</span>` : ""}
              <div class="compare-col-head-top">
                <span class="compare-col-id-wrap">
                  <code>${escapeHtml(r.job_id)}</code>
                  ${isBaseline ? baselineEl : ""}
                </span>
                <button type="button" class="compare-remove-btn" data-compare-remove="${escapeHtml(r.job_id)}">${escapeHtml(t("history.compare_remove"))}</button>
              </div>
              <span class="muted-text compare-col-time">${escapeHtml(r.finished_text || "")}</span>
              <div class="compare-col-actions">
                ${isBaseline ? "" : baselineEl}
                ${viewBtn}
                ${loadBtn}
              </div>
            </div>
          </th>`;
      })
      .join("");

    const renderedSections = sections
      .map((sec) => {
        const sectionHdr = `<tr class="compare-section-row"><th colspan="${runs.length + 1}">${escapeHtml(sec.title)}</th></tr>`;
        if (!sec.rows.length) {
          return `${sectionHdr}<tr><td colspan="${runs.length + 1}" class="muted-text">${escapeHtml(t("history.compare_no_diff"))}</td></tr>`;
        }
        const renderedRows = sec.rows
          .map((row) => {
            const cells = row.strVals
              .map((strVal, idx) => {
                const delta = row.deltas[idx];
                const deltaHtml = delta ? `<span class="compare-delta ${delta.cls}">${escapeHtml(delta.text)}</span>` : "";
                return `<td>${escapeHtml(strVal)}${deltaHtml}</td>`;
              })
              .join("");
            return `<tr class="${row.hasDiff ? "compare-row-diff" : ""}"><th>${escapeHtml(row.label)}</th>${cells}</tr>`;
          })
          .join("");
        return sectionHdr + renderedRows;
      })
      .join("");

    body.innerHTML = `
      <table class="compare-table">
        <thead>
          <tr>
            <th>${escapeHtml(t("history.compare_field"))}</th>
            ${colHeaders}
          </tr>
        </thead>
        <tbody>
          ${renderedSections}
        </tbody>
      </table>`;

    const removeButtons = Array.from(body.querySelectorAll("[data-compare-remove]"));
    removeButtons.forEach((btn, idx) =>
      btn.addEventListener("click", () => {
        const id = btn.dataset.compareRemove;
        state.historySelected.delete(id);
        const cb = $("history-list")?.querySelector(`.history-select-cb[data-select-id="${CSS.escape(id)}"]`);
        if (cb) cb.checked = false;
        updateHistoryCompareBar();
        renderHistoryCompareDrawer();
        if (drawer.open || drawer.hasAttribute("open")) {
          ZaoFocus.restoreFocusAfterRemoval(body, idx, $("btn-history-compare-close"), {
            itemSelector: "[data-compare-remove]",
          });
        }
      })
    );

    body.querySelectorAll("[data-compare-baseline]").forEach((btn) =>
      btn.addEventListener("click", () => {
        const id = btn.dataset.compareBaseline;
        const target = state.historySelected.get(id);
        if (!target) return;
        const reordered = new Map([[id, target]]);
        for (const [k, v] of state.historySelected.entries()) {
          if (k !== id) reordered.set(k, v);
        }
        state.historySelected = reordered;
        renderHistoryCompareDrawer();
        body.focus();
      })
    );

    body.querySelectorAll("[data-compare-view-result]").forEach((btn) =>
      btn.addEventListener("click", () => {
        const rec = state.historySelected.get(btn.dataset.compareViewResult);
        if (!rec) return;
        closeHistoryCompareDrawer({ restoreFocus: false });
        return reopenHistoryResult(rec);
      })
    );

    body.querySelectorAll("[data-compare-load-params]").forEach((btn) =>
      btn.addEventListener("click", () => {
        const rec = state.historySelected.get(btn.dataset.compareLoadParams);
        if (!rec) return;
        closeHistoryCompareDrawer({ restoreFocus: false });
        return replayHistoryRecord(rec, { autoRun: false });
      })
    );
  }

  function handleHistoryCompareDrawerClose() {
    syncToastHost();
    const prev = historyCompareReturnFocus;
    const shouldRestore = historyCompareRestoreOnClose;
    historyCompareReturnFocus = null;
    historyCompareRestoreOnClose = true;
    if (!shouldRestore) return;
    if (prev && prev.isConnected && isElementVisibleForFocus(prev)) {
      ZaoFocus.focusProgrammatic(prev);
      return;
    }
    const clearBtn = $("btn-history-clear-selection");
    if (isElementVisibleForFocus(clearBtn)) {
      ZaoFocus.focusProgrammatic(clearBtn);
      return;
    }
    const firstCb = Array.from($("history-list")?.querySelectorAll(".history-select-cb") || []).find(
      isElementVisibleForFocus
    );
    if (firstCb) {
      ZaoFocus.focusProgrammatic(firstCb);
      return;
    }
    const searchInput = $("history-search");
    if (isElementVisibleForFocus(searchInput)) {
      ZaoFocus.focusProgrammatic(searchInput);
      return;
    }
    const panel = $("panel-history");
    if (panel) {
      ZaoFocus.focusProgrammatic(panel);
    }
  }

  function openHistoryCompareDrawer() {
    const drawer = $("history-compare-drawer");
    if (!drawer || drawer.open || drawer.hasAttribute("open")) return;
    const runs = Array.from(state.historySelected.values());
    const kinds = new Set(runs.map((r) => r.kind));
    if (runs.length < 2 || kinds.size !== 1) return;
    historyCompareReturnFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    historyCompareRestoreOnClose = true;
    renderHistoryCompareDrawer();
    if (typeof drawer.showModal === "function") {
      drawer.showModal();
    } else {
      drawer.setAttribute("open", "");
    }
    $("btn-history-compare-close")?.focus();
  }

  function closeHistoryCompareDrawer(opts) {
    const drawer = $("history-compare-drawer");
    if (!drawer || (!drawer.open && !drawer.hasAttribute("open"))) return;
    const restoreFocus =
      opts && typeof opts === "object" && "restoreFocus" in opts ? Boolean(opts.restoreFocus) : true;
    historyCompareRestoreOnClose = restoreFocus;
    if (typeof drawer.close === "function") {
      drawer.close();
    } else {
      drawer.removeAttribute("open");
      handleHistoryCompareDrawerClose();
    }
  }

  function parseCsvNameSmiles(csvText) {
    const lines = String(csvText || "").split(/\r?\n/).filter((l) => l.trim());
    if (lines.length < 2) return [];
    const header = lines[0].split(",").map((c) => c.trim().replace(/^"|"$/g, "").toLowerCase());
    const nameIdx = header.indexOf("name");
    const smiIdx = header.indexOf("smiles");
    if (smiIdx < 0) return [];
    const molecules = [];
    for (let i = 1; i < lines.length; i++) {
      // Parse only up to the needed columns (handles wide encode CSVs efficiently).
      const cols = [];
      let cur = "";
      let inQuotes = false;
      const maxCol = Math.max(nameIdx, smiIdx);
      for (let j = 0; j < lines[i].length; j++) {
        const ch = lines[i][j];
        if (ch === '"') {
          if (inQuotes && lines[i][j + 1] === '"') {
            cur += '"';
            j++;
          } else {
            inQuotes = !inQuotes;
          }
        } else if (ch === "," && !inQuotes) {
          cols.push(cur.trim());
          cur = "";
          if (cols.length > maxCol) break;
        } else {
          cur += ch;
        }
      }
      if (cols.length <= maxCol) cols.push(cur.trim());
      const smiles = cols[smiIdx] || "";
      if (!smiles) continue;
      const name = nameIdx >= 0 && cols[nameIdx] ? cols[nameIdx] : `Mol_${molecules.length + 1}`;
      molecules.push({ name, smiles });
    }
    return molecules;
  }

  async function resolveReplayMolecules(replay) {
    if (Array.isArray(replay.smiles) && replay.smiles.length) {
      const names = Array.isArray(replay.names) ? replay.names : [];
      return {
        molecules: replay.smiles.map((smi, idx) => ({ name: names[idx] || `Mol_${idx + 1}`, smiles: smi })),
        error: null,
      };
    }
    if (replay.source_csv) {
      try {
        const resp = await fetch(`/api/download/outputs/${encodeURIComponent(replay.source_csv)}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const text = await resp.text();
        return { molecules: parseCsvNameSmiles(text), error: null };
      } catch (err) {
        return { molecules: [], error: err.message };
      }
    }
    return { molecules: [], error: null };
  }

  async function replayHistoryRecord(rec, opts = {}) {
    const autoRun = Boolean(opts.autoRun);
    if (opts.batch && rec?.kind === "quantum" && rec?.params?.batch_id) {
      const targetBatchId = String(rec.params.batch_id);
      const pool = [];
      const seenIds = new Set();
      const addRec = (item) => {
        if (!item || !item.job_id || seenIds.has(item.job_id)) return;
        if (item.kind === "quantum" && String(item.params?.batch_id || "") === targetBatchId) {
          seenIds.add(item.job_id);
          pool.push(item);
        }
      };
      (state.lastHistory?.records || []).forEach(addRec);
      state.historySelected.forEach(addRec);
      addRec(rec);

      const molecules = [];
      const seenSmiles = new Set();
      for (const item of pool) {
        let smiles = String(item.params?.smiles || item.replay?.smiles || "").trim();
        let name = String(item.params?.name || item.summary?.name || item.replay?.name || item.job_id || "").trim();
        if (!smiles && item.has_replay && item.job_id) {
          try {
            const detail = await apiJson(`/api/history/${encodeURIComponent(item.job_id)}`);
            smiles = String(detail?.replay?.smiles || detail?.params?.smiles || "").trim();
            name = String(detail?.replay?.name || detail?.params?.name || name).trim();
          } catch (_) {
            // Skip unreadable record
          }
        }
        if (!smiles || seenSmiles.has(smiles)) continue;
        seenSmiles.add(smiles);
        molecules.push({ name: name || `Mol_${molecules.length + 1}`, smiles });
      }
      if (!molecules.length) {
        showToast(t("history.batch_replay_no_smiles"), "error");
        return;
      }
      const batchMols = molecules.slice(0, 12);
      const requestId = "wl-geo-" + ++lensGeometrySeq;
      const ackPromise = waitForLensGeometryAck(requestId, lensReady ? 1500 : 2500);
      showLens({
        kind: "wl-geometry",
        requestId,
        name: batchMols[0].name,
        smiles: batchMols[0].smiles,
        batch: batchMols,
      });
      const ack = await ackPromise;
      if (ack?.status === "queued") {
        showToast(t("handoff.toast_wavelens_batch_queued", { n: batchMols.length }));
      } else if (ack?.status !== "error") {
        showToast(t("handoff.toast_wavelens_batch", { n: batchMols.length }));
      }
      return;
    }

    let replay = rec?.replay;
    if ((!replay || typeof replay !== "object" || !Object.keys(replay).length) && rec?.has_replay && rec?.job_id) {
      try {
        const detail = await apiJson(`/api/history/${encodeURIComponent(rec.job_id)}`);
        if (detail?.replay && typeof detail.replay === "object") {
          replay = detail.replay;
        }
      } catch (err) {
        if (!isAbortError(err)) {
          showToast(err?.message || t("common.job_failed"), "error");
        }
        return;
      }
    }
    if (!replay || typeof replay !== "object") return;
    const kind = rec.kind;
    const panelName = kindLabel(kind);

    if (replay.engine === "windows" || (replay.engine === "wsl2" && !$("eng-btn-wsl2").disabled)) {
      setEngine(replay.engine);
    }

    if (kind === "quantum") {
      showLens({
        kind: "wl-replay",
        replay: {
          name: replay.name,
          smiles: replay.smiles,
          geometry: replay.geometry,
          atoms: replay.atoms,
          charge: replay.charge,
          multiplicity: replay.multiplicity,
          method: replay.method,
          basis: replay.basis,
          esp: Boolean(replay.esp),
        },
        autoRun,
      });
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      return;
    }

    if (kind === "encode") {
      if (replay.num_conformers !== undefined) $("enc-conformers").value = String(replay.num_conformers);
      if (replay.batch_size !== undefined) $("enc-batch").value = String(replay.batch_size);
      if (replay.chunk_size !== undefined) $("enc-chunk").value = String(replay.chunk_size);
      if (replay.n_jobs !== undefined) $("enc-jobs").value = String(replay.n_jobs);
      if (replay.save_prefix) $("enc-prefix").value = String(replay.save_prefix);
      const { molecules, error } = await resolveReplayMolecules(replay);
      if (molecules.length) {
        await handoffToPanel("encode", { molecules, prefix: replay.save_prefix, silent: true });
      } else {
        activateTab("tab-btn-encode", { focusTarget: "panel" });
      }
      if (error) {
        showToast(t("history.toast_csv_fallback_err", { file: replay.source_csv, msg: error }), "error");
        return;
      }
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      if (autoRun && molecules.length) $("btn-run-encode").click();
      return;
    }

    if (kind === "train") {
      if (replay.model_name) {
        state.dirtyFields.train.delete("tr-model-name");
        $("tr-model-name").value = resolveUniqueModelStem(String(replay.model_name));
      }
      hideTrainOverwriteGuard();
      renderTrainModelNameCollisionHint();
      if (replay.task_type) {
        $("tr-task-type").value = String(replay.task_type);
        state.dirtyFields.train.add("tr-task-type");
      }
      if (replay.scoring !== undefined) {
        const scoring = $("tr-scoring");
        const saved = replay.scoring || "auto";
        if (!Array.from(scoring.options).some((option) => option.value === saved)) {
          scoring.add(new Option(saved, saved));
        }
        scoring.value = saved;
      }
      syncTrainScoringOptions({ notify: false, persist: false });
      if (replay.n_trials !== undefined) $("tr-trials").value = String(replay.n_trials);
      if (replay.cv !== undefined) $("tr-cv").value = String(replay.cv);
      if (replay.n_jobs !== undefined) $("tr-jobs").value = String(replay.n_jobs);
      if (replay.batch_size !== undefined) $("tr-batch").value = String(replay.batch_size);
      if (replay.use_zao !== undefined) $("tr-use-zao").checked = Boolean(replay.use_zao);
      if (replay.search_blocks !== undefined) $("tr-search-blocks").checked = Boolean(replay.search_blocks);
      if (replay.use_mordred !== undefined) $("tr-use-mordred").checked = Boolean(replay.use_mordred);
      if (replay.library !== undefined && $("tr-library-select")) {
        await ensureLibrariesLoaded({ loadMolecules: false });
        $("tr-library-select").value = replay.library || "";
      }
      let hasData = Array.isArray(replay.smiles) && Array.isArray(replay.y) && replay.smiles.length === replay.y.length && replay.smiles.length > 0;
      if (!hasData && replay.truncated && replay.source_csv) {
        try {
          const detail = await apiJson(`/api/history/${encodeURIComponent(rec.job_id)}?restore_inputs=true`);
          if (detail?.replay) {
            replay = detail.replay;
            hasData = Array.isArray(replay.smiles) && Array.isArray(replay.y) && replay.smiles.length === replay.y.length && replay.smiles.length > 0;
          }
        } catch (err) {
          showToast(t("history.toast_csv_fallback_err", { file: replay.source_csv, msg: err.message }), "error");
          return;
        }
      }
      state.trainCsvData = null;
      state.trainCsvFileName = null;
      state.trainTargetProfile = null;
      state.trainDataset = null;
      state.trainDatasetCleaned = false;
      syncLens();
      $("train-csv-mapper").classList.add("hidden");
      $("tr-task-autodetect").classList.add("hidden");
      activateTab("tab-btn-train", { focusTarget: "panel" });
      if (hasData) {
        const names = Array.isArray(replay.names) && replay.names.length === replay.smiles.length
          ? replay.names
          : replay.smiles.map((_, i) => `Mol_${i + 1}`);
        state.trainDataset = {
          smiles: replay.smiles,
          y: replay.y,
          names,
        };
        state.lastTrainDatasetInfo = { mode: "replay", count: replay.smiles.length };
        renderTrainDatasetStatus();
        saveTrainDatasetSnapshot();
        saveWorkbenchState();
        const preflightOutcome = await runTrainPreflight(
          state.trainDataset.smiles,
          state.trainDataset.y,
          state.trainDataset.names
        );
        if (preflightOutcome?.stale) return;
        showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
        if (autoRun) submitTrainJob({ autoRun: true, onConflict: "version" });
      } else {
        state.lastTrainDatasetInfo = { mode: "missing" };
        renderTrainDatasetStatus();
        saveWorkbenchState();
        runTrainPreflight([]);
        showToast(t("history.toast_truncated_train", { n: replay.total_rows || "?" }), "info");
      }
      return;
    }

    if (kind === "predict") {
      if (replay.truncated && replay.source_csv) {
        try {
          const detail = await apiJson(`/api/history/${encodeURIComponent(rec.job_id)}?restore_inputs=true`);
          if (detail?.replay) {
            replay = detail.replay;
          }
        } catch (err) {
          showToast(t("history.toast_csv_fallback_err", { file: replay.source_csv, msg: err.message }), "error");
          return;
        }
      }
      const { molecules, error } = await resolveReplayMolecules(replay);
      const loaded = await handoffToPanel("predict", {
        molecules,
        modelName: replay.model_name,
        library: replay.library,
        targets: replay.targets,
        targetCol: replay.target_col,
        silent: true,
      });
      if (error) {
        showToast(t("history.toast_csv_fallback_err", { file: replay.source_csv, msg: error }), "error");
        return;
      }
      if (!loaded) return;
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      if (autoRun && molecules.length) $("btn-run-predict").click();
      return;
    }

    if (kind === "scaffold") {
      if (replay.truncated && replay.csv_target_col) {
        try {
          const detail = await apiJson(`/api/history/${encodeURIComponent(rec.job_id)}?restore_inputs=true`);
          replay = detail.replay;
        } catch (err) {
          showToast(t("history.toast_csv_fallback_err", { file: replay.source_csv, msg: err.message }), "error");
          return;
        }
      }
      if (replay.scaffold_type) $("scaf-type").value = String(replay.scaffold_type);
      if (replay.split_mode) {
        $("scaf-mode").value = String(replay.split_mode);
        $("scaf-mode").dispatchEvent(new Event("change"));
      }
      if (replay.split_mode === "shuffle" && replay.test_size !== undefined) {
        $("scaf-param").value = String(replay.test_size);
      } else if (replay.n_splits !== undefined) {
        $("scaf-param").value = String(replay.n_splits);
      }
      if ($("scaf-stratify")) {
        $("scaf-stratify").checked = Boolean(replay.stratify_targets);
        syncScaffoldParamBounds();
      }
      if (replay.seed !== undefined && $("scaf-seed")) {
        $("scaf-seed").value = String(replay.seed);
      }
      const { molecules, error } = await resolveReplayMolecules(replay);
      if (molecules.length) {
        await handoffToPanel("scaffold", { molecules, targetCol: replay.target_col, targets: replay.targets, silent: true });
      } else {
        activateTab("tab-btn-scaffold", { focusTarget: "panel" });
      }
      if (error) {
        showToast(t("history.toast_csv_fallback_err", { file: replay.source_csv, msg: error }), "error");
        return;
      }
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      if (autoRun && molecules.length) $("btn-run-scaffold").click();
      return;
    }

    if (kind === "search") {
      const batchMols =
        replay.query_mode === "batch" && Array.isArray(replay.query_smiles_list)
          ? replay.query_smiles_list.map((smi, i) => ({
              name: (replay.query_names && replay.query_names[i]) || `Query_${i + 1}`,
              smiles: smi,
            }))
          : undefined;
      const loaded = await handoffToPanel("search", {
        library: replay.library,
        molecules: batchMols,
        queryIndex: replay.query_mode === "library" ? replay.query_index : undefined,
        querySmiles: replay.query_mode === "new" ? replay.query_smiles : undefined,
        silent: true,
      });
      if (!loaded) return;
      if (replay.top_k !== undefined) $("search-topk").value = String(replay.top_k);
      if (replay.min_score !== undefined) {
        $("search-min-score").value = Number(replay.min_score) < 0 ? "-0.05" : String(replay.min_score);
        updateSearchMinScoreVal();
      }
      if (replay.exclude_self !== undefined) $("search-exclude-self").checked = Boolean(replay.exclude_self);
      saveWorkbenchState();
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      if (autoRun) $("btn-run-search").click();
      return;
    }

    if (kind === "cluster") {
      const loaded = await handoffToPanel("cluster", { library: replay.library, silent: true });
      if (!loaded) return;
      if (replay.k !== undefined) $("cluster-k").value = String(replay.k);
      if (replay.pick_count !== undefined) $("cluster-pick").value = String(replay.pick_count);
      if (replay.seed !== undefined) $("cluster-seed").value = String(replay.seed);
      if (replay.max_molecules !== undefined) $("cluster-max").value = String(replay.max_molecules);
      saveWorkbenchState();
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      if (autoRun) $("btn-run-cluster").click();
      return;
    }

    if (kind === "egmof_generate") {
      activateTab("tab-btn-egmof", { focusTarget: "panel" });
      if (replay.target !== undefined) $("egmof-target").value = String(replay.target);
      if (replay.num_samples !== undefined) $("egmof-num-samples").value = String(replay.num_samples);
      if (replay.sampler) $("egmof-sampler").value = String(replay.sampler);
      if (replay.steps !== undefined) $("egmof-steps").value = String(replay.steps);
      if (replay.topk !== undefined) $("egmof-topk").value = String(replay.topk);
      if (replay.wmse_target !== undefined) $("egmof-wmse-target").value = String(replay.wmse_target);
      if (replay.device) $("egmof-device").value = String(replay.device);
      if (replay.seed !== undefined) $("egmof-seed").value = String(replay.seed);
      if (replay.capping_mode) $("egmof-cap-mode").value = String(replay.capping_mode);
      if (replay.deduplicate !== undefined) $("egmof-dedup").checked = Boolean(replay.deduplicate);
      if (replay.timeout_sec !== undefined) $("egmof-timeout").value = String(replay.timeout_sec);
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      if (autoRun) $("btn-run-egmof-gen").click();
      return;
    }

    if (kind === "egmof_cif") {
      activateTab("tab-btn-egmof", { focusTarget: "panel" });
      if (replay.opt_engine) $("egmof-cif-opt").value = String(replay.opt_engine);
      if (replay.timeout_sec !== undefined) $("egmof-timeout").value = String(replay.timeout_sec);
      if (Array.isArray(replay.mof_names) && replay.mof_names.length) {
        const mofs = replay.mof_names.map((filename, index) => ({ index, filename, wmse: null, pred_value: null }));
        $("egmof-mof-input").value = formatMofTextarea(mofs);
        renderEgmofMofs(mofs, null, null);
      }
      showToast(t(autoRun ? "history.toast_rerun" : "history.toast_loaded", { panel: panelName }));
      if (autoRun && Array.isArray(replay.mof_names) && replay.mof_names.length) {
        $("btn-egmof-build-cif").click();
      }
    }
  }

  function renderHistoryData(data) {
    state.lastHistory = data;
    const st = data.stats;
    $("history-stats").innerHTML = `
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_total"))}</span><strong>${st.total}</strong></div>
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_done"))}</span><strong>${st.by_status.done || 0}</strong></div>
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_fail"))}</span><strong>${(st.by_status.error || 0) + (st.by_status.cancelled || 0)}</strong></div>
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_runtime"))}</span><strong class="accent">${fmtDuration(st.total_runtime_sec)}</strong></div>`;

    const kinds = [["", t("history.kind_all"), st.total]].concat(
      KIND_KEYS
        .filter((k) => st.by_kind[k])
        .map((k) => [k, kindLabel(k), st.by_kind[k]])
    );
    const chipsEl = $("history-kind-chips");
    chipsEl.innerHTML = kinds
      .map(([k, label, n]) => `<button type="button" class="chip ${state.historyKind === k ? "active" : ""}" data-kind="${k}" aria-pressed="${state.historyKind === k ? "true" : "false"}">${escapeHtml(label)}<small>${n}</small></button>`)
      .join("");
    syncToggleGroupPressed(chipsEl, ".chip", (b) => b.dataset.kind === state.historyKind);
    chipsEl.querySelectorAll(".chip").forEach((b) =>
      b.addEventListener("click", () => {
        const nextKind = b.dataset.kind;
        state.historyKind = nextKind;
        state.historyOffset = 0;
        if (nextKind) {
          let pruned = false;
          for (const [id, rec] of state.historySelected.entries()) {
            if (rec.kind !== nextKind) {
              state.historySelected.delete(id);
              pruned = true;
            }
          }
          if (pruned) {
            updateHistoryCompareBar();
            const drawer = $("history-compare-drawer");
            if (drawer && (drawer.open || drawer.hasAttribute("open"))) {
              renderHistoryCompareDrawer();
            }
          }
        }
        chipsEl.querySelectorAll(".chip").forEach((x) => x.classList.toggle("active", x.dataset.kind === state.historyKind));
        syncToggleGroupPressed(chipsEl, ".chip", (x) => x.dataset.kind === state.historyKind);
        loadHistory();
      })
    );

    const total = Number.isFinite(data.total) ? data.total : data.records.length;
    const offset = Number.isFinite(data.offset) ? data.offset : state.historyOffset;
    const limit = Number.isFinite(data.limit) ? data.limit : state.historyLimit;
    state.historyTotal = total;
    state.historyOffset = offset;

    const batchCounts = new Map();
    (data.records || []).forEach((r) => {
      const bid = r.params?.batch_id ? String(r.params.batch_id) : "";
      if (bid) batchCounts.set(bid, (batchCounts.get(bid) || 0) + 1);
    });

    $("history-list").innerHTML = data.records.length
      ? data.records.map((rec) => historyItem(rec, batchCounts)).join("")
      : `<div class="empty-state">${escapeHtml(t("history.empty_list"))}</div>`;

    $("history-list").querySelectorAll(".history-select-cb").forEach((cb) => {
      cb.addEventListener("change", () => {
        const id = cb.dataset.selectId;
        const rec = (state.lastHistory?.records || []).find((r) => r.job_id === id);
        if (cb.checked && rec) {
          state.historySelected.set(id, rec);
        } else {
          state.historySelected.delete(id);
        }
        updateHistoryCompareBar();
      });
    });

    $("history-list").querySelectorAll("[data-view-result]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const rec = (state.lastHistory?.records || []).find((r) => r.job_id === b.dataset.viewResult);
        if (!rec) return;
        return runPendingAction(
          b,
          () => reopenHistoryResult(rec),
          { busyKey: "pending.loading", idleKey: "history.view_results" }
        );
      })
    );

    $("history-list").querySelectorAll("[data-view-logs]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const jobId = b.dataset.viewLogs;
        const itemEl = b.closest(".history-item");
        const panel = itemEl?.querySelector(`[data-logs-panel="${CSS.escape(jobId)}"]`);
        if (!panel) return;
        const isOpen = !panel.classList.contains("hidden");
        if (isOpen) {
          panel.classList.add("hidden");
          b.setAttribute("aria-expanded", "false");
          b.textContent = t("history.view_logs");
          return;
        }
        if (panel.dataset.loaded === "1") {
          panel.classList.remove("hidden");
          b.setAttribute("aria-expanded", "true");
          b.textContent = t("history.hide_logs");
          return;
        }
        const pre = panel.querySelector(".history-log-pre");
        const copyBtn = panel.querySelector("[data-copy-logs]");
        return runPendingAction(
          b,
          async () => {
            try {
              const payload = await apiJson(`/api/history/${encodeURIComponent(jobId)}/logs`);
              const lines = Array.isArray(payload?.logs) ? payload.logs : [];
              if (lines.length) {
                const text = lines.join("\n");
                if (pre) {
                  pre.classList.remove("history-logs-empty");
                  pre.textContent = text;
                }
                panel.dataset.logText = text;
                if (copyBtn) copyBtn.classList.remove("hidden");
              } else {
                if (pre) {
                  pre.classList.add("history-logs-empty");
                  pre.textContent = t("history.logs_unavailable");
                }
                panel.dataset.logText = "";
                if (copyBtn) copyBtn.classList.add("hidden");
              }
              panel.dataset.loaded = "1";
              panel.classList.remove("hidden");
              b.setAttribute("aria-expanded", "true");
            } catch (err) {
              if (isAbortError(err)) return;
              if (err?.status === 404) {
                if (pre) {
                  pre.classList.add("history-logs-empty");
                  pre.textContent = t("history.logs_unavailable");
                }
                panel.dataset.logText = "";
                panel.dataset.loaded = "1";
                if (copyBtn) copyBtn.classList.add("hidden");
                panel.classList.remove("hidden");
                b.setAttribute("aria-expanded", "true");
              } else {
                showToast(t("history.logs_load_failed", { msg: err?.message || t("common.job_failed") }), "error");
              }
            }
          },
          { busyKey: "pending.loading", idleKey: "history.view_logs" }
        ).then(() => {
          if (!panel.classList.contains("hidden")) {
            b.textContent = t("history.hide_logs");
          }
        });
      })
    );

    $("history-list").querySelectorAll("[data-copy-logs]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const panel = b.closest(".history-logs-panel");
        const text = panel?.dataset.logText || "";
        if (!text) return;
        copyTextToClipboard(text).then((ok) => {
          if (ok) {
            showToast(t("history.logs_copied"), "success");
          } else {
            showToast(t("export.copy_failed"), "error");
          }
        });
      })
    );

    $("history-list").querySelectorAll("[data-select-batch]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const batchId = b.dataset.selectBatch;
        if (!batchId) return;
        const matches = (state.lastHistory?.records || []).filter(
          (r) => String(r.params?.batch_id || "") === batchId
        );
        if (!matches.length) return;
        const batchKind = matches[0].kind;
        for (const [id, rec] of state.historySelected.entries()) {
          if (rec.kind !== batchKind) state.historySelected.delete(id);
        }
        matches.forEach((r) => state.historySelected.set(r.job_id, r));
        $("history-list")?.querySelectorAll(".history-select-cb").forEach((cb) => {
          cb.checked = state.historySelected.has(cb.dataset.selectId);
        });
        updateHistoryCompareBar();
        showToast(t("history.batch_selected_toast", { n: matches.length }), "success");
      })
    );

    $("history-list").querySelectorAll("[data-replay-batch]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const rec = (state.lastHistory?.records || []).find((r) => r.job_id === b.dataset.replayBatch);
        if (!rec) return;
        return runPendingAction(
          b,
          () => replayHistoryRecord(rec, { batch: true }),
          { busyKey: "pending.loading" }
        );
      })
    );

    $("history-list").querySelectorAll("[data-replay-load]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const rec = (state.lastHistory?.records || []).find((r) => r.job_id === b.dataset.replayLoad);
        if (!rec) return;
        return runPendingAction(
          b,
          () => replayHistoryRecord(rec, { autoRun: false }),
          { busyKey: "pending.loading", idleKey: "history.replay_load" }
        );
      })
    );
    $("history-list").querySelectorAll("[data-replay-run]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const rec = (state.lastHistory?.records || []).find((r) => r.job_id === b.dataset.replayRun);
        if (!rec) return;
        return runPendingAction(
          b,
          () => replayHistoryRecord(rec, { autoRun: true }),
          { busyKey: "pending.running", idleKey: "history.replay_run" }
        );
      })
    );
    $("history-list").querySelectorAll("[data-del]").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.preventDefault();
        const listEl = $("history-list");
        const rowsBefore = listEl ? Array.from(listEl.querySelectorAll(".history-item")) : [];
        const rowEl = b.closest(".history-item");
        const deletedIndex = rowEl ? rowsBefore.indexOf(rowEl) : 0;
        return runPendingAction(
          b,
          async () => {
            try {
              const delId = b.dataset.del;
              await apiJson(`/api/history/${encodeURIComponent(delId)}`, { method: "DELETE" });
              markPaletteCachesStale();
              const wasSelected = state.historySelected.delete(delId);
              updateHistoryCompareBar();
              if (wasSelected) {
                const drawer = $("history-compare-drawer");
                if (drawer && (drawer.open || drawer.hasAttribute("open"))) {
                  renderHistoryCompareDrawer();
                }
              }
              const rendered = await loadHistory();
              if (rendered && $("panel-history")?.classList.contains("active")) {
                ZaoFocus.restoreFocusAfterRemoval(
                  $("history-list"),
                  deletedIndex >= 0 ? deletedIndex : 0,
                  $("panel-history"),
                  {
                    itemSelector: ".history-item",
                    controlSelectors: ["[data-del]", "[data-replay-load]", "summary"],
                  }
                );
              }
            } catch (err) {
              if (!isAbortError(err)) showToast(err.message, "error");
            }
          },
          { busyKey: "pending.deleting", idleKey: "history.delete_one" }
        );
      })
    );

    const pagEl = $("history-pagination");
    if (pagEl) {
      const showPag = total > 0;
      if (showPag) {
        const start = offset + 1;
        const end = Math.min(offset + data.records.length, total);
        $("history-page-info").textContent = data.records.length
          ? t("history.page_info", { start, end, total })
          : t("history.page_empty");
      }
      const panel = $("panel-history");
      ZaoFocus.syncPaginationControls({
        bar: pagEl,
        hidden: !showPag,
        prevBtn: $("btn-history-prev"),
        nextBtn: $("btn-history-next"),
        prevDisabled: offset <= 0,
        nextDisabled: offset + limit >= total,
        container: pagEl.closest(".card") || panel,
        fallbacks: [$("history-search"), panel, $("main-content")].filter(Boolean),
      });
    }
    updateHistoryCompareBar();
    if (state.highlightedHistoryJobId) {
      selectHistoryJobInList(state.highlightedHistoryJobId, { openLogs: false, scrollAndFocus: false });
    }
  }

  function setHistoryLoading(loading) {
    const indicator = $("history-loading");
    if (indicator) indicator.classList.toggle("hidden", !loading);
    const listEl = $("history-list");
    if (listEl) {
      listEl.classList.toggle("is-loading", loading);
      listEl.setAttribute("aria-busy", loading ? "true" : "false");
    }
  }

  const PALETTE_HISTORY_LIMIT = 50;
  let paletteHistoryLoadPromise = null;
  let paletteHistoryInvalidationSeq = 0;

  function markPaletteHistoryStale() {
    paletteHistoryInvalidationSeq += 1;
    state.paletteHistoryStale = true;
  }

  function markPaletteCachesStale() {
    state.librariesStale = true;
    markPaletteHistoryStale();
  }

  function setPaletteHistoryCache(data, { keepStale = false } = {}) {
    state.paletteHistory = data && typeof data === "object" ? data : { records: [] };
    state.paletteHistoryLoaded = true;
    state.paletteHistoryLoadedAt = Date.now();
    state.paletteHistoryStale = Boolean(keepStale);
  }

  async function loadPaletteHistory() {
    const invalidationSeqAtStart = paletteHistoryInvalidationSeq;
    const params = new URLSearchParams({
      limit: String(PALETTE_HISTORY_LIMIT),
      offset: "0",
      include_replay: "false",
    });
    let outcome;
    try {
      outcome = await paletteHistoryRunner.run(({ signal }) =>
        apiJson(`/api/history?${params}`, { signal })
      );
    } catch (err) {
      if (isAbortError(err)) return false;
      const detail = err?.message || t("common.failed");
      const msg = t("cmd.history_load_failed", { error: detail });
      if (commandPalette.dialog?.open) {
        commandPalette.statusError = msg;
        syncCommandPaletteStatus();
      } else {
        showToast(msg, "error");
      }
      return false;
    }
    if (outcome.stale) return false;
    if (commandPalette.statusError) {
      commandPalette.statusError = "";
      if (commandPalette.dialog?.open) {
        syncCommandPaletteStatus();
      }
    }
    setPaletteHistoryCache(outcome.result, {
      keepStale: paletteHistoryInvalidationSeq !== invalidationSeqAtStart,
    });
    return true;
  }

  async function ensurePaletteHistoryLoaded() {
    if (paletteHistoryLoadPromise) {
      const ok = await paletteHistoryLoadPromise;
      if (ok || (state.paletteHistoryLoaded && !state.paletteHistoryStale)) {
        return ok;
      }
    }
    const needsHistory = !state.paletteHistoryLoaded || state.paletteHistoryStale;
    if (!needsHistory) return false;
    paletteHistoryLoadPromise = (async () => {
      try {
        return await loadPaletteHistory();
      } finally {
        paletteHistoryLoadPromise = null;
      }
    })();
    return await paletteHistoryLoadPromise;
  }

  async function loadHistory() {
    const query = ($("history-search")?.value || "").trim();
    state.historyQuery = query;
    const statusFilter = $("history-status").value;
    const isUnfilteredFirstPage =
      !state.historyKind &&
      !statusFilter &&
      !query &&
      state.historyOffset === 0;
    const invalidationSeqAtStart = paletteHistoryInvalidationSeq;
    const params = new URLSearchParams({
      limit: String(state.historyLimit),
      offset: String(state.historyOffset),
      include_replay: "false",
    });
    if (state.historyKind) params.set("kind", state.historyKind);
    if (statusFilter) params.set("status", statusFilter);
    if (query) params.set("q", query);
    setHistoryLoading(true);
    let resolveSharedPaletteHistory = null;
    let ownsPalettePromise = false;
    if (isUnfilteredFirstPage && !paletteHistoryLoadPromise) {
      ownsPalettePromise = true;
      paletteHistoryLoadPromise = new Promise((resolve) => {
        resolveSharedPaletteHistory = resolve;
      });
    }
    let outcome;
    let hydratedPalette = false;
    try {
      outcome = await historyRunner.run(({ signal }) =>
        apiJson(`/api/history?${params}`, { signal })
      );
      if (outcome.stale) return false;
      if (isUnfilteredFirstPage) {
        setPaletteHistoryCache(outcome.result, {
          keepStale: paletteHistoryInvalidationSeq !== invalidationSeqAtStart,
        });
        hydratedPalette = true;
      }
    } catch (err) {
      if (isAbortError(err)) return false;
      $("history-list").innerHTML = `<div class="empty-state">${escapeHtml(err.message)}</div>`;
      return false;
    } finally {
      if (ownsPalettePromise) {
        paletteHistoryLoadPromise = null;
        if (resolveSharedPaletteHistory) resolveSharedPaletteHistory(hydratedPalette);
      }
      if (!historyRunner.isPending()) {
        setHistoryLoading(false);
      }
    }
    const data = outcome.result || {};
    const total = Number.isFinite(data.total)
      ? data.total
      : Array.isArray(data.records)
        ? data.records.length
        : 0;
    const offset = Number.isFinite(data.offset) ? data.offset : state.historyOffset;
    const limit = Number.isFinite(data.limit) && data.limit > 0 ? data.limit : state.historyLimit;
    if (total > 0 && offset >= total) {
      const clampedOffset = Math.max(0, Math.floor((total - 1) / limit) * limit);
      if (clampedOffset !== state.historyOffset) {
        state.historyOffset = clampedOffset;
        return loadHistory();
      }
    } else if (total === 0 && state.historyOffset > 0) {
      state.historyOffset = 0;
    }
    renderHistoryData(outcome.result);
    return true;
  }

  let historySearchTimer = null;
  $("history-search")?.addEventListener("input", () => {
    clearTimeout(historySearchTimer);
    historySearchTimer = setTimeout(() => {
      state.historyOffset = 0;
      loadHistory();
    }, 200);
  });
  $("history-search")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      clearTimeout(historySearchTimer);
      state.historyOffset = 0;
      loadHistory();
    }
  });
  $("history-status").addEventListener("change", () => {
    state.historyOffset = 0;
    loadHistory();
  });
  $("btn-history-prev")?.addEventListener("click", () => {
    state.historyOffset = Math.max(0, state.historyOffset - state.historyLimit);
    loadHistory();
  });
  $("btn-history-next")?.addEventListener("click", () => {
    if (state.historyOffset + state.historyLimit < state.historyTotal) {
      state.historyOffset += state.historyLimit;
      loadHistory();
    }
  });
  $("btn-history-compare")?.addEventListener("click", openHistoryCompareDrawer);
  $("btn-history-export-csv")?.addEventListener("click", exportSelectedHistoryCsv);
  $("btn-history-export-json")?.addEventListener("click", exportSelectedHistoryJson);
  $("btn-history-delete-selected")?.addEventListener("click", () => {
    const selected = Array.from(state.historySelected.values());
    if (!selected.length) return;
    if (!confirm(t("history.confirm_delete_selected", { n: selected.length }))) return;
    return runPendingAction(
      $("btn-history-delete-selected"),
      async () => {
        let deleted = 0;
        let failed = 0;
        for (const rec of selected) {
          try {
            await apiJson(`/api/history/${encodeURIComponent(rec.job_id)}`, { method: "DELETE" });
            state.historySelected.delete(rec.job_id);
            deleted++;
          } catch (err) {
            if (isAbortError(err)) return;
            failed++;
          }
        }
        if (deleted > 0) {
          markPaletteCachesStale();
        }
        updateHistoryCompareBar();
        const drawer = $("history-compare-drawer");
        if (drawer && (drawer.open || drawer.hasAttribute("open"))) {
          renderHistoryCompareDrawer();
        }
        if (failed > 0) {
          showToast(t("history.toast_deleted_partial", { ok: deleted, fail: failed }), "error");
        } else {
          showToast(t("history.toast_deleted_selected", { n: deleted }), "success");
        }
        await loadHistory();
      },
      { busyKey: "pending.deleting", idleKey: "history.delete_selected" }
    );
  });
  $("btn-history-clear-selection")?.addEventListener("click", () => {
    state.historySelected.clear();
    $("history-list")?.querySelectorAll(".history-select-cb").forEach((cb) => {
      cb.checked = false;
    });
    updateHistoryCompareBar();
    closeHistoryCompareDrawer();
  });
  $("btn-history-compare-export-csv")?.addEventListener("click", exportHistoryCompareCsv);
  $("btn-history-compare-export-md")?.addEventListener("click", exportHistoryCompareMarkdown);
  $("btn-history-compare-close")?.addEventListener("click", closeHistoryCompareDrawer);
  $("btn-queue-inspect-close")?.addEventListener("click", closeQueueInspectLogCard);
  $("btn-queue-inspect-copy")?.addEventListener("click", () => {
    const card = $("queue-inspect-log-card");
    const text = card?.dataset.logText || "";
    if (!text) {
      showToast(t("common.log_empty"), "info");
      return;
    }
    copyTextToClipboard(text).then((ok) => {
      showToast(t(ok ? "history.logs_copied" : "export.copy_failed"), ok ? "success" : "error");
    });
  });
  $("history-compare-diff-only")?.addEventListener("change", renderHistoryCompareDrawer);
  $("history-compare-drawer")?.addEventListener("close", handleHistoryCompareDrawerClose);
  $("history-compare-drawer")?.addEventListener("click", (e) => {
    if (e.target === $("history-compare-drawer")) closeHistoryCompareDrawer();
  });
  $("btn-refresh-history").addEventListener("click", () =>
    runPendingAction(
      $("btn-refresh-history"),
      () => Promise.all([refreshQueue(), loadHistory()]),
      { busyKey: "pending.refreshing" }
    )
  );
  $("btn-clear-history").addEventListener("click", () => {
    if (!confirm(t("history.confirm_clear"))) return;
    return runPendingAction(
      $("btn-clear-history"),
      async () => {
        try {
          const r = await apiJson("/api/history/clear", { method: "POST" });
          markPaletteCachesStale();
          state.historySelected.clear();
          state.historyOffset = 0;
          updateHistoryCompareBar();
          closeHistoryCompareDrawer();
          showToast(t("history.toast_cleared", { n: r.removed }), "success");
          await loadHistory();
        } catch (err) {
          if (!isAbortError(err)) showToast(err.message, "error");
        }
      },
      { busyKey: "pending.clearing" }
    );
  });
  $("btn-queue-pill").addEventListener("click", () => {
    window.ZaoNav.activateTab("tab-btn-history", { focusTarget: "panel" });
  });

  function refreshPanelStatusBadge(panelId) {
    if (panelId === "panel-encode" && state.lastEncodeStatus) {
      applyJobBadge($("encode-status-badge"), state.lastEncodeStatus, state.lastEncodeQueuePos || 0);
    }
    if (panelId === "panel-train" && state.lastTrainStatus) {
      applyJobBadge($("train-status-badge"), state.lastTrainStatus, state.lastTrainQueuePos || 0, {
        runningLabel: t("train.status_training"),
        doneLabel: t("train.status_done"),
      });
    }
    if (panelId === "panel-train" && state.lastPredictStatus) {
      applyJobBadge($("pred-status-badge"), state.lastPredictStatus, state.lastPredictQueuePos || 0);
    }
    if (panelId === "panel-search" && state.lastSearchStatus) {
      applyJobBadge($("search-status-badge"), state.lastSearchStatus, state.lastSearchQueuePos || 0, {
        doneLabel: t("common.complete"),
      });
    }
    if (panelId === "panel-cluster" && state.lastClusterStatus) {
      applyJobBadge($("cluster-status-badge"), state.lastClusterStatus, state.lastClusterQueuePos || 0, {
        doneLabel: t("common.complete"),
      });
    }
    if (panelId === "panel-egmof" && state.lastEgmofGenStatus) {
      applyJobBadge($("egmof-gen-status-badge"), state.lastEgmofGenStatus, state.lastEgmofGenQueuePos || 0);
    }
    if (panelId === "panel-egmof" && state.lastEgmofCifStatus) {
      applyJobBadge($("egmof-cif-status-badge"), state.lastEgmofCifStatus, state.lastEgmofCifQueuePos || 0);
    }
  }

  function rerenderPanelForLang(panelId) {
    if (panelId === "panel-encode") {
      renderEncodeRecommendations();
      renderCleanUndoBar("encode");
      if (state.lastInspect) {
        renderInspectResult(state.lastInspect);
      } else {
        $("inspect-summary").textContent = t("encode.inspect_waiting");
        $("inspect-grid").innerHTML = `<div class="empty-state">${escapeHtml(t("encode.inspect_empty"))}</div>`;
      }
      if (state.lastEncodeResult) {
        renderEncodeResults(state.lastEncodeResult, { resetPage: false, refreshLibraries: false, preserveSelection: true, persist: false });
      }
    } else if (panelId === "panel-train") {
      renderHwAutoAppliedBadge();
      renderTrainModelNameCollisionHint();
      renderTrainRecommendations();
      if (state.lastSystem && state.lastSystemOk) {
        renderModelsDropdown(state.lastSystem.models || [], null, true);
      } else {
        renderPredictModelSummary();
      }
      renderPredictRecommendations();
      if (state.libraries) renderReuseLibraryDropdowns({ refreshMatch: false });
      if (state.trainLibraryMatchState) {
        renderLibraryMatchStatus($("tr-library-match-status"), state.trainLibraryMatchState);
      }
      if (state.predictLibraryMatchState) {
        renderLibraryMatchStatus($("pred-library-match-status"), state.predictLibraryMatchState);
      }
      if (state.lastTrainDatasetInfo) {
        renderTrainDatasetStatus({ refreshMatch: false });
      }
      if (state.lastTrainResult) renderTrainResults(state.lastTrainResult, { persist: false });
      if (state.lastPredictResult) {
        renderPredictResults(state.lastPredictResult, { preserveSelection: true, resetPage: false, persist: false });
      } else {
        updatePredictFilterResetUi();
      }
    } else if (panelId === "panel-scaffold") {
      updateScaffoldParamLabel();
      renderScaffoldRecommendations();
      renderCleanUndoBar("scaffold");
      if (state.lastScaffoldResult) renderScaffoldResults(state.lastScaffoldResult, { preserveSelection: true, resetPage: false, persist: false });
    } else if (panelId === "panel-egmof") {
      renderEgmofRecommendations();
      if (state.egmofStatus) renderEgmofStatus(state.egmofStatus);
      if (state.egmofExtracted) {
        renderEgmofExtraction(state.egmofExtracted, state.lastEgmofMetrics, state.egmofMofCsvName, {
          preserveSelection: true,
          resetPage: false,
          persist: false,
        });
      } else if (state.egmofMofs.length) {
        renderEgmofMofs(state.egmofMofs, state.lastEgmofMetrics, state.egmofMofCsvName, {
          preserveSelection: true,
          resetPage: false,
          persist: false,
        });
      }
    } else if (panelId === "panel-search") {
      renderSearchRecommendations();
      renderCleanUndoBar("search");
      updateSearchQueryCount();
      if (state.libraries) renderLibraryDropdowns();
      if (state.lastLibraryMolecules) renderLibraryMolecules(state.lastLibraryMolecules);
      else if (state.molPending) updateMoleculePager(null);
      updateSearchMinScoreVal();
      if (state.lastSearchResult) renderSearchResults(state.lastSearchResult, { preserveSelection: true, resetPage: false, persist: false });
    } else if (panelId === "panel-cluster") {
      renderClusterRecommendations();
      if (state.libraries) renderLibraryDropdowns();
      if (state.lastClusterResult) renderClusterResults(state.lastClusterResult, { preserveSelection: true, resetPage: false, persist: false });
    } else if (panelId === "panel-history") {
      if (state.lastQueue) renderQueue(state.lastQueue, { forceStatusUpdate: true });
      if (state.lastHistory) renderHistoryData(state.lastHistory);
    } else if (panelId === "panel-system") {
      if (state.lastSystem && state.lastSystemOk) {
        renderSystemTab(state.lastSystem, true);
      } else {
        renderSystemLibrariesTable(true);
        renderSystemOutputsTable(true);
      }
    }
    refreshPanelStatusBadge(panelId);
  }

  // ---------------------------------------------------------------------------
  // Keyboard Shortcuts & Help Popover
  // ---------------------------------------------------------------------------

  const WORKFLOW_TAB_IDS = [
    "tab-btn-encode",
    "tab-btn-search",
    "tab-btn-cluster",
    "tab-btn-train",
    "tab-btn-scaffold",
    "tab-btn-egmof",
    "tab-btn-history",
    "tab-btn-theory",
    "tab-btn-system",
    "tab-btn-wavelens",
  ];

  const WORKFLOW_TAB_KEYS = {
    "tab-btn-encode": "nav.encode",
    "tab-btn-search": "nav.search",
    "tab-btn-cluster": "nav.cluster",
    "tab-btn-train": "nav.train",
    "tab-btn-scaffold": "nav.scaffold",
    "tab-btn-egmof": "nav.egmof",
    "tab-btn-history": "nav.history",
    "tab-btn-theory": "nav.theory",
    "tab-btn-system": "nav.system",
    "tab-btn-wavelens": "nav.wavelens",
  };

  function setShortcutPopoverOpen(open) {
    const pop = $("shortcut-popover");
    const btn = $("btn-shortcuts-help");
    if (!pop || !btn) return;
    pop.classList.toggle("hidden", !open);
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) $("btn-close-shortcuts")?.focus();
  }

  function isTextInputTarget(el) {
    if (!el) return false;
    const tag = el.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(el.isContentEditable);
  }

  function getActivePrimaryRunButton(focusEl) {
    const panel = document.querySelector(".tab-panel.active");
    if (!panel) return null;
    const activeEl = focusEl === undefined ? document.activeElement : focusEl;
    switch (panel.id) {
      case "panel-encode":
        return $("btn-run-encode");
      case "panel-search":
        return $("btn-run-search");
      case "panel-cluster":
        return $("btn-run-cluster");
      case "panel-train": {
        const predCard = $("card-predict");
        if (predCard && activeEl && predCard.contains(activeEl)) {
          return $("btn-run-predict");
        }
        return $("btn-run-train");
      }
      case "panel-scaffold":
        return $("btn-run-scaffold");
      case "panel-egmof": {
        const mofResults = $("egmof-mof-results");
        if (mofResults && !mofResults.classList.contains("hidden") && activeEl && mofResults.contains(activeEl)) {
          return $("btn-egmof-build-cif");
        }
        const mofInput = $("egmof-mof-input");
        const linkerCard = $("card-egmof-linkers") || $("btn-extract-linkers")?.closest(".card");
        if (activeEl && ((mofInput && (activeEl === mofInput || mofInput.contains(activeEl))) || (linkerCard && linkerCard.contains(activeEl)))) {
          return $("btn-extract-linkers");
        }
        return $("btn-run-egmof-gen");
      }
      case "panel-wavelens":
        return {
          isVirtualAction: true,
          id: "btn-wavelens-compute",
          labelKey: "cmd.act_wavelens_calculate",
          click: () => sendLens({ kind: "wl-command", command: "calculate" }),
        };
      default:
        return null;
    }
  }

  // Command Palette (Ctrl+K / Cmd+K)
  const CMD_ASSET_GROUP_LIMIT = 6;
  const PRIMARY_RUN_LABEL_KEYS = {
    "btn-run-encode": "encode.run_btn",
    "btn-run-search": "search.run_btn",
    "btn-run-cluster": "cluster.run_btn",
    "btn-run-train": "train.run_btn",
    "btn-run-predict": "predict.run_btn",
    "btn-run-scaffold": "scaffold.run_btn",
    "btn-run-egmof-gen": "egmof.run_gen",
    "btn-egmof-build-cif": "egmof.build_cif",
    "btn-extract-linkers": "egmof.extract_btn",
    "btn-wavelens-compute": "cmd.act_wavelens_calculate",
  };
  const PANEL_ADVISOR_BUTTONS = {
    "panel-encode": "btn-apply-encode-rec",
    "panel-train": "btn-apply-train-rec",
    "panel-scaffold": "btn-apply-scaffold-rec",
    "panel-egmof": "btn-apply-egmof-rec",
    "panel-search": "btn-apply-search-rec",
    "panel-cluster": "btn-apply-cluster-rec",
  };
  const PANEL_STUDIO_BUTTONS = {
    "panel-encode": "btn-studio-encode",
    "panel-train": "btn-studio-pred",
    "panel-scaffold": "btn-studio-scaffold",
    "panel-search": "btn-studio-search",
  };
  const PANEL_DECIMER_BUTTONS = {
    "panel-encode": "btn-decimer-encode",
    "panel-train": "btn-decimer-pred",
    "panel-scaffold": "btn-decimer-scaffold",
    "panel-search": "btn-decimer-search",
  };
  const JOB_SLOT_CANCEL_BUTTONS = {
    encode: "btn-cancel-encode",
    train: "btn-cancel-train",
    predict: "btn-cancel-predict",
    search: "btn-cancel-search",
    cluster: "btn-cancel-cluster",
    egmof_generate: "btn-cancel-egmof-gen",
    egmof_cif: "btn-cancel-egmof-cif",
  };
  const PANEL_JOB_SLOTS = {
    "panel-encode": ["encode"],
    "panel-train": ["train", "predict"],
    "panel-search": ["search"],
    "panel-cluster": ["cluster"],
    "panel-scaffold": ["scaffold"],
    "panel-egmof": ["egmof_generate", "egmof_cif"],
    "panel-wavelens": ["quantum"],
  };

  const commandPalette = {
    dialog: $("command-palette"),
    input: $("command-palette-input"),
    status: $("command-palette-status"),
    list: $("command-palette-list"),
    empty: $("command-palette-empty"),
    items: [],
    activeIndex: 0,
    prevFocus: null,
    activePanelId: null,
    primaryRunButton: null,
    restoreOnClose: true,
    refreshToken: 0,
    loadingAssets: false,
    statusError: "",
    emptyAnnounced: false,
  };

  function resetCommandPaletteEmptyState() {
    cancelAnnounce(commandPalette.empty);
    commandPalette.emptyAnnounced = false;
    commandPalette.empty?.classList.add("hidden");
  }

  function resetCommandPaletteAriaOnClose() {
    resetCommandPaletteEmptyState();
    commandPalette.input?.setAttribute("aria-expanded", "false");
    commandPalette.input?.removeAttribute("aria-activedescendant");
  }

  function syncCommandPaletteStatus() {
    if (commandPalette.dialog) {
      commandPalette.dialog.setAttribute(
        "aria-busy",
        commandPalette.loadingAssets ? "true" : "false"
      );
    }
    const statusEl = commandPalette.status;
    if (!statusEl) return;
    if (commandPalette.loadingAssets) {
      statusEl.classList.remove("hidden", "is-error");
      statusEl.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span><span>${escapeHtml(t("cmd.loading_assets"))}</span>`;
      return;
    }
    if (commandPalette.statusError) {
      statusEl.classList.remove("hidden");
      statusEl.classList.add("is-error");
      statusEl.textContent = commandPalette.statusError;
      return;
    }
    statusEl.classList.add("hidden");
    statusEl.classList.remove("is-error");
    statusEl.textContent = "";
  }

  function isCommandButtonAvailable(btn) {
    if (!btn) return false;
    if (btn.isVirtualAction) return true;
    if (
      btn.disabled ||
      btn.getAttribute("aria-disabled") === "true" ||
      btn.getAttribute("aria-busy") === "true" ||
      activePendingControls.has(btn)
    ) {
      return false;
    }
    if (btn.classList.contains("hidden")) return false;
    if (btn.closest(".hidden")) return false;
    return true;
  }

  function getPrimaryActionLabel(btn) {
    if (!btn) return "";
    if (btn.labelKey) return t(btn.labelKey);
    const key = PRIMARY_RUN_LABEL_KEYS[btn.id];
    if (key) return t(key);
    const clone = btn.cloneNode(true);
    clone.querySelectorAll("kbd").forEach((k) => k.remove());
    return (clone.textContent || "").trim();
  }

  function loadEncodePresetByKey(key, preset) {
    if (!preset || !Array.isArray(preset.items)) return;
    activateTab("tab-btn-encode", { focusTarget: "panel" });
    const sel = $("encode-preset-select");
    if (sel && Array.from(sel.options).some((opt) => opt.value === key)) {
      sel.value = key;
    }
    $("encode-smiles-input").value = formatMoleculeLines(preset.items);
    clearFieldError($("encode-smiles-input"));
    encodeImporter.reset();
    runInspect();
    saveWorkbenchState();
  }

  function buildCommandPaletteItems() {
    const activePanelId = commandPalette.activePanelId || document.querySelector(".tab-panel.active")?.id || null;
    const primaryBtn = commandPalette.primaryRunButton || getActivePrimaryRunButton(commandPalette.prevFocus);

    const tabItems = WORKFLOW_TAB_IDS.map((tabId, idx) => {
      const label = t(WORKFLOW_TAB_KEYS[tabId] || tabId);
      const shortcut = `Alt+${(idx + 1) % 10}`;
      return {
        id: `cmd-tab-${idx + 1}`,
        group: t("cmd.group_tabs"),
        label,
        hint: shortcut,
        keywords: `${label} ${tabId} ${shortcut}`.toLowerCase(),
        run: () => activateTab(tabId, { focusTarget: "panel" }),
      };
    });

    const quickActions = [];
    if (isCommandButtonAvailable(primaryBtn)) {
      const targetLabel = getPrimaryActionLabel(primaryBtn);
      const primaryLabel = targetLabel
        ? t("cmd.act_run_primary_target", { target: targetLabel })
        : t("cmd.act_run_primary");
      quickActions.push({
        id: "cmd-act-run",
        group: t("cmd.group_actions"),
        label: primaryLabel,
        hint: "Ctrl+Enter",
        keywords: `${primaryLabel} ${t("cmd.act_run_primary")} ${targetLabel} ${primaryBtn.id} run execute primary ctrl+enter 运行 执行`.toLowerCase(),
        run: () => {
          if (primaryBtn && !primaryBtn.disabled) primaryBtn.click();
        },
      });
    }

    quickActions.push(
      {
        id: "cmd-act-theme",
        group: t("cmd.group_actions"),
        label: t("cmd.act_toggle_theme"),
        hint: "",
        keywords: `${t("cmd.act_toggle_theme")} theme dark light 主题 暗 亮`.toLowerCase(),
        run: () => $("btn-theme-toggle")?.click(),
      },
      {
        id: "cmd-act-lang",
        group: t("cmd.group_actions"),
        label: t("cmd.act_toggle_lang"),
        hint: "",
        keywords: `${t("cmd.act_toggle_lang")} language zh en english chinese 语言 中 英文`.toLowerCase(),
        run: () => $("btn-lang-toggle")?.click(),
      },
      {
        id: "cmd-act-vram",
        group: t("cmd.group_actions"),
        label: t("cmd.act_unload_vram"),
        hint: "",
        keywords: `${t("cmd.act_unload_vram")} vram gpu cuda mps memory 显存 释放`.toLowerCase(),
        run: () => $("btn-unload-vram")?.click(),
      },
      {
        id: "cmd-act-outputs",
        group: t("cmd.group_actions"),
        label: t("cmd.act_open_outputs"),
        hint: "",
        keywords: `${t("cmd.act_open_outputs")} outputs folder directory 输出 目录 文件夹`.toLowerCase(),
        run: () => $("btn-open-outputs")?.click(),
      },
      {
        id: "cmd-act-refresh-sys",
        group: t("cmd.group_actions"),
        label: t("cmd.act_refresh_system"),
        hint: "",
        keywords: `${t("cmd.act_refresh_system")} refresh system status 刷新 环境 系统`.toLowerCase(),
        run: () => refreshSystem(true),
      },
      {
        id: "cmd-act-shortcuts",
        group: t("cmd.group_actions"),
        label: t("cmd.act_shortcuts"),
        hint: "Alt+/",
        keywords: `${t("cmd.act_shortcuts")} keyboard shortcuts help 快捷键 帮助`.toLowerCase(),
        run: () => setShortcutPopoverOpen(true),
      }
    );

    const workflowActions = [];
    const workflowGroup = t("cmd.group_workflow");

    const explicitWorkflowDefs = [
      {
        id: "cmd-wf-encode",
        btnId: "btn-run-encode",
        panelId: "panel-encode",
        tabId: "tab-btn-encode",
        label: t("cmd.act_run_encode"),
        hint: t("nav.encode"),
        keywords: "run encode molecules embeddings 编码 分子编码 开始编码",
      },
      {
        id: "cmd-wf-search",
        btnId: "btn-run-search",
        panelId: "panel-search",
        tabId: "tab-btn-search",
        label: t("cmd.act_run_search"),
        hint: t("nav.search"),
        keywords: "run similarity search nearest neighbors 检索 相似性检索 开始检索",
      },
      {
        id: "cmd-wf-cluster",
        btnId: "btn-run-cluster",
        panelId: "panel-cluster",
        tabId: "tab-btn-cluster",
        label: t("cmd.act_run_cluster"),
        hint: t("nav.cluster"),
        keywords: "run cluster diversity pick kmeans maxmin 聚类 挑选 开始聚类",
      },
      {
        id: "cmd-wf-scaffold",
        btnId: "btn-run-scaffold",
        panelId: "panel-scaffold",
        tabId: "tab-btn-scaffold",
        label: t("cmd.act_run_scaffold"),
        hint: t("nav.scaffold"),
        keywords: "run scaffold split murcko generic 骨架 划分 执行划分",
      },
      {
        id: "cmd-wf-train",
        btnId: "btn-run-train",
        panelId: "panel-train",
        tabId: "tab-btn-train",
        label: t("cmd.act_run_train"),
        hint: t("nav.train"),
        keywords: "run train model property 训练 建模 开始训练 模型",
      },
      {
        id: "cmd-wf-predict",
        btnId: "btn-run-predict",
        panelId: "panel-train",
        tabId: "tab-btn-train",
        label: t("cmd.act_run_predict"),
        hint: t("nav.train"),
        keywords: "run predict property inference 预测 性质预测 开始预测",
      },
      {
        id: "cmd-wf-egmof-gen",
        btnId: "btn-run-egmof-gen",
        panelId: "panel-egmof",
        tabId: "tab-btn-egmof",
        label: t("cmd.act_run_egmof_gen"),
        hint: t("nav.egmof"),
        keywords: "run egmof generate mof inverse 生成 逆向生成",
      },
      {
        id: "cmd-wf-egmof-cif",
        btnId: "btn-egmof-build-cif",
        panelId: "panel-egmof",
        tabId: "tab-btn-egmof",
        label: t("cmd.act_egmof_build_cif"),
        hint: t("nav.egmof"),
        keywords: "build egmof cif assemble mof 组装 结构",
      },
      {
        id: "cmd-wf-egmof-linkers",
        btnId: "btn-extract-linkers",
        panelId: "panel-egmof",
        tabId: "tab-btn-egmof",
        label: t("cmd.act_extract_linkers"),
        hint: t("nav.egmof"),
        keywords: "extract validate egmof linkers 配体 提取 校验",
      },
      {
        id: "cmd-wf-wavelens-calc",
        panelId: "panel-wavelens",
        tabId: "tab-btn-wavelens",
        label: t("cmd.act_wavelens_calculate"),
        hint: t("nav.wavelens"),
        keywords: "wavelens calculate pyscf quantum single point dft hf 量子 计算 新建计算 波函数",
        run: () => showLens({ kind: "wl-command", command: "calculate" }),
      },
      {
        id: "cmd-wf-wavelens-mode-single",
        panelId: "panel-wavelens",
        tabId: "tab-btn-wavelens",
        label: t("cmd.act_wavelens_mode_single"),
        hint: t("nav.wavelens"),
        keywords: "wavelens mode single 3d field isosurface orbital 三维 等值面 显示模式",
        run: () => showLens({ kind: "wl-command", command: "mode", mode: "single" }),
      },
      {
        id: "cmd-wf-wavelens-mode-split",
        panelId: "panel-wavelens",
        tabId: "tab-btn-wavelens",
        label: t("cmd.act_wavelens_mode_split"),
        hint: t("nav.wavelens"),
        keywords: "wavelens mode split compare side by side 双窗 对照 显示模式",
        run: () => showLens({ kind: "wl-command", command: "mode", mode: "split" }),
      },
      {
        id: "cmd-wf-wavelens-mode-diff",
        panelId: "panel-wavelens",
        tabId: "tab-btn-wavelens",
        label: t("cmd.act_wavelens_mode_diff"),
        hint: t("nav.wavelens"),
        keywords: "wavelens mode diff difference delta 差分 差分场 显示模式",
        run: () => showLens({ kind: "wl-command", command: "mode", mode: "diff" }),
      },
      {
        id: "cmd-wf-wavelens-mode-slice",
        panelId: "panel-wavelens",
        tabId: "tab-btn-wavelens",
        label: t("cmd.act_wavelens_mode_slice"),
        hint: t("nav.wavelens"),
        keywords: "wavelens mode slice 2d plane contour 二维 切片 显示模式",
        run: () => showLens({ kind: "wl-command", command: "mode", mode: "slice" }),
      },
      {
        id: "cmd-wf-wavelens-mode-map",
        panelId: "panel-wavelens",
        tabId: "tab-btn-wavelens",
        label: t("cmd.act_wavelens_mode_map"),
        hint: t("nav.wavelens"),
        keywords: "wavelens mode map esp surface electrostatic 表面 映射 静电势 显示模式",
        run: () => showLens({ kind: "wl-command", command: "mode", mode: "map" }),
      },
    ];

    explicitWorkflowDefs.forEach((def) => {
      if (typeof def.run === "function") {
        workflowActions.push({
          id: def.id,
          group: workflowGroup,
          label: def.label,
          hint: def.hint,
          keywords: `${def.label} ${def.hint} ${def.keywords}`.toLowerCase(),
          run: def.run,
        });
        return;
      }
      const btn = $(def.btnId);
      if (!isCommandButtonAvailable(btn)) return;
      workflowActions.push({
        id: def.id,
        group: workflowGroup,
        label: def.label,
        hint: def.hint,
        keywords: `${def.label} ${def.hint} ${def.keywords}`.toLowerCase(),
        run: () => {
          if (document.querySelector(".tab-panel.active")?.id !== def.panelId) {
            activateTab(def.tabId, { focusTarget: "none" });
          }
          if (!btn.disabled) btn.click();
        },
      });
    });

    // Context-aware Apply Advisor Recommendations
    const advisorBtnId = activePanelId ? PANEL_ADVISOR_BUTTONS[activePanelId] : null;
    const advisorBtn = advisorBtnId ? $(advisorBtnId) : null;
    if (isCommandButtonAvailable(advisorBtn)) {
      const label = t("cmd.act_apply_advisor");
      workflowActions.push({
        id: "cmd-wf-apply-advisor",
        group: workflowGroup,
        label,
        hint: t("rec.apply"),
        keywords: `${label} apply advisor recommendations 智能推荐 应用推荐 推荐 参数`.toLowerCase(),
        run: () => {
          if (!advisorBtn.disabled) advisorBtn.click();
        },
      });
    }

    // Context-aware Open Molecule Studio
    const studioBtnId = (activePanelId && PANEL_STUDIO_BUTTONS[activePanelId]) || "btn-studio-encode";
    const studioBtn = $(studioBtnId);
    const isBtnNotBusy = (el) =>
      Boolean(
        el &&
        !el.disabled &&
        el.getAttribute("aria-disabled") !== "true" &&
        el.getAttribute("aria-busy") !== "true" &&
        !activePendingControls.has(el)
      );
    const studioAvailable =
      isCommandButtonAvailable(studioBtn) ||
      (activePanelId === "panel-search" && Boolean(isBtnNotBusy(studioBtn) && !studioBtn.classList.contains("hidden")));
    if (studioAvailable) {
      const label = t("cmd.act_open_studio");
      workflowActions.push({
        id: "cmd-wf-studio",
        group: workflowGroup,
        label,
        hint: t("studio.open"),
        keywords: `${label} open molecule studio 2d 3d conformer 分子工作室 工作室 构象`.toLowerCase(),
        run: () => {
          if (activePanelId === "panel-search" && state.searchMode !== "new") setSearchMode("new");
          if (isBtnNotBusy(studioBtn)) studioBtn.click();
        },
      });
    }

    // Context-aware Open DECIMER OCR
    const decimerBtnId = (activePanelId && PANEL_DECIMER_BUTTONS[activePanelId]) || "btn-decimer-encode";
    const decimerBtn = $(decimerBtnId);
    const decimerAvailable =
      isCommandButtonAvailable(decimerBtn) ||
      (activePanelId === "panel-search" && Boolean(isBtnNotBusy(decimerBtn) && !decimerBtn.classList.contains("hidden")));
    if (decimerAvailable) {
      const label = t("cmd.act_open_decimer");
      workflowActions.push({
        id: "cmd-wf-decimer",
        group: workflowGroup,
        label,
        hint: "DECIMER",
        keywords: `${label} open decimer ocr pdf image structure 识别 结构图 图片`.toLowerCase(),
        run: () => {
          if (activePanelId === "panel-search" && state.searchMode !== "new") setSearchMode("new");
          if (isBtnNotBusy(decimerBtn)) decimerBtn.click();
        },
      });
    }

    // Context-aware Cancel Active / Queued Job(s) and Workflow Chain
    const cancelByJobId = new Map();
    const queueSnap = state.lastQueue;
    const queueJobs = [];
    if (queueSnap && typeof queueSnap === "object") {
      if (queueSnap.running) queueJobs.push(queueSnap.running);
      if (Array.isArray(queueSnap.queued)) queueJobs.push(...queueSnap.queued);
      if (Array.isArray(queueSnap.background)) queueJobs.push(...queueSnap.background);
    }
    queueJobs.forEach((job) => {
      if (!job || !job.job_id) return;
      if (job.cancellable === false || job.job_status === "cancelling") return;
      if (pendingCancellations.has(job.job_id)) return;
      if (cancelByJobId.has(job.job_id)) return;
      const slot = normalizeJobSlot(job.kind) || job.kind || "";
      cancelByJobId.set(job.job_id, {
        slot,
        jobId: job.job_id,
        jobLabel: typeof job.label === "string" ? job.label : "",
      });
    });
    Object.entries(activeJobIds).forEach(([slot, jobId]) => {
      if (!jobId || pendingCancellations.has(jobId) || cancelByJobId.has(jobId)) return;
      cancelByJobId.set(jobId, { slot: normalizeJobSlot(slot) || slot, jobId, jobLabel: "" });
    });
    const cancellableJobs = Array.from(cancelByJobId.values());
    const panelSlots = (activePanelId && PANEL_JOB_SLOTS[activePanelId]) || [];
    cancellableJobs.sort((a, b) => {
      const aMatch = panelSlots.includes(a.slot) ? 0 : 1;
      const bMatch = panelSlots.includes(b.slot) ? 0 : 1;
      return aMatch - bMatch;
    });
    cancellableJobs.forEach(({ slot, jobId, jobLabel }, idx) => {
      const kind = kindLabel(slot);
      const label = t("cmd.act_cancel_job", { kind });
      const cancelBtn = JOB_SLOT_CANCEL_BUTTONS[slot] ? $(JOB_SLOT_CANCEL_BUTTONS[slot]) : null;
      workflowActions.push({
        id: `cmd-wf-cancel-job-${idx}`,
        group: workflowGroup,
        label,
        hint: String(jobId).slice(0, 8),
        keywords: `${label} ${slot} ${jobId} ${jobLabel} cancel active queued job stop abort pyscf wavelens 取消 任务 停止`.toLowerCase(),
        run: () => cancelJob(jobId, cancelBtn),
      });
    });

    const chainCancelBtn = $("btn-cancel-chain");
    if (isCommandButtonAvailable(chainCancelBtn)) {
      const label = t("cmd.act_cancel_chain");
      workflowActions.push({
        id: "cmd-wf-cancel-chain",
        group: workflowGroup,
        label,
        hint: t("chain.badge"),
        keywords: `${label} cancel workflow chain active job 取消 工作流 串联 任务`.toLowerCase(),
        run: () => {
          if (!chainCancelBtn.disabled) chainCancelBtn.click();
        },
      });
    }

    const chainRetryBtn = $("btn-retry-chain");
    if (isCommandButtonAvailable(chainRetryBtn)) {
      const label = t("cmd.act_retry_chain");
      workflowActions.push({
        id: "cmd-wf-retry-chain",
        group: workflowGroup,
        label,
        hint: t("chain.badge_paused"),
        keywords: `${label} retry paused workflow chain step 重试 暂停 工作流 串联 步骤`.toLowerCase(),
        run: () => {
          if (!chainRetryBtn.disabled) chainRetryBtn.click();
        },
      });
    }

    const chainContinueBtn = $("btn-continue-chain");
    if (isCommandButtonAvailable(chainContinueBtn)) {
      const label = t("cmd.act_continue_chain");
      workflowActions.push({
        id: "cmd-wf-continue-chain",
        group: workflowGroup,
        label,
        hint: t("chain.badge_checkpoint"),
        keywords: `${label} continue checkpoint workflow chain step 继续 检查点 工作流 串联 步骤`.toLowerCase(),
        run: () => {
          if (!chainContinueBtn.disabled) chainContinueBtn.click();
        },
      });
    }

    const chainDismissBtn = $("btn-dismiss-chain");
    if (isCommandButtonAvailable(chainDismissBtn)) {
      const label = t("cmd.act_dismiss_chain");
      const statusHint =
        state.workflowChain?.status === "completed"
          ? t("chain.badge_completed")
          : state.workflowChain?.status === "checkpoint"
            ? t("chain.badge_checkpoint")
            : t("chain.badge_paused");
      workflowActions.push({
        id: "cmd-wf-dismiss-chain",
        group: workflowGroup,
        label,
        hint: statusHint,
        keywords: `${label} dismiss workflow chain banner completed paused checkpoint 忽略 关闭 工作流 串联`.toLowerCase(),
        run: () => {
          if (!chainDismissBtn.disabled) chainDismissBtn.click();
        },
      });
    }

    const recipeGroup = t("cmd.group_recipes");
    const rankedRecipes = Object.values(WORKFLOW_RECIPES)
      .map((recipe, order) => {
        const readiness = evaluateRecipeReadiness(recipe.id);
        const panelMatch = Boolean(activePanelId && recipe.sourcePanel === activePanelId);
        const readinessRank = readiness.ready ? 0 : readiness.blocked ? 2 : 1;
        return { recipe, readiness, panelMatch, readinessRank, order };
      })
      .sort((a, b) => {
        if (a.panelMatch !== b.panelMatch) return a.panelMatch ? -1 : 1;
        if (a.readinessRank !== b.readinessRank) return a.readinessRank - b.readinessRank;
        return a.order - b.order;
      });
    rankedRecipes.forEach(({ recipe, readiness }) => {
      const label = t(recipe.labelKey);
      const badgeKey =
        readiness.status === "ready"
          ? "chain.readiness_ready"
          : readiness.status === "blocked"
            ? "chain.readiness_blocked"
            : "chain.readiness_missing";
      const badgeText = t(badgeKey);
      const stepFlow = recipe.steps.map((s) => chainStepLabel(s.target)).join(" → ");
      const subHint = !readiness.ready ? readiness.shortReason || readiness.reason : "";
      workflowActions.push({
        id: `cmd-recipe-${recipe.id}`,
        group: recipeGroup,
        label,
        badgeText,
        badgeStatus: readiness.status,
        subHint,
        hint: stepFlow,
        keywords: `${label} ${recipe.id} ${recipe.keywords || ""} ${badgeText} ${subHint} recipe workflow chain 配方 工作流 串联`.toLowerCase(),
        run: (ctx = {}) => {
          const latest = evaluateRecipeReadiness(recipe.id);
          if (latest.ready) {
            return runWorkflowRecipe(recipe.id, { triggerEl: ctx.triggerEl || null });
          }
          if (latest.status === "missing" && recipe.sourceTabId) {
            activateTab(recipe.sourceTabId, { focusTarget: "panel" });
            if (recipe.sourceFocusId) {
              const focusEl = $(recipe.sourceFocusId);
              if (focusEl && typeof focusEl.scrollIntoView === "function") {
                focusEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
              }
            }
            showToast(latest.reason || t("chain.already_active"), "info");
            return false;
          }
          showToast(latest.reason || t("chain.already_active"), "info");
          return false;
        },
      });
    });

    // Dynamic cached workspace assets (no network calls)
    const dynamicItems = [];

    // 1. Saved models from state.modelsByName
    const models = Object.values(state.modelsByName || {}).filter((m) => m && m.name);
    const modelGroup = t("cmd.group_models");
    models.forEach((m, idx) => {
      const score = formatModelPrimaryScore(m);
      const hintParts = [m.task_type, score].filter(Boolean);
      const hint = hintParts.join(" · ") || t("nav.train");
      dynamicItems.push({
        id: `cmd-model-${idx}`,
        group: modelGroup,
        dynamicGroup: "models",
        label: m.name,
        hint,
        keywords: `${m.name} ${m.task_type || ""} ${m.engine || ""} ${score} model predict 模型 预测`.toLowerCase(),
        run: () => handoffToPanel("predict", { modelName: m.name, focusInput: true }),
      });
    });

    // 2. Usable libraries from state.libraries
    const libraries = (state.libraries || []).filter((lib) => lib && lib.usable && lib.stem);
    const libGroup = t("cmd.group_libraries");
    const libTarget = activePanelId === "panel-cluster" ? "cluster" : "search";
    const libTargetLabel = libTarget === "cluster" ? t("nav.cluster") : t("nav.search");
    libraries.forEach((lib, idx) => {
      const rowsMeta = Number.isFinite(lib.rows) ? `${lib.rows}` : "";
      const hint = rowsMeta ? `${libTargetLabel} · ${rowsMeta}` : libTargetLabel;
      dynamicItems.push({
        id: `cmd-lib-${idx}`,
        group: libGroup,
        dynamicGroup: "libraries",
        label: lib.stem,
        hint,
        keywords: `${lib.stem} ${libTargetLabel} library embedding search cluster 表征库 向量库 检索 聚类`.toLowerCase(),
        run: () => handoffToPanel(libTarget, { library: lib.stem }),
      });
    });

    // 3. Demo presets from state.presets + bundled WaveLens examples
    const presetGroup = t("cmd.group_presets");
    let presetIdx = 0;
    if (state.presets && typeof state.presets === "object") {
      const encodePresets = state.presets.encode_presets;
      if (encodePresets && typeof encodePresets === "object") {
        Object.entries(encodePresets).forEach(([key, preset]) => {
          if (!preset || !Array.isArray(preset.items) || !preset.items.length) return;
          const label =
            key === "classic_drugs"
              ? t("encode.preset_classic")
              : key === "kinase_inhibitors"
                ? t("encode.preset_kinase")
                : preset.label || key;
          dynamicItems.push({
            id: `cmd-preset-${presetIdx++}`,
            group: presetGroup,
            dynamicGroup: "presets",
            label,
            hint: t("nav.encode"),
            keywords: `${label} ${key} ${preset.label || ""} preset demo encode 示例 编码`.toLowerCase(),
            run: () => loadEncodePresetByKey(key, preset),
          });
        });
      }
      if (Array.isArray(state.presets.train_demo_esol) && state.presets.train_demo_esol.length) {
        const label = t("train.load_esol");
        dynamicItems.push({
          id: `cmd-preset-${presetIdx++}`,
          group: presetGroup,
          dynamicGroup: "presets",
          label,
          hint: t("nav.train"),
          keywords: `${label} esol solubility train demo preset 水溶性 训练 建模 示例`.toLowerCase(),
          run: () => {
            activateTab("tab-btn-train", { focusTarget: "panel" });
            $("btn-load-esol-demo")?.click();
          },
        });
      }
      if (Array.isArray(state.presets.scaffold_preset) && state.presets.scaffold_preset.length) {
        const label = t("scaffold.load_preset");
        dynamicItems.push({
          id: `cmd-preset-${presetIdx++}`,
          group: presetGroup,
          dynamicGroup: "presets",
          label,
          hint: t("nav.scaffold"),
          keywords: `${label} scaffold murcko generic demo preset 骨架 示例`.toLowerCase(),
          run: () => {
            activateTab("tab-btn-scaffold", { focusTarget: "panel" });
            $("btn-load-scaffold-preset")?.click();
          },
        });
      }
    }
    const wavelensPresets = [
      { key: "butadiene", labelKey: "cmd.preset_wavelens_butadiene", kw: "butadiene 1,3-butadiene c4h6 1,3-丁二烯 丁二烯" },
      { key: "formaldehyde", labelKey: "cmd.preset_wavelens_formaldehyde", kw: "formaldehyde ch2o 甲醛" },
      { key: "pyridine", labelKey: "cmd.preset_wavelens_pyridine", kw: "pyridine c5h5n 吡啶" },
      { key: "water", labelKey: "cmd.preset_wavelens_water", kw: "water h2o 水" },
      { key: "oxygen", labelKey: "cmd.preset_wavelens_oxygen", kw: "oxygen triplet o2 uks 三重态氧气 氧气" },
    ];
    wavelensPresets.forEach((item) => {
      const label = t(item.labelKey);
      dynamicItems.push({
        id: `cmd-preset-wavelens-${item.key}`,
        group: presetGroup,
        dynamicGroup: "presets",
        label,
        hint: t("nav.wavelens"),
        keywords: `${label} ${item.key} ${item.kw} wavelens example sample preset quantum 波函数 示例`.toLowerCase(),
        run: () => showLens({ kind: "wl-command", command: "sample", sample: item.key }),
      });
    });

    // 4. Recent replayable runs from dedicated unfiltered state.paletteHistory.records
    const historyRecords = (state.paletteHistory?.records || []).filter((rec) => recordHasReplay(rec));
    const historyGroup = t("cmd.group_history");
    historyRecords.forEach((rec, idx) => {
      const kind = kindLabel(rec.kind || rec.kind_label);
      let detail = "";
      let extraKeywords = "";
      if (rec.kind === "quantum") {
        const qName = rec.params?.name || rec.summary?.name || rec.replay?.name || "";
        const qSmiles = rec.params?.smiles || rec.summary?.smiles || rec.replay?.smiles || "";
        const qMethod = rec.params?.method || rec.summary?.method || rec.replay?.method || "";
        const qBasis = rec.params?.basis || rec.summary?.basis || rec.replay?.basis || "";
        const qModel = rec.summary?.model || rec.params?.model || "";
        const methodBasis = [qMethod, qBasis].filter(Boolean).join("/");
        detail = [qName || qSmiles, methodBasis].filter(Boolean).join(" · ") || rec.job_id || "";
        extraKeywords = `${qName} ${qSmiles} ${qMethod} ${qBasis} ${methodBasis} ${qModel} wavelens pyscf`;
      } else {
        detail =
          rec.replay?.model_name ||
          rec.replay?.save_prefix ||
          rec.replay?.library ||
          rec.params?.["模型"] ||
          rec.params?.model_name ||
          rec.params?.["前缀"] ||
          rec.params?.save_prefix ||
          rec.params?.["特征库"] ||
          rec.params?.library ||
          rec.job_id ||
          "";
      }
      const label = detail ? `${kind} · ${detail}` : kind;
      const hint = rec.finished_text || (rec.job_id ? String(rec.job_id).slice(0, 8) : "");
      dynamicItems.push({
        id: `cmd-history-${idx}`,
        group: historyGroup,
        dynamicGroup: "history",
        label,
        hint,
        keywords: `${label} ${extraKeywords} ${rec.job_id || ""} ${rec.kind || ""} ${rec.status || ""} ${hint} history recent replay 历史 最近 复现`.toLowerCase(),
        run: () => replayHistoryRecord(rec, { autoRun: false }),
      });
    });

    return tabItems.concat(quickActions, workflowActions, dynamicItems);
  }

  function updateCommandPaletteActiveItem(nextIndex) {
    if (!commandPalette.list || !commandPalette.input) return;
    const total = commandPalette.items.length;
    if (!total) {
      commandPalette.activeIndex = 0;
      commandPalette.input.removeAttribute("aria-activedescendant");
      return;
    }
    const prevIndex = commandPalette.activeIndex;
    const clampedIndex = ((nextIndex % total) + total) % total;
    commandPalette.activeIndex = clampedIndex;

    if (prevIndex !== clampedIndex) {
      const prevNode = commandPalette.list.querySelector(`[data-cmd-idx="${prevIndex}"]`);
      if (prevNode) {
        prevNode.classList.remove("is-active");
        prevNode.setAttribute("aria-selected", "false");
      }
    }

    const nextNode = commandPalette.list.querySelector(`[data-cmd-idx="${clampedIndex}"]`);
    if (nextNode) {
      nextNode.classList.add("is-active");
      nextNode.setAttribute("aria-selected", "true");
      if (typeof nextNode.scrollIntoView === "function") {
        nextNode.scrollIntoView({ block: "nearest" });
      }
    }

    const activeItem = commandPalette.items[clampedIndex];
    if (activeItem) {
      commandPalette.input.setAttribute("aria-activedescendant", activeItem.id);
    } else {
      commandPalette.input.removeAttribute("aria-activedescendant");
    }
  }

  function renderCommandPaletteList({ preserveSelection = false } = {}) {
    if (!commandPalette.list || !commandPalette.input) return;
    const prevActiveItem = preserveSelection ? commandPalette.items[commandPalette.activeIndex] || null : null;
    const query = commandPalette.input.value.trim().toLowerCase();
    const allItems = buildCommandPaletteItems();
    const matched = query
      ? allItems.filter((item) => item.label.toLowerCase().includes(query) || item.keywords.includes(query))
      : allItems;
    const dynamicCounts = Object.create(null);
    const filtered = matched.filter((item) => {
      if (!item.dynamicGroup || item.dynamicGroup === "presets") return true;
      const next = (dynamicCounts[item.dynamicGroup] || 0) + 1;
      dynamicCounts[item.dynamicGroup] = next;
      return next <= CMD_ASSET_GROUP_LIMIT;
    });
    commandPalette.items = filtered;

    if (prevActiveItem && filtered.length) {
      const exactIdx = filtered.findIndex(
        (item) => item.id === prevActiveItem.id && item.label === prevActiveItem.label
      );
      const idIdx = exactIdx >= 0 ? exactIdx : filtered.findIndex((item) => item.id === prevActiveItem.id);
      if (idIdx >= 0) {
        commandPalette.activeIndex = idIdx;
      } else if (commandPalette.activeIndex < 0 || commandPalette.activeIndex >= filtered.length) {
        commandPalette.activeIndex = 0;
      }
    } else if (commandPalette.activeIndex < 0 || commandPalette.activeIndex >= filtered.length) {
      commandPalette.activeIndex = 0;
    }

    if (!filtered.length) {
      commandPalette.list.innerHTML = "";
      commandPalette.input.setAttribute("aria-expanded", "false");
      commandPalette.input.removeAttribute("aria-activedescendant");
      if (commandPalette.loadingAssets) {
        resetCommandPaletteEmptyState();
      } else {
        commandPalette.empty?.classList.remove("hidden");
        if (!commandPalette.emptyAnnounced) {
          commandPalette.emptyAnnounced = true;
          announceTo(commandPalette.empty, t("cmd.empty"));
        }
      }
      return;
    }

    resetCommandPaletteEmptyState();
    commandPalette.input.setAttribute("aria-expanded", "true");
    let lastGroup = "";
    const parts = [];
    filtered.forEach((item, idx) => {
      if (item.group !== lastGroup) {
        lastGroup = item.group;
        parts.push(`<li class="command-palette-group" role="presentation">${escapeHtml(item.group)}</li>`);
      }
      const active = idx === commandPalette.activeIndex;
      const badgeHtml = item.badgeText
        ? `<span class="command-palette-badge is-${escapeHtml(item.badgeStatus || "ready")}">${escapeHtml(item.badgeText)}</span>`
        : "";
      const subHintHtml = item.subHint
        ? `<span class="command-palette-item-subhint">${escapeHtml(item.subHint)}</span>`
        : "";
      const mainHtml =
        badgeHtml || subHintHtml
          ? `<span class="command-palette-item-main"><span class="command-palette-item-body"><span class="command-palette-item-title-row"><span>${escapeHtml(item.label)}</span>${badgeHtml}</span>${subHintHtml}</span></span>`
          : `<span class="command-palette-item-main">${escapeHtml(item.label)}</span>`;
      const readinessAttr = item.badgeStatus ? ` data-readiness="${escapeHtml(item.badgeStatus)}"` : "";
      parts.push(
        `<li id="${escapeHtml(item.id)}" class="command-palette-item${active ? " is-active" : ""}" role="option" aria-selected="${active ? "true" : "false"}" data-cmd-idx="${idx}"${readinessAttr}>` +
          mainHtml +
          (item.hint ? `<span class="command-palette-item-hint"><kbd>${escapeHtml(item.hint)}</kbd></span>` : "") +
          `</li>`
      );
    });
    commandPalette.list.innerHTML = parts.join("");
    const activeItem = filtered[commandPalette.activeIndex];
    if (activeItem) {
      commandPalette.input.setAttribute("aria-activedescendant", activeItem.id);
      const activeNode = commandPalette.list.querySelector(`[data-cmd-idx="${commandPalette.activeIndex}"]`);
      if (activeNode && typeof activeNode.scrollIntoView === "function") {
        activeNode.scrollIntoView({ block: "nearest" });
      }
    }
  }

  function refreshCommandPaletteAssets() {
    const needsLibraries = !state.librariesLoaded || state.librariesStale;
    const needsHistory = !state.paletteHistoryLoaded || state.paletteHistoryStale;
    if (!needsLibraries && !needsHistory) {
      commandPalette.loadingAssets = false;
      syncCommandPaletteStatus();
      return;
    }

    const token = ++commandPalette.refreshToken;
    const prevLibLoadedAt = state.librariesLoadedAt;
    const prevHistLoadedAt = state.paletteHistoryLoadedAt;
    commandPalette.loadingAssets = true;
    commandPalette.statusError = "";
    syncCommandPaletteStatus();
    if (!commandPalette.items.length) {
      renderCommandPaletteList({ preserveSelection: true });
    }

    const rerenderIfCurrent = () => {
      if (token !== commandPalette.refreshToken || !commandPalette.dialog?.open) return;
      renderCommandPaletteList({ preserveSelection: true });
    };

    const pending = [];
    if (needsLibraries) {
      pending.push(
        ensureLibrariesLoaded({ loadMolecules: false, silent: true }).then(() => {
          if (state.librariesLoadedAt !== prevLibLoadedAt) {
            rerenderIfCurrent();
          }
        })
      );
    }
    if (needsHistory) {
      pending.push(
        ensurePaletteHistoryLoaded().then(() => {
          if (state.paletteHistoryLoadedAt !== prevHistLoadedAt) {
            rerenderIfCurrent();
          }
        })
      );
    }

    Promise.allSettled(pending).then(() => {
      if (token !== commandPalette.refreshToken || !commandPalette.dialog?.open) return;
      commandPalette.loadingAssets = false;
      syncCommandPaletteStatus();
      renderCommandPaletteList({ preserveSelection: true });
    });
  }

  function openCommandPalette() {
    const dlg = commandPalette.dialog;
    if (!dlg || dlg.open) return;
    const prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    commandPalette.prevFocus = prevFocus;
    commandPalette.activePanelId = document.querySelector(".tab-panel.active")?.id || null;
    commandPalette.primaryRunButton = getActivePrimaryRunButton(prevFocus);
    commandPalette.restoreOnClose = true;
    commandPalette.activeIndex = 0;
    commandPalette.refreshToken += 1;
    commandPalette.loadingAssets = false;
    commandPalette.statusError = "";
    resetCommandPaletteEmptyState();
    syncCommandPaletteStatus();
    if (commandPalette.input) commandPalette.input.value = "";
    renderCommandPaletteList();
    if (typeof dlg.showModal === "function") {
      dlg.showModal();
    } else {
      dlg.setAttribute("open", "");
    }
    commandPalette.input?.focus();
    refreshCommandPaletteAssets();
  }

  function closeCommandPalette(restoreFocus = true) {
    const dlg = commandPalette.dialog;
    if (!dlg || !dlg.open) return;
    commandPalette.refreshToken += 1;
    commandPalette.loadingAssets = false;
    commandPalette.statusError = "";
    resetCommandPaletteAriaOnClose();
    syncCommandPaletteStatus();
    commandPalette.restoreOnClose = restoreFocus;
    if (typeof dlg.close === "function") {
      dlg.close();
    } else {
      dlg.removeAttribute("open");
      const prev = commandPalette.prevFocus;
      commandPalette.prevFocus = null;
      commandPalette.activePanelId = null;
      commandPalette.primaryRunButton = null;
      commandPalette.restoreOnClose = true;
      if (restoreFocus && prev && prev.isConnected) {
        prev.focus();
      }
    }
  }

  function executeCommandPaletteIndex(idx) {
    const item = commandPalette.items[idx];
    if (!item) return;
    const triggerEl = commandPalette.prevFocus;
    closeCommandPalette(false);
    item.run({ triggerEl });
  }

  commandPalette.dialog?.addEventListener("close", () => {
    // A queued close can arrive after reopening or focusing another control.
    if (commandPalette.dialog.open) return;
    commandPalette.refreshToken += 1;
    commandPalette.loadingAssets = false;
    commandPalette.statusError = "";
    resetCommandPaletteAriaOnClose();
    syncCommandPaletteStatus();
    const prev = commandPalette.prevFocus;
    const shouldRestore = commandPalette.restoreOnClose;
    commandPalette.prevFocus = null;
    commandPalette.activePanelId = null;
    commandPalette.primaryRunButton = null;
    commandPalette.restoreOnClose = true;
    if (shouldRestore && prev?.isConnected && typeof prev.focus === "function" &&
        (!document.activeElement || document.activeElement === document.body ||
          commandPalette.dialog.contains(document.activeElement))) {
      prev.focus();
    }
  });

  commandPalette.dialog?.addEventListener("click", (e) => {
    if (e.target === commandPalette.dialog) {
      closeCommandPalette(true);
    }
  });

  commandPalette.input?.addEventListener("input", () => {
    commandPalette.activeIndex = 0;
    renderCommandPaletteList();
  });

  commandPalette.list?.addEventListener("click", (e) => {
    const li = e.target.closest("[data-cmd-idx]");
    if (!li) return;
    executeCommandPaletteIndex(Number(li.dataset.cmdIdx));
  });

  commandPalette.dialog?.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (commandPalette.items.length) {
        updateCommandPaletteActiveItem(commandPalette.activeIndex + 1);
      }
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      if (commandPalette.items.length) {
        updateCommandPaletteActiveItem(commandPalette.activeIndex - 1);
      }
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      executeCommandPaletteIndex(commandPalette.activeIndex);
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      closeCommandPalette(true);
    }
  });

  $("btn-shortcuts-help")?.addEventListener("click", (e) => {
    e.stopPropagation();
    const pop = $("shortcut-popover");
    if (!pop) return;
    setShortcutPopoverOpen(pop.classList.contains("hidden"));
  });

  $("btn-close-shortcuts")?.addEventListener("click", () => {
    setShortcutPopoverOpen(false);
    $("btn-shortcuts-help")?.focus();
  });

  document.addEventListener("click", (e) => {
    const pop = $("shortcut-popover");
    const btn = $("btn-shortcuts-help");
    if (!pop || pop.classList.contains("hidden")) return;
    if (!pop.contains(e.target) && (!btn || !btn.contains(e.target))) {
      setShortcutPopoverOpen(false);
    }
  });

  document.addEventListener("focusin", (e) => {
    const pop = $("shortcut-popover");
    const btn = $("btn-shortcuts-help");
    if (!pop || pop.classList.contains("hidden")) return;
    if (e.target instanceof Node && !pop.contains(e.target) && (!btn || !btn.contains(e.target))) {
      setShortcutPopoverOpen(false);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (
      e.defaultPrevented ||
      e.isComposing ||
      $("decimer-dialog").open ||
      $("history-compare-drawer")?.open ||
      $("cluster-member-drawer")?.open ||
      studio.open
    ) {
      return;
    }

    const paletteOpen = Boolean(commandPalette.dialog?.open);
    const popover = $("shortcut-popover");
    const popoverOpen = Boolean(popover && !popover.classList.contains("hidden"));

    // Ctrl+K / Cmd+K opens the command palette (suppressed while palette or shortcut popover is open)
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (e.key === "k" || e.key === "K" || e.code === "KeyK")) {
      if (e.repeat || paletteOpen || popoverOpen) return;
      e.preventDefault();
      openCommandPalette();
      return;
    }

    if (paletteOpen) return;

    // Ctrl+Enter / Cmd+Enter triggers the active panel's primary run action (even inside inputs)
    if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key === "Enter") {
      if (e.repeat || popoverOpen) return;
      const targetBtn = getActivePrimaryRunButton();
      if (isCommandButtonAvailable(targetBtn)) {
        e.preventDefault();
        targetBtn.click();
      }
      return;
    }

    // Escape closes the shortcut popover if open
    if (e.key === "Escape") {
      if (popoverOpen) {
        e.preventDefault();
        const active = document.activeElement;
        const btn = $("btn-shortcuts-help");
        const shouldRestoreFocus =
          !active ||
          active === document.body ||
          active === document.documentElement ||
          popover.contains(active) ||
          Boolean(btn && btn.contains(active));
        setShortcutPopoverOpen(false);
        if (shouldRestoreFocus) btn?.focus();
      }
      return;
    }

    // Ignore remaining shortcuts while focused inside form controls
    if (isTextInputTarget(e.target)) return;

    // Preserve existing shortcuts. WaveLens follows the nine original slots.
    if (e.altKey && !e.ctrlKey && !e.metaKey) {
      let idx = -1;
      if (e.key === "0" || e.code === "Digit0") {
        idx = 9;
      } else if (/^[1-9]$/.test(e.key)) {
        idx = Number(e.key) - 1;
      } else if (/^Digit[1-9]$/.test(e.code)) {
        idx = Number(e.code.slice(5)) - 1;
      }
      if (idx >= 0 && idx < WORKFLOW_TAB_IDS.length) {
        e.preventDefault();
        const tabId = WORKFLOW_TAB_IDS[idx];
        activateTab(tabId, { focusTarget: "tab" });
        return;
      }
    }

    // Alt+/ toggles the shortcut help popover
    if (e.altKey && !e.ctrlKey && !e.metaKey && (e.key === "/" || e.key === "?" || e.code === "Slash")) {
      if (popover) {
        e.preventDefault();
        const open = popover.classList.contains("hidden");
        setShortcutPopoverOpen(open);
        if (!open) $("btn-shortcuts-help")?.focus();
      }
    }
  });
  function rerenderOnLangChange() {
    clearDomSignatures();
    ZAO_ANNOUNCE.clear();
    muteDuring(() => {
      updateSessionStatusIndicator();
      if (state.lastSystem && state.lastSystemOk) {
        renderSystemTelemetry(state.lastSystem);
      } else if (state.lastSystemOk === false) {
        setDynamicText($("pill-vram"), t("gpu.disconnected"));
      }
      if (state.lastQueue) {
        renderQueueHeader(state.lastQueue);
        const busy = Boolean(state.lastQueue.running);
        const waiting = (state.lastQueue.queued || []).length;
        setDynamicText($("queue-meta"), busy ? t("history.queue_busy", { waiting }) : t("history.idle"));
      }
      if (state.egmofStatus) {
        renderEgmofStatusPills(state.egmofStatus);
      }
      state.smilesImporters.forEach((imp) => imp.rerender());
      renderPredictHoldoutBadge();

      const current = activePanelId();
      for (const panelId of ALL_APP_PANELS) {
        if (panelId === current) {
          dirtyTabs.lang.delete(panelId);
          if (panelId === "panel-encode") dirtyTabs.theme.delete(panelId);
          rerenderPanelForLang(panelId);
        } else {
          dirtyTabs.lang.add(panelId);
          refreshPanelStatusBadge(panelId);
        }
      }
      refreshBusyControlsOnLangChange();
      refreshToastOnLangChange();
      rerenderAllRecoveryBanners();
      renderWorkflowChainBanner();
      rerenderOpenRecipeReviewDialog();
      if (commandPalette.dialog?.open) {
        renderCommandPaletteList();
      }
      refreshFieldErrorsOnLangChange();
      updateDocumentTitle();
    });
  }

  window.addEventListener("zao-lang-change", rerenderOnLangChange);

  // Re-paint theme-dependent chart colours when the theme toggle flips.
  new MutationObserver(() => {
    const current = activePanelId();
    if (state.lastEncodeResult) {
      if (current === "panel-encode") {
        dirtyTabs.theme.delete("panel-encode");
        renderCosineHeatmap(state.lastEncodeResult.cosine);
        if ((state.lastEncodeResult.pca?.points?.length || 0) > CANVAS_MARK_THRESHOLD) {
          renderPcaPlot(state.lastEncodeResult.pca);
        }
      } else {
        dirtyTabs.theme.add("panel-encode");
      }
    }
    if (state.lastTrainResult && (state.lastTrainResult.parity?.length || 0) > CANVAS_MARK_THRESHOLD) {
      if (current === "panel-train") {
        dirtyTabs.theme.delete("panel-train");
        renderParityPlot(state.lastTrainResult.parity);
      } else {
        dirtyTabs.theme.add("panel-train");
      }
    }
    if (state.lastClusterResult && (state.lastClusterResult.pca?.points?.length || 0) > CANVAS_MARK_THRESHOLD) {
      if (current === "panel-cluster") {
        dirtyTabs.theme.delete("panel-cluster");
        renderClusterScatter(state.lastClusterResult, { preserveLegend: true });
      } else {
        dirtyTabs.theme.add("panel-cluster");
      }
    }
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  async function hydrateWorkflowChain() {
    if (state.workflowChain) return;
    const saved = await loadSnapshot("workflowChain");
    if (
      !saved ||
      typeof saved !== "object" ||
      !Array.isArray(saved.steps) ||
      !saved.steps.length ||
      !Number.isInteger(saved.currentIndex) ||
      saved.currentIndex < 0 ||
      saved.currentIndex >= saved.steps.length
    ) {
      return;
    }
    const chainId = typeof saved.chainId === "string" && saved.chainId ? saved.chainId : `chain_${++workflowChainSeq}`;
    const seqMatch = /^chain_(\d+)$/.exec(chainId);
    if (seqMatch) {
      workflowChainSeq = Math.max(workflowChainSeq, Number(seqMatch[1]));
    }
    const validStatuses = new Set(["running", "paused", "checkpoint", "completed"]);
    const hydratedStatus = validStatuses.has(saved.status) ? saved.status : "running";
    const hydratedPause =
      typeof saved.pauseBetweenSteps === "boolean"
        ? saved.pauseBetweenSteps
        : Boolean($("chain-pause-toggle")?.checked);
    const hydratedResults = Array.isArray(saved.stepResults)
      ? saved.stepResults.map((entry) =>
          entry && typeof entry === "object"
            ? {
                target: entry.target || "",
                jobId: entry.jobId || null,
                status: entry.status || "done",
                artifactName: entry.artifactName || "",
                tabId: entry.tabId || chainStepTabId(entry.target || ""),
              }
            : null
        )
      : [];
    state.workflowChain = {
      chainId,
      recipeId: typeof saved.recipeId === "string" && saved.recipeId ? saved.recipeId : null,
      pauseBetweenSteps: hydratedPause,
      steps: saved.steps,
      stepResults: hydratedResults,
      currentIndex: saved.currentIndex,
      waitingForSlot: hydratedStatus === "completed" ? null : (saved.waitingForSlot || saved.steps[saved.currentIndex]?.target || null),
      activeJobId: hydratedStatus === "running" ? (saved.activeJobId || null) : null,
      pendingSubmission: hydratedStatus === "running" ? Boolean(saved.pendingSubmission) : false,
      status: hydratedStatus,
      pauseReason: saved.pauseReason || null,
      pauseReasonI18n: saved.pauseReasonI18n || null,
      ...(typeof saved.trainLibrary === "string" ? { trainLibrary: saved.trainLibrary } : {}),
    };
    if (state.workflowChain.status === "running" && !state.workflowChain.activeJobId) {
      pauseWorkflowChain(t("chain.paused_interrupted"), { i18nKey: "chain.paused_interrupted" });
      return;
    }
    renderWorkflowChainBanner();
  }

  async function reattachActiveJobs(queueSnap) {
    const candidates = new Map();
    const stored = loadStoredActiveJobs();
    Object.entries(stored).forEach(([slot, jobId]) => {
      if (jobId) candidates.set(normalizeJobSlot(slot), jobId);
    });
    if (
      state.workflowChain &&
      state.workflowChain.status === "running" &&
      state.workflowChain.activeJobId &&
      state.workflowChain.waitingForSlot
    ) {
      candidates.set(normalizeJobSlot(state.workflowChain.waitingForSlot), state.workflowChain.activeJobId);
    }
    if (queueSnap) {
      const entries = [];
      if (queueSnap.running) entries.push(queueSnap.running);
      if (Array.isArray(queueSnap.queued)) entries.push(...queueSnap.queued);
      if (Array.isArray(queueSnap.background)) entries.push(...queueSnap.background);
      entries.forEach((item) => {
        if (!item?.job_id || !item.kind) return;
        const slot = normalizeJobSlot(item.kind);
        if (!candidates.has(slot)) candidates.set(slot, item.job_id);
      });
    }
    await Promise.allSettled(
      Array.from(candidates.entries()).map(async ([slot, jobId]) => {
        try {
          const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
          attachJobByKind(job.kind || slot, jobId, job);
        } catch (err) {
          if (err && err.status === 404) {
            clearActiveJob(slot);
          }
          if (isChainBoundToJob(slot, jobId)) {
            const isMissing = Boolean(err && err.status === 404);
            pauseWorkflowChain(
              isMissing ? t("chain.paused_job_missing") : (err?.message || t("common.job_failed")),
              isMissing ? { i18nKey: "chain.paused_job_missing" } : {}
            );
          }
        }
      })
    );
  }

  function applyPanelSnapshots(panelId, snapshots) {
    if (!snapshots || typeof snapshots !== "object") return;

    if (panelId === "panel-encode") {
      if (snapshots.encodeResult && !activeJobIds.encode && !state.lastEncodeResult) {
        renderEncodeResults(snapshots.encodeResult, { resetPage: true, refreshLibraries: false, persist: false });
      }
      return;
    }

    if (panelId === "panel-train") {
      const td = snapshots.trainDataset;
      if (td && typeof td === "object" && !state.trainDataset && !state.trainCsvData) {
        if (td.trainCsvData && Array.isArray(td.trainCsvData.columns)) {
          state.trainCsvData = td.trainCsvData;
          const smilesSel = $("train-smiles-col");
          const targetSel = $("train-target-col");
          if (smilesSel && targetSel) {
            const optsHtml = td.trainCsvData.columns
              .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
              .join("");
            smilesSel.innerHTML = optsHtml;
            targetSel.innerHTML = optsHtml;
            if (td.smilesCol && td.trainCsvData.columns.includes(td.smilesCol)) {
              smilesSel.value = td.smilesCol;
            } else if (td.trainCsvData.smiles_col) {
              smilesSel.value = td.trainCsvData.smiles_col;
            }
            if (td.targetCol && td.trainCsvData.columns.includes(td.targetCol)) {
              targetSel.value = td.targetCol;
            } else if (Array.isArray(td.trainCsvData.target_candidates) && td.trainCsvData.target_candidates.length) {
              targetSel.value = td.trainCsvData.target_candidates[0];
            }
          }
          $("train-csv-mapper")?.classList.remove("hidden");
        }
        if (td.trainDataset && Array.isArray(td.trainDataset.smiles)) {
          state.trainDataset = td.trainDataset;
          state.trainDatasetCleaned = Boolean(td.trainDatasetCleaned);
        } else if (state.trainCsvData && Array.isArray(state.trainCsvData.rows)) {
          const sCol = $("train-smiles-col")?.value || td.smilesCol || state.trainCsvData.smiles_col;
          const tCol = $("train-target-col")?.value || td.targetCol || state.trainCsvData.target_candidates?.[0];
          const taskType = $("tr-task-type")?.value || "regression";
          state.trainDataset = buildTrainDatasetFromCsv(state.trainCsvData, sCol, tCol, taskType).dataset;
          state.trainDatasetCleaned = false;
        }
        if (td.trainCsvFileName) state.trainCsvFileName = td.trainCsvFileName;
        if (td.trainTargetProfile) state.trainTargetProfile = td.trainTargetProfile;
        if (td.lastTrainDatasetInfo) {
          state.lastTrainDatasetInfo = td.lastTrainDatasetInfo;
          renderTrainDatasetStatus({ refreshMatch: false });
        }
        if (state.trainDataset) {
          renderTrainRecommendations();
          if (state.trainDataset.smiles.length) {
            runTrainPreflight(state.trainDataset.smiles, state.trainDataset.y, state.trainDataset.names);
          }
          updateTrainLibraryMatch();
        }
        syncLens();
      }
      if (snapshots.trainResult && !activeJobIds.train && !state.lastTrainResult) {
        renderTrainResults(snapshots.trainResult, { persist: false });
      }
      if (snapshots.predictResult && !activeJobIds.predict && !state.lastPredictResult) {
        renderPredictResults(snapshots.predictResult, { persist: false });
      }
      const ph = snapshots.predictHoldout;
      if (
        ph &&
        typeof ph === "object" &&
        typeof ph.targetCol === "string" &&
        ph.targetCol &&
        Array.isArray(ph.entries) &&
        ph.entries.length &&
        !predictImporter.exportTargetSnapshot()
      ) {
        predictImporter.restoreTargets(ph.targetCol, null, ph.entries);
        renderPredictHoldoutBadge();
      }
      return;
    }

    if (panelId === "panel-scaffold") {
      if (snapshots.scaffoldResult && !activeJobIds.scaffold && !state.lastScaffoldResult) {
        renderScaffoldResults(snapshots.scaffoldResult, { persist: false });
      }
      const st = snapshots.scaffoldTargets;
      if (
        st &&
        typeof st === "object" &&
        typeof st.targetCol === "string" &&
        st.targetCol &&
        Array.isArray(st.entries) &&
        st.entries.length &&
        !scaffoldImporter.exportTargetSnapshot()
      ) {
        const values = st.entries.map((entry) => (Array.isArray(entry) && entry.length >= 2 ? entry[1] : ""));
        scaffoldImporter.restoreTargets(st.targetCol, values, st.entries);
      }
      return;
    }

    if (panelId === "panel-search") {
      if (snapshots.searchResult && !activeJobIds.search && !state.lastSearchResult) {
        renderSearchResults(snapshots.searchResult, { persist: false });
      }
      return;
    }

    if (panelId === "panel-cluster") {
      if (snapshots.clusterResult && !activeJobIds.cluster && !state.lastClusterResult) {
        renderClusterResults(snapshots.clusterResult, { persist: false });
      }
      return;
    }

    if (panelId === "panel-egmof") {
      const eg = snapshots.egmofResult;
      if (eg && typeof eg === "object" && !activeJobIds.egmof_generate && !state.egmofExtracted && !state.egmofMofs.length) {
        if (eg.egmofExtracted) {
          renderEgmofExtraction(eg.egmofExtracted, eg.lastEgmofMetrics || null, eg.egmofMofCsvName || null, { persist: false });
        } else if (Array.isArray(eg.egmofMofs) && eg.egmofMofs.length) {
          renderEgmofMofs(eg.egmofMofs, eg.lastEgmofMetrics || null, eg.egmofMofCsvName || null, { persist: false });
        }
      }
      return;
    }

    if (panelId === "panel-wavelens") {
      const wl = normalizeWaveLensSnapshot(snapshots.wavelensState);
      if (wl && !state.wavelensSnapshot) {
        state.wavelensSnapshot = wl;
        if (lensReady) {
          sendLens({ kind: "wl-snapshot", snapshot: wl });
        }
      }
    }
  }

  function hydratePanelSnapshots(panelId, { prefetchedPromise = null } = {}) {
    if (!panelId || !PANEL_SNAPSHOT_KEYS[panelId]) return Promise.resolve();
    if (!dirtyTabs.snapshot.has(panelId)) return Promise.resolve();
    const existing = snapshotHydrationInFlight.get(panelId);
    if (existing) return existing;

    const keys = getPendingSnapshotKeys(panelId);
    if (!keys.length) {
      dirtyTabs.snapshot.delete(panelId);
      return Promise.resolve();
    }

    const epoch = snapshotHydrationEpoch;
    const task = (async () => {
      let snapshots = null;
      try {
        snapshots = prefetchedPromise ? await prefetchedPromise : await loadSnapshotsByKeys(keys);
      } catch (_) {
        snapshots = null;
      }
      if (epoch !== snapshotHydrationEpoch) return;
      const pending = pendingSnapshotKeysByPanel.get(panelId);
      const filtered = {};
      if (snapshots && typeof snapshots === "object" && pending) {
        for (const key of pending) {
          if (key in snapshots) {
            filtered[key] = snapshots[key];
          }
        }
      }
      dirtyTabs.snapshot.delete(panelId);
      if (pending) pending.clear();
      if (snapshots && typeof snapshots === "object") {
        applyPanelSnapshots(panelId, filtered);
        if (panelId === activePanelId()) {
          dirtyTabs.lang.delete(panelId);
          dirtyTabs.theme.delete(panelId);
        }
      }
    })().finally(() => {
      if (snapshotHydrationInFlight.get(panelId) === task) {
        snapshotHydrationInFlight.delete(panelId);
      }
    });

    snapshotHydrationInFlight.set(panelId, task);
    return task;
  }

  async function hydrateSpilledTextareas({ prefetchedPromise = null } = {}) {
    if (!state.pendingSpilledTextareas.size) return;
    const ids = Array.from(state.pendingSpilledTextareas);
    const keys = ids.map((id) => draftSpilloverKey(id));
    let snapshots = null;
    try {
      snapshots = prefetchedPromise ? await prefetchedPromise : await loadSnapshotsByKeys(keys);
    } catch (_) {
      snapshots = null;
    }
    const restoredIds = [];
    ids.forEach((id) => {
      if (!state.pendingSpilledTextareas.has(id)) return;
      state.pendingSpilledTextareas.delete(id);
      const val = snapshots && typeof snapshots === "object" ? snapshots[draftSpilloverKey(id)] : null;
      if (typeof val !== "string" || !val) {
        state.spilledTextareaIds.delete(id);
        return;
      }
      const el = $(id);
      if (!el || el.value) return;
      el.value = val;
      spilledTextareaValues.set(id, val);
      restoredIds.push(id);
    });
    if (restoredIds.includes("encode-smiles-input")) {
      if (activePanelId() === "panel-encode") {
        dirtyTabs.preflight.delete("panel-encode");
        runInspect();
      } else {
        dirtyTabs.preflight.add("panel-encode");
      }
    }
    if (restoredIds.includes("pred-smiles-input")) {
      renderPredictHoldoutBadge();
      updatePredictLibraryMatch();
    }
    if (restoredIds.includes("search-query-smiles")) {
      updateSearchQueryCount();
    }
  }

  async function hydrateSnapshots({ prefetchedPanelId = null, prefetchedPromise = null } = {}) {
    snapshotHydrationReady = true;
    const currentPanelId = activePanelId();
    if (!PANEL_SNAPSHOT_KEYS[currentPanelId]) return;
    const usePrefetched = prefetchedPromise && prefetchedPanelId === currentPanelId;
    await hydratePanelSnapshots(currentPanelId, {
      prefetchedPromise: usePrefetched ? prefetchedPromise : null,
    });
  }

  // ---------------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------------

  async function init() {
    restoreWorkbenchState();
    updatePredictFilterResetUi();
    wirePersistenceListeners();
    if (location.hash === "#holdout-validation") {
      activateTab("tab-btn-train", { persist: false });
      $("holdout-validation").open = true;
    }
    if (location.hash === "#wavelens") showLens();
    if (location.hash === "#wavelens-import") {
      try {
        const data = JSON.parse(sessionStorage.getItem("zao-wavelens-transfer"));
        sessionStorage.removeItem("zao-wavelens-transfer");
        if (data?.kind === "studio-quantum") showLens({...data, kind:"wl-geometry"});
      } catch { showLens(); }
      history.replaceState(null, "", location.pathname + location.search);
    }
    if (location.hash === "#studio-import") {
      try {
        const message = JSON.parse(sessionStorage.getItem("zao-studio-transfer"));
        sessionStorage.removeItem("zao-studio-transfer");
        if (message) receiveStudio(message);
      } catch { /* session storage may be disabled */ }
      history.replaceState(null, "", location.pathname + location.search);
    }
    const activeNav = document.querySelector(".nav-item.active");
    if (activeNav && activeNav.id) {
      state.activeTab = activeNav.id;
    }
    updateScaffoldParamLabel();
    updateSearchMinScoreVal();
    syncRecipeButtons();
    const bootPanelId = activePanelId();
    if ($("encode-smiles-input")?.value.trim()) {
      if (bootPanelId === "panel-encode") {
        dirtyTabs.preflight.delete("panel-encode");
        runInspect();
      } else {
        dirtyTabs.preflight.add("panel-encode");
      }
    }
    document.addEventListener("visibilitychange", handleVisibilityChange);

    // Background boot probes run asynchronously without blocking active-panel hydration.
    apiJson("/api/presets")
      .then((presets) => {
        state.presets = presets;
      })
      .catch(() => {
        // ignore
      });
    void refreshSystem(false);
    if (state.activeTab === "tab-btn-egmof" && !state.egmofStatus && !tabLoaderInFlight.egmofStatus && !egmofStatusRunner.isPending()) {
      tabLoaderInFlight.egmofStatus = true;
      Promise.resolve(refreshEgmofStatus({ silent: true })).finally(() => {
        tabLoaderInFlight.egmofStatus = false;
      });
    }

    const initialPanelId = activePanelId();
    const initialSnapshotKeys = getPendingSnapshotKeys(initialPanelId);
    const initialSnapshotRead = initialSnapshotKeys.length
      ? loadSnapshotsByKeys(initialSnapshotKeys).catch(() => null)
      : null;
    const spilledDraftKeys = Array.from(state.pendingSpilledTextareas).map((id) => draftSpilloverKey(id));
    const spilledDraftRead = spilledDraftKeys.length
      ? loadSnapshotsByKeys(spilledDraftKeys).catch(() => null)
      : null;
    const workflowChainTask = hydrateWorkflowChain();
    let queueTask = Promise.resolve();
    if (!document.hidden && !state.isShutdown) {
      startPolling();
      queueTask = refreshQueue();
    }

    await Promise.allSettled([workflowChainTask, queueTask]);
    await reattachActiveJobs(state.lastQueue);
    await hydrateSpilledTextareas({ prefetchedPromise: spilledDraftRead });
    await hydrateSnapshots({
      prefetchedPanelId: initialPanelId,
      prefetchedPromise: initialSnapshotRead,
    });
    refreshAllSmartNextSteps();
    const currentPanelId = activePanelId();
    if ($("pred-smiles-input")?.value.trim() && !state.predictPreflightLoading && !state.predictPreflight) {
      if (currentPanelId === "panel-train") {
        dirtyTabs.preflight.delete("panel-train");
        schedulePredictPreflight(0);
      } else {
        dirtyTabs.preflight.add("panel-train");
      }
    }
    if ($("scaffold-smiles-input")?.value.trim()) {
      if (currentPanelId === "panel-scaffold") {
        dirtyTabs.preflight.delete("panel-scaffold");
        scheduleScaffoldPreflight(0);
      } else {
        dirtyTabs.preflight.add("panel-scaffold");
      }
    }
    if (state.searchMode === "new" && parseSmilesLines($("search-query-smiles")?.value || "").smiles.length > 1) {
      updateSearchQueryCount();
      if (currentPanelId === "panel-search") {
        dirtyTabs.preflight.delete("panel-search");
        scheduleSearchPreflight(0);
      } else {
        dirtyTabs.preflight.add("panel-search");
      }
    }
    if (state.savedTrainLibrary || state.savedPredictLibrary) {
      ensureLibrariesLoaded({ loadMolecules: false });
    }
    syncRecipeButtons();
  }

  init();
})();
