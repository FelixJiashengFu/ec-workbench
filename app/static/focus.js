/* Shared keyboard focus management helpers for ZAO Workbench and Molecular Studio. */
(() => {
  "use strict";

  const FOCUSABLE_SELECTOR = [
    "button:not([disabled])",
    "a[href]",
    'input:not([disabled]):not([type="hidden"])',
    "select:not([disabled])",
    "textarea:not([disabled])",
    "summary",
    '[tabindex]:not([tabindex="-1"])',
  ].join(", ");

  function isElementVisibleForFocus(el) {
    if (!el || el.isConnected === false || el.disabled || el.hidden) return false;
    if (el.closest(".hidden, [hidden], [aria-hidden='true'], [inert]")) return false;
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") return false;
    return true;
  }

  function getVisibleFocusables(container) {
    if (!container || typeof container.querySelectorAll !== "function") return [];
    return Array.from(container.querySelectorAll(FOCUSABLE_SELECTOR)).filter(isElementVisibleForFocus);
  }

  function focusProgrammatic(el, opts = {}) {
    if (!el || typeof el.focus !== "function") return false;
    if (!el.hasAttribute("tabindex") && el.tabIndex < 0) {
      el.setAttribute("tabindex", "-1");
    }
    try {
      el.focus(opts);
    } catch {
      el.focus();
    }
    return document.activeElement === el;
  }

  function focusFirstFocusable(candidates, opts = {}) {
    const list = Array.isArray(candidates) ? candidates : candidates ? [candidates] : [];
    const focusOpts = opts && typeof opts === "object" && "focusOptions" in opts ? opts.focusOptions : opts;
    for (const candidate of list) {
      if (!candidate || !isElementVisibleForFocus(candidate)) continue;
      if (focusProgrammatic(candidate, focusOpts)) return true;
    }
    return false;
  }

  function restoreFocusAfterRemoval(container, index, fallbackEl, opts = {}) {
    const safeIndex = typeof index === "number" && Number.isFinite(index) && index >= 0 ? index : 0;
    if (container && opts.itemSelector) {
      const rows = Array.from(container.querySelectorAll(opts.itemSelector)).filter(isElementVisibleForFocus);
      if (rows.length > 0) {
        const targetRow = rows[Math.min(safeIndex, rows.length - 1)];
        const detailsEl = targetRow.tagName === "DETAILS" ? targetRow : targetRow.querySelector(":scope > details");
        if (detailsEl && opts.openDetails !== false) {
          detailsEl.open = true;
        }
        const selectors = Array.isArray(opts.controlSelectors)
          ? opts.controlSelectors
          : opts.controlSelector
            ? [opts.controlSelector]
            : [FOCUSABLE_SELECTOR];
        for (const sel of selectors) {
          const match = Array.from(targetRow.querySelectorAll(sel)).find(isElementVisibleForFocus);
          if (match) return focusProgrammatic(match);
        }
        return focusProgrammatic(targetRow);
      }
      return focusProgrammatic(fallbackEl);
    }
    const items = getVisibleFocusables(container);
    if (items.length > 0) {
      return focusProgrammatic(items[Math.min(safeIndex, items.length - 1)]);
    }
    return focusProgrammatic(fallbackEl);
  }

  function guardPanelHide(prevPanel, nextPanel) {
    const activeEl = document.activeElement;
    return Boolean(prevPanel && activeEl && prevPanel !== nextPanel && prevPanel.contains(activeEl));
  }

  function setControlDisabled(el, disabled, opts = {}) {
    if (!el) return false;
    const shouldDisable = Boolean(disabled);
    const activeEl = document.activeElement;
    const hadFocus = Boolean(
      shouldDisable &&
      activeEl &&
      (activeEl === el || (typeof el.contains === "function" && el.contains(activeEl)))
    );

    let movedFocus = false;
    if (hadFocus) {
      const fallbacks = Array.isArray(opts.fallbacks)
        ? opts.fallbacks
        : opts.fallback
          ? [opts.fallback]
          : [];
      for (const candidate of fallbacks) {
        if (!candidate || candidate === el) continue;
        if (!isElementVisibleForFocus(candidate)) continue;
        if (focusProgrammatic(candidate, opts.focusOptions)) {
          movedFocus = true;
          break;
        }
      }
      if (!movedFocus) {
        const container = opts.container || el.parentElement;
        if (container) {
          const candidates = getVisibleFocusables(container).filter(
            (item) => item !== el && !(typeof el.contains === "function" && el.contains(item))
          );
          if (candidates.length > 0) {
            movedFocus = focusProgrammatic(candidates[0], opts.focusOptions);
          }
        }
      }
    }

    el.disabled = shouldDisable;
    return movedFocus;
  }

  function setElementHidden(el, hidden, opts = {}) {
    if (!el) return false;
    const shouldHide = Boolean(hidden);
    const useAttribute = Boolean(opts.useAttribute);
    if (!shouldHide) {
      if (useAttribute) el.hidden = false;
      else el.classList.remove("hidden");
      return false;
    }

    const activeEl = document.activeElement;
    const hadFocus = Boolean(
      activeEl &&
      (activeEl === el || (typeof el.contains === "function" && el.contains(activeEl)))
    );

    let movedFocus = false;
    if (hadFocus) {
      const fallbacks = Array.isArray(opts.fallbacks)
        ? opts.fallbacks
        : opts.fallback
          ? [opts.fallback]
          : [];
      for (const candidate of fallbacks) {
        if (!candidate || candidate === el || (typeof el.contains === "function" && el.contains(candidate))) {
          continue;
        }
        if (!isElementVisibleForFocus(candidate)) continue;
        if (focusProgrammatic(candidate, opts.focusOptions)) {
          movedFocus = true;
          break;
        }
      }
      if (!movedFocus) {
        const container = opts.container || el.parentElement;
        if (container) {
          const candidates = getVisibleFocusables(container).filter(
            (item) => item !== el && !(typeof el.contains === "function" && el.contains(item))
          );
          if (candidates.length > 0) {
            movedFocus = focusProgrammatic(candidates[0], opts.focusOptions);
          } else if (
            container !== el &&
            !(typeof el.contains === "function" && el.contains(container)) &&
            isElementVisibleForFocus(container)
          ) {
            movedFocus = focusProgrammatic(container, opts.focusOptions);
          }
        }
      }
    }

    if (useAttribute) el.hidden = true;
    else el.classList.add("hidden");
    return movedFocus;
  }

  function captureFocusIntent(triggerEl, containerEl = null) {
    const active = document.activeElement;
    const hadFocus = Boolean(
      triggerEl &&
      active &&
      (active === triggerEl || (typeof triggerEl.contains === "function" && triggerEl.contains(active)))
    );
    const container =
      containerEl ||
      (triggerEl && typeof triggerEl.closest === "function"
        ? triggerEl.closest(".rec-card, .card, .tab-panel")
        : null);
    const focusablesBefore = container ? getVisibleFocusables(container) : [];
    const triggerIndex = triggerEl ? focusablesBefore.indexOf(triggerEl) : -1;
    return {
      triggerEl: triggerEl || null,
      container: container || null,
      hadFocus,
      triggerIndex: triggerIndex >= 0 ? triggerIndex : 0,
      consumed: false,
    };
  }

  function restoreFocusFromIntent(intent, opts = {}) {
    if (!intent || intent.consumed) return false;
    if (!intent.hadFocus && !opts.force) return false;

    const active = document.activeElement;
    const activeIsBody = !active || active === document.body || active === document.documentElement;
    const activeIsTrigger = Boolean(
      intent.triggerEl &&
      active &&
      (active === intent.triggerEl || (typeof intent.triggerEl.contains === "function" && intent.triggerEl.contains(active)))
    );
    const activeStillValid = !activeIsBody && !activeIsTrigger && isElementVisibleForFocus(active);
    if (activeStillValid && !opts.force) {
      intent.consumed = true;
      return false;
    }

    intent.consumed = true;
    const preferred = opts.preferredEl || null;
    if (preferred && isElementVisibleForFocus(preferred)) {
      return focusProgrammatic(preferred);
    }
    if (intent.triggerEl && isElementVisibleForFocus(intent.triggerEl)) {
      return focusProgrammatic(intent.triggerEl);
    }
    const container = opts.container || intent.container;
    const fallbackEl = opts.fallbackEl || container;
    return restoreFocusAfterRemoval(container, intent.triggerIndex, fallbackEl);
  }

  function syncPaginationControls(opts = {}) {
    const {
      bar = null,
      hidden = false,
      prevBtn = null,
      nextBtn = null,
      prevDisabled,
      nextDisabled,
      fallbacks = [],
      container = null,
      focusOptions,
    } = opts;
    const extraFallbacks = Array.isArray(fallbacks) ? fallbacks : fallbacks ? [fallbacks] : [];
    const resolvedContainer =
      container ||
      (bar && bar.parentElement) ||
      (prevBtn && prevBtn.parentElement) ||
      (nextBtn && nextBtn.parentElement) ||
      null;

    if (hidden) {
      let moved = false;
      if (bar) {
        moved = setElementHidden(bar, true, {
          fallbacks: extraFallbacks,
          container: resolvedContainer,
          focusOptions,
        });
      }
      if (prevBtn && prevDisabled !== undefined) {
        moved =
          setControlDisabled(prevBtn, Boolean(prevDisabled), {
            fallbacks: extraFallbacks,
            container: resolvedContainer,
            focusOptions,
          }) || moved;
      }
      if (nextBtn && nextDisabled !== undefined) {
        moved =
          setControlDisabled(nextBtn, Boolean(nextDisabled), {
            fallbacks: extraFallbacks,
            container: resolvedContainer,
            focusOptions,
          }) || moved;
      }
      return moved;
    }

    if (bar) {
      setElementHidden(bar, false);
    }

    const disablePrev = Boolean(prevDisabled);
    const disableNext = Boolean(nextDisabled);

    if (prevBtn && !disablePrev) {
      setControlDisabled(prevBtn, false, { container: resolvedContainer, focusOptions });
    }
    if (nextBtn && !disableNext) {
      setControlDisabled(nextBtn, false, { container: resolvedContainer, focusOptions });
    }

    let moved = false;
    if (disablePrev && disableNext) {
      const activeEl = document.activeElement;
      const nextHasFocus = Boolean(
        nextBtn &&
        activeEl &&
        (activeEl === nextBtn || (typeof nextBtn.contains === "function" && nextBtn.contains(activeEl)))
      );
      if (nextHasFocus) {
        if (prevBtn) {
          setControlDisabled(prevBtn, true, { fallbacks: extraFallbacks, container: resolvedContainer, focusOptions });
        }
        if (nextBtn) {
          moved = setControlDisabled(nextBtn, true, {
            fallbacks: extraFallbacks,
            container: resolvedContainer,
            focusOptions,
          });
        }
      } else {
        if (nextBtn) {
          setControlDisabled(nextBtn, true, { fallbacks: extraFallbacks, container: resolvedContainer, focusOptions });
        }
        if (prevBtn) {
          moved = setControlDisabled(prevBtn, true, {
            fallbacks: extraFallbacks,
            container: resolvedContainer,
            focusOptions,
          });
        }
      }
      return moved;
    }

    if (prevBtn && disablePrev) {
      moved =
        setControlDisabled(prevBtn, true, {
          fallbacks: [!disableNext ? nextBtn : null, ...extraFallbacks].filter(Boolean),
          container: resolvedContainer,
          focusOptions,
        }) || moved;
    }
    if (nextBtn && disableNext) {
      moved =
        setControlDisabled(nextBtn, true, {
          fallbacks: [!disablePrev ? prevBtn : null, ...extraFallbacks].filter(Boolean),
          container: resolvedContainer,
          focusOptions,
        }) || moved;
    }
    return moved;
  }

  function preserveFocusAcrossUpdate(updateFn, opts = {}) {
    const triggerEl = opts.triggerEl || document.activeElement;
    const container = opts.container || null;
    const intent = captureFocusIntent(triggerEl, container);

    const restore = () => {
      if (intent.consumed) return false;
      if (!intent.hadFocus && !opts.force) return false;
      const active = document.activeElement;
      const activeIsBody = !active || active === document.body || active === document.documentElement;
      const activeIsTrigger = Boolean(
        intent.triggerEl &&
        active &&
        (active === intent.triggerEl || (typeof intent.triggerEl.contains === "function" && intent.triggerEl.contains(active)))
      );
      const activeStillValid = !activeIsBody && !activeIsTrigger && isElementVisibleForFocus(active);
      if (activeStillValid && !opts.force) {
        intent.consumed = true;
        return false;
      }

      if (typeof opts.resolveTarget === "function") {
        const resolved = opts.resolveTarget(intent);
        if (resolved && isElementVisibleForFocus(resolved)) {
          intent.consumed = true;
          return focusProgrammatic(resolved, opts.focusOptions);
        }
      }

      if (opts.itemSelector || opts.controlSelector || opts.controlSelectors) {
        intent.consumed = true;
        const targetContainer = opts.container || intent.container;
        const fallbackEl = opts.fallbackEl || targetContainer;
        return restoreFocusAfterRemoval(targetContainer, intent.triggerIndex, fallbackEl, opts);
      }

      return restoreFocusFromIntent(intent, {
        preferredEl: opts.preferredEl || null,
        container: opts.container || intent.container,
        fallbackEl: opts.fallbackEl || null,
        force: Boolean(opts.force),
      });
    };

    if (typeof updateFn !== "function") {
      restore();
      return undefined;
    }

    let result;
    try {
      result = updateFn();
    } catch (err) {
      restore();
      throw err;
    }

    if (result && typeof result.then === "function") {
      return result.then(
        (value) => {
          restore();
          return value;
        },
        (err) => {
          restore();
          throw err;
        }
      );
    }

    restore();
    return result;
  }

  function createRovingListbox(listboxEl, opts = {}) {
    if (!listboxEl || typeof listboxEl.addEventListener !== "function") return null;

    const optionSelector = opts.optionSelector || '[role="option"]';
    const selectionFollowsFocus = opts.selectionFollowsFocus !== false;
    const scrollOptions = opts.scrollOptions || { block: "nearest" };
    const isOptionEnabled =
      typeof opts.isOptionEnabled === "function"
        ? opts.isOptionEnabled
        : (el) =>
            Boolean(
              el &&
              !el.disabled &&
              el.getAttribute("aria-disabled") !== "true" &&
              isElementVisibleForFocus(el)
            );

    function getAllOptions() {
      return Array.from(listboxEl.querySelectorAll(optionSelector));
    }

    function getOptions() {
      return getAllOptions().filter(isOptionEnabled);
    }

    function sync(preferredEl = null) {
      const all = getAllOptions();
      const enabled = all.filter(isOptionEnabled);
      let target = null;
      if (preferredEl && enabled.includes(preferredEl)) {
        target = preferredEl;
      } else {
        target =
          enabled.find((el) => el.getAttribute("aria-selected") === "true") ||
          enabled.find((el) => el.getAttribute("tabindex") === "0") ||
          enabled[0] ||
          null;
      }
      for (const el of all) {
        el.setAttribute("tabindex", el === target ? "0" : "-1");
      }
      return target;
    }

    function getActiveOption() {
      const enabled = getOptions();
      if (!enabled.length) return null;
      return (
        enabled.find((el) => el.getAttribute("tabindex") === "0") ||
        sync()
      );
    }

    function computePageStep(currentEl) {
      if (typeof opts.pageSize === "number" && Number.isFinite(opts.pageSize) && opts.pageSize >= 1) {
        return Math.floor(opts.pageSize);
      }
      const rowHeight = currentEl && currentEl.offsetHeight > 0 ? currentEl.offsetHeight : 0;
      const listHeight = listboxEl.clientHeight > 0 ? listboxEl.clientHeight : 0;
      if (rowHeight > 0 && listHeight > 0) {
        return Math.max(1, Math.min(10, Math.floor(listHeight / rowHeight)));
      }
      return 10;
    }

    function setActive(targetEl, actionOpts = {}) {
      const enabled = getOptions();
      if (!targetEl || !enabled.includes(targetEl)) return null;
      const index = enabled.indexOf(targetEl);
      sync(targetEl);

      if (actionOpts.select) {
        for (const el of getAllOptions()) {
          el.setAttribute("aria-selected", String(el === targetEl));
        }
        if (typeof opts.onSelect === "function") {
          opts.onSelect(targetEl, index);
        }
      }

      if (actionOpts.scroll !== false && typeof targetEl.scrollIntoView === "function") {
        targetEl.scrollIntoView(scrollOptions);
      }

      if (actionOpts.focus) {
        focusProgrammatic(targetEl, { preventScroll: true });
      }

      if (typeof opts.onActiveChange === "function") {
        opts.onActiveChange(targetEl, index);
      }
      return targetEl;
    }

    function onKeyDown(e) {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const key = e.key;
      if (
        key !== "ArrowDown" &&
        key !== "ArrowUp" &&
        key !== "Home" &&
        key !== "End" &&
        key !== "PageDown" &&
        key !== "PageUp"
      ) {
        return;
      }

      const enabled = getOptions();
      if (!enabled.length) return;

      const targetOpt =
        e.target && typeof e.target.closest === "function"
          ? e.target.closest(optionSelector)
          : null;
      let currentIdx = targetOpt ? enabled.indexOf(targetOpt) : -1;
      if (currentIdx < 0) {
        const activeEl = document.activeElement;
        currentIdx = enabled.indexOf(activeEl);
      }
      if (currentIdx < 0) {
        if (e.target !== listboxEl) return;
        const activeOpt = getActiveOption();
        currentIdx = activeOpt ? enabled.indexOf(activeOpt) : 0;
      }

      e.preventDefault();
      let nextIdx = currentIdx;
      if (key === "ArrowDown") {
        nextIdx = Math.min(enabled.length - 1, currentIdx + 1);
      } else if (key === "ArrowUp") {
        nextIdx = Math.max(0, currentIdx - 1);
      } else if (key === "Home") {
        nextIdx = 0;
      } else if (key === "End") {
        nextIdx = enabled.length - 1;
      } else if (key === "PageDown") {
        nextIdx = Math.min(enabled.length - 1, currentIdx + computePageStep(enabled[currentIdx]));
      } else if (key === "PageUp") {
        nextIdx = Math.max(0, currentIdx - computePageStep(enabled[currentIdx]));
      }

      setActive(enabled[nextIdx], {
        focus: true,
        select: selectionFollowsFocus,
        scroll: true,
      });
    }

    function onFocusIn(e) {
      const targetOpt =
        e.target && typeof e.target.closest === "function"
          ? e.target.closest(optionSelector)
          : null;
      if (targetOpt && isOptionEnabled(targetOpt)) {
        sync(targetOpt);
      }
    }

    listboxEl.addEventListener("keydown", onKeyDown);
    listboxEl.addEventListener("focusin", onFocusIn);
    sync();

    return {
      getOptions,
      getActiveOption,
      sync,
      setActive,
      destroy() {
        listboxEl.removeEventListener("keydown", onKeyDown);
        listboxEl.removeEventListener("focusin", onFocusIn);
      },
    };
  }

  const ZaoFocus = {
    FOCUSABLE_SELECTOR,
    isElementVisibleForFocus,
    getVisibleFocusables,
    focusProgrammatic,
    focusFirstFocusable,
    restoreFocusAfterRemoval,
    guardPanelHide,
    setControlDisabled,
    setElementHidden,
    captureFocusIntent,
    restoreFocusFromIntent,
    syncPaginationControls,
    preserveFocusAcrossUpdate,
    createRovingListbox,
  };

  window.ZaoFocus = ZaoFocus;
})();
