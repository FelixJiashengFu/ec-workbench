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
    if (!shouldHide) {
      el.classList.remove("hidden");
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

    el.classList.add("hidden");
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

  const ZaoFocus = {
    FOCUSABLE_SELECTOR,
    isElementVisibleForFocus,
    getVisibleFocusables,
    focusProgrammatic,
    restoreFocusAfterRemoval,
    guardPanelHide,
    setControlDisabled,
    setElementHidden,
    captureFocusIntent,
    restoreFocusFromIntent,
  };

  window.ZaoFocus = ZaoFocus;
})();
