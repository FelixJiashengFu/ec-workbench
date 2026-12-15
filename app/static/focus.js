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
        if (targetRow.tagName === "DETAILS" && opts.openDetails !== false) {
          targetRow.open = true;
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

  const ZaoFocus = {
    FOCUSABLE_SELECTOR,
    isElementVisibleForFocus,
    getVisibleFocusables,
    focusProgrammatic,
    restoreFocusAfterRemoval,
    guardPanelHide,
    setControlDisabled,
  };

  window.ZaoFocus = ZaoFocus;
})();
