/* Shared by the workbench, Molecular Studio and the standalone WaveLens bundle.
 * Run synchronously in <head> so the browser paints the chosen palette first. */
(() => {
  "use strict";
  const KEY = "zao-theme";
  const root = document.documentElement;
  const scheme = window.matchMedia?.("(prefers-color-scheme: dark)");
  const valid = value => value === "dark" || value === "light";
  const system = () => scheme?.matches ? "dark" : "light";
  let host = null;
  try {
    if (window.parent !== window) host = window.parent.ZAO_THEME;
  } catch {
    // A cross-origin embed has its own preferences.
  }

  function readPreference() {
    try {
      const saved = localStorage.getItem(KEY);
      return valid(saved) ? saved : null;
    } catch {
      return null;
    }
  }

  // Preview links apply to this visit only, until the user explicitly switches.
  const preview = new URLSearchParams(location.search).get("theme");
  let previewing = valid(preview);
  let preference = previewing ? preview : readPreference();

  function updateButton() {
    const btn = document.querySelector("[data-theme-toggle]");
    if (!btn) return;
    const dark = root.dataset.theme === "dark";
    const en = root.lang.startsWith("en");
    const tr = (key, zh, english) => window.ZAO_I18N?.t(key) || (en ? english : zh);
    btn.setAttribute("aria-pressed", String(dark));
    btn.setAttribute("aria-label", tr("theme.aria", "切换亮 / 暗主题", "Toggle light / dark theme"));
    btn.title = dark
      ? tr("theme.to_light", "切换到亮色主题", "Switch to light theme")
      : tr("theme.to_dark", "切换到暗色主题", "Switch to dark theme");
  }

  function apply(value) {
    if (root.dataset.theme !== value) {
      root.dataset.theme = value;
      window.dispatchEvent(new CustomEvent("zao-theme-change", { detail: value }));
    }
    updateButton();
  }

  function toggle() {
    previewing = false;
    preference = root.dataset.theme === "dark" ? "light" : "dark";
    apply(preference);
    try { localStorage.setItem(KEY, preference); } catch { /* In-memory only. */ }
  }

  if (host) {
    // The parent owns the preference even when Studio is parked behind WaveLens.
    const sync = () => apply(host.current);
    const observer = new MutationObserver(sync);
    observer.observe(parent.document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    window.addEventListener("pagehide", event => {
      if (!event.persisted) observer.disconnect();
    });
    sync();
  } else {
    apply(preference || system());
    scheme?.addEventListener("change", () => {
      if (!preference) apply(system());
    });
    window.addEventListener("storage", event => {
      if (previewing || (event.key !== KEY && event.key !== null)) return;
      preference = readPreference();
      apply(preference || system());
    });
  }

  window.ZAO_THEME = host || { get current() { return root.dataset.theme; }, toggle };
  document.addEventListener("DOMContentLoaded", () => {
    updateButton();
    document.querySelector("[data-theme-toggle]")?.addEventListener("click", window.ZAO_THEME.toggle);
    new MutationObserver(updateButton).observe(root, { attributes: true, attributeFilter: ["lang"] });
  });
  window.addEventListener("zao-lang-change", updateButton);
})();
