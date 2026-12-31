export const $ = (id) => document.getElementById(id);
export const all = (sel) => [...document.querySelectorAll(sel)];
export const en = () => document.documentElement.lang === "en";
export const t = (zh, eng) => (en() ? eng : zh);
export const fmt = (x, n = 3) => (Number.isFinite(x) ? (Math.abs(x) < 0.5 * 10 ** -n ? 0 : x).toFixed(n) : "—");
export const short = (x) =>
    !Number.isFinite(x)
        ? "—"
        : (Math.abs(x) < 0.001 && x !== 0) || Math.abs(x) >= 10000
          ? x.toExponential(3)
          : fmt(x, 4);
export const embedded = typeof window !== "undefined" && window !== parent;
export const local =
    typeof location !== "undefined" &&
    location.pathname === "/static/wavelens.html" &&
    ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
export const emit = (data) => {
    if (embedded && local) parent.postMessage(data, location.origin);
};

export const CALC_PREFS_KEY = "zao-wavelens-calc-prefs-v1";
const ALLOWED_METHODS = new Set(["HF", "PBE0", "B3LYP"]);
const ALLOWED_BASES = new Set(["sto-3g", "6-31g*", "def2-svp"]);
const ALLOWED_ENGINES = new Set(["local", "browser", "deck"]);

function defaultStorage() {
    try {
        return typeof localStorage !== "undefined" ? localStorage : null;
    } catch {
        return null;
    }
}

function readRawCalcPrefs(storage) {
    if (!storage || typeof storage.getItem !== "function") return null;
    try {
        const raw = storage.getItem(CALC_PREFS_KEY);
        if (!raw) return null;
        const parsed = JSON.parse(raw);
        return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null;
    } catch {
        return null;
    }
}

export function readSavedCalcPrefs(storage = defaultStorage()) {
    const raw = readRawCalcPrefs(storage);
    return {
        method: raw && ALLOWED_METHODS.has(raw.method) ? raw.method : null,
        basis: raw && ALLOWED_BASES.has(raw.basis) ? raw.basis : null,
        engine: raw && ALLOWED_ENGINES.has(raw.engine) ? raw.engine : null,
        esp: raw && typeof raw.esp === "boolean" ? raw.esp : null,
    };
}

export function loadCalcPrefs({ local: isLocal = local } = {}, storage = defaultStorage()) {
    const raw = readRawCalcPrefs(storage);
    const method = raw && ALLOWED_METHODS.has(raw.method) ? raw.method : isLocal ? "PBE0" : "HF";
    const basis = raw && ALLOWED_BASES.has(raw.basis) ? raw.basis : isLocal ? "6-31g*" : "sto-3g";
    let engine = raw && ALLOWED_ENGINES.has(raw.engine) ? raw.engine : isLocal ? "local" : "browser";
    if (!isLocal && engine === "local") engine = "browser";
    const esp = raw && typeof raw.esp === "boolean" ? raw.esp : false;
    return { method, basis, engine, esp };
}

export function saveCalcPrefs(patch, storage = defaultStorage()) {
    if (!patch || typeof patch !== "object") return;
    if (!storage || typeof storage.setItem !== "function") return;
    const next = { ...(readRawCalcPrefs(storage) || {}) };
    if ("method" in patch && ALLOWED_METHODS.has(patch.method)) next.method = patch.method;
    if ("basis" in patch && ALLOWED_BASES.has(patch.basis)) next.basis = patch.basis;
    if ("engine" in patch && ALLOWED_ENGINES.has(patch.engine)) next.engine = patch.engine;
    if ("esp" in patch && typeof patch.esp === "boolean") next.esp = patch.esp;
    try {
        storage.setItem(CALC_PREFS_KEY, JSON.stringify(next));
    } catch {
        // Storage unavailable or quota exceeded; stay in-memory only.
    }
}

export const SHORTCUT_PREFS_KEY = "zao-wavelens-shortcut-prefs-v1";

function readRawShortcutPrefs(storage) {
    if (!storage || typeof storage.getItem !== "function") return null;
    try {
        const raw = storage.getItem(SHORTCUT_PREFS_KEY);
        if (!raw) return null;
        const parsed = JSON.parse(raw);
        return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null;
    } catch {
        return null;
    }
}

export function loadShortcutPrefs(storage = defaultStorage()) {
    const raw = readRawShortcutPrefs(storage);
    const enabled = raw && typeof raw.enabled === "boolean" ? raw.enabled : true;
    return { enabled };
}

export function saveShortcutPrefs(patch, storage = defaultStorage()) {
    if (!patch || typeof patch !== "object") return;
    if (!storage || typeof storage.setItem !== "function") return;
    const next = { ...(readRawShortcutPrefs(storage) || {}) };
    if ("enabled" in patch && typeof patch.enabled === "boolean") next.enabled = patch.enabled;
    try {
        storage.setItem(SHORTCUT_PREFS_KEY, JSON.stringify(next));
    } catch {
        // Storage unavailable or quota exceeded; stay in-memory only.
    }
}

export function node(tag, text, cls) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    return el;
}
export function add(el, ...children) {
    el.append(...children);
    return el;
}
export function scrollBox(content, label) {
    const el = node("div", null, "scroll");
    el.tabIndex = 0;
    const ariaLabel = typeof label === "string" ? label.trim() : "";
    if (ariaLabel) {
        el.setAttribute("role", "region");
        el.setAttribute("aria-label", ariaLabel);
    }
    if (Array.isArray(content)) el.append(...content);
    else if (content != null) el.append(content);
    return el;
}
export function initTablist(tablistEl, onSelect) {
    if (!tablistEl) return;
    const getTabs = () => [...tablistEl.querySelectorAll('[role="tab"]')].filter((el) => !el.hidden && !el.disabled);
    const activate = (tab, moveFocus = false) => {
        if (!tab) return;
        onSelect?.(tab);
        if (moveFocus) focusControl(tab);
    };
    tablistEl.addEventListener("click", (e) => {
        const tab = e.target?.closest?.('[role="tab"]');
        if (!tab || !tablistEl.contains(tab) || tab.disabled || isBusy(tab)) return;
        activate(tab, false);
    });
    tablistEl.addEventListener("keydown", (e) => {
        const tab = e.target?.closest?.('[role="tab"]');
        if (!tab || !tablistEl.contains(tab)) return;
        const tabs = getTabs();
        const idx = tabs.indexOf(tab);
        if (idx < 0 || !tabs.length) return;
        let nextIdx = -1;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        else return;
        e.preventDefault();
        activate(tabs[nextIdx], true);
    });
}

let fieldSeq = 0;
export function field(labelText, control, { cls = "field", wrap = true } = {}) {
    const label = node("label", null, cls);
    if (control) {
        if (!control.id) control.id = "wl-field-" + ++fieldSeq;
        label.htmlFor = control.id;
        if (labelText) control.setAttribute("aria-label", labelText);
    }
    if (wrap && control) {
        label.append(node("span", labelText), control);
    } else {
        label.textContent = labelText;
    }
    return label;
}
const STAGE_BACKGROUND_REGIONS = [
    "header.top",
    "#notice",
    "#job",
    "#batch-status",
    "#batch-pending",
    ".ribbon",
    ".modes",
    ".controls",
    "aside.inspector",
    ".ledger",
    "footer",
];
export function setStageBackgroundInert(inert) {
    const value = Boolean(inert);
    for (const selector of STAGE_BACKGROUND_REGIONS) {
        for (const el of all(selector)) {
            el.inert = value;
            if (value) el.setAttribute("inert", "");
            else el.removeAttribute("inert");
        }
    }
}
export function syncExpandButton(expanded = Boolean(document.body?.classList?.contains("expanded"))) {
    const btn = $("expand");
    if (!btn) return;
    const isExpanded = Boolean(expanded);
    const label = isExpanded ? t("退出放大视图", "Collapse view") : t("放大视图", "Expand view");
    btn.setAttribute("aria-pressed", String(isExpanded));
    btn.setAttribute("aria-label", label);
    btn.title = label;
}
function isVisibleForFocus(el) {
    if (!el || el.disabled || el.hidden) return false;
    if (el.closest?.(".hidden, [hidden], [aria-hidden='true'], [inert]")) return false;
    const style = typeof getComputedStyle === "function" ? getComputedStyle(el) : null;
    if (style && (style.display === "none" || style.visibility === "hidden")) return false;
    return true;
}
export function focusableIn(container) {
    if (!container) return [];
    const selector =
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
    return [...container.querySelectorAll(selector)].filter((el) => isVisibleForFocus(el));
}
export function focusControl(el) {
    if (!el || typeof el.focus !== "function" || !isVisibleForFocus(el)) return false;
    try {
        el.focus({ preventScroll: true });
    } catch {
        el.focus();
    }
    return document.activeElement === el;
}
export function preserveFocus(container, fn, fallback = null) {
    const active = typeof document !== "undefined" ? document.activeElement : null;
    const inside = Boolean(container && active && container.contains(active));
    const key = inside
        ? (active.dataset?.focusKey ?? active.closest?.("[data-focus-key]")?.dataset?.focusKey ?? null)
        : null;
    try {
        return fn();
    } finally {
        if (inside && (!active.isConnected || document.activeElement !== active || !isVisibleForFocus(active))) {
            let target = null;
            if (key != null) {
                for (const candidate of container.querySelectorAll("[data-focus-key]")) {
                    if (candidate.dataset.focusKey === key && isVisibleForFocus(candidate)) {
                        target = candidate;
                        break;
                    }
                }
            }
            if (!focusControl(target) && fallback) {
                focusFallback(fallback, null, container);
            }
        }
    }
}
export function replaceChildrenPreservingFocus(container, children, fallback = null) {
    if (!container) return;
    const nodes = Array.isArray(children)
        ? children
        : children == null
          ? []
          : typeof children !== "string" && typeof children[Symbol.iterator] === "function"
            ? [...children]
            : [children];
    preserveFocus(container, () => container.replaceChildren(...nodes), fallback);
}
export function isBusy(el) {
    return el?.getAttribute?.("aria-disabled") === "true";
}
export function setBusy(el, busy) {
    if (!el) return;
    if (busy) el.setAttribute("aria-disabled", "true");
    else el.removeAttribute("aria-disabled");
}
function resolveFallback(fallback, excluded = null, container = null) {
    const items = Array.isArray(fallback) ? fallback : [fallback];
    const candidates = [];
    for (const item of items) {
        if (!item) continue;
        const resolved =
            typeof item === "function"
                ? item()
                : typeof item === "string"
                  ? (container?.querySelector?.(item) ?? null)
                  : item;
        if (Array.isArray(resolved)) {
            for (const sub of resolved) if (sub) candidates.push(sub);
        } else if (resolved) {
            candidates.push(resolved);
        }
    }
    return candidates.filter((el) => !excluded || (el !== excluded && !excluded.contains?.(el)));
}
function focusFallback(fallback, excluded = null, container = null) {
    for (const candidate of resolveFallback(fallback, excluded, container)) {
        if (focusControl(candidate)) return true;
    }
    return false;
}
export function disableWithFallback(el, disabled, fallbackEl) {
    if (!el) return;
    const shouldDisable = Boolean(disabled);
    if (shouldDisable && typeof document !== "undefined" && document.activeElement === el) {
        focusFallback(fallbackEl, el);
    }
    el.disabled = shouldDisable;
}
export function hideWithFallback(container, hidden, fallback) {
    if (!container) return false;
    const shouldHide = Boolean(hidden);
    if (shouldHide && typeof document !== "undefined") {
        const active = document.activeElement;
        if (active && (active === container || container.contains?.(active))) {
            focusFallback(fallback, container);
        }
    }
    container.hidden = shouldHide;
    return true;
}
export function removeWithFallback(el, fallback) {
    if (!el) return false;
    if (typeof document !== "undefined") {
        const active = document.activeElement;
        if (active && (active === el || el.contains?.(active))) {
            focusFallback(fallback, el);
        }
    }
    el.remove();
    return true;
}

const announceFrames = new Map();
function scheduleAnnounceFrame(fn) {
    if (typeof requestAnimationFrame === "function") return { raf: true, id: requestAnimationFrame(fn) };
    return { raf: false, id: setTimeout(fn, 0) };
}
function cancelAnnounceFrame(handle) {
    if (!handle) return;
    if (handle.raf && typeof cancelAnimationFrame === "function") cancelAnimationFrame(handle.id);
    else clearTimeout(handle.id);
}
function clearAnnouncer(id) {
    const el = typeof document !== "undefined" ? $(id) : null;
    if (!el) return;
    const prev = announceFrames.get(el);
    if (prev) {
        cancelAnnounceFrame(prev);
        announceFrames.delete(el);
    }
    el.textContent = "";
}
function clearDialogAnnouncers() {
    clearAnnouncer("wl-dialog-status-announcer");
    clearAnnouncer("wl-dialog-alert-announcer");
}
function announcerId(kind) {
    const dialogOpen = typeof document !== "undefined" && Boolean($("dialog")?.open);
    if (kind === "alert") return dialogOpen ? "wl-dialog-alert-announcer" : "wl-alert-announcer";
    return dialogOpen ? "wl-dialog-status-announcer" : "wl-status-announcer";
}
function announceTo(id, msg) {
    const el = typeof document !== "undefined" ? $(id) : null;
    if (!el) return;
    const text = msg == null ? "" : String(msg).trim();
    if (!text) return;
    const prev = announceFrames.get(el);
    if (prev) cancelAnnounceFrame(prev);
    el.textContent = "";
    const isDialogAnnouncer = id === "wl-dialog-status-announcer" || id === "wl-dialog-alert-announcer";
    const handle = scheduleAnnounceFrame(() => {
        announceFrames.delete(el);
        if (isDialogAnnouncer && !$("dialog")?.open) return;
        el.textContent = text;
    });
    announceFrames.set(el, handle);
}
export function clearAnnouncers() {
    for (const handle of announceFrames.values()) {
        cancelAnnounceFrame(handle);
    }
    announceFrames.clear();
    if (typeof document === "undefined") return;
    for (const id of ["wl-status-announcer", "wl-alert-announcer"]) {
        const el = $(id);
        if (el) el.textContent = "";
    }
}
export function announceStatus(text) {
    announceTo(announcerId("status"), text);
}
export function announceAlert(text) {
    announceTo(announcerId("alert"), text);
}
export function composeAccessibleLabel(visibleLabel, context = "") {
    const label = visibleLabel == null ? "" : String(visibleLabel).trim();
    const extra = context == null ? "" : String(context).trim();
    if (label && extra) return `${label} · ${extra}`;
    return label || extra;
}
export function button(text, fn, cls = "", options = null) {
    const btn = node("button", text, cls);
    btn.type = "button";
    const extra = options?.context == null ? "" : String(options.context).trim();
    if (extra) {
        const ariaLabel = composeAccessibleLabel(text, extra);
        if (ariaLabel) btn.setAttribute("aria-label", ariaLabel);
    }
    btn.onclick = (e) => {
        if (isBusy(btn)) {
            e?.preventDefault?.();
            return;
        }
        return fn?.(e);
    };
    return btn;
}
export function choose(el, options, value) {
    el.replaceChildren(...options.map(([key, label]) => new Option(label, String(key))));
    if (value != null && options.some(([key]) => String(value) === String(key))) el.value = String(value);
}
let noticeTrigger = null;
function ensureNoticeActions(box) {
    let wrap = box.querySelector(".notice-actions");
    if (!wrap) {
        wrap = node("div", null, "notice-actions");
        wrap.hidden = true;
        box.insertBefore(wrap, box.lastElementChild);
    }
    return wrap;
}
export function notice(text = "", { actions = [] } = {}) {
    const box = $("notice");
    if (!box) return;
    const wrap = ensureNoticeActions(box);
    if (text) {
        if (box.hidden && typeof document !== "undefined") {
            const active = document.activeElement;
            if (active && active !== document.body && active !== document.documentElement && !box.contains(active)) {
                noticeTrigger = active;
            }
        }
        box.firstElementChild.textContent = text;
        box.hidden = false;
        preserveFocus(
            wrap,
            () => {
                wrap.replaceChildren(...actions);
                wrap.hidden = !actions.length;
            },
            [() => focusableIn(wrap)[0], box.lastElementChild],
        );
        announceAlert(text);
        return;
    }
    const trigger = noticeTrigger;
    noticeTrigger = null;
    hideWithFallback(box, true, [trigger, $("system")]);
    wrap.replaceChildren();
    wrap.hidden = true;
    box.firstElementChild.textContent = "";
}
let modalTransitionSeq = 0;
export function modal(title) {
    clearDialogAnnouncers();
    const dialog = $("dialog");
    const body = $("dialog-body");
    const dismiss = $("dismiss");
    const wasOpen = Boolean(dialog?.open);
    const active = typeof document !== "undefined" ? document.activeElement : null;
    const focusInBody = Boolean(wasOpen && body && active && body.contains(active));
    if (focusInBody) focusControl(dismiss);
    $("dialog-title").textContent = title;
    body.replaceChildren();
    if (dialog && !wasOpen) dialog.showModal();
    const seq = ++modalTransitionSeq;
    if (wasOpen && focusInBody) {
        const schedule = typeof queueMicrotask === "function" ? queueMicrotask : (fn) => Promise.resolve().then(fn);
        schedule(() => {
            if (seq !== modalTransitionSeq || !dialog?.open) return;
            if (document.activeElement !== dismiss) return;
            const first = focusableIn(body)[0];
            if (first) focusControl(first);
        });
    }
    return body;
}
export function download(name, content, type = "text/plain;charset=utf-8") {
    const a = node("a");
    a.download = name.replace(/[^a-z0-9\u3400-\u9fff._-]/gi, "_");
    a.href = URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 20000);
}
export function csv(name, rows) {
    const cell = (x) => {
        let value = String(x ?? "");
        if (typeof x === "string" && /^\s*[-+=@\t\r]/.test(x)) value = "'" + value;
        return '"' + value.replaceAll('"', '""') + '"';
    };
    download(
        name,
        "\ufeff" + rows.map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n",
        "text/csv;charset=utf-8",
    );
}
export async function api(path, body) {
    if (!local) throw Error("Desktop only · 仅限本机工作台");
    const r = await fetch("/api/" + path, {
        method: body ? "POST" : "GET",
        headers: body ? { "Content-Type": "application/json" } : {},
        body: body ? JSON.stringify(body) : undefined,
        cache: "no-store",
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw Error(typeof data.detail === "string" ? data.detail : data.detail?.[0]?.msg || "HTTP " + r.status);
    return data;
}
export async function digest(blob) {
    if (!crypto.subtle) return null;
    const array = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
    return [...new Uint8Array(array)].map((n) => n.toString(16).padStart(2, "0")).join("");
}

const icons = {
    library: "M4 3v18m5-18v18m4-17 5-1 3 17-5 1z",
    folder: "M3 18V5h6l2 3h10v3M2 20h17l3-8H5z",
    run: "M7 4 20 12 7 20z",
    download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
    help: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2m0 3v.1",
    cpu: "M5 5h14v14H5zM8 2v3m8-3v3M8 19v3m8-3v3M2 8h3m-3 8h3m14 0h3m-3-8h3",
    send: "M3 3 22 12 3 21 7 12zM7 12h15",
    trash: "M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
    cube: "m12 2 9 5v10l-9 5-9-5V7Zm0 10L3 7m9 5 9-5m-9 5v10",
    split: "M3 4h18v16H3zM12 4v16",
    delta: "M12 3 2 20h20z",
    slice: "m12 4 10 5-10 5L2 9Zm-10 9 10 5 10-5m-20 4 10 5 10-5",
    map: "m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3ZM9 3v15m6-12v15",
    fit: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6M8 12h8m-4-4v8",
    rotate: "M4 11a8 8 0 1 1 2 7M4 4v7h7",
    contrast: "M12 2a10 10 0 0 0 0 20Zm0 0a10 10 0 1 1 0 20m2-15v10m3-8v6",
    camera: "M3 7h4l2-3h6l2 3h4v13H3zM16 13a4 4 0 1 0-8 0 4 4 0 0 0 8 0",
    expand: "M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6",
    swap: "M3 8h17l-4-4M21 16H4l4 4",
    ruler: "m3 16 13-13 5 5-13 13ZM7 12l2 2m1-5 3 3m0-6 2 2",
    close: "m5 5 14 14M19 5 5 19",
};
export function initStatic() {
    for (const el of all("i[data-icon]")) {
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        const path = document.createElementNS(svg.namespaceURI, "path");
        for (const [key, value] of Object.entries({
            width: 16,
            height: 16,
            viewBox: "0 0 24 24",
            stroke: "currentColor",
            "stroke-width": 1.8,
            "stroke-linejoin": "round",
            "stroke-linecap": "round",
            fill: "none",
            "aria-hidden": "true",
        }))
            svg.setAttribute(key, value);
        path.setAttribute("d", icons[el.dataset.icon]);
        svg.append(path);
        el.replaceWith(svg);
    }
    $("notice").lastElementChild.onclick = () => notice();
    $("dismiss").onclick = () => {
        $("dialog").close();
        clearDialogAnnouncers();
    };
    $("dialog").addEventListener("close", clearDialogAnnouncers);
}
export function translate() {
    clearAnnouncers();
    for (const el of all("[data-en]")) {
        el.dataset.zh ||= el.textContent;
        el.textContent = t(el.dataset.zh, el.dataset.en);
    }
    for (const el of all("[data-i18n-aria-label]")) {
        el.dataset.ariaZh ||= el.getAttribute("aria-label") || "";
        const label = t(el.dataset.ariaZh, el.dataset.i18nAriaLabel);
        el.setAttribute("aria-label", label);
        if (el.tagName === "BUTTON") el.title = label;
    }
    for (const el of all("[data-aria-en]")) {
        el.dataset.ariaZh ||= el.getAttribute("aria-label") || "";
        el.setAttribute("aria-label", t(el.dataset.ariaZh, el.dataset.ariaEn));
    }
    for (const el of all("[data-roledescription-en]")) {
        el.dataset.roledescriptionZh ||= el.getAttribute("aria-roledescription") || "";
        el.setAttribute("aria-roledescription", t(el.dataset.roledescriptionZh, el.dataset.roledescriptionEn));
    }
    syncExpandButton();
    $("lang").textContent = t("EN", "中文");
    $("lang").setAttribute("aria-label", t("EN · Switch to English", "中文 · 切换为中文"));
    $("lang").title = $("lang").getAttribute("aria-label");
    $("privacy").textContent = local
        ? t(
              "导入文件只在浏览器解析。本机计算会写入 ZAO 任务历史。",
              "Imported files stay in the browser. Local calculations enter ZAO history.",
          )
        : t(
              "浏览器本地分析 · 文件不会上传。刷新前请导出所需结果。",
              "Browser analysis · No file uploads. Export before reloading.",
          );
    if ($("job")?.hidden && $("job-text")) $("job-text").textContent = t("计算进度", "Calculation progress");
    document.title = t("WaveLens · ZAO 波函数分析", "WaveLens · ZAO Workbench");
}
