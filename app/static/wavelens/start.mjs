import {
    $,
    all,
    t,
    en,
    node,
    button,
    add,
    choose,
    notice,
    modal,
    emit,
    local,
    embedded,
    fmt,
    short,
    translate,
    initStatic,
    initTablist,
    disableWithFallback,
    hideWithFallback,
    announceStatus,
    announceAlert,
    setBusy,
    isBusy,
    loadShortcutPrefs,
} from "./ui.mjs";
import {
    frontier,
    EV,
    check,
    fieldKind,
    fieldRole,
    defaultFieldKey,
    resolveFieldKey,
    evaluateDiagnostics,
} from "./model.mjs";
import { title, method, formulaLabel, samples, inspect, ledger, panel } from "./inspect.mjs";
import { display, updateAppearance, PLUS, MINUS, initViewer, clearModels, savePicture } from "./viewer.mjs";
import { slice, initSlice, setSliceState, getSliceState } from "./slice.mjs";
import { dialogs } from "./dialogs.mjs";
import { calculation } from "./calculate.mjs";
import { normalizeBatchTriage } from "./batch.mjs";

initStatic();
translate();
let worker,
    calcRef = null,
    seq = 0,
    mode = "single",
    frame = null,
    turn = 0,
    iso = null,
    isoLocked = false,
    lastKindA = null,
    lastKindB = null,
    preMapSnapshot = null,
    mapRange = null,
    lastStageError = null,
    currentMolecule = null,
    rendering = false,
    rerun = false,
    cancelling = false,
    activeRenderRpcId = null,
    isoTimer = null,
    mapLimitTimer = null,
    busyState = null,
    lastBusyKind = null,
    lastBusyQuartile = -1,
    suppressBusyComplete = false,
    suppressBusyAnnouncements = false,
    loading = 0,
    studioParked = false,
    shortcutsEnabled = loadShortcutPrefs().enabled,
    trainHasData = false,
    bootDone = false,
    defaultSamplePromise = null,
    restoringSnapshot = false,
    snapshotDirty = false,
    snapshotTimer = null,
    messageChain = Promise.resolve(),
    lastBatchResults = [];
const VALID_MODES = new Set(["single", "split", "diff", "slice", "map"]);
const VALID_RESOLUTIONS = new Set([40, 64, 96, 128]);
const VALID_OPERATIONS = new Set(["squared", "raw"]);
const VALID_STYLES = new Set(["ball", "stick", "hidden", "atoms"]);
const VALID_SLICE_PLANES = new Set(["XY", "XZ", "YZ"]);
const ISO_DEBOUNCE_MS = 120;
const MAP_LIMIT_DEBOUNCE_MS = 50;
const pending = new Map(),
    items = new Map();
const entries = () => [...items.values()];
const active = () => items.get($("system").value);
const other = () => items.get($("system-b").value);
const multi = () => ["split", "diff", "map"].includes(mode);
const fieldEl = (suffix) => $(suffix ? "field-b" : "field-a");
const fieldName = (i) => fieldEl(i).selectedOptions[0]?.textContent || "";
const nameStem = () => "ZAO-" + title(active()) + "-" + mode + "-" + fieldName(0);
function cancelIsoDebounce() {
    if (isoTimer !== null) {
        clearTimeout(isoTimer);
        isoTimer = null;
    }
}
function cancelMapLimitDebounce() {
    if (mapLimitTimer !== null) {
        clearTimeout(mapLimitTimer);
        mapLimitTimer = null;
    }
}
function shouldKeepIso(prevKind, nextKind) {
    return Boolean(isoLocked && iso != null && prevKind != null && prevKind === nextKind);
}
function schedulePreservingIso(prevKind, nextKind) {
    schedule(!shouldKeepIso(prevKind, nextKind));
}
function syncIsoLock() {
    const lockEl = $("iso-lock");
    if (!lockEl) return;
    hideWithFallback(lockEl, !isoLocked, [$("iso-value"), $("iso")]);
}
function resetIsoAuto() {
    iso = null;
    isoLocked = false;
    syncIsoLock();
    markSnapshotDirty();
    schedule(true);
    announceStatus(t("已恢复自动等值。", "Isovalue reset to auto."));
}
function clearStageNote() {
    lastStageError = null;
    const el = $("stage-note");
    if (!el) return;
    hideWithFallback(el, true, [$("interpolate"), $("iso-value"), $("system")]);
    el.replaceChildren();
}
function showStageNote(message, { gridMismatch = false, uncoveredGrid = false } = {}) {
    lastStageError = { message, gridMismatch, uncoveredGrid };
    const el = $("stage-note");
    if (!el) return;
    const nodes = [node("p", message, "stage-note-text")];
    const actions = [];
    if (gridMismatch) {
        actions.push(
            button(
                t("启用插值", "Enable interpolation"),
                () => {
                    $("interpolate").checked = true;
                    markSnapshotDirty();
                    schedule(true);
                    announceStatus(t("已启用插值并重新计算。", "Interpolation enabled."));
                },
                "stage-action",
            ),
        );
    }
    if (gridMismatch || uncoveredGrid) {
        actions.push(
            button(
                t("切换双窗对照", "Switch to Compare"),
                () => {
                    const btn = document.querySelector('[data-mode="split"]');
                    if (btn && !btn.disabled) btn.click();
                },
                "stage-action",
            ),
        );
    }
    if (actions.length) nodes.push(add(node("div", null, "stage-actions"), ...actions));
    el.replaceChildren(...nodes);
    el.hidden = false;
}
function renderBusy() {
    const box = $("busy"),
        text = $("busy-text"),
        bar = $("busy-progress"),
        cancelBtn = $("cancel-render");
    const hideCancel = () => {
        hideWithFallback(cancelBtn, true, [$("iso"), $("system")]);
        setBusy(cancelBtn, false);
    };
    if (!busyState) {
        hideWithFallback(box, true, [$("iso"), $("system")]);
        bar.hidden = true;
        cancelBtn.hidden = true;
        setBusy(cancelBtn, false);
        if (lastBusyKind && !suppressBusyComplete && !suppressBusyAnnouncements) {
            if (lastBusyKind === "cancelling") announceStatus(t("已取消渲染。", "Render cancelled."));
            else if (lastBusyKind === "evaluating") announceStatus(t("渲染完成。", "Render complete."));
            else if (lastBusyKind === "loading") announceStatus(t("载入完成。", "Loading complete."));
        }
        lastBusyKind = null;
        lastBusyQuartile = -1;
        suppressBusyComplete = false;
        suppressBusyAnnouncements = false;
        return;
    }
    suppressBusyComplete = false;
    box.hidden = false;
    if (busyState.kind === "loading") {
        text.textContent = t("正在解析…", "Reading…");
        bar.hidden = true;
        hideCancel();
        if (lastBusyKind !== "loading") {
            announceStatus(text.textContent);
            lastBusyKind = "loading";
            lastBusyQuartile = -1;
        }
        return;
    }
    const pct = Math.max(0, Math.min(100, Math.round((busyState.ratio || 0) * 100)));
    bar.hidden = false;
    bar.value = pct;
    cancelBtn.hidden = false;
    if (busyState.kind === "cancelling") {
        text.textContent = t("正在取消…", "Cancelling…");
        setBusy(cancelBtn, true);
        if (lastBusyKind !== "cancelling") {
            announceStatus(text.textContent);
            lastBusyKind = "cancelling";
        }
    } else {
        text.textContent = t("计算网格中… ", "Evaluating… ") + pct + "%";
        setBusy(cancelBtn, false);
        const quartile = Math.floor(pct / 25);
        if (lastBusyKind !== "evaluating" || quartile > lastBusyQuartile) {
            if (!suppressBusyAnnouncements) announceStatus(text.textContent);
            lastBusyKind = "evaluating";
            lastBusyQuartile = quartile;
        }
    }
}
function setStageBusy(state) {
    busyState = state;
    renderBusy();
}
function cancelWorkerRender() {
    if (worker && activeRenderRpcId != null) {
        worker.postMessage({ op: "cancel", id: activeRenderRpcId });
    }
}
function rpc(op, payload, onProgress) {
    const id = ++seq;
    if (!worker) {
        worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
        worker.onmessage = ({ data }) => {
            if (data.ratio != null) {
                pending.get(data.id)?.onProgress?.(data.ratio);
                return;
            }
            const ticket = pending.get(data.id);
            pending.delete(data.id);
            if (data.cancelled) {
                const err = new Error("Render cancelled");
                err.cancelled = true;
                ticket?.reject(err);
            } else if (data.error) ticket?.reject(new Error(data.error));
            else ticket?.resolve(data.value);
        };
        worker.onerror = () => {
            for (const { reject } of pending.values())
                reject(
                    Error(t("分析线程停止，请刷新后重新打开。", "Worker stopped. Reload and open your files again.")),
                );
            pending.clear();
        };
    }
    const promise = new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject, onProgress });
        worker.postMessage({ ...payload, id, op });
    });
    promise.rpcId = id;
    return promise;
}

function singleStudioPayload(m) {
    if (!m || m.sample || !m?.meta?.smiles || typeof m.meta.smiles !== "string" || !m.meta.smiles.trim()) return null;
    const spin = $("spin")?.value || "α";
    const { h, l, gap } = frontier(m.mos || [], spin);
    if (!h || !l) return null;
    const qm_homo = h.energy * EV;
    const qm_lumo = l.energy * EV;
    if (!Number.isFinite(qm_homo) || !Number.isFinite(qm_lumo) || !Number.isFinite(gap)) return null;
    const methodPart = [m.meta.method, m.meta.basis].filter(Boolean).join("/") || method(m);
    const sourceParts = [m.meta.program || "WaveLens", methodPart, m.meta.geometry].filter(Boolean);
    return {
        name: title(m),
        smiles: m.meta.smiles.trim(),
        qm_source: sourceParts.join(" · ") || "WaveLens",
        qm_homo,
        qm_lumo,
        qm_gap: gap,
    };
}
function datasetRef(m) {
    if (!m) return null;
    if (typeof m.jobId === "string" && m.jobId.trim()) return { kind: "job", jobId: m.jobId.trim() };
    if (typeof m.sample === "string" && Object.hasOwn(samples, m.sample)) return { kind: "sample", sample: m.sample };
    return null;
}
function refKey(ref) {
    if (!ref) return "";
    return ref.kind === "job" ? "job:" + ref.jobId : ref.kind === "sample" ? "sample:" + ref.sample : "";
}
function normalizeDatasetRef(ref) {
    if (!ref || typeof ref !== "object") return null;
    if (ref.kind === "job" && typeof ref.jobId === "string") {
        const jobId = ref.jobId.trim();
        if (jobId.length >= 1 && jobId.length <= 128 && /^[A-Za-z0-9._:-]+$/.test(jobId)) {
            return { kind: "job", jobId };
        }
        return null;
    }
    if (ref.kind === "sample" && typeof ref.sample === "string" && Object.hasOwn(samples, ref.sample)) {
        return { kind: "sample", sample: ref.sample };
    }
    return null;
}
function normalizeBatchRows(rows) {
    if (!Array.isArray(rows) || !rows.length) return [];
    const normalized = [];
    for (let i = 0; i < Math.min(rows.length, 12); i++) {
        const r = rows[i];
        if (!r || typeof r !== "object") continue;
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
            continue;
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
function normalizeSnapshot(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const seenKeys = new Set();
    const datasets = [];
    if (Array.isArray(raw.datasets)) {
        for (const item of raw.datasets) {
            if (datasets.length >= 16) break;
            const ref = normalizeDatasetRef(item);
            if (!ref) continue;
            const k = refKey(ref);
            if (seenKeys.has(k)) continue;
            seenKeys.add(k);
            datasets.push(ref);
        }
    }
    const activeRef = normalizeDatasetRef(raw.activeRef);
    if (activeRef && !seenKeys.has(refKey(activeRef)) && datasets.length < 16) {
        seenKeys.add(refKey(activeRef));
        datasets.push(activeRef);
    }
    const otherRef = normalizeDatasetRef(raw.otherRef);
    if (otherRef && !seenKeys.has(refKey(otherRef)) && datasets.length < 16) {
        seenKeys.add(refKey(otherRef));
        datasets.push(otherRef);
    }
    const batchRows = normalizeBatchRows(raw.lastBatchResults);
    const batchRun = normalizeBatchTriage(raw.batchRun);
    if (!datasets.length && !batchRows.length && !batchRun) return null;
    const snapMode = VALID_MODES.has(raw.mode) ? raw.mode : "single";
    const fieldA = typeof raw.fieldA === "string" ? raw.fieldA.slice(0, 32) : "";
    const fieldB = typeof raw.fieldB === "string" ? raw.fieldB.slice(0, 32) : "";
    const spin = raw.spin === "β" ? "β" : "α";
    const rawIso = raw.iso != null && raw.iso !== "" && typeof raw.iso !== "boolean" ? Number(raw.iso) : NaN;
    const snapIso = Number.isFinite(rawIso) && rawIso > 0 ? Math.min(1e6, Math.max(1e-8, rawIso)) : null;
    const snapIsoLocked = Boolean(raw.isoLocked) && snapIso !== null;
    const rawRes = Number(raw.resolution);
    const resolution = VALID_RESOLUTIONS.has(rawRes) ? rawRes : 64;
    const operation = VALID_OPERATIONS.has(raw.operation) ? raw.operation : "squared";
    const align = Boolean(raw.align);
    const interpolate = Boolean(raw.interpolate);
    const rawMapLimit =
        raw.mapLimit != null && raw.mapLimit !== "" && typeof raw.mapLimit !== "boolean"
            ? Number(raw.mapLimit)
            : NaN;
    const mapLimit =
        Number.isFinite(rawMapLimit) && rawMapLimit > 0 ? Math.min(1e6, Math.max(1e-6, rawMapLimit)) : 0.04;
    const rawOpacity =
        raw.opacity != null && raw.opacity !== "" && typeof raw.opacity !== "boolean" ? Number(raw.opacity) : NaN;
    const opacity = Number.isFinite(rawOpacity) ? Math.max(10, Math.min(100, Math.round(rawOpacity))) : 78;
    const wire = Boolean(raw.wire);
    const style = VALID_STYLES.has(raw.style) ? raw.style : "ball";
    const slicePlane = VALID_SLICE_PLANES.has(raw.slicePlane) ? raw.slicePlane : "XY";
    const rawSliceLayer =
        raw.sliceLayer != null && raw.sliceLayer !== "" && typeof raw.sliceLayer !== "boolean"
            ? Number(raw.sliceLayer)
            : NaN;
    const sliceLayer =
        Number.isFinite(rawSliceLayer) && rawSliceLayer >= 0 ? Math.min(4096, Math.trunc(rawSliceLayer)) : null;
    return {
        datasets,
        activeRef: activeRef || datasets[0] || null,
        otherRef,
        mode: snapMode,
        fieldA,
        fieldB,
        spin,
        iso: snapIso,
        isoLocked: snapIsoLocked,
        resolution,
        operation,
        align,
        interpolate,
        mapLimit,
        opacity,
        wire,
        style,
        slicePlane,
        sliceLayer,
        lastBatchResults: batchRows,
        batchRun,
    };
}
function buildSnapshot() {
    const datasets = [];
    const seenKeys = new Set();
    for (const item of entries()) {
        if (datasets.length >= 16) break;
        const ref = datasetRef(item);
        if (!ref) continue;
        const k = refKey(ref);
        if (seenKeys.has(k)) continue;
        seenKeys.add(k);
        datasets.push(ref);
    }
    const batchRows = normalizeBatchRows(lastBatchResults);
    const batchRun = calcRef?.exportBatchState?.() || null;
    if (!datasets.length && !batchRows.length && !batchRun) return null;
    const snapIso = Number.isFinite(iso) && iso > 0 ? Math.min(1e6, Math.max(1e-8, iso)) : null;
    const rawRes = Number($("resolution")?.value);
    const rawMapLimit = Number($("map-limit")?.value);
    const rawOpacity = Number($("opacity")?.value);
    const sliceState = getSliceState();
    return {
        datasets,
        activeRef: datasetRef(active()),
        otherRef: datasetRef(other()),
        mode: VALID_MODES.has(mode) ? mode : "single",
        fieldA: String($("field-a")?.value || "").slice(0, 32),
        fieldB: String($("field-b")?.value || "").slice(0, 32),
        spin: $("spin")?.value === "β" ? "β" : "α",
        iso: snapIso,
        isoLocked: Boolean(isoLocked) && snapIso !== null,
        resolution: VALID_RESOLUTIONS.has(rawRes) ? rawRes : 64,
        operation: VALID_OPERATIONS.has($("operation")?.value) ? $("operation").value : "squared",
        align: Boolean($("align")?.checked),
        interpolate: Boolean($("interpolate")?.checked),
        mapLimit: Number.isFinite(rawMapLimit) && rawMapLimit > 0 ? Math.min(1e6, Math.max(1e-6, rawMapLimit)) : 0.04,
        opacity: Number.isFinite(rawOpacity) ? Math.max(10, Math.min(100, Math.round(rawOpacity))) : 78,
        wire: Boolean($("wire")?.checked),
        style: VALID_STYLES.has($("style")?.value) ? $("style").value : "ball",
        slicePlane: sliceState.plane,
        sliceLayer: sliceState.layer,
        lastBatchResults: batchRows,
        batchRun,
    };
}
function publishSnapshot(immediate = false) {
    if (!embedded || !local || restoringSnapshot || !snapshotDirty) return;
    clearTimeout(snapshotTimer);
    const send = () => {
        snapshotTimer = null;
        if (restoringSnapshot || !snapshotDirty) return;
        const snapshot = buildSnapshot();
        emit({ kind: "wl-snapshot", snapshot });
    };
    if (immediate) send();
    else snapshotTimer = setTimeout(send, 120);
}
function markSnapshotDirty(immediate = false) {
    if (restoringSnapshot) return;
    snapshotDirty = true;
    publishSnapshot(immediate);
}
function syncStudioPlot() {
    const singleBtn = $("plot-single-studio");
    if (singleBtn) {
        hideWithFallback(singleBtn, !(embedded && local && Boolean(singleStudioPayload(active()))), [
            $("system"),
            $("open"),
        ]);
    }
    const batchBtn = $("plot-batch-studio");
    if (batchBtn) {
        const count = lastBatchResults.length;
        hideWithFallback(batchBtn, !(embedded && local && count > 0), [$("system"), $("open")]);
        if (count > 0) {
            batchBtn.textContent = t(`写回批量结果 (${count})`, `Plot batch (${count}) in Studio`);
        }
    }
}
function available(m) {
    return !!(m?.grid || m?.hasBasis);
}
function fieldOptions(m) {
    if (!m) return [];
    if (m.grid) return m.grid.channels.map((c, i) => [i, c]);
    if (!m.hasBasis) return [];
    const options = m.mos.map((mo) => [mo.index, mo.label + "  ·  " + mo.number]);
    if (m.hasEsp) options.unshift(["esp", t("静电势 ESP", "ESP")]);
    if (m.complete) options.unshift(["rho", t("电子密度 ρ", "Density ρ")]);
    if (m.unrestricted && m.complete) options.unshift(["spin", t("自旋密度", "Spin density")]);
    return options;
}
function defaultKey(m, idx = 0, spin = "α") {
    return defaultFieldKey(m, idx, spin);
}
function fillFields(reset = false) {
    const m = active();
    if (!m) return;
    const options = entries()
        .filter(available)
        .map((x) => [x.id, title(x)]);
    const b = reset
        ? (m.grid?.channels.length === 1 ? options.find(([id]) => id !== m.id)?.[0] : null) || m.id
        : $("system-b").value;
    choose($("system-b"), options, b);
    choose($("field-a"), fieldOptions(m), reset ? defaultKey(m) : $("field-a").value);
    choose(
        $("field-b"),
        fieldOptions(other()),
        reset ? defaultKey(other(), other() === m ? 1 : 0) : $("field-b").value,
    );
    if (!available(m)) mode = "single";
}
function syncFieldsForSwitch(m, prev, explicitSpin = null) {
    const options = entries()
        .filter(available)
        .map((x) => [x.id, title(x)]);
    if (!prev) {
        const b = (m.grid?.channels.length === 1 ? options.find(([id]) => id !== m.id)?.[0] : null) || m.id;
        choose($("system-b"), options, b);
        const spin = m.unrestricted ? explicitSpin || "α" : "α";
        choose($("field-a"), fieldOptions(m), defaultKey(m, 0, spin));
        choose(
            $("field-b"),
            fieldOptions(other()),
            defaultKey(other(), other() === m ? 1 : 0, other() === m ? spin : "α"),
        );
        if (!available(m)) mode = "single";
        return;
    }
    const prevKeyA = $("field-a").value;
    const prevKeyB = $("field-b").value;
    const prevBId = $("system-b").value;
    const roleA = fieldRole(prev, prevKeyA);
    const wasSelfB = prevBId === prev.id || !prevBId;
    const prevB = wasSelfB ? prev : items.get(prevBId);
    const roleB = prevB ? fieldRole(prevB, prevKeyB) : null;

    let nextBId;
    if (wasSelfB) {
        nextBId = available(m)
            ? (m.grid?.channels.length === 1 ? options.find(([id]) => id !== m.id)?.[0] : null) || m.id
            : options[0]?.[0] || "";
    } else if (prevB && available(prevB) && items.has(prevB.id)) {
        nextBId = prevB.id;
    } else {
        nextBId = available(m) ? m.id : options[0]?.[0] || "";
    }
    choose($("system-b"), options, nextBId);

    const effectiveSpinA = m.unrestricted ? explicitSpin || roleA?.spin || "α" : "α";
    const nextKeyA = available(m) ? resolveFieldKey(m, roleA, effectiveSpinA, 0) : null;
    choose($("field-a"), fieldOptions(m), nextKeyA);

    const nextB = other();
    if (nextB && available(nextB)) {
        const nextKeyB =
            nextB.id === m.id
                ? resolveFieldKey(nextB, roleB, effectiveSpinA, 1)
                : prevB && nextB.id === prevB.id
                  ? prevKeyB
                  : resolveFieldKey(nextB, roleB, null, 0);
        choose($("field-b"), fieldOptions(nextB), nextKeyB);
    } else {
        choose($("field-b"), [], null);
    }

    if (!available(m)) {
        mode = "single";
    } else if (multi() && !(nextB && available(nextB))) {
        mode = "single";
    }
}
function setControls() {
    const m = active(),
        b = other();
    if (!m) return;
    const grid = available(m);
    const hasB = grid && b && available(b);
    const planar = mode === "slice";
    $("formula").textContent = formulaLabel(m);
    $("method").textContent = [method(m), m.meta.program || "", m.meta.multiplicity ? "M = " + m.meta.multiplicity : ""]
        .filter(Boolean)
        .join(" · ");
    for (const el of all("[data-mode]")) {
        el.setAttribute("aria-pressed", String(el.dataset.mode === mode));
        el.disabled = el.dataset.mode !== "single" && (!grid || (el.dataset.mode !== "slice" && !hasB));
    }
    const compare = multi();
    $("stage").classList.toggle("split", mode === "split");
    $("models").hidden = planar;
    $("canvas-b").parentElement.hidden = mode !== "split";
    $("slice-view").hidden = !planar;
    $("slice-options").hidden = !planar;
    $("diff-options").hidden = mode !== "diff";
    $("map-options").hidden = mode !== "map";
    hideWithFallback($("map-esp-notice"), !(mode === "map" && grid && !m.hasEsp), [$("map-limit"), $("field-a")]);
    $("align-label").hidden = $("operation").value !== "raw";
    $("iso-options").hidden = planar || !grid;
    $("resolution-label").hidden =
        !grid || ((m.grid || $("field-a").value === "esp") && (!compare || b?.grid || $("field-b").value === "esp"));
    $("wire-label").hidden = !grid || planar;
    $("fields").hidden = !grid;
    $("b-ref").hidden = $("swap").hidden = !compare;
    $("assign").disabled = !compare;
    if (!compare) $("assign").value = "A";
    for (const key of ["measure", "rotate", "style", "fit", "background"]) $(key).hidden = planar;
    if (planar) $("measurements").hidden = true;
    disableWithFallback($("remove"), items.size < 2, $("system"));
    disableWithFallback($("clear-inactive"), items.size < 2, $("system"));
    $("clear-inactive").hidden = items.size < 2;
    $("style").querySelector('[value="hidden"]').disabled = !grid;
    if (!grid && $("style").value === "hidden") $("style").value = "ball";
    lastKindA = fieldKind(m, $("field-a").value);
    lastKindB = b ? fieldKind(b, $("field-b").value) : null;
    syncIsoLock();
    inspect(m, selectOrbital, false, followupDataset);
    syncStudioPlot();
}

function selectOrbital(mo, where) {
    let prevKind, nextKind;
    if (where === "b") {
        prevKind = fieldKind(other(), $("field-b").value);
        $("system-b").value = active().id;
        choose($("field-b"), fieldOptions(active()), mo.index);
        nextKind = fieldKind(active(), $("field-b").value);
    } else {
        const cur = active();
        prevKind = fieldKind(cur, $("field-a").value);
        $("field-a").value = String(mo.index);
        if (cur?.unrestricted && mo.spin) {
            $("spin").value = mo.spin;
            refreshLedger(cur);
        }
        nextKind = fieldKind(cur, $("field-a").value);
    }
    markSnapshotDirty();
    schedulePreservingIso(prevKind, nextKind);
}
function activeSpin(m = active()) {
    if (!m?.unrestricted) return "α";
    const key = $("field-a")?.value;
    const idx = Number(key);
    if (key !== "" && Number.isInteger(idx) && m.mos?.[idx]?.spin) {
        return m.mos[idx].spin;
    }
    return $("spin")?.value === "β" ? "β" : "α";
}
function followupDataset(target, action) {
    if (!target || !action || !calcRef) return;
    calcRef.open(null, {
        dataset: target,
        preferDataset: true,
        ...(action.options || {}),
    });
}
function refreshLedger(m = active()) {
    if (m) ledger(entries(), m, activate, removeDataset, compareDataset, activeSpin(m), followupDataset);
}
function syncDatasetLists() {
    const cur = active();
    if (!cur) return;
    choose(
        $("system"),
        entries().map((x) => [x.id, title(x)]),
        cur.id,
    );
    const availableOpts = entries()
        .filter(available)
        .map((x) => [x.id, title(x)]);
    choose($("system-b"), availableOpts, $("system-b").value || cur.id);
    const grid = available(cur);
    const b = other();
    const hasB = grid && b && available(b);
    for (const el of all("[data-mode]")) {
        el.disabled = el.dataset.mode !== "single" && (!grid || (el.dataset.mode !== "slice" && !hasB));
    }
    disableWithFallback($("remove"), items.size < 2, $("system"));
    disableWithFallback($("clear-inactive"), items.size < 2, $("system"));
    $("clear-inactive").hidden = items.size < 2;
    refreshLedger(cur);
}
function compareDataset(target, spin = "α") {
    const cur = active();
    if (!cur || !target || !available(cur) || !available(target)) return;
    const roleA = fieldRole(cur, $("field-a").value);
    const effectiveSpin = target.unrestricted ? spin : "α";
    const sameUnrestrictedScalar = target.id === cur.id && target.unrestricted && roleA?.type === "scalar";
    const bKey = resolveFieldKey(
        target,
        sameUnrestrictedScalar ? null : roleA,
        effectiveSpin,
        sameUnrestrictedScalar ? 0 : target.id === cur.id ? 1 : 0,
    );
    const availableOpts = entries()
        .filter(available)
        .map((x) => [x.id, title(x)]);
    choose($("system-b"), availableOpts, target.id);
    choose($("field-b"), fieldOptions(target), bKey);
    preMapSnapshot = null;
    mode = "split";
    const kindA = fieldKind(cur, $("field-a").value);
    const kindB = fieldKind(target, $("field-b").value);
    markSnapshotDirty();
    schedulePreservingIso(kindA, kindB);
}
async function removeDataset(id) {
    if (items.size < 2 || !items.has(id)) return false;
    const cur = active();
    const wasActive = cur?.id === id;
    const wasOther = other()?.id === id;
    items.delete(id);
    try {
        await rpc("remove", { key: id });
    } catch (e) {
        notice(e.message);
    }
    if (wasActive) {
        activate(entries()[0]);
    } else if (cur) {
        choose(
            $("system"),
            entries().map((x) => [x.id, title(x)]),
            cur.id,
        );
        fillFields(wasOther);
        setControls();
        refreshLedger(cur);
        if (wasOther && multi()) schedule(true);
    }
    markSnapshotDirty();
    return true;
}
async function clearInactive() {
    const cur = active();
    if (!cur || items.size < 2) return 0;
    const toRemove = entries()
        .filter((x) => x.id !== cur.id)
        .map((x) => x.id);
    if (!toRemove.length) return 0;
    const wasOtherRemoved = toRemove.includes(other()?.id);
    for (const id of toRemove) items.delete(id);
    await Promise.all(toRemove.map((id) => rpc("remove", { key: id }).catch((e) => notice(e.message))));
    choose(
        $("system"),
        entries().map((x) => [x.id, title(x)]),
        cur.id,
    );
    fillFields(wasOtherRemoved);
    setControls();
    refreshLedger(cur);
    if (wasOtherRemoved && multi()) schedule(true);
    markSnapshotDirty();
    return toRemove.length;
}
function activate(m, spin = null, keepMode = true, { silent = false, deferRender = false } = {}) {
    const prev = currentMolecule;
    const prevKind = prev ? fieldKind(prev, $("field-a").value) : null;
    choose(
        $("system"),
        entries().map((x) => [x.id, title(x)]),
        m.id,
    );
    if (!keepMode) {
        mode = "single";
        preMapSnapshot = null;
    }
    if (m.grid) $("operation").value = "raw";
    syncFieldsForSwitch(m, prev, spin);
    currentMolecule = m;
    inspect(m, selectOrbital, true, followupDataset);
    const effectiveSpin = m.unrestricted ? spin || (m.mos?.[+$("field-a").value]?.spin ?? "α") : "α";
    if (m.unrestricted && effectiveSpin !== "α") {
        $("spin").value = effectiveSpin;
    }
    refreshLedger(m);
    if (deferRender) return;
    const nextKind = fieldKind(m, $("field-a").value);
    schedule(!(prev && shouldKeepIso(prevKind, nextKind)), { silent });
}
async function load(blob, name, sample = null, select = true, jobId = null) {
    loading++;
    setStageBusy({ kind: "loading" });
    const key = "m" + ++seq;
    try {
        const info = await rpc("load", { blob, name, key });
        const m = { ...info, id: key, blob, sample, jobId: typeof jobId === "string" && jobId ? jobId : null };
        items.set(key, m);
        if (select) activate(m);
        else if (active()) syncDatasetLists();
        if (m.jobId) markSnapshotDirty();
        return m;
    } finally {
        if (!--loading && !rendering) setStageBusy(null);
        else if (!loading && rendering) setStageBusy({ kind: cancelling ? "cancelling" : "evaluating", ratio: 0 });
    }
}
async function openFiles(files) {
    if (!files.length) return;
    notice();
    const errors = [],
        added = [];
    for (const file of files) {
        try {
            added.push(await load(file, file.name, null, false));
        } catch (e) {
            errors.push(file.name + " · " + e.message);
        }
    }
    if (added.length) {
        activate(added[0]);
        if (added.length > 1 && available(added[0]) && available(added[1])) {
            $("system-b").value = added[1].id;
            choose($("field-b"), fieldOptions(added[1]), defaultKey(added[1]));
            mode = "split";
            schedule(true);
        }
    }
    if (errors.length) notice(errors.join("\n"));
}
async function sample(key, select = true) {
    const found = entries().find((x) => x.sample === key);
    if (found) {
        if (select) activate(found);
        return found;
    }
    const response = await fetch(new URL("./samples/" + key + ".json", import.meta.url));
    check(response.ok, t("示例载入失败。", "Could not load example."));
    return load(await response.blob(), key + ".json", key, select);
}
function examples() {
    const body = modal(t("打开已计算的体系", "Open a calculated system"));
    body.append(
        node(
            "p",
            t(
                "PySCF · PBE0/6-31G(d) 单点计算。示范坐标，未经结构优化。",
                "PySCF · PBE0/6-31G(d) single points on illustrative, unoptimized geometries.",
            ),
        ),
    );
    const list = node("div", null, "rows");
    for (const [key, names] of Object.entries(samples)) {
        const choice = button(
            t(...names),
            async () => {
                $("dialog").close();
                notice();
                try {
                    await sample(key);
                    markSnapshotDirty();
                } catch (e) {
                    notice(e.message);
                }
            },
            active()?.sample === key ? "current" : "",
        );
        list.append(add(choice, node("small", names[2] + "   /   " + (key === "oxygen" ? "UKS" : "RKS"))));
    }
    body.append(
        list,
        button(
            t("全部加入对照表", "Load all for comparison"),
            async () => {
                $("dialog").close();
                try {
                    for (const k of Object.keys(samples)) await sample(k, false);
                    if (!active() && entries().length) activate(entries()[0]);
                    markSnapshotDirty();
                } catch (e) {
                    notice(e.message);
                }
            },
            "primary",
        ),
    );
}
function label(i = 0) {
    const m = i ? other() : active();
    const selected = m.mos[+fieldEl(i).value];
    return {
        heading: available(m) ? fieldName(i) : title(m),
        sub: selected ? fmt(selected.energy * EV, 4) + " eV   ·   " + t("占据 ", "occ. ") + selected.occ : method(m),
    };
}
function caption() {
    for (const i of [0, 1]) {
        if (i && mode !== "split") continue;
        const el = $(i ? "caption-b" : "caption-a"),
            { heading, sub } = label(i);
        let main = (mode === "split" ? (i ? "B   /   " : "A   /   ") : "") + heading;
        let small = sub;
        if (mode === "diff") {
            main =
                $("operation").value === "squared"
                    ? "|B|² − |A|²"
                    : frame?.comparison?.sign === -1
                      ? "−B − A"
                      : "B − A";
            small = fieldName(0) + "  →  " + fieldName(1);
        } else if (mode === "map") small = t("着色 · ", "Color · ") + fieldName(1);
        el.replaceChildren(node("span", main), node("small", small));
    }
    const legend = $("legend");
    legend.replaceChildren();
    if (!frame?.grids.length || ($("style").value === "atoms" && mode !== "slice")) return;
    const grid = frame.grids[0];
    if (mode === "map") {
        legend.append(
            node("span", "−" + $("map-limit").value),
            node("div", null, "scale"),
            node("span", "+" + $("map-limit").value),
        );
        legend.children[1].style.background = "linear-gradient(90deg,#2b5ed6,#fff,#dd3720)";
    } else
        for (const sign of [1, -1]) {
            if (sign < 0 && frame.summaries.every((s) => s.min >= 0)) continue;
            const dot = node("b");
            dot.style.background = sign > 0 ? PLUS : MINUS;
            const value = mode === "slice" ? "" : String(frame.iso);
            legend.append(add(node("span"), dot, document.createTextNode((sign > 0 ? "+" : "−") + value)));
        }
    $("grid-info").textContent =
        mode === "map" && $("field-b").value === "esp"
            ? "±" + fmt(+$("map-limit").value * 627.509474, 2) + " kcal/mol · a.u."
            : grid.dims.join(" × ") + "   ·   " + t("网格", "grid");
}

function readings() {
    const m = active(),
        box = $("reads"),
        notes = [];
    box.replaceChildren();
    box.hidden = !frame.grids.length;
    function read(name, val) {
        box.append(add(node("div"), node("span", name), node("strong", val)));
    }
    const s = frame.summaries[0],
        meshes = frame.meshes.flat(),
        pair = frame.comparison;
    if (m.warning) notes.push(m.warning);
    const diag = evaluateDiagnostics(m);
    if (diag.spinContaminated) {
        notes.push(
            t(
                `检测到自旋污染：⟨S²⟩ = ${fmt(diag.actualS2, 4)}（理想值 ${fmt(diag.expectedS2, 4)}，偏差 ${fmt(diag.s2Deviation, 4)}）。请复核开壳层波函数与多重度。`,
                `Spin contamination detected: ⟨S²⟩ = ${fmt(diag.actualS2, 4)} (ideal ${fmt(diag.expectedS2, 4)}, Δ = ${fmt(diag.s2Deviation, 4)}). Verify open-shell wavefunction and multiplicity.`,
            ),
        );
    }
    if (diag.slowConvergence) {
        notes.push(
            t(
                `SCF 收敛较慢（耗时 ${diag.cycles} 步）。建议复核几何或改用阻尼 / 二阶 SCF。`,
                `Slow SCF convergence (${diag.cycles} cycles). Review geometry or try a damped / second-order SCF preset.`,
            ),
        );
    }
    if (s) {
        const kind = frame.grids[0].kind;
        if (mode === "diff") {
            mapRange = null;
            read("∫ Δ dV", short(s.integral));
            read(t("正区积分", "Positive"), short(s.positive));
            read(t("负区积分", "Negative"), short(s.negative));
            read(t("质心间距", "Centroid Δ"), s.separation == null ? "—" : fmt(s.separation) + " Å");
            if (kind === "transfer")
                notes.push(
                    t(
                        "单轨道密度相减，仅表示重排趋势，不是激发态差分密度。",
                        "One-orbital density difference only. This does not model an excited state.",
                    ),
                );
            if (pair.resampled) notes.push(t("已把 B 三线性插值到 A 的网格。", "B interpolated on A's lattice."));
            if (m !== other())
                notes.push(
                    t(
                        "请核对相同坐标系和场单位。未自动旋转或平移。",
                        "Check field units and coordinate frames. No alignment or translation was applied.",
                    ),
                );
        } else if (mode === "map") {
            let min = Infinity,
                max = -Infinity;
            for (const mesh of meshes)
                for (const v of mesh.colors) {
                    min = Math.min(v, min);
                    max = Math.max(v, max);
                }
            mapRange = Number.isFinite(min) && Number.isFinite(max) ? { min, max } : null;
            const esp = $("field-b").value === "esp";
            const unit = esp ? " / a.u." : "";
            read("min B" + unit, short(min));
            read("max B" + unit, short(max));
            if (esp) {
                read("min / kcal·mol⁻¹", fmt(min * 627.509474, 2));
                read("max / kcal·mol⁻¹", fmt(max * 627.509474, 2));
            }
        } else if (mode === "split") {
            mapRange = null;
            read("∫ A² dV", short(s.norm2));
            read("∫ B² dV", short(frame.summaries[1].norm2));
            if (pair) {
                read(t("归一重叠", "Overlap"), short(pair.cosine));
                read(t("绝对重叠", "|A| · |B|"), short(pair.absolute));
            } else {
                read("max A", short(s.max));
                read("max B", short(frame.summaries[1].max));
            }
        } else {
            mapRange = null;
            if (kind === "mo") read("∫ |ψ|² dV", short(s.norm2));
            else read(kind === "rho" ? "∫ ρ dV" : "∫ f dV", short(s.integral));
            if (mode === "slice") {
                read("min f", short(s.min));
                read("max f", short(s.max));
                read(t("体素数", "Samples"), frame.grids[0].values.length.toLocaleString());
            } else {
                const closed = meshes.length && meshes.every((x) => x.volume != null);
                read(
                    t("面积", "Area"),
                    meshes.length
                        ? fmt(
                              meshes.reduce((v, x) => v + x.area, 0),
                              2,
                          ) + " Å²"
                        : "—",
                );
                read(
                    t("封闭体积", "Enclosed"),
                    closed
                        ? fmt(
                              meshes.reduce((v, x) => v + x.volume, 0),
                              2,
                          ) + " Å³"
                        : "—",
                );
                read(t("三角面", "Triangles"), meshes.reduce((v, x) => v + x.faces.length / 3, 0).toLocaleString());
            }
            if (kind === "rho" && Math.abs(s.integral - m.meta.electrons) > 0.05)
                notes.push(
                    t(
                        "网格积分与占据电子数相差超过 0.05 e。核附近需要更密的网格。",
                        "Integral differs by >0.05 e from occupations. Cores require a finer grid.",
                    ),
                );
            if (kind === "mo" && Math.abs(s.norm2 - 1) > 0.03)
                notes.push(
                    t(
                        "轨道网格范数偏离 1，请复核网格和系数约定。",
                        "Orbital norm differs from 1. Review extent, grid and coefficient convention.",
                    ),
                );
        }
        if (meshes.some((x) => x.clipped))
            notes.push(t("等值面在网格边界处截断，未报告体积。", "Surface clipped at boundary. Volume suppressed."));
        const emptyIso = Boolean(mode !== "slice" && frame.meshes.some((ms) => !ms.length));
        if (emptyIso)
            notes.push(
                t(
                    "当前等值没有交点，请减小等值或检查数据范围。",
                    "No crossings at this isovalue. Check the range or lower the threshold.",
                ),
            );
        renderAnalysisNote(notes, emptyIso);
        return;
    }
    renderAnalysisNote(notes, false);
}
function renderAnalysisNote(notes, emptyIso) {
    const noteEl = $("analysis-note");
    const noteText = notes.join(" ");
    const prevText = noteEl.dataset.noteText || "";
    const changed = Boolean(noteText) && (noteEl.hidden || prevText !== noteText);
    noteEl.dataset.noteText = noteText;
    if (!notes.length) {
        hideWithFallback(noteEl, true, [$("iso-value"), $("iso"), $("system")]);
        noteEl.replaceChildren();
        return;
    }
    const children = [node("span", noteText, "note-text")];
    if (emptyIso) {
        children.push(button(t("自动适配等值", "Auto-fit isovalue"), resetIsoAuto, "note-action"));
    }
    noteEl.replaceChildren(...children);
    noteEl.hidden = false;
    if (changed) announceStatus(noteText);
}
async function repaint(reset = false) {
    if (!frame || !active()) return;
    clearStageNote();
    caption();
    readings();
    if (mode === "slice") {
        clearModels();
        slice(frame.grids[0], false);
        return;
    }
    try {
        await display({ items: mode === "split" ? [active(), other()] : [active()], meshes: frame.meshes }, reset);
    } catch (e) {
        clearModels();
        const msg = t(
            "三维预览不可用，请启用 WebGL，或使用切片与数据导出。",
            "3D preview unavailable. Enable WebGL or use slices and data export.",
        );
        showStageNote(msg);
        announceAlert(msg);
        console.warn("WaveLens WebGL", e);
    }
}

async function render() {
    if (rendering) {
        rerun = true;
        return;
    }
    const m = active(),
        ticket = turn;
    if (!m) return;
    rendering = true;
    cancelling = false;
    const req = {
        a: { id: m.id, key: $("field-a").value },
        b: { id: other()?.id, key: $("field-b").value },
        mode,
        iso,
        resolution: +$("resolution").value,
        interpolate: $("interpolate").checked,
        align: $("align").checked,
        squared: $("operation").value === "squared",
    };
    try {
        let output;
        if (available(m)) {
            const call = rpc("render", req, (ratio) => {
                if (ticket === turn && !cancelling && !loading) setStageBusy({ kind: "evaluating", ratio });
            });
            activeRenderRpcId = call.rpcId;
            output = await call;
        } else {
            output = { meshes: [[]], summaries: [], grids: [] };
        }
        if (ticket !== turn) return;
        frame = { ...output, req };
        if (frame.iso) {
            iso = frame.iso;
            $("iso-value").value = iso;
            $("iso").value = Math.log10(iso);
        }
        await repaint();
    } catch (e) {
        if (e?.cancelled || ticket !== turn) return;
        frame = null;
        mapRange = null;
        clearModels();
        $("reads").replaceChildren();
        $("legend").replaceChildren();
        suppressBusyComplete = true;
        renderAnalysisNote([], false);
        const msg = e.message || "";
        showStageNote(msg, {
            gridMismatch: mode === "diff" && /Grid mismatch|网格不匹配/i.test(msg),
            uncoveredGrid: mode === "diff" && /does not cover grid A|未覆盖 A/i.test(msg),
        });
        announceAlert(msg);
        $("grid-info").textContent = "";
        $("caption-a").replaceChildren();
        $("caption-b").replaceChildren();
    } finally {
        rendering = false;
        activeRenderRpcId = null;
        cancelling = false;
        if (rerun) {
            rerun = false;
            render();
        } else {
            setStageBusy(loading ? { kind: "loading" } : null);
            setBusy($("snapshot"), !frame);
            setBusy($("export"), false);
        }
    }
}
function schedule(auto = false, { silent = false } = {}) {
    cancelIsoDebounce();
    cancelMapLimitDebounce();
    if (auto) {
        iso = null;
        isoLocked = false;
    }
    turn++;
    cancelling = false;
    if (rendering) cancelWorkerRender();
    suppressBusyAnnouncements = Boolean(silent);
    setControls();
    if (!loading) setStageBusy({ kind: "evaluating", ratio: 0 });
    clearStageNote();
    setBusy($("export"), true);
    setBusy($("snapshot"), true);
    publishSnapshot();
    render();
}
function cancelRender() {
    if (isBusy($("cancel-render"))) return;
    if (!rendering && isoTimer === null) return;
    cancelIsoDebounce();
    cancelMapLimitDebounce();
    rerun = false;
    turn++;
    if (rendering) {
        cancelling = true;
        if (!loading) setStageBusy({ kind: "cancelling", ratio: busyState?.ratio || 0 });
        cancelWorkerRender();
    } else {
        setStageBusy(loading ? { kind: "loading" } : null);
        setBusy($("snapshot"), !frame);
        setBusy($("export"), false);
    }
}

async function renderFile(type, fieldIndex = 0) {
    check(frame && !rendering, t("等待计算完成", "Wait for calculation"));
    const m = fieldIndex === 1 ? other() : active();
    const captionText = $(fieldIndex === 1 ? "caption-b" : "caption-a").textContent;
    const label = title(m) + " " + captionText;
    return rpc(type, { renderId: frame.id, label, fieldIndex });
}
async function exportSliceCsv({ plane, layer }) {
    check(frame && !rendering, t("等待计算完成", "Wait for calculation"));
    return rpc("slice_csv", { renderId: frame.id, plane, layer, fieldIndex: 0 });
}
function setLanguage(lang) {
    document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
    translate();
    if (busyState) renderBusy();
    calcRef?.refreshLanguage?.();
    if (!active()) return;
    choose(
        $("system"),
        entries().map((x) => [x.id, title(x)]),
        active().id,
    );
    fillFields();
    setControls();
    refreshLedger();
    if (!rendering) {
        if (frame) repaint();
        else if (lastStageError) showStageNote(lastStageError.message, lastStageError);
    }
}
function bind() {
    initSlice({ exportSliceCsv, onChange: () => markSnapshotDirty() });
    initViewer();
    const ui = dialogs({
        active,
        other,
        entries,
        renderFile,
        label,
        nameStem,
        frame: () => frame,
        shortcutsEnabled: () => shortcutsEnabled,
        onShortcutsToggle: (enabled) => {
            shortcutsEnabled = Boolean(enabled);
        },
        trainHasData: () => trainHasData,
    });
    $("export").onclick = () => {
        if (isBusy($("export"))) return;
        ui.exportMenu();
    };
    $("help").onclick = ui.help;
    $("send").onclick = ui.send;
    $("batch-send").onclick = ui.targets;
    $("snapshot").onclick = () => {
        if (isBusy($("snapshot"))) return;
        savePicture(nameStem()).catch((e) => notice(e.message));
    };
    $("open").onclick = () => $("files").click();
    $("files").onchange = (e) => {
        openFiles([...e.target.files]);
        e.target.value = "";
    };
    for (const type of ["dragenter", "dragover", "dragleave", "drop"])
        window.addEventListener(type, (e) => {
            e.preventDefault();
            if (!e.dataTransfer?.types.includes("Files")) return;
            document.body.classList.toggle("drag", ["dragover", "dragenter"].includes(type));
            if (type === "drop") openFiles([...e.dataTransfer.files]);
        });
    $("examples").onclick = examples;
    $("system").onchange = () => {
        calcRef?.markUserDatasetSwitch?.();
        activate(active());
        markSnapshotDirty();
    };
    $("system-b").onchange = () => {
        const cur = active(),
            target = other();
        if (!cur || !target) return;
        const roleA = fieldRole(cur, $("field-a").value);
        const effectiveSpin = target.unrestricted ? roleA?.spin || "α" : "α";
        const bKey = resolveFieldKey(target, roleA, effectiveSpin, target.id === cur.id ? 1 : 0);
        choose($("field-b"), fieldOptions(target), bKey);
        const kindA = fieldKind(cur, $("field-a").value);
        const kindB = fieldKind(target, $("field-b").value);
        markSnapshotDirty();
        schedulePreservingIso(kindA, kindB);
    };
    $("remove").onclick = async () => {
        if (active()) await removeDataset(active().id);
    };
    $("clear-inactive").onclick = () => clearInactive();
    $("swap").onclick = () => {
        calcRef?.markUserDatasetSwitch?.();
        const a = active(),
            b = other(),
            ka = $("field-a").value,
            kb = $("field-b").value,
            prevKind = fieldKind(a, ka),
            nextKind = fieldKind(b, kb);
        $("system").value = b.id;
        $("system-b").value = a.id;
        choose($("field-a"), fieldOptions(b), kb);
        choose($("field-b"), fieldOptions(a), ka);
        currentMolecule = b;
        inspect(b, selectOrbital, true, followupDataset);
        if (b.unrestricted && b.mos?.[+kb]?.spin) $("spin").value = b.mos[+kb].spin;
        refreshLedger(b);
        markSnapshotDirty();
        schedulePreservingIso(prevKind, nextKind);
    };
    for (const el of all("[data-mode]"))
        el.onclick = () => {
            const was = mode;
            mode = el.dataset.mode;
            let autoIso = ["diff", "map"].includes(mode) || ["diff", "map"].includes(was);
            if (mode === "map" && was !== "map") {
                const cur = active();
                preMapSnapshot = {
                    systemA: cur?.id ?? null,
                    fieldA: $("field-a").value,
                    systemB: $("system-b").value,
                    fieldB: $("field-b").value,
                    iso,
                    isoLocked,
                };
                if (cur?.hasEsp) {
                    $("field-a").value = "rho";
                    $("system-b").value = cur.id;
                    choose($("field-b"), fieldOptions(cur), "esp");
                }
            } else if (was === "map" && mode !== "map") {
                const snap = preMapSnapshot;
                preMapSnapshot = null;
                const cur = active();
                const optsA = cur ? fieldOptions(cur) : [];
                const targetB = snap?.systemB ? items.get(snap.systemB) : null;
                const optsB = targetB && available(targetB) ? fieldOptions(targetB) : [];
                const validSnap =
                    Boolean(snap && cur && snap.systemA === cur.id) &&
                    optsA.some(([v]) => String(v) === String(snap.fieldA)) &&
                    Boolean(targetB && available(targetB)) &&
                    optsB.some(([v]) => String(v) === String(snap.fieldB));
                if (validSnap) {
                    const availableOpts = entries()
                        .filter(available)
                        .map((x) => [x.id, title(x)]);
                    choose($("system-b"), availableOpts, snap.systemB);
                    choose($("field-a"), optsA, snap.fieldA);
                    choose($("field-b"), optsB, snap.fieldB);
                    if (mode !== "diff" && snap.isoLocked && snap.iso != null) {
                        iso = snap.iso;
                        isoLocked = true;
                        $("iso-value").value = iso;
                        $("iso").value = Math.log10(iso);
                        autoIso = false;
                    }
                } else if ($("field-b").value === "esp" || snap) {
                    fillFields(true);
                }
            }
            if (mode === "diff" && was !== "diff")
                $("operation").value =
                    active().grid ||
                    ["spin", "rho", "esp"].includes($("field-a").value) ||
                    ["spin", "rho", "esp"].includes($("field-b").value)
                        ? "raw"
                        : "squared";
            markSnapshotDirty();
            schedule(autoIso);
        };
    initTablist(document.querySelector(".tabs"), (tab) => panel(tab.dataset.panel));
    $("field-a").onchange = () => {
        const cur = active();
        if (cur?.unrestricted) {
            const idx = Number($("field-a").value);
            if ($("field-a").value !== "" && Number.isInteger(idx) && cur.mos?.[idx]?.spin) {
                $("spin").value = cur.mos[idx].spin;
            }
            refreshLedger(cur);
        }
        markSnapshotDirty();
        schedulePreservingIso(lastKindA, fieldKind(cur, $("field-a").value));
    };
    $("field-b").onchange = () => {
        markSnapshotDirty();
        schedulePreservingIso(lastKindB, fieldKind(other(), $("field-b").value));
    };
    for (const id of ["operation", "interpolate", "align", "resolution"])
        $(id).onchange = () => {
            markSnapshotDirty();
            schedule(id !== "resolution");
        };
    for (const id of ["assign", "sigma"]) $(id).onchange = () => inspect(active(), selectOrbital, false, followupDataset);
    $("spin").onchange = () => {
        const m = active(),
            spin = $("spin").value,
            prevKind = fieldKind(m, $("field-a").value);
        if (m.hasBasis) {
            $("field-a").value = String(defaultKey(m, 0, spin));
            if (other() === m) $("field-b").value = String(defaultKey(m, 1, spin));
        }
        refreshLedger(m);
        markSnapshotDirty();
        schedulePreservingIso(prevKind, fieldKind(m, $("field-a").value));
    };
    $("cancel-render").onclick = cancelRender;
    $("iso-auto").onclick = resetIsoAuto;
    $("map-auto").onclick = () => {
        if (!mapRange || !frame || rendering) return;
        const extremum = Math.max(Math.abs(mapRange.min), Math.abs(mapRange.max));
        if (!Number.isFinite(extremum) || extremum <= 0) return;
        const limit = Number(extremum.toPrecision(3));
        cancelMapLimitDebounce();
        $("map-limit").value = String(limit);
        caption();
        updateAppearance({ recolor: true });
        markSnapshotDirty();
        announceStatus(t(`色标已自动适配为 ±${limit}。`, `Map scale fitted to ±${limit}.`));
    };
    $("iso").oninput = () => {
        iso = Number((10 ** Number($("iso").value)).toPrecision(3));
        isoLocked = true;
        syncIsoLock();
        $("iso-value").value = iso;
        markSnapshotDirty();
        cancelIsoDebounce();
        isoTimer = setTimeout(() => {
            isoTimer = null;
            schedule();
        }, ISO_DEBOUNCE_MS);
    };
    $("iso-value").onchange = () => {
        iso = +$("iso-value").value;
        if (!Number.isFinite(iso) || iso <= 0) {
            iso = null;
            isoLocked = false;
        } else {
            isoLocked = true;
        }
        syncIsoLock();
        markSnapshotDirty();
        schedule();
    };
    for (const id of ["wire", "style", "map-limit", "opacity"])
        $(id).oninput = () => {
            if (id === "map-limit" && !(+$("map-limit").value > 0)) return;
            $("opacity-value").textContent = $("opacity").value + "%";
            markSnapshotDirty();
            if (!frame || rendering) return;
            if (id === "style" || id === "map-limit") caption();
            if (mode === "slice") return;
            if (id === "map-limit") {
                cancelMapLimitDebounce();
                mapLimitTimer = setTimeout(() => {
                    mapLimitTimer = null;
                    if (!frame || rendering || mode === "slice" || !(+$("map-limit").value > 0)) return;
                    updateAppearance({ recolor: true });
                }, MAP_LIMIT_DEBOUNCE_MS);
                return;
            }
            updateAppearance({ recolor: false });
        };
    $("lang").onclick = () => setLanguage(en() ? "zh" : "en");
    const calc = calculation({
        active,
        load,
        entries,
        onResult: () => {
            syncStudioPlot();
            markSnapshotDirty(true);
        },
        onBatchResults: (results) => {
            lastBatchResults = Array.isArray(results) ? results.map((r) => ({ ...r })) : [];
            syncStudioPlot();
            if (lastBatchResults.length || snapshotDirty) markSnapshotDirty(true);
        },
        onBatchStateChange: () => {
            markSnapshotDirty(true);
        },
        clearInactive,
        activate,
    });
    calcRef = calc;
    function loadDefaultSample() {
        if (bootDone || active() || entries().length > 0) return defaultSamplePromise;
        bootDone = true;
        defaultSamplePromise = sample("butadiene", false)
            .then((m) => {
                if (!active()) activate(m);
                else {
                    fillFields();
                    refreshLedger();
                }
            })
            .catch((e) => {
                notice(e.message);
                setStageBusy(null);
            });
        return defaultSamplePromise;
    }
    async function restoreFromSnapshot(rawSnapshot) {
        const snap = normalizeSnapshot(rawSnapshot);
        if (!snap) {
            loadDefaultSample();
            return;
        }
        bootDone = true;
        restoringSnapshot = true;
        try {
            lastBatchResults = snap.lastBatchResults.map((r) => ({ ...r }));
            syncStudioPlot();
            const refMap = new Map();
            const datasetByJobId = new Map();
            for (const ref of snap.datasets) {
                try {
                    let loaded = null;
                    if (ref.kind === "job") {
                        loaded = await calc.restoreByJobId(ref.jobId, { select: false });
                    } else if (ref.kind === "sample") {
                        loaded = await sample(ref.sample, false);
                    }
                    if (loaded) {
                        refMap.set(refKey(ref), loaded);
                        if (ref.kind === "job") datasetByJobId.set(ref.jobId, loaded);
                    }
                } catch {
                    // Skip unavailable historical jobs during snapshot recovery.
                }
            }
            for (const item of entries()) {
                if (item.jobId && !datasetByJobId.has(item.jobId)) {
                    datasetByJobId.set(item.jobId, item);
                }
            }
            if (snap.batchRun) {
                const restoredRun = calc.hydrateBatchState(snap.batchRun, { datasetByJobId });
                if (restoredRun) {
                    lastBatchResults = restoredRun.results.map((r) => ({ ...r }));
                    syncStudioPlot();
                }
            }
            const activeItem =
                (snap.activeRef && refMap.get(refKey(snap.activeRef))) ||
                [...refMap.values()][0] ||
                entries()[0] ||
                null;
            if (!activeItem) {
                bootDone = false;
                restoringSnapshot = false;
                if (snap.batchRun) snapshotDirty = true;
                loadDefaultSample();
                return;
            }
            activate(activeItem, snap.spin, true, { deferRender: true });
            const otherItem = snap.otherRef ? refMap.get(refKey(snap.otherRef)) : null;
            if (otherItem && available(otherItem)) {
                const availableOpts = entries()
                    .filter(available)
                    .map((x) => [x.id, title(x)]);
                choose($("system-b"), availableOpts, otherItem.id);
                choose($("field-b"), fieldOptions(otherItem), defaultKey(otherItem, otherItem === activeItem ? 1 : 0, snap.spin));
            }
            if (activeItem.unrestricted && (snap.spin === "α" || snap.spin === "β")) {
                $("spin").value = snap.spin;
            }
            if (snap.fieldA && [...$("field-a").options].some((o) => o.value === snap.fieldA)) {
                $("field-a").value = snap.fieldA;
            }
            if (snap.fieldB && [...$("field-b").options].some((o) => o.value === snap.fieldB)) {
                $("field-b").value = snap.fieldB;
            }
            const canMulti = available(activeItem) && other() && available(other());
            if (snap.mode === "single") mode = "single";
            else if (snap.mode === "slice" && available(activeItem)) mode = "slice";
            else if (["split", "diff", "map"].includes(snap.mode) && canMulti) mode = snap.mode;
            else mode = "single";
            $("resolution").value = String(snap.resolution);
            $("operation").value = snap.operation;
            $("align").checked = snap.align;
            $("interpolate").checked = snap.interpolate;
            $("map-limit").value = String(snap.mapLimit);
            $("opacity").value = String(snap.opacity);
            $("opacity-value").textContent = snap.opacity + "%";
            $("wire").checked = snap.wire;
            $("style").value = snap.style;
            setSliceState({ plane: snap.slicePlane, layer: snap.sliceLayer });
            if (snap.isoLocked && snap.iso !== null) {
                iso = snap.iso;
                isoLocked = true;
                $("iso-value").value = String(iso);
                $("iso").value = String(Math.log10(iso));
            } else {
                iso = null;
                isoLocked = false;
            }
            syncIsoLock();
            setControls();
            refreshLedger(activeItem);
            schedule(!isoLocked);
            snapshotDirty = true;
        } finally {
            restoringSnapshot = false;
            syncStudioPlot();
        }
    }
    $("compute").onclick = () => calc.open(null, { preferDataset: "ifUnset", viewerMode: mode });
    $("map-compute-esp").onclick = () => calc.open(null, { esp: true, preferDataset: true });
    if (embedded && local) {
        $("back-studio").onclick = () => emit({ kind: "wl-back" });
        $("plot-single-studio").onclick = () => {
            const payload = singleStudioPayload(active());
            if (!payload) return;
            emit({ kind: "wl-properties", rows: [payload] });
        };
        $("plot-batch-studio").onclick = () => {
            if (!lastBatchResults.length) return;
            emit({ kind: "wl-properties", rows: lastBatchResults.map((r) => ({ ...r })) });
        };
        window.addEventListener("message", (e) => {
            if (e.origin !== location.origin || e.source !== parent) return;
            const msg = e.data;
            if (!msg || typeof msg !== "object") return;
            if (msg.kind === "wl-settings") {
                studioParked = Boolean(msg.studioParked);
                if (typeof msg.trainHasData === "boolean") trainHasData = msg.trainHasData;
                hideWithFallback($("back-studio"), !studioParked, [$("system"), $("open")]);
                syncStudioPlot();
                if (msg.lang && (msg.lang === "en") !== en()) setLanguage(msg.lang);
                if (!bootDone && !restoringSnapshot && !msg.hasSnapshot) {
                    loadDefaultSample();
                }
                return;
            }
            messageChain = messageChain
                .then(async () => {
                    if (msg.kind === "wl-snapshot") {
                        await restoreFromSnapshot(msg.snapshot);
                    } else if (msg.kind === "wl-geometry") {
                        const outcome = await calc.open(msg);
                        emit({
                            kind: "wl-geometry-ack",
                            requestId: msg.requestId ?? null,
                            status: outcome?.status || "opened",
                            count: Array.isArray(msg.batch) ? msg.batch.length : 1,
                            replaced: Boolean(outcome?.replaced),
                        });
                    } else if (msg.kind === "wl-replay") {
                        await calc.replay(msg.replay, { autoRun: Boolean(msg.autoRun) });
                    } else if (msg.kind === "wl-result") {
                        bootDone = true;
                        try {
                            await calc.restore(msg.result, msg.job);
                            if (msg.requestId) emit({ kind: "wl-result-ack", requestId: msg.requestId, ok: true });
                            markSnapshotDirty(true);
                        } catch (restoreErr) {
                            const errMsg = restoreErr?.message || String(restoreErr);
                            if (msg.requestId) {
                                emit({ kind: "wl-result-ack", requestId: msg.requestId, ok: false, error: errMsg });
                            }
                            notice(errMsg);
                        }
                    } else if (msg.kind === "wl-job") {
                        calc.watch(msg.job, { showLogs: Boolean(msg.showLogs) });
                    } else if (msg.kind === "wl-command") {
                        if (msg.command === "calculate") {
                            if ($("dialog").open) $("dialog").close();
                            await calc.open(null, { preferDataset: "ifUnset", viewerMode: mode });
                        } else if (msg.command === "mode" && VALID_MODES.has(msg.mode)) {
                            if (!active() && defaultSamplePromise) {
                                await defaultSamplePromise;
                            }
                            if ($("dialog").open) $("dialog").close();
                            const cur = active();
                            const grid = available(cur);
                            const canMulti = Boolean(grid && other() && available(other()));
                            const btn = document.querySelector(`[data-mode="${msg.mode}"]`);
                            if (msg.mode === "slice" && (!grid || !btn || btn.disabled)) {
                                notice(
                                    t(
                                        "当前体系没有可用于二维切片的网格或波函数数据。",
                                        "The active system has no volumetric grid or basis data for Slice mode.",
                                    ),
                                );
                            } else if (["split", "diff", "map"].includes(msg.mode) && (!canMulti || !btn || btn.disabled)) {
                                notice(
                                    t(
                                        "切换到双窗对照、差分场或表面映射需要至少两个可用的场或数据集。",
                                        "Compare, Difference, and Map modes require at least two available fields or datasets.",
                                    ),
                                );
                            } else if (btn && !btn.disabled) {
                                notice();
                                btn.click();
                            }
                        } else if (
                            msg.command === "sample" &&
                            typeof msg.sample === "string" &&
                            Object.hasOwn(samples, msg.sample)
                        ) {
                            bootDone = true;
                            if ($("dialog").open) $("dialog").close();
                            notice();
                            await sample(msg.sample, true);
                            markSnapshotDirty();
                        }
                    }
                })
                .catch((err) => {
                    if (msg?.kind === "wl-geometry") {
                        emit({
                            kind: "wl-geometry-ack",
                            requestId: msg.requestId ?? null,
                            status: "error",
                            error: err.message,
                        });
                    }
                    notice(err.message);
                });
        });
        emit({ kind: "wl-ready" });
        setTimeout(() => {
            if (!bootDone && !restoringSnapshot) loadDefaultSample();
        }, 1500);
    } else {
        loadDefaultSample();
    }
    const MODE_KEYS = { 1: "single", 2: "split", 3: "diff", 4: "slice", 5: "map" };
    window.addEventListener("keydown", (e) => {
        if (e.defaultPrevented || e.isComposing || e.repeat || $("dialog").open) return;
        if (
            embedded &&
            local &&
            (e.ctrlKey || e.metaKey) &&
            !e.altKey &&
            !e.shiftKey &&
            (e.key === "k" || e.key === "K" || e.code === "KeyK")
        ) {
            e.preventDefault();
            emit({ kind: "wl-shortcut", action: "palette" });
            return;
        }
        if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key === "Enter") {
            e.preventDefault();
            if (embedded && local) {
                emit({ kind: "wl-shortcut", action: "run" });
            } else {
                $("compute")?.click();
            }
            return;
        }
        const target = e.target;
        if (
            target &&
            (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || Boolean(target.isContentEditable))
        ) {
            return;
        }
        if (embedded && local && e.altKey && !e.ctrlKey && !e.metaKey) {
            if (/^[0-9]$/.test(e.key) || /^Digit\d$/.test(e.code)) {
                e.preventDefault();
                emit({
                    kind: "wl-jump",
                    digit: /^[0-9]$/.test(e.key) ? Number(e.key) : Number(e.code.at(-1)),
                });
                return;
            }
            if (e.key === "/" || e.key === "?" || e.code === "Slash") {
                e.preventDefault();
                emit({ kind: "wl-shortcut", action: "shortcuts" });
                return;
            }
        }
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        if (!shortcutsEnabled) return;
        const m = active();
        if (e.key === "[" || e.key === "]") {
            if (!m?.hasBasis || !m.mos?.length) return;
            const spin = $("spin").value || "α";
            const levels = m.mos
                .filter((o) => o.spin === spin)
                .sort((a, b) => a.energy - b.energy || a.index - b.index);
            if (!levels.length) return;
            const assigned = $("assign").value.toLowerCase();
            const curKey = assigned === "b" && other()?.id === m.id ? $("field-b").value : $("field-a").value;
            const curIdx = levels.findIndex((o) => String(o.index) === String(curKey));
            let nextMo;
            if (curIdx >= 0) {
                const nextIdx = Math.max(0, Math.min(levels.length - 1, curIdx + (e.key === "]" ? 1 : -1)));
                nextMo = levels[nextIdx];
            } else {
                const { h, l } = frontier(m.mos, spin);
                nextMo = h || l || levels[0];
            }
            if (nextMo) {
                e.preventDefault();
                selectOrbital(nextMo, assigned);
                announceStatus(nextMo.label);
            }
            return;
        }
        const lower = e.key.length === 1 ? e.key.toLowerCase() : "";
        if (lower === "h" || lower === "l") {
            if (!m?.hasBasis || !m.mos?.length) return;
            const spin = $("spin").value || "α";
            const { h, l } = frontier(m.mos, spin);
            const targetMo = lower === "h" ? h : l;
            if (targetMo) {
                e.preventDefault();
                selectOrbital(targetMo, $("assign").value.toLowerCase());
                announceStatus(targetMo.label);
            }
            return;
        }
        if (Object.hasOwn(MODE_KEYS, e.key)) {
            const btn = document.querySelector(`[data-mode="${MODE_KEYS[e.key]}"]`);
            if (btn && !btn.disabled) {
                e.preventDefault();
                btn.click();
            }
            return;
        }
        if (lower === "a") {
            if (!$("iso-options").hidden) {
                e.preventDefault();
                resetIsoAuto();
            }
        }
    });
}
bind();
