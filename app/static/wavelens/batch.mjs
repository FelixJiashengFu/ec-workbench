// Sequential, opt-in Studio single points. Only one queue ticket is outstanding.
// Completed work is durable in ZAO history even if a tab closes during the batch.
import {
    $,
    t,
    node,
    add,
    scrollBox,
    choose,
    button,
    emit,
    modal,
    api,
    notice,
    fmt,
    setBusy,
    embedded,
    local,
    disableWithFallback,
    hideWithFallback,
    focusControl,
    focusableIn,
    preserveFocus,
    replaceChildrenPreservingFocus,
    announceStatus,
    announceAlert,
    loadCalcPrefs,
    saveCalcPrefs,
} from "./ui.mjs";
import { EV, BOHR, symbols, check, frontier } from "./model.mjs";
import { table } from "./inspect.mjs";
import { readXYZ } from "./formats.mjs";
import { evaluatePreflightRow, suggestBatchBasis, peekQuantumStatus, fetchQuantumStatus } from "./capability.mjs";

function preflightReasonText(row, reason, ao) {
    switch (reason) {
        case "invalid_smiles":
            return row.error || t("SMILES 无法解析", "Invalid SMILES");
        case "disconnected":
            return t("含多个不相连片段", "Multiple disconnected fragments");
        case "unspecified_stereo":
            return t("未指明立体化学", "Unspecified stereochemistry");
        case "non_neutral":
            return t(`非中性体系（电荷 ${row.charge}）`, `Non-neutral charge (${row.charge})`);
        case "radical":
            return t(`含自由基电子（${row.radical_electrons}）`, `Radical electrons (${row.radical_electrons})`);
        case "unsupported_element": {
            const elems = (row.unsupported_elements || []).join(", ");
            return t(`含超限元素（${elems}）`, `Unsupported element(s) (${elems})`);
        }
        case "atom_limit":
            return t(`原子数超限（${row.atoms} > 48）`, `Atom limit (${row.atoms} > 48)`);
        case "electron_limit":
            return t(`电子数超限（${row.electrons} > 160）`, `Electron limit (${row.electrons} > 160)`);
        case "odd_electrons":
            return t(`奇数电子（${row.electrons} e⁻）`, `Odd electron count (${row.electrons} e⁻)`);
        case "ao_limit":
            return t(`基函数超限（${ao} > 400 AO）`, `Basis limit (${ao} > 400 AOs)`);
        case "no_virtual_orbitals":
            return t(`无空轨道（${ao} AO）`, `No virtual orbitals (${ao} AOs)`);
        default:
            return reason;
    }
}

export const BATCH_WORKSPACE_LIMIT = 16;

export function formatElapsed(ms) {
    const totalSeconds = Math.max(0, Math.floor((Number(ms) || 0) / 1000));
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const seconds = totalSeconds % 60;
    if (hours > 0) {
        return `${hours}:${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
    }
    return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

export function batchPhaseLabel(phase, lang) {
    const useEn =
        lang != null
            ? lang === "en"
            : typeof document !== "undefined" && document.documentElement?.lang === "en";
    const pick = (zh, eng) => (useEn ? eng : zh);
    const key = String(phase || "").toLowerCase();
    switch (key) {
        case "conformers":
            return pick("构象生成", "Conformers");
        case "queued":
            return pick("排队中", "Queued");
        case "starting":
            return pick("启动中", "Starting");
        case "scf":
            return pick("SCF 迭代", "SCF");
        case "population":
            return pick("布居分析", "Population");
        case "molden":
            return pick("波函数导出", "Molden");
        case "esp":
            return pick("静电势", "ESP");
        case "done":
            return pick("完成", "Done");
        case "running":
        case "":
            return pick("计算中", "Running");
        default:
            return String(phase);
    }
}

export function formatBatchPhaseText(phase, current = null, total = null, lang = null) {
    let text = batchPhaseLabel(phase, lang);
    const cur = Number(current);
    const tot = Number(total);
    if (String(phase || "").toLowerCase() === "scf" && Number.isInteger(cur) && cur > 0) {
        const useEn =
            lang != null
                ? lang === "en"
                : typeof document !== "undefined" && document.documentElement?.lang === "en";
        const totalPart = Number.isInteger(tot) && tot > 0 ? `/${tot}` : "";
        text += useEn ? ` · cycle ${cur}${totalPart}` : ` · 第 ${cur}${totalPart} 步`;
    }
    return text;
}

export function extractPollProgress(snapshot) {
    if (!snapshot || typeof snapshot !== "object") return null;
    const progress = snapshot.progress && typeof snapshot.progress === "object" ? snapshot.progress : null;
    const stage = progress?.phase || snapshot.status || "running";
    const percent = progress?.percent ?? 0;
    const current = Number.isInteger(progress?.current) ? progress.current : null;
    const total = Number.isInteger(progress?.total) ? progress.total : null;
    const logs = Array.isArray(snapshot.logs) ? snapshot.logs : null;
    return { stage, percent, current, total, logs };
}

export function moleculeSubFraction(stage, backendPercent = 0) {
    const key = String(stage || "").toLowerCase();
    if (key === "conformers") return 0.05;
    if (key === "done") return 1;
    const pct = Math.max(0, Math.min(100, Number(backendPercent) || 0));
    return 0.1 + 0.9 * (pct / 100);
}

export function computeBatchProgress(doneCount, totalCount, subFraction = 0) {
    if (!Number.isFinite(totalCount) || totalCount <= 0) return 0;
    const clampedSub = Math.max(0, Math.min(1, Number(subFraction) || 0));
    const done = Math.max(0, Number(doneCount) || 0);
    return Math.max(0, Math.min(100, ((done + clampedSub) / totalCount) * 100));
}

export function getRetryableRows(rows) {
    return Array.isArray(rows) ? rows.filter((r) => !r.skipped && !r.datasetId) : [];
}

export function checkRetryCapacity(loadedCount, targetCount, limit = BATCH_WORKSPACE_LIMIT) {
    const loaded = Math.max(0, Number(loadedCount) || 0);
    const needed = Math.max(0, Number(targetCount) || 0);
    return {
        ok: loaded + needed <= limit,
        loaded,
        needed,
        limit,
    };
}

export function summarizePreflightSelection(evaluated) {
    const items = Array.isArray(evaluated) ? evaluated : [];
    let eligibleCount = 0;
    let readyCount = 0;
    let excludedCount = 0;
    let skipCount = 0;
    for (const item of items) {
        if (item?.eligible === true) {
            eligibleCount++;
            if (item.included !== false) readyCount++;
            else excludedCount++;
        } else if (item?.eligible === false) {
            skipCount++;
        }
    }
    return { eligibleCount, readyCount, excludedCount, skipCount };
}

export function trimSelectionToFit(evaluated, loadedCount, limit = BATCH_WORKSPACE_LIMIT) {
    const items = Array.isArray(evaluated) ? evaluated : [];
    const available = Math.max(0, limit - Math.max(0, Number(loadedCount) || 0));
    let kept = 0;
    return items.map((item) => {
        if (item?.eligible !== true) return item?.included !== false;
        if (item.included === false) return false;
        if (kept < available) {
            kept++;
            return true;
        }
        return false;
    });
}

export function shouldAutoFocusBatchResult({
    firstCompletedId = null,
    userSwitched = false,
    initialActiveId = null,
    currentActiveId = null,
} = {}) {
    if (!firstCompletedId) return false;
    if (userSwitched) return false;
    if (initialActiveId !== currentActiveId) return false;
    return true;
}

export function queuePendingBatch(currentPending, incomingBatch) {
    const rows = Array.isArray(incomingBatch) ? incomingBatch.map((r) => ({ ...r })) : [];
    const replaced = Boolean(Array.isArray(currentPending) && currentPending.length > 0);
    return { pending: rows, replaced };
}

const ALLOWED_METHODS = ["HF", "PBE0", "B3LYP"];
const ALLOWED_BASES = ["sto-3g", "6-31g*", "def2-svp"];
const MAX_BATCH_ROWS = 12;

export function extractBatchReviewOptions(source) {
    if (!source || typeof source !== "object") return null;
    const src = source.options && typeof source.options === "object" ? source.options : source;
    const out = {};
    if (ALLOWED_METHODS.includes(src.method)) out.method = src.method;
    if (ALLOWED_BASES.includes(src.basis)) out.basis = src.basis;
    if (typeof src.esp === "boolean") out.esp = src.esp;
    if (src.batchMeta && typeof src.batchMeta === "object") {
        out.batchMeta = {
            totalUnique: Math.max(0, Math.trunc(Number(src.batchMeta.totalUnique) || 0)),
            truncatedCount: Math.max(0, Math.trunc(Number(src.batchMeta.truncatedCount) || 0)),
            mixedSettings: Boolean(src.batchMeta.mixedSettings),
            nonNeutralCount: Math.max(0, Math.trunc(Number(src.batchMeta.nonNeutralCount) || 0)),
        };
    }
    return Object.keys(out).length ? out : null;
}

export function queuePendingHandoff(currentPending, incoming) {
    const replaced = Boolean(
        currentPending &&
            ((currentPending.kind === "batch" && Array.isArray(currentPending.rows) && currentPending.rows.length > 0) ||
                (currentPending.kind === "single" && currentPending.payload)),
    );
    if (Array.isArray(incoming) || incoming?.kind === "batch" || Array.isArray(incoming?.batch)) {
        const rawRows = Array.isArray(incoming) ? incoming : incoming.rows || incoming.batch || [];
        const rows = rawRows.map((r) => ({ ...r }));
        const pending = { kind: "batch", rows, count: rows.length };
        const opts = Array.isArray(incoming) ? null : extractBatchReviewOptions(incoming);
        if (opts) pending.options = opts;
        return {
            pending,
            replaced,
        };
    }
    const rawPayload = incoming?.kind === "single" && incoming.payload ? incoming.payload : incoming || {};
    const payload = { ...rawPayload };
    if (Array.isArray(rawPayload.conformers)) {
        payload.conformers = rawPayload.conformers.map((c) => ({ ...c }));
    }
    if (rawPayload.cachedGeometry && typeof rawPayload.cachedGeometry === "object") {
        payload.cachedGeometry = {
            ...rawPayload.cachedGeometry,
            atoms: Array.isArray(rawPayload.cachedGeometry.atoms)
                ? rawPayload.cachedGeometry.atoms.map((a) => (Array.isArray(a) ? [...a] : a))
                : [],
        };
    }
    const label = String(payload.name || payload.smiles || "Molecule").trim() || "Molecule";
    return {
        pending: { kind: "single", payload, name: label },
        replaced,
    };
}

export const ALLOWED_CONVERGENCE = ["standard", "damped", "second_order"];

export function normalizeConvergence(value) {
    return ALLOWED_CONVERGENCE.includes(value) ? value : "standard";
}

function convergenceOptions() {
    return [
        ["standard", t("标准 DIIS", "Standard DIIS")],
        ["damped", t("阻尼 + 能级移动", "Damped + level shift")],
        ["second_order", t("二阶牛顿 (SOSCF)", "Second-order (SOSCF)")],
    ];
}

export function normalizeRowDiagnostics(diag) {
    if (!diag || typeof diag !== "object" || Array.isArray(diag)) return null;
    const reason = typeof diag.reason === "string" ? diag.reason.trim().slice(0, 64) : "";
    if (!reason) return null;
    const cycles = Number.isInteger(diag.cycles) ? diag.cycles : null;
    const maxCycle = Number.isInteger(diag.max_cycle) ? diag.max_cycle : null;
    const energy = Number.isFinite(diag.energy) ? diag.energy : null;
    const deltaE = Number.isFinite(diag.delta_e) ? diag.delta_e : null;
    const convergence = ALLOWED_CONVERGENCE.includes(diag.convergence) ? diag.convergence : null;
    return {
        reason,
        cycles,
        max_cycle: maxCycle,
        convergence,
        energy,
        delta_e: deltaE,
    };
}

export function createBatchJobError(snapshot) {
    const message = snapshot?.error || snapshot?.status || "Calculation failed";
    const err = new Error(message);
    const diagnostics = normalizeRowDiagnostics(snapshot?.diagnostics);
    if (diagnostics) err.diagnostics = diagnostics;
    return err;
}

export function suggestStabilizedConvergence(currentConvergence = "standard", diagnostics = null) {
    if (diagnostics?.reason === "scf_not_converged") {
        const failedWith = ALLOWED_CONVERGENCE.includes(diagnostics.convergence)
            ? diagnostics.convergence
            : normalizeConvergence(currentConvergence);
        return failedWith === "damped" ? "second_order" : "damped";
    }
    return normalizeConvergence(currentConvergence);
}

export function formatBatchFailureStatus(errorText, diagnostics = null, lang = null) {
    const useEn =
        lang != null
            ? lang === "en"
            : typeof document !== "undefined" && document.documentElement?.lang === "en";
    if (diagnostics && diagnostics.reason === "scf_not_converged") {
        const cycles = Number.isInteger(diagnostics.cycles) ? diagnostics.cycles : null;
        const maxCycle = Number.isInteger(diagnostics.max_cycle) ? diagnostics.max_cycle : null;
        const energy = Number.isFinite(diagnostics.energy) ? diagnostics.energy : null;
        const deltaE = Number.isFinite(diagnostics.delta_e) ? diagnostics.delta_e : null;
        const parts = [];
        if (cycles != null) parts.push(maxCycle ? `${cycles}/${maxCycle}` : String(cycles));
        if (energy != null) parts.push(`E = ${energy.toFixed(6)} Eh`);
        if (deltaE != null) parts.push(`ΔE = ${deltaE >= 0 ? "+" : ""}${deltaE.toExponential(2)} Eh`);
        const suffix = parts.length ? ` (${parts.join(", ")})` : "";
        return useEn ? `SCF not converged${suffix}` : `SCF 未收敛${suffix}`;
    }
    return errorText || (useEn ? "Calculation failed" : "计算失败");
}

export function clampHandoffCharge(charge) {
    const n = Number(charge);
    if (!Number.isFinite(n)) return 0;
    return Math.max(-5, Math.min(5, Math.trunc(n)));
}

export function clampHandoffMultiplicity(multiplicity) {
    const n = Number(multiplicity);
    if (!Number.isFinite(n)) return 1;
    return Math.max(1, Math.min(7, Math.trunc(n)));
}

export function inferMultiplicity(radicalElectrons) {
    const n = Number(radicalElectrons);
    const rad = Number.isFinite(n) ? Math.max(0, Math.trunc(n)) : 0;
    return Math.max(1, Math.min(7, rad + 1));
}

export function buildCalcHandoff(row, { method, basis, esp = false, convergence, charge, radicalElectrons, multiplicity } = {}) {
    const rawCharge = charge !== undefined && charge !== null ? charge : row?.charge;
    const rawMult = multiplicity !== undefined && multiplicity !== null ? multiplicity : row?.multiplicity;
    const rawRadicals =
        radicalElectrons !== undefined && radicalElectrons !== null
            ? radicalElectrons
            : (row?.radicalElectrons ?? row?.radical_electrons ?? 0);
    const hasExplicitMult = rawMult !== undefined && rawMult !== null && Number.isFinite(Number(rawMult));
    const handoff = {
        name: row?.name || "",
        smiles: row?.smiles || "",
        method,
        basis,
        esp: Boolean(esp),
        charge: clampHandoffCharge(rawCharge),
        multiplicity: hasExplicitMult ? clampHandoffMultiplicity(rawMult) : inferMultiplicity(rawRadicals),
    };
    const hasScfFailure = row?.diagnostics?.reason === "scf_not_converged";
    if (convergence !== undefined || hasScfFailure) {
        handoff.convergence = hasScfFailure
            ? suggestStabilizedConvergence(convergence, row.diagnostics)
            : normalizeConvergence(convergence);
    }
    const cached = getCachedRowGeometry(row);
    if (cached) {
        handoff.cachedGeometry = cached;
    }
    return handoff;
}

export function createOpenInCalcButton(row, handoffSource, openCalc, cls, focusKey = null) {
    const btn = button(
        t("在计算器打开", "Open in Calculate"),
        () => {
            const source = typeof handoffSource === "function" ? handoffSource() : handoffSource;
            openCalc(buildCalcHandoff(row, source));
        },
        cls,
        { context: row?.name },
    );
    if (focusKey != null) btn.dataset.focusKey = focusKey;
    return btn;
}

export function getCachedRowGeometry(row) {
    const cached = row?.cachedGeometry;
    if (!cached || typeof cached !== "object") return null;
    if (typeof row?.smiles !== "string" || !row.smiles || cached.smiles !== row.smiles) return null;
    if (typeof cached.geometry !== "string" || !cached.geometry.trim()) return null;
    if (!Array.isArray(cached.atoms) || !cached.atoms.length) return null;
    return {
        geometry: cached.geometry,
        atoms: cached.atoms.map((a) => [...a]),
    };
}

function normalizeQmResult(r, fallbackName) {
    if (!r || typeof r !== "object" || Array.isArray(r)) return null;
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
    return {
        name: rawName || fallbackName,
        smiles,
        qm_source: qmSource,
        qm_homo: r.qm_homo,
        qm_lumo: r.qm_lumo,
        qm_gap: r.qm_gap,
    };
}

export function normalizeBatchTriage(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    if (!Array.isArray(raw.rows) || !raw.rows.length) return null;
    const method = ALLOWED_METHODS.includes(raw.method) ? raw.method : "HF";
    const basis = ALLOWED_BASES.includes(raw.basis) ? raw.basis : "6-31g*";
    const esp = Boolean(raw.esp);
    const convergence = normalizeConvergence(raw.convergence);
    const rows = [];
    for (let i = 0; i < Math.min(raw.rows.length, MAX_BATCH_ROWS); i++) {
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
        const charge = clampHandoffCharge(r.charge);
        const rawRad = Number(r.radicalElectrons ?? r.radical_electrons ?? 0);
        const radicalElectrons = Number.isFinite(rawRad) ? Math.max(0, Math.min(6, Math.trunc(rawRad))) : 0;
        const result = skipped ? null : normalizeQmResult(r.result, name);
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
    return { method, basis, esp, convergence, rows };
}

export function batches({
    entries,
    active,
    restore,
    fromMolblock,
    setJob,
    onJobLogs,
    resetJobLogs,
    busy,
    clearInactive,
    onBatchResults,
    onBatchStateChange,
    activate,
    openCalc,
}) {
    let state = null,
        lastRun = null,
        statusView = null,
        statusDismissed = false,
        userSwitchedDuringRun = false,
        pendingHandoff = null,
        lastBatchAnnouncement = "",
        lastBatchWorking = false;
    const area = $("batch-status");
    const toggleBtn = $("batch-status-toggle");
    const pendingArea = $("batch-pending");

    function syncStatusToggle() {
        if (!toggleBtn) return;
        const hasRun = Boolean(lastRun);
        if (!hasRun) {
            hideWithFallback(toggleBtn, true, [$("system"), $("open")]);
            toggleBtn.setAttribute("aria-expanded", "false");
            return;
        }
        toggleBtn.hidden = false;
        const expanded = !area.hidden;
        toggleBtn.setAttribute("aria-expanded", String(expanded));
        const eligibleTotal = lastRun.rows.filter((r) => !r.skipped).length;
        const badge = toggleBtn.querySelector(".batch-toggle-badge");
        if (badge) {
            badge.textContent = ` · ${lastRun.results.length}/${eligibleTotal}`;
        }
        const label = t(
            `批量状态（${lastRun.results.length}/${eligibleTotal}）`,
            `Batch status (${lastRun.results.length}/${eligibleTotal})`,
        );
        toggleBtn.setAttribute("aria-label", label);
        toggleBtn.title = label;
    }

    function dismissStatus(fallback = [$("system"), $("open")]) {
        statusDismissed = true;
        hideWithFallback(area, true, fallback);
        syncStatusToggle();
    }

    function openStatus() {
        if (!lastRun) return;
        statusDismissed = false;
        area.hidden = false;
        describe(lastRun, Boolean(state));
        syncStatusToggle();
    }

    if (toggleBtn) {
        toggleBtn.onclick = () => {
            if (!lastRun) return;
            if (area.hidden) openStatus();
            else dismissStatus([toggleBtn, $("system")]);
        };
    }

    function clearPendingHandoff(fallback = [$("system"), $("open")]) {
        pendingHandoff = null;
        if (pendingArea) {
            hideWithFallback(pendingArea, true, fallback);
            pendingArea.replaceChildren();
        }
    }

    function renderPendingBanner({ replaced = false, announce = false } = {}) {
        if (!pendingArea) return;
        if (
            !pendingHandoff ||
            (pendingHandoff.kind === "batch" && !pendingHandoff.rows?.length) ||
            (pendingHandoff.kind === "single" && !pendingHandoff.payload)
        ) {
            clearPendingHandoff();
            return;
        }
        const isBatch = pendingHandoff.kind === "batch";
        const count = isBatch ? pendingHandoff.rows.length : 1;
        const label = isBatch ? "" : pendingHandoff.name;
        const isBusy = Boolean(busy());
        const msg = isBatch
            ? isBusy
                ? replaced
                    ? t(
                          `已替换暂存的批量请求：最新 ${count} 个分子将在当前计算完成后等待预检。`,
                          `Replaced queued batch: ${count} molecule(s) waiting for the active calculation to finish.`,
                      )
                    : t(
                          `当前有计算正在运行，已暂存 ${count} 个分子的批量请求，空闲后可一键预检。`,
                          `Calculation active — queued ${count} molecule(s) for batch review once idle.`,
                      )
                : t(
                      `当前已空闲：已暂存 ${count} 个分子等待批量预检。`,
                      `Ready to review queued batch (${count} molecule(s)).`,
                  )
            : isBusy
              ? replaced
                  ? t(
                        `已替换暂存请求：${label} 将在当前计算完成后等待打开。`,
                        `Replaced queued handoff: ${label} is waiting for the active calculation to finish.`,
                    )
                  : t(
                        `当前有计算正在运行，已暂存 ${label} 的单点请求，空闲后可一键打开。`,
                        `Calculation active — queued ${label} for single-point setup once idle.`,
                    )
              : t(
                    `当前已空闲：已暂存 ${label} 等待打开单点计算。`,
                    `Ready to open queued molecule (${label}).`,
                );
        const text = node("span", msg, "pending-batch-text");
        const actions = node("div", null, "actions");
        if (!isBusy) {
            if (isBatch) {
                const reviewBtn = button(
                    t("预检暂存批次", "Review queued batch"),
                    () => {
                        const queued = pendingHandoff?.rows;
                        const queuedOpts = pendingHandoff?.options || null;
                        clearPendingHandoff([$("system"), $("open")]);
                        if (queued?.length) review(queued, queuedOpts).catch((e) => notice(e.message));
                    },
                    "primary",
                );
                reviewBtn.id = "review-pending-batch";
                reviewBtn.dataset.focusKey = "pending-review";
                actions.append(reviewBtn);
            } else {
                const openBtn = button(
                    t("打开暂存分子", "Open queued molecule"),
                    () => {
                        const queued = pendingHandoff?.payload;
                        clearPendingHandoff([$("system"), $("open")]);
                        if (queued && openCalc) Promise.resolve(openCalc(queued)).catch((e) => notice(e.message));
                    },
                    "primary",
                );
                openBtn.id = "open-pending-handoff";
                openBtn.dataset.focusKey = "pending-open";
                actions.append(openBtn);
            }
        }
        const clearBtn = button(t("清除暂存", "Clear queued"), () => {
            const wasBatch = pendingHandoff?.kind === "batch";
            clearPendingHandoff([$("system"), $("open")]);
            announceStatus(
                wasBatch
                    ? t("已清除暂存的批量请求。", "Cleared queued batch.")
                    : t("已清除暂存请求。", "Cleared queued handoff."),
            );
        });
        clearBtn.id = "clear-pending-batch";
        clearBtn.dataset.focusKey = "pending-clear";
        actions.append(clearBtn);
        pendingArea.hidden = false;
        replaceChildrenPreservingFocus(pendingArea, [text, actions], [() => focusableIn(pendingArea)[0], $("system")]);
        if (announce) announceStatus(msg);
    }

    function onIdle() {
        if (pendingHandoff) {
            renderPendingBanner({ announce: true });
        }
    }

    function markUserDatasetSwitch() {
        if (state) userSwitchedDuringRun = true;
    }

    function refreshLanguage() {
        if (lastRun) {
            const wasOpen = area.querySelector("details")?.open ?? false;
            statusView = null;
            describe(lastRun, Boolean(state));
            if (statusView?.detail) statusView.detail.open = wasOpen;
        } else {
            syncStatusToggle();
        }
        if (pendingHandoff) {
            renderPendingBanner({ announce: false });
        }
    }

    function clearRetryHint(fallback = null) {
        if (!statusView?.retryHint) return;
        const hint = statusView.retryHint;
        if (typeof document !== "undefined" && hint.contains(document.activeElement)) {
            focusControl(fallback) || focusControl($("retry-batch")) || focusControl($("system"));
        }
        hint.replaceChildren();
        hint.hidden = true;
    }

    function showRetryCapacityWarning(run, targets, cap) {
        if (!statusView?.retryHint) return;
        const hint = statusView.retryHint;
        const msg = t(
            `对照表最多 ${cap.limit} 个体系（当前已载入 ${cap.loaded} 个，重试需要 ${cap.needed} 个空位）。请清除非当前数据后再重试。`,
            `Workspace holds ${cap.limit} datasets (${cap.loaded} loaded, ${cap.needed} needed for retry). Clear inactive datasets to continue.`,
        );
        hint.replaceChildren(node("p", msg));
        if (clearInactive && cap.loaded > 1) {
            const inactiveCount = cap.loaded - 1;
            const clearBtn = button(
                t(`清除非当前数据（${inactiveCount}）`, `Clear inactive datasets (${inactiveCount})`),
                async () => {
                    const hadFocus = typeof document !== "undefined" && document.activeElement === clearBtn;
                    disableWithFallback(clearBtn, true, [$("retry-batch"), $("system")]);
                    try {
                        await clearInactive();
                    } finally {
                        if (hint.isConnected) {
                            const updated = checkRetryCapacity(entries().length, targets.length);
                            describe(run, Boolean(state));
                            if (updated.ok) {
                                clearRetryHint($("retry-batch"));
                                if (hadFocus) focusControl($("retry-batch")) || focusControl($("system"));
                            } else {
                                showRetryCapacityWarning(run, targets, updated);
                            }
                        }
                    }
                },
            );
            clearBtn.id = "clear-inactive-retry";
            hint.append(add(node("div", null, "actions"), clearBtn));
        }
        hint.hidden = false;
        announceStatus(msg);
    }

    function describe(run, working = false) {
        lastRun = run;
        const wasOpen = area.querySelector("details")?.open ?? false;
        area.hidden = statusDismissed;
        const eligibleTotal = run.rows.filter((r) => !r.skipped).length;
        const formatSummary = () =>
            "PySCF · " +
            run.method +
            " / " +
            run.basis +
            " · " +
            run.results.length +
            " / " +
            eligibleTotal +
            (eligibleTotal < run.rows.length
                ? t(`（跳过 ${run.rows.length - eligibleTotal}）`, ` (${run.rows.length - eligibleTotal} skipped)`)
                : "");
        const summaryStr = formatSummary();

        if (statusView?.run !== run || !statusView.summaryText.isConnected) {
            const summaryText = node("strong", summaryStr);
            const actions = node("div", null, "actions");
            const summary = add(node("div", null, "titlebar"), summaryText, actions);
            const retryHint = node("div", null, "advisor warn");
            retryHint.id = "batch-retry-hint";
            retryHint.hidden = true;
            const retryMethod = node("select");
            retryMethod.id = "batch-retry-method";
            retryMethod.setAttribute("aria-label", t("重试方法", "Retry method"));
            choose(
                retryMethod,
                ALLOWED_METHODS.map((s) => [s, s]),
                run.method,
            );
            const retryBasis = node("select");
            retryBasis.id = "batch-retry-basis";
            retryBasis.setAttribute("aria-label", t("重试基组", "Retry basis"));
            choose(
                retryBasis,
                ALLOWED_BASES.map((s) => [s, s]),
                run.basis,
            );
            const retryConvergence = node("select");
            retryConvergence.id = "batch-retry-convergence";
            retryConvergence.setAttribute("aria-label", t("重试 SCF 收敛预设", "Retry SCF convergence"));
            choose(retryConvergence, convergenceOptions(), normalizeConvergence(run.convergence));
            const retryEsp = node("input");
            retryEsp.type = "checkbox";
            retryEsp.id = "batch-retry-esp";
            retryEsp.checked = Boolean(run.esp);
            retryEsp.setAttribute("aria-label", t("重试时计算静电势", "Compute ESP on retry"));
            const syncRetrySettings = () => {
                run.method = retryMethod.value;
                run.basis = retryBasis.value;
                run.convergence = normalizeConvergence(retryConvergence.value);
                run.esp = retryEsp.checked;
                summaryText.textContent = formatSummary();
                onBatchStateChange?.();
            };
            retryMethod.onchange = syncRetrySettings;
            retryBasis.onchange = syncRetrySettings;
            retryConvergence.onchange = syncRetrySettings;
            retryEsp.onchange = syncRetrySettings;
            const retrySettings = add(
                node("div", null, "inline batch-retry-settings"),
                add(node("label", null, "batch-retry-field"), node("span", t("重试方法", "Retry method")), retryMethod),
                add(node("label", null, "batch-retry-field"), node("span", t("基组", "Basis")), retryBasis),
                add(node("label", null, "batch-retry-field"), node("span", t("SCF 收敛", "SCF")), retryConvergence),
                add(node("label", null, "batch-retry-esp"), retryEsp, document.createTextNode("ESP")),
            );
            retrySettings.id = "batch-retry-settings";
            retrySettings.hidden = true;
            const detail = add(node("details"), node("summary", t("查看各行结果", "Review rows")));
            const rowsTable = table(
                [t("名称", "Name"), "SMILES", t("状态或能隙", "Status or gap"), t("操作", "Action")],
                run.rows.map((r) => [r.name, r.smiles, r.status || "—", ""]),
                { caption: t("批量计算各行结果", "Batch calculation row results") },
            );
            const bodyRows = [...rowsTable.querySelectorAll("tbody tr")];
            const statusCells = bodyRows.map((tr) => tr.children[2]);
            const actionCells = bodyRows.map((tr) => tr.children[3]);
            detail.append(scrollBox(rowsTable, t("批量计算各行结果", "Batch calculation rows")));
            detail.open = wasOpen;
            area.replaceChildren(summary, retryHint, retrySettings, detail);
            statusView = {
                run,
                summaryText,
                actions,
                retryHint,
                retrySettings,
                retryMethod,
                retryBasis,
                retryConvergence,
                retryEsp,
                detail,
                statusCells,
                actionCells,
                lastActionsKey: "",
            };
            lastBatchAnnouncement = "";
            lastBatchWorking = false;
        } else {
            statusView.summaryText.textContent = summaryStr;
            if (statusView.retryMethod.value !== run.method) statusView.retryMethod.value = run.method;
            if (statusView.retryBasis.value !== run.basis) statusView.retryBasis.value = run.basis;
            const normalizedConv = normalizeConvergence(run.convergence);
            if (statusView.retryConvergence.value !== normalizedConv) statusView.retryConvergence.value = normalizedConv;
            if (statusView.retryEsp.checked !== Boolean(run.esp)) statusView.retryEsp.checked = Boolean(run.esp);
            for (let i = 0; i < run.rows.length; i++) {
                statusView.statusCells[i].textContent = run.rows[i].status || "—";
            }
        }

        const currentEntries = entries();
        const summaryEl = statusView.detail.querySelector("summary");
        run.rows.forEach((r, i) => {
            const cell = statusView.actionCells[i];
            if (!cell) return;
            const canInspect = Boolean(r.datasetId && activate && currentEntries.some((x) => x.id === r.datasetId));
            const canRetry = !working && !r.skipped && !r.datasetId;
            const canOpenSkippedCalc = !working && Boolean(r.skipped && openCalc);
            if (canInspect) {
                if (cell.firstElementChild?.classList?.contains("batch-inspect")) return;
                if (typeof document !== "undefined" && cell.contains(document.activeElement)) {
                    focusControl(summaryEl) || focusControl($("system"));
                }
                const inspectBtn = button(
                    t("查看", "Inspect"),
                    () => {
                        const current = entries().find((x) => x.id === r.datasetId);
                        if (current) {
                            markUserDatasetSwitch();
                            activate(current);
                        }
                    },
                    "batch-inspect",
                );
                inspectBtn.setAttribute("aria-label", t("查看 ", "Inspect ") + r.name);
                cell.replaceChildren(inspectBtn);
            } else if (canRetry) {
                const stabilizedPreset =
                    r.diagnostics?.reason === "scf_not_converged"
                        ? suggestStabilizedConvergence(run.convergence, r.diagnostics)
                        : null;
                const actionKey = `retry:${stabilizedPreset || ""}:${openCalc ? 1 : 0}:${t("zh", "en")}`;
                if (cell.dataset.actionKey === actionKey && cell.querySelector(".batch-retry")) return;
                if (typeof document !== "undefined" && cell.contains(document.activeElement)) {
                    focusControl(summaryEl) || focusControl($("system"));
                }
                const retryBtn = button(
                    t("重试", "Retry"),
                    () => retry(run, [r]),
                    "batch-retry",
                );
                retryBtn.setAttribute("aria-label", t("重试 ", "Retry ") + r.name);
                const rowActions = node("div", null, "batch-row-actions");
                rowActions.append(retryBtn);
                if (stabilizedPreset) {
                    const stabLabel =
                        stabilizedPreset === "damped"
                            ? t("阻尼 SCF 重试", "Retry damped SCF")
                            : t("二阶 SOSCF 重试", "Retry SOSCF");
                    const stabBtn = button(
                        stabLabel,
                        () => retry(run, [r], { convergence: stabilizedPreset }),
                        "batch-retry-stabilized",
                    );
                    stabBtn.setAttribute(
                        "aria-label",
                        stabilizedPreset === "damped"
                            ? t("使用阻尼 SCF 重试 ", "Retry ") + r.name + t("", " with damped SCF")
                            : t("使用二阶 SOSCF 重试 ", "Retry ") + r.name + t("", " with second-order SCF"),
                    );
                    rowActions.append(stabBtn);
                }
                if (openCalc) {
                    rowActions.append(createOpenInCalcButton(r, run, openCalc, "batch-open-calc"));
                }
                cell.dataset.actionKey = actionKey;
                cell.replaceChildren(rowActions);
            } else if (canOpenSkippedCalc) {
                if (cell.querySelector(".batch-open-calc") && !cell.querySelector(".batch-retry")) return;
                if (typeof document !== "undefined" && cell.contains(document.activeElement)) {
                    focusControl(summaryEl) || focusControl($("system"));
                }
                delete cell.dataset.actionKey;
                cell.replaceChildren(createOpenInCalcButton(r, run, openCalc, "batch-open-calc"));
            } else if (cell.childElementCount) {
                if (typeof document !== "undefined" && cell.contains(document.activeElement)) {
                    focusControl($("cancel-job")) || focusControl(summaryEl) || focusControl($("system"));
                }
                delete cell.dataset.actionKey;
                cell.replaceChildren();
            }
        });

        const { actions, detail, retrySettings } = statusView;
        if (working) {
            clearRetryHint($("cancel-job"));
            hideWithFallback(retrySettings, true, [$("cancel-job"), summaryEl, $("system")]);
            if (actions.childElementCount) {
                if (typeof document !== "undefined" && actions.contains(document.activeElement)) {
                    focusControl($("cancel-job")) || focusControl(summaryEl) || focusControl($("system"));
                }
                actions.replaceChildren();
            }
            statusView.lastActionsKey = "working";
        } else {
            if (run.results.length < run.rows.length || run.results.length > 0) detail.open = true;
            const retryable = getRetryableRows(run.rows);
            hideWithFallback(retrySettings, retryable.length === 0, [summaryEl, $("system")]);
            const showPlot = Boolean(run.results.length && embedded && local);
            const actionsKey = `done:${retryable.length}:${showPlot ? 1 : 0}:${t("zh", "en")}`;
            if (statusView.lastActionsKey !== actionsKey || !actions.childElementCount) {
                if (typeof document !== "undefined" && actions.contains(document.activeElement)) {
                    focusControl(summaryEl) || focusControl($("system"));
                }
                actions.replaceChildren();
                if (retryable.length > 0) {
                    const retryAll = button(
                        t(
                            `重试失败/已停止（${retryable.length}）`,
                            `Retry failed/stopped (${retryable.length})`,
                        ),
                        () => retry(run, getRetryableRows(run.rows)),
                        showPlot ? "batch-retry-all" : "primary batch-retry-all",
                    );
                    retryAll.id = "retry-batch";
                    actions.append(retryAll);
                }
                if (showPlot) {
                    const send = button(
                        t("写回工作室散点图", "Plot in Studio"),
                        () => {
                            emit({ kind: "wl-properties", rows: run.results });
                            dismissStatus([$("system"), $("open")]);
                        },
                        "primary",
                    );
                    send.id = "plot-in-studio";
                    actions.append(send);
                }
                actions.append(
                    button(t("收起", "Dismiss"), () => {
                        dismissStatus([$("system"), $("open")]);
                    }),
                );
                statusView.lastActionsKey = actionsKey;
            }
        }

        syncStatusToggle();
        const announceMsg =
            !working && lastBatchWorking ? summaryStr + " · " + t("批量计算已完成", "Batch complete") : summaryStr;
        if (announceMsg !== lastBatchAnnouncement) {
            lastBatchAnnouncement = announceMsg;
            announceStatus(announceMsg);
        }
        lastBatchWorking = working;
    }

    async function cancel() {
        if (!state) return false;
        const active = state;
        active.stop = true;
        setBusy($("cancel-job"), true);
        if (active.job) {
            try {
                await api("jobs/" + encodeURIComponent(active.job) + "/cancel", {});
            } catch (e) {
                notice(e.message);
            }
        }
        return true;
    }

    async function single(run, row, onProgress) {
        let geometry;
        let atoms;
        const cached = getCachedRowGeometry(row);
        if (cached) {
            geometry = cached.geometry;
            atoms = cached.atoms;
        } else {
            onProgress?.({ stage: "conformers", percent: 0 });
            const c = await api("studio/conformers", { smiles: row.smiles, count: 8 });
            if (run.stop) return;
            check(!c.unspecified_stereo, t("请先指定立体化学", "Resolve stereochemistry"));
            check(!c.radical_electrons && c.charge === 0, t("批量限中性闭壳层", "Neutral closed shells only"));
            const conf = c.conformers.find((f) => f.converged);
            check(conf, t("构象未收敛", "No converged conformer"));
            const mol = readXYZ(fromMolblock(conf.molblock, row.name), row.name);
            check(
                mol.atoms.length <= 48 && mol.atoms.every((a) => a.z >= 1 && a.z <= 18),
                t("元素或原子数超限", "Atom or element limit"),
            );
            geometry = "ETKDGv3 · " + c.method + " #" + (c.conformers.indexOf(conf) + 1) + " · lowest converged";
            atoms = mol.atoms.map((a) => [symbols[a.z], ...a.r.map((x) => x * BOHR)]);
            row.cachedGeometry = {
                smiles: row.smiles,
                geometry,
                atoms: atoms.map((a) => [...a]),
            };
        }
        const payload = {
            ...(window.__zaoGetJobProvenance?.() || {}),
            name: row.name.slice(0, 128),
            smiles: row.smiles,
            charge: 0,
            multiplicity: 1,
            method: run.method,
            basis: run.basis,
            esp: Boolean(run.esp),
            convergence: normalizeConvergence(run.convergence),
            geometry,
            atoms,
            ...(run.batchId ? { batch_id: run.batchId } : {}),
            ...(run.batchLabel ? { batch_label: run.batchLabel } : {}),
        };
        const { job_id } = await api("quantum/calculate", payload);
        run.job = job_id;
        onProgress?.({ stage: "queued", percent: 0 });
        emit({ kind: "wl-queue" });
        if (run.stop) await cancel();
        let failures = 0;
        try {
            while (true) {
                let snapshot;
                try {
                    snapshot = await api("jobs/" + encodeURIComponent(job_id));
                    failures = 0;
                } catch (e) {
                    if (++failures > 3) {
                        run.stop = true;
                        throw Error(t("连接中断，请检查任务历史", "Connection lost. Check task history."));
                    }
                }
                if (snapshot?.status === "done") {
                    onProgress?.({
                        stage: "done",
                        percent: 100,
                        current: null,
                        total: null,
                        logs: Array.isArray(snapshot.logs) ? snapshot.logs : null,
                    });
                    const m = await restore(snapshot.result, job_id, { select: false });
                    const { h, l, gap } = frontier(m.mos);
                    check(h && l && gap != null, "No frontier pair");
                    row.datasetId = m.id;
                    row.jobId = job_id;
                    row.diagnostics = null;
                    row.status = fmt(gap, 5) + " eV";
                    row.result = {
                        name: row.name,
                        smiles: row.smiles,
                        qm_source: "PySCF · " + run.method + "/" + run.basis + " · " + payload.geometry,
                        qm_homo: h.energy * EV,
                        qm_lumo: l.energy * EV,
                        qm_gap: gap,
                    };
                    run.results = run.rows.filter((r) => r.result).map((r) => r.result);
                    return;
                }
                if (["error", "cancelled"].includes(snapshot?.status)) {
                    if (Array.isArray(snapshot.logs)) {
                        onProgress?.(extractPollProgress(snapshot));
                    }
                    throw createBatchJobError(snapshot);
                }
                if (snapshot) {
                    onProgress?.(extractPollProgress(snapshot));
                }
                await new Promise((resolve) => setTimeout(resolve, 550));
            }
        } finally {
            run.job = null;
        }
    }

    async function executeRun(run, targets, { isRetry = false } = {}) {
        if (busy()) return;
        if (!targets.length) return;
        run.stop = false;
        run.job = null;
        state = run;
        lastRun = run;
        statusDismissed = false;
        userSwitchedDuringRun = false;
        const initialActiveId = active?.()?.id ?? null;
        let firstCompletedDatasetId = null;
        if (!isRetry) onBatchResults?.([]);
        setJob("batch");
        const jobEl = $("job");
        const jobText = $("job-text") || jobEl?.querySelector("span");
        const progressEl = jobEl?.querySelector("progress");
        if (progressEl) progressEl.value = 0;

        let doneCount = 0;
        const batchStartMs = Date.now();
        let activeRow = null;
        let activeRowIndex = -1;
        let activeTargetIndex = 0;
        let activePhase = "conformers";
        let activeCurrent = null;
        let activeTotal = null;
        let molStartMs = batchStartMs;
        let maxSubFraction = 0;
        let lastPhaseAnnouncement = "";

        const renderLiveStatus = ({ announce = false } = {}) => {
            if (!activeRow) return;
            const now = Date.now();
            const molElapsed = formatElapsed(now - molStartMs);
            const batchElapsed = formatElapsed(now - batchStartMs);
            const phaseText = formatBatchPhaseText(activePhase, activeCurrent, activeTotal);
            const announceBaseText =
                "PySCF · " +
                activeTargetIndex +
                " / " +
                targets.length +
                " · " +
                activeRow.name +
                " · " +
                batchPhaseLabel(activePhase);
            const baseText =
                "PySCF · " +
                activeTargetIndex +
                " / " +
                targets.length +
                " · " +
                activeRow.name +
                " · " +
                phaseText;
            const elapsedSuffix =
                targets.length > 1 && doneCount > 0
                    ? ` · ${molElapsed} (${t("总计", "total")} ${batchElapsed})`
                    : ` · ${molElapsed}`;
            if (jobText) jobText.textContent = baseText + elapsedSuffix;
            activeRow.status = `${phaseText} · ${molElapsed}`;
            if (statusView?.run === run && activeRowIndex >= 0 && statusView.statusCells[activeRowIndex]) {
                statusView.statusCells[activeRowIndex].textContent = activeRow.status;
            }
            if (announce && announceBaseText !== lastPhaseAnnouncement) {
                lastPhaseAnnouncement = announceBaseText;
                announceStatus(announceBaseText);
            }
        };

        const elapsedTimer = setInterval(() => {
            renderLiveStatus({ announce: false });
        }, 1000);

        try {
            for (const row of targets) {
                if (run.stop) {
                    row.status = t("已停止", "Stopped");
                    continue;
                }
                activeRow = row;
                activeRowIndex = run.rows.indexOf(row);
                activeTargetIndex = doneCount + 1;
                activePhase = getCachedRowGeometry(row) ? "queued" : "conformers";
                activeCurrent = null;
                activeTotal = null;
                molStartMs = Date.now();
                maxSubFraction = 0;
                row.diagnostics = null;
                row.status = `${batchPhaseLabel(activePhase)} · 0:00`;
                resetJobLogs?.();
                describe(run, true);
                renderLiveStatus({ announce: true });
                try {
                    await single(run, row, ({ stage, percent, current = null, total = null, logs = null }) => {
                        const prevPhase = activePhase;
                        activePhase = stage || "running";
                        if (String(activePhase).toLowerCase() === "scf") {
                            if (Number.isInteger(current)) activeCurrent = current;
                            if (Number.isInteger(total)) activeTotal = total;
                        } else {
                            activeCurrent = null;
                            activeTotal = null;
                        }
                        if (Array.isArray(logs)) onJobLogs?.(logs);
                        const nextSub = moleculeSubFraction(activePhase, percent);
                        if (nextSub > maxSubFraction) maxSubFraction = nextSub;
                        if (progressEl) {
                            progressEl.value = computeBatchProgress(doneCount, targets.length, maxSubFraction);
                        }
                        renderLiveStatus({ announce: activePhase !== prevPhase });
                    });
                    if (row.datasetId && !firstCompletedDatasetId) {
                        firstCompletedDatasetId = row.datasetId;
                    }
                } catch (e) {
                    row.diagnostics = normalizeRowDiagnostics(e?.diagnostics);
                    row.status = formatBatchFailureStatus(e?.message, row.diagnostics);
                }
                if (run.stop && !row.datasetId) row.status = t("已停止", "Stopped");
                activeRow = null;
                activeRowIndex = -1;
                doneCount++;
                if (progressEl) progressEl.value = computeBatchProgress(doneCount, targets.length, 0);
                describe(run, true);
            }
        } finally {
            clearInterval(elapsedTimer);
            activeRow = null;
            state = null;
            setJob(null);
            onBatchResults?.(run.results.map((r) => ({ ...r })));
            const currentActiveId = active?.()?.id ?? null;
            if (
                activate &&
                shouldAutoFocusBatchResult({
                    firstCompletedId: firstCompletedDatasetId,
                    userSwitched: userSwitchedDuringRun,
                    initialActiveId,
                    currentActiveId,
                })
            ) {
                const firstEntry = entries().find((x) => x.id === firstCompletedDatasetId);
                if (firstEntry) activate(firstEntry, null, true, { silent: true });
            }
            describe(run, false);
            onBatchStateChange?.();
        }
    }

    async function start(rows, method, basis, esp = false, convergence = "standard") {
        if (busy()) return;
        const filteredRows = rows.filter((r) => r.included !== false);
        const runnable = filteredRows.filter((r) => !r.skipped);
        if (!runnable.length) return;
        $("dialog").close();
        const batchId = `wl-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
        const batchLabel = `${method}/${basis} · ${runnable.length}`.slice(0, 160);
        const run = {
            rows: filteredRows,
            method,
            basis,
            esp: Boolean(esp),
            convergence: normalizeConvergence(convergence),
            batchId,
            batchLabel,
            results: [],
            stop: false,
            job: null,
        };
        await executeRun(run, runnable, { isRetry: false });
    }

    async function retry(run, targets, overrides = null) {
        if (busy()) return;
        if (overrides) {
            if (ALLOWED_METHODS.includes(overrides.method)) run.method = overrides.method;
            if (ALLOWED_BASES.includes(overrides.basis)) run.basis = overrides.basis;
            if (ALLOWED_CONVERGENCE.includes(overrides.convergence)) run.convergence = overrides.convergence;
            if (typeof overrides.esp === "boolean") run.esp = overrides.esp;
        }
        const retryTargets = getRetryableRows(targets);
        if (!retryTargets.length) return;
        const cap = checkRetryCapacity(entries().length, retryTargets.length);
        if (!cap.ok) {
            showRetryCapacityWarning(run, retryTargets, cap);
            return;
        }
        clearRetryHint($("cancel-job"));
        await executeRun(run, retryTargets, { isRetry: true });
    }
    function queueSingle(source) {
        const queued = queuePendingHandoff(pendingHandoff, { kind: "single", payload: source });
        pendingHandoff = queued.pending;
        renderPendingBanner({ replaced: queued.replaced, announce: true });
        if (queued.replaced) {
            notice(
                t(
                    `已替换此前暂存的请求，当前暂存 ${pendingHandoff.name}。`,
                    `Replaced the previous queued handoff with ${pendingHandoff.name}.`,
                ),
            );
        }
        return { status: "queued", replaced: queued.replaced };
    }
    async function review(batch, options = null) {
        check(
            Array.isArray(batch) && batch.length > 0 && batch.length <= BATCH_WORKSPACE_LIMIT,
            `Select 1–${BATCH_WORKSPACE_LIMIT} rows`,
        );
        const reviewOpts = extractBatchReviewOptions(options);
        if (busy()) {
            const queued = queuePendingHandoff(pendingHandoff, {
                kind: "batch",
                rows: batch,
                options: reviewOpts,
            });
            pendingHandoff = queued.pending;
            renderPendingBanner({ replaced: queued.replaced, announce: true });
            if (queued.replaced) {
                notice(
                    t(
                        `已替换此前暂存的批量请求，当前暂存 ${pendingHandoff.rows.length} 个分子。`,
                        `Replaced the previous queued batch with ${pendingHandoff.rows.length} molecule(s).`,
                    ),
                );
            }
            return { status: "queued", replaced: queued.replaced };
        }
        const rows = batch
            .filter((r, i) => batch.findIndex((a) => a.smiles === r.smiles) === i)
            .map((r) => ({ ...r }));
        const included = rows.map(() => true);
        const body = modal(t("批量单点计算", "Batch single points"));
        const prefs = loadCalcPrefs({ local: true });
        const initialMethod = reviewOpts?.method || prefs.method;
        const initialBasis = reviewOpts?.basis || prefs.basis;
        const initialEsp = typeof reviewOpts?.esp === "boolean" ? reviewOpts.esp : prefs.esp;
        const method = node("select"),
            basis = node("select"),
            convergence = node("select");
        convergence.id = "batch-convergence";
        convergence.setAttribute("aria-label", t("SCF 收敛预设", "SCF convergence"));
        choose(
            method,
            ALLOWED_METHODS.map((s) => [s, s]),
            initialMethod,
        );
        choose(
            basis,
            ALLOWED_BASES.map((s) => [s, s]),
            initialBasis,
        );
        choose(convergence, convergenceOptions(), "standard");
        const esp = node("input");
        esp.type = "checkbox";
        esp.id = "batch-esp";
        esp.checked = initialEsp;
        const espChoice = add(
            node("label"),
            esp,
            document.createTextNode(
                t("计算静电势 · 40³ 网格，需额外时间", "Compute electrostatic potential · 40³ grid, extra time"),
            ),
        );
        const rowNonNeutralCount = rows.filter(
            (r) =>
                (r?.charge != null && Number.isFinite(Number(r.charge)) && Math.trunc(Number(r.charge)) !== 0) ||
                (r?.multiplicity != null &&
                    Number.isFinite(Number(r.multiplicity)) &&
                    Math.trunc(Number(r.multiplicity)) !== 1),
        ).length;
        const truncatedCount = reviewOpts?.batchMeta?.truncatedCount || 0;
        const totalUnique = reviewOpts?.batchMeta?.totalUnique || rows.length + truncatedCount;
        const hasMixedSettings = Boolean(reviewOpts?.batchMeta?.mixedSettings);
        const nonNeutralCount = Math.max(rowNonNeutralCount, reviewOpts?.batchMeta?.nonNeutralCount || 0);
        const replayNotices = [];
        if (truncatedCount > 0) {
            replayNotices.push(
                t(
                    `该历史批次共包含 ${totalUnique} 个唯一分子，受工作区 ${BATCH_WORKSPACE_LIMIT} 体系上限限制，已载入前 ${rows.length} 个并省略 ${truncatedCount} 个。`,
                    `This historical batch has ${totalUnique} unique molecules; loaded ${rows.length} and omitted ${truncatedCount} due to the ${BATCH_WORKSPACE_LIMIT}-system workspace limit.`,
                ),
            );
        }
        if (hasMixedSettings) {
            replayNotices.push(
                t(
                    "该历史批次包含不同的方法、基组或静电势设置；已按主要历史参数预填控件，可在开始前调整。",
                    "This historical batch used mixed method, basis, or ESP settings; controls are pre-filled with the primary historical settings and can be adjusted before starting.",
                ),
            );
        }
        if (nonNeutralCount > 0) {
            replayNotices.push(
                t(
                    `该历史批次包含 ${nonNeutralCount} 个非中性或开壳层记录；批量模式仅运行中性闭壳层，可点击对应行的「在计算器打开」以保留原始电荷与多重度。`,
                    `This historical batch includes ${nonNeutralCount} non-neutral or open-shell record(s); batch mode runs neutral closed-shell systems only — use Open in Calculate on flagged rows to preserve their saved charge and multiplicity.`,
                ),
            );
        }
        const replayNoticeBox = replayNotices.length ? node("div", null, "advisor warn") : null;
        if (replayNoticeBox) {
            replayNoticeBox.id = "batch-replay-notice";
            replayNoticeBox.setAttribute("role", "status");
            replayNotices.forEach((msg) => replayNoticeBox.append(node("p", msg)));
        }
        const heading = node(
            "strong",
            batch.length + t(" 条输入，去重后 ", " selected, ") + rows.length + t(" 个体系", " unique systems"),
        );
        const triageBar = node("div", null, "actions batch-triage-actions");
        const selectAllBtn = button(t("全选可用项", "Select all"), () => {
            for (let i = 0; i < included.length; i++) included[i] = true;
            renderReview();
            focusControl(launch) || focusControl(basis);
        });
        selectAllBtn.id = "batch-select-all";
        selectAllBtn.disabled = true;
        const trimFitBtn = button(t("裁剪至容量上限", "Trim to fit"), () => {
            const evaluated = evaluateRows();
            const nextIncluded = trimSelectionToFit(evaluated, entries().length, BATCH_WORKSPACE_LIMIT);
            for (let i = 0; i < nextIncluded.length; i++) included[i] = nextIncluded[i];
            renderReview();
            focusControl(launch) || focusControl(selectAllBtn) || focusControl(basis);
        });
        trimFitBtn.id = "batch-trim-fit";
        trimFitBtn.disabled = true;
        triageBar.append(selectAllBtn, trimFitBtn);
        const tableWrap = scrollBox(null, t("批量预检状态表", "Batch preflight status table"));
        const hint = node("div", null, "advisor");
        hint.id = "batch-hint";
        hint.hidden = true;
        let lastHintAnnouncement = "";
        const launch = button(t("按顺序计算", "Start batch"), () => {
            const prepared = [];
            rows.forEach((r, i) => {
                const info = preflightRows?.[i];
                if (!info) {
                    if (included[i]) prepared.push({ ...r, skipped: false, included: true });
                    return;
                }
                const ev = evaluatePreflightRow(info, basis.value);
                if (ev.eligible) {
                    if (included[i]) {
                        prepared.push({
                            ...r,
                            skipped: false,
                            included: true,
                            charge: clampHandoffCharge(info.charge),
                            radicalElectrons: Math.max(0, Math.min(6, Math.trunc(Number(info.radical_electrons) || 0))),
                        });
                    }
                    return;
                }
                const reason = ev.reasons.map((code) => preflightReasonText(info, code, ev.ao)).join("; ");
                prepared.push({
                    ...r,
                    skipped: true,
                    included: true,
                    charge: clampHandoffCharge(info.charge),
                    radicalElectrons: Math.max(0, Math.min(6, Math.trunc(Number(info.radical_electrons) || 0))),
                    status: t("预检跳过 · ", "Skipped · ") + reason,
                });
            });
            start(prepared, method.value, basis.value, esp.checked, convergence.value);
        }, "primary");
        launch.id = "start-batch";
        launch.disabled = true;

        const cachedStatus = peekQuantumStatus();
        let pyscfState = cachedStatus ? (cachedStatus.configured ? "ready" : "unavailable") : "checking";
        let preflightState = "checking";
        let preflightRows = null;
        let preflightError = "";

        function evaluateRows() {
            return rows.map((r, i) => {
                const info = preflightRows?.[i];
                if (!info) {
                    return {
                        row: r,
                        index: i,
                        included: included[i],
                        status: t("预检中…", "Checking…"),
                        cls: "pf-pending",
                        eligible: null,
                    };
                }
                const ev = evaluatePreflightRow(info, basis.value);
                if (ev.eligible) {
                    const detail =
                        info.atoms && ev.ao != null
                            ? info.atoms + " / " + ev.ao + " AO"
                            : "";
                    if (!included[i]) {
                        return {
                            row: r,
                            index: i,
                            included: false,
                            status: detail ? t("已取消选择 · ", "Excluded · ") + detail : t("已取消选择", "Excluded"),
                            cls: "pf-pending",
                            eligible: true,
                        };
                    }
                    return {
                        row: r,
                        index: i,
                        included: true,
                        status: detail ? t("就绪 · ", "Ready · ") + detail : t("就绪", "Ready"),
                        cls: "pf-ready",
                        eligible: true,
                    };
                }
                const reason = ev.reasons.map((code) => preflightReasonText(info, code, ev.ao)).join("; ");
                return {
                    row: r,
                    index: i,
                    info,
                    included: false,
                    status: t("跳过 · ", "Skip · ") + reason,
                    cls: "pf-skip",
                    eligible: false,
                };
            });
        }

        function renderReview() {
            const evaluated = evaluateRows();

            preserveFocus(
                tableWrap,
                () => {
                    tableWrap.replaceChildren(
                        table(
                            [t("选择", "Include"), t("分子", "Molecule"), "SMILES", t("预检状态", "Preflight"), t("操作", "Action")],
                            evaluated.map(({ row, index, info, included: isIncluded, status, cls, eligible }) => {
                                const cb = node("input", null, "pf-check");
                                cb.type = "checkbox";
                                cb.dataset.focusKey = "pf-row-" + index;
                                cb.checked = eligible === false ? false : Boolean(isIncluded);
                                cb.disabled = eligible !== true;
                                cb.setAttribute(
                                    "aria-label",
                                    eligible === false
                                        ? t("已跳过 ", "Skipped ") + row.name
                                        : t("包含 ", "Include ") + row.name,
                                );
                                cb.onchange = () => {
                                    included[index] = cb.checked;
                                    renderReview();
                                };
                                let actionCell = "";
                                const hasHistoricalNonNeutral =
                                    (row?.charge != null &&
                                        Number.isFinite(Number(row.charge)) &&
                                        Math.trunc(Number(row.charge)) !== 0) ||
                                    (row?.multiplicity != null &&
                                        Number.isFinite(Number(row.multiplicity)) &&
                                        Math.trunc(Number(row.multiplicity)) !== 1);
                                if ((eligible === false || hasHistoricalNonNeutral) && openCalc) {
                                    actionCell = createOpenInCalcButton(
                                        row,
                                        () => {
                                            const rowCharge =
                                                row?.charge != null && Number.isFinite(Number(row.charge))
                                                    ? row.charge
                                                    : info?.charge;
                                            const rowMult =
                                                row?.multiplicity != null && Number.isFinite(Number(row.multiplicity))
                                                    ? row.multiplicity
                                                    : undefined;
                                            return {
                                                method: method.value,
                                                basis: basis.value,
                                                esp: Boolean(esp.checked),
                                                convergence: convergence.value,
                                                charge: rowCharge,
                                                multiplicity: rowMult,
                                                radicalElectrons: info?.radical_electrons,
                                            };
                                        },
                                        openCalc,
                                        "pf-open-calc",
                                        "pf-calc-" + index,
                                    );
                                }
                                return [cb, row.name, row.smiles, node("span", status, cls), actionCell];
                            }),
                            { caption: t("批量预检状态", "Batch preflight status") },
                        ),
                    );
                },
                () => launch,
            );

            const { eligibleCount, readyCount, excludedCount, skipCount } = summarizePreflightSelection(evaluated);
            if (preflightState === "done") {
                heading.textContent =
                    batch.length +
                    t(" 条输入，去重后 ", " selected, ") +
                    rows.length +
                    t(" 个体系 · ", " unique · ") +
                    readyCount +
                    t(" 项就绪", " ready") +
                    (excludedCount ? t(`，${excludedCount} 项未选`, `, ${excludedCount} excluded`) : "") +
                    (skipCount ? t(`，${skipCount} 项跳过`, `, ${skipCount} skipped`) : "");
            }

            const showHint = (cls, msg, { alert = false, announce = true } = {}) => {
                hint.className = cls;
                hint.hidden = false;
                hint.append(node("p", msg));
                if (announce && msg !== lastHintAnnouncement) {
                    lastHintAnnouncement = msg;
                    if (alert) announceAlert(msg);
                    else announceStatus(msg);
                }
            };

            if (hint.contains(document.activeElement)) {
                focusControl(launch) || focusControl(basis);
            }
            hint.replaceChildren();
            hint.className = "advisor";
            hideWithFallback(hint, true, [launch, basis]);
            const needed = preflightState === "done" ? readyCount : rows.filter((_, i) => included[i]).length;
            const loaded = entries().length;
            const availableSlots = Math.max(0, BATCH_WORKSPACE_LIMIT - loaded);
            const overCapacity = loaded + needed > BATCH_WORKSPACE_LIMIT;

            disableWithFallback(
                selectAllBtn,
                preflightState !== "done" || eligibleCount === 0 || readyCount === eligibleCount,
                [launch, basis],
            );
            disableWithFallback(
                trimFitBtn,
                preflightState !== "done" || !overCapacity || availableSlots <= 0,
                [launch, selectAllBtn, basis],
            );

            if (pyscfState === "checking" || preflightState === "checking") {
                showHint(
                    "advisor",
                    pyscfState === "checking"
                        ? t("正在检测本机 PySCF 与分子预检…", "Checking local PySCF and running preflight…")
                        : t("正在进行分子预检…", "Running RDKit preflight…"),
                );
                launch.disabled = true;
                return;
            }
            if (preflightState === "error") {
                showHint("advisor error", preflightError || t("预检失败。", "Preflight failed."), { alert: true });
                launch.disabled = true;
                return;
            }
            if (pyscfState !== "ready") {
                showHint("advisor error", t("批量模式需要安装本机 PySCF。", "Install Desktop PySCF to enable batch runs."));
                launch.disabled = true;
                return;
            }
            const basisSuggestion =
                preflightState === "done" ? suggestBatchBasis(preflightRows, basis.value) : null;
            if (eligibleCount === 0) {
                if (basisSuggestion) {
                    showHint(
                        "advisor error",
                        t(
                            `当前基组 ${basis.value} 下没有符合 400 AO 上限的体系；改用 ${basisSuggestion.basis} 可解锁 ${basisSuggestion.unlocked} 项（${basisSuggestion.nextReady}/${basisSuggestion.total} 项就绪）。`,
                            `No systems fit within 400 AOs under ${basis.value}. Switching to ${basisSuggestion.basis} unlocks ${basisSuggestion.unlocked} row(s) (${basisSuggestion.nextReady}/${basisSuggestion.total} ready).`,
                        ),
                    );
                    const useBtn = button(t(`改用 ${basisSuggestion.basis}`, `Use ${basisSuggestion.basis}`), () => {
                        focusControl(basis);
                        basis.value = basisSuggestion.basis;
                        saveCalcPrefs({ basis: basis.value });
                        renderReview();
                    });
                    useBtn.id = "batch-use-basis";
                    hint.append(add(node("div", null, "actions"), useBtn));
                } else {
                    showHint(
                        "advisor error",
                        t("没有符合批量条件的体系，请检查预检原因。", "No eligible systems to run. Review the preflight reasons above."),
                    );
                }
                launch.textContent = t("按顺序计算", "Start batch");
                launch.disabled = true;
                return;
            }
            if (readyCount === 0) {
                showHint(
                    "advisor warn",
                    t(
                        "未勾选任何可运行体系。请勾选至少 1 项或点击「全选可用项」。",
                        "No eligible rows selected. Check at least one row or click Select all.",
                    ),
                );
                launch.textContent = t("按顺序计算", "Start batch");
                launch.disabled = true;
                return;
            }
            if (overCapacity) {
                showHint(
                    "advisor warn",
                    t(
                        `对照表最多 ${BATCH_WORKSPACE_LIMIT} 个体系（当前已载入 ${loaded} 个，本批已勾选 ${readyCount} 个）。请取消勾选部分行、点击「裁剪至容量上限」或清除非当前数据。`,
                        `Workspace holds ${BATCH_WORKSPACE_LIMIT} datasets (${loaded} loaded, ${readyCount} selected in batch). Uncheck rows, click Trim to fit, or clear inactive datasets to continue.`,
                    ),
                );
                if (clearInactive && loaded > 1) {
                    const inactiveCount = loaded - 1;
                    const clearBtn = button(
                        t(`清除非当前数据（${inactiveCount}）`, `Clear inactive datasets (${inactiveCount})`),
                        async () => {
                            const hadFocus = document.activeElement === clearBtn;
                            disableWithFallback(clearBtn, true, [basis, method]);
                            try {
                                await clearInactive();
                            } finally {
                                if (launch.isConnected) {
                                    renderReview();
                                    if (hadFocus) focusControl(launch) || focusControl(basis);
                                }
                            }
                        },
                    );
                    clearBtn.id = "clear-inactive-batch";
                    hint.append(add(node("div", null, "actions"), clearBtn));
                }
                launch.disabled = true;
                return;
            }
            let basisWarning = "";
            if (basisSuggestion) {
                basisWarning = t(
                    `当前基组 ${basis.value} 有 ${basisSuggestion.aoBlocked} 项超过 400 AO；改用 ${basisSuggestion.basis} 可多运行 ${basisSuggestion.unlocked} 项（共 ${basisSuggestion.nextReady}/${basisSuggestion.total} 项就绪）。`,
                    `${basisSuggestion.aoBlocked} row(s) exceed 400 AOs in ${basis.value}. Switching to ${basisSuggestion.basis} unlocks ${basisSuggestion.unlocked} more (${basisSuggestion.nextReady}/${basisSuggestion.total} ready).`,
                );
                showHint("advisor warn", basisWarning, { announce: false });
                const useBtn = button(t(`改用 ${basisSuggestion.basis}`, `Use ${basisSuggestion.basis}`), () => {
                    focusControl(basis);
                    basis.value = basisSuggestion.basis;
                    saveCalcPrefs({ basis: basis.value });
                    renderReview();
                });
                useBtn.id = "batch-use-basis";
                hint.append(add(node("div", null, "actions"), useBtn));
            }
            launch.textContent =
                readyCount < rows.length
                    ? t(`开始计算（${readyCount}/${rows.length}）`, `Start batch (${readyCount}/${rows.length})`)
                    : t("按顺序计算", "Start batch");
            launch.disabled = false;
            const summaryAnnouncement = basisWarning
                ? `${heading.textContent}${t("。", ". ")}${basisWarning}`
                : heading.textContent;
            if (summaryAnnouncement !== lastHintAnnouncement) {
                lastHintAnnouncement = summaryAnnouncement;
                announceStatus(summaryAnnouncement);
            }
        }

        method.onchange = () => saveCalcPrefs({ method: method.value });
        basis.onchange = () => {
            saveCalcPrefs({ basis: basis.value });
            renderReview();
        };
        esp.onchange = () => saveCalcPrefs({ esp: esp.checked });
        body.append(
            heading,
            node(
                "p",
                t(
                    "仅处理中性闭壳层。每个结构生成最多 8 个构象，用已收敛构象中力场能最低的一个。预检会提前标出手性未指明、开壳层或超限结构。",
                    "Neutral closed shells only. Up to eight conformers each, using the lowest converged force-field energy. Preflight flags unspecified stereo, radicals, and oversized structures upfront.",
                ),
            ),
            ...(replayNoticeBox ? [replayNoticeBox] : []),
            triageBar,
            tableWrap,
            add(
                node("div", null, "inline"),
                add(node("label", t("方法", "Method")), method),
                add(node("label", t("基组", "Basis")), basis),
                add(node("label", t("SCF 收敛预设", "SCF convergence")), convergence),
            ),
            espChoice,
            node(
                "p",
                t(
                    "每项保存到本机历史。停止会保留已完成项，关闭标签页会停止提交后续任务。",
                    "Each calculation enters History. Stop retains completed items. Closing the tab stops submitting subsequent jobs.",
                ),
            ),
            hint,
            launch,
        );
        renderReview();

        const statusPromise =
            pyscfState === "checking"
                ? fetchQuantumStatus(api)
                      .then((s) => {
                          pyscfState = s.configured ? "ready" : "unavailable";
                      })
                      .catch((e) => {
                          pyscfState = "unavailable";
                          preflightError = e.message;
                      })
                : Promise.resolve();

        const preflightPromise = api("studio/preflight", {
            molecules: rows.map(({ name, smiles }) => ({ name, smiles })),
            basis: basis.value,
        })
            .then((res) => {
                preflightRows = Array.isArray(res?.rows) ? res.rows : [];
                preflightState = "done";
            })
            .catch((e) => {
                preflightState = "error";
                preflightError = e.message;
            });

        await Promise.all([statusPromise, preflightPromise]);
        if (launch.isConnected) renderReview();
        return { status: "opened", replaced: false };
    }
    function exportState() {
        return lastRun ? normalizeBatchTriage(lastRun) : null;
    }

    function hydrateState(raw, { datasetByJobId = null } = {}) {
        const normalized = normalizeBatchTriage(raw);
        if (!normalized) return null;
        const currentEntries = entries();
        const rows = normalized.rows.map((r) => {
            if (r.skipped) {
                return {
                    name: r.name,
                    smiles: r.smiles,
                    status: r.status,
                    skipped: true,
                    included: true,
                    datasetId: null,
                    jobId: null,
                    charge: r.charge,
                    radicalElectrons: r.radicalElectrons,
                    result: null,
                };
            }
            const linked = r.jobId
                ? (datasetByJobId?.get(r.jobId) || currentEntries.find((e) => e.jobId === r.jobId) || null)
                : null;
            if (linked) {
                return {
                    name: r.name,
                    smiles: r.smiles,
                    status: r.status,
                    skipped: false,
                    included: true,
                    datasetId: linked.id,
                    jobId: r.jobId,
                    charge: r.charge,
                    radicalElectrons: r.radicalElectrons,
                    result: r.result ? { ...r.result } : null,
                };
            }
            const hadCompletedJob = Boolean(r.jobId || r.result);
            return {
                name: r.name,
                smiles: r.smiles,
                status: hadCompletedJob ? t("历史任务不可用，可重试", "Job unavailable — retry") : r.status,
                skipped: false,
                included: true,
                datasetId: null,
                jobId: null,
                charge: r.charge,
                radicalElectrons: r.radicalElectrons,
                result: null,
            };
        });
        const run = {
            rows,
            method: normalized.method,
            basis: normalized.basis,
            esp: normalized.esp,
            convergence: normalized.convergence,
            results: rows.filter((r) => r.result).map((r) => r.result),
            stop: false,
            job: null,
        };
        statusDismissed = false;
        statusView = null;
        describe(run, false);
        return run;
    }

    return { review, queueSingle, cancel, onIdle, markUserDatasetSwitch, refreshLanguage, exportState, hydrateState };
}
