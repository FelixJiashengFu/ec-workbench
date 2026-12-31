import {
    $,
    node,
    add,
    field,
    button,
    t,
    api,
    choose,
    modal,
    notice,
    local,
    emit,
    download,
    disableWithFallback,
    hideWithFallback,
    focusControl,
    announceStatus,
    announceAlert,
    setBusy,
    isBusy,
    loadCalcPrefs,
    readSavedCalcPrefs,
    saveCalcPrefs,
} from "./ui.mjs";
import { check, BOHR, symbols, xyz } from "./model.mjs";
import { readXYZ } from "./formats.mjs";
import { title } from "./inspect.mjs";
import { batches, batchPhaseLabel, formatElapsed } from "./batch.mjs";
import { evaluateCapability, peekQuantumStatus, fetchQuantumStatus } from "./capability.mjs";

const ALLOWED_METHODS = new Set(["HF", "PBE0", "B3LYP"]);
const ALLOWED_BASES = new Set(["sto-3g", "6-31g*", "def2-svp"]);
const ALLOWED_CONVERGENCE = new Set(["standard", "damped", "second_order"]);
const MAX_CLIENT_LOG_LINES = 160;

function convergenceOptions() {
    return [
        ["standard", t("标准 DIIS", "Standard DIIS")],
        ["damped", t("阻尼 + 能级移动", "Damped + level shift")],
        ["second_order", t("二阶牛顿 (SOSCF)", "Second-order (SOSCF)")],
    ];
}

function formatFailureNotice(errorText, diagnostics) {
    if (diagnostics && diagnostics.reason === "scf_not_converged") {
        const cycles = Number.isInteger(diagnostics.cycles) ? diagnostics.cycles : null;
        const maxCycle = Number.isInteger(diagnostics.max_cycle) ? diagnostics.max_cycle : null;
        const energy = Number.isFinite(diagnostics.energy) ? diagnostics.energy : null;
        const deltaE = Number.isFinite(diagnostics.delta_e) ? diagnostics.delta_e : null;
        const metrics = [];
        if (energy != null) metrics.push(`E = ${energy.toFixed(8)} Eh`);
        if (deltaE != null) metrics.push(`ΔE = ${deltaE >= 0 ? "+" : ""}${deltaE.toExponential(2)} Eh`);
        const cyclePart =
            cycles != null
                ? maxCycle
                    ? `${cycles}/${maxCycle}`
                    : String(cycles)
                : "—";
        const detail = metrics.length ? ` (${metrics.join(", ")})` : "";
        return t(
            `SCF 未在 ${cyclePart} 步内收敛${detail}。可直接改用稳定收敛预设重试，或重新打开对话框调整参数。`,
            `SCF did not converge in ${cyclePart} cycles${detail}. Retry with a stabilized SCF preset or reopen the dialog with your input.`,
        );
    }
    return errorText || t("计算失败。", "Calculation failed.");
}

export function formatJobStatusText(id, phaseKey, progressData = null, lang) {
    const useEn =
        lang != null
            ? lang === "en"
            : typeof document !== "undefined" && document.documentElement?.lang === "en";
    const pick = (zh, eng) => (useEn ? eng : zh);
    const phaseLabel = batchPhaseLabel(phaseKey, lang);
    const announcementText = "PySCF · " + id + "   /   " + phaseLabel;
    let visualStage = phaseLabel;
    if (String(phaseKey || "").toLowerCase() === "scf" && progressData?.current > 0) {
        const totalPart = progressData.total > 0 ? `/${progressData.total}` : "";
        visualStage += pick(
            ` · 第 ${progressData.current}${totalPart} 步`,
            ` · cycle ${progressData.current}${totalPart}`,
        );
    }
    const visualText = "PySCF · " + id + "   /   " + visualStage;
    return { visualText, announcementText };
}

export function formatReplayXyz(atoms, name = "Molecule") {
    if (!Array.isArray(atoms) || !atoms.length) return "";
    const lines = atoms.map((row) => {
        check(Array.isArray(row) && row.length >= 4, "Invalid replay atom entry");
        const [sym, x, y, z] = row;
        const coords = [Number(x), Number(y), Number(z)];
        check(
            typeof sym === "string" && sym.trim() && coords.every((c) => Number.isFinite(c)),
            "Invalid replay atom coordinates",
        );
        return [sym.trim(), ...coords.map((c) => String(c))].join("   ");
    });
    return [atoms.length, String(name || "Molecule").replace(/[\r\n]/g, " "), ...lines, ""].join("\n");
}

function control(tag, options, initial) {
    const el = node(tag);
    if (options) choose(el, options, initial);
    else el.value = initial;
    return el;
}
function fromMolblock(block, name) {
    const rows = block.split(/\r?\n/),
        count = Number(rows[3]?.slice(0, 3));
    check(
        Number.isInteger(count) && count > 0 && count <= 120 && rows[3].includes("V2000"),
        "Expected a V2000 conformer",
    );
    const lines = rows
        .slice(4, 4 + count)
        .map((s) => [s.slice(31, 34).trim(), s.slice(0, 10), s.slice(10, 20), s.slice(20, 30)].join(" "));
    return [count, name, ...lines].join("\n") + "\n";
}

export function deck(atoms, charge, multiplicity, method, basis, program) {
    const basisName = { "sto-3g": "STO-3G", "6-31g*": "6-31G*", "def2-svp": "def2-SVP" }[basis];
    const coords = xyz(atoms).split("\n").slice(2).join("\n");
    if (program === "ORCA")
        return (
            "! " +
            method +
            " " +
            basisName +
            " TightSCF SP\n\n* xyz " +
            charge +
            " " +
            multiplicity +
            "\n" +
            coords +
            "*\n"
        );
    const gaussianMethod = method === "PBE0" ? "PBE1PBE" : method;
    return (
        "#p " +
        gaussianMethod +
        "/" +
        basisName.replace("def2-SVP", "Def2SVP") +
        " SP SCF=Tight\n\nZAO WaveLens\n\n" +
        charge +
        " " +
        multiplicity +
        "\n" +
        coords +
        "\n"
    );
}

export function calculation({ active, load, entries, onResult, onBatchResults, onBatchStateChange, clearInactive, activate }) {
    let jobID = null,
        timer = null,
        elapsedTimer = null,
        jobStartedAt = null,
        failures = 0,
        solver = null,
        lastJobAnnouncement = "",
        logsOpen = false,
        lastPhaseKey = "",
        lastProgress = null,
        lastLogLines = [];
    const seen = new Map();
    const submittedRequests = new Map();
    const stateText = $("job-text") || $("job").querySelector("span"),
        elapsedEl = $("job-elapsed"),
        toggleLogsBtn = $("toggle-job-logs"),
        logsEl = $("job-logs"),
        progress = $("job").querySelector("progress");
    const stopElapsedTimer = () => {
        if (elapsedTimer != null) {
            clearInterval(elapsedTimer);
            elapsedTimer = null;
        }
    };
    const updateElapsed = () => {
        if (!elapsedEl || jobStartedAt == null) return;
        elapsedEl.textContent = formatElapsed(Math.max(0, Date.now() - jobStartedAt));
    };
    const renderJobLogs = (logs) => {
        if (!logsEl) return;
        const raw = Array.isArray(logs) ? logs.map((line) => String(line)) : [];
        const lines =
            raw.length > MAX_CLIENT_LOG_LINES
                ? [
                      t(
                          `… 已省略前 ${raw.length - (MAX_CLIENT_LOG_LINES - 1)} 行日志 …`,
                          `… omitted ${raw.length - (MAX_CLIENT_LOG_LINES - 1)} earlier log lines …`,
                      ),
                      ...raw.slice(-(MAX_CLIENT_LOG_LINES - 1)),
                  ]
                : raw;
        lastLogLines = lines;
        const text = lines.length ? lines.join("\n") : t("暂无实时日志…", "Waiting for live logs…");
        if (logsEl.textContent !== text) {
            const atBottom = logsEl.scrollTop + logsEl.clientHeight >= logsEl.scrollHeight - 4;
            logsEl.textContent = text;
            if (atBottom) logsEl.scrollTop = logsEl.scrollHeight;
        }
    };
    const setJobLogsOpen = (open, { focus = false } = {}) => {
        logsOpen = Boolean(open);
        if (toggleLogsBtn) toggleLogsBtn.setAttribute("aria-expanded", String(logsOpen));
        if (logsEl) {
            hideWithFallback(logsEl, !logsOpen, [toggleLogsBtn, $("cancel-job"), $("compute")]);
            if (logsOpen && focus) focusControl(logsEl);
        }
    };
    const renderJobStatusText = (id, phaseKey, progressData = null) => {
        const formatted = formatJobStatusText(id, phaseKey, progressData);
        stateText.textContent = formatted.visualText;
        return formatted;
    };
    if (toggleLogsBtn) {
        toggleLogsBtn.onclick = () => {
            if (!jobID || jobID === "browser") return;
            setJobLogsOpen(!logsOpen);
            if (logsOpen) renderJobLogs(lastLogLines);
        };
    }
    const setJob = (job) => {
        const wasBusy = Boolean(jobID);
        jobID = job;
        const hasPyscfLogs = Boolean(job) && job !== "browser";
        const isSinglePyscf = Boolean(job) && job !== "browser" && job !== "batch";
        setBusy($("cancel-job"), false);
        disableWithFallback($("cancel-job"), !job, $("compute"));
        hideWithFallback($("job"), !job, $("compute"));
        if (toggleLogsBtn) hideWithFallback(toggleLogsBtn, !hasPyscfLogs, [$("cancel-job"), $("compute")]);
        if (elapsedEl) elapsedEl.hidden = !isSinglePyscf;
        if (!isSinglePyscf) {
            stopElapsedTimer();
            jobStartedAt = null;
            lastPhaseKey = "";
            lastProgress = null;
            if (elapsedEl) elapsedEl.textContent = "0:00";
        }
        if (!hasPyscfLogs) {
            lastLogLines = [];
            setJobLogsOpen(false);
            if (logsEl) logsEl.textContent = "";
        } else if (job === "batch") {
            lastLogLines = [];
            setJobLogsOpen(false);
            renderJobLogs([]);
        }
        if (!job) {
            stateText.textContent = t("计算进度", "Calculation progress");
            lastJobAnnouncement = "";
        }
        if (job !== "browser") emit({ kind: "wl-queue" });
        if (wasBusy && !job) batch.onIdle?.();
    };
    const refreshLanguage = () => {
        if (jobID && jobID !== "browser" && jobID !== "batch") {
            const { announcementText } = renderJobStatusText(jobID, lastPhaseKey || "running", lastProgress);
            lastJobAnnouncement = announcementText;
            if (logsOpen) renderJobLogs(lastLogLines);
        } else if (jobID === "batch" && logsOpen) {
            renderJobLogs(lastLogLines);
        }
    };
    function buildRecoveryActions(reqPayload, { isBrowser = false } = {}) {
        if (!reqPayload || !Array.isArray(reqPayload.atoms) || !reqPayload.atoms.length) return [];
        const actions = [];
        const currentProfile = ALLOWED_CONVERGENCE.has(reqPayload.convergence) ? reqPayload.convergence : "standard";
        const launchPreset = async (preset) => {
            notice();
            try {
                await replay({ ...reqPayload, convergence: preset }, { autoRun: true });
            } catch (e) {
                notice(e.message);
            }
        };
        if (local) {
            if (isBrowser || currentProfile !== "damped") {
                const label = isBrowser
                    ? t("用本机阻尼 SCF 重试", "Retry with Desktop Damped SCF")
                    : t("阻尼 SCF 重试", "Retry with Damped SCF");
                const dampedBtn = button(label, () => launchPreset("damped"), "notice-action primary");
                dampedBtn.dataset.focusKey = "recovery-damped";
                actions.push(dampedBtn);
            }
            if (!isBrowser && currentProfile !== "second_order") {
                const soscfBtn = button(
                    t("二阶 SOSCF 重试", "Retry with Second-Order SCF"),
                    () => launchPreset("second_order"),
                    "notice-action",
                );
                soscfBtn.dataset.focusKey = "recovery-second-order";
                actions.push(soscfBtn);
            }
        }
        const reopenBtn = button(
            t("编辑参数重试", "Reopen dialog"),
            () => {
                notice();
                open(null, { replay: reqPayload });
            },
            "notice-action",
        );
        reopenBtn.dataset.focusKey = "recovery-reopen";
        actions.push(reopenBtn);
        return actions;
    }
    async function restore(result, job, { select = true } = {}) {
        const jobKey = typeof job === "string" && job.trim() ? job.trim() : null;
        if (jobKey && seen.has(jobKey) && document.querySelector('#system option[value="' + seen.get(jobKey) + '"]')) {
            const existingId = seen.get(jobKey);
            const existing = entries().find((x) => x.id === existingId);
            if (existing && !existing.jobId) existing.jobId = jobKey;
            if (select) {
                $("system").value = existingId;
                $("system").dispatchEvent(new Event("change"));
                return active();
            }
            return existing || active();
        }
        const m = await load(
            new Blob([JSON.stringify(result)], { type: "application/json" }),
            "WaveLens.json",
            null,
            select,
            jobKey,
        );
        if (jobKey) {
            m.jobId = jobKey;
            seen.set(jobKey, m.id);
        }
        return m;
    }
    async function restoreByJobId(jobId, { select = false } = {}) {
        const jobKey = typeof jobId === "string" && jobId.trim() ? jobId.trim() : null;
        if (!jobKey) return null;
        if (seen.has(jobKey) && document.querySelector('#system option[value="' + seen.get(jobKey) + '"]')) {
            const existingId = seen.get(jobKey);
            const existing = entries().find((x) => x.id === existingId);
            if (existing && !existing.jobId) existing.jobId = jobKey;
            if (select && existing) activate(existing);
            return existing || null;
        }
        const status = await api("jobs/" + encodeURIComponent(jobKey));
        if (status?.status !== "done" || !status.result) return null;
        return restore(status.result, jobKey, { select });
    }
    const batch = batches({
        entries,
        active,
        restore,
        fromMolblock,
        setJob,
        onJobLogs: (logs) => {
            if (jobID === "batch") renderJobLogs(logs);
        },
        resetJobLogs: () => {
            if (jobID === "batch") renderJobLogs([]);
        },
        busy: () => Boolean(jobID),
        clearInactive,
        onBatchResults,
        onBatchStateChange,
        activate,
        openCalc: (...args) => open(...args),
    });
    async function watch(id, { showLogs = false } = {}) {
        if (jobID === id) {
            if (showLogs) {
                setJobLogsOpen(true, { focus: true });
                renderJobLogs(lastLogLines);
            }
            return;
        }
        if (jobID) {
            notice(
                t(
                    "已有量化任务正在跟踪，可从历史记录打开其他结果。",
                    "Tracking another job. Reopen other results from history.",
                ),
            );
            return;
        }
        setJob(id);
        failures = 0;
        progress.value = 0;
        jobStartedAt = Date.now();
        lastPhaseKey = "starting";
        lastLogLines = [];
        renderJobStatusText(id, lastPhaseKey);
        updateElapsed();
        stopElapsedTimer();
        elapsedTimer = setInterval(updateElapsed, 1000);
        renderJobLogs([]);
        setJobLogsOpen(Boolean(showLogs), { focus: Boolean(showLogs) });
        async function poll() {
            try {
                const status = await api("jobs/" + encodeURIComponent(id));
                if (id !== jobID) return;
                failures = 0;
                if (Number.isFinite(status.started_at) && status.started_at > 0) {
                    jobStartedAt = Math.min(Date.now(), status.started_at * 1000);
                }
                updateElapsed();
                lastPhaseKey = status.progress?.phase || status.status || "running";
                lastProgress = status.progress || null;
                const { announcementText } = renderJobStatusText(id, lastPhaseKey, lastProgress);
                progress.value = status.progress?.percent || 0;
                renderJobLogs(status.logs);
                if (["done", "cancelled", "error"].includes(status.status)) {
                    setJob(null);
                    if (status.status === "done") {
                        submittedRequests.delete(id);
                        const m = await restore(status.result, id);
                        onResult?.(m);
                        announceStatus(t("PySCF 计算已完成。", "PySCF calculation complete."));
                    } else if (status.status === "error") {
                        let reqPayload = submittedRequests.get(id) || null;
                        submittedRequests.delete(id);
                        if (!reqPayload && local) {
                            try {
                                const hist = await api("history/" + encodeURIComponent(id));
                                if (hist?.replay) reqPayload = hist.replay;
                            } catch {
                                // History lookup optional; fall back to plain error notice.
                            }
                        }
                        const msg = formatFailureNotice(status.error, status.diagnostics);
                        const actions = buildRecoveryActions(reqPayload);
                        notice(msg, { actions });
                    } else {
                        submittedRequests.delete(id);
                        notice(status.error || t("计算已取消", "Calculation cancelled"));
                    }
                    return;
                }
                if (announcementText !== lastJobAnnouncement) {
                    lastJobAnnouncement = announcementText;
                    announceStatus(announcementText);
                }
            } catch (e) {
                if (!jobID || ++failures >= 4) {
                    setJob(null);
                    notice(e.message);
                    return;
                }
            }
            timer = setTimeout(poll, 550);
        }
        clearTimeout(timer);
        poll();
    }
    function browserPoint(input) {
        check(!jobID, t("请等待当前任务完成。", "Finish the tracked job first."));
        const w = new Worker(new URL("./solve.mjs", import.meta.url), { type: "module" });
        solver = w;
        setJob("browser");
        progress.value = 0;
        stateText.textContent = "RHF / STO-3G";
        lastJobAnnouncement = stateText.textContent;
        announceStatus(stateText.textContent);
        function finish() {
            w.terminate();
            solver = null;
            setJob(null);
        }
        w.onmessage = async ({ data }) => {
            if (w !== solver) return;
            if (data.percent != null) {
                const nextText = "RHF / STO-3G · " + (data.percent < 85 ? t("电子积分", "Integrals") : "SCF");
                stateText.textContent = nextText;
                progress.value = data.percent;
                if (nextText !== lastJobAnnouncement) {
                    lastJobAnnouncement = nextText;
                    announceStatus(nextText);
                }
                return;
            }
            finish();
            if (data.error) {
                const replayPayload = {
                    name: input.name,
                    smiles: input.smiles || "",
                    geometry: input.geometry || "Cartesian · Å",
                    atoms: input.atoms.map((a) => [symbols[a.z], ...a.r.map((x) => x * BOHR)]),
                    charge: input.charge,
                    multiplicity: input.multiplicity,
                    method: input.method || "HF",
                    basis: input.basis || "sto-3g",
                    esp: false,
                    convergence: "standard",
                };
                const msg = formatFailureNotice(data.error, data.diagnostics);
                return notice(msg, { actions: buildRecoveryActions(replayPayload, { isBrowser: true }) });
            }
            try {
                const m = await restore(data.result);
                onResult?.(m);
                announceStatus(t("浏览器 RHF 计算已完成。", "Browser RHF calculation complete."));
            } catch (e) {
                notice(e.message);
            }
        };
        w.onerror = () => {
            finish();
            notice(t("浏览器计算未完成。", "Browser worker failed."));
        };
        w.postMessage({ ...input, name: input.name.slice(0, 114) + " · RHF" });
        $("dialog").close();
    }
    $("cancel-job").onclick = async () => {
        if (isBusy($("cancel-job")) || !jobID) return;
        if (jobID === "batch") return batch.cancel();
        if (solver) {
            solver.terminate();
            solver = null;
            setJob(null);
            notice(t("已停止浏览器计算。", "Browser calculation stopped."));
            return;
        }
        try {
            setBusy($("cancel-job"), true);
            await api("jobs/" + encodeURIComponent(jobID) + "/cancel", {});
        } catch (e) {
            notice(e.message);
            setBusy($("cancel-job"), false);
        }
    };
    async function open(source = null, options = null) {
        if (source?.batch) {
            return batch.review(source.batch, {
                method: source.method,
                basis: source.basis,
                esp: source.esp,
                batchMeta: source.batchMeta,
            });
        }
        const replaySource = options?.replay && typeof options.replay === "object" ? options.replay : null;
        const fromHandoff = Boolean(source && (source.smiles != null || source.conformers != null));
        if (fromHandoff && jobID) {
            return batch.queueSingle(source);
        }
        const m = options?.dataset || active();
        const viewerMode = typeof options?.viewerMode === "string" ? options.viewerMode : "single";
        const mapNeedsEsp = viewerMode === "map" && !replaySource && !fromHandoff && Boolean(m && !m.hasEsp);
        const forceEsp = Boolean(source?.esp || options?.esp || mapNeedsEsp);
        const prefs = loadCalcPrefs({ local });
        const initialEsp =
            typeof source?.esp === "boolean"
                ? source.esp
                : typeof options?.esp === "boolean"
                  ? options.esp
                  : forceEsp
                    ? true
                    : prefs.esp;
        const preferLocal = Boolean(
            forceEsp ||
                ALLOWED_CONVERGENCE.has(options?.convergence) ||
                ["HF", "PBE0", "B3LYP"].includes(source?.method) ||
                ["sto-3g", "6-31g*", "def2-svp"].includes(source?.basis) ||
                (ALLOWED_CONVERGENCE.has(source?.convergence) && source.convergence !== "standard") ||
                ["HF", "PBE0", "B3LYP"].includes(options?.method) ||
                ["sto-3g", "6-31g*", "def2-svp"].includes(options?.basis),
        );
        const cachedHandoffGeometry =
            source?.cachedGeometry &&
            typeof source.cachedGeometry === "object" &&
            Array.isArray(source.cachedGeometry.atoms) &&
            source.cachedGeometry.atoms.length > 0
                ? source.cachedGeometry
                : null;
        const body = modal(t("分子单点计算", "Molecular single point"));
        const name = control("input", null, replaySource?.name || source?.name || title(m) || "Molecule");
        name.type = "text";
        name.maxLength = 128;
        let nameEdited = Boolean(replaySource?.name);
        name.oninput = () => {
            nameEdited = Boolean(name.value.trim());
        };
        const initialXyz = replaySource
            ? formatReplayXyz(replaySource.atoms, replaySource.name || "Molecule")
            : cachedHandoffGeometry
              ? formatReplayXyz(cachedHandoffGeometry.atoms, source?.name || "Molecule")
              : fromHandoff
                ? ""
                : m?.atoms.length
                  ? xyz(m.atoms, title(m))
                  : "";
        const xyzField = control("textarea", null, initialXyz);
        xyzField.rows = 5;
        xyzField.spellcheck = false;
        const choice = (arr, v) =>
            control(
                "select",
                arr.map((x) => [x, x]),
                v,
            );
        const supportedMethods = ["HF", "PBE0", "B3LYP"];
        const supportedBases = ["sto-3g", "6-31g*", "def2-svp"];
        const matchChoice = (value, supported) => {
            if (typeof value !== "string" || !value.trim()) return null;
            const raw = value.trim().toLowerCase();
            const exact = supported.find((opt) => opt.toLowerCase() === raw);
            if (exact) return exact;
            if (supported === supportedMethods) {
                if (raw === "rhf" || raw === "uhf") return "HF";
                if (raw === "rpbe0" || raw === "upbe0" || raw === "pbe1pbe") return "PBE0";
                if (raw === "rb3lyp" || raw === "ub3lyp") return "B3LYP";
            }
            if (supported === supportedBases && raw === "6-31g(d)") return "6-31g*";
            return null;
        };
        const savedPrefs = readSavedCalcPrefs();
        const preferDatasetStrict = options?.preferDataset === true;
        const preferDatasetFallback = options?.preferDataset === "ifUnset";
        const datasetMethod = matchChoice(m?.meta?.method, supportedMethods);
        const datasetBasis = matchChoice(m?.meta?.basis, supportedBases);
        const initialMethod =
            (replaySource && ALLOWED_METHODS.has(replaySource.method) ? replaySource.method : null) ||
            (ALLOWED_METHODS.has(source?.method) ? source.method : null) ||
            (options?.method ? matchChoice(options.method, supportedMethods) : null) ||
            (preferDatasetStrict ? datasetMethod : null) ||
            (preferDatasetFallback ? savedPrefs.method || datasetMethod : null) ||
            prefs.method;
        const initialBasis =
            (replaySource && ALLOWED_BASES.has(replaySource.basis) ? replaySource.basis : null) ||
            (ALLOWED_BASES.has(source?.basis) ? source.basis : null) ||
            (options?.basis ? matchChoice(options.basis, supportedBases) : null) ||
            (preferDatasetStrict ? datasetBasis : null) ||
            (preferDatasetFallback ? savedPrefs.basis || datasetBasis : null) ||
            prefs.basis;
        const method = choice(supportedMethods, initialMethod);
        const basis = choice(supportedBases, initialBasis);
        const handoffCharge =
            source?.charge != null && Number.isFinite(Number(source.charge))
                ? Math.max(-5, Math.min(5, Math.trunc(Number(source.charge))))
                : null;
        const handoffMult =
            source?.multiplicity != null && Number.isFinite(Number(source.multiplicity))
                ? Math.max(1, Math.min(7, Math.trunc(Number(source.multiplicity))))
                : null;
        const charge = choice(
            [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
            replaySource?.charge != null
                ? replaySource.charge
                : handoffCharge != null
                  ? handoffCharge
                  : fromHandoff
                    ? 0
                    : (m?.meta.charge ?? 0),
        );
        const mult = choice(
            [1, 2, 3, 4, 5, 6, 7],
            replaySource?.multiplicity != null
                ? replaySource.multiplicity
                : handoffMult != null
                  ? handoffMult
                  : fromHandoff
                    ? 1
                    : (m?.meta.multiplicity ?? 1),
        );
        const smiles = control("input", null, replaySource ? (replaySource.smiles ?? "") : (source?.smiles ?? m?.meta.smiles ?? ""));
        smiles.type = "text";
        smiles.placeholder = "SMILES";
        smiles.maxLength = 2048;
        let associated = replaySource
                ? (replaySource.smiles || "")
                : cachedHandoffGeometry
                  ? (source?.smiles || "")
                  : fromHandoff
                    ? ""
                    : m?.meta.smiles || "",
            geometry = replaySource
                ? (replaySource.geometry || "Cartesian · Å")
                : cachedHandoffGeometry
                  ? (cachedHandoffGeometry.geometry || "Cartesian · Å")
                  : fromHandoff
                    ? ""
                    : m?.meta.geometry || "Cartesian · Å";
        let curConformers = null;
        const conformer = control("select", [], 0);
        const conformerField = field(t("构象", "Conformer"), conformer);
        const details = node("p", replaySource || cachedHandoffGeometry ? geometry : ""),
            status = node("p"),
            error = node("div", null, "error");
        error.setAttribute("role", "alert");
        conformerField.hidden = true;
        const run = button("", submit, "primary");
        const modes = [
            ["browser", t("浏览器 · RHF / STO-3G", "Browser · RHF / STO-3G")],
            ["deck", t("生成 ORCA / Gaussian 输入", "Prepare ORCA / Gaussian input")],
        ];
        if (local) modes.unshift(["local", t("本机 PySCF", "Desktop PySCF")]);
        const cachedStatus = local ? peekQuantumStatus() : null;
        let pyscfState = !local ? "unavailable" : cachedStatus ? (cachedStatus.configured ? "ready" : "unavailable") : "checking";
        let initialEngine = (replaySource || preferLocal) && local && pyscfState !== "unavailable" ? "local" : prefs.engine;
        if (initialEngine === "local" && (!local || pyscfState === "unavailable")) initialEngine = "browser";
        const engine = control("select", modes, initialEngine);
        let lastLocalMethod = initialMethod,
            lastLocalBasis = initialBasis;
        const state = node("p");
        const advisor = node("div", null, "advisor");
        advisor.id = "calc-advisor";
        advisor.hidden = true;
        let lastAdvisorAnnouncement = "";
        const initialConvergence =
            (replaySource && ALLOWED_CONVERGENCE.has(replaySource.convergence) ? replaySource.convergence : null) ||
            (ALLOWED_CONVERGENCE.has(source?.convergence) ? source.convergence : null) ||
            (ALLOWED_CONVERGENCE.has(options?.convergence) ? options.convergence : null) ||
            "standard";
        const convergence = control("select", convergenceOptions(), initialConvergence);
        const convergenceField = field(t("SCF 收敛预设", "SCF convergence"), convergence);
        const esp = node("input");
        esp.type = "checkbox";
        esp.checked = replaySource ? Boolean(replaySource.esp) : initialEsp;
        const mapEspNote = node(
            "p",
            t(
                "因当前处于表面映射模式且该体系缺少静电势，已自动勾选 ESP。",
                "ESP is pre-selected because Surface Map mode is active and this dataset lacks ESP data.",
            ),
            "fine map-esp-note",
        );
        mapEspNote.id = "map-esp-preselect-note";
        const updateMapEspNote = () => {
            mapEspNote.hidden = !(mapNeedsEsp && engine.value === "local" && esp.checked);
        };
        convergence.onchange = () => preview();
        esp.onchange = () => {
            saveCalcPrefs({ esp: esp.checked });
            updateMapEspNote();
            preview();
        };
        const espChoice = add(
            node("label"),
            esp,
            document.createTextNode(
                t("计算静电势 · 40³ 网格，需额外时间", "Compute electrostatic potential · 40³ grid, extra time"),
            ),
        );
        function hideAdvisor() {
            hideWithFallback(advisor, true, [engine, basis, run]);
            lastAdvisorAnnouncement = "";
        }
        function renderAdvisor(cap, parseError = null) {
            if (advisor.contains(document.activeElement)) {
                focusControl(engine) || focusControl(basis);
            }
            advisor.replaceChildren();
            advisor.className = "advisor";
            if (parseError) {
                if (xyzField.value.trim()) {
                    advisor.className = "advisor error";
                    advisor.hidden = false;
                    advisor.append(node("p", parseError));
                    if (parseError !== lastAdvisorAnnouncement) {
                        lastAdvisorAnnouncement = parseError;
                        announceAlert(parseError);
                    }
                } else {
                    hideAdvisor();
                }
                return;
            }
            if (!cap) {
                hideAdvisor();
                return;
            }
            const lines = [];
            if (cap.blockers.length) {
                advisor.className = "advisor error";
                for (const b of cap.blockers) lines.push(t(b.zh, b.en));
            } else if (cap.warnings.length) {
                advisor.className = "advisor warn";
                for (const w of cap.warnings) lines.push(t(w.zh, w.en));
            }
            const actions = node("div", null, "actions");
            if (cap.suggestedMultiplicity != null) {
                const nextMult = cap.suggestedMultiplicity;
                lines.push(
                    t(
                        `可改用最低有效自旋多重度 M=${nextMult}。`,
                        `Set the lowest valid spin multiplicity (M=${nextMult}).`,
                    ),
                );
                actions.append(
                    button(t(`改用 M=${nextMult}`, `Set M = ${nextMult}`), () => {
                        mult.value = String(nextMult);
                        focusControl(mult) || focusControl(engine);
                        preview();
                        if (advisor.hidden) {
                            announceStatus(t(`已设置自旋多重度为 M=${nextMult}。`, `Multiplicity set to M=${nextMult}.`));
                        }
                    }),
                );
            }
            if (cap.smallerBasisSuggestion && engine.value === "local") {
                const target = cap.smallerBasisSuggestion;
                lines.push(
                    t(
                        `可改用较小基组 ${target}（${cap.aoByBasis[target]} AO），或导出 ORCA / Gaussian 输入文件。`,
                        `Try the smaller ${target} basis (${cap.aoByBasis[target]} AOs), or export an ORCA / Gaussian input deck.`,
                    ),
                );
                actions.append(
                    button(t(`改用 ${target}`, `Use ${target}`), () => {
                        basis.value = lastLocalBasis = target;
                        saveCalcPrefs({ basis: target });
                        focusControl(basis) || focusControl(engine);
                        preview();
                        if (advisor.hidden) {
                            announceStatus(t(`已改用基组 ${target}。`, `Basis set to ${target}.`));
                        }
                    }),
                );
            } else if (cap.largerBasisSuggestion && engine.value === "local") {
                const target = cap.largerBasisSuggestion;
                lines.push(
                    t(
                        `可改用较大基组 ${target}（${cap.aoByBasis[target]} AO）以提供空轨道。`,
                        `Try the larger ${target} basis (${cap.aoByBasis[target]} AOs) to provide virtual orbitals.`,
                    ),
                );
                actions.append(
                    button(t(`改用 ${target}`, `Use ${target}`), () => {
                        basis.value = lastLocalBasis = target;
                        saveCalcPrefs({ basis: target });
                        focusControl(basis) || focusControl(engine);
                        preview();
                        if (advisor.hidden) {
                            announceStatus(t(`已改用基组 ${target}。`, `Basis set to ${target}.`));
                        }
                    }),
                );
            } else if (cap.recommendedEngine === "local") {
                lines.push(
                    t(
                        "建议切换到本机 PySCF 运行该体系。",
                        "Recommended: switch to Desktop PySCF for this molecule.",
                    ),
                );
                actions.append(
                    button(t("切换到本机 PySCF", "Switch to Desktop PySCF"), () => {
                        engine.value = "local";
                        saveCalcPrefs({ engine: "local" });
                        focusControl(engine);
                        configure();
                    }),
                );
            } else if (cap.recommendedEngine === "browser") {
                lines.push(
                    t(
                        "建议切换到浏览器 RHF / STO-3G，或安装本机 PySCF。",
                        "Recommended: switch to Browser RHF / STO-3G, or configure Desktop PySCF.",
                    ),
                );
                actions.append(
                    button(t("切换到浏览器 RHF", "Switch to Browser RHF"), () => {
                        engine.value = "browser";
                        saveCalcPrefs({ engine: "browser" });
                        focusControl(engine);
                        configure();
                    }),
                );
            } else if (cap.recommendedEngine === "deck") {
                lines.push(
                    t(
                        "建议导出 ORCA (.inp) 或 Gaussian (.gjf) 输入文件在外部程序计算。",
                        "Recommended: export an ORCA (.inp) or Gaussian (.gjf) input deck for an external solver.",
                    ),
                );
            }
            if (Array.isArray(cap.presets) && cap.presets.length) {
                if (!lines.length) {
                    lines.push(t("可选一键预设：", "Quick presets:"));
                }
                for (const preset of cap.presets) {
                    const chip = button(
                        t(preset.zh, preset.en),
                        () => {
                            const targetEngine = preset.engine || engine.value;
                            const engineChanged = targetEngine !== engine.value;
                            if (engineChanged) {
                                engine.value = targetEngine;
                                saveCalcPrefs({ engine: targetEngine });
                            }
                            if (targetEngine !== "browser") {
                                method.value = lastLocalMethod = preset.method;
                                basis.value = lastLocalBasis = preset.basis;
                                const prefPatch = { method: preset.method, basis: preset.basis };
                                if (ALLOWED_CONVERGENCE.has(preset.convergence)) {
                                    convergence.value = preset.convergence;
                                }
                                if (typeof preset.esp === "boolean") {
                                    esp.checked = preset.esp;
                                    prefPatch.esp = preset.esp;
                                }
                                saveCalcPrefs(prefPatch);
                            } else {
                                method.value = "HF";
                                basis.value = "sto-3g";
                            }
                            updateMapEspNote();
                            focusControl(engineChanged ? engine : method) || focusControl(basis) || focusControl(engine);
                            if (engineChanged) configure();
                            else preview();
                            const extras = [];
                            if (targetEngine === "local" && ALLOWED_CONVERGENCE.has(preset.convergence) && preset.convergence !== "standard") {
                                extras.push(preset.convergence);
                            }
                            if (targetEngine === "local" && preset.esp) {
                                extras.push("ESP");
                            }
                            const extraText = extras.length ? ` (${extras.join(", ")})` : "";
                            announceStatus(
                                t(
                                    `已应用预设：${preset.method} / ${preset.basis}${extraText}。`,
                                    `Applied preset: ${preset.method} / ${preset.basis}${extraText}.`,
                                ),
                            );
                        },
                        "preset-chip",
                    );
                    chip.dataset.preset = preset.id;
                    actions.append(chip);
                }
            }
            if (!lines.length) {
                hideAdvisor();
                return;
            }
            advisor.hidden = false;
            for (const line of lines) advisor.append(node("p", line));
            if (actions.childElementCount) advisor.append(actions);
            const msg = lines.join(" ");
            if (msg !== lastAdvisorAnnouncement) {
                lastAdvisorAnnouncement = msg;
                announceStatus(msg);
            }
        }
        function configure() {
            const native = engine.value === "local",
                browser = engine.value === "browser";
            if (browser) {
                method.value = "HF";
                basis.value = "sto-3g";
            } else {
                method.value = lastLocalMethod;
                basis.value = lastLocalBasis;
            }
            method.disabled = basis.disabled = browser;
            run.hidden = !native && !browser;
            convergenceField.hidden = !native;
            espChoice.hidden = !native;
            updateMapEspNote();
            run.textContent = native ? t("提交 PySCF", "Run PySCF") : t("在浏览器计算", "Run in browser");
            status.textContent = browser
                ? t(
                      "闭壳层单重态 · H–Ne，最多 36 个 STO-3G 基函数。仅限小分子快速估算，结果保留在本标签页。",
                      "Closed-shell singlets · H–Ne, up to 36 STO-3G functions. Small-molecule estimates, kept in this tab.",
                  )
                : !native
                  ? t("输入文件由本页生成，未调用外部程序。", "Input decks only. No external programs run.")
                  : pyscfState === "checking"
                    ? t("正在检测本机 PySCF 状态…", "Checking local PySCF availability…")
                    : pyscfState === "ready"
                      ? t(
                            "本机 CPU · H–Ar，最多 48 个原子、160 个电子、400 个 AO。计算及结构写入任务历史。",
                            "Local CPU · H–Ar, up to 48 atoms, 160 electrons, 400 AOs. Geometry and results enter History.",
                        )
                      : t(
                            "未配置 PySCF，可切换到浏览器计算或导出输入文件。安装见使用指南。",
                            "PySCF unavailable. Select Browser RHF, export an input deck, or see the setup guide.",
                        );
            error.textContent = "";
            preview();
        }
        function preview() {
            const native = engine.value === "local",
                browser = engine.value === "browser";
            if (!native && !browser) {
                run.disabled = true;
            }
            if (isBusy(embed) || embed.disabled) {
                state.textContent = t("正在生成构象…", "Building conformers…");
                run.disabled = true;
                renderAdvisor(null);
                return;
            }
            if (!xyzField.value.trim()) {
                state.textContent = "";
                run.disabled = true;
                renderAdvisor(null);
                return;
            }
            let parsed;
            try {
                parsed = readXYZ(xyzField.value, name.value);
            } catch (e) {
                state.textContent = "";
                run.disabled = true;
                renderAdvisor(null, e.message);
                return;
            }
            const cap = evaluateCapability({
                atoms: parsed.atoms,
                charge: Number(charge.value),
                multiplicity: Number(mult.value),
                method: method.value,
                basis: basis.value,
                engine: engine.value,
                convergence: convergence.value,
                esp: esp.checked,
                viewerMode,
                hasEsp: m ? Boolean(m.hasEsp) : null,
                localAvailable: local,
                pyscfState,
            });
            const aoLabel = cap.basisAO != null ? cap.basisAO + " AO (" + cap.basis + ")" : "AO —";
            state.textContent =
                cap.electrons + " e⁻   ·   " + cap.atomCount + t(" 个原子", " atoms") + "   ·   " + aoLabel;
            run.disabled = !cap.canSubmit;
            renderAdvisor(cap);
        }
        engine.onchange = () => {
            saveCalcPrefs({ engine: engine.value });
            configure();
        };
        method.onchange = () => {
            if (engine.value !== "browser") {
                lastLocalMethod = method.value;
                saveCalcPrefs({ method: method.value });
            }
            preview();
        };
        basis.onchange = () => {
            if (engine.value !== "browser") {
                lastLocalBasis = basis.value;
                saveCalcPrefs({ basis: basis.value });
            }
            preview();
        };
        let preserveHandoffCharge = handoffCharge !== null;
        let preserveHandoffMult = handoffMult !== null;
        charge.onchange = () => {
            preserveHandoffCharge = false;
            preview();
        };
        mult.onchange = () => {
            preserveHandoffMult = false;
            preview();
        };
        smiles.addEventListener("input", () => {
            preserveHandoffCharge = false;
            preserveHandoffMult = false;
        });
        function selectConformer() {
            const index = Number(conformer.value),
                data = curConformers;
            const conf = data.conformers[index];
            xyzField.value = fromMolblock(conf.molblock, name.value);
            associated = data.canonical;
            if (!preserveHandoffCharge) {
                charge.value = String(Math.max(-5, Math.min(5, Math.trunc(Number(data.charge ?? 0)))));
            }
            if (!preserveHandoffMult) {
                mult.value = String(Math.max(1, Math.min(7, 1 + Math.max(0, Math.trunc(Number(data.radical_electrons ?? 0))))));
            }
            geometry =
                "ETKDGv3 · " +
                data.method +
                " #" +
                (index + 1) +
                " · ΔE " +
                conf.relative_energy.toFixed(4) +
                " kcal/mol" +
                (conf.converged ? "" : " · unconverged");
            details.textContent =
                geometry +
                (data.unspecified_stereo ? t(" · 注意未指定的立体化学", " · Unspecified stereochemistry") : "") +
                (data.radical_electrons ? t(" · 请确认自旋多重度。", " · Verify spin multiplicity.") : "");
            preview();
        }
        function populate(data, n = 0) {
            curConformers = data;
            conformerField.hidden = false;
            choose(
                conformer,
                data.conformers.map((c, i) => [
                    i,
                    "#" + (i + 1) + "   ΔE " + c.relative_energy.toFixed(2) + " kcal/mol",
                ]),
                n,
            );
            selectConformer();
        }
        conformer.onchange = selectConformer;
        const embed = button(t("生成构象", "Build conformers"), async () => {
            error.textContent = "";
            try {
                setBusy(embed, true);
                setBusy(smiles, true);
                setBusy(xyzField, true);
                smiles.readOnly = xyzField.readOnly = true;
                const input = smiles.value.trim();
                check(input, t("请输入 SMILES。", "Enter a SMILES string."));
                const data = await api("studio/conformers", { smiles: input, count: 8 });
                if (!embed.isConnected) return;
                populate(data);
            } catch (e) {
                error.textContent = e.message;
            } finally {
                setBusy(embed, false);
                setBusy(smiles, false);
                setBusy(xyzField, false);
                smiles.readOnly = xyzField.readOnly = false;
                preview();
            }
        });
        xyzField.oninput = () => {
            associated = "";
            geometry = "Edited XYZ · Å";
            conformerField.hidden = true;
            details.textContent = t(
                "已修改坐标，取消与原 SMILES 的关联。",
                "Coordinates edited. Original SMILES unlinked.",
            );
            preview();
        };
        smiles.addEventListener("keydown", (e) => {
            if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return;
            e.preventDefault();
            if (!isBusy(embed) && !embed.disabled) embed.click();
        });
        smiles.oninput = () => {
            associated = "";
            geometry = "Cartesian · Å";
            conformerField.hidden = true;
            xyzField.value = "";
            if (!nameEdited) name.value = "Molecule";
            preview();
            details.textContent = t("请重新生成构象，或直接粘贴 XYZ。", "Rebuild conformers or paste XYZ below.");
        };
        function request() {
            check(!isBusy(embed), t("请等待构象生成。", "Wait for conformers."));
            const data = readXYZ(xyzField.value, name.value);
            const electrons = data.atoms.reduce((n, a) => n + a.z, 0) - Number(charge.value);
            const spin = Number(mult.value) - 1;
            check(
                charge.value !== "" &&
                    mult.value !== "" &&
                    data.atoms.every((a) => a.z) &&
                    electrons > 0 &&
                    spin <= electrons &&
                    (electrons - spin) % 2 === 0,
                t("请核对元素、电荷与自旋多重度。", "Check elements, charge and spin multiplicity."),
            );
            return {
                atoms: data.atoms,
                method: method.value,
                basis: basis.value,
                charge: +charge.value,
                multiplicity: +mult.value,
                name: name.value.trim() || "Molecule",
                smiles: associated,
                geometry,
            };
        }
        function save(program) {
            try {
                const p = request();
                download(
                    "WaveLens-" + p.name + (program === "ORCA" ? ".inp" : ".gjf"),
                    deck(p.atoms, p.charge, p.multiplicity, p.method, p.basis, program),
                );
            } catch (e) {
                error.textContent = e.message;
            }
        }
        async function submit() {
            try {
                check(!jobID, t("请先等待当前任务完成。", "Finish the tracked calculation first."));
                const p = request();
                if (engine.value === "browser") {
                    check(
                        p.multiplicity === 1 &&
                            p.atoms.every((a) => a.z <= 10) &&
                            p.atoms.reduce((s, a) => s + (a.z <= 2 ? 1 : 5), 0) <= 36,
                        t(
                            "请选 H–Ne 的闭壳层单重态，最多 36 个基函数。",
                            "Select a closed-shell singlet with H–Ne and at most 36 basis functions.",
                        ),
                    );
                    browserPoint(p);
                    return;
                }
                setBusy(run, true);
                const reqPayload = {
                    ...(window.__zaoGetJobProvenance?.() || {}),
                    ...p,
                    esp: esp.checked,
                    convergence: ALLOWED_CONVERGENCE.has(convergence.value) ? convergence.value : "standard",
                    atoms: p.atoms.map((a) => [symbols[a.z], ...a.r.map((x) => x * BOHR)]),
                };
                const { job_id } = await api("quantum/calculate", reqPayload);
                submittedRequests.set(job_id, reqPayload);
                setBusy(run, false);
                if (run.isConnected) $("dialog").close();
                watch(job_id);
            } catch (e) {
                setBusy(run, false);
                error.textContent = e.message;
            }
        }
        const opts = add(
            node("div", null, "inline"),
            field(t("方法", "Method"), method),
            field(t("基组", "Basis"), basis),
            field(t("电荷", "Charge"), charge),
            field(t("多重度", "Multiplicity"), mult),
        );
        body.append(field(t("计算引擎", "Engine"), engine), field(t("名称", "Name"), name));
        if (local)
            body.append(add(node("div", null, "fields"), field("SMILES", smiles), embed), conformerField);
        body.append(
            details,
            add(
                node("div", null, "titlebar"),
                field("XYZ · Å", xyzField, { cls: "field-heading", wrap: false }),
                state,
            ),
            xyzField,
            opts,
            convergenceField,
            espChoice,
            mapEspNote,
            node(
                "p",
                t(
                    "固定输入几何，不优化。请复核电荷、基态多重度和输入文件关键词。",
                    "Fixed geometry. Verify charge, multiplicity and engine-specific keywords before running.",
                ),
            ),
            status,
            advisor,
            error,
            add(
                node("div", null, "actions end"),
                button("ORCA .inp", () => save("ORCA")),
                button("Gaussian .gjf", () => save("Gaussian")),
            ),
        );
        body.lastChild.append(run);
        configure();
        if (local) {
            if (pyscfState === "checking") {
                fetchQuantumStatus(api)
                    .then((s) => {
                        if (!engine.isConnected) return;
                        pyscfState = s.configured ? "ready" : "unavailable";
                        if (!s.configured && engine.value === "local") engine.value = "browser";
                        configure();
                    })
                    .catch((e) => {
                        if (!engine.isConnected) return;
                        pyscfState = "unavailable";
                        if (engine.value === "local") engine.value = "browser";
                        configure();
                        status.textContent = e.message;
                    });
            }
            if (source?.conformers) populate(source, source.selected);
            else if (source?.smiles && !cachedHandoffGeometry) embed.click();
        }
        return { status: "opened", replaced: false };
    }
    async function replay(payload, { autoRun = false } = {}) {
        check(
            payload && typeof payload === "object" && Array.isArray(payload.atoms) && payload.atoms.length > 0,
            t("历史记录缺少可重放的量化坐标。", "History record is missing replayable quantum coordinates."),
        );
        if (!autoRun) {
            await open(null, { replay: payload });
            return;
        }
        check(local, t("仅本机桌面版支持直接重跑 PySCF 任务。", "Direct PySCF re-run is only available locally."));
        check(!jobID, t("请先等待当前任务完成。", "Finish the tracked calculation first."));
        const normalizedAtoms = payload.atoms.map((row) => {
            check(Array.isArray(row) && row.length >= 4, "Invalid replay atom entry");
            const [sym, x, y, z] = row;
            const coords = [Number(x), Number(y), Number(z)];
            check(
                typeof sym === "string" && sym.trim() && coords.every((c) => Number.isFinite(c)),
                "Invalid replay atom coordinates",
            );
            return [sym.trim(), ...coords];
        });
        const reqPayload = {
            ...(window.__zaoGetJobProvenance?.() || {}),
            name: String(payload.name || "Molecule").trim().slice(0, 128) || "Molecule",
            smiles: typeof payload.smiles === "string" ? payload.smiles.slice(0, 2048) : "",
            geometry: typeof payload.geometry === "string" && payload.geometry ? payload.geometry.slice(0, 200) : "Cartesian · Å",
            atoms: normalizedAtoms,
            charge: Number.isInteger(payload.charge) ? payload.charge : Number(payload.charge ?? 0),
            multiplicity: Number.isInteger(payload.multiplicity) ? payload.multiplicity : Number(payload.multiplicity ?? 1),
            method: ALLOWED_METHODS.has(payload.method) ? payload.method : "HF",
            basis: ALLOWED_BASES.has(payload.basis) ? payload.basis : "6-31g*",
            esp: Boolean(payload.esp),
            convergence: ALLOWED_CONVERGENCE.has(payload.convergence) ? payload.convergence : "standard",
        };
        if ($("dialog")?.open) $("dialog").close();
        const { job_id } = await api("quantum/calculate", reqPayload);
        submittedRequests.set(job_id, reqPayload);
        watch(job_id);
    }
    return {
        open,
        watch,
        restore,
        restoreByJobId,
        replay,
        exportBatchState: batch.exportState,
        hydrateBatchState: batch.hydrateState,
        markUserDatasetSwitch: batch.markUserDatasetSwitch,
        refreshLanguage: () => {
            refreshLanguage();
            batch.refreshLanguage?.();
        },
    };
}
