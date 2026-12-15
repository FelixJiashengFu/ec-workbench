import {
    $,
    node,
    add,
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
    setBusy,
    isBusy,
} from "./ui.mjs";
import { check, BOHR, symbols, xyz } from "./model.mjs";
import { readXYZ } from "./formats.mjs";
import { title } from "./inspect.mjs";
import { batches } from "./batch.mjs";

function controlled(tag, label, options, initial) {
    const el = node(tag);
    el.setAttribute("aria-label", label);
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

export function calculation({ active, load, entries }) {
    let jobID = null,
        timer = null,
        failures = 0,
        solver = null;
    const seen = new Map();
    const stateText = $("job").querySelector("span"),
        progress = $("job").querySelector("progress");
    const setJob = (job) => {
        jobID = job;
        setBusy($("cancel-job"), false);
        disableWithFallback($("cancel-job"), !job, $("compute"));
        $("job").hidden = !job;
        if (job !== "browser") emit({ kind: "wl-queue" });
    };
    async function restore(result, job) {
        if (job && seen.has(job) && document.querySelector('#system option[value="' + seen.get(job) + '"]')) {
            $("system").value = seen.get(job);
            $("system").dispatchEvent(new Event("change"));
            return;
        }
        const m = await load(new Blob([JSON.stringify(result)], { type: "application/json" }), "WaveLens.json");
        if (job) seen.set(job, m.id);
        return m;
    }
    const batch = batches({ entries, restore, fromMolblock, setJob, busy: () => Boolean(jobID) });
    async function watch(id) {
        if (jobID === id) return;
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
        async function poll() {
            try {
                const status = await api("jobs/" + encodeURIComponent(id));
                if (id !== jobID) return;
                failures = 0;
                stateText.textContent = "PySCF · " + id + "   /   " + (status.progress?.phase || status.status);
                progress.value = status.progress?.percent || 0;
                if (["done", "cancelled", "error"].includes(status.status)) {
                    setJob(null);
                    if (status.status === "done") await restore(status.result, id);
                    else notice(status.error || t("计算已取消", "Calculation cancelled"));
                    return;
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
        function finish() {
            w.terminate();
            solver = null;
            setJob(null);
        }
        w.onmessage = async ({ data }) => {
            if (w !== solver) return;
            if (data.percent != null) {
                stateText.textContent = "RHF / STO-3G · " + (data.percent < 85 ? t("电子积分", "Integrals") : "SCF");
                progress.value = data.percent;
                return;
            }
            finish();
            if (data.error) return notice(data.error);
            try {
                await restore(data.result);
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
    async function open(source = null) {
        if (source?.batch) return batch.review(source.batch);
        const m = active();
        const body = modal(t("分子单点计算", "Molecular single point"));
        const name = controlled("input", t("名称", "Name"), null, source?.name || title(m) || "Molecule");
        name.type = "text";
        name.maxLength = 128;
        const xyzField = controlled(
            "textarea",
            "XYZ / Å",
            null,
            source ? "" : m?.atoms.length ? xyz(m.atoms, title(m)) : "",
        );
        xyzField.rows = 6;
        xyzField.spellcheck = false;
        const choice = (label, arr, v) =>
            controlled(
                "select",
                label,
                arr.map((x) => [x, x]),
                v,
            );
        const method = choice(t("方法", "Method"), ["HF", "PBE0", "B3LYP"], local ? "PBE0" : "HF");
        const basis = choice(t("基组", "Basis"), ["sto-3g", "6-31g*", "def2-svp"], local ? "6-31g*" : "sto-3g");
        const charge = choice(
            t("电荷", "Charge"),
            [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
            source ? 0 : (m?.meta.charge ?? 0),
        );
        const mult = choice(
            t("多重度", "Multiplicity"),
            [1, 2, 3, 4, 5, 6, 7],
            source ? 1 : (m?.meta.multiplicity ?? 1),
        );
        const smiles = controlled("input", "SMILES", null, source?.smiles ?? m?.meta.smiles ?? "");
        smiles.type = "text";
        smiles.placeholder = "SMILES";
        smiles.maxLength = 2048;
        let associated = source ? "" : m?.meta.smiles || "",
            geometry = source ? "" : m?.meta.geometry || "Cartesian · Å";
        let curConformers = null;
        const conformer = controlled("select", t("构象", "Conformer"), [], 0);
        const details = node("p"),
            status = node("p"),
            error = node("div", null, "error");
        error.setAttribute("role", "alert");
        conformer.hidden = true;
        const run = button("", submit, "primary");
        const modes = [
            ["browser", t("浏览器 · RHF / STO-3G", "Browser · RHF / STO-3G")],
            ["deck", t("生成 ORCA / Gaussian 输入", "Prepare ORCA / Gaussian input")],
        ];
        if (local) modes.unshift(["local", t("本机 PySCF", "Desktop PySCF")]);
        const engine = controlled("select", t("计算引擎", "Engine"), modes, local ? "local" : "browser");
        let configured = false;
        const state = node("p");
        const esp = node("input");
        esp.type = "checkbox";
        const espChoice = add(
            node("label"),
            esp,
            document.createTextNode(
                t("计算静电势 · 40³ 网格，需额外时间", "Compute electrostatic potential · 40³ grid, extra time"),
            ),
        );
        function configure() {
            const native = engine.value === "local",
                browser = engine.value === "browser";
            method.disabled = basis.disabled = browser;
            if (browser) {
                method.value = "HF";
                basis.value = "sto-3g";
            }
            run.hidden = !native && !browser;
            espChoice.hidden = !native;
            run.disabled = native && !configured;
            run.textContent = native ? t("提交 PySCF", "Run PySCF") : t("在浏览器计算", "Run in browser");
            status.textContent = browser
                ? t(
                      "闭壳层单重态 · H–Ne，最多 36 个 STO-3G 基函数。仅限小分子快速估算，结果保留在本标签页。",
                      "Closed-shell singlets · H–Ne, up to 36 STO-3G functions. Small-molecule estimates, kept in this tab.",
                  )
                : !native
                  ? t("输入文件由本页生成，未调用外部程序。", "Input decks only. No external programs run.")
                  : configured
                    ? t(
                          "本机 CPU · H–Ar，最多 48 个原子。计算及结构写入任务历史。",
                          "Local CPU · H–Ar, up to 48 atoms. Geometry and results enter History.",
                      )
                    : t(
                          "未配置 PySCF，可切换到浏览器计算。安装见使用指南。",
                          "PySCF unavailable. Select the browser engine or see the setup guide.",
                      );
            error.textContent = "";
            preview();
        }
        function preview() {
            try {
                const p = request(),
                    n = p.atoms.reduce((s, a) => s + a.z, -p.charge);
                const ao = p.atoms.reduce((s, a) => s + (a.z <= 2 ? 1 : 5), 0);
                const summary = n + " e⁻   ·   " + p.atoms.length + t(" 个原子", " atoms");
                state.textContent = engine.value === "browser" ? summary + "   ·   " + ao + " AO" : summary;
            } catch {
                state.textContent = "";
            }
        }
        engine.onchange = configure;
        charge.onchange = mult.onchange = preview;
        function selectConformer() {
            const index = Number(conformer.value),
                data = curConformers;
            const conf = data.conformers[index];
            xyzField.value = fromMolblock(conf.molblock, name.value);
            associated = data.canonical;
            charge.value = String(data.charge ?? 0);
            mult.value = String(1 + (data.radical_electrons ?? 0));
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
            conformer.hidden = false;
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
            conformer.hidden = true;
            details.textContent = t(
                "已修改坐标，取消与原 SMILES 的关联。",
                "Coordinates edited. Original SMILES unlinked.",
            );
            preview();
        };
        smiles.oninput = () => {
            associated = "";
            geometry = "Cartesian · Å";
            conformer.hidden = true;
            xyzField.value = "";
            name.value = "Molecule";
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
                const { job_id } = await api("quantum/calculate", {
                    ...p,
                    esp: esp.checked,
                    atoms: p.atoms.map((a) => [symbols[a.z], ...a.r.map((x) => x * BOHR)]),
                });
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
            ...[method, basis, charge, mult].map((el) => add(node("label", el.getAttribute("aria-label")), el)),
        );
        body.append(engine, name);
        if (local)
            body.append(add(node("div", null, "fields"), add(node("label", "SMILES"), smiles), embed), conformer);
        body.append(
            details,
            add(node("div", null, "titlebar"), node("h3", "XYZ · Å"), state),
            xyzField,
            opts,
            espChoice,
            node(
                "p",
                t(
                    "固定输入几何，不优化。请复核电荷、基态多重度和输入文件关键词。",
                    "Fixed geometry. Verify charge, multiplicity and engine-specific keywords before running.",
                ),
            ),
            status,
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
            api("quantum/status")
                .then((s) => {
                    configured = s.configured;
                    if (!configured && engine.value === "local") engine.value = "browser";
                    configure();
                })
                .catch((e) => (status.textContent = e.message));
            if (source?.conformers) populate(source, source.selected);
            else if (source?.smiles) embed.click();
        }
    }
    return { open, watch, restore };
}
