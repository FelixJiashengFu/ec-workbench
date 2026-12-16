// Sequential, opt-in Studio single points. Only one queue ticket is outstanding.
// Completed work is durable in ZAO history even if a tab closes during the batch.
import { $, t, node, add, choose, button, emit, modal, api, notice, fmt, setBusy } from "./ui.mjs";
import { EV, BOHR, symbols, check, frontier } from "./model.mjs";
import { table } from "./inspect.mjs";
import { readXYZ } from "./formats.mjs";

export function batches({ entries, restore, fromMolblock, setJob, busy }) {
    let state = null;
    const area = $("batch-status");
    function describe(run, working = false) {
        area.hidden = false;
        area.replaceChildren();
        const summary = add(
            node("div", null, "titlebar"),
            node(
                "strong",
                "PySCF · " + run.method + " / " + run.basis + " · " + run.results.length + " / " + run.rows.length,
            ),
        );
        const detail = add(node("details"), node("summary", t("查看各行结果", "Review rows")));
        detail.append(
            add(
                node("div", null, "scroll"),
                table(
                    [t("名称", "Name"), "SMILES", t("状态或能隙", "Status or gap")],
                    run.rows.map((r) => [r.name, r.smiles, r.status || "—"]),
                ),
            ),
        );
        if (!working) {
            detail.open = run.results.length < run.rows.length;
            const actions = node("div", null, "actions");
            if (run.results.length && !$("back-studio").hidden) {
                const send = button(
                    t("写回工作室散点图", "Plot in Studio"),
                    () => {
                        emit({ kind: "wl-properties", rows: run.results });
                        area.hidden = true;
                    },
                    "primary",
                );
                send.id = "plot-in-studio";
                actions.append(send);
            }
            actions.append(
                button(t("收起", "Dismiss"), () => {
                    area.hidden = true;
                }),
            );
            summary.append(actions);
        }
        area.append(summary, detail);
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

    async function single(run, row) {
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
        const payload = {
            name: row.name.slice(0, 128),
            smiles: row.smiles,
            charge: 0,
            multiplicity: 1,
            method: run.method,
            basis: run.basis,
            geometry: "ETKDGv3 · " + c.method + " #" + (c.conformers.indexOf(conf) + 1) + " · lowest converged",
            atoms: mol.atoms.map((a) => [symbols[a.z], ...a.r.map((x) => x * BOHR)]),
        };
        const { job_id } = await api("quantum/calculate", payload);
        run.job = job_id;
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
                    const m = await restore(snapshot.result, job_id);
                    const { h, l, gap } = frontier(m.mos);
                    check(h && l && gap != null, "No frontier pair");
                    row.status = fmt(gap, 5) + " eV";
                    run.results.push({
                        smiles: row.smiles,
                        qm_source: "PySCF · " + run.method + "/" + run.basis + " · " + payload.geometry,
                        qm_homo: h.energy * EV,
                        qm_lumo: l.energy * EV,
                        qm_gap: gap,
                    });
                    return;
                }
                if (["error", "cancelled"].includes(snapshot?.status)) throw Error(snapshot.error || snapshot.status);
                await new Promise((resolve) => setTimeout(resolve, 550));
            }
        } finally {
            run.job = null;
        }
    }

    async function start(rows, method, basis) {
        if (busy()) return;
        $("dialog").close();
        const run = { rows, method, basis, results: [], stop: false, job: null };
        state = run;
        setJob("batch");
        $("job").querySelector("progress").value = 0;
        try {
            for (let i = 0; i < rows.length; i++) {
                const row = rows[i];
                if (run.stop) {
                    row.status = t("已停止", "Stopped");
                    continue;
                }
                $("job").querySelector("span").textContent =
                    "PySCF · " + (i + 1) + " / " + rows.length + " · " + row.name;
                row.status = t("计算中", "Running");
                describe(run, true);
                try {
                    await single(run, row);
                } catch (e) {
                    row.status = e.message;
                }
                if (run.stop && !row.status.endsWith(" eV")) row.status = t("已停止", "Stopped");
                $("job").querySelector("progress").value = ((i + 1) * 100) / rows.length;
            }
        } finally {
            state = null;
            setJob(null);
            describe(run);
        }
    }
    async function review(batch) {
        check(!busy(), t("请先等待当前计算完成。", "Another calculation is active."));
        check(Array.isArray(batch) && batch.length > 0 && batch.length <= 12, "Select 1–12 rows");
        const rows = batch.filter((r, i) => batch.findIndex((a) => a.smiles === r.smiles) === i);
        const body = modal(t("批量单点计算", "Batch single points"));
        const method = node("select"),
            basis = node("select");
        method.setAttribute("aria-label", "Method");
        basis.setAttribute("aria-label", "Basis");
        choose(
            method,
            ["HF", "PBE0", "B3LYP"].map((s) => [s, s]),
            "HF",
        );
        choose(
            basis,
            ["sto-3g", "6-31g*", "def2-svp"].map((s) => [s, s]),
            "6-31g*",
        );
        const hint = node("div", null, "error");
        const launch = button(t("按顺序计算", "Start batch"), () => start(rows, method.value, basis.value), "primary");
        launch.id = "start-batch";
        launch.disabled = true;
        body.append(
            node(
                "strong",
                batch.length + t(" 条输入，去重后 ", " selected, ") + rows.length + t(" 个体系", " unique systems"),
            ),
            node(
                "p",
                t(
                    "仅处理中性闭壳层。每个结构生成最多 8 个构象，用已收敛构象中力场能最低的一个。跳过手性未指明、开壳层或超限结构。",
                    "Neutral closed shells only. Up to eight conformers each, using the lowest converged force-field energy. Unspecified stereo, radicals and oversized structures are skipped.",
                ),
            ),
            add(
                node("div", null, "scroll"),
                table(
                    [t("分子", "Molecule"), "SMILES"],
                    rows.map((r) => [r.name, r.smiles]),
                ),
            ),
            add(
                node("div", null, "inline"),
                add(node("label", t("方法", "Method")), method),
                add(node("label", t("基组", "Basis")), basis),
            ),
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
        if (entries().length + rows.length > 16) {
            hint.textContent = t(
                "对照表最多 16 个体系，请先移除部分数据。",
                "Remove some datasets first. The table holds 16.",
            );
            return;
        }
        const status = await api("quantum/status");
        if (!status.configured) hint.textContent = t("批量模式需要安装 PySCF。", "Install PySCF to enable batches.");
        else launch.disabled = false;
    }
    return { review, cancel };
}
