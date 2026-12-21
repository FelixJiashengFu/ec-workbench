import {
    $,
    t,
    node,
    field,
    button,
    add,
    scrollBox,
    choose,
    notice,
    modal,
    emit,
    fmt,
    download,
    csv,
    setBusy,
    saveShortcutPrefs,
    announceStatus,
} from "./ui.mjs";
import { EV, frontier, xyz, norm, symbols } from "./model.mjs";
import { title, method, table } from "./inspect.mjs";
import { savePicture } from "./viewer.mjs";
import { exportObj } from "./surface.mjs";

export function dialogs({
    active,
    other,
    entries,
    renderFile,
    nameStem,
    frame,
    shortcutsEnabled = () => true,
    onShortcutsToggle,
    trainHasData,
}) {
    function exportMenu() {
        const m = active(),
            current = frame();
        if (!m) return;
        const name = nameStem(),
            body = modal(t("导出分析", "Export analysis"));
        const choices = add(node("div", null, "rows"));
        const action = (label, desc, callback) => {
            choices.append(
                add(
                    button(label, async (e) => {
                        const b = e.currentTarget;
                        setBusy(b, true);
                        try {
                            await callback();
                            $("dialog").close();
                        } catch (e) {
                            notice(e.message);
                            $("dialog").close();
                        } finally {
                            setBusy(b, false);
                        }
                    }),
                    node("small", desc),
                ),
            );
        };
        if (current) action(t("当前视图", "Current view"), "PNG", () => savePicture(name));
        if (current?.grids.length) {
            const splitPair = current.req?.mode === "split" && current.grids.length > 1;
            if (splitPair) {
                const b = other();
                const fieldBName = $("field-b").selectedOptions[0]?.textContent || "B";
                const nameB = "ZAO-" + title(b) + "-split-" + fieldBName;
                action(t("场 A", "Field A"), "Gaussian CUBE", async () =>
                    download(name + ".cube", await renderFile("cube", 0)),
                );
                if (current.meshes[0]?.length)
                    action(t("等值面 A", "Surface A"), "OBJ / Å", () =>
                        download(name + ".obj", exportObj(current.meshes[0])),
                    );
                action(t("场 B", "Field B"), "Gaussian CUBE", async () =>
                    download(nameB + ".cube", await renderFile("cube", 1)),
                );
                if (current.meshes[1]?.length)
                    action(t("等值面 B", "Surface B"), "OBJ / Å", () =>
                        download(nameB + ".obj", exportObj(current.meshes[1])),
                    );
            } else {
                action(t("当前场", "Current field"), "Gaussian CUBE", async () =>
                    download(name + ".cube", await renderFile("cube", 0)),
                );
                if (current.meshes[0]?.length)
                    action(t("等值面", "Surface"), "OBJ / Å", () =>
                        download(name + ".obj", exportObj(current.meshes[0])),
                    );
            }
        }
        if (m.format === "WaveLens") {
            action(t("波函数 · 可用 Multiwfn 读取", "Wavefunction for Multiwfn"), "Molden", async () => {
                download(name + ".molden", JSON.parse(await m.blob.text()).molden);
            });
            action(t("完整单点结果 · 可重新导入", "Reopenable single point"), "WaveLens JSON", () =>
                download(name + ".json", m.blob),
            );
        } else action(t("原始输入", "Original input"), m.format, () => download(m.name, m.blob));
        if (m.atoms.length)
            action(t("分子坐标", "Coordinates"), "XYZ / Å", () => download(name + ".xyz", xyz(m.atoms, title(m))));
        if (m.mos.length)
            action(t("全部轨道与占据数", "Orbital energies & occupations"), "CSV", () =>
                csv(name + "-orbitals.csv", [
                    ["MO", "label", "spin", "occupation", "E_Eh", "E_eV"],
                    ...m.mos.map((o) => [
                        o.number,
                        o.label,
                        m.unrestricted ? o.spin : "shared",
                        o.occ,
                        o.energy,
                        o.energy * EV,
                    ]),
                ]),
            );
        const label = (i) => symbols[m.atoms[i].z] + (i + 1);
        if (m.meta.charges)
            action(t("原子电荷", "Atomic charges"), "CSV / e", () =>
                csv(name + "-charges.csv", [
                    ["atom", "Mulliken", "Lowdin"],
                    ...m.meta.charges.map((q, i) => [label(i), ...q]),
                ]),
            );
        if (m.meta.bonds)
            action(t("全部原子对键级", "All atom pairs"), "CSV", () =>
                csv(name + "-mayer.csv", [
                    ["atom_A", "atom_B", "Mayer"],
                    ...m.meta.bonds.map(([a, b, v]) => [label(a), label(b), v]),
                ]),
            );
        if (current)
            action(t("分析记录 · 参数与来源校验值", "Analysis record · settings & source hashes"), "JSON", () => {
                const source = (x) => ({ name: x.name, sha256: x.digest, metadata: x.meta });
                const { req, iso, grids, summaries, comparison, meshes } = current;
                const report = {
                    schema: "zao.wavelens.analysis/1",
                    systemA: source(m),
                    systemB: ["diff", "split", "map"].includes(req.mode) ? source(other()) : null,
                    fieldA: $("field-a").selectedOptions[0]?.textContent,
                    fieldB: $("field-b").selectedOptions[0]?.textContent,
                    parameters: {
                        ...req,
                        iso,
                        opacity: +$("opacity").value / 100,
                        mapLimit: +$("map-limit").value,
                        plane: $("plane").value,
                        layer1based: +$("layer").value + 1,
                    },
                    quadrature: "full-grid trapezoid, coordinates in bohr, centroids in angstrom",
                    grids: grids.map(({ dims, origin, axes, kind }) => ({ dims, origin, axes, kind })),
                    summaries,
                    comparison,
                    surfaces: meshes.map((group) =>
                        group.map(({ level, area, volume, clipped, faces }) => ({
                            level,
                            area_A2: area,
                            volume_A3: volume,
                            clipped,
                            triangles: faces.length / 3,
                        })),
                    ),
                    caveats: $("analysis-note").dataset.noteText || $("analysis-note").textContent,
                };
                download(name + "-analysis.json", JSON.stringify(report, null, 2), "application/json");
            });
        body.append(choices);
    }

    function send() {
        const m = active();
        if (!m?.meta.smiles) return;
        const body = modal(t("追加到 ZAO", "Append to ZAO"));
        body.append(
            node("strong", title(m) + " · " + m.meta.smiles),
            node(
                "p",
                t(
                    "只追加名称和 SMILES，不传轨道系数。请核对结构与电荷。",
                    "Append name and SMILES only. Review the molecular identity and charge.",
                ),
            ),
        );
        for (const [key, txt] of [
            ["encode", t("分子编码", "Encode")],
            ["pred", t("性质预测", "Predict")],
            ["scaffold", t("骨架划分", "Scaffold split")],
        ]) {
            body.append(
                button(txt, () => {
                    emit({ kind: "wl-append", target: key, molecules: [{ name: title(m), smiles: m.meta.smiles }] });
                    $("dialog").close();
                }),
            );
        }
    }

    function targets() {
        const body = modal(t("用量化结果作为回归目标", "Use calculated regression targets"));
        const property = node("select"),
            group = node("select");
        const options = [
            ["gap_eV", t("轨道能隙 / eV", "Orbital gap / eV")],
            ["HOMO_eV", "HOMO / eV"],
            ["LUMO_eV", "LUMO / eV"],
            ["dipole_D", "|μ| / D"],
        ];
        choose(property, options);
        const input = entries().filter((x) => x.meta.smiles && x.mos.length);
        const key = (m) => [method(m), "q=" + m.meta.charge, "M=" + m.meta.multiplicity].join(" · ");
        choose(
            group,
            [...new Set(input.map(key))].map((s) => [s, s]),
            key(active()),
        );
        const preview = scrollBox(null, t("回归目标预览表", "Regression target preview table")),
            info = node("p");
        let molecules = [];
        const confirmBox = node("div", null, "advisor warn");
        confirmBox.id = "targets-overwrite-confirm";
        confirmBox.setAttribute("role", "region");
        confirmBox.setAttribute(
            "aria-label",
            t("覆盖建模数据集确认", "Confirm training dataset overwrite"),
        );
        confirmBox.hidden = true;
        const confirmMessage = t(
            "建模面板中已有数据集。继续将用所选量化结果替换当前建模数据。",
            "Train already holds a dataset. Continuing will replace the current training dataset with the selected quantum results.",
        );
        const confirmSend = button(
            t("确认替换并载入", "Replace & load"),
            () => {
                emit({ kind: "wl-targets", targetCol: property.value, method: group.value, molecules });
                $("dialog").close();
            },
            "primary",
        );
        confirmSend.id = "targets-confirm-replace";
        const confirmCancel = button(t("取消", "Cancel"), () => {
            confirmBox.hidden = true;
            apply.hidden = false;
            apply.focus();
        });
        confirmCancel.id = "targets-cancel-replace";
        confirmBox.append(
            node("p", confirmMessage),
            add(node("div", null, "actions"), confirmSend, confirmCancel),
        );
        const apply = button(
            t("载入建模面板", "Load regression data"),
            () => {
                if (trainHasData?.()) {
                    confirmBox.hidden = false;
                    apply.hidden = true;
                    confirmSend.focus();
                    announceStatus(confirmMessage);
                    return;
                }
                emit({ kind: "wl-targets", targetCol: property.value, method: group.value, molecules });
                $("dialog").close();
            },
            "primary",
        );
        function update() {
            confirmBox.hidden = true;
            apply.hidden = false;
            molecules = [];
            const seen = new Set();
            for (const m of input) {
                if (key(m) !== group.value || seen.has(m.meta.smiles)) continue;
                const { h, l, gap } = frontier(m.mos);
                const target = {
                    gap_eV: gap,
                    HOMO_eV: h?.energy * EV,
                    LUMO_eV: l?.energy * EV,
                    dipole_D: m.meta.dipole && m.meta.charge === 0 ? norm(m.meta.dipole) : null,
                }[property.value];
                if (!Number.isFinite(target) || (m.unrestricted && property.value !== "dipole_D")) continue;
                molecules.push({ name: title(m), smiles: m.meta.smiles, target });
                seen.add(m.meta.smiles);
            }
            preview.replaceChildren(
                table(
                    [t("分子", "Molecule"), property.value],
                    molecules.map((x) => [x.name, fmt(x.target, 6)]),
                    { caption: t("回归目标预览", "Regression target preview") },
                ),
            );
            apply.disabled = molecules.length < 2;
            info.textContent =
                molecules.length +
                " / " +
                input.length +
                t(
                    " 条可用。仅保留相同设置下每种 SMILES 的首项。轨道目标限闭壳层，偶极矩限中性分子。至少两条才可传入，训练前还要通过 ZAO 预检。",
                    " usable. First row per SMILES with matching settings. Restricted orbital targets and neutral dipoles only. At least two are required for handoff. ZAO preflight still applies.",
                );
        }
        property.onchange = group.onchange = update;
        body.append(
            field(t("计算方法", "Method"), group),
            field(t("目标性质", "Target"), property),
            preview,
            info,
            node(
                "p",
                t(
                    "仅载入数据，不会自动开始训练。示例仅供练习。",
                    "Loads data without starting training. Examples are for practice only.",
                ),
            ),
            confirmBox,
            apply,
        );
        update();
    }

    function help() {
        const body = modal(t("读图与方法", "Reading the results"));
        const cards = [
            [
                "从文件开始",
                "Files",
                "拖放 Cube、Molden、FCHK、WFN、WFX、ORCA 或 Gaussian 输出、XYZ 或 WaveLens JSON。每份上限 128 MiB。含多条轨道的 Cube 可在场列表中切换。",
                "Drop Cube, Molden, FCHK, WFN, WFX, ORCA or Gaussian output, XYZ or WaveLens JSON files, up to 128 MiB each. Choose multi-orbital Cube channels in the field list.",
            ],
            [
                "三维与测量",
                "3D & measurement",
                "拖动旋转、滚轮缩放，聚焦视图后可用方向键、加减号和 Home。点选 A 图的 2、3 或 4 个原子，分别测量距离、键角或二面角。",
                "Drag or use arrow keys to rotate. Zoom with the wheel or +/−. Home resets. Pick 2–4 atoms in A for distance, angle or torsion.",
            ],
            [
                "快捷键",
                "Keyboard shortcuts",
                "按 [ 与 ] 在当前自旋通道中切换上一条 / 下一条轨道，H 与 L 跳转到 HOMO / LUMO，1–5 切换已启用的显示模式，A 自动适配等值面阈值。焦点位于输入框、下拉框或弹窗内时不触发。",
                "Press [ and ] to step orbitals in the active spin channel, H and L to jump to HOMO and LUMO, 1–5 to switch enabled display modes, and A to auto-fit the isovalue. Ignored inside inputs, selects, or open dialogs.",
            ],
            [
                "符号与单位",
                "Sign & units",
                "青色为正，橙色为负。轨道的整体符号可反转。原子轨道与系数重建 ψ，ρ = Σ nᵢ |ψᵢ|²。内部网格用 bohr，坐标和面积用 Å、Å²，能级用 eV。Cube 场的单位由原文件决定。",
                "Teal is positive, orange negative. A global orbital sign is arbitrary. ρ = Σ nᵢ |ψᵢ|². Internal grids use bohr, displayed lengths Å and energies eV. Check scalar units in your Cube source.",
            ],
            [
                "场对照",
                "Field comparison",
                "双窗选择 A、B，差分默认计算 |B|² − |A|²。也可选择 B − A。对齐仅在两条轨道重叠为负时翻转 B 的整体符号。两文件须共享物理坐标系。",
                "Compare A and B, then use |B|² − |A|² or B − A. Sign alignment flips B for negative orbital overlap. Inputs must share a coordinate frame.",
            ],
            [
                "表面与切片",
                "Surfaces & slices",
                "映射模式将 B 三线性采样到 A 的表面，蓝负红正。切片按网格基矢展开，颜色使用 asinh 拉伸，点击读出原始值。面积、体积来自网格三角化，积分使用完整网格梯形求积。",
                "Map samples B on the surface of A, blue negative and red positive. Slice along grid vectors with asinh contrast and click to read raw values. Surface geometry uses triangles, integrals use full-grid trapezoids.",
            ],
            [
                "方法来源",
                "Provenance",
                "参考 WaveCraft 的双相轨道与实空间工作流。浏览器独立解析和计算，不执行 Multiwfn 命令。单点结果可导出 Molden。",
                "Inspired by WaveCraft’s dual-phase and real-space tools. The browser works independently of Multiwfn. Export Molden for further analysis.",
            ],
        ];
        for (const [a, b, c, d] of cards) {
            body.append(node("h3", t(a, b)), node("p", t(c, d)));
            if (b === "Keyboard shortcuts") {
                const toggle = node("input");
                toggle.type = "checkbox";
                toggle.id = "shortcuts-enabled";
                toggle.checked = Boolean(shortcutsEnabled());
                toggle.onchange = () => {
                    const enabled = toggle.checked;
                    saveShortcutPrefs({ enabled });
                    onShortcutsToggle?.(enabled);
                    announceStatus(
                        enabled
                            ? t("已启用单字符快捷键。", "Single-character shortcuts enabled.")
                            : t("已禁用单字符快捷键。", "Single-character shortcuts disabled."),
                    );
                };
                body.append(field(t("启用单字符快捷键", "Enable single-character shortcuts"), toggle, { cls: "" }));
            }
        }
        body.append(button(t("选择示例", "Choose example"), () => $("examples").click(), "primary"));
    }
    return { exportMenu, send, targets, help };
}
