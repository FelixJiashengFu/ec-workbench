// AIM WFN / WFX use unnormalized Cartesian primitive Gaussians. Only the
// occupied subspace may be present. Never infer a LUMO or assume a missing spin.
import { atom, check, finish, num, integer, MAX_ATOMS, words } from "./model.mjs";

const LIMIT = 12000;
const powers = [
    "",
    "",
    "x",
    "y",
    "z",
    "xx",
    "yy",
    "zz",
    "xy",
    "xz",
    "yz",
    "xxx",
    "yyy",
    "zzz",
    "xxy",
    "xxz",
    "yyz",
    "xyy",
    "xzz",
    "yzz",
    "xyz",
    "xxxx",
    "yyyy",
    "zzzz",
    "xxxy",
    "xxxz",
    "xyyy",
    "yyyz",
    "xzzz",
    "yzzz",
    "xxyy",
    "xxzz",
    "yyzz",
    "xxyz",
    "xyyz",
    "xyzz",
];
function build(m, centers, types, exps) {
    check(
        centers.length === m.nao && types.length === m.nao && exps.length === m.nao,
        "Incomplete primitive table · 原始高斯表不完整",
    );
    m.shells = centers.map((k, i) => {
        const center = m.atoms[integer(k, 1, m.atoms.length, "Center") - 1].r;
        const poly = powers[integer(types[i], 1, 35, "Primitive type")];
        check(exps[i] > 0 && exps[i] < 1e11, "Invalid primitive exponent");
        return { center, poly, alpha: exps[i] };
    });
    m.primitive = true;
    const warn = (t) => (m.warning = [m.warning, t].filter(Boolean).join(" "));
    if (!m.mos.some((o) => o.occ <= 1e-7)) warn("Occupied space only · 文件未包含虚轨道");
    if (m.atoms.some((a) => a.q !== a.z)) warn("Effective charges · 使用有效核电荷，密度限显式轨道");
    return finish(m);
}
function coefficients(text, n) {
    const row = words(text);
    check(row.length === n, "Inconsistent primitive count · 展开系数数目不符");
    return Float64Array.from(row, num);
}
function size(nmo, nao) {
    check(nmo * nao <= 8e6, "Coefficient matrix too large · 系数矩阵过大");
}
export function readWfx(text, name) {
    const block = (label, optional = false) => {
        const open = "<" + label + ">",
            close = "</" + label + ">";
        const start = text.indexOf(open),
            end = text.indexOf(close, start + open.length);
        if (optional && start < 0) return "";
        check(start >= 0 && end > start, "WFX · " + label);
        return text.slice(start + open.length, end).trim();
    };
    const nat = integer(block("Number of Nuclei"), 1, MAX_ATOMS, "Nuclei");
    const n = integer(block("Number of Occupied Molecular Orbitals"), 1, 3200, "MO count");
    const nao = integer(block("Number of Primitives"), 1, LIMIT, "Primitive count");
    size(n, nao);
    const array = (label, len) => {
        const v = words(block(label));
        check(v.length === len, "WFX count · " + label);
        return v.map(num);
    };
    const z = array("Atomic Numbers", nat),
        coords = array("Nuclear Cartesian Coordinates", 3 * nat);
    const q = array("Nuclear Charges", nat);
    const m = {
        name,
        format: "WFX",
        nao,
        atoms: z.map((v, i) => atom(v, coords.slice(i * 3, i * 3 + 3), 1, q[i])),
        meta: {
            charge: num(block("Net Charge")),
            multiplicity: num(block("Electronic Spin Multiplicity")),
            electrons: num(block("Number of Electrons")),
        },
        mos: [],
    };
    const energy = block("Energy = T + Vne + Vee + Vnn", true);
    if (energy) m.meta.energy = num(energy);
    const occ = array("Molecular Orbital Occupation Numbers", n);
    const energies = array("Molecular Orbital Energies", n);
    const spins = block("Molecular Orbital Spin Types")
        .split(/\r?\n/)
        .map((s) => s.trim().replace(/\s+/g, " ").toLowerCase())
        .filter(Boolean);
    const rows = block("Molecular Orbital Primitive Coefficients").split(/<MO Number>\s*(\d+)\s*<\/MO Number>/i);
    check(rows.length === 2 * n + 1 && !rows[0].trim() && spins.length === n, "Invalid WFX orbital table · 轨道表错误");
    for (let i = 0; i < n; i++) {
        check(
            +rows[2 * i + 1] === i + 1 && ["alpha", "beta", "alpha and beta"].includes(spins[i]),
            "Unexpected MO number or spin · 编号或自旋有误",
        );
        m.mos.push({
            energy: energies[i],
            occ: occ[i],
            spin: spins[i] === "beta" ? "β" : "α",
            coeff: coefficients(rows[2 * i + 2], nao),
        });
    }
    if (text.includes("<Number of EDF Primitives>")) m.warning = "No EDF contribution · 密度不含 EDF 模型芯电子";
    return build(m, array("Primitive Centers", nao), array("Primitive Types", nao), array("Primitive Exponents", nao));
}
export function readWfn(text, name) {
    const rows = text.trim().split(/\r?\n/);
    const header = /(\d+)\s+MOL ORBITALS\s+(\d+)\s+PRIMITIVES\s+(\d+)\s+NUCLEI/i.exec(rows[1]);
    check(header, "WFN · invalid header");
    const n = integer(header[1], 1, 3200, "MO count");
    const nao = integer(header[2], 1, LIMIT, "Primitive count");
    const nat = integer(header[3], 1, MAX_ATOMS, "Nuclei");
    size(n, nao);
    const m = { name, format: "WFN", nao, atoms: [], mos: [], meta: {} };
    let i = 2;
    while (m.atoms.length < nat) {
        const match = rows[i++]?.match(/^\s*([A-Za-z]{1,2})[^(]*\([^)]*\)\s*(.*?)\s+CHARGE\s*=\s*(\S+)/i);
        check(match, "WFN · invalid nucleus");
        m.atoms.push(atom(match[1], words(match[2]), 1, match[3]));
    }
    function series(prefix) {
        const row = [];
        while (i < rows.length && prefix.test(rows[i])) row.push(...words(rows[i++].replace(prefix, "")).map(num));
        return row;
    }
    const centers = series(/^\s*CENT(?:RE|ER) ASSIGNMENTS\s*/i),
        types = series(/^\s*TYPE ASSIGNMENTS\s*/i);
    const exps = series(/^\s*EXPONENTS\s*/i);
    while (m.mos.length < n) {
        const line = rows[i++]?.match(/^\s*MO\s+\d+.*?OCC NO\s*=\s*(\S+).*?ORB\.\s*ENERGY\s*=\s*(\S+)/i);
        check(line, "WFN · invalid MO");
        const start = i;
        while (i < rows.length && !/^\s*(?:MO\s|END DATA)/i.test(rows[i])) i++;
        m.mos.push({
            spin: "α",
            occ: num(line[1]),
            energy: num(line[2]),
            coeff: coefficients(rows.slice(start, i).join(" "), nao),
        });
    }
    check(/^\s*END DATA/i.test(rows[i]), "Incomplete WFN · WFN 被截断");
    const energy = rows
        .slice(i + 1)
        .join(" ")
        .match(/ENERGY\s*=\s*(\S+)/i);
    if (energy) m.meta.energy = num(energy[1]);
    if (m.mos.some((o) => o.occ < 1.99))
        m.warning = "WFN has no explicit spin labels · 此 WFN 未标记自旋，按存储顺序显示";
    return build(m, centers, types, exps);
}
