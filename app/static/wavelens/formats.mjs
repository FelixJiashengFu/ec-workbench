// Strict readers for molecular single points. An unsupported basis can still yield
// an energy diagram. It must never turn into an invented 3D orbital.
import { BOHR, MAX_ATOMS, MAX_AO, atom, check, num, integer, words, finish } from "./model.mjs";
import { addShell } from "./gto.mjs";
import { readCube } from "./cube.mjs";
import { readWfx, readWfn } from "./aim.mjs";
import { readLog } from "./logs.mjs";

function section(text, key) {
    const marker = new RegExp("^\\s*\\[" + key + "\\]([^\\r\\n]*)", "im").exec(text);
    if (!marker) return null;
    const after = text.slice(marker.index + marker[0].length);
    const end = after.search(/^[ \t]*\[/m);
    return {
        hint: marker[1],
        rows: (end < 0 ? after : after.slice(0, end))
            .split(/\r?\n/)
            .map((s) => s.trim())
            .filter(Boolean),
    };
}

export function readMolden(text, name) {
    const a = section(text, "Atoms"),
        g = section(text, "GTO"),
        o = section(text, "MO");
    check(a && a.rows.length <= MAX_ATOMS && o, "Molden requires [Atoms] and [MO] · 文件不完整");
    const au = /\b(au|a\.u\.?|bohr)\b/i.test(a.hint);
    check(au || /ang/i.test(a.hint), "Unknown [Atoms] unit · 原子单位应为 AU 或 Angs");
    const m = { format: "Molden", name, shells: [], mos: [], atoms: [] };
    m.orca = /\borca_2mkl\b/i.test(section(text, "Title")?.rows.join(" ") || "");
    if (m.orca) m.meta = { program: "ORCA · orca_2mkl" };
    for (const row of a.rows) {
        const p = words(row);
        check(num(p[1]) === m.atoms.length + 1, "Molden atom numbers must be consecutive · 原子编号不连续");
        m.atoms.push(atom(p[2], p.slice(3, 6), au ? 1 : 1 / BOHR));
    }
    const sphericalD = /\[5d(?:7f|10f)?\]/i.test(text);
    const sphericalF = /\[(?:5d|(?:5d|6d)?7f)\]/i.test(text);
    if (g && !g.rows.some((row) => /^[ghi]\s/i.test(row))) {
        let center;
        for (let i = 0; i < g.rows.length; i++) {
            const fields = words(g.rows[i]);
            if (/^\d+$/.test(fields[0])) {
                center = m.atoms[integer(fields[0], 1, m.atoms.length, "GTO center") - 1].r;
                continue;
            }
            let type = fields[0].toLowerCase();
            if (type === "d" && sphericalD) type = "5d";
            if (type === "f" && sphericalF) type = "7f";
            const count = integer(fields[1], 1, 128, "GTO primitives");
            const rows = [];
            for (let j = 0; j < count; j++) rows.push(words(g.rows[++i]).map(num));
            addShell(m, center, type, rows);
        }
    } else m.warning = "Levels only · GTO s–f required · 缺少支持的 s–f 基组，仅分析能级";
    let mo = null,
        seen = new Set();
    function flush() {
        if (!mo) return;
        check(mo.occ != null && mo.energy != null, "Missing Ene / Occup · 缺少轨道能量或占据数");
        if (m.nao) check(seen.size > 0 && mo.coeff.some((x) => x !== 0), "Missing MO coefficients · 缺少轨道系数");
        m.mos.push(mo);
        check(m.mos.length <= MAX_AO * 2, "Too many MOs · 轨道数过多");
        mo = null;
        seen = new Set();
    }
    for (const line of o.rows) {
        const entry = line.match(/^(Sym|Ene|Spin|Occup)\s*=\s*(.+)$/i);
        if (entry) {
            const key = entry[1].toLowerCase(),
                value = entry[2].trim();
            if (key === "sym" || (key === "ene" && mo?.energy != null)) flush();
            mo ||= { spin: "α", coeff: m.nao ? new Float64Array(m.nao) : null };
            if (key === "ene") mo.energy = num(value);
            if (key === "spin") {
                check(/^(alpha|beta)$/i.test(value), "Unknown spin · 未知自旋");
                mo.spin = /^b/i.test(value) ? "β" : "α";
            }
            if (key === "occup") mo.occ = num(value);
        } else if (m.nao) {
            check(mo, "Unexpected MO coefficient · MO 顺序有误");
            const parts = words(line);
            const index = integer(parts[0], 1, m.nao, "AO index") - 1;
            check(!seen.has(index) && parts.length === 2, "Repeated or malformed MO coefficient · 轨道系数行有误");
            seen.add(index);
            mo.coeff[index] = num(parts[1]);
        }
    }
    flush();
    check(m.mos.length, "No molecular orbitals · 没有轨道");
    return finish(m);
}

function readFchk(text, name) {
    const rows = text.split(/\r?\n/);
    const data = new Map();
    const wanted = new Set([
        "number of atoms",
        "number of alpha electrons",
        "number of beta electrons",
        "charge",
        "multiplicity",
        "atomic numbers",
        "current cartesian coordinates",
        "nuclear charges",
        "number of basis functions",
        "shell types",
        "number of primitives per shell",
        "shell to atom map",
        "primitive exponents",
        "contraction coefficients",
        "p(s=p) contraction coefficients",
        "coordinates of each shell",
        "alpha orbital energies",
        "beta orbital energies",
        "alpha mo coefficients",
        "beta mo coefficients",
        "total energy",
        "scf energy",
        "dipole moment",
        "mulliken charges",
    ]);
    for (let i = 2; i < rows.length; ++i) {
        const parts = /^(.+?)\s+([IR])\s+(N=\s*)?([^\s]+)\s*$/.exec(rows[i]);
        if (!parts) continue;
        const key = parts[1].trim().toLowerCase();
        if (!wanted.has(key)) continue;
        if (!parts[3]) {
            data.set(key, num(parts[4]));
            continue;
        }
        const n = integer(parts[4], 0, MAX_AO ** 2, "FCHK block");
        const block = [];
        while (block.length < n) {
            check(++i < rows.length, "Short FCHK block · 文件被截断");
            for (const v of words(rows[i])) block.push(num(v));
        }
        check(block.length === n, "FCHK block size mismatch · 数组长度错误");
        data.set(key, block);
    }
    const get = (key) => data.get(key);
    const take = (key, n) => {
        const v = get(key);
        check(v?.length === n, "Invalid FCHK field · " + key);
        return v;
    };
    const n = integer(get("number of atoms"), 1, MAX_ATOMS, "Atoms");
    const z = take("atomic numbers", n),
        coords = take("current cartesian coordinates", 3 * n);
    const a = integer(get("number of alpha electrons"), 0, MAX_AO, "Alpha electrons");
    const b = integer(get("number of beta electrons"), 0, MAX_AO, "Beta electrons");
    const m = {
        name,
        format: "FCHK",
        atoms: z.map((v, i) => atom(v, coords.slice(3 * i, 3 * i + 3), 1, get("nuclear charges")?.[i])),
        mos: [],
        shells: [],
        meta: {
            charge: get("charge"),
            multiplicity: get("multiplicity"),
            electrons: a + b,
            energy: get("total energy") ?? get("scf energy"),
            method: rows[1]?.trim().replace(/\s+/g, " ").slice(0, 96),
        },
    };
    if (get("dipole moment")) m.meta.dipole = take("dipole moment", 3).map((x) => x * 2.541746473);
    if (get("mulliken charges")) m.meta.charges = take("mulliken charges", n).map((q) => [q, null]);
    const types = get("shell types");
    const labels = { 0: "s", 1: "p", "-1": "sp", 2: "d", "-2": "5d", 3: "f", "-3": "7f" };
    if (types?.length && types.every((t) => Object.hasOwn(labels, t))) {
        const counts = take("number of primitives per shell", types.length);
        const centers = take("shell to atom map", types.length);
        const shellCoords = get("coordinates of each shell") && take("coordinates of each shell", types.length * 3);
        const total = counts.reduce((sum, n) => sum + integer(n, 1, 128, "Primitives"), 0);
        const exps = take("primitive exponents", total),
            coeff = take("contraction coefficients", total);
        const sp = types.includes(-1) && take("p(s=p) contraction coefficients", total);
        let offset = 0;
        types.forEach((type, i) => {
            const r = shellCoords ? shellCoords.slice(i * 3, i * 3 + 3) : m.atoms[centers[i] - 1]?.r;
            const primitives = [];
            for (let k = 0; k < counts[i]; k++, offset++) primitives.push([exps[offset], coeff[offset], sp?.[offset]]);
            addShell(m, r, labels[type], primitives);
        });
        check(m.nao === get("number of basis functions"), "FCHK basis size mismatch · 基函数数目不符");
    }
    const separate = Boolean(get("beta orbital energies"));
    for (const spin of separate ? ["alpha", "beta"] : ["alpha"]) {
        const energies = get(spin + " orbital energies");
        check(
            energies?.length >= (spin === "alpha" ? a : b) && energies.length <= MAX_AO,
            "Invalid FCHK orbital energies · 轨道能量不完整",
        );
        const coeff =
            m.nao && get(spin + " mo coefficients") && take(spin + " mo coefficients", energies.length * m.nao);
        energies.forEach((energy, i) =>
            m.mos.push({
                energy,
                spin: spin === "alpha" ? "α" : "β",
                occ: separate ? +(i < (spin === "alpha" ? a : b)) : +(i < a) + +(i < b),
                coeff: coeff ? Float64Array.from(coeff.slice(i * m.nao, (i + 1) * m.nao)) : null,
            }),
        );
    }
    if (!finish(m).hasBasis) m.warning = "Levels only · requires s–f basis + coefficients · 仅能分析能级";
    return m;
}

export function readXYZ(text, name) {
    const rows = text.trim().split(/\r?\n/);
    const count = integer(rows[0], 1, MAX_ATOMS, "XYZ atoms");
    check(rows.length === count + 2, "Expected one XYZ frame with a comment line · 只接受含标题行的单帧 XYZ");
    return finish({
        name,
        format: "XYZ",
        atoms: rows.slice(2).map((row) => {
            const p = words(row);
            return atom(p[0], p.slice(1, 4), 1 / BOHR);
        }),
    });
}

function project(text, name) {
    const file = JSON.parse(text);
    check(
        file?.schema === "zao.wavelens/1" && typeof file.molden === "string" && file.converged === true,
        "Expected WaveLens result JSON · 请选择已收敛的 WaveLens 结果",
    );
    const m = readMolden(file.molden, String(file.name || name).slice(0, 128));
    const meta = {};
    for (const k of ["method", "program", "model", "basis", "geometry", "smiles", "convergence"]) {
        if (typeof file[k] === "string") meta[k] = file[k].slice(0, k === "smiles" ? 2048 : 200);
    }
    for (const k of ["charge", "multiplicity", "s2", "electrons", "energy"]) meta[k] = num(file[k]);
    for (const k of ["cycles", "max_cycle", "delta_e"]) {
        if (file[k] != null) meta[k] = num(file[k]);
    }
    check(Array.isArray(file.dipole) && file.dipole.length === 3, "Invalid dipole");
    meta.dipole = file.dipole.map(num);
    check(Array.isArray(file.charges) && file.charges.length === m.atoms.length, "Invalid charges");
    meta.charges = file.charges.map(([a, b]) => [num(a), num(b)]);
    check(Array.isArray(file.bonds) && file.bonds.length <= (MAX_ATOMS * MAX_ATOMS) / 2, "Invalid bond orders");
    meta.bonds = file.bonds.map(([i, j, v]) => [
        integer(i, 0, m.atoms.length - 1, "Bond"),
        integer(j, 0, m.atoms.length - 1, "Bond"),
        num(v),
    ]);
    m.format = "WaveLens";
    if (file.esp != null) {
        const { size, origin, steps, f32le } = file.esp;
        check(
            size === 40 &&
                origin?.length === 3 &&
                steps?.length === 3 &&
                steps.every((v) => num(v) > 0) &&
                typeof f32le === "string" &&
                f32le.length === Math.ceil((size ** 3 * 4) / 3) * 4,
            "Invalid ESP grid · 静电势网格损坏",
        );
        const bytes = Uint8Array.from(atob(f32le), (c) => c.charCodeAt(0));
        check(bytes.length === size ** 3 * 4, "Incomplete ESP grid · 静电势网格被截断");
        const view = new DataView(bytes.buffer);
        const values = Float64Array.from({ length: size ** 3 }, (_, i) => view.getFloat32(4 * i, true));
        check(values.every(Number.isFinite), "Invalid ESP samples · 静电势数值不合法");
        m.esp = {
            dims: [size, size, size],
            origin: origin.map(num),
            axes: steps.map((v, i) => [0, 1, 2].map((j) => (i === j ? num(v) : 0))),
            values,
            kind: "esp",
        };
    }
    m.meta = meta;
    return finish(m);
}

export function parseFile(text, filename = "untitled") {
    text = text.replace(/^\uFEFF/, "");
    if (/\.(cube|cub)$/i.test(filename)) return readCube(text, filename);
    if (/\.wfn$/i.test(filename)) return readWfn(text, filename);
    if (/\.wfx$/i.test(filename)) return readWfx(text, filename);
    if (/\.(out|log)$/i.test(filename)) return readLog(text, filename);
    if (/\.(fch|fchk)$/i.test(filename)) return readFchk(text, filename);
    if (/\.(molden(\.input)?|molde?n?|mld)$/i.test(filename) && /\[atoms\]/i.test(text))
        return readMolden(text, filename);
    if (/\.xyz$/i.test(filename)) return readXYZ(text, filename);
    if (/\.json$/i.test(filename)) return project(text, filename);
    if (/^\s*\[Molden Format\]/i.test(text)) return readMolden(text, filename);
    throw new Error("Cube · Molden · FCHK · WFN / WFX · ORCA / Gaussian · XYZ · WaveLens JSON");
}
