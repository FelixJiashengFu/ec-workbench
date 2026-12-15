// Coordinates and grids are in Bohr internally. Energies are Hartree until display.
export const BOHR = 0.529177210903;
export const EV = 27.211386245988;
export const symbols = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn " +
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd " +
    "Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf " +
    "Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split(" ");
export const MAX_ATOMS = 2000;
export const MAX_POINTS = 8_000_000;
export const MAX_AO = 1600;
export const MAX_BYTES = 128 * 1024 * 1024;

export function check(condition, message) {
    if (!condition) throw new Error(message);
}
export function num(token) {
    const s = String(token).trim();
    check(
        /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?$/.test(s),
        "Invalid or missing number · 数据缺失或数值格式不合法",
    );
    const value = Number(s.replace(/[dD]/, "E"));
    check(Number.isFinite(value) && Math.abs(value) <= 1e60, "Non-finite or oversized value · 数值超出范围");
    return value;
}
export function integer(token, min, max, name) {
    const x = num(token);
    check(Number.isSafeInteger(x) && x >= min && x <= max, name + " · " + min + " … " + max);
    return x;
}
export const words = (s) => (s || "").trim().split(/\s+/);
export const norm = (v) => Math.hypot(...v);
export const difference = (a, b) => a.map((e, i) => e - b[i]);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];
export const det = ([a, b, c]) => dot(a, cross(b, c));
export function atom(z, coords, scale = 1, q = null) {
    if (/^[A-Za-z]+$/.test(z)) z = symbols.indexOf(z[0].toUpperCase() + z.slice(1).toLowerCase());
    const n = integer(z, 0, 118, "Atomic number");
    check(coords.length === 3, "Expected x y z · 坐标缺失");
    const r = coords.map((c) => num(c) * scale);
    check(norm(r) < 1e5, "Check coordinate units · 请检查坐标单位");
    return { z: n, r, q: q == null ? n : num(q) };
}
export function xyz(atoms, name = "WaveLens") {
    const lines = atoms.map((a) => [symbols[a.z], ...a.r.map((x) => (x * BOHR).toFixed(9))].join("   "));
    return [atoms.length, name.replace(/[\r\n]/g, " "), ...lines, ""].join("\n");
}
export function formula(atoms) {
    const counts = new Map();
    for (const { z } of atoms) counts.set(symbols[z], (counts.get(symbols[z]) || 0) + 1);
    const names = [...counts.keys()].sort();
    const order = counts.has("C") ? ["C", "H", ...names.filter((k) => k !== "C" && k !== "H")] : names;
    return order
        .filter((k) => counts.has(k))
        .map((k) => k + (counts.get(k) > 1 ? counts.get(k) : ""))
        .join("");
}
export function frontier(mos, spin = "α") {
    const subset = mos.filter((m) => m.spin === spin);
    const occupied = subset.filter((m) => m.occ > 1e-7).sort((a, b) => b.energy - a.energy || b.index - a.index);
    const virtual = subset.filter((m) => m.occ <= 1e-7).sort((a, b) => a.energy - b.energy || a.index - b.index);
    const [h] = occupied,
        [l] = virtual;
    return { occupied, virtual, h, l, gap: h && l ? (l.energy - h.energy) * EV : null };
}

export function finish(m) {
    m.mos ||= [];
    m.shells ||= [];
    m.meta ||= {};
    check(
        m.atoms.length <= MAX_ATOMS && (m.atoms.length > 0 || m.grid),
        "Missing or oversized geometry · 缺少几何或原子过多",
    );
    const count = { α: 0, β: 0 };
    for (const [i, mo] of m.mos.entries()) {
        check(
            Number.isFinite(mo.energy) && mo.occ >= 0 && mo.occ <= 2.00001 && mo.spin in count,
            "Invalid MO data · 轨道数据不完整",
        );
        mo.index = i;
        mo.number = ++count[mo.spin];
        mo.label = "MO " + mo.number;
    }
    m.unrestricted = count["β"] > 0;
    for (const spin of ["α", "β"]) {
        const { occupied, virtual } = frontier(m.mos, spin);
        for (const [set, label, sign] of [
            [occupied, "HOMO", "−"],
            [virtual, "LUMO", "+"],
        ]) {
            set.forEach((mo, i) => (mo.label = (m.unrestricted ? spin + " " : "") + label + (i ? sign + i : "")));
        }
    }
    m.hasBasis = Boolean(m.shells.length && m.mos.length && m.mos.every((o) => o.coeff?.length === m.nao));
    if (m.mos.length) {
        const occupation = m.mos.reduce((sum, mo) => sum + mo.occ, 0);
        if (m.meta.electrons == null) m.meta.electrons = occupation;
        m.complete = occupation > 0 && Math.abs(occupation - m.meta.electrons) < 1e-4;
    }
    return m;
}

// Structured-clone only metadata to the UI. Keep large arrays in the analysis worker.
export function describe(m) {
    const { name, format, atoms, hasBasis, complete, unrestricted, meta, warning, nao, digest } = m;
    const info = { name, format, atoms, hasBasis, complete, unrestricted, meta, warning, nao, digest };
    info.hasEsp = Boolean(m.esp);
    info.mos = m.mos.map(({ energy, spin, occ, label, index, number }) => ({
        energy,
        spin,
        occ,
        label,
        index,
        number,
    }));
    if (m.grid) {
        const { dims, origin, axes, channels, units } = m.grid;
        info.grid = { dims, origin, axes, units, channels: channels.map((c) => c.name) };
    }
    return info;
}
