import { BOHR, check, det, cross, difference, dot, norm } from "./model.mjs";
import { evaluator } from "./gto.mjs";

export function lattice(atoms, resolution = 64) {
    check([40, 64, 96, 128].includes(resolution), "Choose 40, 64, 96 or 128 samples");
    const bounds = [0, 1, 2].map((i) => {
        const points = atoms.map((a) => a.r[i]);
        return [Math.min(...points) - 5.5, Math.max(...points) + 5.5];
    });
    const widths = bounds.map(([a, b]) => b - a);
    const step = Math.max(...widths) / resolution;
    const dims = widths.map((w) => Math.max(8, Math.ceil(w / step / 2) * 2));
    // Even numbers of nodes avoid sampling a compact core exactly at the nuclear cusp.
    const origin = bounds.map(([a, b], i) => (a + b - (dims[i] - 1) * step) / 2);
    return {
        dims,
        origin,
        axes: [
            [step, 0, 0],
            [0, step, 0],
            [0, 0, step],
        ],
    };
}

export function position(g, i, j, k) {
    const [a, b, c] = g.axes;
    return g.origin.map((x, n) => x + i * a[n] + j * b[n] + k * c[n]);
}
export function offset(g, i, j, k) {
    return (i * g.dims[1] + j) * g.dims[2] + k;
}

function precomputedGrid(m, key) {
    if (key === "esp" && m.esp) return m.esp;
    if (m.grid) {
        const { axes, origin, dims, channels } = m.grid;
        const channel = channels[Number(key)];
        check(channel, "Missing grid channel · 缺少网格通道");
        return { axes, origin, dims, values: channel.values, kind: channel.name.startsWith("MO ") ? "mo" : "scalar" };
    }
    return null;
}

export function evaluate(m, key, resolution, report = () => {}) {
    const pre = precomputedGrid(m, key);
    if (pre) return pre;
    const g = lattice(m.atoms, resolution),
        [nx, ny, nz] = g.dims;
    const fn = evaluator(m, key);
    const [ox, oy, oz] = g.origin,
        step = g.axes[0][0];
    const values = new Float64Array(nx * ny * nz);
    let idx = 0;
    for (let i = 0; i < nx; i++) {
        if (!(i % 8)) report(i / nx);
        for (let j = 0; j < ny; j++) {
            for (let k = 0; k < nz; k++) {
                const v = fn(ox + i * step, oy + j * step, oz + k * step);
                check(Number.isFinite(v) && Math.abs(v) <= 1e60, "Numerical overflow · 场数值溢出");
                values[idx++] = v;
            }
        }
    }
    return { ...g, values, kind: ["rho", "spin"].includes(key) ? key : "mo" };
}

function cancelledError() {
    const err = new Error("Render cancelled · 已取消计算");
    err.cancelled = true;
    return err;
}

export async function evaluateAsync(
    m,
    key,
    resolution,
    { report = () => {}, cancelled = () => false, yieldTurn = () => new Promise((r) => setTimeout(r, 0)) } = {},
) {
    if (cancelled()) throw cancelledError();
    const pre = precomputedGrid(m, key);
    if (pre) return pre;
    const g = lattice(m.atoms, resolution),
        [nx, ny, nz] = g.dims;
    const fn = evaluator(m, key);
    const [ox, oy, oz] = g.origin,
        step = g.axes[0][0];
    const values = new Float64Array(nx * ny * nz);
    let idx = 0;
    for (let i = 0; i < nx; i++) {
        if (!(i % 8)) {
            if (i > 0) await yieldTurn();
            if (cancelled()) throw cancelledError();
            report(i / nx);
        }
        for (let j = 0; j < ny; j++) {
            for (let k = 0; k < nz; k++) {
                const v = fn(ox + i * step, oy + j * step, oz + k * step);
                check(Number.isFinite(v) && Math.abs(v) <= 1e60, "Numerical overflow · 场数值溢出");
                values[idx++] = v;
            }
        }
    }
    if (cancelled()) throw cancelledError();
    report(1);
    return { ...g, values, kind: ["rho", "spin"].includes(key) ? key : "mo" };
}

export class GridCache {
    constructor({ maxEntries = 12, maxBytes = 128 * 1024 * 1024 } = {}) {
        this.maxEntries = maxEntries;
        this.maxBytes = maxBytes;
        this.map = new Map();
        this.totalBytes = 0;
    }
    get size() {
        return this.map.size;
    }
    has(key) {
        return this.map.has(key);
    }
    get(key) {
        if (!this.map.has(key)) return undefined;
        const entry = this.map.get(key);
        this.map.delete(key);
        this.map.set(key, entry);
        return entry.grid;
    }
    set(key, moleculeId, grid) {
        const bytes = grid?.values?.byteLength || 0;
        if (this.map.has(key)) {
            this.totalBytes -= this.map.get(key).bytes;
            this.map.delete(key);
        }
        this.map.set(key, { moleculeId, grid, bytes });
        this.totalBytes += bytes;
        while ((this.map.size > this.maxEntries || this.totalBytes > this.maxBytes) && this.map.size > 1) {
            const oldestKey = this.map.keys().next().value;
            this.totalBytes -= this.map.get(oldestKey).bytes;
            this.map.delete(oldestKey);
        }
        return grid;
    }
    deleteMolecule(moleculeId) {
        for (const [key, entry] of this.map.entries()) {
            if (entry.moleculeId === moleculeId) {
                this.totalBytes -= entry.bytes;
                this.map.delete(key);
            }
        }
    }
    clear() {
        this.map.clear();
        this.totalBytes = 0;
    }
}

export function sampler(g) {
    const [a, b, c] = g.axes,
        inv = [cross(b, c), cross(c, a), cross(a, b)],
        d = det(g.axes);
    const [nx, ny, nz] = g.dims;
    return (r) => {
        const p = difference(r, g.origin);
        let [x, y, z] = inv.map((v) => dot(p, v) / d);
        if (x < -1e-6 || y < -1e-6 || z < -1e-6 || x > nx - 1 + 1e-6 || y > ny - 1 + 1e-6 || z > nz - 1 + 1e-6)
            return null;
        x = Math.max(0, Math.min(nx - 1, x));
        y = Math.max(0, Math.min(ny - 1, y));
        z = Math.max(0, Math.min(nz - 1, z));
        const i = Math.min(Math.floor(x), nx - 2),
            j = Math.min(Math.floor(y), ny - 2),
            k = Math.min(Math.floor(z), nz - 2);
        const u = x - i,
            v = y - j,
            w = z - k;
        const alongZ = (ix, iy) => (1 - w) * g.values[offset(g, ix, iy, k)] + w * g.values[offset(g, ix, iy, k + 1)];
        return (
            (1 - u) * ((1 - v) * alongZ(i, j) + v * alongZ(i, j + 1)) +
            u * ((1 - v) * alongZ(i + 1, j) + v * alongZ(i + 1, j + 1))
        );
    };
}

export function sameGrid(a, b) {
    return (
        a.dims.every((n, i) => n === b.dims[i]) &&
        norm(difference(a.origin, b.origin)) < 1e-7 &&
        a.axes.every((v, i) => norm(difference(v, b.axes[i])) * a.dims[i] < 1e-7)
    );
}
export function onGrid(a, b, allow) {
    if (sameGrid(a, b)) return b;
    check(
        allow,
        "Grid mismatch. Enable interpolation only for the same coordinate frame. · 网格不匹配，仅在坐标系一致时允许插值。",
    );
    const f = sampler(b),
        values = new Float64Array(a.values.length);
    const [nx, ny, nz] = a.dims;
    let n = 0;
    for (let i = 0; i < nx; i++)
        for (let j = 0; j < ny; j++)
            for (let k = 0; k < nz; k++) {
                const v = f(position(a, i, j, k));
                check(v !== null, "B does not cover grid A. No extrapolation. · B 未覆盖 A，已拒绝外推。");
                values[n++] = v;
            }
    return { ...a, values, kind: b.kind, resampled: true };
}

export async function onGridAsync(
    a,
    b,
    allow,
    { report = () => {}, cancelled = () => false, yieldTurn = () => new Promise((r) => setTimeout(r, 0)) } = {},
) {
    if (cancelled()) throw cancelledError();
    if (sameGrid(a, b)) {
        report(1);
        return b;
    }
    check(
        allow,
        "Grid mismatch. Enable interpolation only for the same coordinate frame. · 网格不匹配，仅在坐标系一致时允许插值。",
    );
    const f = sampler(b),
        values = new Float64Array(a.values.length);
    const [nx, ny, nz] = a.dims;
    let n = 0;
    for (let i = 0; i < nx; i++) {
        if (!(i % 8)) {
            if (i > 0) await yieldTurn();
            if (cancelled()) throw cancelledError();
            report(i / nx);
        }
        for (let j = 0; j < ny; j++) {
            for (let k = 0; k < nz; k++) {
                const v = f(position(a, i, j, k));
                check(v !== null, "B does not cover grid A. No extrapolation. · B 未覆盖 A，已拒绝外推。");
                values[n++] = v;
            }
        }
    }
    if (cancelled()) throw cancelledError();
    report(1);
    return { ...a, values, kind: b.kind, resampled: true };
}

// Tensor-product trapezoidal weights, including shear via |det A|. Applied to
// the full grid, independently of isovalue, display opacity or triangle count.
function quadrature(g, fn) {
    const [nx, ny, nz] = g.dims;
    const dv = Math.abs(det(g.axes));
    let n = 0;
    for (let i = 0; i < nx; i++) {
        const wi = i === 0 || i === nx - 1 ? 0.5 * dv : dv;
        for (let j = 0; j < ny; j++) {
            const wj = j === 0 || j === ny - 1 ? 0.5 * wi : wi;
            for (let k = 0; k < nz; k++) fn(n++, i, j, k, k === 0 || k === nz - 1 ? 0.5 * wj : wj, dv);
        }
    }
}

export function stats(g) {
    let min = Infinity,
        max = -Infinity,
        positive = 0,
        negative = 0,
        norm2 = 0,
        boundary = 0;
    const plus = [0, 0, 0],
        minus = [0, 0, 0];
    quadrature(g, (n, i, j, k, w, dv) => {
        const x = g.values[n],
            y = x * w;
        min = Math.min(min, x);
        max = Math.max(max, x);
        if (w < dv) boundary = Math.max(boundary, Math.abs(x));
        norm2 += x * y;
        if (x > 0) positive += y;
        if (x < 0) negative += y;
        const moment = x > 0 ? plus : minus;
        moment[0] += i * y;
        moment[1] += j * y;
        moment[2] += k * y;
    });
    const center = (moment, n) => position(g, ...moment.map((x) => x / n)).map((x) => x * BOHR);
    const gain = positive > 1e-12 ? center(plus, positive) : null;
    const loss = negative < -1e-12 ? center(minus, negative) : null;
    return {
        min,
        max,
        positive,
        negative,
        integral: positive + negative,
        norm2,
        boundary,
        gain,
        loss,
        separation: gain && loss ? norm(difference(gain, loss)) : null,
    };
}

export function pair(a, b) {
    check(sameGrid(a, b), "Grid mismatch · 网格不匹配");
    let aa = 0,
        bb = 0,
        ab = 0,
        abs = 0;
    quadrature(a, (i, _x, _y, _z, w) => {
        const x = a.values[i],
            y = b.values[i];
        aa += w * x * x;
        bb += w * y * y;
        ab += w * x * y;
        abs += w * Math.abs(x * y);
    });
    const normAB = Math.sqrt(aa) * Math.sqrt(bb);
    return { aa, bb, ab, cosine: normAB ? ab / normAB : null, absolute: normAB ? abs / normAB : null };
}

export function subtract(a, b, squared = false, align = false) {
    const overlap = pair(a, b);
    const sign = align && !squared && overlap.ab < 0 ? -1 : 1;
    const values = new Float64Array(a.values.length);
    for (let i = 0; i < values.length; i++) {
        const x = a.values[i],
            y = b.values[i];
        values[i] = squared ? y * y - x * x : sign * y - x;
    }
    return { ...a, values, kind: squared ? "transfer" : "delta", overlap, sign };
}
