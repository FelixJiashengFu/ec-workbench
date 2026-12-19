// Hehre, Stewart & Pople (1969). H–Ne STO-3G numerical parameters as
// tabulated by the EMSL Basis Set Exchange and PySCF 2.15.0 sto-3g.dat.
// No dependency on a server or Python. All integrals below use atomic units.
import { check, difference, norm } from "./model.mjs";

const exponents = [
    null,
    [[3.42525091, 0.62391373, 0.1688554]],
    [[6.36242139, 1.158923, 0.31364979]],
    [
        [16.119575, 2.9362007, 0.7946505],
        [0.6362897, 0.1478601, 0.0480887],
    ],
    [
        [30.167871, 5.4951153, 1.4871927],
        [1.3148331, 0.3055389, 0.0993707],
    ],
    [
        [48.791113, 8.8873622, 2.405267],
        [2.2369561, 0.5198205, 0.1690618],
    ],
    [
        [71.616837, 13.045096, 3.5305122],
        [2.9412494, 0.6834831, 0.2222899],
    ],
    [
        [99.106169, 18.052312, 4.8856602],
        [3.7804559, 0.8784966, 0.2857144],
    ],
    [
        [130.70932, 23.808861, 6.4436083],
        [5.0331513, 1.1695961, 0.380389],
    ],
    [
        [166.67913, 30.360812, 8.2168207],
        [6.4648032, 1.5022812, 0.4885885],
    ],
    [
        [207.01561, 37.708151, 10.205297],
        [8.2463151, 1.9162662, 0.6232293],
    ],
];
const core = [0.15432897, 0.53532814, 0.44463454];
const valenceS = [-0.09996723, 0.39951283, 0.70011547];
const valenceP = [0.15591627, 0.60768372, 0.39195739];

export function sto3g(atoms) {
    const shells = [],
        aos = [];
    function shell(atom, alpha, coeff, p, occ) {
        let square = 0;
        for (let i = 0; i < 3; i++)
            for (let j = 0; j < 3; j++)
                square +=
                    coeff[i] *
                    coeff[j] *
                    ((2 * Math.sqrt(alpha[i] * alpha[j])) / (alpha[i] + alpha[j])) ** (p ? 2.5 : 1.5);
        const normalized = coeff.map((c) => c / Math.sqrt(square));
        shells.push({ atom, alpha, coeff: normalized, kind: p ? "p" : "s" });
        const weight = alpha.map((a, i) => normalized[i] * ((2 * a) / Math.PI) ** 0.75 * (p ? Math.sqrt(4 * a) : 1));
        for (const axis of p ? [0, 1, 2] : [-1]) aos.push({ alpha, weight, atom, r: atoms[atom].r, axis, occ });
    }
    atoms.forEach(({ z }, i) => {
        check(z >= 1 && z <= 10, "Browser RHF supports H–Ne · 浏览器 RHF 仅支持 H 到 Ne");
        const [inner, outer] = exponents[z];
        shell(i, inner, core, false, Math.min(z, 2));
        if (outer) {
            shell(i, outer, valenceS, false, Math.min(z - 2, 2));
            shell(i, outer, valenceP, true, Math.max(0, z - 4) / 3);
        }
    });
    check(aos.length <= 36, "Limit: 36 STO-3G functions · 浏览器最多 36 个基函数");
    return { shells, aos };
}

// F_m(T) = integral_0^1 t^(2m) exp(-T t²) dt. Positive series for the
// highest order then downward recursion. At T ≥ 36 the missing tail at m=0
// is below f64 precision and upward recursion is well conditioned.
const f = new Float64Array(5);
export function boys(T, m) {
    const e = Math.exp(-T);
    if (T >= 36) {
        f[0] = 0.5 * Math.sqrt(Math.PI / T);
        for (let k = 1; k <= m; k++) f[k] = ((2 * k - 1) * f[k - 1] - e) / (2 * T);
    } else {
        let term = 1 / (2 * m + 1),
            sum = term;
        for (let n = 1; n < 140; n++) {
            term *= (2 * T) / (2 * m + 2 * n + 1);
            sum += term;
            if (term <= sum * 2e-16) break;
        }
        f[m] = e * sum;
        for (let k = m; k > 0; k--) f[k - 1] = (2 * T * f[k] + e) / (2 * k - 1);
    }
    return f;
}

// Canonical 3D Hermite indices (t, u, v) for total order L = t + u + v <= 4.
// L=0: 0 (1); L=1: 1..3 (3); L=2: 4..9 (6); L=3: 10..19 (10); L=4: 20..34 (15).
const HERMITE_TUV = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [0, 2, 0],
    [0, 0, 2],
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 1],
    [3, 0, 0],
    [0, 3, 0],
    [0, 0, 3],
    [2, 1, 0],
    [2, 0, 1],
    [1, 2, 0],
    [0, 2, 1],
    [1, 0, 2],
    [0, 1, 2],
    [1, 1, 1],
    [4, 0, 0],
    [0, 4, 0],
    [0, 0, 4],
    [3, 1, 0],
    [3, 0, 1],
    [1, 3, 0],
    [0, 3, 1],
    [1, 0, 3],
    [0, 1, 3],
    [2, 2, 0],
    [2, 0, 2],
    [0, 2, 2],
    [2, 1, 1],
    [1, 2, 1],
    [1, 1, 2],
];

// Addition table mapping bra Hermite index t (0..9) + ket Hermite index u (0..9) -> R index (0..34).
const H_ADD = new Uint8Array(100);
{
    const lookup = new Map(HERMITE_TUV.map(([t, u, v], idx) => [t + 5 * u + 25 * v, idx]));
    for (let i = 0; i < 10; i++) {
        const [ti, ui, vi] = HERMITE_TUV[i];
        for (let j = 0; j < 10; j++) {
            const [tj, uj, vj] = HERMITE_TUV[j];
            H_ADD[i * 10 + j] = lookup.get(ti + tj + 5 * (ui + uj) + 25 * (vi + vj));
        }
    }
}

// Hermite index for mixed p_u p_v (u !== v): (0,1)->7, (0,2)->8, (1,2)->9.
const PAIR_H = new Uint8Array([4, 7, 8, 7, 5, 9, 8, 9, 6]);
const NH_FOR_L = new Uint8Array([1, 4, 10]);

const PRIM_CUTOFF = 1e-12;
const SCHWARZ_CUTOFF = 1e-12;
const TWO_OVER_SQRT_PI = 2 / Math.sqrt(Math.PI);

// Reusable scratch buffers for shell-quartet evaluation (zero allocations in hot loops).
const R_BUF = new Float64Array(35);
const G_BUF = new Float64Array(10 * 16);
const BLOCK_BUF = new Float64Array(16 * 16);

// Evaluate scaled Hermite Coulomb integrals R_{t,u,v}(rho, x, y, z) for t+u+v <= l
// in a single radial/Boys pass.
function fillR(rho, x, y, z, l) {
    boys(rho * (x * x + y * y + z * z), l);
    const scale = TWO_OVER_SQRT_PI * Math.sqrt(rho);
    const f0 = f[0] * scale;
    R_BUF[0] = f0;
    if (l === 0) return;

    const m2r = -2 * rho;
    const f1 = f[1] * scale * m2r;
    R_BUF[1] = x * f1;
    R_BUF[2] = y * f1;
    R_BUF[3] = z * f1;
    if (l === 1) return;

    const x2 = x * x,
        y2 = y * y,
        z2 = z * z;
    const xy = x * y,
        xz = x * z,
        yz = y * z;
    const f2 = f[2] * scale * m2r * m2r;
    R_BUF[4] = x2 * f2 + f1;
    R_BUF[5] = y2 * f2 + f1;
    R_BUF[6] = z2 * f2 + f1;
    R_BUF[7] = xy * f2;
    R_BUF[8] = xz * f2;
    R_BUF[9] = yz * f2;
    if (l === 2) return;

    const f3 = f[3] * scale * m2r * m2r * m2r;
    R_BUF[10] = x * (x2 * f3 + 3 * f2);
    R_BUF[11] = y * (y2 * f3 + 3 * f2);
    R_BUF[12] = z * (z2 * f3 + 3 * f2);
    R_BUF[13] = y * (x2 * f3 + f2);
    R_BUF[14] = z * (x2 * f3 + f2);
    R_BUF[15] = x * (y2 * f3 + f2);
    R_BUF[16] = z * (y2 * f3 + f2);
    R_BUF[17] = x * (z2 * f3 + f2);
    R_BUF[18] = y * (z2 * f3 + f2);
    R_BUF[19] = x * yz * f3;
    if (l === 3) return;

    const f4 = f[4] * scale * m2r * m2r * m2r * m2r;
    R_BUF[20] = x2 * (x2 * f4 + 6 * f3) + 3 * f2;
    R_BUF[21] = y2 * (y2 * f4 + 6 * f3) + 3 * f2;
    R_BUF[22] = z2 * (z2 * f4 + 6 * f3) + 3 * f2;
    R_BUF[23] = xy * (x2 * f4 + 3 * f3);
    R_BUF[24] = xz * (x2 * f4 + 3 * f3);
    R_BUF[25] = xy * (y2 * f4 + 3 * f3);
    R_BUF[26] = yz * (y2 * f4 + 3 * f3);
    R_BUF[27] = xz * (z2 * f4 + 3 * f3);
    R_BUF[28] = yz * (z2 * f4 + 3 * f3);
    R_BUF[29] = x2 * y2 * f4 + (x2 + y2) * f3 + f2;
    R_BUF[30] = x2 * z2 * f4 + (x2 + z2) * f3 + f2;
    R_BUF[31] = y2 * z2 * f4 + (y2 + z2) * f3 + f2;
    R_BUF[32] = yz * (x2 * f4 + f3);
    R_BUF[33] = xz * (y2 * f4 + f3);
    R_BUF[34] = xy * (z2 * f4 + f3);
}

function sameAlpha(a, b) {
    if (a === b) return true;
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
}

function sameCenter(a, b) {
    return a === b || (a[0] === b[0] && a[1] === b[1] && a[2] === b[2]);
}

// Group contracted STO-3G AOs sharing center and exponents into s, p, or shared-exponent sp shells.
function groupShells(aos) {
    const shells = [];
    for (let idx = 0; idx < aos.length; idx++) {
        const ao = aos[idx];
        let target = null;
        for (let s = shells.length - 1; s >= 0; s--) {
            const sh = shells[s];
            if (sh.atom === ao.atom && sameCenter(sh.r, ao.r) && sameAlpha(sh.alpha, ao.alpha)) {
                target = sh;
                break;
            }
        }
        if (!target) {
            target = {
                atom: ao.atom,
                r: ao.r,
                alpha: Float64Array.from(ao.alpha),
                aoIndices: [],
                axes: [],
                weights: [],
                lMax: 0,
            };
            shells.push(target);
        }
        target.aoIndices.push(idx);
        target.axes.push(ao.axis);
        target.weights.push(Float64Array.from(ao.weight));
        if (ao.axis >= 0) target.lMax = 1;
    }
    return shells.map((sh) => {
        const nPrim = sh.alpha.length;
        const nAO = sh.aoIndices.length;
        const maxPrimWeight = new Float64Array(nPrim);
        for (let k = 0; k < nPrim; k++) {
            let mw = 0;
            for (let a = 0; a < nAO; a++) {
                const w = Math.abs(sh.weights[a][k]);
                if (w > mw) mw = w;
            }
            maxPrimWeight[k] = mw;
        }
        const hasS = sh.axes.some((ax) => ax < 0);
        const hasP = sh.lMax > 0;
        return {
            atom: sh.atom,
            r: sh.r,
            alpha: sh.alpha,
            nPrim,
            nAO,
            lMax: sh.lMax,
            kind: hasS && hasP ? "sp" : hasP ? "p" : "s",
            aoIndices: Int32Array.from(sh.aoIndices),
            axes: Int8Array.from(sh.axes),
            weights: sh.weights,
            maxPrimWeight,
        };
    });
}

// Compute exact one-electron overlap, kinetic, nuclear attraction and dipole integrals
// for a single AO primitive pair (a, b, i, j).
function oneElectronPrimitive(a, b, i, j, nuclei) {
    const ai = a.alpha[i],
        bj = b.alpha[j],
        p = ai + bj,
        h = 0.5 / p;
    const dx = a.r[0] - b.r[0],
        dy = a.r[1] - b.r[1],
        dz = a.r[2] - b.r[2];
    const px = b.r[0] + (ai / p) * dx,
        py = b.r[1] + (ai / p) * dy,
        pz = b.r[2] + (ai / p) * dz;
    const K = Math.exp(((-ai * bj) / p) * (dx * dx + dy * dy + dz * dz));
    const w = a.weight[i] * b.weight[j] * (Math.PI / p) ** 1.5 * K;
    if (Math.abs(w) < 1e-16) return null;
    const u = a.axis,
        v = b.axis,
        l = +(u >= 0) + +(v >= 0);
    const P = [px, py, pz];
    const X = u >= 0 ? P[u] - a.r[u] : 0,
        Y = v >= 0 ? P[v] - b.r[v] : 0;

    let nTerms = 0;
    const codes = [0, 0, 0, 0];
    const vals = [0, 0, 0, 0];
    if (l === 0) {
        codes[0] = 0;
        vals[0] = w;
        nTerms = 1;
    } else if (l === 1) {
        const ax = u >= 0 ? u : v;
        codes[0] = 0;
        vals[0] = (u >= 0 ? X : Y) * w;
        codes[1] = 1 + ax;
        vals[1] = h * w;
        nTerms = 2;
    } else if (u === v) {
        codes[0] = 0;
        vals[0] = (X * Y + h) * w;
        codes[1] = 1 + u;
        vals[1] = (X + Y) * h * w;
        codes[2] = 4 + u;
        vals[2] = h * h * w;
        nTerms = 3;
    } else {
        codes[0] = 0;
        vals[0] = X * Y * w;
        codes[1] = 1 + u;
        vals[1] = Y * h * w;
        codes[2] = 1 + v;
        vals[2] = X * h * w;
        codes[3] = PAIR_H[u * 3 + v];
        vals[3] = h * h * w;
        nTerms = 4;
    }

    const s = vals[0];
    const dipX = px * s + (codes[1] === 1 ? vals[1] : 0) + (codes[2] === 1 ? vals[2] : 0);
    const dipY = py * s + (codes[1] === 2 ? vals[1] : 0) + (codes[2] === 2 ? vals[2] : 0);
    const dipZ = pz * s + (codes[1] === 3 ? vals[1] : 0) + (codes[2] === 3 ? vals[2] : 0);

    // Kinetic integral: Laplacian on b. For s,p shells there is no l−2 term.
    let ov0, ov1, ov2, ra0, ra1, ra2;
    for (let k = 0; k < 3; k++) {
        const A = P[k] - a.r[k],
            B = P[k] - b.r[k];
        const m0 = 1,
            m1 = B,
            m2 = B * B + h,
            m3 = B * B * B + 3 * B * h;
        const power = v === k ? 1 : 0;
        const ov = (u === k ? A : 1) * (power ? m1 : m0) + (u === k && power ? h : 0);
        const ra = (u === k ? A : 1) * (power ? m3 : m2) + (u === k ? h * (power ? 3 * m2 : 2 * m1) : 0);
        if (k === 0) {
            ov0 = ov;
            ra0 = ra;
        } else if (k === 1) {
            ov1 = ov;
            ra1 = ra;
        } else {
            ov2 = ov;
            ra2 = ra;
        }
    }
    const higher = ra0 * ov1 * ov2 + ra1 * ov2 * ov0 + ra2 * ov0 * ov1;
    let core = bj * (v >= 0 ? 5 : 3) * s - 2 * bj * bj * w * higher;
    for (let aIdx = 0; aIdx < nuclei.length; aIdx++) {
        const atom = nuclei[aIdx];
        fillR(p, px - atom.r[0], py - atom.r[1], pz - atom.r[2], l);
        let nuc = 0;
        for (let t = 0; t < nTerms; t++) nuc += vals[t] * R_BUF[codes[t]];
        core -= atom.z * nuc;
    }
    return { s, core, dipX, dipY, dipZ };
}

// Precompute flat typed-array Gaussian product and Hermite expansion tables for a shell pair (A, B).
function buildShellPair(shA, shB, sameShell, n) {
    const nA = shA.nAO,
        nB = shB.nAO;
    const nAOPairs = sameShell ? (nA * (nA + 1)) / 2 : nA * nB;
    const aoIJ = new Int32Array(nAOPairs);
    const aoJI = new Int32Array(nAOPairs);
    const compA = new Uint8Array(nAOPairs);
    const compB = new Uint8Array(nAOPairs);
    const nTerms = new Uint8Array(nAOPairs);
    const termH = new Uint8Array(nAOPairs * 4);

    let m = 0;
    for (let a = 0; a < nA; a++) {
        const bMax = sameShell ? a + 1 : nB;
        const idxA = shA.aoIndices[a];
        const u = shA.axes[a];
        for (let b = 0; b < bMax; b++) {
            const idxB = shB.aoIndices[b];
            const v = shB.axes[b];
            aoIJ[m] = idxA * n + idxB;
            aoJI[m] = idxB * n + idxA;
            compA[m] = a;
            compB[m] = b;
            const base = m * 4;
            if (u < 0 && v < 0) {
                nTerms[m] = 1;
                termH[base] = 0;
            } else if (u >= 0 && v < 0) {
                nTerms[m] = 2;
                termH[base] = 0;
                termH[base + 1] = 1 + u;
            } else if (u < 0 && v >= 0) {
                nTerms[m] = 2;
                termH[base] = 0;
                termH[base + 1] = 1 + v;
            } else if (u === v) {
                nTerms[m] = 3;
                termH[base] = 0;
                termH[base + 1] = 1 + u;
                termH[base + 2] = 4 + u;
            } else {
                nTerms[m] = 4;
                termH[base] = 0;
                termH[base + 1] = 1 + u;
                termH[base + 2] = 1 + v;
                termH[base + 3] = PAIR_H[u * 3 + v];
            }
            m++;
        }
    }

    const rA = shA.r,
        rB = shB.r;
    const dx = rA[0] - rB[0],
        dy = rA[1] - rB[1],
        dz = rA[2] - rB[2];
    const dist2 = dx * dx + dy * dy + dz * dz;
    const maxPrims = shA.nPrim * shB.nPrim;

    const pArr = new Float64Array(maxPrims);
    const pxArr = new Float64Array(maxPrims);
    const pyArr = new Float64Array(maxPrims);
    const pzArr = new Float64Array(maxPrims);
    const braC = new Float64Array(maxPrims * nAOPairs * 4);
    const ketC = new Float64Array(maxPrims * nAOPairs * 4);

    let nPrim = 0;
    for (let i = 0; i < shA.nPrim; i++) {
        const ai = shA.alpha[i];
        const mwA = shA.maxPrimWeight[i];
        for (let j = 0; j < shB.nPrim; j++) {
            const bj = shB.alpha[j];
            const p = ai + bj;
            const K = Math.exp(((-ai * bj) / p) * dist2);
            const pref = (Math.PI / p) ** 1.5 * K;
            if (K < PRIM_CUTOFF || mwA * shB.maxPrimWeight[j] * pref < PRIM_CUTOFF) continue;

            const h = 0.5 / p;
            const hh = h * h;
            const frac = ai / p;
            const px = rB[0] + frac * dx,
                py = rB[1] + frac * dy,
                pz = rB[2] + frac * dz;
            const pa0 = px - rA[0],
                pa1 = py - rA[1],
                pa2 = pz - rA[2];
            const pb0 = px - rB[0],
                pb1 = py - rB[1],
                pb2 = pz - rB[2];

            pArr[nPrim] = p;
            pxArr[nPrim] = px;
            pyArr[nPrim] = py;
            pzArr[nPrim] = pz;

            const pOffset = nPrim * nAOPairs * 4;
            for (let k = 0; k < nAOPairs; k++) {
                const a = compA[k],
                    b = compB[k];
                const u = shA.axes[a],
                    v = shB.axes[b];
                const w = shA.weights[a][i] * shB.weights[b][j] * pref;
                const off = pOffset + k * 4;
                if (u < 0 && v < 0) {
                    braC[off] = w;
                    ketC[off] = w;
                } else if (u >= 0 && v < 0) {
                    const X = u === 0 ? pa0 : u === 1 ? pa1 : pa2;
                    const c0 = X * w,
                        c1 = h * w;
                    braC[off] = c0;
                    braC[off + 1] = c1;
                    ketC[off] = c0;
                    ketC[off + 1] = -c1;
                } else if (u < 0 && v >= 0) {
                    const Y = v === 0 ? pb0 : v === 1 ? pb1 : pb2;
                    const c0 = Y * w,
                        c1 = h * w;
                    braC[off] = c0;
                    braC[off + 1] = c1;
                    ketC[off] = c0;
                    ketC[off + 1] = -c1;
                } else if (u === v) {
                    const X = u === 0 ? pa0 : u === 1 ? pa1 : pa2;
                    const Y = v === 0 ? pb0 : v === 1 ? pb1 : pb2;
                    const c0 = (X * Y + h) * w,
                        c1 = (X + Y) * h * w,
                        c2 = hh * w;
                    braC[off] = c0;
                    braC[off + 1] = c1;
                    braC[off + 2] = c2;
                    ketC[off] = c0;
                    ketC[off + 1] = -c1;
                    ketC[off + 2] = c2;
                } else {
                    const X = u === 0 ? pa0 : u === 1 ? pa1 : pa2;
                    const Y = v === 0 ? pb0 : v === 1 ? pb1 : pb2;
                    const c0 = X * Y * w,
                        c1 = Y * h * w,
                        c2 = X * h * w,
                        c3 = hh * w;
                    braC[off] = c0;
                    braC[off + 1] = c1;
                    braC[off + 2] = c2;
                    braC[off + 3] = c3;
                    ketC[off] = c0;
                    ketC[off + 1] = -c1;
                    ketC[off + 2] = -c2;
                    ketC[off + 3] = c3;
                }
            }
            nPrim++;
        }
    }

    const L = shA.lMax + shB.lMax;
    return {
        L,
        nH: NH_FOR_L[L],
        nAOPairs,
        nPrim,
        aoIJ,
        aoJI,
        nTerms,
        termH,
        p: pArr.subarray(0, nPrim),
        px: pxArr.subarray(0, nPrim),
        py: pyArr.subarray(0, nPrim),
        pz: pzArr.subarray(0, nPrim),
        braC: braC.subarray(0, nPrim * nAOPairs * 4),
        ketC: ketC.subarray(0, nPrim * nAOPairs * 4),
    };
}

// Evaluate all AO-quartet integrals for a shell quartet (AB | CD) into BLOCK_BUF
// using McMurchie-Davidson two-step Hermite contraction.
function evalShellQuartet(ab, cd) {
    const nBra = ab.nAOPairs,
        nKet = cd.nAOPairs;
    const total = nBra * nKet;
    BLOCK_BUF.fill(0, 0, total);

    const nPrimA = ab.nPrim,
        nPrimB = cd.nPrim;
    const pA = ab.p,
        pxA = ab.px,
        pyA = ab.py,
        pzA = ab.pz;
    const pB = cd.p,
        pxB = cd.px,
        pyB = cd.py,
        pzB = cd.pz;
    const braC = ab.braC,
        ketC = cd.ketC;

    // Fast path for (ss | ss) shell quartets.
    if (ab.L === 0 && cd.L === 0 && nBra === 1 && nKet === 1) {
        let sum = 0;
        for (let i = 0; i < nPrimA; i++) {
            const pa = pA[i],
                xa = pxA[i],
                ya = pyA[i],
                za = pzA[i];
            const ca = braC[i * 4];
            for (let j = 0; j < nPrimB; j++) {
                const pb = pB[j];
                const rho = (pa * pb) / (pa + pb);
                const dx = xa - pxB[j],
                    dy = ya - pyB[j],
                    dz = za - pzB[j];
                boys(rho * (dx * dx + dy * dy + dz * dz), 0);
                sum += TWO_OVER_SQRT_PI * Math.sqrt(rho) * f[0] * ca * ketC[j * 4];
            }
        }
        BLOCK_BUF[0] = sum;
        return;
    }

    const Ltot = ab.L + cd.L;
    const nHBra = ab.nH;
    const nTermsA = ab.nTerms,
        termHA = ab.termH;
    const nTermsB = cd.nTerms,
        termHB = cd.termH;
    const strideA = nBra * 4,
        strideB = nKet * 4;

    for (let i = 0; i < nPrimA; i++) {
        const pa = pA[i],
            xa = pxA[i],
            ya = pyA[i],
            za = pzA[i];
        const offA = i * strideA;
        for (let j = 0; j < nPrimB; j++) {
            const pb = pB[j];
            const rho = (pa * pb) / (pa + pb);
            fillR(rho, xa - pxB[j], ya - pyB[j], za - pzB[j], Ltot);

            // Step 1: contract ket AO pairs against R into G_BUF[t * nKet + k].
            // Note: termHB[k * 4] is always 0, so H_ADD[t * 10 + 0] === t.
            const offB = j * strideB;
            for (let k = 0; k < nKet; k++) {
                const kb = k * 4;
                const kc = offB + kb;
                const nt = nTermsB[k];
                const c0 = ketC[kc];
                if (nt === 1) {
                    for (let t = 0; t < nHBra; t++) G_BUF[t * nKet + k] = c0 * R_BUF[t];
                } else if (nt === 2) {
                    const c1 = ketC[kc + 1],
                        h1 = termHB[kb + 1];
                    for (let t = 0; t < nHBra; t++)
                        G_BUF[t * nKet + k] = c0 * R_BUF[t] + c1 * R_BUF[H_ADD[t * 10 + h1]];
                } else if (nt === 3) {
                    const c1 = ketC[kc + 1],
                        h1 = termHB[kb + 1];
                    const c2 = ketC[kc + 2],
                        h2 = termHB[kb + 2];
                    for (let t = 0; t < nHBra; t++) {
                        const t10 = t * 10;
                        G_BUF[t * nKet + k] =
                            c0 * R_BUF[t] + c1 * R_BUF[H_ADD[t10 + h1]] + c2 * R_BUF[H_ADD[t10 + h2]];
                    }
                } else {
                    const c1 = ketC[kc + 1],
                        h1 = termHB[kb + 1];
                    const c2 = ketC[kc + 2],
                        h2 = termHB[kb + 2];
                    const c3 = ketC[kc + 3],
                        h3 = termHB[kb + 3];
                    for (let t = 0; t < nHBra; t++) {
                        const t10 = t * 10;
                        G_BUF[t * nKet + k] =
                            c0 * R_BUF[t] +
                            c1 * R_BUF[H_ADD[t10 + h1]] +
                            c2 * R_BUF[H_ADD[t10 + h2]] +
                            c3 * R_BUF[H_ADD[t10 + h3]];
                    }
                }
            }

            // Step 2: contract bra AO pairs against G_BUF into BLOCK_BUF[b * nKet + k].
            for (let b = 0; b < nBra; b++) {
                const bb = b * 4;
                const bc = offA + bb;
                const nt = nTermsA[b];
                const bRow = b * nKet;
                const c0 = braC[bc],
                    g0 = termHA[bb] * nKet;
                if (nt === 1) {
                    for (let k = 0; k < nKet; k++) BLOCK_BUF[bRow + k] += c0 * G_BUF[g0 + k];
                } else if (nt === 2) {
                    const c1 = braC[bc + 1],
                        g1 = termHA[bb + 1] * nKet;
                    for (let k = 0; k < nKet; k++) BLOCK_BUF[bRow + k] += c0 * G_BUF[g0 + k] + c1 * G_BUF[g1 + k];
                } else if (nt === 3) {
                    const c1 = braC[bc + 1],
                        g1 = termHA[bb + 1] * nKet;
                    const c2 = braC[bc + 2],
                        g2 = termHA[bb + 2] * nKet;
                    for (let k = 0; k < nKet; k++)
                        BLOCK_BUF[bRow + k] += c0 * G_BUF[g0 + k] + c1 * G_BUF[g1 + k] + c2 * G_BUF[g2 + k];
                } else {
                    const c1 = braC[bc + 1],
                        g1 = termHA[bb + 1] * nKet;
                    const c2 = braC[bc + 2],
                        g2 = termHA[bb + 2] * nKet;
                    const c3 = braC[bc + 3],
                        g3 = termHA[bb + 3] * nKet;
                    for (let k = 0; k < nKet; k++)
                        BLOCK_BUF[bRow + k] +=
                            c0 * G_BUF[g0 + k] + c1 * G_BUF[g1 + k] + c2 * G_BUF[g2 + k] + c3 * G_BUF[g3 + k];
                }
            }
        }
    }
}

export function integrals(atoms, aos, progress = () => {}) {
    const n = aos.length,
        n2 = n * n;
    const mat = () => new Float64Array(n2);
    const S = mat(),
        H = mat(),
        mu = [mat(), mat(), mat()];
    const eri = new Float64Array(n2 * n2);
    let enuc = 0;
    for (let i = 0; i < atoms.length; i++)
        for (let j = 0; j < i; j++) {
            const d = norm(difference(atoms[i].r, atoms[j].r));
            check(d > 0.45, "Nuclei too close · 请检查原子间距");
            enuc += (atoms[i].z * atoms[j].z) / d;
        }

    // One-electron integrals (overlap, core Hamiltonian, dipole).
    for (let i = 0; i < n; i++) {
        const a = aos[i];
        for (let j = 0; j <= i; j++) {
            const b = aos[j];
            const ij = i * n + j,
                ji = j * n + i;
            let s = 0,
                core = 0,
                dx = 0,
                dy = 0,
                dz = 0;
            for (let k = 0; k < a.alpha.length; k++)
                for (let l = 0; l < b.alpha.length; l++) {
                    const p = oneElectronPrimitive(a, b, k, l, atoms);
                    if (!p) continue;
                    s += p.s;
                    core += p.core;
                    dx += p.dipX;
                    dy += p.dipY;
                    dz += p.dipZ;
                }
            S[ij] = S[ji] = s;
            H[ij] = H[ji] = core;
            mu[0][ij] = mu[0][ji] = dx;
            mu[1][ij] = mu[1][ji] = dy;
            mu[2][ij] = mu[2][ji] = dz;
        }
    }

    // Group AOs into s, p, and shared-exponent sp shells and precompute shell-pair tables.
    const shells = groupShells(aos);
    const shellPairs = [];
    for (let i = 0; i < shells.length; i++)
        for (let j = 0; j <= i; j++) shellPairs.push(buildShellPair(shells[i], shells[j], i === j, n));

    const nPairs = shellPairs.length;
    const schwarz = new Float64Array(nPairs);
    let maxSchwarz = 0;

    // Pass 1: evaluate diagonal shell quartets (AB | AB), compute Schwarz bounds, and scatter.
    for (let p = 0; p < nPairs; p++) {
        const ab = shellPairs[p];
        if (ab.nPrim === 0) continue;
        evalShellQuartet(ab, ab);
        const nBra = ab.nAOPairs;
        const abIJ = ab.aoIJ,
            abJI = ab.aoJI;
        let qMax = 0;
        for (let b = 0; b < nBra; b++) {
            const diag = BLOCK_BUF[b * nBra + b];
            if (diag > qMax) qMax = diag;
            const ij = abIJ[b],
                ji = abJI[b];
            const ijN2 = ij * n2,
                jiN2 = ji * n2;
            const row = b * nBra;
            for (let k = 0; k <= b; k++) {
                const v = BLOCK_BUF[row + k];
                const kl = abIJ[k],
                    lk = abJI[k];
                const klN2 = kl * n2,
                    lkN2 = lk * n2;
                eri[ijN2 + kl] = eri[ijN2 + lk] = eri[jiN2 + kl] = eri[jiN2 + lk] = v;
                eri[klN2 + ij] = eri[klN2 + ji] = eri[lkN2 + ij] = eri[lkN2 + ji] = v;
            }
        }
        const bound = Math.sqrt(Math.max(0, qMax));
        schwarz[p] = bound;
        if (bound > maxSchwarz) maxSchwarz = bound;
    }

    // Pass 2: evaluate off-diagonal shell quartets with Schwarz screening and eightfold scatter.
    let lastProgress = 0;
    progress(0);
    for (let p = 1; p < nPairs; p++) {
        const pct = Math.min(84, Math.round(84 * ((p + 1) / nPairs) ** 2));
        if (pct > lastProgress) {
            lastProgress = pct;
            progress(pct);
        }
        const qP = schwarz[p];
        if (qP * maxSchwarz < SCHWARZ_CUTOFF) continue;
        const ab = shellPairs[p];
        const nBra = ab.nAOPairs;
        const abIJ = ab.aoIJ,
            abJI = ab.aoJI;
        for (let q = 0; q < p; q++) {
            if (qP * schwarz[q] < SCHWARZ_CUTOFF) continue;
            const cd = shellPairs[q];
            evalShellQuartet(ab, cd);
            const nKet = cd.nAOPairs;
            const cdIJ = cd.aoIJ,
                cdJI = cd.aoJI;
            for (let b = 0; b < nBra; b++) {
                const ij = abIJ[b],
                    ji = abJI[b];
                const ijN2 = ij * n2,
                    jiN2 = ji * n2;
                const row = b * nKet;
                for (let k = 0; k < nKet; k++) {
                    const v = BLOCK_BUF[row + k];
                    const kl = cdIJ[k],
                        lk = cdJI[k];
                    const klN2 = kl * n2,
                        lkN2 = lk * n2;
                    eri[ijN2 + kl] = eri[ijN2 + lk] = eri[jiN2 + kl] = eri[jiN2 + lk] = v;
                    eri[klN2 + ij] = eri[klN2 + ji] = eri[lkN2 + ij] = eri[lkN2 + ji] = v;
                }
            }
        }
    }
    if (lastProgress < 84) progress(84);
    return { S, H, mu, eri, enuc };
}
