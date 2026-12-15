// Hehre, Stewart & Pople (1969). H–Ne STO-3G numerical parameters as
// tabulated by the EMSL Basis Set Exchange and PySCF 2.15.0 sto-3g.dat.
// No dependency on a server or Python. All integrals below use atomic units.
import { check, difference, dot, norm } from "./model.mjs";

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

// Enumerate all unpaired coordinate products and Kronecker contractions
// for derivatives of F0(p |P−Q|²) up to order four. Encode a derivative
// as a base-5 integer x + 5 y + 25 z so addition never carries.
function derivative(code, x, y, z) {
    switch (code) {
        case 0:
            return f[0];
        case 1:
            return x * f[1];
        case 5:
            return y * f[1];
        case 25:
            return z * f[1];
        case 2:
            return x * x * f[2] + f[1];
        case 10:
            return y * y * f[2] + f[1];
        case 50:
            return z * z * f[2] + f[1];
        case 6:
            return x * y * f[2];
        case 26:
            return x * z * f[2];
        case 30:
            return y * z * f[2];
        case 3:
            return x * (x * x * f[3] + 3 * f[2]);
        case 15:
            return y * (y * y * f[3] + 3 * f[2]);
        case 75:
            return z * (z * z * f[3] + 3 * f[2]);
        case 7:
            return y * (x * x * f[3] + f[2]);
        case 27:
            return z * (x * x * f[3] + f[2]);
        case 11:
            return x * (y * y * f[3] + f[2]);
        case 35:
            return z * (y * y * f[3] + f[2]);
        case 51:
            return x * (z * z * f[3] + f[2]);
        case 55:
            return y * (z * z * f[3] + f[2]);
        case 31:
            return x * y * z * f[3];
        case 4:
            return x * x * (x * x * f[4] + 6 * f[3]) + 3 * f[2];
        case 20:
            return y * y * (y * y * f[4] + 6 * f[3]) + 3 * f[2];
        case 100:
            return z * z * (z * z * f[4] + 6 * f[3]) + 3 * f[2];
        case 8:
            return x * y * (x * x * f[4] + 3 * f[3]);
        case 28:
            return x * z * (x * x * f[4] + 3 * f[3]);
        case 16:
            return y * x * (y * y * f[4] + 3 * f[3]);
        case 40:
            return y * z * (y * y * f[4] + 3 * f[3]);
        case 76:
            return z * x * (z * z * f[4] + 3 * f[3]);
        case 80:
            return z * y * (z * z * f[4] + 3 * f[3]);
        case 12:
            return x * x * y * y * f[4] + (x * x + y * y) * f[3] + f[2];
        case 52:
            return x * x * z * z * f[4] + (x * x + z * z) * f[3] + f[2];
        case 60:
            return y * y * z * z * f[4] + (y * y + z * z) * f[3] + f[2];
        case 32:
            return y * z * (x * x * f[4] + f[3]);
        case 36:
            return x * z * (y * y * f[4] + f[3]);
        case 56:
            return x * y * (z * z * f[4] + f[3]);
        default:
            throw new Error("Unknown Hermite derivative");
    }
}

function radial(p, x, y, z, l) {
    boys(p * (x * x + y * y + z * z), l);
    let factor = 1;
    for (let n = 1; n <= l; n++) {
        factor *= -2 * p;
        f[n] *= factor;
    }
    return 2 * Math.sqrt(p / Math.PI);
}

// Store a primitive product as a sum of derivatives of a normalized s
// Gaussian at P. The same expansion supplies overlap, first moment,
// nuclear attraction and two-electron integrals.
function product(a, b, i, j, nuclei) {
    const ai = a.alpha[i],
        bj = b.alpha[j],
        p = ai + bj,
        h = 0.5 / p;
    const D = difference(a.r, b.r),
        P = b.r.map((x, k) => x + (ai / p) * D[k]);
    const w = a.weight[i] * b.weight[j] * (Math.PI / p) ** 1.5 * Math.exp(((-ai * bj) / p) * dot(D, D));
    const u = a.axis,
        v = b.axis,
        l = +(u >= 0) + +(v >= 0);
    const terms = [];
    function put(code, c) {
        if (c !== 0) terms.push({ code, value: c * w, sign: code % 2 ? -1 : 1 });
    }
    const I = [1, 5, 25],
        X = P[u] - a.r[u],
        Y = P[v] - b.r[v];
    if (!l) put(0, 1);
    if (l === 1) {
        put(0, u >= 0 ? X : Y);
        put(I[Math.max(u, v)], h);
    }
    if (l === 2) {
        put(0, X * Y + (u === v ? h : 0));
        put(I[u], Y * h);
        put(I[v], X * h);
        put(I[u] + I[v], h * h);
    }
    const s = terms.find((t) => t.code === 0)?.value || 0;
    const dipole = P.map((x, k) => x * s + terms.reduce((sum, t) => sum + (t.code === I[k] ? t.value : 0), 0));
    // Kinetic integral: Laplacian on b. For s,p shells there is no l−2 term.
    const overlaps = [],
        raised = [];
    for (let k = 0; k < 3; k++) {
        const A = P[k] - a.r[k],
            B = P[k] - b.r[k];
        const m0 = 1,
            m1 = B,
            m2 = B * B + h,
            m3 = B * B * B + 3 * B * h;
        const power = v === k ? 1 : 0;
        overlaps.push((u === k ? A : 1) * (power ? m1 : m0) + (u === k && power ? h : 0));
        raised.push((u === k ? A : 1) * (power ? m3 : m2) + (u === k ? h * (power ? 3 * m2 : 2 * m1) : 0));
    }
    const higher = raised.reduce((acc, r, k) => acc + r * overlaps[(k + 1) % 3] * overlaps[(k + 2) % 3], 0);
    let core = bj * (v >= 0 ? 5 : 3) * s - 2 * bj * bj * w * higher;
    for (const atom of nuclei) {
        const [x, y, z] = difference(P, atom.r);
        const scale = radial(p, x, y, z, l);
        for (const t of terms) core -= atom.z * scale * t.value * derivative(t.code, x, y, z);
    }
    return { p, P, terms, l, s, core, dipole };
}

function repulsion(ab, cd) {
    let value = 0;
    for (const a of ab)
        for (const b of cd) {
            const x = a.P[0] - b.P[0],
                y = a.P[1] - b.P[1],
                z = a.P[2] - b.P[2];
            const scale = radial((a.p * b.p) / (a.p + b.p), x, y, z, a.l + b.l);
            let contracted = 0;
            for (const u of a.terms)
                for (const v of b.terms)
                    contracted += u.value * v.sign * v.value * derivative(u.code + v.code, x, y, z);
            value += scale * contracted;
        }
    return value;
}

export function integrals(atoms, aos, progress) {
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
    const pairs = [];
    for (let i = 0; i < n; i++)
        for (let j = 0; j <= i; j++) {
            const terms = [],
                ij = i * n + j,
                ji = j * n + i;
            for (let k = 0; k < 3; k++)
                for (let l = 0; l < 3; l++) {
                    const p = product(aos[i], aos[j], k, l, atoms);
                    if (!p.terms.length) continue;
                    terms.push(p);
                    S[ij] += p.s;
                    H[ij] += p.core;
                    for (let a = 0; a < 3; a++) mu[a][ij] += p.dipole[a];
                }
            S[ji] = S[ij];
            H[ji] = H[ij];
            for (const axis of mu) axis[ji] = axis[ij];
            pairs.push({ ij, ji, terms });
        }
    // Eightfold permutation symmetry. Keep a dense tensor only within the 36-AO cap.
    for (let i = 0; i < pairs.length; i++) {
        if (!(i % 8)) progress(Math.round(84 * (i / pairs.length) ** 2));
        const { ij, ji, terms } = pairs[i];
        for (let j = 0; j <= i; j++) {
            const { ij: kl, ji: lk, terms: cd } = pairs[j];
            const v = repulsion(terms, cd);
            eri[ij * n2 + kl] = eri[ij * n2 + lk] = eri[ji * n2 + kl] = eri[ji * n2 + lk] = v;
            eri[kl * n2 + ij] = eri[kl * n2 + ji] = eri[lk * n2 + ij] = eri[lk * n2 + ji] = v;
        }
    }
    return { S, H, mu, eri, enuc };
}
