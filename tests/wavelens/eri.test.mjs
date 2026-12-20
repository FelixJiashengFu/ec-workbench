import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { BOHR, difference, dot } from "../../app/static/wavelens/model.mjs";
import { sto3g, boys, integrals } from "../../app/static/wavelens/sto3g.mjs";
import { rhf } from "../../app/static/wavelens/rhf.mjs";

const rhfRef = JSON.parse(readFileSync(new URL("./rhf.json", import.meta.url), "utf8"));
const ang = (z, x, y, zc) => ({ z, r: [x / BOHR, y / BOHR, zc / BOHR] });

const ethanol = {
    name: "ethanol",
    multiplicity: 1,
    charge: 0,
    atoms: [
        ang(6, -0.748, 0.015, 0.024),
        ang(6, 0.752, -0.025, -0.036),
        ang(8, 1.246, 1.281, 0.068),
        ang(1, -1.147, -0.996, -0.059),
        ang(1, -1.112, 0.464, 0.95),
        ang(1, -1.143, 0.606, -0.805),
        ang(1, 1.123, -0.614, 0.806),
        ang(1, 1.114, -0.495, -0.956),
        ang(1, 2.208, 1.258, 0.032),
    ],
    // Unscreened AO-level STO-3G RHF reference energy (Hartree)
    energy: -152.12770442266816,
};

const benzene = (() => {
    const R_CC = 1.397,
        R_CH = 1.084;
    const atoms = [];
    for (let k = 0; k < 6; k++) {
        const a = (k * Math.PI) / 3;
        atoms.push(ang(6, R_CC * Math.cos(a), R_CC * Math.sin(a), 0));
    }
    for (let k = 0; k < 6; k++) {
        const a = (k * Math.PI) / 3;
        atoms.push(ang(1, (R_CC + R_CH) * Math.cos(a), (R_CC + R_CH) * Math.sin(a), 0));
    }
    return {
        name: "benzene",
        multiplicity: 1,
        charge: 0,
        atoms,
        // Unscreened AO-level STO-3G RHF reference energy (Hartree)
        energy: -227.89060056702247,
    };
})();

// Independent unscreened AO-level reference evaluator for a single quartet (a b | c d).
function refDeriv(f, code, x, y, z) {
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
            throw new Error("Unknown derivative code: " + code);
    }
}

function refPairPrims(a, b) {
    const out = [];
    const I = [1, 5, 25];
    const u = a.axis,
        v = b.axis,
        l = +(u >= 0) + +(v >= 0);
    const D = difference(a.r, b.r);
    const d2 = dot(D, D);
    for (let i = 0; i < a.alpha.length; i++) {
        for (let j = 0; j < b.alpha.length; j++) {
            const ai = a.alpha[i],
                bj = b.alpha[j],
                p = ai + bj,
                h = 0.5 / p;
            const P = b.r.map((x, k) => x + (ai / p) * D[k]);
            const w = a.weight[i] * b.weight[j] * (Math.PI / p) ** 1.5 * Math.exp(((-ai * bj) / p) * d2);
            const terms = [];
            const put = (code, c) => {
                if (c !== 0) terms.push({ code, value: c * w, sign: code % 2 ? -1 : 1 });
            };
            const X = P[u] - a.r[u],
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
            out.push({ p, P, l, terms });
        }
    }
    return out;
}

function refRepulsion(ab, cd) {
    let value = 0;
    for (const a of ab) {
        for (const b of cd) {
            const x = a.P[0] - b.P[0],
                y = a.P[1] - b.P[1],
                z = a.P[2] - b.P[2];
            const rho = (a.p * b.p) / (a.p + b.p);
            const l = a.l + b.l;
            const f = boys(rho * (x * x + y * y + z * z), l).slice();
            let factor = 1;
            for (let n = 1; n <= l; n++) {
                factor *= -2 * rho;
                f[n] *= factor;
            }
            const scale = 2 * Math.sqrt(rho / Math.PI);
            let contracted = 0;
            for (const u of a.terms)
                for (const v of b.terms)
                    contracted += u.value * v.sign * v.value * refDeriv(f, u.code + v.code, x, y, z);
            value += scale * contracted;
        }
    }
    return value;
}

test("shell-grouped screened ERI matches unscreened AO reference within 1e-11 on water and ethanol (full tensor)", () => {
    for (const mol of [{ name: "water", ...rhfRef.water }, ethanol]) {
        const { aos } = sto3g(mol.atoms);
        const n = aos.length,
            n2 = n * n;
        const { eri } = integrals(mol.atoms, aos, () => {});
        const pairs = [];
        for (let i = 0; i < n; i++)
            for (let j = 0; j <= i; j++) pairs.push({ i, j, prims: refPairPrims(aos[i], aos[j]) });

        let maxErr = 0;
        for (let p = 0; p < pairs.length; p++) {
            const { i, j, prims: ab } = pairs[p];
            for (let q = 0; q <= p; q++) {
                const { i: k, j: l, prims: cd } = pairs[q];
                const ref = refRepulsion(ab, cd);
                const ij = i * n + j,
                    ji = j * n + i,
                    kl = k * n + l,
                    lk = l * n + k;
                const val = eri[ij * n2 + kl];
                const err = Math.abs(val - ref);
                if (err > maxErr) maxErr = err;
                // Verify exact eightfold permutation symmetry.
                assert.equal(eri[ij * n2 + lk], val);
                assert.equal(eri[ji * n2 + kl], val);
                assert.equal(eri[ji * n2 + lk], val);
                assert.equal(eri[kl * n2 + ij], val);
                assert.equal(eri[kl * n2 + ji], val);
                assert.equal(eri[lk * n2 + ij], val);
                assert.equal(eri[lk * n2 + ji], val);
            }
        }
        assert.ok(maxErr < 1e-11, `${mol.name} max ERI error ${maxErr} >= 1e-11`);
    }
});

test("shell-grouped screened ERI matches unscreened AO reference within 1e-11 on butadiene, pyridine, and benzene", () => {
    for (const mol of [
        { name: "butadiene", ...rhfRef.butadiene },
        { name: "pyridine", ...rhfRef.pyridine },
        benzene,
    ]) {
        const { aos } = sto3g(mol.atoms);
        const n = aos.length,
            n2 = n * n;
        const { eri } = integrals(mol.atoms, aos, () => {});

        // Deterministic stride across all unique AO pairs covering s, p, sp, on-center, and distant pairs.
        const pairCache = new Map();
        const getPair = (i, j) => {
            const key = i * n + j;
            let p = pairCache.get(key);
            if (!p) {
                p = refPairPrims(aos[i], aos[j]);
                pairCache.set(key, p);
            }
            return p;
        };

        let maxErr = 0;
        let checked = 0;
        let state = 0x12345678;
        const nextIdx = () => {
            state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
            return state % n;
        };
        for (let s = 0; s < 400; s++) {
            const i = nextIdx(),
                j = nextIdx(),
                k = nextIdx(),
                l = nextIdx();
            const ref = refRepulsion(getPair(i, j), getPair(k, l));
            const val = eri[(i * n + j) * n2 + (k * n + l)];
            const err = Math.abs(val - ref);
            if (err > maxErr) maxErr = err;
            assert.equal(eri[(j * n + i) * n2 + (k * n + l)], val);
            assert.equal(eri[(k * n + l) * n2 + (i * n + j)], val);
            checked++;
        }
        assert.ok(checked === 400);
        assert.ok(maxErr < 1e-11, `${mol.name} max ERI error ${maxErr} >= 1e-11`);
    }
});

test("shell-grouped ERI handles pure p-shell subsets accurately", () => {
    const { aos } = sto3g(rhfRef.formaldehyde.atoms);
    const pOnly = aos.filter((ao) => ao.axis >= 0);
    assert.equal(pOnly.length, 6);
    const n = pOnly.length,
        n2 = n * n;
    const { eri } = integrals(rhfRef.formaldehyde.atoms, pOnly, () => {});
    let maxErr = 0;
    for (let i = 0; i < n; i++)
        for (let j = 0; j <= i; j++)
            for (let k = 0; k < n; k++)
                for (let l = 0; l <= k; l++) {
                    const ref = refRepulsion(refPairPrims(pOnly[i], pOnly[j]), refPairPrims(pOnly[k], pOnly[l]));
                    const err = Math.abs(eri[(i * n + j) * n2 + (k * n + l)] - ref);
                    if (err > maxErr) maxErr = err;
                }
    assert.ok(maxErr < 1e-11, `p-only max ERI error ${maxErr} >= 1e-11`);
});

test("integrals() reports monotonic progress from 0 to 84 and screens distant shell pairs", () => {
    for (const mol of [{ name: "water", ...rhfRef.water }, ethanol, { name: "pyridine", ...rhfRef.pyridine }]) {
        const { aos } = sto3g(mol.atoms);
        const steps = [];
        integrals(mol.atoms, aos, (pct) => steps.push(pct));
        assert.ok(steps.length >= 2, `${mol.name} should emit progress updates`);
        assert.equal(steps[0], 0);
        assert.equal(steps[steps.length - 1], 84);
        for (let i = 1; i < steps.length; i++) {
            assert.ok(steps[i] >= steps[i - 1], `${mol.name} progress must be monotonic`);
            assert.ok(steps[i] >= 0 && steps[i] <= 84);
        }
    }

    // Two H2 molecules separated by 40 Bohr: cross-molecule shell pairs must be screened to zero.
    const farAtoms = [
        { z: 1, r: [0, 0, 0] },
        { z: 1, r: [1.4, 0, 0] },
        { z: 1, r: [40, 0, 0] },
        { z: 1, r: [41.4, 0, 0] },
    ];
    const { aos } = sto3g(farAtoms);
    const { eri } = integrals(farAtoms, aos, () => {});
    const n = aos.length,
        n2 = n * n;
    // Cross-molecule overlap pair (0, 2) is screened to exact zero.
    assert.equal(eri[(0 * n + 2) * n2 + (0 * n + 2)], 0);
    // Coulomb interaction between separated densities (0, 0 | 2, 2) remains accurate (~1/40 Ha).
    assert.ok(Math.abs(eri[(0 * n + 0) * n2 + (2 * n + 2)] - 1 / 40) < 1e-5);
});

test("RHF energies on ethanol and benzene match unscreened baseline within 1e-10 Ha", () => {
    for (const mol of [ethanol, benzene]) {
        const out = rhf(mol);
        assert.equal(out.converged, true);
        assert.ok(out.cycles <= 80);
        assert.ok(
            Math.abs(out.energy - mol.energy) < 1e-10,
            `${mol.name} energy ${out.energy} vs ${mol.energy}`,
        );
    }
});

test("benzene (36 AO) shell-grouped ERI benchmark guards against AO-level regression", () => {
    // Warm up JIT on water first.
    const { aos: waterAos } = sto3g(rhfRef.water.atoms);
    integrals(rhfRef.water.atoms, waterAos, () => {});

    const { aos } = sto3g(benzene.atoms);
    assert.equal(aos.length, 36);
    const t0 = performance.now();
    integrals(benzene.atoms, aos, () => {});
    const elapsedMs = performance.now() - t0;
    // Unscreened AO-level enumeration takes ~5,000–12,500 ms on Node 22; shell-grouped screening runs in <500 ms.
    assert.ok(
        elapsedMs < 2500,
        `benzene 36-AO integrals() took ${elapsedMs.toFixed(1)} ms (expected < 2500 ms; possible AO-level regression)`,
    );
});
