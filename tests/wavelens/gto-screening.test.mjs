import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseFile } from "../../app/static/wavelens/formats.mjs";
import { lattice, position } from "../../app/static/wavelens/field.mjs";
import { addShell, basisAt, amplitude, evaluator } from "../../app/static/wavelens/gto.mjs";

const readSample = (name) =>
    parseFile(
        readFileSync(new URL(`../../app/static/wavelens/samples/${name}.json`, import.meta.url), "utf8"),
        `${name}.json`,
    );

// Unscreened reference implementation of basisAt and evaluator for accuracy verification.
function refBasisAt(m, px, py, pz, out = new Float64Array(m.nao)) {
    if (m.primitive) {
        for (let i = 0; i < m.nao; i++) {
            const { center, poly, alpha } = m.shells[i];
            const dx = px - center[0];
            const dy = py - center[1];
            const dz = pz - center[2];
            const r2 = dx * dx + dy * dy + dz * dz;
            let p = Math.exp(-alpha * r2);
            for (let j = 0; j < poly.length; j++) {
                const ch = poly[j];
                p *= ch === "x" ? dx : ch === "y" ? dy : dz;
            }
            out[i] = p;
        }
        return out;
    }
    for (const s of m.shells) {
        const dx = px - s.center[0];
        const dy = py - s.center[1];
        const dz = pz - s.center[2];
        const r2 = dx * dx + dy * dy + dz * dz;
        let rad = 0;
        for (let i = 0; i < s.exp.length; i++) rad += s.weight[i] * Math.exp(-s.exp[i] * r2);
        const o = s.offset;
        const c = s.scale;
        const x2 = dx * dx,
            y2 = dy * dy,
            z2 = dz * dz;
        if (s.type === "s") {
            out[o] = rad;
        } else if (s.type === "p") {
            out[o] = dx * rad;
            out[o + 1] = dy * rad;
            out[o + 2] = dz * rad;
        } else if (s.type === "d") {
            out[o] = c[0] * x2 * rad;
            out[o + 1] = c[1] * y2 * rad;
            out[o + 2] = c[2] * z2 * rad;
            out[o + 3] = c[3] * dx * dy * rad;
            out[o + 4] = c[4] * dx * dz * rad;
            out[o + 5] = c[5] * dy * dz * rad;
        } else if (s.type === "5d") {
            out[o] = c[0] * (2 * z2 - x2 - y2) * rad;
            out[o + 1] = c[1] * dx * dz * rad;
            out[o + 2] = c[2] * dy * dz * rad;
            out[o + 3] = c[3] * (x2 - y2) * rad;
            out[o + 4] = c[4] * dx * dy * rad;
        } else if (s.type === "f") {
            out[o] = c[0] * dx * x2 * rad;
            out[o + 1] = c[1] * dy * y2 * rad;
            out[o + 2] = c[2] * dz * z2 * rad;
            out[o + 3] = c[3] * dx * y2 * rad;
            out[o + 4] = c[4] * x2 * dy * rad;
            out[o + 5] = c[5] * x2 * dz * rad;
            out[o + 6] = c[6] * dx * z2 * rad;
            out[o + 7] = c[7] * dy * z2 * rad;
            out[o + 8] = c[8] * y2 * dz * rad;
            out[o + 9] = c[9] * dx * dy * dz * rad;
        } else if (s.type === "7f") {
            out[o] = c[0] * dz * (2 * z2 - 3 * x2 - 3 * y2) * rad;
            out[o + 1] = c[1] * dx * (4 * z2 - x2 - y2) * rad;
            out[o + 2] = c[2] * dy * (4 * z2 - x2 - y2) * rad;
            out[o + 3] = c[3] * dz * (x2 - y2) * rad;
            out[o + 4] = c[4] * dx * dy * dz * rad;
            out[o + 5] = c[5] * dx * (x2 - 3 * y2) * rad;
            out[o + 6] = c[6] * dy * (3 * x2 - y2) * rad;
        }
    }
    return out;
}

function refEvaluator(m, key) {
    const phi = new Float64Array(m.nao);
    if (key === "rho" || key === "spin") {
        const occ = m.mos.filter((o) => o.occ > 0);
        const sign = key === "spin" ? occ.map((o) => (o.spin === "β" ? -1 : 1)) : occ.map(() => 1);
        return (x, y, z) => {
            refBasisAt(m, x, y, z, phi);
            let s = 0;
            for (let q = 0; q < occ.length; q++) {
                const c = occ[q].coeff;
                let a = 0;
                for (let i = 0; i < m.nao; i++) a += c[i] * phi[i];
                s += sign[q] * occ[q].occ * a * a;
            }
            return s;
        };
    }
    const c = m.mos[Number(key)].coeff;
    return (x, y, z) => {
        refBasisAt(m, x, y, z, phi);
        let a = 0;
        for (let i = 0; i < m.nao; i++) a += c[i] * phi[i];
        return a;
    };
}

test("Radial screening matches unscreened reference within 1e-12 across all bundled samples", () => {
    for (const name of ["pyridine", "oxygen", "butadiene", "formaldehyde", "water"]) {
        const m = readSample(name);
        const g = lattice(m.atoms, 40);
        const [nx, ny, nz] = g.dims;
        const keys = ["rho", 0, Math.floor(m.mos.length / 2), m.mos.length - 1];
        if (m.unrestricted) keys.push("spin");
        const buf = new Float64Array(m.nao);
        const refBuf = new Float64Array(m.nao);
        let maxBasisErr = 0;
        for (let ix = 0; ix < nx; ix += 4) {
            for (let iy = 0; iy < ny; iy += 4) {
                for (let iz = 0; iz < nz; iz += 4) {
                    const [x, y, z] = position(g, ix, iy, iz);
                    buf.fill(999);
                    basisAt(m, x, y, z, buf);
                    refBasisAt(m, x, y, z, refBuf);
                    for (let i = 0; i < m.nao; i++) {
                        const err = Math.abs(buf[i] - refBuf[i]);
                        if (err > maxBasisErr) maxBasisErr = err;
                    }
                }
            }
        }
        assert.ok(maxBasisErr <= 1e-12, `${name} basisAt maxErr=${maxBasisErr}`);
        for (const key of keys) {
            const fn = evaluator(m, key);
            const rfn = refEvaluator(m, key);
            let maxErr = 0;
            for (let ix = 0; ix < nx; ix += 2) {
                for (let iy = 0; iy < ny; iy += 2) {
                    for (let iz = 0; iz < nz; iz += 2) {
                        const [x, y, z] = position(g, ix, iy, iz);
                        const err = Math.abs(fn(x, y, z) - rfn(x, y, z));
                        if (err > maxErr) maxErr = err;
                    }
                }
            }
            assert.ok(maxErr <= 1e-12, `${name} key=${key} maxErr=${maxErr}`);
        }
    }
});

test("Radial screening matches unscreened reference on Molden 7f/d/f, FCHK, WFX, and WFN inputs", () => {
    // Molden ORCA 7f + Cartesian d/f synthetic molecule
    const molden7f = `[Molden Format]
[Title]
Molden file created by orca_2mkl
[Atoms] AU
C 1 6 0 0 0
C 2 6 8 0 0
[GTO]
1 0
f 2 1.0
 10.0 0.4
 0.35 0.7
2 0
f 1 1.0
 0.5 1.0
[7F]
[MO]
 Sym= A
 Ene= -0.5
 Spin= Alpha
 Occup= 2
 1 0.5
 2 -0.3
 3 0.2
 4 0.1
 5 -0.4
 6 0.6
 7 -0.2
 8 0.3
 9 0.4
 10 -0.1
 11 0.2
 12 -0.3
 13 0.5
 14 0.1
`;
    const m7f = parseFile(molden7f, "orca7f.molden.input");

    // Cartesian d and f shells via addShell
    const mCart = { atoms: [{ z: 6, r: [0, 0, 0] }, { z: 6, r: [6, 0, 0] }], shells: [], nao: 0, mos: [], hasBasis: true, complete: true, unrestricted: false };
    addShell(mCart, [0, 0, 0], "d", [[5.0, 0.3], [0.4, 0.8]]);
    addShell(mCart, [0, 0, 0], "f", [[2.5, 0.4], [0.3, 0.7]]);
    addShell(mCart, [6, 0, 0], "5d", [[1.2, 0.5], [0.25, 0.6]]);
    const cCart = new Float64Array(mCart.nao);
    for (let i = 0; i < mCart.nao; i++) cCart[i] = Math.sin(i + 1) * 0.4;
    mCart.mos.push({ energy: -0.4, occ: 2, spin: "α", coeff: cCart });

    // FCHK UHF input
    const fchk = `Test UHF
SP UHF STO-3G
Number of atoms                            I                2
Charge                                     I                0
Multiplicity                               I                2
Number of alpha electrons                  I                2
Number of beta electrons                   I                1
Number of basis functions                  I                5
Atomic numbers                             I   N=           2
 1 1
Current cartesian coordinates              R   N=           6
 0 0 0  7.5 0 0
Shell types                                I   N=           2
 -1 0
Number of primitives per shell             I   N=           2
 2 1
Shell to atom map                          I   N=           2
 1 2
Primitive exponents                        R   N=           3
 18.0 0.35 0.5
Contraction coefficients                   R   N=           3
 0.2 0.9 1.0
P(S=P) Contraction coefficients            R   N=           3
 0.3 0.8 0.0
Alpha Orbital Energies                     R   N=           5
 -.6 -.4 .1 .2 .3
Alpha MO coefficients                      R   N=          25
 0.7 0.2 0.1 -0.1 0.3  0.1 -0.6 0.4 0.2 0.5  0 1 0 0 0  0 0 1 0 0  0 0 0 1 0
Beta Orbital Energies                      R   N=           5
 -.5 .05 .15 .25 .35
Beta MO coefficients                       R   N=          25
 0.6 -0.1 0.2 0.1 0.4  0 1 0 0 0  0 0 1 0 0  0 0 0 1 0  0 0 0 0 1`;
    const mFchk = parseFile(fchk, "test.fchk");

    // WFX uncontracted Cartesian primitives (including degree-3/4 and large coefficients)
    const wfxSections = {
        "Number of Nuclei": 2,
        "Number of Occupied Molecular Orbitals": 2,
        "Number of Primitives": 4,
        "Atomic Numbers": "6 6",
        "Nuclear Cartesian Coordinates": "0 0 0  10 0 0",
        "Nuclear Charges": "6 6",
        "Net Charge": 0,
        "Electronic Spin Multiplicity": 2,
        "Number of Electrons": 2,
        "Primitive Centers": "1 1 2 2",
        "Primitive Types": "1 14 20 35",
        "Primitive Exponents": "25.0 0.4 0.5 0.3",
        "Molecular Orbital Occupation Numbers": "1 1",
        "Molecular Orbital Energies": "-0.6 -0.4",
        "Molecular Orbital Spin Types": "Alpha\nBeta",
        "Molecular Orbital Primitive Coefficients":
            "<MO Number> 1 </MO Number>\n120.0 3.5 -2.0 0.8\n<MO Number> 2 </MO Number>\n-10.0 1.2 4.5 -1.5",
    };
    const mWfx = parseFile(
        Object.entries(wfxSections)
            .map(([k, v]) => `<${k}>\n${v}\n</${k}>`)
            .join("\n"),
        "prim.wfx",
    );

    // WFN uncontracted Cartesian primitives
    const wfn = `Fixture WFN
GAUSSIAN             2 MOL ORBITALS      3 PRIMITIVES        2 NUCLEI
  C    1    (CENTRE  1)   0.00000000  0.00000000  0.00000000  CHARGE =  6.0
  C    2    (CENTRE  2)  10.00000000  0.00000000  0.00000000  CHARGE =  6.0
CENTRE ASSIGNMENTS    1  1  2
TYPE ASSIGNMENTS      1 11 20
EXPONENTS  1.5000000D+01 4.0000000D-01 3.5000000D-01
MO    1     MO 0.0        OCC NO =  2.0000000  ORB. ENERGY = -0.5000000
  5.00000000D+01  2.00000000D+00 -1.50000000D+00
MO    2     MO 0.0        OCC NO =  2.0000000  ORB. ENERGY = -0.3000000
 -5.00000000D+00  1.50000000D+00  3.00000000D+00
END DATA
`;
    const mWfn = parseFile(wfn, "prim.wfn");

    const points = [
        [0.1, -0.2, 0.3],
        [0.8, 0.6, -0.4],
        [3.5, 1.2, -0.7],
        [6.1, -0.3, 0.5],
        [10.2, 0.4, -0.2],
        [25.0, 0.0, 0.0],
        [-30.0, 20.0, -15.0],
    ];

    for (const [label, m, keys] of [
        ["Molden 7f", m7f, ["rho", 0]],
        ["Cartesian d/f/5d", mCart, ["rho", 0]],
        ["FCHK UHF", mFchk, ["rho", "spin", 0, 1]],
        ["WFX primitives", mWfx, ["rho", "spin", 0, 1]],
        ["WFN primitives", mWfn, ["rho", 0, 1]],
    ]) {
        const out = new Float64Array(m.nao);
        const ref = new Float64Array(m.nao);
        for (const [x, y, z] of points) {
            out.fill(777);
            basisAt(m, x, y, z, out);
            refBasisAt(m, x, y, z, ref);
            for (let i = 0; i < m.nao; i++) {
                assert.ok(
                    Math.abs(out[i] - ref[i]) <= 1e-12,
                    `${label} basisAt[${i}] at (${x},${y},${z}): ${out[i]} vs ${ref[i]}`,
                );
            }
        }
        for (const key of keys) {
            const fn = evaluator(m, key);
            const rfn = refEvaluator(m, key);
            for (const [x, y, z] of points) {
                const got = fn(x, y, z);
                const exp = rfn(x, y, z);
                assert.ok(
                    Math.abs(got - exp) <= 1e-12,
                    `${label} key=${key} at (${x},${y},${z}): ${got} vs ${exp}`,
                );
            }
        }
    }
});

test("basisAt zeroes skipped entries in reused buffers and preserves parser immutability", () => {
    const pyr = readSample("pyridine");
    const keysBefore = Object.keys(pyr).sort();
    const shellKeysBefore = Object.keys(pyr.shells[0]).sort();

    // Fresh allocation when out is omitted
    const fresh = basisAt(pyr, 100, 100, 100);
    assert.ok(fresh instanceof Float64Array);
    assert.equal(fresh.length, pyr.nao);
    assert.ok(fresh.every((v) => v === 0));

    // Reused buffer pre-filled with non-zero sentinels at distant point
    const reused = new Float64Array(pyr.nao).fill(999);
    const ret = basisAt(pyr, 100, -100, 100, reused);
    assert.equal(ret, reused);
    assert.ok(reused.every((v) => v === 0), "All skipped entries must be zeroed at distant point");

    // Reused buffer at mixed point where some shells are active and tight core shells are skipped
    reused.fill(-123.456);
    basisAt(pyr, 4.5, 0.2, 0.1, reused);
    const ref = refBasisAt(pyr, 4.5, 0.2, 0.1);
    let maxErr = 0;
    for (let i = 0; i < pyr.nao; i++) {
        maxErr = Math.max(maxErr, Math.abs(reused[i] - ref[i]));
    }
    assert.ok(maxErr <= 1e-12, `Mixed point reused buffer maxErr=${maxErr}`);

    // amplitude() public contract still matches evaluator(m, k)
    const aoPt = basisAt(pyr, 0.5, 0.3, -0.2);
    assert.ok(Math.abs(amplitude(aoPt, pyr.mos[0].coeff) - evaluator(pyr, 0)(0.5, 0.3, -0.2)) <= 1e-12);

    // No mutation of parser outputs (metadata cached in WeakMap)
    assert.deepEqual(Object.keys(pyr).sort(), keysBefore);
    assert.deepEqual(Object.keys(pyr.shells[0]).sort(), shellKeysBefore);
});

test("rho clamps tiny negative rounding noise to 0 while spin preserves signed negative values", () => {
    // 1) Oxygen spin density has genuine negative regions (beta-dominated) that must NOT be clamped
    const oxy = readSample("oxygen");
    const spinFn = evaluator(oxy, "spin");
    const rhoFn = evaluator(oxy, "rho");
    let minSpin = Infinity;
    let minRho = Infinity;
    const g = lattice(oxy.atoms, 40);
    const [nx, ny, nz] = g.dims;
    for (let ix = 0; ix < nx; ix += 2) {
        for (let iy = 0; iy < ny; iy += 2) {
            for (let iz = 0; iz < nz; iz += 2) {
                const [x, y, z] = position(g, ix, iy, iz);
                const s = spinFn(x, y, z);
                const r = rhoFn(x, y, z);
                if (s < minSpin) minSpin = s;
                if (r < minRho) minRho = r;
            }
        }
    }
    assert.ok(minRho >= 0, `rho must never be negative, got ${minRho}`);
    assert.ok(minSpin < -1e-4, `oxygen spin density must preserve negative values, got min=${minSpin}`);

    // 2) Synthetic near-cancellation where dense P contraction can produce -1e-16 noise in rho
    const m = {
        atoms: [{ z: 1, r: [0, 0, 0] }],
        shells: [],
        nao: 0,
        mos: [],
        hasBasis: true,
        complete: true,
        unrestricted: true,
    };
    addShell(m, [0, 0, 0], "s", [[0.5, 1.0]]);
    addShell(m, [0, 0, 0], "s", [[0.5, 1.0]]);
    // Single occupied MO with opposite signs so c0*phi0 + c1*phi1 === 0,
    // and P = [[1, -1], [-1, 1]] where floating-point rounding can yield -0 or -1e-16
    m.mos.push({ energy: -0.5, occ: 1, spin: "β", coeff: Float64Array.from([1, -1]) });
    // Also check pure negative spin from a beta orbital
    const mSpin = {
        atoms: [{ z: 1, r: [0, 0, 0] }],
        shells: [],
        nao: 0,
        mos: [],
        hasBasis: true,
        complete: true,
        unrestricted: true,
    };
    addShell(mSpin, [0, 0, 0], "s", [[0.5, 1.0]]);
    mSpin.mos.push({ energy: -0.5, occ: 1, spin: "β", coeff: Float64Array.from([1]) });
    assert.ok(evaluator(m, "rho")(0.3, 0.2, 0.1) >= 0);
    assert.ok(evaluator(mSpin, "spin")(0, 0, 0) < -0.1, "beta-only spin density must remain negative");
});

test("Radial screening skips distant shells and tight primitives inside active shells", () => {
    const m = {
        atoms: [
            { z: 6, r: [0, 0, 0] },
            { z: 6, r: [30, 0, 0] },
        ],
        shells: [],
        nao: 0,
        mos: [],
        hasBasis: true,
        complete: true,
        unrestricted: false,
    };
    // Active shell at origin containing 3 tight core primitives + 1 diffuse primitive
    addShell(m, [0, 0, 0], "s", [
        [3000.0, 0.1],
        [500.0, 0.2],
        [80.0, 0.3],
        [0.2, 1.0],
    ]);
    // Distant shell at x = 30 Bohr
    addShell(m, [30, 0, 0], "s", [
        [200.0, 0.5],
        [0.5, 1.0],
    ]);
    m.mos.push({ energy: -0.5, occ: 2, spin: "α", coeff: Float64Array.from([0.8, 0.6]) });

    // Pre-warm screening metadata before counting Math.exp calls
    basisAt(m, 100, 100, 100);

    const origExp = Math.exp;
    let expCalls = 0;
    Math.exp = (x) => {
        expCalls++;
        return origExp(x);
    };
    try {
        // Distant point: both atoms screened out -> 0 Math.exp calls
        expCalls = 0;
        const out = basisAt(m, -50, 0, 0);
        assert.equal(out[0], 0);
        assert.equal(out[1], 0);
        assert.equal(expCalls, 0, `Expected 0 Math.exp calls at distant point, got ${expCalls}`);

        // Intermediate point at r = 4 Bohr from origin:
        // Distant atom at x=30 is screened out; the 3 tight primitives (3000, 500, 80) are screened out;
        // only the single diffuse primitive (0.2) should be evaluated!
        expCalls = 0;
        const outMid = basisAt(m, 4.0, 0, 0);
        assert.ok(outMid[0] > 0);
        assert.equal(outMid[1], 0);
        assert.ok(expCalls <= 2, `Expected <=2 Math.exp calls (only diffuse prim), got ${expCalls}`);
    } finally {
        Math.exp = origExp;
    }
});

test("Density matrix contraction vs sparse MO fallback and nao > 1600 guard", () => {
    // 1) Contracted molecule with nao <= 1600: verify both nActive <= 2*nOcc (P path)
    //    and nActive > 2*nOcc (sparse MO path) match unscreened reference within 1e-12.
    const m = {
        atoms: [
            { z: 6, r: [0, 0, 0] },
            { z: 6, r: [2, 0, 0] },
        ],
        shells: [],
        nao: 0,
        mos: [],
        hasBasis: true,
        complete: true,
        unrestricted: false,
    };
    // 10 AOs total on atom 0 (1s + 3p + 6d), 1 diffuse s on atom 1 (farther out)
    addShell(m, [0, 0, 0], "s", [[0.3, 1.0]]);
    addShell(m, [0, 0, 0], "p", [[0.3, 1.0]]);
    addShell(m, [0, 0, 0], "d", [[0.3, 1.0]]);
    addShell(m, [20, 0, 0], "s", [[0.2, 1.0]]);
    // Only 1 occupied MO -> 2 * nOcc = 2:
    //   - Near atom 1 (x=20): nActive = 1 <= 2 -> density matrix P path
    //   - Near atom 0 (x=0.5): nActive = 10 > 2 -> sparse MO path
    const coeff = new Float64Array(m.nao);
    for (let i = 0; i < m.nao; i++) coeff[i] = Math.cos(i + 1) * 0.3;
    m.mos.push({ energy: -0.5, occ: 2, spin: "α", coeff });

    const fn = evaluator(m, "rho");
    const rfn = refEvaluator(m, "rho");
    for (const pt of [
        [20.2, 0.1, -0.1], // nActive = 1 <= 2 * nOcc (density matrix path)
        [0.4, -0.3, 0.2], // nActive = 10 > 2 * nOcc (sparse MO path)
    ]) {
        assert.ok(Math.abs(fn(...pt) - rfn(...pt)) <= 1e-12);
    }

    // 2) Large m.primitive molecule with nao = 1700 (> MAX_AO = 1600):
    //    Must NOT allocate O(N_ao^2) density matrix and must match unscreened reference.
    const naoBig = 1700;
    const shells = [];
    const polys = ["", "x", "y", "xy"];
    for (let i = 0; i < naoBig; i++) {
        const ax = (i % 17) * 5.0;
        const ay = Math.floor(i / 17) * 5.0;
        shells.push({
            center: [ax, ay, 0],
            alpha: 0.4 + (i % 5) * 0.5,
            poly: polys[i & 3],
        });
    }
    const cBig = new Float64Array(naoBig);
    for (let i = 0; i < naoBig; i++) cBig[i] = Math.sin(i + 1) * 0.25;
    const mBig = {
        atoms: [{ z: 6, r: [0, 0, 0] }],
        shells,
        nao: naoBig,
        primitive: true,
        mos: [{ energy: -0.5, occ: 2, spin: "α", coeff: cBig }],
        hasBasis: true,
        complete: true,
        unrestricted: false,
    };
    const fnBig = evaluator(mBig, "rho");
    const rfnBig = refEvaluator(mBig, "rho");
    for (const pt of [
        [0.3, 0.2, 0.1],
        [15.4, 10.1, -0.5],
        [-50, -50, 0],
    ]) {
        assert.ok(Math.abs(fnBig(...pt) - rfnBig(...pt)) <= 1e-12);
    }
});
