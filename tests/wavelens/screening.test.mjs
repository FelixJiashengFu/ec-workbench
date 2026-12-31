import test from "node:test";
import assert from "node:assert/strict";
import { finish, describe, fieldKind, fieldRole, defaultFieldKey, resolveFieldKey } from "../../app/static/wavelens/model.mjs";
import {
    sortLedgerRows,
    ledgerFollowupAction,
    formatDelta,
    findGapExtremes,
    summarizeReactivity,
    buildDiagnosticGuidance,
} from "../../app/static/wavelens/inspect.mjs";

function makeRestrictedMol({ name = "Mol", occEnergies = [-0.5, -0.3], virtEnergies = [0.1, 0.4], hasEsp = false, complete = true } = {}) {
    const mos = [
        ...occEnergies.map((energy) => ({ energy, spin: "α", occ: 2, coeff: [1] })),
        ...virtEnergies.map((energy) => ({ energy, spin: "α", occ: 0, coeff: [1] })),
    ];
    const m = finish({
        name,
        format: "json",
        atoms: [{ z: 1, r: [0, 0, 0], q: 1 }],
        nao: 1,
        shells: [{ atom: 0, l: 0, prims: [[1, 1]] }],
        mos,
        esp: hasEsp ? { dims: [2, 2, 2], values: new Float32Array(8) } : null,
        meta: { electrons: occEnergies.length * 2 },
    });
    const info = describe(m);
    info.complete = complete;
    return info;
}

function makeUnrestrictedMol({ name = "Radical" } = {}) {
    const mos = [
        { energy: -0.6, spin: "α", occ: 1, coeff: [1] },
        { energy: -0.4, spin: "α", occ: 1, coeff: [1] },
        { energy: 0.1, spin: "α", occ: 0, coeff: [1] },
        { energy: 0.3, spin: "α", occ: 0, coeff: [1] },
        { energy: -0.55, spin: "β", occ: 1, coeff: [1] },
        { energy: 0.05, spin: "β", occ: 0, coeff: [1] },
        { energy: 0.25, spin: "β", occ: 0, coeff: [1] },
    ];
    const m = finish({
        name,
        format: "json",
        atoms: [{ z: 8, r: [0, 0, 0], q: 8 }],
        nao: 1,
        shells: [{ atom: 0, l: 0, prims: [[1, 1]] }],
        mos,
        meta: { electrons: 3 },
    });
    return describe(m);
}

test("fieldKind classifies orbitals, scalars, grids, and missing fields", () => {
    const mol = makeRestrictedMol({ hasEsp: true });
    assert.equal(fieldKind(mol, "0"), "mo");
    assert.equal(fieldKind(mol, "rho"), "rho");
    assert.equal(fieldKind(mol, "esp"), "esp");
    assert.equal(fieldKind(mol, "spin"), "spin");
    assert.equal(fieldKind(mol, "999"), null);
    assert.equal(fieldKind(mol, ""), null);
    const gridMol = { grid: { channels: ["Density", "ESP"] }, mos: [] };
    assert.equal(fieldKind(gridMol, "0"), "grid");
});

test("fieldRole and resolveFieldKey map frontier roles across restricted and unrestricted molecules", () => {
    const a = makeRestrictedMol({ name: "A", occEnergies: [-0.8, -0.5, -0.3], virtEnergies: [0.1, 0.25] });
    const b = makeRestrictedMol({ name: "B", occEnergies: [-0.9, -0.7, -0.4, -0.2], virtEnergies: [0.05, 0.2, 0.5] });
    const u = makeUnrestrictedMol({ name: "O2" });

    // LUMO on A (index 3) -> LUMO on B (index 4)
    const lumoA = a.mos.find((o) => o.label === "LUMO");
    const roleLumo = fieldRole(a, String(lumoA.index));
    assert.deepEqual(roleLumo, { type: "frontier", family: "LUMO", offset: 0, spin: "α" });
    const resolvedLumoB = resolveFieldKey(b, roleLumo);
    assert.equal(b.mos[Number(resolvedLumoB)].label, "LUMO");

    // HOMO-1 on A -> HOMO-1 on B
    const homo1A = a.mos.find((o) => o.label === "HOMO−1");
    const roleHomo1 = fieldRole(a, String(homo1A.index));
    assert.deepEqual(roleHomo1, { type: "frontier", family: "HOMO", offset: 1, spin: "α" });
    const resolvedHomo1B = resolveFieldKey(b, roleHomo1);
    assert.equal(b.mos[Number(resolvedHomo1B)].label, "HOMO−1");

    // LUMO on restricted A -> β LUMO on unrestricted O2 when preferredSpin = "β"
    const resolvedBetaLumo = resolveFieldKey(u, roleLumo, "β");
    assert.equal(u.mos[Number(resolvedBetaLumo)].label, "β LUMO");

    // β LUMO+1 on unrestricted O2 -> LUMO+1 on restricted B (maps to α spin automatically)
    const betaLumo1 = u.mos.find((o) => o.label === "β LUMO+1");
    const roleBetaLumo1 = fieldRole(u, String(betaLumo1.index));
    const resolvedOnB = resolveFieldKey(b, roleBetaLumo1);
    assert.equal(b.mos[Number(resolvedOnB)].label, "LUMO+1");

    // Out-of-range offset falls back to defaultFieldKey
    const deepRole = { type: "frontier", family: "LUMO", offset: 99, spin: "α" };
    assert.equal(resolveFieldKey(b, deepRole), String(defaultFieldKey(b, 0, "α")));
});

test("resolveFieldKey handles scalar fields and grid channels with fallbacks", () => {
    const withEsp = makeRestrictedMol({ hasEsp: true, complete: true });
    const withoutEsp = makeRestrictedMol({ hasEsp: false, complete: true });
    const u = makeUnrestrictedMol();

    assert.equal(resolveFieldKey(withEsp, fieldRole(withEsp, "esp")), "esp");
    assert.equal(resolveFieldKey(withoutEsp, fieldRole(withEsp, "esp")), String(defaultFieldKey(withoutEsp, 0, "α")));
    assert.equal(resolveFieldKey(withoutEsp, { type: "scalar", key: "rho" }), "rho");
    assert.equal(resolveFieldKey(u, { type: "scalar", key: "spin" }), "spin");
    assert.equal(resolveFieldKey(withoutEsp, { type: "scalar", key: "spin" }), String(defaultFieldKey(withoutEsp, 0, "α")));

    const g1 = { grid: { channels: ["MO 1", "ESP"] }, mos: [] };
    const g2 = { grid: { channels: ["Density", "ESP"] }, mos: [] };
    assert.equal(resolveFieldKey(g2, fieldRole(g1, "1")), "1");
});

test("sortLedgerRows supports asc, desc, default order, and always places missing values last", () => {
    const rows = [
        { order: 0, id: "a", sortValues: { system: "Water", method: "RKS / PBE0", gap: 10.33, dipole: 1.85 } },
        { order: 1, id: "b", sortValues: { system: "bare.xyz", method: "xyz", gap: null, dipole: null } },
        { order: 2, id: "c", sortValues: { system: "1,3-Butadiene", method: "RKS / PBE0", gap: 5.785, dipole: 0 } },
        { order: 3, id: "d", sortValues: { system: "Pyridine", method: "RKS / PBE0", gap: 6.097, dipole: 2.21 } },
    ];

    // Numeric ascending: smallest first, null last
    const gapAsc = sortLedgerRows(rows, { key: "gap", dir: "asc" }).map((r) => r.id);
    assert.deepEqual(gapAsc, ["c", "d", "a", "b"]);

    // Numeric descending: largest first, null STILL last
    const gapDesc = sortLedgerRows(rows, { key: "gap", dir: "desc" }).map((r) => r.id);
    assert.deepEqual(gapDesc, ["a", "d", "c", "b"]);

    // Text ascending & descending
    const sysAsc = sortLedgerRows(rows, { key: "system", dir: "asc" }).map((r) => r.id);
    assert.deepEqual(sysAsc, ["c", "b", "d", "a"]);
    const sysDesc = sortLedgerRows(rows, { key: "system", dir: "desc" }).map((r) => r.id);
    assert.deepEqual(sysDesc, ["a", "d", "b", "c"]);

    // Default insertion order
    const def = sortLedgerRows(rows, { key: null, dir: null }).map((r) => r.id);
    assert.deepEqual(def, ["a", "b", "c", "d"]);
});

test("ledgerFollowupAction recommends ESP, higher basis, or re-run based on dataset metadata", () => {
    // Missing atoms -> null
    assert.equal(ledgerFollowupAction({ atoms: [], hasEsp: false, meta: {} }), null);

    // Without ESP -> recommends ESP
    const noEsp = ledgerFollowupAction({ atoms: [{ z: 8, r: [0, 0, 0] }], hasEsp: false, meta: { basis: "6-31g*" } });
    assert.equal(noEsp.kind, "esp");
    assert.deepEqual(noEsp.options, { esp: true });

    // With ESP at sto-3g -> recommends higher basis 6-31g*
    const sto3gEsp = ledgerFollowupAction({ atoms: [{ z: 8, r: [0, 0, 0] }], hasEsp: true, meta: { basis: "STO-3G" } });
    assert.equal(sto3gEsp.kind, "basis");
    assert.equal(sto3gEsp.basis, "6-31g*");
    assert.deepEqual(sto3gEsp.options, { basis: "6-31g*", esp: true });

    // With ESP at 6-31g* -> recommends higher basis def2-svp
    const splitValenceEsp = ledgerFollowupAction({ atoms: [{ z: 8, r: [0, 0, 0] }], hasEsp: true, meta: { basis: "6-31g(d)" } });
    assert.equal(splitValenceEsp.kind, "basis");
    assert.equal(splitValenceEsp.basis, "def2-svp");

    // With ESP at def2-svp -> recommends generic re-run
    const topBasisEsp = ledgerFollowupAction({ atoms: [{ z: 8, r: [0, 0, 0] }], hasEsp: true, meta: { basis: "def2-SVP" } });
    assert.equal(topBasisEsp.kind, "rerun");
    assert.deepEqual(topBasisEsp.options, { esp: true });
});

test("ledgerFollowupAction prioritizes SCF and spin diagnostics before ESP or basis escalation", () => {
    const atom = [{ z: 8, r: [0, 0, 0] }];

    // Slow SCF on standard convergence -> damped SCF retry even when ESP is missing
    const slowStd = ledgerFollowupAction({
        atoms: atom,
        hasEsp: false,
        meta: { method: "PBE0", basis: "6-31g*", cycles: 48, convergence: "standard" },
    });
    assert.equal(slowStd.kind, "scf_damped");
    assert.equal(slowStd.options.convergence, "damped");
    assert.equal(slowStd.options.esp, false);

    // Slow SCF already on damped -> escalates to second_order (SOSCF)
    const slowDamped = ledgerFollowupAction({
        atoms: atom,
        hasEsp: true,
        meta: { method: "PBE0", basis: "6-31g*", cycles: 52, convergence: "damped" },
    });
    assert.equal(slowDamped.kind, "scf_soscf");
    assert.equal(slowDamped.options.convergence, "second_order");
    assert.equal(slowDamped.options.esp, true);

    // Spin-contaminated HF -> recommends stabilized DFT (PBE0 + damped, upgrades sto-3g -> 6-31g*)
    const spinHf = ledgerFollowupAction({
        atoms: atom,
        unrestricted: true,
        hasEsp: false,
        meta: { method: "UHF", basis: "sto-3g", multiplicity: 2, s2: 1.05, cycles: 12 },
    });
    assert.equal(spinHf.kind, "spin_dft");
    assert.equal(spinHf.options.method, "PBE0");
    assert.equal(spinHf.options.basis, "6-31g*");
    assert.equal(spinHf.options.convergence, "damped");

    // Spin-contaminated DFT at 6-31g* -> basis remediation with damped SCF
    const spinDft = ledgerFollowupAction({
        atoms: atom,
        unrestricted: true,
        hasEsp: true,
        meta: { method: "PBE0", basis: "6-31g*", multiplicity: 3, s2: 2.32, cycles: 14 },
    });
    assert.equal(spinDft.kind, "spin_basis");
    assert.equal(spinDft.options.basis, "def2-svp");
    assert.equal(spinDft.options.convergence, "damped");

    // Spin-contaminated DFT already at def2-svp -> SOSCF spin fix
    const spinTopBasis = ledgerFollowupAction({
        atoms: atom,
        unrestricted: true,
        hasEsp: true,
        meta: { method: "PBE0", basis: "def2-svp", multiplicity: 3, s2: 2.32, cycles: 14 },
    });
    assert.equal(spinTopBasis.kind, "spin_soscf");
    assert.equal(spinTopBasis.options.convergence, "second_order");
});

test("formatDelta formats signed deltas cleanly and handles zero and missing values", () => {
    assert.equal(formatDelta(6.5, 5.0, 4), "+1.5000");
    assert.equal(formatDelta(4.25, 5.0, 4), "-0.7500");
    assert.equal(formatDelta(5.0, 5.0, 4), "0.0000");
    assert.equal(formatDelta(5.00001, 5.0, 4), "0.0000");
    assert.equal(formatDelta(-76.1234567, -76.0, 7), "-0.1234567");
    assert.equal(formatDelta(null, 5.0, 4), "—");
    assert.equal(formatDelta(5.0, NaN, 4), "—");
});

test("findGapExtremes selects lowest-gap and highest-gap eligible rows", () => {
    const rows = [
        { key: "a:α", canCompare: true, gap: 6.1 },
        { key: "b:α", canCompare: false, gap: 2.0 }, // ineligible
        { key: "c:α", canCompare: true, gap: 4.5 },
        { key: "d:α", canCompare: true, gap: 10.3 },
        { key: "e:α", canCompare: true, gap: null },
    ];
    const ext = findGapExtremes(rows);
    assert.equal(ext.lowest.key, "c:α");
    assert.equal(ext.highest.key, "d:α");

    // Fewer than 2 eligible rows -> null
    assert.equal(findGapExtremes([{ key: "a:α", canCompare: true, gap: 5.0 }]), null);
    assert.equal(
        findGapExtremes([
            { key: "a:α", canCompare: true, gap: 5.0 },
            { key: "b:α", canCompare: false, gap: 8.0 },
        ]),
        null,
    );
});

test("summarizeReactivity ranks nucleophilic/electrophilic sites and weakened Mayer bonds (0.10-0.60)", () => {
    const mol = {
        atoms: [
            { z: 6, r: [0, 0, 0] },
            { z: 8, r: [2.3, 0, 0] },
            { z: 1, r: [-1.1, 1.8, 0] },
            { z: 7, r: [-2.4, 0, 0] },
        ],
        meta: {
            charges: [
                [0.41, 0.35],
                [-0.52, -0.48],
                [0.21, 0.19],
                [-0.1, -0.06],
            ],
            bonds: [
                [0, 1, 1.92],
                [0, 2, 0.94],
                [0, 3, 0.42],
                [1, 2, 0.08], // below 0.10
                [2, 3, 0.15], // weakened
            ],
        },
    };
    const summary = summarizeReactivity(mol);
    assert.equal(summary.hasCharges, true);
    assert.equal(summary.hasBonds, true);
    assert.equal(summary.scheme, "Löwdin");
    assert.deepEqual(
        summary.nucleophilic.map((s) => s.label),
        ["O2", "N4"],
    );
    assert.deepEqual(
        summary.electrophilic.map((s) => s.label),
        ["C1", "H3"],
    );
    assert.deepEqual(
        summary.weakBonds.map((b) => [b.pair, b.order]),
        [
            ["H3–N4", 0.15],
            ["C1–N4", 0.42],
        ],
    );
});

test("buildDiagnosticGuidance returns plain-language explanations and recovery actions", () => {
    const contaminatedSlow = {
        unrestricted: true,
        hasEsp: false,
        atoms: [{ z: 8, r: [0, 0, 0] }],
        meta: { method: "HF", basis: "sto-3g", multiplicity: 2, s2: 1.02, cycles: 55, convergence: "standard" },
    };
    const guidance = buildDiagnosticGuidance(contaminatedSlow);
    assert.equal(guidance.notes.length, 2);
    assert.ok(guidance.actions.some((a) => a.options.method === "PBE0" && a.options.convergence === "damped"));
    assert.ok(guidance.actions.some((a) => a.options.convergence === "second_order"));

    const clean = { unrestricted: false, atoms: [{ z: 8, r: [0, 0, 0] }], meta: { cycles: 10 } };
    const cleanGuidance = buildDiagnosticGuidance(clean);
    assert.deepEqual(cleanGuidance, { notes: [], actions: [] });
});
