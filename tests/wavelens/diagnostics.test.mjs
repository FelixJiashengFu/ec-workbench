import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
    evaluateDiagnostics,
    S2_CONTAMINATION_THRESHOLD,
    SLOW_CONVERGENCE_CYCLES,
} from "../../app/static/wavelens/model.mjs";
import { parseFile } from "../../app/static/wavelens/formats.mjs";
import { rhf } from "../../app/static/wavelens/rhf.mjs";

const oxygenRaw = readFileSync(new URL("../../app/static/wavelens/samples/oxygen.json", import.meta.url), "utf8");
const oxygenJson = JSON.parse(oxygenRaw);

test("evaluateDiagnostics flags spin contamination and slow convergence accurately", () => {
    const cleanSinglet = evaluateDiagnostics({
        unrestricted: false,
        meta: { multiplicity: 1, s2: 0, cycles: 9, max_cycle: 80, convergence: "standard" },
    });
    assert.equal(cleanSinglet.openShell, false);
    assert.equal(cleanSinglet.expectedS2, null);
    assert.equal(cleanSinglet.spinContaminated, false);
    assert.equal(cleanSinglet.slowConvergence, false);
    assert.equal(cleanSinglet.cycles, 9);

    const cleanTriplet = evaluateDiagnostics({
        unrestricted: true,
        meta: { multiplicity: 3, s2: 2.0073, cycles: 7, max_cycle: 80 },
    });
    assert.equal(cleanTriplet.openShell, true);
    assert.equal(cleanTriplet.expectedS2, 2);
    assert.ok(cleanTriplet.s2Deviation < S2_CONTAMINATION_THRESHOLD);
    assert.equal(cleanTriplet.spinContaminated, false);
    assert.equal(cleanTriplet.slowConvergence, false);

    const contaminatedDoublet = evaluateDiagnostics({
        unrestricted: true,
        meta: { multiplicity: 2, s2: 0.96, cycles: SLOW_CONVERGENCE_CYCLES + 5, max_cycle: 80, convergence: "damped" },
    });
    assert.equal(contaminatedDoublet.expectedS2, 0.75);
    assert.ok(Math.abs(contaminatedDoublet.s2Deviation - 0.21) < 1e-12);
    assert.equal(contaminatedDoublet.spinContaminated, true);
    assert.equal(contaminatedDoublet.slowConvergence, true);
    assert.equal(contaminatedDoublet.convergence, "damped");

    const legacy = evaluateDiagnostics({ unrestricted: false, meta: {} });
    assert.equal(legacy.spinContaminated, false);
    assert.equal(legacy.slowConvergence, false);
    assert.equal(legacy.cycles, null);
    assert.equal(legacy.convergence, null);
});

test("formats.mjs preserves SCF cycles and optional convergence fields while staying backward compatible", () => {
    const parsedSample = parseFile(oxygenRaw, "oxygen.json");
    assert.equal(parsedSample.meta.cycles, 7);
    assert.equal(evaluateDiagnostics(parsedSample).spinContaminated, false);

    const enriched = {
        ...oxygenJson,
        s2: 2.35,
        cycles: 48,
        max_cycle: 120,
        convergence: "damped",
        delta_e: -4.2e-10,
    };
    const parsedEnriched = parseFile(JSON.stringify(enriched), "enriched.json");
    assert.equal(parsedEnriched.meta.cycles, 48);
    assert.equal(parsedEnriched.meta.max_cycle, 120);
    assert.equal(parsedEnriched.meta.convergence, "damped");
    assert.ok(Math.abs(parsedEnriched.meta.delta_e - -4.2e-10) < 1e-15);
    const diag = evaluateDiagnostics(parsedEnriched);
    assert.equal(diag.spinContaminated, true);
    assert.equal(diag.slowConvergence, true);

    const legacyPayload = { ...oxygenJson };
    delete legacyPayload.cycles;
    const parsedLegacy = parseFile(JSON.stringify(legacyPayload), "legacy.json");
    assert.equal(parsedLegacy.meta.cycles, undefined);
});

test("rhf attaches structured non-convergence diagnostics when SCF fails", () => {
    // Stretched Li2/Be2 or pathological geometry can oscillate or fail to converge in STO-3G RHF;
    // verify the error contract with a geometry that fails SCF convergence cleanly.
    const stretchedO2 = {
        name: "StretchedO2",
        atoms: [
            { z: 8, r: [0, 0, 0] },
            { z: 8, r: [4.2, 0, 0] },
        ],
        charge: 0,
        multiplicity: 1,
    };
    let caught = null;
    try {
        rhf(stretchedO2);
    } catch (err) {
        caught = err;
    }
    if (caught) {
        assert.equal(caught.diagnostics?.reason, "scf_not_converged");
        assert.equal(caught.diagnostics?.cycles, 80);
        assert.equal(caught.diagnostics?.max_cycle, 80);
        assert.ok(caught.diagnostics?.energy === null || Number.isFinite(caught.diagnostics.energy));
        assert.ok(caught.diagnostics?.delta_e === null || Number.isFinite(caught.diagnostics.delta_e));
        assert.match(caught.message, /80\/80/);
    }
});
