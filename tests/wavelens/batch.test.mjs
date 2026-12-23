import test from "node:test";
import assert from "node:assert/strict";
import {
    BATCH_WORKSPACE_LIMIT,
    formatElapsed,
    batchPhaseLabel,
    moleculeSubFraction,
    computeBatchProgress,
    getRetryableRows,
    checkRetryCapacity,
    summarizePreflightSelection,
    trimSelectionToFit,
    shouldAutoFocusBatchResult,
    queuePendingBatch,
    clampHandoffCharge,
    clampHandoffMultiplicity,
    inferMultiplicity,
    extractBatchReviewOptions,
    buildCalcHandoff,
    getCachedRowGeometry,
    normalizeBatchTriage,
    queuePendingHandoff,
} from "../../app/static/wavelens/batch.mjs";

test("formatElapsed renders m:ss and h:mm:ss cleanly", () => {
    assert.equal(formatElapsed(0), "0:00");
    assert.equal(formatElapsed(999), "0:00");
    assert.equal(formatElapsed(1000), "0:01");
    assert.equal(formatElapsed(18_400), "0:18");
    assert.equal(formatElapsed(65_000), "1:05");
    assert.equal(formatElapsed(3_661_000), "1:01:01");
    assert.equal(formatElapsed(-500), "0:00");
});

test("batchPhaseLabel returns bilingual labels for all PySCF and conformer stages", () => {
    const expected = [
        ["conformers", "构象生成", "Conformers"],
        ["queued", "排队中", "Queued"],
        ["starting", "启动中", "Starting"],
        ["scf", "SCF 迭代", "SCF"],
        ["population", "布居分析", "Population"],
        ["molden", "波函数导出", "Molden"],
        ["esp", "静电势", "ESP"],
        ["done", "完成", "Done"],
        ["running", "计算中", "Running"],
    ];
    for (const [phase, zh, en] of expected) {
        assert.equal(batchPhaseLabel(phase, "zh-CN"), zh);
        assert.equal(batchPhaseLabel(phase, "en"), en);
    }
    assert.equal(batchPhaseLabel("custom_stage", "en"), "custom_stage");
    assert.equal(batchPhaseLabel("custom_stage", "zh-CN"), "custom_stage");
});

test("moleculeSubFraction and computeBatchProgress advance monotonically across phases and molecules", () => {
    const stages = [
        ["conformers", 0],
        ["queued", 0],
        ["starting", 5],
        ["scf", 25],
        ["population", 80],
        ["molden", 85],
        ["esp", 90],
        ["done", 100],
    ];

    // Single molecule slice: conformers in (0, 0.1], backend percent mapped to [0.1, 1.0].
    const fracs = stages.map(([stage, pct]) => moleculeSubFraction(stage, pct));
    assert.ok(fracs[0] > 0 && fracs[0] <= 0.1, `conformers fraction ${fracs[0]} should be in (0, 0.1]`);
    assert.equal(fracs[1], 0.1);
    assert.ok(Math.abs(fracs[2] - 0.145) < 1e-9);
    assert.ok(Math.abs(fracs[3] - 0.325) < 1e-9);
    assert.ok(Math.abs(fracs[4] - 0.82) < 1e-9);
    assert.ok(Math.abs(fracs[5] - 0.865) < 1e-9);
    assert.ok(Math.abs(fracs[6] - 0.91) < 1e-9);
    assert.equal(fracs[7], 1);

    for (let i = 1; i < fracs.length; i++) {
        assert.ok(fracs[i] > fracs[i - 1], `fraction should increase: ${fracs[i - 1]} -> ${fracs[i]}`);
    }

    // Multi-molecule (N = 3) overall progress advances strictly monotonically across molecules.
    let prev = -1;
    for (let done = 0; done < 3; done++) {
        for (const frac of fracs) {
            const overall = computeBatchProgress(done, 3, frac);
            assert.ok(overall >= prev, `overall progress should be monotonic: ${prev} -> ${overall}`);
            assert.ok(overall >= 0 && overall <= 100);
            prev = overall;
        }
    }
    assert.equal(prev, 100);
    assert.equal(computeBatchProgress(0, 0, 0.5), 0);
});

test("getRetryableRows identifies only non-skipped rows without datasetId", () => {
    const rows = [
        { name: "Done", skipped: false, datasetId: "ds-1", status: "8.12345 eV" },
        { name: "Failed", skipped: false, datasetId: null, status: "SCF did not converge" },
        { name: "Stopped", skipped: false, status: "Stopped" },
        { name: "Skipped", skipped: true, status: "Skipped · Atom limit" },
    ];
    const retryable = getRetryableRows(rows);
    assert.deepEqual(
        retryable.map((r) => r.name),
        ["Failed", "Stopped"],
    );
});

test("checkRetryCapacity enforces the 16-dataset workspace limit", () => {
    assert.equal(BATCH_WORKSPACE_LIMIT, 16);
    assert.deepEqual(checkRetryCapacity(14, 2), { ok: true, loaded: 14, needed: 2, limit: 16 });
    assert.deepEqual(checkRetryCapacity(15, 2), { ok: false, loaded: 15, needed: 2, limit: 16 });
    assert.deepEqual(checkRetryCapacity(16, 1), { ok: false, loaded: 16, needed: 1, limit: 16 });
    assert.deepEqual(checkRetryCapacity(1, 12), { ok: true, loaded: 1, needed: 12, limit: 16 });
});

test("summarizePreflightSelection counts eligible, selected, excluded, and skipped rows", () => {
    const evaluated = [
        { eligible: true, included: true },
        { eligible: true, included: false },
        { eligible: true, included: true },
        { eligible: false, included: false },
        { eligible: null, included: true },
    ];
    assert.deepEqual(summarizePreflightSelection(evaluated), {
        eligibleCount: 3,
        readyCount: 2,
        excludedCount: 1,
        skipCount: 1,
    });
});

test("trimSelectionToFit keeps only as many checked eligible rows as fit within 16 datasets", () => {
    const evaluated = [
        { eligible: true, included: true },
        { eligible: false, included: false },
        { eligible: true, included: false },
        { eligible: true, included: true },
        { eligible: true, included: true },
        { eligible: true, included: true },
    ];
    // 14 loaded -> 2 slots available; keeps index 0 and 3, unchecks 4 and 5, preserves unchecked index 2.
    assert.deepEqual(trimSelectionToFit(evaluated, 14, 16), [true, false, false, true, false, false]);
    // 16 loaded -> 0 slots available; unchecks all eligible rows.
    assert.deepEqual(trimSelectionToFit(evaluated, 16, 16), [false, false, false, false, false, false]);
});

test("shouldAutoFocusBatchResult activates only when a dataset completed and user did not switch", () => {
    assert.equal(
        shouldAutoFocusBatchResult({
            firstCompletedId: "m2",
            userSwitched: false,
            initialActiveId: "m1",
            currentActiveId: "m1",
        }),
        true,
    );
    assert.equal(
        shouldAutoFocusBatchResult({
            firstCompletedId: null,
            userSwitched: false,
            initialActiveId: "m1",
            currentActiveId: "m1",
        }),
        false,
    );
    assert.equal(
        shouldAutoFocusBatchResult({
            firstCompletedId: "m2",
            userSwitched: true,
            initialActiveId: "m1",
            currentActiveId: "m1",
        }),
        false,
    );
    assert.equal(
        shouldAutoFocusBatchResult({
            firstCompletedId: "m2",
            userSwitched: false,
            initialActiveId: "m1",
            currentActiveId: "m3",
        }),
        false,
    );
});

test("queuePendingBatch buffers incoming batches and flags single-slot replacement", () => {
    const first = queuePendingBatch(null, [{ name: "Water", smiles: "O" }]);
    assert.equal(first.replaced, false);
    assert.deepEqual(first.pending, [{ name: "Water", smiles: "O" }]);

    const second = queuePendingBatch(first.pending, [
        { name: "Methane", smiles: "C" },
        { name: "Ethane", smiles: "CC" },
    ]);
    assert.equal(second.replaced, true);
    assert.equal(second.pending.length, 2);
    assert.equal(second.pending[0].name, "Methane");
});

test("clampHandoffCharge and inferMultiplicity clamp values to Calculate dropdown bounds", () => {
    assert.equal(clampHandoffCharge(0), 0);
    assert.equal(clampHandoffCharge(-1), -1);
    assert.equal(clampHandoffCharge(2), 2);
    assert.equal(clampHandoffCharge(-9), -5);
    assert.equal(clampHandoffCharge(12), 5);
    assert.equal(clampHandoffCharge(undefined), 0);
    assert.equal(clampHandoffCharge("not-a-number"), 0);

    assert.equal(inferMultiplicity(0), 1);
    assert.equal(inferMultiplicity(1), 2);
    assert.equal(inferMultiplicity(2), 3);
    assert.equal(inferMultiplicity(6), 7);
    assert.equal(inferMultiplicity(10), 7);
    assert.equal(inferMultiplicity(-3), 1);
    assert.equal(inferMultiplicity(undefined), 1);
});

test("buildCalcHandoff populates charge and inferred multiplicity from preflight or row metadata", () => {
    const ion = buildCalcHandoff(
        { name: "Hydroxide", smiles: "[OH-]" },
        { method: "PBE0", basis: "6-31g*", esp: true, charge: -1, radicalElectrons: 0 },
    );
    assert.deepEqual(ion, {
        name: "Hydroxide",
        smiles: "[OH-]",
        method: "PBE0",
        basis: "6-31g*",
        esp: true,
        charge: -1,
        multiplicity: 1,
    });

    const radical = buildCalcHandoff(
        { name: "MethylRad", smiles: "[CH3]", charge: 0, radicalElectrons: 1 },
        { method: "B3LYP", basis: "sto-3g", esp: false },
    );
    assert.deepEqual(radical, {
        name: "MethylRad",
        smiles: "[CH3]",
        method: "B3LYP",
        basis: "sto-3g",
        esp: false,
        charge: 0,
        multiplicity: 2,
    });
});

test("getCachedRowGeometry returns cloned geometry on SMILES match and null on mismatch or invalid cache", () => {
    const row = {
        name: "Water",
        smiles: "O",
        cachedGeometry: {
            smiles: "O",
            geometry: "ETKDGv3 · MMFF94 #1 · lowest converged",
            atoms: [
                ["O", 0, 0, 0],
                ["H", 0.757, 0.586, 0],
            ],
        },
    };
    const hit = getCachedRowGeometry(row);
    assert.ok(hit);
    assert.equal(hit.geometry, "ETKDGv3 · MMFF94 #1 · lowest converged");
    assert.deepEqual(hit.atoms, [
        ["O", 0, 0, 0],
        ["H", 0.757, 0.586, 0],
    ]);
    // Mutating returned array does not corrupt cached geometry.
    hit.atoms[0][1] = 99;
    assert.equal(row.cachedGeometry.atoms[0][1], 0);

    // Changed SMILES invalidates cache.
    assert.equal(getCachedRowGeometry({ ...row, smiles: "C" }), null);
    // Missing atoms invalidates cache.
    assert.equal(getCachedRowGeometry({ smiles: "O", cachedGeometry: { smiles: "O", geometry: "g", atoms: [] } }), null);
});

test("normalizeBatchTriage bounds rows to 12, validates fields, and strips bulky atoms/cachedGeometry", () => {
    const rawRows = Array.from({ length: 15 }, (_, i) => ({
        name: `Mol_${i + 1}`,
        smiles: "C".repeat(i + 1),
        status: i === 0 ? "8.12345 eV" : i === 1 ? "Skipped · Non-neutral charge (-1)" : "SCF failed",
        skipped: i === 1,
        jobId: i === 0 ? "qm-1" : i === 1 ? "qm-ignored" : null,
        charge: i === 1 ? -1 : 0,
        radicalElectrons: i === 2 ? 1 : 0,
        datasetId: "ephemeral-ds-1",
        atoms: [["C", 0, 0, 0]],
        cachedGeometry: { smiles: "C", geometry: "g", atoms: [["C", 0, 0, 0]] },
        result:
            i === 0
                ? {
                      name: "Mol_1",
                      smiles: "C",
                      qm_source: "PySCF · B3LYP/sto-3g",
                      qm_homo: -10.2,
                      qm_lumo: 2.1,
                      qm_gap: 12.3,
                  }
                : null,
    }));

    const normalized = normalizeBatchTriage({
        method: "B3LYP",
        basis: "sto-3g",
        esp: true,
        rows: rawRows,
    });
    assert.ok(normalized);
    assert.equal(normalized.method, "B3LYP");
    assert.equal(normalized.basis, "sto-3g");
    assert.equal(normalized.esp, true);
    assert.equal(normalized.rows.length, 12);

    // Completed row keeps jobId and result, strips atoms/cachedGeometry/datasetId
    assert.equal(normalized.rows[0].jobId, "qm-1");
    assert.equal(normalized.rows[0].result.qm_gap, 12.3);
    assert.equal("atoms" in normalized.rows[0], false);
    assert.equal("cachedGeometry" in normalized.rows[0], false);
    assert.equal("datasetId" in normalized.rows[0], false);

    // Skipped row drops jobId/result and preserves charge
    assert.equal(normalized.rows[1].skipped, true);
    assert.equal(normalized.rows[1].jobId, null);
    assert.equal(normalized.rows[1].charge, -1);

    // Radical row preserves radicalElectrons
    assert.equal(normalized.rows[2].radicalElectrons, 1);

    // Invalid inputs return null
    assert.equal(normalizeBatchTriage(null), null);
    assert.equal(normalizeBatchTriage({ rows: [] }), null);
    assert.equal(normalizeBatchTriage({ rows: [{ name: "Bad", smiles: "not valid smiles" }] }), null);
});

test("queuePendingHandoff supports single-molecule and batch payloads with single-slot replacement", () => {
    const first = queuePendingHandoff(null, { kind: "single", payload: { name: "Aspirin", smiles: "CC(=O)Oc1ccccc1C(=O)O" } });
    assert.equal(first.replaced, false);
    assert.equal(first.pending.kind, "single");
    assert.equal(first.pending.name, "Aspirin");
    assert.equal(first.pending.payload.smiles, "CC(=O)Oc1ccccc1C(=O)O");

    // Newer batch replaces queued single-molecule handoff
    const second = queuePendingHandoff(first.pending, {
        kind: "batch",
        rows: [
            { name: "Water", smiles: "O" },
            { name: "Methane", smiles: "C" },
        ],
    });
    assert.equal(second.replaced, true);
    assert.equal(second.pending.kind, "batch");
    assert.equal(second.pending.count, 2);

    // Newer single-molecule handoff replaces queued batch
    const third = queuePendingHandoff(second.pending, { kind: "single", payload: { name: "Benzene", smiles: "c1ccccc1" } });
    assert.equal(third.replaced, true);
    assert.equal(third.pending.kind, "single");
    assert.equal(third.pending.name, "Benzene");
});

test("extractBatchReviewOptions sanitizes allowed settings and batchMeta", () => {
    assert.equal(extractBatchReviewOptions(null), null);
    assert.equal(extractBatchReviewOptions({ method: "INVALID", basis: "bad", esp: "yes" }), null);
    assert.deepEqual(
        extractBatchReviewOptions({
            method: "B3LYP",
            basis: "def2-svp",
            esp: true,
            batchMeta: { totalUnique: 18, truncatedCount: 2, mixedSettings: true, nonNeutralCount: 1 },
        }),
        {
            method: "B3LYP",
            basis: "def2-svp",
            esp: true,
            batchMeta: { totalUnique: 18, truncatedCount: 2, mixedSettings: true, nonNeutralCount: 1 },
        },
    );
});

test("queuePendingHandoff preserves historical batch review options when busy", () => {
    const queued = queuePendingHandoff(null, {
        kind: "batch",
        rows: [{ name: "Water", smiles: "O" }],
        options: {
            method: "B3LYP",
            basis: "def2-svp",
            esp: true,
            batchMeta: { totalUnique: 18, truncatedCount: 2, mixedSettings: false, nonNeutralCount: 0 },
        },
    });
    assert.equal(queued.replaced, false);
    assert.equal(queued.pending.kind, "batch");
    assert.deepEqual(queued.pending.options, {
        method: "B3LYP",
        basis: "def2-svp",
        esp: true,
        batchMeta: { totalUnique: 18, truncatedCount: 2, mixedSettings: false, nonNeutralCount: 0 },
    });
});

test("buildCalcHandoff preserves explicit historical charge and multiplicity", () => {
    assert.equal(clampHandoffMultiplicity(3), 3);
    assert.equal(clampHandoffMultiplicity(99), 7);
    assert.equal(clampHandoffMultiplicity(0), 1);

    const triplet = buildCalcHandoff(
        { name: "TripletO2", smiles: "O=O", charge: 0, multiplicity: 3 },
        { method: "B3LYP", basis: "def2-svp", esp: true, charge: 0, multiplicity: 3, radicalElectrons: 0 },
    );
    assert.deepEqual(triplet, {
        name: "TripletO2",
        smiles: "O=O",
        method: "B3LYP",
        basis: "def2-svp",
        esp: true,
        charge: 0,
        multiplicity: 3,
    });

    const cation = buildCalcHandoff(
        { name: "BenzeneCation", smiles: "c1ccccc1", charge: 1, multiplicity: 2 },
        { method: "PBE0", basis: "6-31g*", esp: false },
    );
    assert.equal(cation.charge, 1);
    assert.equal(cation.multiplicity, 2);
});
