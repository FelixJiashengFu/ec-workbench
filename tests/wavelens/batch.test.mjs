import test from "node:test";
import assert from "node:assert/strict";
import {
    BATCH_WORKSPACE_LIMIT,
    ALLOWED_CONVERGENCE,
    formatElapsed,
    batchPhaseLabel,
    formatBatchPhaseText,
    extractPollProgress,
    moleculeSubFraction,
    computeBatchProgress,
    getRetryableRows,
    checkRetryCapacity,
    summarizePreflightSelection,
    trimSelectionToFit,
    shouldAutoFocusBatchResult,
    queuePendingBatch,
    normalizeConvergence,
    normalizeRowDiagnostics,
    createBatchJobError,
    suggestStabilizedConvergence,
    formatBatchFailureStatus,
    clampHandoffCharge,
    clampHandoffMultiplicity,
    inferMultiplicity,
    extractBatchReviewOptions,
    buildCalcHandoff,
    createOpenInCalcButton,
    createInspectRowButton,
    createRetryRowButton,
    createStabilizedRetryButton,
    getCachedRowGeometry,
    normalizeBatchTriage,
    queuePendingHandoff,
} from "../../app/static/wavelens/batch.mjs";
import { composeAccessibleLabel, button } from "../../app/static/wavelens/ui.mjs";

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

test("normalizeConvergence and normalizeBatchTriage preserve valid convergence and default missing/invalid values to standard", () => {
    assert.deepEqual(ALLOWED_CONVERGENCE, ["standard", "damped", "second_order"]);
    assert.equal(normalizeConvergence("standard"), "standard");
    assert.equal(normalizeConvergence("damped"), "damped");
    assert.equal(normalizeConvergence("second_order"), "second_order");
    assert.equal(normalizeConvergence("invalid"), "standard");
    assert.equal(normalizeConvergence(undefined), "standard");

    const baseRow = [{ name: "Water", smiles: "O", status: "8.12 eV", skipped: false }];
    const legacy = normalizeBatchTriage({ method: "PBE0", basis: "6-31g*", esp: false, rows: baseRow });
    assert.equal(legacy.convergence, "standard");

    const damped = normalizeBatchTriage({
        method: "PBE0",
        basis: "6-31g*",
        esp: false,
        convergence: "damped",
        rows: baseRow,
    });
    assert.equal(damped.convergence, "damped");

    const soscf = normalizeBatchTriage({
        method: "B3LYP",
        basis: "def2-svp",
        esp: true,
        convergence: "second_order",
        rows: baseRow,
    });
    assert.equal(soscf.convergence, "second_order");

    const invalid = normalizeBatchTriage({
        method: "HF",
        basis: "sto-3g",
        esp: false,
        convergence: "bogus",
        rows: baseRow,
    });
    assert.equal(invalid.convergence, "standard");
});

test("formatBatchPhaseText and extractPollProgress forward live SCF cycle counts and streaming logs", () => {
    assert.equal(formatBatchPhaseText("scf", 18, 100, "en"), "SCF · cycle 18/100");
    assert.equal(formatBatchPhaseText("scf", 18, 100, "zh-CN"), "SCF 迭代 · 第 18/100 步");
    assert.equal(formatBatchPhaseText("scf", 12, null, "en"), "SCF · cycle 12");
    assert.equal(formatBatchPhaseText("scf", 0, 100, "en"), "SCF");
    assert.equal(formatBatchPhaseText("population", 18, 100, "en"), "Population");

    const extracted = extractPollProgress({
        status: "running",
        progress: { phase: "scf", percent: 42, current: 18, total: 100 },
        logs: ["PySCF · starting", "PySCF · scf · cycle 18 E=-75.1234"],
    });
    assert.deepEqual(extracted, {
        stage: "scf",
        percent: 42,
        current: 18,
        total: 100,
        logs: ["PySCF · starting", "PySCF · scf · cycle 18 E=-75.1234"],
    });

    assert.deepEqual(extractPollProgress({ status: "queued" }), {
        stage: "queued",
        percent: 0,
        current: null,
        total: null,
        logs: null,
    });
    assert.equal(extractPollProgress(null), null);
});

test("createBatchJobError, formatBatchFailureStatus, and suggestStabilizedConvergence preserve and surface SCF diagnostics", () => {
    const snapshot = {
        status: "error",
        error: "SCF did not converge after 100/100 cycles",
        diagnostics: {
            reason: "scf_not_converged",
            cycles: 100,
            max_cycle: 100,
            convergence: "standard",
            energy: -75.12345678,
            delta_e: 1.2e-3,
        },
    };
    const err = createBatchJobError(snapshot);
    assert.equal(err.message, snapshot.error);
    assert.deepEqual(err.diagnostics, snapshot.diagnostics);

    const enStatus = formatBatchFailureStatus(err.message, err.diagnostics, "en");
    assert.match(enStatus, /SCF not converged/);
    assert.match(enStatus, /100\/100/);
    assert.match(enStatus, /E = -75\.123457 Eh/);
    assert.match(enStatus, /ΔE = \+1\.20e-3 Eh/);

    const zhStatus = formatBatchFailureStatus(err.message, err.diagnostics, "zh-CN");
    assert.match(zhStatus, /SCF 未收敛/);
    assert.match(zhStatus, /100\/100/);

    assert.equal(suggestStabilizedConvergence("standard", err.diagnostics), "damped");
    assert.equal(
        suggestStabilizedConvergence("damped", { ...err.diagnostics, convergence: "damped" }),
        "second_order",
    );
    assert.equal(
        suggestStabilizedConvergence("second_order", { ...err.diagnostics, convergence: "second_order" }),
        "damped",
    );
    assert.equal(suggestStabilizedConvergence("damped", null), "damped");
    assert.equal(normalizeRowDiagnostics({}), null);
});

test("buildCalcHandoff carries cloned cachedGeometry and active or stabilized convergence preset", () => {
    const cachedAtoms = [
        ["O", 0, 0, 0],
        ["H", 0.757, 0.586, 0],
        ["H", -0.757, 0.586, 0],
    ];
    const row = {
        name: "Water",
        smiles: "O",
        charge: 0,
        radicalElectrons: 0,
        cachedGeometry: {
            smiles: "O",
            geometry: "ETKDGv3 · MMFF94 #1 · lowest converged",
            atoms: cachedAtoms,
        },
        diagnostics: {
            reason: "scf_not_converged",
            cycles: 100,
            max_cycle: 100,
            convergence: "standard",
            energy: -75.12,
            delta_e: 1e-3,
        },
    };

    const handoff = buildCalcHandoff(row, {
        method: "PBE0",
        basis: "6-31g*",
        esp: false,
        convergence: "standard",
    });
    assert.equal(handoff.convergence, "damped");
    assert.equal(handoff.cachedGeometry.geometry, "ETKDGv3 · MMFF94 #1 · lowest converged");
    assert.deepEqual(handoff.cachedGeometry.atoms, cachedAtoms);
    // Cloned atoms array cannot mutate row cache.
    handoff.cachedGeometry.atoms[0][1] = 42;
    assert.equal(row.cachedGeometry.atoms[0][1], 0);

    // If failed on damped, handoff upgrades to second_order.
    const dampedFailed = buildCalcHandoff(
        { ...row, diagnostics: { ...row.diagnostics, convergence: "damped" } },
        { method: "PBE0", basis: "6-31g*", esp: false, convergence: "damped" },
    );
    assert.equal(dampedFailed.convergence, "second_order");

    // Without scf_not_converged diagnostics, handoff preserves the active convergence preset.
    const healthyHandoff = buildCalcHandoff(
        { ...row, diagnostics: null },
        { method: "B3LYP", basis: "def2-svp", esp: true, convergence: "second_order" },
    );
    assert.equal(healthyHandoff.convergence, "second_order");
    assert.ok(healthyHandoff.cachedGeometry);
});

function withMockDocument(lang, fn) {
    const prevDocument = globalThis.document;
    globalThis.document = {
        documentElement: { lang },
        createElement(tag) {
            const attrs = new Map();
            return {
                tagName: tag.toUpperCase(),
                type: "",
                className: "",
                textContent: "",
                dataset: {},
                onclick: null,
                setAttribute(name, value) {
                    attrs.set(name, String(value));
                },
                getAttribute(name) {
                    return attrs.has(name) ? attrs.get(name) : null;
                },
                hasAttribute(name) {
                    return attrs.has(name);
                },
            };
        },
    };
    try {
        return fn();
    } finally {
        if (prevDocument === undefined) delete globalThis.document;
        else globalThis.document = prevDocument;
    }
}

test("composeAccessibleLabel formats label-prefixed names with middle dot separator", () => {
    assert.equal(composeAccessibleLabel("Open in Calculate", "Benzene"), "Open in Calculate · Benzene");
    assert.equal(composeAccessibleLabel("在计算器打开", "Benzene"), "在计算器打开 · Benzene");
    assert.equal(composeAccessibleLabel("  Open in Calculate  ", "  Water  "), "Open in Calculate · Water");
    assert.equal(composeAccessibleLabel("Open in Calculate", ""), "Open in Calculate");
    assert.equal(composeAccessibleLabel("Open in Calculate", "   "), "Open in Calculate");
    assert.equal(composeAccessibleLabel("", "Benzene"), "Benzene");
    assert.equal(composeAccessibleLabel("", ""), "");
});

test("ui button helper applies context-prefixed aria-label only when context is non-empty", () => {
    withMockDocument("en", () => {
        const plain = button("Open in Calculate", () => {}, "batch-open-calc");
        assert.equal(plain.textContent, "Open in Calculate");
        assert.equal(plain.getAttribute("aria-label"), null);

        const contextual = button("Open in Calculate", () => {}, "batch-open-calc", { context: "Benzene" });
        assert.equal(contextual.textContent, "Open in Calculate");
        assert.equal(contextual.getAttribute("aria-label"), "Open in Calculate · Benzene");
        assert.ok(contextual.getAttribute("aria-label").startsWith(contextual.textContent));
    });
});

test("createOpenInCalcButton prefixes aria-label with exact visible label in English and Chinese", () => {
    const row = { name: "Benzene", smiles: "c1ccccc1", charge: 0, radicalElectrons: 0 };
    const run = { method: "PBE0", basis: "6-31g*", esp: true };

    for (const [lang, expectedLabel] of [
        ["en", "Open in Calculate"],
        ["zh-CN", "在计算器打开"],
    ]) {
        withMockDocument(lang, () => {
            const received = [];
            const batchBtn = createOpenInCalcButton(row, run, (payload) => received.push(payload), "batch-open-calc");
            assert.equal(batchBtn.className, "batch-open-calc");
            assert.equal(batchBtn.textContent, expectedLabel);
            assert.equal(batchBtn.getAttribute("aria-label"), `${expectedLabel} · Benzene`);
            assert.ok(batchBtn.getAttribute("aria-label").startsWith(batchBtn.textContent));
            batchBtn.onclick();
            assert.equal(received.length, 1);
            assert.equal(received[0].name, "Benzene");
            assert.equal(received[0].smiles, "c1ccccc1");

            const pfBtn = createOpenInCalcButton(
                { name: "Hydroxide", smiles: "[OH-]" },
                () => ({ method: "B3LYP", basis: "sto-3g", esp: false, charge: -1, radicalElectrons: 0 }),
                (payload) => received.push(payload),
                "pf-open-calc",
                "pf-calc-2",
            );
            assert.equal(pfBtn.className, "pf-open-calc");
            assert.equal(pfBtn.dataset.focusKey, "pf-calc-2");
            assert.equal(pfBtn.textContent, expectedLabel);
            assert.equal(pfBtn.getAttribute("aria-label"), `${expectedLabel} · Hydroxide`);
            assert.ok(pfBtn.getAttribute("aria-label").startsWith(pfBtn.textContent));
            pfBtn.onclick();
            assert.equal(received.length, 2);
            assert.equal(received[1].charge, -1);
            assert.equal(received[1].multiplicity, 1);
        });
    }
});

test("stabilized retry buttons prefix aria-label with exact visible label in English and Chinese", () => {
    const row = { name: "Benzene", smiles: "c1ccccc1" };
    const cases = [
        ["en", "damped", "Retry damped SCF"],
        ["en", "second_order", "Retry SOSCF"],
        ["zh-CN", "damped", "阻尼 SCF 重试"],
        ["zh-CN", "second_order", "二阶 SOSCF 重试"],
    ];

    for (const [lang, preset, expectedLabel] of cases) {
        withMockDocument(lang, () => {
            let calls = 0;
            const btn = createStabilizedRetryButton(row, preset, () => {
                calls += 1;
            });
            assert.equal(btn.className, "batch-retry-stabilized");
            assert.equal(btn.textContent, expectedLabel);
            assert.equal(btn.getAttribute("aria-label"), `${expectedLabel} · Benzene`);
            assert.ok(btn.getAttribute("aria-label").startsWith(btn.textContent));
            btn.onclick();
            assert.equal(calls, 1);

            const unnamed = createStabilizedRetryButton({ name: "" }, preset, () => {});
            assert.equal(unnamed.textContent, expectedLabel);
            assert.equal(unnamed.getAttribute("aria-label"), null);
        });
    }
});

test("batch row inspect and retry buttons prefix aria-label with exact visible label in English and Chinese", () => {
    const row = { name: "Benzene", smiles: "c1ccccc1" };
    const cases = [
        ["en", "Inspect", "Retry"],
        ["zh-CN", "查看", "重试"],
    ];

    for (const [lang, expectedInspect, expectedRetry] of cases) {
        withMockDocument(lang, () => {
            let inspected = 0;
            let retried = 0;
            const inspectBtn = createInspectRowButton(row, () => {
                inspected += 1;
            });
            assert.equal(inspectBtn.className, "batch-inspect");
            assert.equal(inspectBtn.textContent, expectedInspect);
            assert.equal(inspectBtn.getAttribute("aria-label"), `${expectedInspect} · Benzene`);
            assert.ok(inspectBtn.getAttribute("aria-label").startsWith(inspectBtn.textContent));
            inspectBtn.onclick();
            assert.equal(inspected, 1);

            const retryBtn = createRetryRowButton(row, () => {
                retried += 1;
            });
            assert.equal(retryBtn.className, "batch-retry");
            assert.equal(retryBtn.textContent, expectedRetry);
            assert.equal(retryBtn.getAttribute("aria-label"), `${expectedRetry} · Benzene`);
            assert.ok(retryBtn.getAttribute("aria-label").startsWith(retryBtn.textContent));
            retryBtn.onclick();
            assert.equal(retried, 1);

            assert.equal(createInspectRowButton({ name: "   " }, () => {}).getAttribute("aria-label"), null);
            assert.equal(createRetryRowButton({}, () => {}).getAttribute("aria-label"), null);
        });
    }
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
