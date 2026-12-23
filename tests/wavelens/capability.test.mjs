import test from "node:test";
import assert from "node:assert/strict";
import {
    aoCount,
    evaluateCapability,
    evaluatePreflightRow,
    suggestBatchBasis,
    peekQuantumStatus,
    fetchQuantumStatus,
    resetQuantumStatusCache,
} from "../../app/static/wavelens/capability.mjs";
import {
    CALC_PREFS_KEY,
    loadCalcPrefs,
    saveCalcPrefs,
    SHORTCUT_PREFS_KEY,
    loadShortcutPrefs,
    saveShortcutPrefs,
} from "../../app/static/wavelens/ui.mjs";

const makeAtoms = (zs) => zs.map((z, i) => ({ z, r: [i * 3.0, 0, 0] }));

test("exact spherical AO counts for sto-3g, 6-31g*, and def2-svp across H-Ar", () => {
    // Matches PySCF sample molecules in 6-31g*
    assert.equal(aoCount(makeAtoms([8, 1, 1]), "6-31g*"), 18); // water
    assert.equal(aoCount(makeAtoms([8, 8]), "6-31g*"), 28); // oxygen
    assert.equal(aoCount(makeAtoms([6, 8, 1, 1]), "6-31g*"), 32); // formaldehyde
    assert.equal(aoCount(makeAtoms([6, 6, 6, 6, 1, 1, 1, 1, 1, 1]), "6-31g*"), 68); // butadiene
    assert.equal(aoCount(makeAtoms([7, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1]), "6-31g*"), 94); // pyridine

    // sto-3g across periods 1-3
    assert.equal(aoCount(makeAtoms([1, 2]), "sto-3g"), 2);
    assert.equal(aoCount(makeAtoms([3, 6, 10]), "sto-3g"), 15);
    assert.equal(aoCount(makeAtoms([11, 16, 18]), "sto-3g"), 27);

    // def2-svp across periods 1-3
    assert.equal(aoCount(makeAtoms([1, 2]), "def2-svp"), 10);
    assert.equal(aoCount(makeAtoms([3, 4]), "def2-svp"), 18);
    assert.equal(aoCount(makeAtoms([6, 8, 1, 1]), "def2-svp"), 38);
    assert.equal(aoCount(makeAtoms([16, 17, 18]), "def2-svp"), 54);

    // Unsupported element beyond Ar or unknown basis returns null
    assert.equal(aoCount(makeAtoms([35]), "6-31g*"), null);
    assert.equal(aoCount(makeAtoms([6]), "cc-pvtz"), null);
});

test("Browser RHF limits block >36 AOs, Z>10, M>1, and missing virtual orbitals", () => {
    // 8 carbons = 40 STO-3G AOs (>36)
    const bigC = evaluateCapability({
        atoms: makeAtoms([6, 6, 6, 6, 6, 6, 6, 6]),
        charge: 0,
        multiplicity: 1,
        basis: "sto-3g",
        engine: "browser",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(bigC.canSubmit, false);
    assert.ok(bigC.blockers.some((b) => b.code === "ao_limit"));
    assert.equal(bigC.recommendedEngine, "local");

    // Same molecule when PySCF is unavailable -> recommends deck export
    const bigCNoPyscf = evaluateCapability({
        atoms: makeAtoms([6, 6, 6, 6, 6, 6, 6, 6]),
        charge: 0,
        multiplicity: 1,
        basis: "sto-3g",
        engine: "browser",
        localAvailable: false,
        pyscfState: "unavailable",
    });
    assert.equal(bigCNoPyscf.canSubmit, false);
    assert.equal(bigCNoPyscf.recommendedEngine, "deck");

    // Element above Ne (S, Z=16)
    const h2s = evaluateCapability({
        atoms: makeAtoms([16, 1, 1]),
        charge: 0,
        multiplicity: 1,
        basis: "sto-3g",
        engine: "browser",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(h2s.canSubmit, false);
    assert.ok(h2s.blockers.some((b) => b.code === "element_limit"));
    assert.deepEqual(h2s.unsupportedForBrowser, ["S"]);
    assert.equal(h2s.recommendedEngine, "local");

    // Multiplicity > 1 (triplet O2)
    const tripletO2 = evaluateCapability({
        atoms: makeAtoms([8, 8]),
        charge: 0,
        multiplicity: 3,
        basis: "sto-3g",
        engine: "browser",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(tripletO2.canSubmit, false);
    assert.ok(tripletO2.blockers.some((b) => b.code === "multiplicity"));
    assert.equal(tripletO2.recommendedEngine, "local");

    // No virtual orbitals in STO-3G (single He atom: 2 e-, 1 occ, 1 AO)
    const helium = evaluateCapability({
        atoms: makeAtoms([2]),
        charge: 0,
        multiplicity: 1,
        basis: "sto-3g",
        engine: "browser",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(helium.canSubmit, false);
    assert.ok(helium.blockers.some((b) => b.code === "no_virtual_orbitals"));
});

test("Desktop PySCF limits block >48 atoms, >160 electrons, >400 AOs, and Z>18", () => {
    // >48 atoms (49 H atoms, +1 charge -> 48 electrons, even)
    const manyH = evaluateCapability({
        atoms: makeAtoms(Array(49).fill(1)),
        charge: 1,
        multiplicity: 1,
        basis: "sto-3g",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(manyH.canSubmit, false);
    assert.ok(manyH.blockers.some((b) => b.code === "atom_limit"));
    assert.equal(manyH.recommendedEngine, "deck");

    // >160 electrons (11 Ar atoms = 198 e-)
    const heavyAr = evaluateCapability({
        atoms: makeAtoms(Array(11).fill(18)),
        charge: 0,
        multiplicity: 1,
        basis: "sto-3g",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(heavyAr.canSubmit, false);
    assert.ok(heavyAr.blockers.some((b) => b.code === "electron_limit"));
    assert.equal(heavyAr.recommendedEngine, "deck");

    // >400 AOs in def2-svp (25 C + 22 H = 47 atoms, 172 e- -> wait use 20 C + 26 H = 46 atoms, 146 e-:
    // def2-svp = 20*14 + 26*5 = 280 + 130 = 410 AOs > 400; 6-31g* = 20*14 + 26*2 = 332 AOs <= 400!)
    const overAO = evaluateCapability({
        atoms: makeAtoms([...Array(20).fill(6), ...Array(26).fill(1)]),
        charge: 0,
        multiplicity: 1,
        basis: "def2-svp",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(overAO.canSubmit, false);
    assert.equal(overAO.basisAO, 410);
    assert.ok(overAO.blockers.some((b) => b.code === "ao_limit"));
    assert.equal(overAO.smallerBasisSuggestion, "6-31g*");

    // Element above Ar (Br, Z=35)
    const hbr = evaluateCapability({
        atoms: makeAtoms([35, 1]),
        charge: 0,
        multiplicity: 1,
        basis: "6-31g*",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(hbr.canSubmit, false);
    assert.ok(hbr.blockers.some((b) => b.code === "element_limit"));
    assert.deepEqual(hbr.unsupportedForLocal, ["Br"]);
    assert.equal(hbr.recommendedEngine, "deck");

    // While pyscfState is checking, canSubmit is false but no unavailable blocker
    const checking = evaluateCapability({
        atoms: makeAtoms([8, 1, 1]),
        charge: 0,
        multiplicity: 1,
        basis: "6-31g*",
        engine: "local",
        localAvailable: true,
        pyscfState: "checking",
    });
    assert.equal(checking.canSubmit, false);
    assert.equal(checking.blockers.length, 0);
});

test("evaluatePreflightRow updates eligibility when switching basis", () => {
    const row = {
        electrons: 146,
        ao_count: 332,
        ao_by_basis: { "sto-3g": 126, "6-31g*": 332, "def2-svp": 410 },
        reasons: [],
    };
    assert.deepEqual(evaluatePreflightRow(row, "6-31g*"), { eligible: true, ao: 332, reasons: [] });
    assert.deepEqual(evaluatePreflightRow(row, "def2-svp"), { eligible: false, ao: 410, reasons: ["ao_limit"] });
    assert.deepEqual(evaluatePreflightRow(row, "sto-3g"), { eligible: true, ao: 126, reasons: [] });
});

test("suggestBatchBasis recommends 6-31g* or sto-3g when rows fail only ao_limit", () => {
    const small = {
        electrons: 10,
        ao_by_basis: { "sto-3g": 7, "6-31g*": 18, "def2-svp": 24 },
        reasons: [],
    };
    const medBlockedInDef2 = {
        electrons: 146,
        ao_by_basis: { "sto-3g": 126, "6-31g*": 332, "def2-svp": 410 },
        reasons: ["ao_limit"],
    };
    const bigNeedsSto3g = {
        electrons: 158,
        ao_by_basis: { "sto-3g": 160, "6-31g*": 430, "def2-svp": 510 },
        reasons: ["ao_limit"],
    };
    const stereoAndAo = {
        electrons: 146,
        ao_by_basis: { "sto-3g": 126, "6-31g*": 332, "def2-svp": 410 },
        reasons: ["unspecified_stereo", "ao_limit"],
    };

    // def2-svp -> prefers 6-31g* when 6-31g* unlocks at least one row
    assert.deepEqual(suggestBatchBasis([medBlockedInDef2, bigNeedsSto3g], "def2-svp"), {
        basis: "6-31g*",
        currentReady: 0,
        nextReady: 1,
        unlocked: 1,
        aoBlocked: 2,
        total: 2,
    });

    // def2-svp -> jumps straight to sto-3g when 6-31g* unlocks nothing
    assert.deepEqual(suggestBatchBasis([bigNeedsSto3g], "def2-svp"), {
        basis: "sto-3g",
        currentReady: 0,
        nextReady: 1,
        unlocked: 1,
        aoBlocked: 1,
        total: 1,
    });

    // 6-31g* partial unlock -> suggests sto-3g for remaining AO-blocked rows
    assert.deepEqual(suggestBatchBasis([small, bigNeedsSto3g], "6-31g*"), {
        basis: "sto-3g",
        currentReady: 1,
        nextReady: 2,
        unlocked: 1,
        aoBlocked: 1,
        total: 2,
    });

    // Rows blocked by non-AO reasons in addition to ao_limit do not trigger suggestion
    assert.equal(suggestBatchBasis([small, stereoAndAo], "def2-svp"), null);

    // Already at sto-3g or no rows blocked by ao_limit -> null
    assert.equal(suggestBatchBasis([bigNeedsSto3g], "sto-3g"), null);
    assert.equal(suggestBatchBasis([small], "def2-svp"), null);
    assert.equal(suggestBatchBasis([], "6-31g*"), null);
});

test("quantum/status cache deduplicates requests and retries after transient errors", async () => {
    resetQuantumStatusCache();
    assert.equal(peekQuantumStatus(), null);

    let calls = 0;
    const okApi = async (path) => {
        calls++;
        assert.equal(path, "quantum/status");
        return { configured: true };
    };
    const [a, b] = await Promise.all([fetchQuantumStatus(okApi), fetchQuantumStatus(okApi)]);
    assert.equal(calls, 1);
    assert.equal(a.configured, true);
    assert.equal(b.configured, true);
    assert.deepEqual(peekQuantumStatus(), { configured: true });

    // Subsequent call uses cache without calling API
    const c = await fetchQuantumStatus(okApi);
    assert.equal(calls, 1);
    assert.equal(c.configured, true);

    // Transient error is not cached
    resetQuantumStatusCache();
    let attempts = 0;
    const flakyApi = async () => {
        attempts++;
        if (attempts === 1) throw new Error("temporary");
        return { configured: false };
    };
    await assert.rejects(() => fetchQuantumStatus(flakyApi), /temporary/);
    assert.equal(peekQuantumStatus(), null);
    const recovered = await fetchQuantumStatus(flakyApi);
    assert.equal(attempts, 2);
    assert.equal(recovered.configured, false);
    resetQuantumStatusCache();
});

test("evaluateCapability computes suggestedMultiplicity and largerBasisSuggestion and suppresses deck when fixable", () => {
    // Odd-electron radical (OH: 9 e-) with M=1 on local PySCF -> suggests M=2 and suppresses deck recommendation
    const ohRadical = evaluateCapability({
        atoms: makeAtoms([8, 1]),
        charge: 0,
        multiplicity: 1,
        basis: "6-31g*",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(ohRadical.canSubmit, false);
    assert.ok(ohRadical.blockers.some((b) => b.code === "spin_mismatch"));
    assert.equal(ohRadical.suggestedMultiplicity, 2);
    assert.equal(ohRadical.recommendedEngine, null);

    // Even-electron water (10 e-) with M=2 on browser RHF -> suggests M=1 and suppresses deck recommendation
    const waterBrowser = evaluateCapability({
        atoms: makeAtoms([8, 1, 1]),
        charge: 0,
        multiplicity: 2,
        basis: "sto-3g",
        engine: "browser",
        localAvailable: false,
        pyscfState: "unavailable",
    });
    assert.equal(waterBrowser.canSubmit, false);
    assert.equal(waterBrowser.suggestedMultiplicity, 1);
    assert.equal(waterBrowser.recommendedEngine, null);

    // Minimal-basis He (2 e-, 1 AO in sto-3g) on local PySCF -> suggests 6-31g* and suppresses deck recommendation
    const heliumLocal = evaluateCapability({
        atoms: makeAtoms([2]),
        charge: 0,
        multiplicity: 1,
        basis: "sto-3g",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(heliumLocal.canSubmit, false);
    assert.ok(heliumLocal.blockers.some((b) => b.code === "no_virtual_orbitals"));
    assert.equal(heliumLocal.largerBasisSuggestion, "6-31g*");
    assert.equal(heliumLocal.recommendedEngine, null);

    // AO limit fixable by smaller basis also suppresses deck recommendation
    const overAO = evaluateCapability({
        atoms: makeAtoms([...Array(20).fill(6), ...Array(26).fill(1)]),
        charge: 0,
        multiplicity: 1,
        basis: "def2-svp",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(overAO.smallerBasisSuggestion, "6-31g*");
    assert.equal(overAO.recommendedEngine, null);

    // Non-fixable blocker alongside spin_mismatch still recommends deck on local PySCF
    const brRadical = evaluateCapability({
        atoms: makeAtoms([35]),
        charge: 0,
        multiplicity: 1,
        basis: "6-31g*",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(brRadical.suggestedMultiplicity, 2);
    assert.equal(brRadical.recommendedEngine, "deck");
});

test("loadCalcPrefs and saveCalcPrefs validate values and survive unavailable or corrupted storage", () => {
    const store = new Map();
    const memoryStorage = {
        getItem: (k) => (store.has(k) ? store.get(k) : null),
        setItem: (k, v) => store.set(k, String(v)),
    };

    // Defaults when empty
    assert.deepEqual(loadCalcPrefs({ local: true }, memoryStorage), {
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        esp: false,
    });
    assert.deepEqual(loadCalcPrefs({ local: false }, memoryStorage), {
        method: "HF",
        basis: "sto-3g",
        engine: "browser",
        esp: false,
    });

    // Save and reload valid values
    saveCalcPrefs({ method: "B3LYP", basis: "def2-svp", engine: "local", esp: true }, memoryStorage);
    assert.deepEqual(loadCalcPrefs({ local: true }, memoryStorage), {
        method: "B3LYP",
        basis: "def2-svp",
        engine: "local",
        esp: true,
    });
    // Fallback to browser when local is unavailable
    assert.deepEqual(loadCalcPrefs({ local: false }, memoryStorage), {
        method: "B3LYP",
        basis: "def2-svp",
        engine: "browser",
        esp: true,
    });

    // Invalid values are ignored on save and load
    saveCalcPrefs({ method: "CCSD", basis: "cc-pvtz", engine: "invalid", esp: "yes" }, memoryStorage);
    assert.deepEqual(loadCalcPrefs({ local: true }, memoryStorage), {
        method: "B3LYP",
        basis: "def2-svp",
        engine: "local",
        esp: true,
    });

    // Corrupted JSON falls back cleanly to defaults
    store.set(CALC_PREFS_KEY, "{not-valid-json");
    assert.deepEqual(loadCalcPrefs({ local: true }, memoryStorage), {
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        esp: false,
    });

    // Throwing storage never throws
    const brokenStorage = {
        getItem() {
            throw new Error("blocked");
        },
        setItem() {
            throw new Error("quota");
        },
    };
    assert.doesNotThrow(() => saveCalcPrefs({ method: "B3LYP" }, brokenStorage));
    assert.deepEqual(loadCalcPrefs({ local: true }, brokenStorage), {
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        esp: false,
    });
});

test("loadShortcutPrefs and saveShortcutPrefs default to enabled and survive unavailable or corrupted storage", () => {
    const store = new Map();
    const memoryStorage = {
        getItem: (k) => (store.has(k) ? store.get(k) : null),
        setItem: (k, v) => store.set(k, String(v)),
    };

    // Defaults to enabled when empty or storage is unavailable
    assert.deepEqual(loadShortcutPrefs(memoryStorage), { enabled: true });
    assert.deepEqual(loadShortcutPrefs(null), { enabled: true });

    // Save and reload boolean values
    saveShortcutPrefs({ enabled: false }, memoryStorage);
    assert.deepEqual(loadShortcutPrefs(memoryStorage), { enabled: false });
    saveShortcutPrefs({ enabled: true }, memoryStorage);
    assert.deepEqual(loadShortcutPrefs(memoryStorage), { enabled: true });

    // Non-boolean values are ignored on save and fall back to enabled on load
    saveShortcutPrefs({ enabled: false }, memoryStorage);
    saveShortcutPrefs({ enabled: "no" }, memoryStorage);
    assert.deepEqual(loadShortcutPrefs(memoryStorage), { enabled: false });

    store.set(SHORTCUT_PREFS_KEY, JSON.stringify({ enabled: "false" }));
    assert.deepEqual(loadShortcutPrefs(memoryStorage), { enabled: true });

    // Corrupted or non-object JSON falls back cleanly to enabled
    store.set(SHORTCUT_PREFS_KEY, "{not-valid-json");
    assert.deepEqual(loadShortcutPrefs(memoryStorage), { enabled: true });
    store.set(SHORTCUT_PREFS_KEY, "[]");
    assert.deepEqual(loadShortcutPrefs(memoryStorage), { enabled: true });

    // Throwing storage never throws and falls back to enabled
    const brokenStorage = {
        getItem() {
            throw new Error("blocked");
        },
        setItem() {
            throw new Error("quota");
        },
    };
    assert.doesNotThrow(() => saveShortcutPrefs({ enabled: false }, brokenStorage));
    assert.deepEqual(loadShortcutPrefs(brokenStorage), { enabled: true });
});

test("evaluateCapability accepts method and returns structured presets for large_ao, open_shell, and browser_eligible molecules", () => {
    // Large molecule (>250 AOs on def2-svp, <=400 AOs): 16 C + 16 H = 32 atoms, 112 e-
    // def2-svp = 16*14 + 16*5 = 304 AOs (>250), 6-31g* = 16*14 + 16*2 = 256 AOs, sto-3g = 16*5 + 16*1 = 96 AOs
    const largeAtoms = makeAtoms([...Array(16).fill(6), ...Array(16).fill(1)]);
    const largeCap = evaluateCapability({
        atoms: largeAtoms,
        charge: 0,
        multiplicity: 1,
        method: "B3LYP",
        basis: "def2-svp",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(largeCap.method, "B3LYP");
    assert.ok(largeCap.warnings.some((w) => w.code === "large_ao"));
    assert.deepEqual(
        largeCap.presets.map((p) => [p.id, p.method, p.basis, p.reason]),
        [
            ["fast_screening", "HF", "sto-3g", "large_ao"],
            ["balanced_dft", "PBE0", "6-31g*", "large_ao"],
        ],
    );

    // If user already selected PBE0 / 6-31g* (>250 AOs), balanced_dft is omitted and fast_screening remains
    const largePbe0 = evaluateCapability({
        atoms: largeAtoms,
        charge: 0,
        multiplicity: 1,
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.deepEqual(
        largePbe0.presets.map((p) => p.id),
        ["fast_screening"],
    );

    // Open-shell triplet O2 on HF / sto-3g -> suggests open-shell PBE0 and B3LYP on 6-31g*
    const openShellHf = evaluateCapability({
        atoms: makeAtoms([8, 8]),
        charge: 0,
        multiplicity: 3,
        method: "HF",
        basis: "sto-3g",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.ok(openShellHf.warnings.some((w) => w.code === "open_shell"));
    assert.deepEqual(
        openShellHf.presets.map((p) => [p.id, p.method, p.basis, p.reason]),
        [
            ["open_shell_pbe0", "PBE0", "6-31g*", "open_shell"],
            ["open_shell_b3lyp", "B3LYP", "6-31g*", "open_shell"],
        ],
    );

    // Small browser-eligible molecule (Water) on local PySCF -> offers browser quick preset
    const waterLocal = evaluateCapability({
        atoms: makeAtoms([8, 1, 1]),
        charge: 0,
        multiplicity: 1,
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.deepEqual(
        waterLocal.presets.map((p) => [p.id, p.engine, p.method, p.basis, p.reason]),
        [["browser_quick", "browser", "HF", "sto-3g", "browser_eligible"]],
    );

    // Same small molecule on browser engine with local PySCF ready -> offers balanced DFT local preset
    const waterBrowser = evaluateCapability({
        atoms: makeAtoms([8, 1, 1]),
        charge: 0,
        multiplicity: 1,
        method: "PBE0",
        basis: "6-31g*",
        engine: "browser",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.equal(waterBrowser.method, "HF");
    assert.equal(waterBrowser.basis, "sto-3g");
    assert.deepEqual(
        waterBrowser.presets.map((p) => [p.id, p.engine, p.method, p.basis, p.reason]),
        [["balanced_dft", "local", "PBE0", "6-31g*", "browser_eligible"]],
    );

    // Static online mode (no local PySCF) on browser engine -> no local preset offered
    const waterOnline = evaluateCapability({
        atoms: makeAtoms([8, 1, 1]),
        charge: 0,
        multiplicity: 1,
        method: "HF",
        basis: "sto-3g",
        engine: "browser",
        localAvailable: false,
        pyscfState: "unavailable",
    });
    assert.deepEqual(waterOnline.presets, []);
});

test("evaluateCapability emits convergence and esp flags for open-shell, charged, and map-mode contexts", () => {
    // Open-shell triplet O2 presets include damped convergence
    const openShell = evaluateCapability({
        atoms: makeAtoms([8, 8]),
        charge: 0,
        multiplicity: 3,
        method: "HF",
        basis: "sto-3g",
        engine: "local",
        convergence: "standard",
        esp: false,
        viewerMode: "single",
        localAvailable: true,
        pyscfState: "ready",
    });
    const pbe0Preset = openShell.presets.find((p) => p.id === "open_shell_pbe0");
    assert.ok(pbe0Preset);
    assert.equal(pbe0Preset.convergence, "damped");
    assert.equal(pbe0Preset.esp, false);

    // Charged system (NH4+ : N + 4H, charge +1 -> 10 e-, M=1) gets charged warning + damped/SOSCF presets
    const ammonium = evaluateCapability({
        atoms: makeAtoms([7, 1, 1, 1, 1]),
        charge: 1,
        multiplicity: 1,
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        convergence: "standard",
        esp: false,
        viewerMode: "single",
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.ok(ammonium.warnings.some((w) => w.code === "charged_system"));
    assert.ok(ammonium.presets.some((p) => p.id === "charged_damped" && p.convergence === "damped"));
    assert.ok(ammonium.presets.some((p) => p.id === "charged_soscf" && p.convergence === "second_order"));

    // Active map mode without ESP warns and emits map_with_esp preset with esp: true
    const mapMode = evaluateCapability({
        atoms: makeAtoms([8, 1, 1]),
        charge: 0,
        multiplicity: 1,
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        convergence: "standard",
        esp: false,
        viewerMode: "map",
        hasEsp: false,
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.ok(mapMode.warnings.some((w) => w.code === "map_needs_esp"));
    const mapPreset = mapMode.presets.find((p) => p.id === "map_with_esp");
    assert.ok(mapPreset);
    assert.equal(mapPreset.esp, true);
    assert.equal(mapPreset.convergence, "standard");

    // Once user enables esp: true in map mode, map_needs_esp warning and map_with_esp preset disappear
    const mapModeWithEsp = evaluateCapability({
        atoms: makeAtoms([8, 1, 1]),
        charge: 0,
        multiplicity: 1,
        method: "PBE0",
        basis: "6-31g*",
        engine: "local",
        convergence: "standard",
        esp: true,
        viewerMode: "map",
        hasEsp: false,
        localAvailable: true,
        pyscfState: "ready",
    });
    assert.ok(!mapModeWithEsp.warnings.some((w) => w.code === "map_needs_esp"));
    assert.ok(!mapModeWithEsp.presets.some((p) => p.id === "map_with_esp"));
});
