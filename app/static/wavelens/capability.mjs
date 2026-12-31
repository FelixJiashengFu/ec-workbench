// Shared client-side capability evaluator and in-memory quantum/status cache.
// Pure ES module (no DOM dependencies) so it is directly testable in Node.js.
import { BOHR, symbols } from "./model.mjs";

export const BASES = ["sto-3g", "6-31g*", "def2-svp"];

export const LIMITS = {
    browser: {
        maxZ: 10,
        maxAO: 36,
        multiplicity: 1,
        basis: "sto-3g",
        method: "HF",
        minDistance: 0.25,
    },
    local: {
        maxZ: 18,
        maxAtoms: 48,
        maxElectrons: 160,
        maxAO: 400,
        minCharge: -5,
        maxCharge: 5,
        minMultiplicity: 1,
        maxMultiplicity: 7,
        minDistance: 0.25,
    },
};

// Exact spherical (pure 5D) PySCF AO counts per element Z=1..18 (index 0 unused).
export const AO_COUNTS = {
    "sto-3g": [0, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5, 9, 9, 9, 9, 9, 9, 9, 9],
    "6-31g*": [0, 2, 2, 14, 14, 14, 14, 14, 14, 14, 14, 18, 18, 18, 18, 18, 18, 18, 18],
    "def2-svp": [0, 5, 5, 9, 9, 14, 14, 14, 14, 14, 14, 10, 15, 18, 18, 18, 18, 18, 18],
};

export function aoCount(atoms, basis) {
    const table = AO_COUNTS[basis];
    if (!table || !Array.isArray(atoms)) return null;
    let total = 0;
    for (const atom of atoms) {
        const z = atom?.z;
        if (!Number.isInteger(z) || z < 1 || z > 18) return null;
        total += table[z];
    }
    return total;
}

export function hasCloseNuclei(atoms, minDistance = 0.25) {
    if (!Array.isArray(atoms) || atoms.length < 2) return false;
    for (let i = 0; i < atoms.length; i++) {
        const a = atoms[i]?.r;
        if (!a) continue;
        for (let j = 0; j < i; j++) {
            const b = atoms[j]?.r;
            if (!b) continue;
            const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * BOHR;
            if (d < minDistance) return true;
        }
    }
    return false;
}

function uniqueSymbols(atoms, predicate) {
    const out = [];
    const seen = new Set();
    for (const atom of atoms) {
        if (!predicate(atom.z)) continue;
        const sym = symbols[atom.z] || `Z=${atom.z}`;
        if (!seen.has(sym)) {
            seen.add(sym);
            out.push(sym);
        }
    }
    return out;
}

export function evaluateCapability({
    atoms = [],
    charge = 0,
    multiplicity = 1,
    method = "PBE0",
    basis = "6-31g*",
    engine = "local",
    convergence = "standard",
    esp = false,
    viewerMode = "single",
    hasEsp = null,
    localAvailable = false,
    pyscfState = "unavailable",
} = {}) {
    const atomCount = atoms.length;
    const electrons = atoms.reduce((sum, a) => sum + (Number.isInteger(a.z) ? a.z : 0), 0) - charge;
    const spin = multiplicity - 1;
    const chargeInt = Number.isInteger(charge);
    const multInt = Number.isInteger(multiplicity);
    const spinValid =
        atomCount > 0 &&
        chargeInt &&
        multInt &&
        multiplicity >= 1 &&
        electrons > 0 &&
        spin <= electrons &&
        (electrons - spin) % 2 === 0;
    const nAlpha = spinValid ? (electrons + spin) / 2 : null;
    const nBeta = spinValid ? (electrons - spin) / 2 : null;

    const aoByBasis = Object.fromEntries(BASES.map((b) => [b, aoCount(atoms, b)]));
    const sto3gAO = aoByBasis["sto-3g"];
    const effectiveMethod = engine === "browser" ? "HF" : method;
    const effectiveBasis = engine === "browser" ? "sto-3g" : basis;
    const basisAO = aoByBasis[effectiveBasis] ?? null;

    const unsupportedForBrowser = uniqueSymbols(atoms, (z) => !Number.isInteger(z) || z < 1 || z > LIMITS.browser.maxZ);
    const unsupportedForLocal = uniqueSymbols(atoms, (z) => !Number.isInteger(z) || z < 1 || z > LIMITS.local.maxZ);
    const closeNuclei = hasCloseNuclei(atoms, LIMITS.local.minDistance);

    // Browser RHF evaluation
    const browserBlockers = [];
    const browserWarnings = [];
    if (atomCount === 0) {
        browserBlockers.push({
            code: "no_atoms",
            zh: "请先输入有效的 XYZ 坐标。",
            en: "Enter a valid XYZ geometry first.",
        });
    }
    if (atomCount > 0 && !spinValid) {
        browserBlockers.push({
            code: "spin_mismatch",
            zh: `电子数（${electrons}）与电荷/自旋多重度（M=${multiplicity}）不匹配。`,
            en: `Electron count (${electrons}) is incompatible with charge/multiplicity (M=${multiplicity}).`,
        });
    }
    if (atomCount > 0 && multiplicity !== 1) {
        browserBlockers.push({
            code: "multiplicity",
            zh: `浏览器 RHF 仅支持闭壳层单重态（当前 M=${multiplicity}）。`,
            en: `Browser RHF requires a closed-shell singlet (M=1, got M=${multiplicity}).`,
        });
    }
    if (unsupportedForBrowser.length > 0) {
        const list = unsupportedForBrowser.join(", ");
        browserBlockers.push({
            code: "element_limit",
            zh: `浏览器 RHF 仅支持 H–Ne，包含超限元素：${list}。`,
            en: `Browser RHF supports H–Ne only; unsupported element(s): ${list}.`,
        });
    }
    if (sto3gAO != null && sto3gAO > LIMITS.browser.maxAO) {
        browserBlockers.push({
            code: "ao_limit",
            zh: `STO-3G 基函数数为 ${sto3gAO}，超过浏览器 RHF 上限（${LIMITS.browser.maxAO} AO）。`,
            en: `STO-3G basis size (${sto3gAO} AOs) exceeds the Browser RHF limit (${LIMITS.browser.maxAO} AOs).`,
        });
    }
    if (sto3gAO != null && spinValid && multiplicity === 1 && sto3gAO <= electrons / 2) {
        browserBlockers.push({
            code: "no_virtual_orbitals",
            zh: `STO-3G（${sto3gAO} AO）没有空轨道（需 > ${electrons / 2}）。`,
            en: `STO-3G (${sto3gAO} AOs) leaves no virtual orbitals (needs > ${electrons / 2}).`,
        });
    }
    if (closeNuclei) {
        browserBlockers.push({
            code: "close_nuclei",
            zh: "存在核间距小于 0.25 Å 的原子对，请检查几何。",
            en: "Two nuclei are closer than 0.25 Å. Check the geometry.",
        });
    }
    if (browserBlockers.length === 0 && sto3gAO != null && sto3gAO > 24) {
        browserWarnings.push({
            code: "browser_slow",
            zh: `浏览器 RHF 将求解 ${sto3gAO} 个基函数，耗时可能较长。`,
            en: `Browser RHF will evaluate ${sto3gAO} basis functions and may take several seconds.`,
        });
    }

    // Desktop PySCF evaluation
    const localBlockers = [];
    const localWarnings = [];
    if (atomCount === 0) {
        localBlockers.push({
            code: "no_atoms",
            zh: "请先输入有效的 XYZ 坐标。",
            en: "Enter a valid XYZ geometry first.",
        });
    }
    if (atomCount > LIMITS.local.maxAtoms) {
        localBlockers.push({
            code: "atom_limit",
            zh: `原子数为 ${atomCount}，超过本机 PySCF 上限（${LIMITS.local.maxAtoms} 个原子）。`,
            en: `Atom count (${atomCount}) exceeds the PySCF limit (${LIMITS.local.maxAtoms} atoms).`,
        });
    }
    if (unsupportedForLocal.length > 0) {
        const list = unsupportedForLocal.join(", ");
        localBlockers.push({
            code: "element_limit",
            zh: `本机 PySCF 仅支持 H–Ar，包含超限元素：${list}。`,
            en: `PySCF supports H–Ar only; unsupported element(s): ${list}.`,
        });
    }
    if (!chargeInt || charge < LIMITS.local.minCharge || charge > LIMITS.local.maxCharge) {
        localBlockers.push({
            code: "charge_range",
            zh: `电荷须在 −5 到 5 之间（当前 ${charge}）。`,
            en: `Charge must be between −5 and 5 (got ${charge}).`,
        });
    }
    if (!multInt || multiplicity < LIMITS.local.minMultiplicity || multiplicity > LIMITS.local.maxMultiplicity) {
        localBlockers.push({
            code: "multiplicity_range",
            zh: `多重度须在 1 到 7 之间（当前 ${multiplicity}）。`,
            en: `Multiplicity must be between 1 and 7 (got ${multiplicity}).`,
        });
    }
    if (atomCount > 0 && (electrons < 1 || electrons > LIMITS.local.maxElectrons)) {
        localBlockers.push({
            code: "electron_limit",
            zh: `电子数为 ${electrons}，超出本机 PySCF 范围（1–${LIMITS.local.maxElectrons} e⁻）。`,
            en: `Electron count (${electrons}) is outside the PySCF limit (1–${LIMITS.local.maxElectrons} e⁻).`,
        });
    } else if (atomCount > 0 && !spinValid) {
        localBlockers.push({
            code: "spin_mismatch",
            zh: `电子数（${electrons}）与自旋多重度（M=${multiplicity}）不匹配。`,
            en: `${electrons} electrons are incompatible with multiplicity ${multiplicity}.`,
        });
    }
    const localAO = aoByBasis[basis] ?? null;
    if (localAO != null && localAO > LIMITS.local.maxAO) {
        localBlockers.push({
            code: "ao_limit",
            zh: `${basis} 基函数数为 ${localAO}，超过本机 PySCF 上限（${LIMITS.local.maxAO} AO）。`,
            en: `Basis ${basis} requires ${localAO} AOs, exceeding the PySCF limit (${LIMITS.local.maxAO} AOs).`,
        });
    }
    if (localAO != null && spinValid && nAlpha >= localAO) {
        localBlockers.push({
            code: "no_virtual_orbitals",
            zh: `${basis}（${localAO} AO）没有空轨道（α 占据数 ${nAlpha}），请更换更大基组。`,
            en: `Basis ${basis} (${localAO} AOs) has no virtual orbitals (nα=${nAlpha}); choose a larger basis.`,
        });
    }
    if (closeNuclei) {
        localBlockers.push({
            code: "close_nuclei",
            zh: "存在核间距小于 0.25 Å 的原子对，请检查几何。",
            en: "Two nuclei are closer than 0.25 Å. Check the geometry.",
        });
    }
    if (localBlockers.length === 0) {
        if (localAO != null && localAO > 250) {
            localWarnings.push({
                code: "large_ao",
                zh: `当前基组共 ${localAO} 个 AO，本机 CPU 计算可能较慢。`,
                en: `${localAO} AOs on local CPU may take longer to converge.`,
            });
        }
        if (multiplicity > 1) {
            localWarnings.push({
                code: "open_shell",
                zh: `开壳层（M=${multiplicity}）将使用非受限求解，完成后请核对 ⟨S²⟩。`,
                en: `Open-shell state (M=${multiplicity}) uses unrestricted SCF; verify ⟨S²⟩ after completion.`,
            });
        }
        if (chargeInt && charge !== 0) {
            const chargeLabel = charge > 0 ? `+${charge}` : `${charge}`;
            localWarnings.push({
                code: "charged_system",
                zh: `带电体系（电荷 ${chargeLabel}）可能收敛较慢，建议使用阻尼或二阶 SCF。`,
                en: `Charged system (charge ${chargeLabel}) may converge slowly; consider damped or second-order SCF.`,
            });
        }
        if (viewerMode === "map" && !esp && hasEsp !== true) {
            localWarnings.push({
                code: "map_needs_esp",
                zh: "当前处于表面映射模式，建议勾选静电势（ESP）以在计算后直接渲染表面映射。",
                en: "Surface Map mode is active; enable ESP to render electrostatic potential mapping immediately after calculation.",
            });
        }
    }

    const browser = { ok: browserBlockers.length === 0, blockers: browserBlockers, warnings: browserWarnings };
    const local = { ok: localBlockers.length === 0, blockers: localBlockers, warnings: localWarnings };
    const pyscfReady = localAvailable && pyscfState === "ready";

    // Check if a smaller basis would fit PySCF when ao_limit is the only blocker
    let smallerBasisSuggestion = null;
    if (
        localBlockers.length === 1 &&
        localBlockers[0].code === "ao_limit" &&
        spinValid
    ) {
        for (const candidate of ["6-31g*", "sto-3g"]) {
            if (candidate === basis) continue;
            const cAO = aoByBasis[candidate];
            if (cAO != null && cAO <= LIMITS.local.maxAO && cAO > nAlpha) {
                smallerBasisSuggestion = candidate;
                break;
            }
        }
    }

    // Check if a larger basis adds virtual orbitals when no_virtual_orbitals is the only blocker
    let largerBasisSuggestion = null;
    if (
        localBlockers.length === 1 &&
        localBlockers[0].code === "no_virtual_orbitals" &&
        spinValid
    ) {
        const basisIdx = BASES.indexOf(basis);
        const largerCandidates = basisIdx >= 0 ? BASES.slice(basisIdx + 1) : ["6-31g*", "def2-svp"];
        for (const candidate of largerCandidates) {
            const cAO = aoByBasis[candidate];
            if (cAO != null && cAO <= LIMITS.local.maxAO && cAO > nAlpha) {
                largerBasisSuggestion = candidate;
                break;
            }
        }
    }

    // Lowest valid spin multiplicity (1 for even e-, 2 for odd e-) when spin_mismatch occurs
    let suggestedMultiplicity = null;
    const canFixSpin =
        atomCount > 0 &&
        chargeInt &&
        electrons >= 1 &&
        !spinValid &&
        (engine !== "local" || electrons <= LIMITS.local.maxElectrons);
    if (canFixSpin) {
        suggestedMultiplicity = electrons % 2 === 0 ? 1 : 2;
    }

    const suggestedNAlpha = suggestedMultiplicity != null ? (electrons + suggestedMultiplicity - 1) / 2 : null;
    const multFixesLocal =
        suggestedMultiplicity != null &&
        localBlockers.length > 0 &&
        localBlockers.every((b) => b.code === "spin_mismatch" || b.code === "multiplicity_range") &&
        (localAO == null || localAO > suggestedNAlpha);
    const multFixesBrowser =
        suggestedMultiplicity === 1 &&
        browserBlockers.length > 0 &&
        browserBlockers.every((b) => b.code === "spin_mismatch" || b.code === "multiplicity") &&
        (sto3gAO == null || sto3gAO > electrons / 2);
    const hasLocalInDialogFix = Boolean(smallerBasisSuggestion || largerBasisSuggestion || multFixesLocal);

    let blockers = [];
    let warnings = [];
    let canSubmit = false;
    let recommendedEngine = null;

    if (engine === "browser") {
        blockers = browser.blockers;
        warnings = browser.warnings;
        canSubmit = browser.ok;
        if (!browser.ok && atomCount > 0 && !multFixesBrowser) {
            if (pyscfReady && local.ok) recommendedEngine = "local";
            else recommendedEngine = "deck";
        }
    } else if (engine === "local") {
        blockers = local.blockers;
        warnings = local.warnings;
        canSubmit = pyscfReady && local.ok;
        if (pyscfState === "unavailable" && atomCount > 0) {
            recommendedEngine = browser.ok ? "browser" : "deck";
        } else if (!local.ok && atomCount > 0 && !hasLocalInDialogFix) {
            recommendedEngine = "deck";
        }
    } else {
        // Deck export mode: only basic spin/geometry sanity warnings
        if (atomCount > 0 && !spinValid) {
            blockers = [
                {
                    code: "spin_mismatch",
                    zh: `电子数（${electrons}）与自旋多重度（M=${multiplicity}）不匹配。`,
                    en: `${electrons} electrons are incompatible with multiplicity ${multiplicity}.`,
                },
            ];
        }
        canSubmit = false;
    }

    const basisValidForLocal = (candidate) => {
        const cAO = aoByBasis[candidate];
        return cAO != null && cAO <= LIMITS.local.maxAO && (!spinValid || cAO > nAlpha);
    };

    const effectiveConvergence =
        engine === "local" && ["standard", "damped", "second_order"].includes(convergence) ? convergence : "standard";
    const effectiveEsp = engine === "local" ? Boolean(esp) : false;
    const wantEsp = Boolean(viewerMode === "map" || effectiveEsp);

    const presets = [];
    const seenPresets = new Set();
    const pushPreset = (preset) => {
        const normalized = {
            ...preset,
            convergence:
                preset.engine === "local" && ["standard", "damped", "second_order"].includes(preset.convergence)
                    ? preset.convergence
                    : "standard",
            esp: preset.engine === "local" ? Boolean(preset.esp) : false,
        };
        if (
            normalized.engine === engine &&
            normalized.method === effectiveMethod &&
            normalized.basis === effectiveBasis &&
            normalized.convergence === effectiveConvergence &&
            normalized.esp === effectiveEsp
        ) {
            return;
        }
        const key = `${normalized.engine}:${normalized.method}:${normalized.basis}:${normalized.convergence}:${normalized.esp ? 1 : 0}`;
        if (seenPresets.has(key)) return;
        seenPresets.add(key);
        presets.push(normalized);
    };

    if (engine === "local" && local.ok) {
        if (viewerMode === "map" && !effectiveEsp && hasEsp !== true) {
            const mapConv =
                multiplicity > 1 || (chargeInt && charge !== 0)
                    ? effectiveConvergence === "standard"
                        ? "damped"
                        : effectiveConvergence
                    : effectiveConvergence;
            pushPreset({
                id: "map_with_esp",
                engine: "local",
                method: effectiveMethod,
                basis: effectiveBasis,
                convergence: mapConv,
                esp: true,
                reason: "map_mode",
                zh:
                    mapConv === "standard"
                        ? `表面映射 · ${effectiveMethod} / ${effectiveBasis} + ESP`
                        : `表面映射 · ${effectiveMethod} / ${effectiveBasis} + ESP · 阻尼`,
                en:
                    mapConv === "standard"
                        ? `Map ready · ${effectiveMethod} / ${effectiveBasis} + ESP`
                        : `Map ready · ${effectiveMethod} / ${effectiveBasis} + ESP · damped`,
            });
        }
        if (localAO != null && localAO > 250) {
            if (basisValidForLocal("sto-3g")) {
                pushPreset({
                    id: "fast_screening",
                    engine: "local",
                    method: "HF",
                    basis: "sto-3g",
                    convergence: "standard",
                    esp: wantEsp,
                    reason: "large_ao",
                    zh: "快速筛查 · HF / sto-3g",
                    en: "Fast screening · HF / sto-3g",
                });
            }
            if (basisValidForLocal("6-31g*")) {
                pushPreset({
                    id: "balanced_dft",
                    engine: "local",
                    method: "PBE0",
                    basis: "6-31g*",
                    convergence: "standard",
                    esp: wantEsp,
                    reason: "large_ao",
                    zh: "均衡 DFT · PBE0 / 6-31g*",
                    en: "Balanced DFT · PBE0 / 6-31g*",
                });
            }
        }
        if (multiplicity > 1) {
            if (basisValidForLocal("6-31g*") && (aoByBasis["6-31g*"] <= 250 || localAO <= 250)) {
                pushPreset({
                    id: "open_shell_pbe0",
                    engine: "local",
                    method: "PBE0",
                    basis: "6-31g*",
                    convergence: "damped",
                    esp: wantEsp,
                    reason: "open_shell",
                    zh: "开壳层 DFT · PBE0 / 6-31g* · 阻尼",
                    en: "Open-shell DFT · PBE0 / 6-31g* · damped",
                });
                pushPreset({
                    id: "open_shell_b3lyp",
                    engine: "local",
                    method: "B3LYP",
                    basis: "6-31g*",
                    convergence: "damped",
                    esp: wantEsp,
                    reason: "open_shell",
                    zh: "开壳层 B3LYP · B3LYP / 6-31g* · 阻尼",
                    en: "Open-shell B3LYP · B3LYP / 6-31g* · damped",
                });
            }
            if (
                effectiveBasis === "6-31g*" &&
                effectiveMethod !== "HF" &&
                basisValidForLocal("def2-svp") &&
                aoByBasis["def2-svp"] <= 250
            ) {
                pushPreset({
                    id: "open_shell_def2",
                    engine: "local",
                    method: effectiveMethod,
                    basis: "def2-svp",
                    convergence: "second_order",
                    esp: wantEsp,
                    reason: "open_shell",
                    zh: `更高基组 · ${effectiveMethod} / def2-svp · SOSCF`,
                    en: `Higher basis · ${effectiveMethod} / def2-svp · SOSCF`,
                });
            } else if (effectiveMethod !== "HF" && effectiveConvergence === "standard") {
                pushPreset({
                    id: "open_shell_soscf",
                    engine: "local",
                    method: effectiveMethod,
                    basis: effectiveBasis,
                    convergence: "second_order",
                    esp: wantEsp,
                    reason: "open_shell",
                    zh: `开壳层稳收敛 · ${effectiveMethod} / ${effectiveBasis} · SOSCF`,
                    en: `Open-shell SOSCF · ${effectiveMethod} / ${effectiveBasis}`,
                });
            }
        }
        if (chargeInt && charge !== 0 && effectiveConvergence === "standard") {
            const chargedMethod = effectiveMethod === "HF" ? "PBE0" : effectiveMethod;
            const chargedBasis =
                effectiveBasis === "sto-3g" && basisValidForLocal("6-31g*") ? "6-31g*" : effectiveBasis;
            pushPreset({
                id: "charged_damped",
                engine: "local",
                method: chargedMethod,
                basis: chargedBasis,
                convergence: "damped",
                esp: wantEsp,
                reason: "charged",
                zh: `带电阻尼 · ${chargedMethod} / ${chargedBasis} · 阻尼`,
                en: `Charged damped · ${chargedMethod} / ${chargedBasis}`,
            });
            pushPreset({
                id: "charged_soscf",
                engine: "local",
                method: chargedMethod,
                basis: chargedBasis,
                convergence: "second_order",
                esp: wantEsp,
                reason: "charged",
                zh: `带电二阶 · ${chargedMethod} / ${chargedBasis} · SOSCF`,
                en: `Charged SOSCF · ${chargedMethod} / ${chargedBasis}`,
            });
        }
    }

    if (atomCount > 0 && browser.ok) {
        if (engine === "local" && local.ok && pyscfReady) {
            pushPreset({
                id: "browser_quick",
                engine: "browser",
                method: "HF",
                basis: "sto-3g",
                convergence: "standard",
                esp: false,
                reason: "browser_eligible",
                zh: "浏览器快算 · RHF / sto-3g",
                en: "Browser quick · RHF / sto-3g",
            });
        } else if (engine === "browser" && pyscfReady && local.ok && basisValidForLocal("6-31g*")) {
            const localConv = chargeInt && charge !== 0 ? "damped" : "standard";
            const localEsp = viewerMode === "map";
            pushPreset({
                id: "balanced_dft",
                engine: "local",
                method: "PBE0",
                basis: "6-31g*",
                convergence: localConv,
                esp: localEsp,
                reason: "browser_eligible",
                zh: localEsp ? "均衡 DFT · PBE0 / 6-31g* + ESP" : "均衡 DFT · PBE0 / 6-31g*",
                en: localEsp ? "Balanced DFT · PBE0 / 6-31g* + ESP" : "Balanced DFT · PBE0 / 6-31g*",
            });
        }
    }

    return {
        atomCount,
        electrons,
        charge,
        multiplicity,
        spin,
        spinValid,
        nAlpha,
        nBeta,
        method: effectiveMethod,
        basis: effectiveBasis,
        basisAO,
        sto3gAO,
        aoByBasis,
        unsupportedForBrowser,
        unsupportedForLocal,
        browser,
        local,
        blockers,
        warnings,
        canSubmit,
        recommendedEngine,
        smallerBasisSuggestion,
        largerBasisSuggestion,
        suggestedMultiplicity,
        presets,
    };
}

// Re-evaluate a backend preflight row when the user switches basis in the batch modal.
export function evaluatePreflightRow(row, basis) {
    const baseReasons = (row.reasons || []).filter((r) => r !== "ao_limit" && r !== "no_virtual_orbitals");
    const ao = row.ao_by_basis && basis in row.ao_by_basis ? row.ao_by_basis[basis] : row.ao_count ?? null;
    const reasons = [...baseReasons];
    if (ao != null) {
        if (ao > LIMITS.local.maxAO) reasons.push("ao_limit");
        else if (row.electrons > 0 && row.electrons % 2 === 0 && row.electrons / 2 >= ao) {
            reasons.push("no_virtual_orbitals");
        }
    }
    return { eligible: reasons.length === 0, ao, reasons };
}

// Suggest the largest smaller basis ("6-31g*" then "sto-3g") when one or more
// batch preflight rows are blocked solely by ao_limit and a smaller basis unlocks them.
export function suggestBatchBasis(rows, basis) {
    if (!Array.isArray(rows) || !rows.length) return null;
    const idx = BASES.indexOf(basis);
    if (idx <= 0) return null;
    const current = rows.map((row) => evaluatePreflightRow(row, basis));
    const currentReady = current.filter((ev) => ev.eligible).length;
    const aoBlocked = current
        .map((ev, i) => (!ev.eligible && ev.reasons.length === 1 && ev.reasons[0] === "ao_limit" ? i : -1))
        .filter((i) => i >= 0);
    if (!aoBlocked.length) return null;
    const candidates = BASES.slice(0, idx).reverse();
    for (const candidate of candidates) {
        const next = rows.map((row) => evaluatePreflightRow(row, candidate));
        const nextReady = next.filter((ev) => ev.eligible).length;
        const unlocked = aoBlocked.filter((i) => next[i].eligible).length;
        if (unlocked > 0 && nextReady > currentReady) {
            return {
                basis: candidate,
                currentReady,
                nextReady,
                unlocked,
                aoBlocked: aoBlocked.length,
                total: rows.length,
            };
        }
    }
    return null;
}

// Shared in-memory cache for GET /api/quantum/status across dialog opens.
let cachedStatus = null;
let inflightStatus = null;

export function peekQuantumStatus() {
    return cachedStatus;
}

export function fetchQuantumStatus(apiFn) {
    if (cachedStatus) return Promise.resolve(cachedStatus);
    if (inflightStatus) return inflightStatus;
    inflightStatus = Promise.resolve()
        .then(() => apiFn("quantum/status"))
        .then((status) => {
            cachedStatus = status;
            inflightStatus = null;
            return status;
        })
        .catch((err) => {
            inflightStatus = null;
            throw err;
        });
    return inflightStatus;
}

export function resetQuantumStatusCache() {
    cachedStatus = null;
    inflightStatus = null;
}
