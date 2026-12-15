// Optional numerical cross-check. Provide your own licensed ORCA installation.
// Only five small built-in gas-phase inputs are generated and run, all in a new temporary directory.
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { spawnSync } from "node:child_process";
import { strict as assert } from "node:assert";
import { parseFile } from "../app/static/wavelens/formats.mjs";
import { deck } from "../app/static/wavelens/calculate.mjs";
import { evaluator } from "../app/static/wavelens/gto.mjs";
import { frontier } from "../app/static/wavelens/model.mjs";

if (!process.argv[2]) {
    console.error("Usage: node scripts/verify_wavelens_orca.mjs /full/path/to/orca");
    process.exit(2);
}
const exe = resolve(process.argv[2]);
const tool = (name) => join(dirname(exe), name + (process.platform === "win32" ? ".exe" : ""));
const cwd = mkdtempSync(join(tmpdir(), "zao-orca-check-"));
const cases = [
    ["water", "sto-3g"],
    ["water", "6-31g*"],
    ["formaldehyde", "def2-svp"],
    ["water", "def2-TZVP"],
    ["oxygen", "def2-svp"],
];
function run(bin, args) {
    const result = spawnSync(bin, args, { cwd, timeout: 120000, encoding: "utf8", maxBuffer: 5 * 1024 * 1024 });
    if (result.error) throw result.error;
    assert.equal(result.status, 0, "ORCA tool did not finish successfully.");
    return result.stdout;
}
function checkCase([key, basis], i) {
    const source = new URL("../app/static/wavelens/samples/" + key + ".json", import.meta.url);
    const mol = parseFile(readFileSync(source, "utf8"), key + ".json");
    const n = "wl" + i;
    const input = deck(
        mol.atoms,
        0,
        mol.meta.multiplicity,
        "HF",
        basis === "def2-TZVP" ? "def2-svp" : basis,
        "ORCA",
    ).replace("def2-SVP", basis === "def2-TZVP" ? "def2-TZVP" : "def2-SVP");
    writeFileSync(join(cwd, n + ".inp"), input);
    const out = parseFile(run(exe, [n + ".inp"]), n + ".out");
    run(tool("orca_2mkl"), [n, "-molden"]);
    run(tool("orca_2aim"), [n]);
    const [m, w, x] = [".molden.input", ".wfn", ".wfx"].map((s) =>
        parseFile(readFileSync(join(cwd, n + s), "utf8"), n + s),
    );
    const points = Array.from({ length: 94 }, (_, j) => [
        Math.cos(j * 0.248) * 2,
        Math.sin(j * 0.693) * 1.3,
        Math.sin(j * 0.876) * 2,
    ]);
    function error(a, b, fa, fb = fa) {
        const left = evaluator(a, fa),
            right = evaluator(b, fb);
        return Math.max(...points.map((r) => Math.abs(left(...r) - right(...r))));
    }
    const molden = error(m, x, "rho"),
        wfn = error(w, x, "rho");
    const occupied = Math.max(
        ...x.mos.map((o) => {
            const mo = m.mos.filter((v) => v.spin === o.spin)[o.number - 1];
            return error(m, x, mo.index, o.index);
        }),
    );
    console.log(key, basis, "max |Δρ| Molden/WFX", molden, "WFN/WFX", wfn, "max |Δψ|", occupied);
    assert.ok(molden < 1e-6 && wfn < 1e-6 && occupied < 1e-6);
    assert.ok(Math.abs(x.meta.energy - out.meta.energy) < 1e-7);
    for (const channel of m.unrestricted ? ["α", "β"] : ["α"]) {
        assert.ok(Math.abs(frontier(m.mos, channel).gap - frontier(out.mos, channel).gap) < 5e-5);
    }
    if (m.unrestricted) assert.ok(error(m, x, "spin") < 1e-6);
}
try {
    cases.forEach(checkCase);
} finally {
    rmSync(cwd, { recursive: true, force: true });
}
