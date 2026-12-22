// Small real closed-shell solver. Matrices are row-major, eigenvectors are columns.
import { check, symbols } from "./model.mjs";
import { sto3g, integrals } from "./sto3g.mjs";

function mul(a, b, n, transposeA = false, transposeB = false) {
    const c = new Float64Array(n * n);
    for (let i = 0; i < n; i++)
        for (let k = 0; k < n; k++) {
            const v = transposeA ? a[k * n + i] : a[i * n + k];
            for (let j = 0; j < n; j++) c[i * n + j] += v * (transposeB ? b[j * n + k] : b[k * n + j]);
        }
    return c;
}
function inner(a, b) {
    let result = 0;
    for (let i = 0; i < a.length; i++) result += a[i] * b[i];
    return result;
}
// Cyclic symmetric Jacobi diagonalization, sorted ascending with paired columns.
function eig(matrix, n) {
    const m = matrix.slice(),
        v = new Float64Array(n * n);
    for (let i = 0; i < n; i++) v[i * n + i] = 1;
    for (let sweep = 0; sweep < 64; sweep++) {
        let max = 0;
        for (let i = 0; i < n; i++)
            for (let j = 0; j < i; j++) {
                const a = m[i * n + i],
                    b = m[j * n + j],
                    h = m[i * n + j];
                max = Math.max(max, Math.abs(h));
                if (Math.abs(h) < 1e-13) continue;
                const tau = (b - a) / (2 * h);
                const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
                const c = 1 / Math.sqrt(1 + t * t),
                    s = c * t;
                for (let k = 0; k < n; k++) {
                    if (k !== i && k !== j) {
                        const x = m[k * n + i],
                            y = m[k * n + j];
                        m[i * n + k] = m[k * n + i] = c * x - s * y;
                        m[j * n + k] = m[k * n + j] = s * x + c * y;
                    }
                    const x = v[k * n + i],
                        y = v[k * n + j];
                    v[k * n + i] = c * x - s * y;
                    v[k * n + j] = s * x + c * y;
                }
                m[i * n + i] = a - t * h;
                m[j * n + j] = b + t * h;
                m[i * n + j] = m[j * n + i] = 0;
            }
        if (max < 1e-12) {
            const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => m[a * n + a] - m[b * n + b]);
            return { e: order.map((i) => m[i * n + i]), v: v.map((_, k) => v[k - (k % n) + order[k % n]]) };
        }
    }
    throw Error("Eigensolver failed · 矩阵对角化未收敛");
}
function solve(a, b) {
    const n = b.length;
    for (let i = 0; i < n; i++) {
        let row = i;
        for (let j = i + 1; j < n; j++) if (Math.abs(a[j][i]) > Math.abs(a[row][i])) row = j;
        if (Math.abs(a[row][i]) < 1e-14) return null;
        [a[i], a[row]] = [a[row], a[i]];
        [b[i], b[row]] = [b[row], b[i]];
        const pivot = a[i][i];
        for (let k = i; k < n; k++) a[i][k] /= pivot;
        b[i] /= pivot;
        for (let j = 0; j < n; j++)
            if (j !== i) {
                const f = a[j][i];
                for (let k = i; k < n; k++) a[j][k] -= f * a[i][k];
                b[j] -= f * b[i];
            }
    }
    return b;
}

// Pulay DIIS on the occupied–virtual SCF commutator in an orthogonal basis.
function extrapolate(history, F, P, S, X, n) {
    const a = mul(mul(F, P, n), S, n);
    const error = a.map((v, k) => v - a[(k % n) * n + Math.floor(k / n)]);
    const residual = mul(mul(X, error, n, true), X, n);
    history.push({ F, residual });
    if (history.length > 7) history.shift();
    if (history.length < 2) return F;
    const B = history.map((x) => history.map((y) => inner(x.residual, y.residual)));
    const scale = Math.max(...B.map((r, i) => r[i]));
    if (scale < 1e-22) return F;
    const augs = B.map((r, i) => [...r.map((e, j) => e / scale + (i === j ? 1e-14 : 0)), -1]);
    augs.push([...B.map(() => -1), 0]);
    const weights = solve(augs, [...B.map(() => 0), -1]);
    if (!weights || weights.some((x) => !Number.isFinite(x) || Math.abs(x) > 50)) return F;
    return F.map((_, k) => history.reduce((sum, h, i) => sum + h.F[k] * weights[i], 0));
}
function fock(H, eri, P, n) {
    const n2 = n * n,
        F = H.slice();
    for (let i = 0; i < n; i++)
        for (let j = 0; j <= i; j++) {
            let v = 0;
            for (let k = 0; k < n; k++)
                for (let l = 0; l < n; l++)
                    v += P[k * n + l] * (eri[(i * n + j) * n2 + k * n + l] - 0.5 * eri[(i * n + k) * n2 + j * n + l]);
            F[j * n + i] = F[i * n + j] += v;
        }
    return F;
}
function solution(F, X, n, nocc) {
    const { e, v } = eig(mul(mul(X, F, n, true), X, n), n);
    const C = mul(X, v, n),
        D = new Float64Array(n * n);
    for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) for (let k = 0; k < nocc; k++) D[i * n + j] += 2 * C[i * n + k] * C[j * n + k];
    return { C, D, e };
}

function exportMolden(atoms, shells, C, e, n, nocc) {
    const lines = ["[Molden Format]", "ZAO WaveLens RHF / STO-3G", "[Atoms] AU"];
    atoms.forEach(({ z, r }, i) => lines.push([symbols[z], i + 1, z, ...r].join(" ")));
    lines.push("[GTO]");
    atoms.forEach((_, i) => {
        lines.push(i + 1 + " 0");
        for (const shell of shells.filter((s) => s.atom === i)) {
            lines.push(shell.kind + " 3 1.00");
            shell.alpha.forEach((x, k) => lines.push(x + " " + shell.coeff[k]));
        }
        lines.push("");
    });
    lines.push("[MO]");
    for (let i = 0; i < n; i++) {
        lines.push(" Sym= A", " Ene= " + e[i], " Spin= Alpha", " Occup= " + (i < nocc ? 2 : 0));
        for (let k = 0; k < n; k++) lines.push(" " + (k + 1) + " " + C[k * n + i]);
    }
    return lines.join("\n") + "\n";
}

export function rhf({ name, smiles, atoms, charge, multiplicity, geometry }, progress = () => {}) {
    check(multiplicity === 1 && Number.isInteger(charge), "RHF requires a singlet · 仅支持闭壳层单重态");
    const electrons = atoms.reduce((n, a) => n + a.z, 0) - charge;
    check(electrons > 0 && !(electrons % 2), "RHF requires an even electron count · 需偶数电子");
    const { shells, aos } = sto3g(atoms),
        n = aos.length,
        nocc = electrons / 2;
    check(n > nocc, "No virtual orbitals. Use a larger basis. · 无空轨道，请扩大基组。");
    const { S, H, mu, eri, enuc } = integrals(atoms, aos, progress);
    const overlap = eig(S, n);
    check(overlap.e[0] > 1e-7, "Linear dependence · 基组线性相关");
    const X = overlap.v.map((x, k) => x / Math.sqrt(overlap.e[k % n]));
    const root = mul(
        overlap.v.map((x, k) => x * Math.sqrt(overlap.e[k % n])),
        overlap.v,
        n,
        false,
        true,
    );
    let P = new Float64Array(n * n);
    aos.forEach((a, i) => (P[i * n + i] = a.occ));
    let energy = Infinity,
        lastDelta = null,
        cycle = 0,
        final;
    const maxCycle = 80;
    const history = [],
        trace = [];
    for (; cycle < maxCycle; cycle++) {
        progress(85 + Math.min(14, cycle));
        const F = fock(H, eri, P, n);
        const total = enuc + 0.5 * (inner(P, F) + inner(P, H));
        const { D } = solution(cycle ? extrapolate(history, F, P, S, X, n) : F, X, n, nocc);
        const rms =
            Math.sqrt(
                inner(
                    D.map((x, i) => x - P[i]),
                    D.map((x, i) => x - P[i]),
                ),
            ) / n;
        if (cycle > 0 && Number.isFinite(total) && Number.isFinite(energy)) lastDelta = total - energy;
        if (cycle > 0) trace.push(total);
        if (cycle >= 2 && Math.abs(total - energy) < 1e-10 && rms < 1e-8) {
            const actual = solution(F, X, n, nocc);
            const residual = actual.D.map((x, i) => x - P[i]);
            if (Math.sqrt(inner(residual, residual)) / n < 1e-7) {
                final = actual;
                P = actual.D;
                energy = enuc + 0.5 * (inner(P, fock(H, eri, P, n)) + inner(P, H));
                break;
            }
        }
        P = D;
        energy = total;
    }
    if (!final || !Number.isFinite(energy)) {
        const diagnostics = {
            reason: "scf_not_converged",
            cycles: cycle,
            max_cycle: maxCycle,
            convergence: "standard",
            energy: Number.isFinite(energy) ? energy : null,
            delta_e: Number.isFinite(lastDelta) ? lastDelta : null,
        };
        const details = [];
        if (diagnostics.energy != null) details.push(`E = ${diagnostics.energy.toFixed(8)} Eh`);
        if (diagnostics.delta_e != null) details.push(`ΔE = ${diagnostics.delta_e.toExponential(2)} Eh`);
        const suffix = details.length ? ` (${details.join(", ")})` : "";
        const err = new Error(
            `RHF did not converge after ${cycle}/${maxCycle} cycles${suffix}. Check the input or use desktop PySCF. · RHF 在 ${cycle}/${maxCycle} 步内未收敛${suffix}，请复核几何或改用本机 PySCF。`,
        );
        err.diagnostics = diagnostics;
        throw err;
    }
    const ds = mul(P, S, n),
        low = mul(mul(root, P, n), root, n);
    const charges = atoms.map((a) => [a.z, a.z]);
    const order = atoms.map(() => new Float64Array(atoms.length));
    for (let i = 0; i < n; i++) {
        const ia = aos[i].atom;
        charges[ia][0] -= ds[i * n + i];
        charges[ia][1] -= low[i * n + i];
        for (let j = 0; j < n; j++) order[ia][aos[j].atom] += ds[i * n + j] * ds[j * n + i];
    }
    const bonds = [];
    for (let i = 0; i < atoms.length; i++) for (let j = 0; j < i; j++) bonds.push([j, i, order[i][j]]);
    const dipole = mu.map(
        (axis, k) => (atoms.reduce((sum, a) => sum + a.z * a.r[k], 0) - inner(P, axis)) * 2.541746473,
    );
    return {
        schema: "zao.wavelens/1",
        name,
        smiles,
        program: "WaveLens JS · RHF 1",
        model: "RHF",
        method: "HF",
        basis: "sto-3g",
        charge,
        multiplicity,
        electrons,
        energy,
        geometry,
        cycles: cycle + 1,
        trace,
        converged: true,
        s2: 0,
        charges,
        bonds,
        dipole,
        molden: exportMolden(atoms, shells, final.C, final.e, n, nocc),
    };
}
