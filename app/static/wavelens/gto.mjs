// Real contracted Gaussian orbitals. Molden and Gaussian use the same s/p/d/f order.
// Scale angular polynomials by the L² norm in the unit normal Gaussian measure.
import { check, MAX_AO } from "./model.mjs";

const types = {
    s: [0, [1]],
    p: [1, [1, 1, 1]],
    d: [2, [3, 3, 3, 1, 1, 1]],
    "5d": [2, [12, 1, 1, 4, 1]],
    f: [3, [15, 15, 15, 3, 3, 3, 3, 3, 3, 1]],
    "7f": [3, [60, 40, 40, 4, 1, 24, 24]],
};

export function addShell(m, center, type, primitives, column = 1) {
    if (type === "sp") {
        addShell(m, center, "s", primitives);
        addShell(m, center, "p", primitives, 2);
        return;
    }
    check(Object.hasOwn(types, type), "Unsupported GTO · 仅支持 s、p、sp、5D、6D、7F、10F");
    const [l, angular] = types[type];
    check(
        center?.length === 3 && primitives.length && primitives.length <= 128,
        "Invalid Gaussian shell · 高斯壳层有误",
    );
    const exp = [],
        weight = [];
    for (const row of primitives) {
        const a = row[0];
        check(a > 0 && a < 1e11 && Number.isFinite(row[column]), "Invalid Gaussian primitive · 指数或收缩系数有误");
        exp.push(a);
        // orca_2mkl already folds the primitive normalization into GTO coefficients.
        weight.push(m.orca ? row[column] : row[column] * ((2 * a) / Math.PI) ** 0.75 * (4 * a) ** (l / 2));
    }
    m.nao ||= 0;
    // ORCA's real f(±3) harmonics have the opposite sign to Molden's.
    const scale = angular.map((c, i) => (m.orca && type === "7f" && i >= 5 ? -1 : 1) / Math.sqrt(c));
    m.shells.push({ type, center, offset: m.nao, exp, weight, scale });
    m.nao += angular.length;
    check(m.nao <= MAX_AO, "Up to 1,600 AO functions · 基函数过多");
}

// A single scratch array per evaluation pass. Each call overwrites the entire basis.
export function basisAt(m, px, py, pz, out = new Float64Array(m.nao)) {
    if (m.primitive) {
        for (let i = 0; i < m.nao; i++) {
            const { center, alpha, poly } = m.shells[i];
            const x = px - center[0],
                y = py - center[1],
                z = pz - center[2];
            let v = Math.exp(-alpha * (x * x + y * y + z * z));
            for (let j = 0; j < poly.length; j++) v *= poly[j] === "x" ? x : poly[j] === "y" ? y : z;
            out[i] = v;
        }
        return out;
    }
    for (const shell of m.shells) {
        const { type, center, exp, weight, scale, offset: i } = shell;
        const x = px - center[0],
            y = py - center[1],
            z = pz - center[2];
        const xx = x * x,
            yy = y * y,
            zz = z * z;
        const r2 = xx + yy + zz;
        let g = 0;
        for (let j = 0; j < exp.length; ++j) g += weight[j] * Math.exp(-exp[j] * r2);
        switch (type) {
            case "s":
                out[i] = g;
                continue;
            case "p":
                out[i] = g * x;
                out[i + 1] = g * y;
                out[i + 2] = g * z;
                continue;
            case "d":
                out[i] = xx;
                out[i + 1] = yy;
                out[i + 2] = zz;
                out[i + 3] = x * y;
                out[i + 4] = x * z;
                out[i + 5] = y * z;
                break;
            case "5d":
                out[i] = 2 * zz - xx - yy;
                out[i + 1] = x * z;
                out[i + 2] = y * z;
                out[i + 3] = xx - yy;
                out[i + 4] = x * y;
                break;
            case "f":
                out[i] = x * xx;
                out[i + 1] = y * yy;
                out[i + 2] = z * zz;
                out[i + 3] = x * yy;
                out[i + 4] = xx * y;
                out[i + 5] = xx * z;
                out[i + 6] = x * zz;
                out[i + 7] = y * zz;
                out[i + 8] = yy * z;
                out[i + 9] = x * y * z;
                break;
            case "7f":
                out[i] = z * (2 * zz - 3 * xx - 3 * yy);
                out[i + 1] = x * (4 * zz - xx - yy);
                out[i + 2] = y * (4 * zz - xx - yy);
                out[i + 3] = z * (xx - yy);
                out[i + 4] = x * y * z;
                out[i + 5] = x * (xx - 3 * yy);
                out[i + 6] = y * (3 * xx - yy);
                break;
        }
        for (let k = 0; k < scale.length; k++) out[i + k] *= g * scale[k];
    }
    return out;
}

export function amplitude(ao, coefficients) {
    let sum = 0;
    for (let n = 0; n < ao.length; ++n) sum += ao[n] * coefficients[n];
    return sum;
}

export function evaluator(m, key) {
    check(m.hasBasis, "No supported orbital coefficients · 无可用轨道系数");
    const ao = new Float64Array(m.nao);
    if (key === "rho" || key === "spin") {
        check(m.complete, "Incomplete occupations · 占据数不完整");
        const occupied = m.mos
            .filter((o) => o.occ > 0)
            .map((o) => ({
                c: o.coeff,
                n: o.occ * (key === "spin" && o.spin === "β" ? -1 : 1),
            }));
        check(key !== "spin" || m.unrestricted, "Spin density requires α and β channels · 需要双自旋通道");
        return (x, y, z) => {
            basisAt(m, x, y, z, ao);
            let rho = 0;
            for (const o of occupied) {
                const value = amplitude(ao, o.c);
                rho += o.n * value * value;
            }
            return rho;
        };
    }
    const mo = m.mos[Number(key)];
    check(mo?.coeff, "Select a molecular orbital · 请选轨道");
    return (x, y, z) => amplitude(basisAt(m, x, y, z, ao), mo.coeff);
}
