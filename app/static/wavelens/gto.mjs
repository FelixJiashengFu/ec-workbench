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

const TYPE_CODES = { s: 0, p: 1, d: 2, "5d": 3, f: 4, "7f": 5 };
const SCREEN_EPS = 1e-14;
const DENSITY_EPS = 1e-13;
const PRIMITIVE_EPS = 1e-15;
const screeningCache = new WeakMap();

// Squared radius beyond which |weight| * r^l * exp(-alpha * r^2) <= eps.
function primitiveCutoff2(alpha, weight, l, eps) {
    const w = Math.abs(weight);
    if (w <= 0) return -1;
    if (l === 0) {
        if (w <= eps) return -1;
        return (Math.log(w / eps) / alpha) * (1 + 1e-12);
    }
    const halfL = 0.5 * l;
    const peak = w * (halfL / (alpha * Math.E)) ** halfL;
    if (peak <= eps) return -1;
    // Solve u - halfL * ln(u) = B for u = alpha * r^2 > halfL via Newton's method.
    // Since g(u) = u - halfL * ln(u) - B is strictly increasing and convex on (halfL, ∞),
    // any starting point u > halfL lands >= u* on step 1 and converges monotonically from above.
    const B = Math.log(w / eps) - halfL * Math.log(alpha);
    let u = Math.max(halfL + 1, B);
    for (let it = 0; it < 8; ++it) {
        const g = u - halfL * Math.log(u) - B;
        const dg = 1 - halfL / u;
        u -= g / dg;
    }
    return (u / alpha) * (1 + 1e-12);
}

function maxMoCoeffPerAo(m) {
    const nao = m.nao;
    const maxC = new Float64Array(nao);
    maxC.fill(1);
    const mos = m.mos;
    if (!mos?.length) return maxC;
    for (let p = 0; p < mos.length; ++p) {
        const c = mos[p]?.coeff;
        if (!c || c.length < nao) continue;
        for (let i = 0; i < nao; ++i) {
            const v = Math.abs(c[i]);
            if (v > maxC[i]) maxC[i] = v;
        }
    }
    return maxC;
}

function getScreening(m) {
    const mosLen = m.mos?.length || 0;
    const cached = screeningCache.get(m);
    if (cached && cached.nao === m.nao && cached.shellsLen === m.shells.length && cached.mosLen === mosLen) {
        return cached;
    }
    let meta;
    if (m.primitive) {
        const maxC = maxMoCoeffPerAo(m);
        const nao = m.nao;
        const cx = new Float64Array(nao);
        const cy = new Float64Array(nao);
        const cz = new Float64Array(nao);
        const alpha = new Float64Array(nao);
        const rMax2 = new Float64Array(nao);
        const lx = new Uint8Array(nao);
        const ly = new Uint8Array(nao);
        const lz = new Uint8Array(nao);
        for (let i = 0; i < nao; ++i) {
            const { center, poly, alpha: a } = m.shells[i];
            cx[i] = center[0];
            cy[i] = center[1];
            cz[i] = center[2];
            alpha[i] = a;
            let px = 0,
                py = 0,
                pz = 0;
            for (let j = 0; j < poly.length; ++j) {
                const ch = poly[j];
                if (ch === "x") px++;
                else if (ch === "y") py++;
                else pz++;
            }
            lx[i] = px;
            ly[i] = py;
            lz[i] = pz;
            rMax2[i] = primitiveCutoff2(a, maxC[i], poly.length, PRIMITIVE_EPS);
        }
        meta = { primitive: true, nao, shellsLen: m.shells.length, mosLen, cx, cy, cz, alpha, rMax2, lx, ly, lz };
    } else {
        // Group contracted shells by center so (dx, dy, dz, r2) and shared exponents
        // (e.g., s/p shells from sp blocks) are computed once per atom per voxel.
        const atomMap = new Map();
        const atomList = [];
        for (let s = 0; s < m.shells.length; ++s) {
            const shell = m.shells[s];
            const { type, center, exp, weight, scale, offset } = shell;
            const [l] = types[type];
            const nbf = scale.length;
            const nprim = exp.length;
            const order = new Array(nprim);
            for (let j = 0; j < nprim; ++j) {
                order[j] = {
                    e: exp[j],
                    w: weight[j],
                    r2: primitiveCutoff2(exp[j], weight[j], l, SCREEN_EPS),
                };
            }
            // Sort most diffuse (largest rMax2) first so inner loops break early.
            order.sort((a, b) => b.r2 - a.r2);
            const rMax2 = nprim ? order[0].r2 : -1;
            const key = center[0] + "," + center[1] + "," + center[2];
            let atom = atomMap.get(key);
            if (!atom) {
                atom = {
                    cx: center[0],
                    cy: center[1],
                    cz: center[2],
                    rMax2: -1,
                    shells: [],
                    expMap: new Map(),
                };
                atomMap.set(key, atom);
                atomList.push(atom);
            }
            if (rMax2 > atom.rMax2) atom.rMax2 = rMax2;
            for (let j = 0; j < nprim; ++j) {
                const { e, r2 } = order[j];
                const prev = atom.expMap.get(e);
                if (prev === undefined || r2 > prev) atom.expMap.set(e, r2);
            }
            atom.shells.push({
                typeCode: TYPE_CODES[type],
                offset,
                nbf,
                rMax2,
                order,
                scale: Float64Array.from(scale),
            });
        }
        let totalUniqExp = 0;
        const atoms = atomList.map((atom) => {
            const uniq = [...atom.expMap.entries()].sort((a, b) => b[1] - a[1]);
            const expIdxMap = new Map();
            const uniqExp = new Float64Array(uniq.length);
            const uniqRMax2 = new Float64Array(uniq.length);
            for (let u = 0; u < uniq.length; ++u) {
                uniqExp[u] = uniq[u][0];
                uniqRMax2[u] = uniq[u][1];
                expIdxMap.set(uniq[u][0], u);
            }
            const expOff = totalUniqExp;
            totalUniqExp += uniq.length;
            const shells = atom.shells.map((sh) => {
                const nprim = sh.order.length;
                const expIdx = new Int32Array(nprim);
                const zIdx = new Int32Array(nprim);
                const weight = new Float64Array(nprim);
                const wXY = new Float64Array(nprim);
                const primRMax2 = new Float64Array(nprim);
                for (let j = 0; j < nprim; ++j) {
                    const u = expIdxMap.get(sh.order[j].e);
                    expIdx[j] = u;
                    zIdx[j] = expOff + u;
                    weight[j] = sh.order[j].w;
                    primRMax2[j] = sh.order[j].r2;
                }
                return {
                    typeCode: sh.typeCode,
                    offset: sh.offset,
                    nbf: sh.nbf,
                    rMax2: sh.rMax2,
                    expIdx,
                    zIdx,
                    zIdx0: zIdx.length ? zIdx[0] : 0,
                    weight,
                    wXY,
                    wXY0: 0,
                    primRMax2,
                    xyPrimLen: 0,
                    scale: sh.scale,
                };
            });
            shells.sort((a, b) => b.rMax2 - a.rMax2);
            return {
                cx: atom.cx,
                cy: atom.cy,
                cz: atom.cz,
                rMax2: atom.rMax2,
                expOff,
                uniqExp,
                uniqRMax2,
                expXY: new Float64Array(uniq.length),
                expVal: new Float64Array(uniq.length),
                shells,
                xyShells: new Array(shells.length),
                nXyShells: 0,
            };
        });
        meta = {
            primitive: false,
            nao: m.nao,
            shellsLen: m.shells.length,
            mosLen,
            atoms,
            totalUniqExp,
            dx: new Float64Array(atoms.length),
            dy: new Float64Array(atoms.length),
            rxy2: new Float64Array(atoms.length),
            activeAtoms: new Int32Array(atoms.length),
            lastPx: NaN,
            lastPy: NaN,
            nActAtoms: 0,
            // Cache exp(-alpha * (pz - cz)^2) per unique pz value across Z-columns (capped at 512).
            zCache: new Map(),
            zKeys: new Float64Array(512),
            zVals: new Array(512),
            zLen: 0,
            zCursor: 0,
            zStart: 0,
            colStart: true,
        };
    }
    screeningCache.set(m, meta);
    return meta;
}

function powCoord(v, p) {
    if (p === 1) return v;
    if (p === 2) return v * v;
    if (p === 3) return v * v * v;
    if (p === 4) {
        const v2 = v * v;
        return v2 * v2;
    }
    return v ** p;
}

// A single scratch array per evaluation pass. Each call overwrites the entire basis.
export function basisAt(m, px, py, pz, out = new Float64Array(m.nao)) {
    const meta = getScreening(m);
    if (meta.primitive) {
        const { nao, cx, cy, cz, alpha, rMax2, lx, ly, lz } = meta;
        let prevCx = NaN,
            prevCy = NaN,
            prevCz = NaN;
        let x = 0,
            y = 0,
            z = 0,
            r2 = 0;
        for (let i = 0; i < nao; ++i) {
            const cxi = cx[i],
                cyi = cy[i],
                czi = cz[i];
            if (cxi !== prevCx || cyi !== prevCy || czi !== prevCz) {
                prevCx = cxi;
                prevCy = cyi;
                prevCz = czi;
                x = px - cxi;
                y = py - cyi;
                z = pz - czi;
                r2 = x * x + y * y + z * z;
            }
            if (r2 > rMax2[i]) {
                out[i] = 0;
                continue;
            }
            let v = Math.exp(-alpha[i] * r2);
            const pxi = lx[i],
                pyi = ly[i],
                pzi = lz[i];
            if (pxi) v *= powCoord(x, pxi);
            if (pyi) v *= powCoord(y, pyi);
            if (pzi) v *= powCoord(z, pzi);
            out[i] = v;
        }
        return out;
    }
    const atoms = meta.atoms;
    for (let a = 0; a < atoms.length; ++a) {
        const atom = atoms[a];
        const x = px - atom.cx;
        const y = py - atom.cy;
        const z = pz - atom.cz;
        const xx = x * x,
            yy = y * y,
            zz = z * z;
        const r2 = xx + yy + zz;
        const shells = atom.shells;
        if (r2 > atom.rMax2) {
            for (let s = 0; s < shells.length; ++s) {
                const sh = shells[s];
                for (let k = 0; k < sh.nbf; ++k) out[sh.offset + k] = 0;
            }
            continue;
        }
        const { uniqExp, uniqRMax2, expVal } = atom;
        for (let u = 0; u < uniqExp.length; ++u) {
            if (r2 > uniqRMax2[u]) break;
            expVal[u] = Math.exp(-uniqExp[u] * r2);
        }
        for (let s = 0; s < shells.length; ++s) {
            const shell = shells[s];
            const i = shell.offset;
            const nbf = shell.nbf;
            if (r2 > shell.rMax2) {
                for (let k = 0; k < nbf; ++k) out[i + k] = 0;
                continue;
            }
            const { expIdx, weight, primRMax2, scale, typeCode } = shell;
            let g = weight[0] * expVal[expIdx[0]];
            for (let j = 1; j < expIdx.length; ++j) {
                if (r2 > primRMax2[j]) break;
                g += weight[j] * expVal[expIdx[j]];
            }
            if (g === 0) {
                for (let k = 0; k < nbf; ++k) out[i + k] = 0;
                continue;
            }
            switch (typeCode) {
                case 0: // s
                    out[i] = g;
                    break;
                case 1: // p
                    out[i] = g * x;
                    out[i + 1] = g * y;
                    out[i + 2] = g * z;
                    break;
                case 2: // d
                    out[i] = xx * g * scale[0];
                    out[i + 1] = yy * g * scale[1];
                    out[i + 2] = zz * g * scale[2];
                    out[i + 3] = x * y * g * scale[3];
                    out[i + 4] = x * z * g * scale[4];
                    out[i + 5] = y * z * g * scale[5];
                    break;
                case 3: // 5d
                    out[i] = (2 * zz - xx - yy) * g * scale[0];
                    out[i + 1] = x * z * g * scale[1];
                    out[i + 2] = y * z * g * scale[2];
                    out[i + 3] = (xx - yy) * g * scale[3];
                    out[i + 4] = x * y * g * scale[4];
                    break;
                case 4: // f
                    out[i] = x * xx * g * scale[0];
                    out[i + 1] = y * yy * g * scale[1];
                    out[i + 2] = z * zz * g * scale[2];
                    out[i + 3] = x * yy * g * scale[3];
                    out[i + 4] = xx * y * g * scale[4];
                    out[i + 5] = xx * z * g * scale[5];
                    out[i + 6] = x * zz * g * scale[6];
                    out[i + 7] = y * zz * g * scale[7];
                    out[i + 8] = yy * z * g * scale[8];
                    out[i + 9] = x * y * z * g * scale[9];
                    break;
                case 5: // 7f
                    out[i] = z * (2 * zz - 3 * xx - 3 * yy) * g * scale[0];
                    out[i + 1] = x * (4 * zz - xx - yy) * g * scale[1];
                    out[i + 2] = y * (4 * zz - xx - yy) * g * scale[2];
                    out[i + 3] = z * (xx - yy) * g * scale[3];
                    out[i + 4] = x * y * z * g * scale[4];
                    out[i + 5] = x * (xx - 3 * yy) * g * scale[5];
                    out[i + 6] = y * (3 * xx - yy) * g * scale[6];
                    break;
            }
        }
    }
    return out;
}

// Internal screened basis evaluation that records active AO indices and values
// directly into `active` and `activeVal` without touching inactive entries.
function basisAtActive(meta, px, py, pz, activeVal, active) {
    let nActive = 0;
    if (meta.primitive) {
        const { nao, cx, cy, cz, alpha, rMax2, lx, ly, lz } = meta;
        let prevCx = NaN,
            prevCy = NaN,
            prevCz = NaN;
        let x = 0,
            y = 0,
            z = 0,
            r2 = 0;
        for (let i = 0; i < nao; ++i) {
            const cxi = cx[i],
                cyi = cy[i],
                czi = cz[i];
            if (cxi !== prevCx || cyi !== prevCy || czi !== prevCz) {
                prevCx = cxi;
                prevCy = cyi;
                prevCz = czi;
                x = px - cxi;
                y = py - cyi;
                z = pz - czi;
                r2 = x * x + y * y + z * z;
            }
            if (r2 > rMax2[i]) continue;
            let v = Math.exp(-alpha[i] * r2);
            const pxi = lx[i],
                pyi = ly[i],
                pzi = lz[i];
            if (pxi) v *= powCoord(x, pxi);
            if (pyi) v *= powCoord(y, pyi);
            if (pzi) v *= powCoord(z, pzi);
            if (v !== 0) {
                active[nActive] = i;
                activeVal[nActive++] = v;
            }
        }
        return nActive;
    }
    const { atoms, dx: dxArr, dy: dyArr, rxy2: rxy2Arr, activeAtoms } = meta;
    if (px !== meta.lastPx || py !== meta.lastPy) {
        meta.lastPx = px;
        meta.lastPy = py;
        meta.zCursor = meta.zStart;
        meta.colStart = true;
        let nAct = 0;
        for (let a = 0; a < atoms.length; ++a) {
            const atom = atoms[a];
            const dx = px - atom.cx;
            const dy = py - atom.cy;
            const rxy2 = dx * dx + dy * dy;
            if (rxy2 <= atom.rMax2) {
                dxArr[a] = dx;
                dyArr[a] = dy;
                rxy2Arr[a] = rxy2;
                const { uniqExp, uniqRMax2, expXY, shells, xyShells } = atom;
                for (let u = 0; u < uniqExp.length; ++u) {
                    if (rxy2 > uniqRMax2[u]) break;
                    expXY[u] = Math.exp(-uniqExp[u] * rxy2);
                }
                let nSh = 0;
                for (let s = 0; s < shells.length; ++s) {
                    const sh = shells[s];
                    if (rxy2 > sh.rMax2) break;
                    const { expIdx, weight, wXY, primRMax2 } = sh;
                    let j = 0;
                    for (; j < expIdx.length; ++j) {
                        if (rxy2 > primRMax2[j]) break;
                        wXY[j] = weight[j] * expXY[expIdx[j]];
                    }
                    sh.wXY0 = wXY[0];
                    sh.xyPrimLen = j;
                    xyShells[nSh++] = sh;
                }
                atom.nXyShells = nSh;
                activeAtoms[nAct++] = a;
            }
        }
        meta.nActAtoms = nAct;
    }
    const nActAtoms = meta.nActAtoms;
    if (nActAtoms === 0) return 0;
    // Look up or compute exp(-alpha * (pz - cz)^2) for this z-slice.
    let expZ = null;
    const zCur = meta.zCursor;
    if (zCur < meta.zLen && meta.zKeys[zCur] === pz) {
        expZ = meta.zVals[zCur];
        meta.zCursor = zCur + 1;
        meta.colStart = false;
    } else {
        const hit = meta.zCache.get(pz);
        if (hit !== undefined) {
            expZ = meta.zVals[hit];
            if (meta.colStart) meta.zStart = hit;
            meta.zCursor = hit + 1;
            meta.colStart = false;
        } else {
            if (meta.zLen >= 512) {
                meta.zLen = 0;
                meta.zCache.clear();
                meta.zStart = 0;
                meta.zCursor = 0;
            }
            expZ = new Float64Array(meta.totalUniqExp);
            for (let a = 0; a < atoms.length; ++a) {
                const atom = atoms[a];
                const dz = pz - atom.cz;
                const zz = dz * dz;
                const { uniqExp, expOff } = atom;
                for (let u = 0; u < uniqExp.length; ++u) expZ[expOff + u] = Math.exp(-uniqExp[u] * zz);
            }
            const slot = meta.zLen++;
            meta.zKeys[slot] = pz;
            meta.zVals[slot] = expZ;
            meta.zCache.set(pz, slot);
            if (meta.colStart) meta.zStart = slot;
            meta.zCursor = slot + 1;
            meta.colStart = false;
        }
    }
    if (expZ !== null) {
        for (let ai = 0; ai < nActAtoms; ++ai) {
            const a = activeAtoms[ai];
            const atom = atoms[a];
            const z = pz - atom.cz;
            const zz = z * z;
            const r2 = rxy2Arr[a] + zz;
            if (r2 > atom.rMax2) continue;
            const x = dxArr[a];
            const y = dyArr[a];
            const xx = x * x,
                yy = y * y;
            const xyShells = atom.xyShells;
            const nXyShells = atom.nXyShells;
            for (let s = 0; s < nXyShells; ++s) {
                const shell = xyShells[s];
                if (r2 > shell.rMax2) break;
                let g = shell.wXY0 * expZ[shell.zIdx0];
                const nP = shell.xyPrimLen;
                if (nP > 1) {
                    const wXY = shell.wXY;
                    const zIdx = shell.zIdx;
                    const primRMax2 = shell.primRMax2;
                    for (let j = 1; j < nP; ++j) {
                        if (r2 > primRMax2[j]) break;
                        g += wXY[j] * expZ[zIdx[j]];
                    }
                }
                if (g === 0) continue;
                const i = shell.offset;
                const typeCode = shell.typeCode;
                if (typeCode === 0) {
                    active[nActive] = i;
                    activeVal[nActive++] = g;
                    continue;
                }
                if (typeCode === 1) {
                    active[nActive] = i;
                    activeVal[nActive] = g * x;
                    active[nActive + 1] = i + 1;
                    activeVal[nActive + 1] = g * y;
                    active[nActive + 2] = i + 2;
                    activeVal[nActive + 2] = g * z;
                    nActive += 3;
                    continue;
                }
                const scale = shell.scale;
                if (typeCode === 3) {
                    active[nActive] = i;
                    activeVal[nActive] = (2 * zz - xx - yy) * g * scale[0];
                    active[nActive + 1] = i + 1;
                    activeVal[nActive + 1] = x * z * g;
                    active[nActive + 2] = i + 2;
                    activeVal[nActive + 2] = y * z * g;
                    active[nActive + 3] = i + 3;
                    activeVal[nActive + 3] = (xx - yy) * g * scale[3];
                    active[nActive + 4] = i + 4;
                    activeVal[nActive + 4] = x * y * g;
                    nActive += 5;
                    continue;
                }
                switch (typeCode) {
                    case 2: // d
                        active[nActive] = i;
                        activeVal[nActive] = xx * g * scale[0];
                        active[nActive + 1] = i + 1;
                        activeVal[nActive + 1] = yy * g * scale[1];
                        active[nActive + 2] = i + 2;
                        activeVal[nActive + 2] = zz * g * scale[2];
                        active[nActive + 3] = i + 3;
                        activeVal[nActive + 3] = x * y * g * scale[3];
                        active[nActive + 4] = i + 4;
                        activeVal[nActive + 4] = x * z * g * scale[4];
                        active[nActive + 5] = i + 5;
                        activeVal[nActive + 5] = y * z * g * scale[5];
                        nActive += 6;
                        break;
                    case 4: // f
                        active[nActive] = i;
                        activeVal[nActive++] = x * xx * g * scale[0];
                        active[nActive] = i + 1;
                        activeVal[nActive++] = y * yy * g * scale[1];
                        active[nActive] = i + 2;
                        activeVal[nActive++] = z * zz * g * scale[2];
                        active[nActive] = i + 3;
                        activeVal[nActive++] = x * yy * g * scale[3];
                        active[nActive] = i + 4;
                        activeVal[nActive++] = xx * y * g * scale[4];
                        active[nActive] = i + 5;
                        activeVal[nActive++] = xx * z * g * scale[5];
                        active[nActive] = i + 6;
                        activeVal[nActive++] = x * zz * g * scale[6];
                        active[nActive] = i + 7;
                        activeVal[nActive++] = y * zz * g * scale[7];
                        active[nActive] = i + 8;
                        activeVal[nActive++] = yy * z * g * scale[8];
                        active[nActive] = i + 9;
                        activeVal[nActive++] = x * y * z * g * scale[9];
                        break;
                    case 5: // 7f
                        active[nActive] = i;
                        activeVal[nActive++] = z * (2 * zz - 3 * xx - 3 * yy) * g * scale[0];
                        active[nActive] = i + 1;
                        activeVal[nActive++] = x * (4 * zz - xx - yy) * g * scale[1];
                        active[nActive] = i + 2;
                        activeVal[nActive++] = y * (4 * zz - xx - yy) * g * scale[2];
                        active[nActive] = i + 3;
                        activeVal[nActive++] = z * (xx - yy) * g * scale[3];
                        active[nActive] = i + 4;
                        activeVal[nActive++] = x * y * z * g * scale[4];
                        active[nActive] = i + 5;
                        activeVal[nActive++] = x * (xx - 3 * yy) * g * scale[5];
                        active[nActive] = i + 6;
                        activeVal[nActive++] = y * (3 * xx - yy) * g * scale[6];
                        break;
                }
            }
        }
        return nActive;
    }
    for (let ai = 0; ai < nActAtoms; ++ai) {
        const a = activeAtoms[ai];
        const atom = atoms[a];
        const z = pz - atom.cz;
        const zz = z * z;
        const r2 = rxy2Arr[a] + zz;
        if (r2 > atom.rMax2) continue;
        const x = dxArr[a];
        const y = dyArr[a];
        const xx = x * x,
            yy = y * y;
        const xyShells = atom.xyShells;
        const nXyShells = atom.nXyShells;
        const { uniqExp, uniqRMax2, expVal } = atom;
        for (let u = 0; u < uniqExp.length; ++u) {
            if (r2 > uniqRMax2[u]) break;
            expVal[u] = Math.exp(-uniqExp[u] * r2);
        }
        for (let s = 0; s < nXyShells; ++s) {
            const shell = xyShells[s];
            if (r2 > shell.rMax2) continue;
            const { expIdx, weight, primRMax2 } = shell;
            let g = weight[0] * expVal[expIdx[0]];
            for (let j = 1; j < expIdx.length; ++j) {
                if (r2 > primRMax2[j]) break;
                g += weight[j] * expVal[expIdx[j]];
            }
            if (g === 0) continue;
            const i = shell.offset;
            const typeCode = shell.typeCode;
            if (typeCode === 0) {
                active[nActive] = i;
                activeVal[nActive++] = g;
                continue;
            }
            if (typeCode === 1) {
                active[nActive] = i;
                activeVal[nActive++] = g * x;
                active[nActive] = i + 1;
                activeVal[nActive++] = g * y;
                active[nActive] = i + 2;
                activeVal[nActive++] = g * z;
                continue;
            }
            const scale = shell.scale;
            switch (typeCode) {
                case 2: // d
                    active[nActive] = i;
                    activeVal[nActive++] = xx * g * scale[0];
                    active[nActive] = i + 1;
                    activeVal[nActive++] = yy * g * scale[1];
                    active[nActive] = i + 2;
                    activeVal[nActive++] = zz * g * scale[2];
                    active[nActive] = i + 3;
                    activeVal[nActive++] = x * y * g * scale[3];
                    active[nActive] = i + 4;
                    activeVal[nActive++] = x * z * g * scale[4];
                    active[nActive] = i + 5;
                    activeVal[nActive++] = y * z * g * scale[5];
                    break;
                case 3: // 5d
                    active[nActive] = i;
                    activeVal[nActive++] = (2 * zz - xx - yy) * g * scale[0];
                    active[nActive] = i + 1;
                    activeVal[nActive++] = x * z * g * scale[1];
                    active[nActive] = i + 2;
                    activeVal[nActive++] = y * z * g * scale[2];
                    active[nActive] = i + 3;
                    activeVal[nActive++] = (xx - yy) * g * scale[3];
                    active[nActive] = i + 4;
                    activeVal[nActive++] = x * y * g * scale[4];
                    break;
                case 4: // f
                    active[nActive] = i;
                    activeVal[nActive++] = x * xx * g * scale[0];
                    active[nActive] = i + 1;
                    activeVal[nActive++] = y * yy * g * scale[1];
                    active[nActive] = i + 2;
                    activeVal[nActive++] = z * zz * g * scale[2];
                    active[nActive] = i + 3;
                    activeVal[nActive++] = x * yy * g * scale[3];
                    active[nActive] = i + 4;
                    activeVal[nActive++] = xx * y * g * scale[4];
                    active[nActive] = i + 5;
                    activeVal[nActive++] = xx * z * g * scale[5];
                    active[nActive] = i + 6;
                    activeVal[nActive++] = x * zz * g * scale[6];
                    active[nActive] = i + 7;
                    activeVal[nActive++] = y * zz * g * scale[7];
                    active[nActive] = i + 8;
                    activeVal[nActive++] = yy * z * g * scale[8];
                    active[nActive] = i + 9;
                    activeVal[nActive++] = x * y * z * g * scale[9];
                    break;
                case 5: // 7f
                    active[nActive] = i;
                    activeVal[nActive++] = z * (2 * zz - 3 * xx - 3 * yy) * g * scale[0];
                    active[nActive] = i + 1;
                    activeVal[nActive++] = x * (4 * zz - xx - yy) * g * scale[1];
                    active[nActive] = i + 2;
                    activeVal[nActive++] = y * (4 * zz - xx - yy) * g * scale[2];
                    active[nActive] = i + 3;
                    activeVal[nActive++] = z * (xx - yy) * g * scale[3];
                    active[nActive] = i + 4;
                    activeVal[nActive++] = x * y * z * g * scale[4];
                    active[nActive] = i + 5;
                    activeVal[nActive++] = x * (xx - 3 * yy) * g * scale[5];
                    active[nActive] = i + 6;
                    activeVal[nActive++] = y * (3 * xx - yy) * g * scale[6];
                    break;
            }
        }
    }
    return nActive;
}

export function amplitude(ao, coefficients) {
    let sum = 0;
    for (let n = 0; n < ao.length; ++n) sum += ao[n] * coefficients[n];
    return sum;
}

function buildDensityMatrix(nao, occCoeffs, occWeights) {
    const P = new Float64Array(nao * nao);
    const rowMax = new Float64Array(nao);
    const nOcc = occCoeffs.length;
    for (let p = 0; p < nOcc; ++p) {
        const c = occCoeffs[p];
        const w = occWeights[p];
        for (let i = 0; i < nao; ++i) {
            const wi = w * c[i];
            if (wi === 0) continue;
            const row = i * nao;
            P[row + i] += wi * c[i];
            for (let j = i + 1; j < nao; ++j) {
                const v = wi * c[j];
                P[row + j] += v;
                P[j * nao + i] += v;
            }
        }
    }
    for (let i = 0; i < nao; ++i) {
        const row = i * nao;
        let m = 0;
        for (let j = 0; j < nao; ++j) {
            const v = Math.abs(P[row + j]);
            if (v > m) m = v;
        }
        rowMax[i] = m;
    }
    // Discover decoupled symmetry/spatial blocks (|P_ij| <= 1e-14) so P contraction
    // skips zero cross-block pairs (e.g. σ/π in planar molecules or distant fragments).
    const blockOf = new Int32Array(nao);
    blockOf.fill(-1);
    const queue = new Int32Array(nao);
    let nBlocks = 0;
    for (let i = 0; i < nao; ++i) {
        if (blockOf[i] !== -1) continue;
        blockOf[i] = nBlocks;
        let head = 0,
            tail = 0;
        queue[tail++] = i;
        while (head < tail) {
            const u = queue[head++];
            const row = u * nao;
            for (let v = 0; v < nao; ++v) {
                if (blockOf[v] === -1 && Math.abs(P[row + v]) > 1e-14) {
                    blockOf[v] = nBlocks;
                    queue[tail++] = v;
                }
            }
        }
        nBlocks++;
    }
    const Prows = Array.from({ length: nao }, (_, i) => P.subarray(i * nao, (i + 1) * nao));
    return { P, Prows, rowMax, blockOf, nBlocks };
}

function contractDensityBlock(Prows, idxArr, valArr, count) {
    let rho = 0;
    let a = 0;
    for (; a + 5 < count; a += 6) {
        const m0 = idxArr[a],
            m1 = idxArr[a + 1],
            m2 = idxArr[a + 2],
            m3 = idxArr[a + 3],
            m4 = idxArr[a + 4],
            m5 = idxArr[a + 5];
        const v0 = valArr[a],
            v1 = valArr[a + 1],
            v2 = valArr[a + 2],
            v3 = valArr[a + 3],
            v4 = valArr[a + 4],
            v5 = valArr[a + 5];
        const r0 = Prows[m0],
            r1 = Prows[m1],
            r2 = Prows[m2],
            r3 = Prows[m3],
            r4 = Prows[m4],
            r5 = Prows[m5];
        let s0 = r0[m1] * v1 + r0[m2] * v2 + r0[m3] * v3 + r0[m4] * v4 + r0[m5] * v5;
        let s1 = r1[m2] * v2 + r1[m3] * v3 + r1[m4] * v4 + r1[m5] * v5;
        let s2 = r2[m3] * v3 + r2[m4] * v4 + r2[m5] * v5;
        let s3 = r3[m4] * v4 + r3[m5] * v5;
        let s4 = r4[m5] * v5;
        let s5 = 0;
        for (let b = a + 6; b < count; ++b) {
            const nu = idxArr[b],
                vb = valArr[b];
            s0 += r0[nu] * vb;
            s1 += r1[nu] * vb;
            s2 += r2[nu] * vb;
            s3 += r3[nu] * vb;
            s4 += r4[nu] * vb;
            s5 += r5[nu] * vb;
        }
        rho +=
            v0 * (r0[m0] * v0 + 2 * s0) +
            v1 * (r1[m1] * v1 + 2 * s1) +
            v2 * (r2[m2] * v2 + 2 * s2) +
            v3 * (r3[m3] * v3 + 2 * s3) +
            v4 * (r4[m4] * v4 + 2 * s4) +
            v5 * (r5[m5] * v5 + 2 * s5);
    }
    for (; a < count; ++a) {
        const mu = idxArr[a];
        const vMu = valArr[a];
        const r = Prows[mu];
        let sum = 0;
        for (let b = a + 1; b < count; ++b) {
            sum += r[idxArr[b]] * valArr[b];
        }
        rho += vMu * (r[mu] * vMu + 2 * sum);
    }
    return rho;
}

function packMoCoeffs(coeffs, weights, nao) {
    const bOcc = coeffs.length;
    const chunks8 = [];
    const w8 = [];
    let p = 0;
    for (; p + 7 < bOcc; p += 8) {
        const data = new Float64Array(nao * 8);
        const c0 = coeffs[p],
            c1 = coeffs[p + 1],
            c2 = coeffs[p + 2],
            c3 = coeffs[p + 3],
            c4 = coeffs[p + 4],
            c5 = coeffs[p + 5],
            c6 = coeffs[p + 6],
            c7 = coeffs[p + 7];
        for (let i = 0; i < nao; ++i) {
            const off = i * 8;
            data[off] = c0[i];
            data[off + 1] = c1[i];
            data[off + 2] = c2[i];
            data[off + 3] = c3[i];
            data[off + 4] = c4[i];
            data[off + 5] = c5[i];
            data[off + 6] = c6[i];
            data[off + 7] = c7[i];
        }
        chunks8.push(data);
        w8.push(weights.subarray(p, p + 8));
    }
    let chunk4 = null,
        w4 = null;
    if (p + 3 < bOcc) {
        const data = new Float64Array(nao * 4);
        const c0 = coeffs[p],
            c1 = coeffs[p + 1],
            c2 = coeffs[p + 2],
            c3 = coeffs[p + 3];
        for (let i = 0; i < nao; ++i) {
            const off = i * 4;
            data[off] = c0[i];
            data[off + 1] = c1[i];
            data[off + 2] = c2[i];
            data[off + 3] = c3[i];
        }
        chunk4 = data;
        w4 = weights.subarray(p, p + 4);
        p += 4;
    }
    const rem = bOcc - p;
    let chunkRem = null,
        wRem = null;
    if (rem > 0) {
        chunkRem = new Float64Array(nao * rem);
        for (let i = 0; i < nao; ++i) {
            const off = i * rem;
            for (let k = 0; k < rem; ++k) chunkRem[off + k] = coeffs[p + k][i];
        }
        wRem = weights.subarray(p, bOcc);
    }
    return { bOcc, chunks8, w8, chunk4, w4, rem, chunkRem, wRem };
}

function contractMoPacked(packed, idxArr, valArr, cnt) {
    let rho = 0;
    const chunks8 = packed.chunks8;
    const w8 = packed.w8;
    for (let g = 0; g < chunks8.length; ++g) {
        const data = chunks8[g];
        const w = w8[g];
        let u0 = 0,
            u1 = 0,
            u2 = 0,
            u3 = 0,
            u4 = 0,
            u5 = 0,
            u6 = 0,
            u7 = 0;
        for (let a = 0; a < cnt; ++a) {
            const off = idxArr[a] * 8;
            const va = valArr[a];
            u0 += va * data[off];
            u1 += va * data[off + 1];
            u2 += va * data[off + 2];
            u3 += va * data[off + 3];
            u4 += va * data[off + 4];
            u5 += va * data[off + 5];
            u6 += va * data[off + 6];
            u7 += va * data[off + 7];
        }
        rho +=
            w[0] * u0 * u0 +
            w[1] * u1 * u1 +
            w[2] * u2 * u2 +
            w[3] * u3 * u3 +
            w[4] * u4 * u4 +
            w[5] * u5 * u5 +
            w[6] * u6 * u6 +
            w[7] * u7 * u7;
    }
    if (packed.chunk4) {
        const data = packed.chunk4;
        const w = packed.w4;
        let u0 = 0,
            u1 = 0,
            u2 = 0,
            u3 = 0;
        for (let a = 0; a < cnt; ++a) {
            const off = idxArr[a] * 4;
            const va = valArr[a];
            u0 += va * data[off];
            u1 += va * data[off + 1];
            u2 += va * data[off + 2];
            u3 += va * data[off + 3];
        }
        rho += w[0] * u0 * u0 + w[1] * u1 * u1 + w[2] * u2 * u2 + w[3] * u3 * u3;
    }
    const rem = packed.rem;
    if (rem === 3) {
        const data = packed.chunkRem;
        const w = packed.wRem;
        let u0 = 0,
            u1 = 0,
            u2 = 0;
        for (let a = 0; a < cnt; ++a) {
            const off = idxArr[a] * 3;
            const va = valArr[a];
            u0 += va * data[off];
            u1 += va * data[off + 1];
            u2 += va * data[off + 2];
        }
        rho += w[0] * u0 * u0 + w[1] * u1 * u1 + w[2] * u2 * u2;
    } else if (rem === 2) {
        const data = packed.chunkRem;
        const w = packed.wRem;
        let u0 = 0,
            u1 = 0;
        for (let a = 0; a < cnt; ++a) {
            const off = idxArr[a] * 2;
            const va = valArr[a];
            u0 += va * data[off];
            u1 += va * data[off + 1];
        }
        rho += w[0] * u0 * u0 + w[1] * u1 * u1;
    } else if (rem === 1) {
        const data = packed.chunkRem;
        const w = packed.wRem;
        let u0 = 0;
        for (let a = 0; a < cnt; ++a) {
            u0 += valArr[a] * data[idxArr[a]];
        }
        rho += w[0] * u0 * u0;
    }
    return rho;
}

export function evaluator(m, key) {
    check(m.hasBasis, "No supported orbital coefficients · 无可用轨道系数");
    const meta = getScreening(m);
    const nao = m.nao;
    const activeVal = new Float64Array(nao);
    const active = new Int32Array(nao);
    if (key === "rho" || key === "spin") {
        check(m.complete, "Incomplete occupations · 占据数不完整");
        check(key !== "spin" || m.unrestricted, "Spin density requires α and β channels · 需要双自旋通道");
        const occCoeffs = [];
        const occWeightsList = [];
        for (const o of m.mos) {
            if (o.occ > 0) {
                occCoeffs.push(o.coeff);
                occWeightsList.push(o.occ * (key === "spin" && o.spin === "β" ? -1 : 1));
            }
        }
        const nOcc = occCoeffs.length;
        const occWeights = Float64Array.from(occWeightsList);
        const twoNOcc = 2 * nOcc;
        const dm = nao <= MAX_AO ? buildDensityMatrix(nao, occCoeffs, occWeights) : null;
        const Prows = dm ? dm.Prows : null;
        const rowMax = dm ? dm.rowMax : null;
        const blockOf = dm && dm.nBlocks > 1 ? dm.blockOf : null;
        const nBlocks = dm ? dm.nBlocks : 1;
        const blockIdx = blockOf ? Array.from({ length: nBlocks }, () => new Int32Array(nao + 1)) : null;
        const blockVal = blockOf ? Array.from({ length: nBlocks }, () => new Float64Array(nao + 1)) : null;
        const blockCount = blockOf ? new Int32Array(nBlocks) : null;
        // Group occupied MOs by density-matrix block when blocks exist so each block
        // can independently pick P contraction (cnt <= 2 * nBlkOcc) or sparse MO contraction.
        let blockMoPacked = null;
        let hasMixedMos = false;
        if (blockOf) {
            const bLists = Array.from({ length: nBlocks }, () => []);
            const wLists = Array.from({ length: nBlocks }, () => []);
            for (let p = 0; p < nOcc; ++p) {
                const c = occCoeffs[p];
                let blk = -1;
                for (let i = 0; i < nao; ++i) {
                    if (Math.abs(c[i]) > 1e-14) {
                        const b = blockOf[i];
                        if (blk === -1) blk = b;
                        else if (blk !== b) {
                            hasMixedMos = true;
                            break;
                        }
                    }
                }
                if (hasMixedMos) break;
                if (blk >= 0) {
                    bLists[blk].push(c);
                    wLists[blk].push(occWeights[p]);
                }
            }
            if (!hasMixedMos) {
                blockMoPacked = bLists.map((list, blk) =>
                    packMoCoeffs(list, Float64Array.from(wLists[blk]), nao),
                );
            }
        }
        const usePerBlock = Boolean(blockOf && !hasMixedMos);
        const allMoPacked = usePerBlock ? null : packMoCoeffs(occCoeffs, occWeights, nao);
        const clampRho = key === "rho";
        if (usePerBlock && nBlocks === 2) {
            const idx0 = blockIdx[0],
                val0 = blockVal[0],
                idx1 = blockIdx[1],
                val1 = blockVal[1];
            const mo0 = blockMoPacked[0],
                lim0 = 2 * mo0.bOcc;
            const mo1 = blockMoPacked[1],
                lim1 = 2 * mo1.bOcc;
            const srm = new Float64Array(nao);
            for (let i = 0; i < nao; ++i) {
                srm[i] = blockOf[i] === 0 ? rowMax[i] : -rowMax[i];
            }
            return (x, y, z) => {
                const nRaw = basisAtActive(meta, x, y, z, activeVal, active);
                if (nRaw === 0) return 0;
                let maxAo = 0;
                for (let a = 0; a < nRaw; ++a) {
                    const av = Math.abs(activeVal[a]);
                    if (av > maxAo) maxAo = av;
                }
                if (maxAo === 0) return 0;
                const thresh = DENSITY_EPS / maxAo;
                let c0 = 0,
                    c1 = 0;
                for (let a = 0; a < nRaw; ++a) {
                    const v = activeVal[a];
                    const idx = active[a];
                    const w = srm[idx];
                    if (w > 0) {
                        if (Math.abs(v) * w >= thresh) {
                            idx0[c0] = idx;
                            val0[c0++] = v;
                        }
                    } else if (Math.abs(v) * -w >= thresh) {
                        idx1[c1] = idx;
                        val1[c1++] = v;
                    }
                }
                let rho = 0;
                if (c0 > 0) {
                    rho +=
                        c0 <= lim0
                            ? contractDensityBlock(Prows, idx0, val0, c0)
                            : contractMoPacked(mo0, idx0, val0, c0);
                }
                if (c1 > 0) {
                    rho +=
                        c1 <= lim1
                            ? contractDensityBlock(Prows, idx1, val1, c1)
                            : contractMoPacked(mo1, idx1, val1, c1);
                }
                return clampRho && rho < 0 ? 0 : rho;
            };
        }
        return (x, y, z) => {
            const nRaw = basisAtActive(meta, x, y, z, activeVal, active);
            if (nRaw === 0) return 0;
            let nActive = nRaw;
            if (rowMax) {
                let maxAo = 0;
                for (let a = 0; a < nRaw; ++a) {
                    const av = Math.abs(activeVal[a]);
                    if (av > maxAo) maxAo = av;
                }
                if (maxAo === 0) return 0;
                const thresh = DENSITY_EPS / maxAo;
                if (usePerBlock) {
                    blockCount.fill(0);
                    nActive = 0;
                    for (let a = 0; a < nRaw; ++a) {
                        const idx = active[a];
                        const v = activeVal[a];
                        if (Math.abs(v) * rowMax[idx] >= thresh) {
                            const blk = blockOf[idx];
                            const pos = blockCount[blk]++;
                            blockIdx[blk][pos] = idx;
                            blockVal[blk][pos] = v;
                            nActive++;
                        }
                    }
                    if (nActive === 0) return 0;
                    let rho = 0;
                    for (let blk = 0; blk < nBlocks; ++blk) {
                        const cnt = blockCount[blk];
                        if (cnt === 0) continue;
                        const bPacked = blockMoPacked[blk];
                        const bOcc = bPacked.bOcc;
                        if (cnt <= 2 * bOcc) {
                            rho += contractDensityBlock(Prows, blockIdx[blk], blockVal[blk], cnt);
                        } else if (bOcc > 0) {
                            rho += contractMoPacked(bPacked, blockIdx[blk], blockVal[blk], cnt);
                        }
                    }
                    return clampRho && rho < 0 ? 0 : rho;
                }
                nActive = 0;
                for (let a = 0; a < nRaw; ++a) {
                    const idx = active[a];
                    const v = activeVal[a];
                    if (Math.abs(v) * rowMax[idx] >= thresh) {
                        active[nActive] = idx;
                        activeVal[nActive++] = v;
                    }
                }
                if (nActive === 0) return 0;
            }
            let rho = 0;
            if (Prows && nActive <= twoNOcc) {
                rho = contractDensityBlock(Prows, active, activeVal, nActive);
            } else {
                rho = contractMoPacked(allMoPacked, active, activeVal, nActive);
            }
            return clampRho && rho < 0 ? 0 : rho;
        };
    }
    const mo = m.mos[Number(key)];
    check(mo?.coeff, "Select a molecular orbital · 请选轨道");
    const coeff = mo.coeff;
    return (x, y, z) => {
        const nActive = basisAtActive(meta, x, y, z, activeVal, active);
        let sum = 0;
        for (let a = 0; a < nActive; ++a) {
            sum += activeVal[a] * coeff[active[a]];
        }
        return sum;
    };
}
