// A conforming six-tetrahedra decomposition around each cell's 000–111
// diagonal. Interpolate edges once. Physical normals follow A^-T grad(f).
import { BOHR, check, cross, det } from "./model.mjs";
import { sampler } from "./field.mjs";

const TETS = [
    [0, 1, 3, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 6, 4, 7],
    [0, 4, 5, 7],
    [0, 5, 1, 7],
];

const INITIAL_VERTS = 1024;
const INITIAL_FACES = 2048;
const INITIAL_CORNERS = 1024;

function cancelledError() {
    const err = new Error("Render cancelled · 已取消计算");
    err.cancelled = true;
    return err;
}

function createIsosurfaceContext(grid, levels, mapping = null) {
    for (const level of levels) {
        check(Number.isFinite(level) && level !== 0, "Choose a positive isovalue · 等值须为正数");
    }
    const {
        dims: [nx, ny, nz],
        origin: [ox, oy, oz],
        axes: [a, b, c],
        values: v,
    } = grid;
    const p0 = ny * nz,
        p1 = nz,
        size = v.length;
    const d = det(grid.axes);
    const r0 = cross(b, c),
        r1 = cross(c, a),
        r2 = cross(a, b);
    const inv00 = r0[0] / d,
        inv01 = r0[1] / d,
        inv02 = r0[2] / d;
    const inv10 = r1[0] / d,
        inv11 = r1[1] / d,
        inv12 = r1[2] / d;
    const inv20 = r2[0] / d,
        inv21 = r2[1] / d,
        inv22 = r2[2] / d;
    const ax = a[0],
        ay = a[1],
        az = a[2];
    const bx = b[0],
        by = b[1],
        bz = b[2];
    const cx = c[0],
        cy = c[1],
        cz = c[2];
    const nx1 = nx - 1,
        ny1 = ny - 1,
        nz1 = nz - 1;
    const nxLim = nx1 - 1e-9,
        nyLim = ny1 - 1e-9,
        nzLim = nz1 - 1e-9;

    const sample = mapping && sampler(mapping);
    const samplePos = sample ? [0, 0, 0] : null;

    // Lazy per-voxel cache: voxel index -> offset in cornerData (stride 9: rx, ry, rz, gx, gy, gz, i, j, k).
    const cornerCache = new Map();
    let cornerData = new Float64Array(INITIAL_CORNERS * 9);
    let cornerLen = 0;

    function cornerOffset(index) {
        let off = cornerCache.get(index);
        if (off !== undefined) return off;
        const i = (index / p0) | 0;
        const rem = index - i * p0;
        const j = (rem / p1) | 0;
        const k = rem - j * p1;
        const left0 = i > 0 ? p0 : 0,
            right0 = i < nx1 ? p0 : 0;
        const left1 = j > 0 ? p1 : 0,
            right1 = j < ny1 ? p1 : 0;
        const left2 = k > 0 ? 1 : 0,
            right2 = k < nz1 ? 1 : 0;
        const dv0 = (v[index + right0] - v[index - left0]) / (left0 && right0 ? 2 : 1);
        const dv1 = (v[index + right1] - v[index - left1]) / (left1 && right1 ? 2 : 1);
        const dv2 = (v[index + right2] - v[index - left2]) / (left2 && right2 ? 2 : 1);
        off = cornerLen;
        if (off + 9 > cornerData.length) {
            const next = new Float64Array(cornerData.length * 2);
            next.set(cornerData);
            cornerData = next;
        }
        cornerData[off] = ox + i * ax + j * bx + k * cx;
        cornerData[off + 1] = oy + i * ay + j * by + k * cy;
        cornerData[off + 2] = oz + i * az + j * bz + k * cz;
        cornerData[off + 3] = inv00 * dv0 + inv10 * dv1 + inv20 * dv2;
        cornerData[off + 4] = inv01 * dv0 + inv11 * dv1 + inv21 * dv2;
        cornerData[off + 5] = inv02 * dv0 + inv12 * dv1 + inv22 * dv2;
        cornerData[off + 6] = i;
        cornerData[off + 7] = j;
        cornerData[off + 8] = k;
        cornerLen = off + 9;
        cornerCache.set(index, off);
        return off;
    }

    const states = levels.map((level) => ({
        level,
        phase: Math.sign(level),
        sign: -Math.sign(level),
        verts: new Float32Array(INITIAL_VERTS * 3),
        normals: new Float32Array(INITIAL_VERTS * 3),
        faces: new Uint32Array(INITIAL_FACES * 3),
        colors: sample ? new Float64Array(INITIAL_VERTS) : null,
        vertCount: 0,
        faceLen: 0,
        edge: new Map(),
        area: 0,
        vol6: 0,
        clipped: false,
    }));

    function vertex(st, u, w) {
        if (u > w) {
            const tmp = u;
            u = w;
            w = tmp;
        }
        const level = st.level;
        const vu = v[u],
            vw = v[w];
        const key = vu === level ? u * size + u : vw === level ? w * size + w : u * size + w;
        const cached = st.edge.get(key);
        if (cached !== undefined) return cached;
        const t = (level - vu) / (vw - vu);
        const o0 = cornerOffset(u),
            o1 = cornerOffset(w);
        const cd = cornerData;
        const rx = cd[o0] + t * (cd[o1] - cd[o0]);
        const ry = cd[o0 + 1] + t * (cd[o1 + 1] - cd[o0 + 1]);
        const rz = cd[o0 + 2] + t * (cd[o1 + 2] - cd[o0 + 2]);
        const sign = st.sign;
        const gnx = sign * (cd[o0 + 3] + t * (cd[o1 + 3] - cd[o0 + 3]));
        const gny = sign * (cd[o0 + 4] + t * (cd[o1 + 4] - cd[o0 + 4]));
        const gnz = sign * (cd[o0 + 5] + t * (cd[o1 + 5] - cd[o0 + 5]));
        const length = Math.hypot(gnx, gny, gnz) || 1;
        if (!st.clipped) {
            const si = cd[o0 + 6] + t * (cd[o1 + 6] - cd[o0 + 6]);
            const sj = cd[o0 + 7] + t * (cd[o1 + 7] - cd[o0 + 7]);
            const sk = cd[o0 + 8] + t * (cd[o1 + 8] - cd[o0 + 8]);
            if (si < 1e-9 || si >= nxLim || sj < 1e-9 || sj >= nyLim || sk < 1e-9 || sk >= nzLim) {
                st.clipped = true;
            }
        }
        const id = st.vertCount;
        check(id < 250000, "Surface too dense · 等值面超过 25 万个顶点，请增大等值或降低分辨率");
        const v3 = id * 3;
        if (v3 + 3 > st.verts.length) {
            const nextVerts = new Float32Array(st.verts.length * 2);
            nextVerts.set(st.verts);
            st.verts = nextVerts;
            const nextNormals = new Float32Array(st.normals.length * 2);
            nextNormals.set(st.normals);
            st.normals = nextNormals;
            if (st.colors) {
                const nextColors = new Float64Array(st.colors.length * 2);
                nextColors.set(st.colors);
                st.colors = nextColors;
            }
        }
        if (sample) {
            samplePos[0] = rx;
            samplePos[1] = ry;
            samplePos[2] = rz;
            const value = sample(samplePos);
            check(value !== null, "Map does not cover the surface · 映射网格需完全覆盖等值面");
            st.colors[id] = value;
        }
        st.verts[v3] = rx * BOHR;
        st.verts[v3 + 1] = ry * BOHR;
        st.verts[v3 + 2] = rz * BOHR;
        st.normals[v3] = gnx / length;
        st.normals[v3 + 1] = gny / length;
        st.normals[v3 + 2] = gnz / length;
        st.vertCount = id + 1;
        st.edge.set(key, id);
        return id;
    }

    function triangle(st, i, j, k) {
        if (i === j || j === k || k === i) return;
        const verts = st.verts,
            norms = st.normals;
        const i3 = i * 3,
            j3 = j * 3,
            k3 = k * 3;
        const px = verts[i3],
            py = verts[i3 + 1],
            pz = verts[i3 + 2];
        const qx = verts[j3] - px,
            qy = verts[j3 + 1] - py,
            qz = verts[j3 + 2] - pz;
        const rx = verts[k3] - px,
            ry = verts[k3 + 1] - py,
            rz = verts[k3 + 2] - pz;
        const nx_ = qy * rz - qz * ry;
        const ny_ = qz * rx - qx * rz;
        const nz_ = qx * ry - qy * rx;
        const twice = Math.hypot(nx_, ny_, nz_);
        if (twice < 1e-18) return;
        const outward =
            nx_ * (norms[i3] + norms[j3] + norms[k3]) +
                ny_ * (norms[i3 + 1] + norms[j3 + 1] + norms[k3 + 1]) +
                nz_ * (norms[i3 + 2] + norms[j3 + 2] + norms[k3 + 2]) >=
            0;
        const fLen = st.faceLen;
        if (fLen + 3 > st.faces.length) {
            const nextFaces = new Uint32Array(st.faces.length * 2);
            nextFaces.set(st.faces);
            st.faces = nextFaces;
        }
        const faces = st.faces;
        faces[fLen] = i;
        if (outward) {
            faces[fLen + 1] = j;
            faces[fLen + 2] = k;
        } else {
            faces[fLen + 1] = k;
            faces[fLen + 2] = j;
        }
        st.faceLen = fLen + 3;
        st.area += twice / 2;
        st.vol6 += (outward ? 1 : -1) * (px * nx_ + py * ny_ + pz * nz_);
    }

    let minPos = Infinity,
        maxNeg = -Infinity;
    for (let s = 0; s < states.length; s++) {
        const lvl = states[s].level;
        if (lvl > 0 && lvl < minPos) minPos = lvl;
        if (lvl < 0 && lvl > maxNeg) maxNeg = lvl;
    }

    const s1 = p0,
        s2 = p1,
        s3 = p0 + p1;
    const corners = new Int32Array(8);
    const inside = new Int32Array(4);
    const outside = new Int32Array(4);
    const numStates = states.length;

    function processSlice(x) {
        const xOff = x * p0;
        for (let y = 0; y < ny1; y++) {
            const xyOff = xOff + y * p1;
            let v0 = v[xyOff],
                v1 = v[xyOff + s1],
                v2 = v[xyOff + s2],
                v3 = v[xyOff + s3];
            for (let z = 0; z < nz1; z++) {
                const c0 = xyOff + z;
                const c4 = c0 + 1;
                const c5 = c4 + s1;
                const c6 = c4 + s2;
                const c7 = c4 + s3;
                const v4 = v[c4],
                    v5 = v[c5],
                    v6 = v[c6],
                    v7 = v[c7];
                let lo = v0,
                    hi = v0;
                if (v1 < lo) lo = v1;
                else if (v1 > hi) hi = v1;
                if (v2 < lo) lo = v2;
                else if (v2 > hi) hi = v2;
                if (v3 < lo) lo = v3;
                else if (v3 > hi) hi = v3;
                if (v4 < lo) lo = v4;
                else if (v4 > hi) hi = v4;
                if (v5 < lo) lo = v5;
                else if (v5 > hi) hi = v5;
                if (v6 < lo) lo = v6;
                else if (v6 > hi) hi = v6;
                if (v7 < lo) lo = v7;
                else if (v7 > hi) hi = v7;
                if (hi >= minPos || lo <= maxNeg) {
                    let cornersLoaded = false;
                    for (let s = 0; s < numStates; s++) {
                        const st = states[s];
                        const lvl = st.level;
                        const phase = st.phase;
                        if (phase > 0 ? hi < lvl || lo >= lvl : lo > lvl || hi <= lvl) continue;
                        let mask = 0;
                        if (phase > 0) {
                            if (v0 >= lvl) mask |= 1;
                            if (v1 >= lvl) mask |= 2;
                            if (v2 >= lvl) mask |= 4;
                            if (v3 >= lvl) mask |= 8;
                            if (v4 >= lvl) mask |= 16;
                            if (v5 >= lvl) mask |= 32;
                            if (v6 >= lvl) mask |= 64;
                            if (v7 >= lvl) mask |= 128;
                        } else {
                            if (v0 <= lvl) mask |= 1;
                            if (v1 <= lvl) mask |= 2;
                            if (v2 <= lvl) mask |= 4;
                            if (v3 <= lvl) mask |= 8;
                            if (v4 <= lvl) mask |= 16;
                            if (v5 <= lvl) mask |= 32;
                            if (v6 <= lvl) mask |= 64;
                            if (v7 <= lvl) mask |= 128;
                        }
                        if (mask === 0 || mask === 255) continue;
                        if (!cornersLoaded) {
                            corners[0] = c0;
                            corners[1] = c0 + s1;
                            corners[2] = c0 + s2;
                            corners[3] = c0 + s3;
                            corners[4] = c4;
                            corners[5] = c5;
                            corners[6] = c6;
                            corners[7] = c7;
                            cornersLoaded = true;
                        }
                        for (let t = 0; t < 6; t++) {
                            const tet = TETS[t];
                            let inCount = 0,
                                outCount = 0;
                            for (let m = 0; m < 4; m++) {
                                const ci = tet[m];
                                if (mask & (1 << ci)) inside[inCount++] = corners[ci];
                                else outside[outCount++] = corners[ci];
                            }
                            if (!inCount || !outCount) continue;
                            if (inCount === 2) {
                                const i = inside[0],
                                    j = inside[1],
                                    k = outside[0],
                                    l = outside[1];
                                const e0 = vertex(st, i, k),
                                    e1 = vertex(st, i, l),
                                    e2 = vertex(st, j, l),
                                    e3 = vertex(st, j, k);
                                triangle(st, e0, e1, e2);
                                triangle(st, e0, e2, e3);
                            } else if (inCount === 1) {
                                const u = inside[0];
                                triangle(
                                    st,
                                    vertex(st, u, outside[0]),
                                    vertex(st, u, outside[1]),
                                    vertex(st, u, outside[2]),
                                );
                            } else {
                                const u = outside[0];
                                triangle(
                                    st,
                                    vertex(st, u, inside[0]),
                                    vertex(st, u, inside[1]),
                                    vertex(st, u, inside[2]),
                                );
                            }
                        }
                    }
                }
                v0 = v4;
                v1 = v5;
                v2 = v6;
                v3 = v7;
            }
        }
    }

    function finalize() {
        // Even an enclosing surface lying wholly *outside* the box is not a measurable volume.
        let unclipped = 0;
        for (let s = 0; s < numStates; s++) if (!states[s].clipped) unclipped++;
        for (let i = 0; i < nx && unclipped > 0; i++) {
            const iOff = i * p0;
            const onI = i === 0 || i === nx1;
            for (let j = 0; j < ny && unclipped > 0; j++) {
                const ijOff = iOff + j * p1;
                const step = onI || j === 0 || j === ny1 ? 1 : nz1;
                for (let k = 0; k < nz && unclipped > 0; k += step) {
                    const val = v[ijOff + k];
                    for (let s = 0; s < numStates; s++) {
                        const st = states[s];
                        if (!st.clipped && (val - st.level) * st.phase >= 0) {
                            st.clipped = true;
                            unclipped--;
                        }
                    }
                }
            }
        }

        return states.map((st) => ({
            level: st.level,
            vertices: st.verts.slice(0, st.vertCount * 3),
            normals: st.normals.slice(0, st.vertCount * 3),
            faces: st.faces.slice(0, st.faceLen),
            colors: st.colors ? st.colors.slice(0, st.vertCount) : new Float64Array(0),
            area: st.area,
            volume: st.clipped || !st.faceLen ? null : Math.abs(st.vol6) / 6,
            clipped: st.clipped,
        }));
    }

    return { nx1, processSlice, finalize };
}

export function isosurfaces(grid, levels, mapping = null) {
    if (!levels.length) return [];
    const ctx = createIsosurfaceContext(grid, levels, mapping);
    for (let x = 0; x < ctx.nx1; x++) ctx.processSlice(x);
    return ctx.finalize();
}

export async function isosurfacesAsync(
    grid,
    levels,
    mapping = null,
    { report = () => {}, cancelled = () => false, yieldTurn = () => new Promise((r) => setTimeout(r, 0)) } = {},
) {
    if (cancelled()) throw cancelledError();
    if (!levels.length) {
        report(1);
        return [];
    }
    const ctx = createIsosurfaceContext(grid, levels, mapping);
    for (let x = 0; x < ctx.nx1; x++) {
        if (!(x % 8)) {
            if (x > 0) await yieldTurn();
            if (cancelled()) throw cancelledError();
            report(x / ctx.nx1);
        }
        ctx.processSlice(x);
    }
    if (cancelled()) throw cancelledError();
    report(1);
    return ctx.finalize();
}

export function isosurface(grid, level, mapping = null) {
    return isosurfaces(grid, [level], mapping)[0];
}

export function exportObj(surfaces) {
    const lines = ["# ZAO WaveLens · Angstrom"];
    let base = 1;
    for (const { level, vertices, faces } of surfaces) {
        lines.push("o " + (level > 0 ? "positive" : "negative") + "_" + Math.abs(level));
        for (let i = 0; i < vertices.length; i += 3)
            lines.push("v " + vertices[i] + " " + vertices[i + 1] + " " + vertices[i + 2]);
        for (let i = 0; i < faces.length; i += 3)
            lines.push("f " + (base + faces[i]) + " " + (base + faces[i + 1]) + " " + (base + faces[i + 2]));
        base += vertices.length / 3;
    }
    return lines.join("\n") + "\n";
}
