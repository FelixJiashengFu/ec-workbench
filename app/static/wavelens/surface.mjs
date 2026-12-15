// A conforming six-tetrahedra decomposition around each cell's 000–111
// diagonal. Interpolate edges once. Physical normals follow A^-T grad(f).
import { BOHR, check, cross, det, difference, dot, norm } from "./model.mjs";
import { position, sampler } from "./field.mjs";

const TETS = [
    [0, 1, 3, 7],
    [0, 3, 2, 7],
    [0, 2, 6, 7],
    [0, 6, 4, 7],
    [0, 4, 5, 7],
    [0, 5, 1, 7],
];

export function isosurface(grid, level, mapping = null) {
    check(Number.isFinite(level) && level !== 0, "Choose a positive isovalue · 等值须为正数");
    const {
        dims: [nx, ny, nz],
        axes: [a, b, c],
        values: v,
    } = grid;
    const pitch = [ny * nz, nz, 1],
        size = v.length;
    const phase = Math.sign(level),
        d = det(grid.axes);
    const invT = [cross(b, c), cross(c, a), cross(a, b)].map((row) => row.map((t) => (-phase * t) / d));
    const verts = [],
        faces = [],
        normals = [],
        colors = [],
        edge = new Map();
    const sample = mapping && sampler(mapping);
    let area = 0,
        vol6 = 0,
        clipped = false;
    function point(index) {
        const i = Math.floor(index / pitch[0]),
            j = Math.floor(index / nz) % ny,
            k = index % nz;
        const ijk = [i, j, k];
        const n = [0, 0, 0];
        for (let axis = 0; axis < 3; ++axis) {
            const h = pitch[axis],
                left = ijk[axis] > 0 ? h : 0,
                right = ijk[axis] + 1 < grid.dims[axis] ? h : 0;
            const dv = (v[index + right] - v[index - left]) / (left && right ? 2 : 1);
            for (let q = 0; q < 3; ++q) n[q] += invT[axis][q] * dv;
        }
        return [position(grid, i, j, k), n, ijk];
    }
    function vertex(u, w) {
        if (u > w) [u, w] = [w, u];
        const key = v[u] === level ? u * size + u : v[w] === level ? w * size + w : u * size + w;
        const cached = edge.get(key);
        if (cached !== undefined) return cached;
        const t = (level - v[u]) / (v[w] - v[u]);
        const [r0, n0, g0] = point(u),
            [r1, n1, g1] = point(w);
        const r = r0.map((x, i) => x + t * (r1[i] - x));
        const n = n0.map((x, i) => x + t * (n1[i] - x)),
            length = norm(n) || 1;
        clipped ||= g0.some((x, i) => {
            const s = x + t * (g1[i] - x);
            return s < 1e-9 || s >= grid.dims[i] - 1 - 1e-9;
        });
        const id = verts.length;
        check(id < 250000, "Surface too dense · 等值面超过 25 万个顶点，请增大等值或降低分辨率");
        if (sample) {
            const value = sample(r);
            check(value !== null, "Map does not cover the surface · 映射网格需完全覆盖等值面");
            colors.push(value);
        }
        verts.push(r.map((x) => x * BOHR));
        normals.push(n.map((x) => x / length));
        edge.set(key, id);
        return id;
    }
    function triangle(i, j, k) {
        if (i === j || j === k || k === i) return;
        const p = verts[i],
            q = verts[j],
            r = verts[k];
        const normal = cross(difference(q, p), difference(r, p));
        const twice = norm(normal);
        if (twice < 1e-18) return;
        const outward = dot(normal, normals[i]) + dot(normal, normals[j]) + dot(normal, normals[k]) >= 0;
        if (outward) faces.push(i, j, k);
        else faces.push(i, k, j);
        area += twice / 2;
        vol6 += (outward ? 1 : -1) * dot(p, normal);
    }
    const steps = [0, pitch[0], nz, pitch[0] + nz, 1, pitch[0] + 1, nz + 1, pitch[0] + nz + 1];
    const corners = new Int32Array(8);
    for (let x = 0; x < nx - 1; x++)
        for (let y = 0; y < ny - 1; y++)
            for (let z = 0; z < nz - 1; z++) {
                const base = x * pitch[0] + y * nz + z;
                let mask = 0;
                for (let i = 0; i < 8; ++i) {
                    const n = base + steps[i];
                    corners[i] = n;
                    if ((v[n] - level) * phase >= 0) mask |= 1 << i;
                }
                if (mask === 0 || mask === 255) continue;
                for (const tet of TETS) {
                    const inside = [],
                        outside = [];
                    for (const i of tet) (mask & (1 << i) ? inside : outside).push(corners[i]);
                    if (!inside.length || !outside.length) continue;
                    if (inside.length === 2) {
                        const [i, j] = inside,
                            [k, l] = outside;
                        const e0 = vertex(i, k),
                            e1 = vertex(i, l),
                            e2 = vertex(j, l),
                            e3 = vertex(j, k);
                        triangle(e0, e1, e2);
                        triangle(e0, e2, e3);
                    } else {
                        const u = inside.length === 1 ? inside[0] : outside[0];
                        const [i, j, k] = inside.length === 1 ? outside : inside;
                        triangle(vertex(u, i), vertex(u, j), vertex(u, k));
                    }
                }
            }
    // Even an enclosing surface lying wholly *outside* the box is not a measurable volume.
    for (let i = 0; i < nx && !clipped; i++)
        for (let j = 0; j < ny && !clipped; j++) {
            const step = i === 0 || j === 0 || i === nx - 1 || j === ny - 1 ? 1 : nz - 1;
            for (let k = 0; k < nz; k += step)
                if ((v[i * pitch[0] + j * nz + k] - level) * phase >= 0) {
                    clipped = true;
                    break;
                }
        }
    return {
        level,
        vertices: Float32Array.from(verts.flat()),
        normals: Float32Array.from(normals.flat()),
        faces: Uint32Array.from(faces),
        colors: Float64Array.from(colors),
        area,
        volume: clipped || !faces.length ? null : Math.abs(vol6) / 6,
        clipped,
    };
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
