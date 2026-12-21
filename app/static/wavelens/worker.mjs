import { BOHR, MAX_BYTES, check, describe } from "./model.mjs";
import { parseFile } from "./formats.mjs";
import { GridCache, evaluateAsync, offset, onGridAsync, pair, position, stats, subtract } from "./field.mjs";
import { isosurfacesAsync, exportObj } from "./surface.mjs";
import { writeCube } from "./cube.mjs";

const SLICE_AXES = { XY: [0, 1, 2], YZ: [1, 2, 0], XZ: [0, 2, 1] };
const MAX_SLICE_CSV_SAMPLES = 500000;
const MESH_PROGRESS_MIN_VOXELS = 128 * 1024;

export function csvCell(x) {
    let value = String(x ?? "");
    if (typeof x === "string" && /^\s*[-+=@\t\r]/.test(x)) value = "'" + value;
    return '"' + value.replaceAll('"', '""') + '"';
}

export async function formatSliceCsv(
    grid,
    plane,
    layer,
    { yieldTurn = () => new Promise((r) => setTimeout(r, 0)) } = {},
) {
    const axes = SLICE_AXES[plane];
    check(axes, "Invalid slice plane · 无效切片平面");
    const [a, b, c] = axes;
    const layerIndex = Number(layer);
    check(
        Number.isInteger(layerIndex) && layerIndex >= 0 && layerIndex < grid.dims[c],
        "Invalid slice layer · 无效切片层号",
    );
    const nx = grid.dims[a];
    const ny = grid.dims[b];
    check(
        nx * ny <= MAX_SLICE_CSV_SAMPLES,
        "Over 500k samples. Export the Cube grid instead. · 单层导出上限为 50 万点，请用 Cube 导出完整网格。",
    );
    const header = ["i", "j", "layer", "x_A", "y_A", "z_A", "value"].map(csvCell).join(",");
    const chunks = ["\ufeff" + header + "\r\n"];
    const indices = [0, 0, 0];
    indices[c] = layerIndex;
    const layer1 = layerIndex + 1;
    let lines = [];
    for (let j = 0; j < ny; j++) {
        if (j > 0 && !(j % 32)) {
            if (lines.length) {
                chunks.push(lines.join("\r\n") + "\r\n");
                lines = [];
            }
            await yieldTurn();
        }
        indices[b] = j;
        for (let i = 0; i < nx; i++) {
            indices[a] = i;
            const value = grid.values[offset(grid, indices[0], indices[1], indices[2])];
            const r = position(grid, indices[0], indices[1], indices[2]);
            lines.push(
                [i + 1, j + 1, layer1, r[0] * BOHR, r[1] * BOHR, r[2] * BOHR, value].map(csvCell).join(","),
            );
        }
    }
    if (lines.length) chunks.push(lines.join("\r\n") + "\r\n");
    return new Blob(chunks, { type: "text/csv;charset=utf-8" });
}

async function extractMeshesAsync(g, summary, iso, mapping = null, hooks = {}) {
    const levels = [];
    if (summary.max >= iso) levels.push(iso);
    if (summary.min <= -iso) levels.push(-iso);
    if (!levels.length) {
        hooks.report?.(1);
        return [];
    }
    const surfaces = await isosurfacesAsync(g, levels, mapping, hooks);
    return surfaces.filter((m) => m.faces.length);
}

export function collectTransferables(value) {
    if (!Array.isArray(value?.meshes)) return [];
    const buffers = new Set();
    for (const group of value.meshes) {
        if (!Array.isArray(group)) continue;
        for (const mesh of group) {
            for (const view of [mesh?.vertices, mesh?.normals, mesh?.faces, mesh?.colors]) {
                if (ArrayBuffer.isView(view) && view.buffer instanceof ArrayBuffer && view.buffer.byteLength > 0) {
                    buffers.add(view.buffer);
                }
            }
        }
    }
    return [...buffers];
}

export function createWorkerHandler({ postMessage, crypto: cryptoImpl, statsFn = stats, pairFn = pair } = {}) {
    const molecules = new Map();
    const cache = new GridCache({ maxEntries: 12, maxBytes: 128 * 1024 * 1024 });
    const statsCache = new WeakMap();
    const pairCache = new WeakMap();
    const cancelledIds = new Set();
    let activeRenderId = null;
    let result;

    const cacheKey = (ref, resolution) => JSON.stringify([ref.id, String(ref.key), resolution]);
    const isCancelled = (id) => cancelledIds.has(id);
    function throwIfCancelled(id) {
        if (!isCancelled(id)) return;
        const err = new Error("Render cancelled · 已取消计算");
        err.cancelled = true;
        throw err;
    }

    function cachedStats(g) {
        let summary = statsCache.get(g);
        if (!summary) {
            summary = statsFn(g);
            statsCache.set(g, summary);
        }
        return summary;
    }

    function cachedPair(first, second) {
        let inner = pairCache.get(first);
        if (!inner) {
            inner = new WeakMap();
            pairCache.set(first, inner);
        }
        let overlap = inner.get(second);
        if (!overlap) {
            overlap = pairFn(first, second);
            inner.set(second, overlap);
        }
        return overlap;
    }

    async function field(ref, resolution, id, mapRatio = (r) => r) {
        throwIfCancelled(id);
        const key = cacheKey(ref, resolution);
        const cached = cache.get(key);
        if (cached) return cached;
        const m = molecules.get(ref.id);
        check(m, "Select a molecule · 请先选择分子");
        const g = await evaluateAsync(m, ref.key, resolution, {
            report: (ratio) => {
                if (!isCancelled(id)) postMessage({ id, ratio: mapRatio(ratio) });
            },
            cancelled: () => isCancelled(id),
        });
        throwIfCancelled(id);
        cache.set(key, ref.id, g);
        return g;
    }

    async function render(req) {
        const { a, b, mode, resolution, interpolate, align, squared, id } = req;
        const needSecond = mode !== "single" && mode !== "slice";
        const isSlice = mode === "slice";
        const isDiff = mode === "diff";
        const evalSpan = isSlice ? 1 : isDiff ? 0.6 : 0.75;
        const resampleBase = 0.6;
        const resampleSpan = 0.2;
        const meshBase = isDiff ? 0.8 : 0.75;
        const meshSpan = 1 - meshBase;
        const keyA = cacheKey(a, resolution);
        const keyB = needSecond ? cacheKey(b, resolution) : null;
        const needEvalA = !cache.has(keyA);
        const needEvalB = needSecond && keyA !== keyB && !cache.has(keyB);
        const bothUncached = needEvalA && needEvalB;
        let emittedProgress = false;
        const emitRatio = (ratio) => {
            emittedProgress = true;
            if (!isCancelled(id)) postMessage({ id, ratio });
        };
        const first = await field(a, resolution, id, (r) => {
            emittedProgress = true;
            return bothUncached ? r * (evalSpan * 0.5) : r * evalSpan;
        });
        const second = needSecond
            ? await field(b, resolution, id, (r) => {
                  emittedProgress = true;
                  return bothUncached ? evalSpan * 0.5 + r * (evalSpan * 0.5) : r * evalSpan;
              })
            : null;
        throwIfCancelled(id);
        let fields = [first],
            comparison = null;
        if (mode === "split") fields.push(second);
        if (isDiff) {
            const aligned = await onGridAsync(first, second, interpolate, {
                report: (r) => emitRatio(resampleBase + r * resampleSpan),
                cancelled: () => isCancelled(id),
            });
            throwIfCancelled(id);
            const delta = subtract(first, aligned, squared, align);
            comparison = { ...delta.overlap, sign: delta.sign, resampled: !!aligned.resampled };
            fields = [delta];
        }
        if (mode === "split" && a.id === b.id) comparison = cachedPair(first, second);
        const summaries = fields.map(cachedStats);
        const limit = Math.max(...summaries.map((s) => Math.max(s.max, -s.min)));
        let iso = req.iso;
        if (!iso) {
            iso =
                fields[0].kind === "mo"
                    ? 0.045
                    : fields[0].kind === "rho"
                      ? mode === "map"
                          ? 0.001
                          : 0.005
                      : fields[0].kind === "esp"
                        ? 0.04
                        : 0.003;
            if ((limit > 0 && limit <= iso) || fields[0].kind === "scalar") iso = limit * 0.18;
            iso = Number((iso || 0.01).toPrecision(4));
        }
        check(Number.isFinite(iso) && iso > 0, "Invalid isovalue · 等值须为有限正数");
        throwIfCancelled(id);
        const meshes = [];
        for (let i = 0; i < fields.length; i++) {
            throwIfCancelled(id);
            if (isSlice) {
                meshes.push([]);
                continue;
            }
            const start = meshBase + (i / fields.length) * meshSpan;
            const span = meshSpan / fields.length;
            const reportMeshProgress = emittedProgress || fields[i].values.length >= MESH_PROGRESS_MIN_VOXELS;
            meshes.push(
                await extractMeshesAsync(fields[i], summaries[i], iso, mode === "map" ? second : null, {
                    report: reportMeshProgress ? (r) => emitRatio(start + r * span) : () => {},
                    cancelled: () => isCancelled(id),
                }),
            );
        }
        throwIfCancelled(id);
        result = { id, fields, summaries, iso, mode, a, b, objCache: new Map() };
        // Send voxel values only for slice mode; 3D views need only grid metadata and transferred meshes.
        const grids = fields.map(({ dims, origin, axes, kind, values }, i) => ({
            dims,
            origin,
            axes,
            kind,
            values: isSlice && i === 0 ? values : null,
        }));
        return { id, grids, summaries, comparison, meshes, iso };
    }

    async function run(req) {
        if (req.op === "load") {
            const size = req.blob.size;
            check(size > 0 && size <= MAX_BYTES, "Files must be 1 byte…128 MiB · 文件过大或为空");
            check(
                molecules.size < 16 && [...molecules.values()].reduce((s, m) => s + m.size, size) <= 2 * MAX_BYTES,
                "Workspace limit: 16 files / 256 MiB · 请先移除部分文件",
            );
            const bytes = await req.blob.arrayBuffer();
            const text = new TextDecoder().decode(bytes);
            const m = parseFile(text, req.name);
            const subtle = cryptoImpl?.subtle ?? globalThis.crypto?.subtle;
            if (subtle) {
                const digest = await subtle.digest("SHA-256", bytes);
                m.digest = [...new Uint8Array(digest)].map((n) => n.toString(16).padStart(2, "0")).join("");
            }
            m.size = size;
            molecules.set(req.key, m);
            return describe(m);
        }
        if (req.op === "remove") {
            if (activeRenderId != null) cancelledIds.add(activeRenderId);
            molecules.delete(req.key);
            cache.deleteMolecule(req.key);
            if (result && (result.a?.id === req.key || result.b?.id === req.key)) result = null;
            return true;
        }
        if (req.op === "render") return render(req);
        check(result && result.id === req.renderId, "Wait for the current calculation · 请等待当前计算完成");
        const idx = req.fieldIndex ?? 0;
        check(
            Number.isInteger(idx) && idx >= 0 && idx < result.fields.length,
            "Requested field is not available · 请求的场不可用",
        );
        if (req.op === "cube") {
            const molId = idx === 1 ? result.b?.id : result.a.id;
            const mol = molecules.get(molId);
            check(mol, "Select a molecule · 请先选择分子");
            return new Blob([writeCube(result.fields[idx], mol.atoms, req.label)]);
        }
        if (req.op === "obj") {
            if (result.objCache.has(idx)) return result.objCache.get(idx);
            const surfaces =
                result.mode === "slice"
                    ? []
                    : await extractMeshesAsync(result.fields[idx], result.summaries[idx], result.iso);
            const blob = new Blob([exportObj(surfaces)], { type: "text/plain;charset=utf-8" });
            result.objCache.set(idx, blob);
            return blob;
        }
        if (req.op === "slice_csv") {
            return formatSliceCsv(result.fields[idx], req.plane, req.layer);
        }
        throw new Error("Unsupported operation");
    }

    return async ({ data }) => {
        if (data.op === "cancel") {
            if (data.id != null) cancelledIds.add(data.id);
            else if (activeRenderId != null) cancelledIds.add(activeRenderId);
            return;
        }
        if (data.op === "render") {
            if (activeRenderId != null && activeRenderId !== data.id) cancelledIds.add(activeRenderId);
            activeRenderId = data.id;
        }
        try {
            const value = await run(data);
            const transfer = data.op === "render" ? collectTransferables(value) : [];
            if (transfer.length) postMessage({ id: data.id, value }, transfer);
            else postMessage({ id: data.id, value });
        } catch (e) {
            if (e?.cancelled) postMessage({ id: data.id, cancelled: true });
            else postMessage({ id: data.id, error: String(e.message || e) });
        } finally {
            if (data.op === "render") {
                cancelledIds.delete(data.id);
                if (activeRenderId === data.id) activeRenderId = null;
            }
        }
    };
}

if (typeof self !== "undefined" && typeof self.postMessage === "function") {
    self.onmessage = createWorkerHandler({
        postMessage: (msg, transfer) => (transfer ? self.postMessage(msg, transfer) : self.postMessage(msg)),
        crypto: self.crypto,
    });
}
