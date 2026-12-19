import { MAX_BYTES, check, describe } from "./model.mjs";
import { parseFile } from "./formats.mjs";
import { GridCache, evaluateAsync, onGrid, pair, stats, subtract } from "./field.mjs";
import { isosurfaces, exportObj } from "./surface.mjs";
import { writeCube } from "./cube.mjs";

const molecules = new Map();
const cache = new GridCache({ maxEntries: 12, maxBytes: 128 * 1024 * 1024 });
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

async function field(ref, resolution, id, mapRatio = (r) => r) {
    throwIfCancelled(id);
    const key = cacheKey(ref, resolution);
    const cached = cache.get(key);
    if (cached) return cached;
    const m = molecules.get(ref.id);
    check(m, "Select a molecule · 请先选择分子");
    const g = await evaluateAsync(m, ref.key, resolution, {
        report: (ratio) => {
            if (!isCancelled(id)) self.postMessage({ id, ratio: mapRatio(ratio) });
        },
        cancelled: () => isCancelled(id),
    });
    throwIfCancelled(id);
    cache.set(key, ref.id, g);
    return g;
}

function extractMeshes(g, summary, iso, mapping = null) {
    const levels = [];
    if (summary.max >= iso) levels.push(iso);
    if (summary.min <= -iso) levels.push(-iso);
    if (!levels.length) return [];
    return isosurfaces(g, levels, mapping).filter((m) => m.faces.length);
}

function collectMeshTransfers(value) {
    if (!value?.meshes) return [];
    const buffers = new Set();
    for (const group of value.meshes) {
        for (const mesh of group) {
            if (mesh.vertices?.buffer) buffers.add(mesh.vertices.buffer);
            if (mesh.normals?.buffer) buffers.add(mesh.normals.buffer);
            if (mesh.faces?.buffer) buffers.add(mesh.faces.buffer);
            if (mesh.colors?.buffer) buffers.add(mesh.colors.buffer);
        }
    }
    return [...buffers];
}

async function render(req) {
    const { a, b, mode, resolution, interpolate, align, squared, id } = req;
    const needSecond = mode !== "single" && mode !== "slice";
    const keyA = cacheKey(a, resolution);
    const keyB = needSecond ? cacheKey(b, resolution) : null;
    const bothUncached = needSecond && keyA !== keyB && !cache.has(keyA) && !cache.has(keyB);
    const first = await field(a, resolution, id, (r) => (bothUncached ? r * 0.5 : r));
    const second = needSecond ? await field(b, resolution, id, (r) => (bothUncached ? 0.5 + r * 0.5 : r)) : null;
    throwIfCancelled(id);
    let fields = [first],
        comparison = null;
    if (mode === "split") fields.push(second);
    if (mode === "diff") {
        const aligned = onGrid(first, second, interpolate);
        const delta = subtract(first, aligned, squared, align);
        comparison = { ...delta.overlap, sign: delta.sign, resampled: !!aligned.resampled };
        fields = [delta];
    }
    if (mode === "split" && a.id === b.id) comparison = pair(first, second);
    const summaries = fields.map(stats);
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
    const meshes = fields.map((g, i) =>
        mode === "slice" ? [] : extractMeshes(g, summaries[i], iso, mode === "map" ? second : null),
    );
    throwIfCancelled(id);
    result = { id, fields, summaries, iso, mode, a, b };
    // Send one physical grid for slice picking; the second view needs only its mesh.
    const grids = fields.map(({ dims, origin, axes, kind, values }, i) => ({
        dims,
        origin,
        axes,
        kind,
        values: i ? null : values,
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
        if (self.crypto?.subtle) {
            const digest = await crypto.subtle.digest("SHA-256", bytes);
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
    if (req.op === "cube") return new Blob([writeCube(result.fields[0], molecules.get(result.a.id).atoms, req.label)]);
    if (req.op === "obj") {
        const surfaces =
            result.mode === "slice" ? [] : extractMeshes(result.fields[0], result.summaries[0], result.iso);
        return new Blob([exportObj(surfaces)]);
    }
    throw new Error("Unsupported operation");
}

self.onmessage = async ({ data }) => {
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
        const transfer = data.op === "render" ? collectMeshTransfers(value) : [];
        if (transfer.length) self.postMessage({ id: data.id, value }, transfer);
        else self.postMessage({ id: data.id, value });
    } catch (e) {
        if (e?.cancelled) self.postMessage({ id: data.id, cancelled: true });
        else self.postMessage({ id: data.id, error: String(e.message || e) });
    } finally {
        if (data.op === "render") {
            cancelledIds.delete(data.id);
            if (activeRenderId === data.id) activeRenderId = null;
        }
    }
};
