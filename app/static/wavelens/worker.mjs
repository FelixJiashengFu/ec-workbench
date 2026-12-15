import { MAX_BYTES, check, describe } from "./model.mjs";
import { parseFile } from "./formats.mjs";
import { evaluate, onGrid, pair, stats, subtract } from "./field.mjs";
import { isosurface, exportObj } from "./surface.mjs";
import { writeCube } from "./cube.mjs";

const molecules = new Map();
const cache = new Map();
let result;
function field(ref, resolution, id) {
    const key = JSON.stringify([ref, resolution]);
    if (!cache.has(key)) {
        if (cache.size >= 3) cache.delete(cache.keys().next().value);
        const m = molecules.get(ref.id);
        check(m, "Select a molecule · 请先选择分子");
        const g = evaluate(m, ref.key, resolution, (ratio) => self.postMessage({ id, ratio }));
        cache.set(key, g);
    }
    return cache.get(key);
}

function render(req) {
    const { a, b, mode, resolution, interpolate, align, squared, id } = req;
    const first = field(a, resolution, id);
    const second = mode !== "single" && mode !== "slice" ? field(b, resolution, id) : null;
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
    const meshes = fields.map((g, i) => {
        if (mode === "slice") return [];
        const s = summaries[i],
            levels = [];
        if (s.max >= iso) levels.push(iso);
        if (s.min <= -iso) levels.push(-iso);
        return levels
            .map((level) => isosurface(g, level, mode === "map" ? second : null))
            .filter((m) => m.faces.length);
    });
    result = { id, fields, meshes, a, b };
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
        molecules.delete(req.key);
        cache.clear();
        result = null;
        return true;
    }
    if (req.op === "render") return render(req);
    check(result && result.id === req.renderId, "Wait for the current calculation · 请等待当前计算完成");
    if (req.op === "cube") return new Blob([writeCube(result.fields[0], molecules.get(result.a.id).atoms, req.label)]);
    if (req.op === "obj") return new Blob([exportObj(result.meshes[0])]);
    throw new Error("Unsupported operation");
}

self.onmessage = async ({ data }) => {
    try {
        const value = await run(data);
        self.postMessage({ id: data.id, value });
    } catch (e) {
        self.postMessage({ id: data.id, error: String(e.message || e) });
    }
};
