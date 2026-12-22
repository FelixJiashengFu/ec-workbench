import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseFile } from "../../app/static/wavelens/formats.mjs";
import { BOHR, frontier } from "../../app/static/wavelens/model.mjs";
import { evaluate, offset, onGrid, onGridAsync, position } from "../../app/static/wavelens/field.mjs";
import { isosurfaces, isosurfacesAsync, exportObj } from "../../app/static/wavelens/surface.mjs";
import { createWorkerHandler, csvCell, formatSliceCsv } from "../../app/static/wavelens/worker.mjs";
import { updateMeshColors } from "../../app/static/wavelens/viewer.mjs";

const pyridineText = readFileSync(
    new URL("../../app/static/wavelens/samples/pyridine.json", import.meta.url),
    "utf8",
);
const waterText = readFileSync(new URL("../../app/static/wavelens/samples/water.json", import.meta.url), "utf8");
const formaldehydeText = readFileSync(
    new URL("../../app/static/wavelens/samples/formaldehyde.json", import.meta.url),
    "utf8",
);

function makeAffineGrid(dims, origin, axes, fn) {
    const [nx, ny, nz] = dims;
    const values = new Float64Array(nx * ny * nz);
    let idx = 0;
    for (let i = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
            for (let k = 0; k < nz; k++) {
                const [x, y, z] = [
                    origin[0] + i * axes[0][0] + j * axes[1][0] + k * axes[2][0],
                    origin[1] + i * axes[0][1] + j * axes[1][1] + k * axes[2][1],
                    origin[2] + i * axes[0][2] + j * axes[1][2] + k * axes[2][2],
                ];
                values[idx++] = fn(x, y, z);
            }
        }
    }
    return { dims, origin, axes, values, kind: "scalar" };
}

test("onGridAsync matches onGrid byte-identically, reports progress, and cancels cooperatively", async () => {
    const source = makeAffineGrid(
        [24, 24, 24],
        [-2, -2, -2],
        [
            [0.25, 0, 0],
            [0, 0.25, 0],
            [0, 0, 0.25],
        ],
        (x, y, z) => Math.sin(x) + 0.5 * y - 0.25 * z * z,
    );
    const target = makeAffineGrid(
        [20, 18, 16],
        [-1, -1, -1],
        [
            [0.15, 0, 0],
            [0, 0.15, 0],
            [0, 0, 0.15],
        ],
        () => 0,
    );

    const syncGrid = onGrid(target, source, true);
    const ratios = [];
    let yields = 0;
    const asyncGrid = await onGridAsync(target, source, true, {
        report: (r) => ratios.push(r),
        yieldTurn: async () => {
            yields++;
        },
    });

    assert.equal(asyncGrid.resampled, syncGrid.resampled);
    assert.equal(asyncGrid.kind, syncGrid.kind);
    assert.deepEqual(asyncGrid.dims, syncGrid.dims);
    assert.deepEqual(Buffer.from(asyncGrid.values.buffer), Buffer.from(syncGrid.values.buffer));
    assert.ok(yields >= 2, `Expected multiple yields, got ${yields}`);
    assert.equal(ratios[0], 0);
    assert.equal(ratios.at(-1), 1);

    // Same-grid fast path returns b immediately and reports 1.
    const fastRatios = [];
    const same = await onGridAsync(source, source, false, { report: (r) => fastRatios.push(r) });
    assert.equal(same, source);
    assert.deepEqual(fastRatios, [1]);

    // Mid-run cancellation aborts within one 8-slice batch.
    let cancelNow = false;
    const cancelRatios = [];
    let cancelYields = 0;
    await assert.rejects(
        () =>
            onGridAsync(target, source, true, {
                report: (r) => {
                    cancelRatios.push(r);
                    if (cancelRatios.length === 2) cancelNow = true;
                },
                cancelled: () => cancelNow,
                yieldTurn: async () => {
                    cancelYields++;
                },
            }),
        (err) => err?.cancelled === true,
    );
    assert.equal(cancelRatios.length, 2);
    assert.equal(cancelYields, 2);
});

test("isosurfacesAsync matches isosurfaces byte-identically and cancels cooperatively mid-run", async () => {
    const mol = parseFile(pyridineText, "pyridine.json");
    const homo = frontier(mol.mos).h.index;
    const grid = evaluate(mol, homo, 40);
    const levels = [0.045, -0.045];

    const syncMeshes = isosurfaces(grid, levels, grid);
    const ratios = [];
    let yields = 0;
    const asyncMeshes = await isosurfacesAsync(grid, levels, grid, {
        report: (r) => ratios.push(r),
        yieldTurn: async () => {
            yields++;
        },
    });

    assert.equal(asyncMeshes.length, syncMeshes.length);
    for (let i = 0; i < syncMeshes.length; i++) {
        assert.equal(asyncMeshes[i].level, syncMeshes[i].level);
        assert.equal(asyncMeshes[i].clipped, syncMeshes[i].clipped);
        assert.equal(asyncMeshes[i].area, syncMeshes[i].area);
        assert.equal(asyncMeshes[i].volume, syncMeshes[i].volume);
        assert.deepEqual(Buffer.from(asyncMeshes[i].vertices.buffer), Buffer.from(syncMeshes[i].vertices.buffer));
        assert.deepEqual(Buffer.from(asyncMeshes[i].normals.buffer), Buffer.from(syncMeshes[i].normals.buffer));
        assert.deepEqual(Buffer.from(asyncMeshes[i].faces.buffer), Buffer.from(syncMeshes[i].faces.buffer));
        assert.deepEqual(Buffer.from(asyncMeshes[i].colors.buffer), Buffer.from(syncMeshes[i].colors.buffer));
    }
    assert.ok(yields >= 3, `Expected cooperative yields during mesh extraction, got ${yields}`);
    assert.equal(ratios[0], 0);
    assert.equal(ratios.at(-1), 1);

    // Mid-run cancellation aborts cleanly with cancelled: true.
    let cancelNow = false;
    const cancelRatios = [];
    let cancelYields = 0;
    await assert.rejects(
        () =>
            isosurfacesAsync(grid, levels, null, {
                report: (r) => {
                    cancelRatios.push(r);
                    if (cancelRatios.length === 2) cancelNow = true;
                },
                cancelled: () => cancelNow,
                yieldTurn: async () => {
                    cancelYields++;
                },
            }),
        (err) => err?.cancelled === true,
    );
    assert.equal(cancelRatios.length, 2);
    assert.equal(cancelYields, 2);
});

test("worker cancels active resampling and mesh extraction via { op: 'cancel' }", async () => {
    let seq = 0;
    const pending = new Map();
    const progressById = new Map();
    let onProgress = null;

    const handler = createWorkerHandler({
        postMessage(msg, transfer = []) {
            if (msg.ratio !== undefined) {
                const list = progressById.get(msg.id) || [];
                list.push(msg.ratio);
                progressById.set(msg.id, list);
                onProgress?.(msg);
                return;
            }
            const delivered = transfer.length ? structuredClone(msg, { transfer: [...transfer] }) : structuredClone(msg);
            const entry = pending.get(msg.id);
            pending.delete(msg.id);
            if (!entry) return;
            if (delivered.error) entry.reject(new Error(delivered.error));
            else if (delivered.cancelled) entry.reject(Object.assign(new Error("cancelled"), { cancelled: true }));
            else entry.resolve(delivered.value);
        },
    });

    const call = (op, payload = {}) => {
        const id = ++seq;
        const p = new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
        handler({ data: { id, op, ...payload } });
        return Object.assign(p, { id });
    };

    const infoA = await call("load", {
        blob: new Blob([waterText], { type: "application/json" }),
        name: "water.json",
        key: "w",
    });
    const infoB = await call("load", {
        blob: new Blob([formaldehydeText], { type: "application/json" }),
        name: "formaldehyde.json",
        key: "f",
    });
    const homoA = String(infoA.mos.findLastIndex((o) => o.occ > 0));
    const homoB = String(infoB.mos.findLastIndex((o) => o.occ > 0));

    // Warm cache for both molecules at resolution 64.
    await call("render", { a: { id: "w", key: homoA }, b: { id: "f", key: homoB }, mode: "split", iso: 0.045, resolution: 64 });

    // 1. Cancel during cached-grid mesh extraction (ratio >= 0.75).
    const meshReq = call("render", {
        a: { id: "w", key: homoA },
        b: { id: "w", key: homoA },
        mode: "single",
        iso: 0.03,
        resolution: 64,
    });
    let cancelledMesh = false;
    onProgress = (msg) => {
        if (msg.id === meshReq.id && !cancelledMesh && msg.ratio >= 0.75) {
            cancelledMesh = true;
            handler({ data: { op: "cancel", id: meshReq.id } });
        }
    };
    await assert.rejects(() => meshReq, (err) => err?.cancelled === true);
    const meshRatios = progressById.get(meshReq.id) || [];
    assert.ok(meshRatios.length >= 1 && meshRatios.at(-1) < 1, `Expected early mesh abort, got ${JSON.stringify(meshRatios)}`);

    // 2. Cancel during diff resampling (water grid resampled from formaldehyde grid, ratio in [0.6, 0.8]).
    const diffReq = call("render", {
        a: { id: "w", key: homoA },
        b: { id: "f", key: homoB },
        mode: "diff",
        iso: 0.02,
        resolution: 40,
        interpolate: true,
        align: false,
        squared: false,
    });
    let cancelledDiff = false;
    onProgress = (msg) => {
        if (msg.id === diffReq.id && !cancelledDiff && msg.ratio >= 0.6) {
            cancelledDiff = true;
            handler({ data: { op: "cancel", id: diffReq.id } });
        }
    };
    await assert.rejects(() => diffReq, (err) => err?.cancelled === true);
    const diffRatios = progressById.get(diffReq.id) || [];
    assert.ok(diffRatios.length >= 1 && diffRatios.at(-1) < 0.8, `Expected early resample abort, got ${JSON.stringify(diffRatios)}`);
});

test("worker slice_csv preserves UTF-8 BOM, formula escaping, exact coordinates, and 500k limit", async () => {
    // Formula-injection escaping parity with ui.mjs:csv().
    assert.equal(csvCell("=SUM(A1:A2)"), `"'=SUM(A1:A2)"`);
    assert.equal(csvCell("+1+1"), `"'+1+1"`);
    assert.equal(csvCell("-evil"), `"'-evil"`);
    assert.equal(csvCell("@cmd"), `"'@cmd"`);
    assert.equal(csvCell(-0.125), `"-0.125"`);
    assert.equal(csvCell('a"b'), `"a""b"`);

    // 500,000-point limit guard.
    const oversized = {
        dims: [1000, 501, 2],
        origin: [0, 0, 0],
        axes: [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        values: new Float64Array(0),
    };
    await assert.rejects(() => formatSliceCsv(oversized, "XY", 0), /500k/);

    // End-to-end worker slice_csv operation matches exact grid coordinates and values.
    let seq = 0;
    const deliveries = new Map();
    const handler = createWorkerHandler({
        postMessage(msg, transfer = []) {
            if (msg.ratio !== undefined) return;
            const delivered = transfer.length ? structuredClone(msg, { transfer: [...transfer] }) : structuredClone(msg);
            deliveries.set(msg.id, delivered);
        },
    });
    async function call(op, payload = {}) {
        const id = ++seq;
        await handler({ data: { id, op, ...payload } });
        const msg = deliveries.get(id);
        if (msg.error) throw new Error(msg.error);
        return { id, value: msg.value };
    }

    const info = (
        await call("load", {
            blob: new Blob([waterText], { type: "application/json" }),
            name: "water.json",
            key: "m1",
        })
    ).value;
    const homo = String(info.mos.findLastIndex((o) => o.occ > 0));
    const rendered = await call("render", {
        a: { id: "m1", key: homo },
        b: { id: "m1", key: homo },
        mode: "slice",
        iso: 0.045,
        resolution: 40,
    });

    const layer = 3;
    const csvBlob = (await call("slice_csv", { renderId: rendered.id, plane: "XZ", layer })).value;
    assert.ok(csvBlob instanceof Blob);
    const bytes = new Uint8Array(await csvBlob.arrayBuffer());
    // UTF-8 BOM: EF BB BF
    assert.deepEqual([...bytes.slice(0, 3)], [0xef, 0xbb, 0xbf]);
    const text = new TextDecoder("utf-8", { ignoreBOM: true }).decode(bytes);
    assert.ok(text.startsWith("\ufeff"));
    assert.ok(text.endsWith("\r\n"));

    const lines = text.slice(1).trimEnd().split("\r\n");
    const grid = rendered.value.grids[0];
    const [nx, , nz] = grid.dims;
    assert.equal(lines[0], '"i","j","layer","x_A","y_A","z_A","value"');
    assert.equal(lines.length, 1 + nx * nz);

    // Check first and last sample rows match position() * BOHR and offset().
    const rFirst = position(grid, 0, layer, 0).map((v) => v * BOHR);
    const vFirst = grid.values[offset(grid, 0, layer, 0)];
    assert.equal(lines[1], [1, 1, layer + 1, ...rFirst, vFirst].map(csvCell).join(","));

    const rLast = position(grid, nx - 1, layer, nz - 1).map((v) => v * BOHR);
    const vLast = grid.values[offset(grid, nx - 1, layer, nz - 1)];
    assert.equal(lines.at(-1), [nx, nz, layer + 1, ...rLast, vLast].map(csvCell).join(","));

    // Repeat OBJ export caches Blob cleanly.
    const single = await call("render", {
        a: { id: "m1", key: homo },
        b: { id: "m1", key: homo },
        mode: "single",
        iso: 0.045,
        resolution: 40,
    });
    const obj1 = await (await call("obj", { renderId: single.id, fieldIndex: 0 })).value.text();
    const obj2 = await (await call("obj", { renderId: single.id, fieldIndex: 0 })).value.text();
    assert.equal(obj1, exportObj(single.value.meshes[0]));
    assert.equal(obj2, obj1);
});

test("updateMeshColors reuses per-mesh Color instances without calling CC.color per vertex", () => {
    class MockColor {
        constructor(r = 0, g = 0, b = 0) {
            this.r = r;
            this.g = g;
            this.b = b;
        }
        clone() {
            return new MockColor(this.r, this.g, this.b);
        }
    }
    let ccColorCalls = 0;
    const mockLib = {
        Color: MockColor,
        CC: {
            color() {
                ccColorCalls++;
                return new MockColor();
            },
        },
    };
    const mesh = { level: 0.001, colors: new Float64Array([-0.1, 0, 0.05, 0.2]) };

    const first = updateMeshColors(mesh, 0.1, null, mockLib);
    assert.equal(ccColorCalls, 0);
    assert.equal(first.length, 4);
    assert.ok(first.every((c) => c instanceof MockColor));
    // Negative saturation (-0.1 / 0.1 = 1) -> [43, 94, 214] / 255
    assert.equal(first[0].r, 43 / 255);
    assert.equal(first[0].g, 94 / 255);
    assert.equal(first[0].b, 214 / 255);
    // Zero -> white
    assert.equal(first[1].r, 1);
    assert.equal(first[1].g, 1);
    assert.equal(first[1].b, 1);
    // Positive saturation (0.2 / 0.1 clamped to 1) -> [221, 55, 32] / 255
    assert.equal(first[3].r, 221 / 255);
    assert.equal(first[3].g, 55 / 255);
    assert.equal(first[3].b, 32 / 255);

    // Recoloring with a new limit mutates the exact same array and Color instances in-place.
    const refs = [...first];
    const second = updateMeshColors(mesh, 0.4, first, mockLib);
    assert.equal(second, first);
    assert.equal(ccColorCalls, 0);
    for (let i = 0; i < refs.length; i++) {
        assert.equal(second[i], refs[i], `Color object at index ${i} must be reused in-place`);
    }
    // At limit=0.4, x=-0.1 has q=0.25 -> round(255 + 0.25*(43-255)) = 202
    assert.equal(second[0].r, 202 / 255);
});
