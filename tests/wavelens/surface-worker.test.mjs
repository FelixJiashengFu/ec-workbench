import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseFile } from "../../app/static/wavelens/formats.mjs";
import { frontier } from "../../app/static/wavelens/model.mjs";
import { evaluate } from "../../app/static/wavelens/field.mjs";
import { isosurface, isosurfaces, exportObj } from "../../app/static/wavelens/surface.mjs";

const pyridineText = readFileSync(
    new URL("../../app/static/wavelens/samples/pyridine.json", import.meta.url),
    "utf8",
);

function assertMeshClose(actual, expected, tol = 1e-6) {
    assert.equal(actual.level, expected.level);
    assert.equal(actual.clipped, expected.clipped);
    assert.equal(actual.vertices.length, expected.vertices.length);
    assert.equal(actual.normals.length, expected.normals.length);
    assert.equal(actual.faces.length, expected.faces.length);
    assert.equal(actual.colors.length, expected.colors.length);
    for (let i = 0; i < actual.vertices.length; i++) {
        assert.ok(Math.abs(actual.vertices[i] - expected.vertices[i]) <= tol, `vertex[${i}] mismatch`);
    }
    for (let i = 0; i < actual.normals.length; i++) {
        assert.ok(Math.abs(actual.normals[i] - expected.normals[i]) <= tol, `normal[${i}] mismatch`);
    }
    for (let i = 0; i < actual.faces.length; i++) {
        assert.equal(actual.faces[i], expected.faces[i], `face[${i}] mismatch`);
    }
    for (let i = 0; i < actual.colors.length; i++) {
        assert.ok(Math.abs(actual.colors[i] - expected.colors[i]) <= tol, `color[${i}] mismatch`);
    }
    assert.ok(Math.abs(actual.area - expected.area) <= tol, `area ${actual.area} vs ${expected.area}`);
    if (expected.volume === null) {
        assert.equal(actual.volume, null);
    } else {
        assert.ok(Math.abs(actual.volume - expected.volume) <= tol, `volume ${actual.volume} vs ${expected.volume}`);
    }
}

test("isosurfaces dual-level extraction matches separate isosurface calls with and without mapping", () => {
    const mol = parseFile(pyridineText, "pyridine.json");
    const homo = frontier(mol.mos).h.index;
    const grid = evaluate(mol, homo, 40);
    const iso = 0.045;

    const singlePos = isosurface(grid, iso);
    const singleNeg = isosurface(grid, -iso);
    const [dualPos, dualNeg] = isosurfaces(grid, [iso, -iso]);

    assert.ok(dualPos.faces.length > 0 && dualNeg.faces.length > 0);
    assertMeshClose(dualPos, singlePos);
    assertMeshClose(dualNeg, singleNeg);

    // Returned typed arrays are tightly sized with independent buffers for transferable delivery.
    const buffers = new Set();
    for (const mesh of [dualPos, dualNeg]) {
        for (const arr of [mesh.vertices, mesh.normals, mesh.faces, mesh.colors]) {
            assert.equal(arr.byteOffset, 0);
            assert.equal(arr.byteLength, arr.buffer.byteLength);
            assert.equal(buffers.has(arr.buffer), false);
            buffers.add(arr.buffer);
        }
    }

    // With mapping field (self-mapped to verify color sampling path).
    const mappedSinglePos = isosurface(grid, iso, grid);
    const mappedSingleNeg = isosurface(grid, -iso, grid);
    const [mappedDualPos, mappedDualNeg] = isosurfaces(grid, [iso, -iso], grid);
    assert.equal(mappedDualPos.colors.length, mappedDualPos.vertices.length / 3);
    assert.equal(mappedDualNeg.colors.length, mappedDualNeg.vertices.length / 3);
    assertMeshClose(mappedDualPos, mappedSinglePos);
    assertMeshClose(mappedDualNeg, mappedSingleNeg);
});

test("isosurfaces preserves edge-case contracts and error messages", () => {
    const grid = {
        dims: [4, 4, 4],
        origin: [0, 0, 0],
        axes: [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        values: new Float64Array(64).fill(0),
    };
    assert.deepEqual(isosurfaces(grid, []), []);
    assert.throws(() => isosurfaces(grid, [0]), /positive isovalue/);
    assert.throws(() => isosurfaces(grid, [0.1, Number.NaN]), /positive isovalue/);

    grid.values[(1 * 4 + 1) * 4 + 1] = 1;
    const tinyMap = {
        dims: [2, 2, 2],
        origin: [10, 10, 10],
        axes: [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        values: new Float64Array(8),
    };
    assert.throws(() => isosurfaces(grid, [0.5], tinyMap), /Map does not cover the surface/);
});

test("worker transfers mesh buffers without detaching cached grids and regenerates OBJ on demand", async () => {
    const prevSelf = globalThis.self;
    const pending = new Map();
    const lastTransfers = new Map();
    const progressCalls = [];

    const mockSelf = {
        crypto: globalThis.crypto,
        postMessage(msg, transfer = []) {
            if (msg.ratio != null) {
                progressCalls.push(msg.ratio);
                return;
            }
            const transferList = Array.isArray(transfer) ? transfer : [];
            lastTransfers.set(msg.id, {
                transferList,
                gridBuffer: msg.value?.grids?.[0]?.values?.buffer ?? null,
            });
            // Real structuredClone with transfer list detaches transferred buffers in the sender.
            const delivered = transferList.length
                ? structuredClone(msg, { transfer: transferList })
                : structuredClone(msg);
            const ticket = pending.get(msg.id);
            pending.delete(msg.id);
            if (!ticket) return;
            if (delivered.error) ticket.reject(new Error(delivered.error));
            else if (delivered.cancelled) ticket.reject(Object.assign(new Error("cancelled"), { cancelled: true }));
            else ticket.resolve(delivered.value);
        },
    };
    globalThis.self = mockSelf;

    const send = (payload) =>
        new Promise((resolve, reject) => {
            pending.set(payload.id, { resolve, reject });
            mockSelf.onmessage({ data: payload });
        });

    try {
        await import("../../app/static/wavelens/worker.mjs");
        const mol = parseFile(pyridineText, "pyridine.json");
        const homo = frontier(mol.mos).h.index;

        await send({
            id: 1,
            op: "load",
            key: "m1",
            name: "pyridine.json",
            blob: new Blob([pyridineText]),
        });

        const render1 = await send({
            id: 2,
            op: "render",
            a: { id: "m1", key: String(homo) },
            b: { id: "m1", key: String(homo) },
            mode: "single",
            iso: 0.045,
            resolution: 40,
            interpolate: false,
            align: false,
            squared: false,
        });

        assert.equal(render1.meshes.length, 1);
        assert.equal(render1.meshes[0].length, 2);
        const tInfo = lastTransfers.get(2);
        // Each unmapped mesh carries vertices, normals and faces. Empty colors stay put.
        assert.equal(tInfo.transferList.length, 6);
        assert.ok(render1.meshes[0].every((mesh) => mesh.colors.length === 0));
        // 3D renders never clone the cached voxels. Only slice views need them.
        assert.equal(tInfo.gridBuffer, null);
        // Transferred mesh buffers were detached in the worker by structuredClone.
        for (const buf of tInfo.transferList) {
            assert.equal(buf.byteLength, 0);
        }

        // OBJ export regenerates meshes on demand from cached field + iso even after buffer transfer.
        const objBlob = await send({ id: 3, op: "obj", renderId: 2 });
        const objText = await objBlob.text();
        assert.equal(objText, exportObj(render1.meshes[0]));

        // Subsequent render at a new isovalue reuses the intact cached grid (no new progress events).
        const prevProgressCount = progressCalls.length;
        const render2 = await send({
            id: 4,
            op: "render",
            a: { id: "m1", key: String(homo) },
            b: { id: "m1", key: String(homo) },
            mode: "single",
            iso: 0.06,
            resolution: 40,
            interpolate: false,
            align: false,
            squared: false,
        });
        assert.equal(progressCalls.length, prevProgressCount);
        assert.equal(render2.meshes[0].length, 2);
        assert.equal(render2.meshes[0][0].level, 0.06);
        assert.equal(render2.meshes[0][1].level, -0.06);

        // Slice mode OBJ export produces header-only OBJ without failing.
        await send({
            id: 5,
            op: "render",
            a: { id: "m1", key: String(homo) },
            b: { id: "m1", key: String(homo) },
            mode: "slice",
            iso: 0.045,
            resolution: 40,
            interpolate: false,
            align: false,
            squared: false,
        });
        const sliceInfo = lastTransfers.get(5);
        assert.ok(sliceInfo.gridBuffer instanceof ArrayBuffer);
        assert.equal(sliceInfo.transferList.includes(sliceInfo.gridBuffer), false);
        assert.ok(sliceInfo.gridBuffer.byteLength > 0);
        const sliceObj = await send({ id: 6, op: "obj", renderId: 5 });
        assert.equal(await sliceObj.text(), "# ZAO WaveLens · Angstrom\n");
    } finally {
        if (prevSelf === undefined) delete globalThis.self;
        else globalThis.self = prevSelf;
    }
});
