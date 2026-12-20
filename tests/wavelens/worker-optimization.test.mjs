import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseFile } from "../../app/static/wavelens/formats.mjs";
import { evaluate, pair, stats } from "../../app/static/wavelens/field.mjs";
import { isosurface, exportObj } from "../../app/static/wavelens/surface.mjs";
import { writeCube } from "../../app/static/wavelens/cube.mjs";
import { collectTransferables, createWorkerHandler } from "../../app/static/wavelens/worker.mjs";

const waterText = readFileSync(new URL("../../app/static/wavelens/samples/water.json", import.meta.url), "utf8");

function makeHarness() {
    let statsCalls = 0;
    let pairCalls = 0;
    let seq = 0;
    const deliveries = new Map();

    const handler = createWorkerHandler({
        statsFn(g) {
            statsCalls++;
            return stats(g);
        },
        pairFn(a, b) {
            pairCalls++;
            return pair(a, b);
        },
        postMessage(msg, transfer) {
            if (msg.ratio !== undefined) return;
            const list = transfer ? [...transfer] : [];
            const cloned = list.length ? structuredClone(msg, { transfer: list }) : structuredClone(msg);
            deliveries.set(msg.id, { msg: cloned, transfer: list, rawTransferCount: list.length });
        },
    });

    async function call(op, payload = {}) {
        const id = ++seq;
        await handler({ data: { id, op, ...payload } });
        const entry = deliveries.get(id);
        assert.ok(entry, `Expected worker response for op=${op} id=${id}`);
        if (entry.msg.error) throw new Error(entry.msg.error);
        return { value: entry.msg.value, transfer: entry.transfer, id };
    }

    return {
        call,
        get statsCalls() {
            return statsCalls;
        },
        get pairCalls() {
            return pairCalls;
        },
    };
}

test("collectTransferables deduplicates shared buffers and omits zero-length buffers", () => {
    const shared = new ArrayBuffer(16);
    const unique = new ArrayBuffer(12);
    const empty = new ArrayBuffer(0);
    const list = collectTransferables({
        meshes: [
            [
                {
                    vertices: new Float32Array(shared, 0, 2),
                    normals: new Float32Array(shared, 8, 2),
                    faces: new Uint32Array(unique),
                    colors: new Float64Array(empty),
                },
            ],
        ],
    });
    assert.equal(list.length, 2);
    assert.ok(list.includes(shared));
    assert.ok(list.includes(unique));
    assert.ok(!list.includes(empty));
});

test("worker caches stats and ordered pairs, omits 3D values, transfers mesh buffers, and preserves CUBE/OBJ exports", async () => {
    const harness = makeHarness();
    const waterBlob = new Blob([waterText], { type: "application/json" });
    const info = (await harness.call("load", { blob: waterBlob, name: "water.json", key: "m1" })).value;
    const homoIdx = info.mos.findLastIndex((o) => o.occ > 0);
    const lumoIdx = homoIdx + 1;
    const refA = { id: "m1", key: String(homoIdx) };
    const refB = { id: "m1", key: String(lumoIdx) };
    const refRho = { id: "m1", key: "rho" };
    const refEsp = { id: "m1", key: "esp" };

    // 1. Single mode: first render computes stats once, omits values, transfers all mesh buffers.
    const single1 = await harness.call("render", {
        a: refA,
        b: refB,
        mode: "single",
        iso: 0.045,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, 1);
    assert.equal(harness.pairCalls, 0);
    assert.equal(single1.value.grids[0].values, null);
    assert.ok(single1.value.meshes[0].length > 0);
    assert.equal(
        single1.transfer.length,
        single1.value.meshes[0].length * 3,
        "Each non-map surface should transfer vertices, normals, and faces (empty colors excluded)",
    );
    for (const buf of single1.transfer) {
        assert.equal(buf.byteLength, 0, "Transferred ArrayBuffer must be detached on sender side");
    }

    // 2. Cached single render with a new isovalue must not recompute stats.
    const single2 = await harness.call("render", {
        a: refA,
        b: refB,
        mode: "single",
        iso: 0.06,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, 1, "Cached single render must reuse memoized stats");
    assert.equal(single2.value.grids[0].values, null);
    assert.deepEqual(single2.value.summaries, single1.value.summaries);
    assert.ok(single2.transfer.length > 0);

    // 3. Split mode: computes stats for second grid and pair(A, B) once; repeat render hits both caches.
    const split1 = await harness.call("render", {
        a: refA,
        b: refB,
        mode: "split",
        iso: 0.045,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, 2);
    assert.equal(harness.pairCalls, 1);
    assert.equal(split1.value.grids[0].values, null);
    assert.equal(split1.value.grids[1].values, null);
    assert.ok(split1.transfer.length > 0);

    const split2 = await harness.call("render", {
        a: refA,
        b: refB,
        mode: "split",
        iso: 0.055,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, 2, "Cached split render must reuse memoized stats");
    assert.equal(harness.pairCalls, 1, "Cached split render must reuse memoized pair(A, B)");
    assert.deepEqual(split2.value.comparison, split1.value.comparison);

    // Swapping (B, A) computes a distinct ordered pair preserving aa/bb ordering.
    const splitSwapped = await harness.call("render", {
        a: refB,
        b: refA,
        mode: "split",
        iso: 0.045,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, 2);
    assert.equal(harness.pairCalls, 2);
    assert.equal(splitSwapped.value.comparison.aa, split1.value.comparison.bb);
    assert.equal(splitSwapped.value.comparison.bb, split1.value.comparison.aa);

    // 4. Diff mode: omits values and transfers meshes.
    const diff1 = await harness.call("render", {
        a: refA,
        b: refB,
        mode: "diff",
        iso: 0.01,
        resolution: 40,
        interpolate: false,
        align: false,
        squared: true,
    });
    assert.equal(diff1.value.grids[0].values, null);
    assert.ok(diff1.transfer.length > 0);

    // 5. Map mode (rho + precomputed esp): omits values, transfers vertices/normals/faces/colors, caches stats.
    const statsBeforeMap = harness.statsCalls;
    const map1 = await harness.call("render", {
        a: refRho,
        b: refEsp,
        mode: "map",
        iso: 0.002,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, statsBeforeMap + 1);
    assert.equal(map1.value.grids[0].values, null);
    assert.ok(map1.value.meshes[0].length > 0);
    assert.equal(
        map1.transfer.length,
        map1.value.meshes[0].length * 4,
        "Map surfaces must transfer vertices, normals, faces, and non-empty colors",
    );

    const map2 = await harness.call("render", {
        a: refRho,
        b: refEsp,
        mode: "map",
        iso: 0.005,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, statsBeforeMap + 1, "Cached map render must reuse memoized stats");
    assert.equal(map2.value.grids[0].values, null);

    // 6. Slice mode: returns full intact Float64Array values and does not transfer it.
    const slice1 = await harness.call("render", {
        a: refA,
        b: refB,
        mode: "slice",
        iso: 0.045,
        resolution: 40,
    });
    assert.equal(harness.statsCalls, statsBeforeMap + 1, "Cached slice render must reuse memoized stats");
    assert.ok(slice1.value.grids[0].values instanceof Float64Array);
    assert.ok(slice1.value.grids[0].values.length > 0);
    assert.equal(slice1.transfer.length, 0);

    // 7. Repeated cached render followed by CUBE (worker) and OBJ (main-thread) export produces byte-identical output.
    const finalRender = await harness.call("render", {
        a: refA,
        b: refB,
        mode: "single",
        iso: 0.045,
        resolution: 40,
    });
    const cubeBlob = (await harness.call("cube", { renderId: finalRender.id, label: "water HOMO" })).value;
    const cubeText = await cubeBlob.text();
    const objText = exportObj(finalRender.value.meshes[0]);

    const mol = parseFile(waterText, "water.json");
    const baselineGrid = evaluate(mol, String(homoIdx), 40);
    const baselineCube = writeCube(baselineGrid, mol.atoms, "water HOMO");
    const baselineMeshes = [0.045, -0.045]
        .map((level) => isosurface(baselineGrid, level))
        .filter((m) => m.faces.length);
    const baselineObj = exportObj(baselineMeshes);

    assert.equal(cubeText, baselineCube);
    assert.equal(objText, baselineObj);

    // The worker can regenerate an identical OBJ for clients without a retained mesh.
    const fallback = await harness.call("obj", { renderId: finalRender.id });
    assert.equal(await fallback.value.text(), objText);
});

test("worker cube and obj operations accept fieldIndex 0 and 1 in split mode with distinct molecules", async () => {
    const formaldehydeText = readFileSync(
        new URL("../../app/static/wavelens/samples/formaldehyde.json", import.meta.url),
        "utf8",
    );
    const harness = makeHarness();
    const infoA = (
        await harness.call("load", {
            blob: new Blob([waterText], { type: "application/json" }),
            name: "water.json",
            key: "m1",
        })
    ).value;
    const infoB = (
        await harness.call("load", {
            blob: new Blob([formaldehydeText], { type: "application/json" }),
            name: "formaldehyde.json",
            key: "m2",
        })
    ).value;
    const homoA = infoA.mos.findLastIndex((o) => o.occ > 0);
    const lumoB = infoB.mos.findLastIndex((o) => o.occ > 0) + 1;

    const split = await harness.call("render", {
        a: { id: "m1", key: String(homoA) },
        b: { id: "m2", key: String(lumoB) },
        mode: "split",
        iso: 0.045,
        resolution: 40,
    });
    assert.equal(split.value.grids.length, 2);
    assert.equal(split.value.meshes.length, 2);

    const cubeA = await (
        await harness.call("cube", { renderId: split.id, label: "water HOMO", fieldIndex: 0 })
    ).value.text();
    const cubeB = await (
        await harness.call("cube", { renderId: split.id, label: "formaldehyde LUMO", fieldIndex: 1 })
    ).value.text();
    const objA = await (await harness.call("obj", { renderId: split.id, fieldIndex: 0 })).value.text();
    const objB = await (await harness.call("obj", { renderId: split.id, fieldIndex: 1 })).value.text();

    const molA = parseFile(waterText, "water.json");
    const molB = parseFile(formaldehydeText, "formaldehyde.json");
    const gridA = evaluate(molA, String(homoA), 40);
    const gridB = evaluate(molB, String(lumoB), 40);

    assert.equal(cubeA, writeCube(gridA, molA.atoms, "water HOMO"));
    assert.equal(cubeB, writeCube(gridB, molB.atoms, "formaldehyde LUMO"));
    assert.notEqual(cubeA, cubeB);
    assert.equal(objA, exportObj(split.value.meshes[0]));
    assert.equal(objB, exportObj(split.value.meshes[1]));
    assert.notEqual(objA, objB);

    await assert.rejects(
        () => harness.call("cube", { renderId: split.id, label: "invalid", fieldIndex: 2 }),
        /not available/,
    );
});
