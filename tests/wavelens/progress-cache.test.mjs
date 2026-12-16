import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseFile } from "../../app/static/wavelens/formats.mjs";
import { GridCache, evaluate, evaluateAsync } from "../../app/static/wavelens/field.mjs";

const pyridineText = readFileSync(
    new URL("../../app/static/wavelens/samples/pyridine.json", import.meta.url),
    "utf8",
);

test("evaluateAsync matches evaluate numerically and reports progress every 8 x-slices", async () => {
    const mol = parseFile(pyridineText, "pyridine.json");
    const syncRatios = [];
    const asyncRatios = [];
    const syncGrid = evaluate(mol, "rho", 40, (r) => syncRatios.push(r));
    const asyncGrid = await evaluateAsync(mol, "rho", 40, {
        report: (r) => asyncRatios.push(r),
    });
    assert.deepEqual(asyncGrid.dims, syncGrid.dims);
    assert.deepEqual(asyncGrid.origin, syncGrid.origin);
    assert.deepEqual(asyncGrid.axes, syncGrid.axes);
    assert.equal(asyncGrid.kind, syncGrid.kind);
    assert.equal(asyncGrid.values.length, syncGrid.values.length);
    for (let i = 0; i < syncGrid.values.length; i++) {
        assert.equal(asyncGrid.values[i], syncGrid.values[i]);
    }
    assert.ok(syncRatios.length >= 4);
    assert.deepEqual(asyncRatios.slice(0, syncRatios.length), syncRatios);
    assert.equal(asyncRatios.at(-1), 1);
});

test("evaluateAsync cancels cooperatively within one 8-slice batch", async () => {
    const mol = parseFile(pyridineText, "pyridine.json");
    let cancelNow = false;
    const reported = [];
    let yields = 0;
    await assert.rejects(
        () =>
            evaluateAsync(mol, "rho", 64, {
                report: (r) => {
                    reported.push(r);
                    if (reported.length === 2) cancelNow = true;
                },
                cancelled: () => cancelNow,
                yieldTurn: async () => {
                    yields++;
                },
            }),
        (err) => err?.cancelled === true,
    );
    assert.equal(reported.length, 2);
    assert.equal(yields, 2);
});

test("GridCache refreshes LRU recency, enforces entry/byte bounds, and evicts per molecule", () => {
    const grid = (floats) => ({ values: new Float64Array(floats) });
    const cache = new GridCache({ maxEntries: 4, maxBytes: 4 * 100 * 8 });

    cache.set("k1", "m1", grid(100));
    cache.set("k2", "m1", grid(100));
    cache.set("k3", "m1", grid(100));
    cache.set("k4", "m2", grid(100));
    assert.equal(cache.size, 4);

    // Refresh k1 so k2 becomes least-recently-used.
    assert.ok(cache.get("k1"));
    cache.set("k5", "m2", grid(100));
    assert.equal(cache.size, 4);
    assert.equal(cache.has("k2"), false);
    assert.equal(cache.has("k1"), true);

    // Byte cap eviction: inserting a 300-float grid (2400 B) leaves only k5 (800 B) + k6 (2400 B).
    cache.set("k6", "m2", grid(300));
    assert.equal(cache.size, 2);
    assert.equal(cache.has("k5"), true);
    assert.equal(cache.has("k6"), true);
    assert.equal(cache.totalBytes, 400 * 8);

    // Per-molecule cleanup removes only m2 entries.
    cache.set("k7", "m1", grid(50));
    cache.deleteMolecule("m2");
    assert.equal(cache.size, 1);
    assert.equal(cache.has("k7"), true);
    assert.equal(cache.totalBytes, 50 * 8);
});
