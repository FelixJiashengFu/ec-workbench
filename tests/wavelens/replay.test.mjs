import test from "node:test";
import assert from "node:assert/strict";

import { formatReplayXyz } from "../../app/static/wavelens/calculate.mjs";
import { readXYZ } from "../../app/static/wavelens/formats.mjs";
import { BOHR, symbols } from "../../app/static/wavelens/model.mjs";

test("formatReplayXyz preserves exact angstrom coordinates across readXYZ round-trip", () => {
    const atoms = [
        ["O", 0, 0, 0],
        ["H", -0.75695, 0.58588, 0],
        ["H", 0.75695, 0.58588, 0],
    ];
    const xyzText = formatReplayXyz(atoms, "Water\nReplay");
    const lines = xyzText.trim().split("\n");
    assert.equal(lines[0], "3");
    assert.equal(lines[1], "Water Replay");

    const parsed = readXYZ(xyzText, "Water Replay");
    assert.equal(parsed.atoms.length, 3);
    for (let i = 0; i < atoms.length; i++) {
        assert.equal(symbols[parsed.atoms[i].z], atoms[i][0]);
        for (let axis = 0; axis < 3; axis++) {
            const angstrom = parsed.atoms[i].r[axis] * BOHR;
            assert.ok(
                Math.abs(angstrom - atoms[i][axis + 1]) < 1e-12,
                `atom ${i} axis ${axis}: expected ${atoms[i][axis + 1]}, got ${angstrom}`,
            );
        }
    }
});

test("formatReplayXyz returns empty string for empty input and rejects malformed atoms", () => {
    assert.equal(formatReplayXyz([], "Empty"), "");
    assert.equal(formatReplayXyz(null, "Missing"), "");
    assert.throws(() => formatReplayXyz([["O", 0, Number.NaN, 0]], "Bad"), /Invalid replay atom coordinates/);
    assert.throws(() => formatReplayXyz([["", 0, 0, 0]], "Bad"), /Invalid replay atom coordinates/);
    assert.throws(() => formatReplayXyz([["O", 0, 0]], "Short"), /Invalid replay atom entry/);
});
