import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseFile, readXYZ } from "../../app/static/wavelens/formats.mjs";
import { readCube, writeCube } from "../../app/static/wavelens/cube.mjs";
import { BOHR, EV, frontier, norm, formula } from "../../app/static/wavelens/model.mjs";
import { evaluator } from "../../app/static/wavelens/gto.mjs";
import { measurement } from "../../app/static/wavelens/viewer.mjs";
import { offset, stats, sampler, position, pair, subtract, onGrid } from "../../app/static/wavelens/field.mjs";
import { isosurface, exportObj } from "../../app/static/wavelens/surface.mjs";
import { rhf } from "../../app/static/wavelens/rhf.mjs";
import { boys } from "../../app/static/wavelens/sto3g.mjs";
import { deck } from "../../app/static/wavelens/calculate.mjs";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const near = (x, ref, tol = 1e-11) => assert.ok(Math.abs(x - ref) < tol, [x, ref, tol].join(" vs "));
const cube = [
    "Energy",
    "OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z",
    "-1 0 0 0",
    "2 1 0 0",
    "2 .3 2 0",
    "2 0 .2 3",
    "6 6.0 0 0 0",
    "2 11",
    "42",
    "1.0D+00 -1  2 -2  3 -3  4 -4",
    "5 -5  6 -6  7 -7  8 -8",
].join("\n");

test("multi-MO Cube with wrapped IDs and Fortran D notation, no channel mixing", () => {
    const m = readCube(cube, "two.cube");
    assert.deepEqual(
        m.grid.channels.map((c) => c.name),
        ["MO 11", "MO 42"],
    );
    const g = { ...m.grid, values: m.grid.channels[1].values };
    assert.deepEqual(Array.from(g.values), [-1, -2, -3, -4, -5, -6, -7, -8]);
    near(stats(g).integral, -27);
    const round = readCube(writeCube(g, m.atoms, "round"), "round.cub");
    assert.deepEqual(round.grid.channels[0].values, g.values);
    assert.deepEqual(round.grid.axes, g.axes);
    assert.equal(formula(m.atoms), "C");
});

test("NVAL data, negative axis convention, mixed and invalid units", () => {
    const text = cube
        .replace("-1 0 0 0", "1 1 0 0 2")
        .replace("2 11\n42\n", "")
        .replace("\n2 1 ", "\n-2 1 ")
        .replace("\n2 .3", "\n-2 .3")
        .replace("\n2 0 .2", "\n-2 0 .2");
    const { grid } = readCube(text, "a.cub");
    near(grid.origin[0], 1 / BOHR);
    assert.equal(grid.channels[1].values[6], -7);
    assert.throws(() => readCube(text.replace("\n-2 .3", "\n2 .3"), "invalid"), /same sign/);
});
test("reject truncated, non-finite, overlong, degenerate and excessive Cube data", () => {
    for (const bad of [
        cube.slice(0, -3),
        cube + " 2",
        cube.replace("-7", "NaN"),
        cube.replace(".2 3", "0 0"),
        cube.replace("2 1 0 0", "99999 1 0 0"),
        cube.replace("2 11\n42", "2 11\n11"),
        cube.replace("1.0D+00", "1e900"),
        cube.replace("INNER LOOP: Z", "INNER LOOP: X"),
    ]) {
        assert.throws(() => readCube(bad, "bad.cub"));
    }
});
test("trilinear interpolation on a sheared grid is exact for an affine field", () => {
    const { grid } = readCube(cube, "two.cub");
    grid.values = grid.channels[0].values;
    const value = sampler(grid);
    near(value(position(grid, 0.1, 0.7, 0.3)), 1 + 4 * 0.1 + 2 * 0.7 + 0.3);
    near(value(position(grid, 1, 1, 1)), 8);
    assert.equal(value(position(grid, -0.1, 0, 0)), null);
    const smaller = { ...grid, axes: grid.axes.map((v) => v.map((x) => x * 0.5)) };
    assert.throws(() => onGrid(smaller, grid, false), /mismatch/);
    near(onGrid(smaller, grid, true).values[7], 4.5);
    assert.throws(() => onGrid(grid, smaller, true), /extrapolation/);
});
test("orbital phase, charge conservation and centroid distance", () => {
    const { grid } = readCube(cube, "two.cub");
    const [a, b] = grid.channels.map((c) => ({ ...grid, values: c.values }));
    near(pair(a, b).cosine, -1);
    near(pair(a, b).absolute, 1);
    assert.ok(subtract(a, b, false, true).values.every((x) => x === 0));
    assert.ok(subtract(a, b, true).values.every((x) => x === 0));
    const s = stats({ ...a, values: Float64Array.from([-1, -1, -1, -1, 1, 1, 1, 1]) });
    near(s.integral, 0);
    near(s.separation, BOHR);
    near(s.positive, 3);
    near(s.negative, -3);
});
test("isosurface geometry converges for both phases, clipped boxes suppress volume", () => {
    const n = 41,
        d = 4 / (n - 1),
        radius = BOHR;
    const grid = {
        dims: [n, n, n],
        origin: [-2, -2, -2],
        axes: [
            [d, 0, 0],
            [0, d, 0],
            [0, 0, d],
        ],
        values: new Float64Array(n ** 3),
    };
    for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++)
            for (let k = 0; k < n; k++) {
                const x = position(grid, i, j, k);
                grid.values[offset(grid, i, j, k)] = Math.exp(-(norm(x) ** 2));
            }
    const level = Math.exp(-1);
    for (const sign of [1, -1]) {
        const mesh = isosurface({ ...grid, values: grid.values.map((v) => v * sign) }, sign * level, grid);
        assert.equal(mesh.clipped, false);
        near(mesh.area / (4 * Math.PI * radius ** 2), 1, 0.002);
        near(mesh.volume / ((4 * Math.PI * radius ** 3) / 3), 1, 0.004);
        assert.ok(mesh.colors.every((v) => Math.abs(v - level) < 0.01));
        assert.match(exportObj([mesh]), /^f \d+ \d+ \d+/m);
    }
    const cut = isosurface(grid, 0.01);
    assert.equal(cut.clipped, true);
    assert.equal(cut.volume, null);
});

test("XYZ, ORCA and Gaussian inputs use angstrom geometry, reject multiple frames", () => {
    const xyz = "2\nH2\nH 0 0 0\nH .74 0 0";
    const { atoms } = readXYZ(xyz, "hydrogen.xyz");
    near(atoms[1].r[0], 0.74 / BOHR);
    assert.match(
        deck(atoms, 0, 1, "HF", "sto-3g", "ORCA"),
        /! HF STO-3G TightSCF SP[\s\S]*\* xyz 0 1[\s\S]*0\.740000000/,
    );
    assert.match(deck(atoms, 0, 1, "PBE0", "def2-svp", "Gaussian"), /^#p PBE1PBE\/Def2SVP/);
    assert.throws(() => readXYZ(xyz + "\n" + xyz, "multi"));
    const coords = [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
    ];
    assert.equal(measurement(coords.slice(0, 2)), "0.5292 Å");
    assert.equal(measurement(coords.slice(0, 3)), "90.00°");
    assert.equal(measurement(coords), "90.00°");
});

for (const tag of ["butadiene", "formaldehyde", "water", "oxygen", "pyridine"]) {
    test("PySCF real-space, density, charges, ESP and spin · " + tag, () => {
        const m = parseFile(read("../../app/static/wavelens/samples/" + tag + ".json"), tag + ".json");
        const ref = JSON.parse(read("./" + tag + ".ref.json"));
        assert.equal(m.complete, true);
        near(
            m.meta.charges.reduce((s, q) => s + q[0], 0),
            m.meta.charge,
            1e-8,
        );
        near(
            m.meta.charges.reduce((s, q) => s + q[1], 0),
            m.meta.charge,
            1e-8,
        );
        assert.equal(m.unrestricted, tag === "oxygen");
        const rho = evaluator(m, "rho");
        ref.points.forEach((r, i) => near(rho(...r), ref.density[i], 2e-10));
        for (const [spin, index, values] of ref.orbitals) {
            const field = evaluator(m, spin * m.nao + index);
            ref.points.forEach((r, i) => near(field(...r), values[i], 2e-10));
        }
        for (const [ijk, v] of ref.esp) near(m.esp.values[offset(m.esp, ...ijk)], v, 1e-7);
        if (m.unrestricted) {
            assert.notEqual(frontier(m.mos).gap, frontier(m.mos, "β").gap);
            const alpha = m.mos.filter((o) => o.spin === "α").reduce((s, o) => s + o.occ, 0);
            near(2 * alpha - m.meta.electrons, 2);
        }
    });
}

test("Boys function limits through fourth derivative", () => {
    for (let i = 0; i <= 4; i++) near(boys(0, i)[i], 1 / (2 * i + 1));
    near(boys(1, 4)[0], 0.746824132812427);
    near(boys(40, 4)[0], 0.5 * Math.sqrt(Math.PI / 40));
});
for (const [name, ref] of Object.entries(JSON.parse(read("./rhf.json")))) {
    test("RHF / STO-3G vs independent PySCF · " + name, () => {
        const output = rhf({ ...ref, name });
        const m = parseFile(JSON.stringify(output), name + ".json");
        const { h, l, gap } = frontier(m.mos);
        near(output.energy, ref.energy, 1e-8);
        near(h.energy, ref.h, 1e-6);
        near(l.energy, ref.l, 1e-6);
        near(gap, (ref.l - ref.h) * EV, 5e-5);
        near(norm(output.dipole), ref.mu, 1e-5);
        output.charges.forEach((q, i) => near(q[0], ref.q[i], 1e-5));
        assert.ok(output.cycles <= 80);
    });
}
test("RHF guards odd electrons, unsupported spin, coincident nuclei and oversized models", () => {
    const h = { z: 1, r: [0, 0, 0] };
    for (const input of [
        { atoms: [h] },
        { atoms: [h, h] },
        { atoms: [h, h], multiplicity: 3 },
        { atoms: Array(40).fill(h) },
        { atoms: [{ ...h, z: 16 }] },
    ]) {
        assert.throws(() => rhf({ multiplicity: 1, charge: 0, ...input }));
    }
});
