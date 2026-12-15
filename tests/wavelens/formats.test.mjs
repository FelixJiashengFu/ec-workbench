import test from "node:test";
import assert from "node:assert/strict";
import { parseFile } from "../../app/static/wavelens/formats.mjs";
import { frontier, BOHR, EV } from "../../app/static/wavelens/model.mjs";
import { evaluator, basisAt } from "../../app/static/wavelens/gto.mjs";

const near = (v, t, tol = 1e-10) => assert.ok(Math.abs(v - t) < tol, [v, t].join(" ≠ "));
const norm = (2 / Math.PI) ** 0.75;
const minimal = `[Molden Format]
[Atoms] AU
He 1 2 0 0 0
[GTO]
1 0
s 1 1.0
 1.0D+00 1.0
[MO]
 Sym= A
 Ene= -0.6
 Spin= Alpha
 Occup= 2
 1 1
`;

test("Molden · AU vs Å and orca_2mkl primitive normalization", () => {
    const m = parseFile(minimal, "helium.molden");
    const fromOrca = minimal
        .replace("[Atoms] AU", "[Title]\nMolden file created by orca_2mkl\n[Atoms] (Angs)")
        .replace("He 1 2 0 0 0", "He 1 2 " + BOHR + " 0 0")
        .replace("1.0D+00 1.0", "1.0 " + norm);
    const o = parseFile(fromOrca, "other.molden.input");
    near(o.atoms[0].r[0], 1);
    near(evaluator(m, 0)(0, 0, 0), norm);
    near(evaluator(o, 0)(1, 0, 0), norm);
    near(evaluator(m, "rho")(0.5, 0, 0), 2 * norm * norm * Math.exp(-0.5));
    assert.equal(frontier(m.mos).gap, null);
    assert.throws(() => parseFile(minimal.replace("1 1\n", "1 1\n1 1\n"), "x.molden"));
    assert.throws(() => parseFile(minimal.replace("Occup= 2", "Occup= 4"), "x.molden"));
});

test("Molden · 7f ±3 ORCA phase convention, same radial functions", () => {
    const source = minimal.replace("s 1 1.0", "f 1 1.0").replace("[MO]", "[7F]\n[MO]");
    const other = source
        .replace("[Atoms]", "[Title]\nMolden file created by orca_2mkl\n[Atoms]")
        .replace("1.0D+00 1.0", "1 " + norm * 8);
    const point = [0.85, -0.38, 0.52];
    const standard = basisAt(parseFile(source, "gauss.molden"), ...point);
    const orca = basisAt(parseFile(other, "orca.molden.input"), ...point);
    assert.equal(standard.length, 7);
    standard.forEach((x, i) => near(x, i < 5 ? orca[i] : -orca[i]));
});

const fchk = `Hydrogen
SP UHF STO-3G
Number of atoms                            I                1
Charge                                     I                0
Multiplicity                               I                2
Number of alpha electrons                  I                1
Number of beta electrons                   I                0
Number of basis functions                  I                4
Atomic numbers                             I   N=           1
 1
Current cartesian coordinates              R   N=           3
 0 0 0
Shell types                                I   N=           1
 -1
Number of primitives per shell             I   N=           1
 1
Shell to atom map                          I   N=           1
 1
Primitive exponents                        R   N=           1
 1
Contraction coefficients                   R   N=           1
 1
P(S=P) Contraction coefficients            R   N=           1
 1
Alpha Orbital Energies                     R   N=           4
 -.5 .1 .2 .3
Alpha MO coefficients                      R   N=          16
 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1
Beta Orbital Energies                      R   N=           4
 -.2 .11 .12 .13
Beta MO coefficients                       R   N=          16
 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1`;

test("FCHK · SP splitting, spin populations, missing LUMO/HOMO and exact block sizes", () => {
    const m = parseFile(fchk, "test.fch");
    assert.equal(m.nao, 4);
    assert.equal(m.mos.length, 8);
    near(frontier(m.mos).gap, 0.6 * EV);
    assert.equal(frontier(m.mos, "β").gap, null);
    near(evaluator(m, 1)(0.5, 0, 0), norm * Math.exp(-0.25));
    near(evaluator(m, "spin")(0, 0, 0), norm * norm);
    assert.throws(() => parseFile(fchk.slice(0, -2), "short.fchk"));
    const partial = parseFile(fchk.replace(" -1\nNumber of primitives", " -4\nNumber of primitives"), "g.fchk");
    assert.equal(partial.hasBasis, false);
    assert.throws(() => evaluator(partial, 0));
});
test("WFX and WFN · unnormalized Cartesian primitives, occupied space and spins", () => {
    const sections = {
        "Number of Nuclei": 1,
        "Number of Occupied Molecular Orbitals": 2,
        "Number of Primitives": 2,
        "Atomic Numbers": 2,
        "Nuclear Cartesian Coordinates": "0 0 0",
        "Nuclear Charges": 2,
        "Net Charge": 0,
        "Electronic Spin Multiplicity": 1,
        "Number of Electrons": 2,
        "Primitive Centers": "1 1",
        "Primitive Types": "1 14",
        "Primitive Exponents": "1 .5",
        "Molecular Orbital Occupation Numbers": "1 1",
        "Molecular Orbital Energies": "-.51 -.49",
        "Molecular Orbital Spin Types": "Alpha\nBeta",
        "Molecular Orbital Primitive Coefficients": "<MO Number> 1 </MO Number>\n1 0\n<MO Number>2</MO Number>\n0 1",
    };
    const wfx = Object.entries(sections)
        .map(([k, v]) => "<" + k + ">\n" + v + "\n</" + k + ">")
        .join("\n");
    const wfn = `Fixture
GTO 2 MOL ORBITALS 2 PRIMITIVES 1 NUCLEI
 He 1 (CENTRE 1) 0.0 0.0 0.0 CHARGE = 2.0
CENTRE ASSIGNMENTS 1 1
TYPE ASSIGNMENTS 1 14
EXPONENTS 1.0D+00 5.0E-01
MO 1 OCC NO = 1 ORB. ENERGY = -.51
1 0
MO 2 OCC NO = 1 ORB. ENERGY = -.49
0 1
END DATA
 THE SCF ENERGY = -1.2`;
    const a = parseFile(wfx, "x.wfx"),
        b = parseFile(wfn, "x.wfn");
    near(evaluator(a, 1)(1, 2, 0), 2 * Math.exp(-2.5));
    near(evaluator(a, "rho")(1, 2, 0), evaluator(b, "rho")(1, 2, 0));
    near(evaluator(a, "spin")(1, 2, 0), Math.exp(-10) - 4 * Math.exp(-5));
    assert.equal(b.unrestricted, false);
    assert.equal(b.meta.energy, -1.2);
    assert.throws(() => parseFile(wfx.replace("1 14", "1 36"), "bad.wfx"));
    assert.throws(() => parseFile(wfn.replace("END DATA", ""), "bad.wfn"));
});

test("ORCA printout · both spin blocks, charges, Mayer orders, no fabricated orbitals", () => {
    const text = `CARTESIAN COORDINATES (ANGSTROEM)
-------
 O 0 0 0
 O 1.21 0 0

Total Charge Charge .... 0
Multiplicity Mult .... 3
ORBITAL ENERGIES
------
SPIN UP ORBITALS
 NO OCC E(Eh) E(eV)
 0 1.0000 -.55 -14
 1 0.0000 .45 11
SPIN DOWN ORBITALS
 NO OCC E(Eh) E(eV)
 0 1.0000 -.65 -17
 1 0.0000 .55 14

MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS
--------
 0 O : -0.01 1
 1 O : 0.01 1
Mayer bond orders larger than 0.100000
B( 0-O , 1-O ) : 1.83

FINAL SINGLE POINT ENERGY -149.51
****ORCA TERMINATED NORMALLY****`;
    const m = parseFile(text, "a.out");
    near(frontier(m.mos).gap, EV);
    near(frontier(m.mos, "β").gap, 1.2 * EV);
    assert.deepEqual(m.meta.bonds, [[0, 1, 1.83]]);
    assert.deepEqual(m.meta.charges, [
        [-0.01, null],
        [0.01, null],
    ]);
    assert.equal(m.hasBasis, false);
    assert.throws(() => parseFile(text.split("****")[0], "a.out"));
});

test("Gaussian log · the final oriented structure and SCF block only", () => {
    const text = `Charge = 0 Multiplicity = 1
 Standard orientation:
 -------
 Center Atomic Atomic Coordinates
 Number Number Type X Y Z
 -------
 1 8 0 0.0 0.0 0.0
 -------
 SCF Done: E(RHF) = -74.0 A.U.
 Alpha  occ. eigenvalues -- -1.0
 Alpha virt. eigenvalues --  1.0
 SCF Done: E(RHF) = -74.8 A.U.
 Alpha  occ. eigenvalues -- -20.00000 -0.45000
 Alpha virt. eigenvalues --   0.05000
 Normal termination of Gaussian 16`;
    const m = parseFile(text, "a.log");
    near(frontier(m.mos).gap, 0.5 * EV);
    assert.equal(m.meta.energy, -74.8);
    assert.equal(m.mos.length, 3);
    assert.throws(() => parseFile(text.replace("Normal termination", "Error termination"), "failed.log"));
});
