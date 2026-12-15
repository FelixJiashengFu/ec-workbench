// Read the last printed block from normally terminated molecular calculations.
// A printed level list is never a substitute for a coefficient matrix.
import { atom, BOHR, check, finish, num, words, MAX_AO, MAX_ATOMS } from "./model.mjs";

function last(rows, pattern, from = rows.length - 1) {
    for (let i = from; i >= 0; i--) if (pattern.test(rows[i])) return i;
    return -1;
}
function tailNumber(rows, re) {
    const i = last(rows, re);
    return i < 0 ? null : num(rows[i].match(re)[1]);
}

function orca(rows, name) {
    const i = last(rows, /^\s*ORBITAL ENERGIES\s*$/);
    check(
        i >= 0 &&
            last(rows, /ORCA TERMINATED NORMALLY/) > i &&
            last(rows, /SCF NOT CONVERGED|SCF HAS NOT CONVERGED/) < i,
        "Expected ORCA levels and normal termination · 需要完成的 ORCA 能级输出",
    );
    const start = last(rows, /CARTESIAN COORDINATES \(ANGSTROEM\)/, i);
    check(start >= 0, "ORCA coordinates missing · 没有几何坐标");
    const atoms = [];
    for (let k = start + 2; k < i && rows[k].trim(); k++) {
        const [s, ...coords] = words(rows[k]);
        check(coords.length === 3 && atoms.length < MAX_ATOMS, "Invalid ORCA geometry");
        atoms.push(atom(s, coords, 1 / BOHR));
    }
    const mos = [];
    let spin = "α",
        reading = false;
    for (let k = i + 1; k < rows.length; k++) {
        const row = rows[k].trim();
        if (/^SPIN DOWN ORBITALS/i.test(row)) {
            spin = "β";
            reading = false;
            continue;
        }
        if (/^NO\s+OCC\s+E\(Eh\)/.test(row)) {
            reading = true;
            continue;
        }
        if (/^(?:-{4,}|SPIN UP ORBITALS|\*Only the first|$)/.test(row)) continue;
        if (!reading || !/^\d+\s+/.test(row)) break;
        const p = words(row);
        check(mos.length < 2 * MAX_AO, "Too many printed levels");
        mos.push({ spin, occ: num(p[1]), energy: num(p[2]) });
    }
    check(mos.length, "Missing ORCA orbitals · 未找到轨道表");
    const meta = {
        program: "ORCA",
        charge: tailNumber(rows, /Total Charge\s+Charge\s+\.+\s+(-?\d+)/),
        multiplicity: tailNumber(rows, /Multiplicity\s+Mult\s+\.+\s+(\d+)/),
        electrons: tailNumber(rows, /Number of Electrons\s+NEL\s+\.+\s+(\d+)/),
        energy: tailNumber(rows, /FINAL SINGLE POINT ENERGY\s+(\S+)/),
    };
    const dipole = last(rows, /Total Dipole Moment\s+:/);
    if (dipole > i)
        meta.dipole = words(rows[dipole].split(":")[1])
            .slice(0, 3)
            .map((s) => num(s) * 2.541746473);
    function charges(pattern) {
        const start = last(rows, pattern);
        if (start <= i) return null;
        const q = rows.slice(start + 2, start + 2 + atoms.length).map((row, k) => {
            const match = row.match(/^\s*(\d+)\s+[a-zA-Z]+\s*:\s*(\S+)/);
            return match && +match[1] === k ? num(match[2]) : null;
        });
        return q.length === atoms.length && q.every(Number.isFinite) ? q : null;
    }
    const mulliken = charges(/^\s*MULLIKEN ATOMIC CHARGES/),
        lowdin = charges(/^\s*LOEWDIN ATOMIC CHARGES/);
    if (mulliken) meta.charges = mulliken.map((v, i) => [v, lowdin?.[i] ?? null]);
    const b = last(rows, /Mayer bond orders larger than/);
    if (b > i) {
        meta.bonds = [];
        for (let k = b + 1; k < rows.length && rows[k].trim(); k++) {
            for (const match of rows[k].matchAll(/B\(\s*(\d+)-\w+\s*,\s*(\d+)-\w+\s*\)\s*:\s*(\S+)/g)) {
                if (+match[1] < atoms.length && +match[2] < atoms.length)
                    meta.bonds.push([+match[1], +match[2], num(match[3])]);
            }
        }
    }
    return finish({
        name,
        format: "ORCA",
        atoms,
        mos,
        meta,
        warning: "Printed levels only · 仅读取已打印的轨道；三维等值面请导入 orca_2mkl 生成的 .molden.input",
    });
}

function gaussian(rows, name) {
    const scf = last(rows, /SCF Done:/);
    check(
        scf >= 0 && last(rows, /Normal termination of Gaussian/) > scf,
        "Unknown or unfinished output · 未识别或未正常结束",
    );
    const start = last(rows, /(?:Standard|Input) orientation:/, scf),
        atoms = [],
        mos = [];
    check(start >= 0, "Gaussian geometry missing · 未找到取向坐标表");
    for (let k = start + 5; k < scf && !/^\s*---/.test(rows[k]); k++) {
        const p = words(rows[k]);
        check(p.length === 6 && atoms.length < MAX_ATOMS, "Invalid Gaussian geometry");
        atoms.push(atom(p[1], p.slice(-3), 1 / BOHR));
    }
    const end = last(rows, /^\s*(?:Alpha|Beta)\s+(?:occ|virt)\. eigenvalues\s+--/);
    check(end > scf, "No Gaussian eigenvalues · 无已打印的轨道能级");
    let begin = end;
    const orbital = /^\s*(Alpha|Beta)\s+(occ|virt)\. eigenvalues\s+--(.*)$/;
    while (begin > scf && orbital.test(rows[begin - 1])) begin--;
    const separate = rows.slice(begin, end + 1).some((s) => /Beta/.test(s));
    for (let k = begin; k <= end; k++) {
        const [, channel, kind, values] = rows[k].match(orbital);
        const numbers = values.match(/[+-]?\d+\.\d+(?:[DEe][+-]?\d+)?/g);
        check(numbers && !values.includes("*"), "Unreadable eigenvalues · 能级无法解析");
        for (const x of numbers)
            mos.push({
                spin: channel === "Alpha" ? "α" : "β",
                energy: num(x),
                occ: kind === "occ" ? (separate ? 1 : 2) : 0,
            });
        check(mos.length <= 2 * MAX_AO, "Too many levels");
    }
    const meta = {
        program: "Gaussian",
        energy: tailNumber(rows, /SCF Done:.*?=\s*(\S+)/),
        charge: tailNumber(rows, /Charge\s*=\s*(-?\d+)\s+Multiplicity/),
        multiplicity: tailNumber(rows, /Multiplicity\s*=\s*(\d+)/),
    };
    if (!separate && meta.multiplicity > 1) {
        const occ = mos.filter((o) => o.occ > 0);
        for (const mo of occ.slice(1 - meta.multiplicity)) mo.occ = 1;
    }
    return finish({
        name,
        format: "Gaussian",
        atoms,
        mos,
        meta,
        warning: "Printed levels only · 三维轨道请导入 FCHK 或 Cube",
    });
}

export function readLog(text, name) {
    const rows = text.split(/\r?\n/);
    return rows.some((s) => s.includes("ORCA TERMINATED NORMALLY")) ? orca(rows, name) : gaussian(rows, name);
}
