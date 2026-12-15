// WaveCraft-compatible coordinates, explicit per-voxel channels and no zero padding.
// See docs/WAVELENS.md for the negative-axis convention and validation cases.
import { BOHR, MAX_ATOMS, MAX_POINTS, atom, check, det, norm, num, integer, words, finish } from "./model.mjs";

export function readCube(text, name) {
    let start = 0;
    function line() {
        check(start < text.length, "Incomplete Cube header · 头部不完整");
        const end = text.indexOf("\n", start);
        const s = text.slice(start, end < 0 ? text.length : end).trim();
        start = end < 0 ? text.length : end + 1;
        return s;
    }
    const title = line(),
        comment = line();
    const hints = comment.match(/OUTER LOOP:\s*([XYZ]).*MIDDLE LOOP:\s*([XYZ]).*INNER LOOP:\s*([XYZ])/i);
    if (hints)
        check(hints.slice(1).join("").toUpperCase() === "XYZ", "Expected X/Y/Z nesting · 仅支持 Z 最快变化的 Cube");
    const head = words(line());
    check(head.length === 4 || head.length === 5, "Invalid Cube header · 原点行有误");
    const nat = integer(head[0], -MAX_ATOMS, MAX_ATOMS, "Cube atoms");
    const dimensions = [words(line()), words(line()), words(line())];
    const sizes = dimensions.map((d) => integer(d[0], -2048, 2048, "Grid size"));
    check(
        sizes.every((n) => n >= 2) || sizes.every((n) => n <= -2),
        "Grid sizes must have the same sign and magnitude ≥ 2 · 网格维数或单位不一致",
    );
    const dims = sizes.map(Math.abs);
    const count = dims[0] * dims[1] * dims[2];
    const angstrom = sizes[0] < 0,
        scale = angstrom ? 1 / BOHR : 1;
    const vec = (row) => {
        check(row.length === 3, "Expected a 3-vector · 缺少三维坐标");
        const result = row.map((x) => num(x) * scale);
        check(norm(result) < 1e5, "Coordinate out of range · 坐标超限");
        return result;
    };
    const origin = vec(head.slice(1, 4)),
        axes = dimensions.map((row) => vec(row.slice(1)));
    check(
        Math.abs(det(axes)) > Math.max(1e-15, 1e-10 * norm(axes[0]) * norm(axes[1]) * norm(axes[2])),
        "Singular grid · 网格基矢线性相关",
    );
    const atoms = [];
    for (let n = 0; n < Math.abs(nat); ++n) {
        const row = words(line());
        atoms.push(atom(row[0], row.slice(2), scale, row[1]));
    }
    // One pass over data tokens. Never split a 128 MiB grid into millions of strings.
    const tokens = /\S+/g;
    tokens.lastIndex = start;
    function token() {
        const match = tokens.exec(text);
        check(match, "Truncated Cube data · Cube 数据点不足");
        return match[0];
    }
    let n = head[4] ? integer(head[4], 1, 128, "NVAL") : 1;
    let labels = [];
    if (nat < 0) {
        check(n === 1, "NVAL conflicts with MO header · 轨道头与 NVAL 冲突");
        n = integer(token(), 1, 128, "MO count");
        for (let k = 0; k < n; k++) labels.push("MO " + integer(token(), -1e8, 1e8, "MO ID"));
        check(new Set(labels).size === n, "Duplicate MO ID · 轨道编号重复");
    }
    check(count * n <= MAX_POINTS, "Up to 8 million scalar samples · 含全部通道最多 800 万个值");
    const channels = Array.from({ length: n }, (_, i) => ({
        name: labels[i] || "Field " + (i + 1),
        values: new Float64Array(count),
    }));
    for (let j = 0; j < count; ++j) for (let k = 0; k < n; ++k) channels[k].values[j] = num(token());
    check(!tokens.exec(text), "Excess Cube data · 文件数值多于头部声明");
    return finish({
        name,
        format: "Cube",
        atoms,
        meta: { title: title.slice(0, 100), comment: comment.slice(0, 200) },
        grid: { dims, origin, axes, channels, units: angstrom ? "Å" : "Bohr" },
        warning: angstrom ? "Negative axes interpreted as Å · 三条轴均为负数，坐标按 Å 读取" : null,
    });
}

export function writeCube(g, atoms, title) {
    const xyz = (row) => row.map((x) => x.toExponential(12)).join("  ");
    const rows = [
        title.replace(/[\n\r]/g, " ").slice(0, 80),
        "WaveLens · Bohr   OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z",
        Math.abs(atoms.length) + "  " + xyz(g.origin),
        ...g.axes.map((axis, i) => g.dims[i] + "  " + xyz(axis)),
        ...atoms.map((a) => a.z + "  " + xyz([a.q ?? a.z, ...a.r])),
    ];
    const block = [];
    for (let i = 0; i < g.values.length; ++i) {
        const x = g.values[i];
        block.push((x < 0 ? " " : "  ") + x.toExponential(10));
        if (block.length === 6 || (i + 1) % g.dims[2] === 0) {
            rows.push(block.join(""));
            block.length = 0;
        }
    }
    return rows.join("\n") + "\n";
}
