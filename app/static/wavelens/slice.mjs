import { $, t, fmt, short, csv, notice, download, setBusy, isBusy } from "./ui.mjs";
import { BOHR, dot, norm } from "./model.mjs";
import { offset, position } from "./field.mjs";

let current;
let restoredLayer = null;
const VALID_PLANES = new Set(["XY", "XZ", "YZ"]);
function axes() {
    return { XY: [0, 1, 2], YZ: [1, 2, 0], XZ: [0, 2, 1] }[$("plane").value];
}
function point(i, j) {
    const [a, b, c] = axes(),
        indices = [0, 0, 0];
    indices[a] = i;
    indices[b] = j;
    indices[c] = Number($("layer").value);
    const grid = current.grid;
    return { value: grid.values[offset(grid, ...indices)], r: position(grid, ...indices).map((x) => x * BOHR) };
}

function paint(x, y) {
    const { nx, ny, matrix, bitmap } = current;
    const canvas = $("slice"),
        ctx = canvas.getContext("2d");
    current.x = Math.max(0, Math.min(nx - 1, Math.round(x)));
    current.y = Math.max(0, Math.min(ny - 1, Math.round(y)));
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    ctx.setTransform(matrix);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(bitmap, -0.5, -0.5);
    ctx.restore();
    const cursor = matrix.transformPoint({ x: current.x, y: current.y });
    ctx.beginPath();
    ctx.arc(cursor.x, cursor.y, 10, 0, 2 * Math.PI);
    ctx.moveTo(cursor.x - 19, cursor.y);
    ctx.lineTo(cursor.x + 19, cursor.y);
    ctx.moveTo(cursor.x, cursor.y - 19);
    ctx.lineTo(cursor.x, cursor.y + 19);
    const paper = $("stage").classList.contains("paper");
    ctx.strokeStyle = paper ? "rgba(255, 255, 255, 0.92)" : "#0b2237";
    ctx.lineWidth = 5;
    ctx.stroke();
    ctx.strokeStyle = paper ? "#132432" : "white";
    ctx.lineWidth = 2;
    ctx.stroke();
    const p = point(current.x, current.y);
    $("probe").textContent = "(" + p.r.map((v) => fmt(v, 2)).join(", ") + ") Å   ·   f = " + short(p.value);
}
function draw() {
    const { grid } = current;
    const [a, b, c] = axes(),
        nx = grid.dims[a],
        ny = grid.dims[b];
    const dx = norm(grid.axes[a]),
        dy = norm(grid.axes[b]);
    const skew = dot(grid.axes[a], grid.axes[b]) / dx;
    const height = Math.sqrt(Math.max(0, dy * dy - skew * skew));
    const canvas = $("slice");
    const width = nx * dx + Math.abs(skew * ny);
    const scale = 1100 / Math.max(width, ny * height);
    canvas.width = Math.ceil(width * scale) + 12;
    canvas.height = Math.ceil(ny * height * scale) + 12;
    // Preserve oblique cell angles. The cursor uses the inverse of this same transform.
    const matrix = new DOMMatrix([
        dx * scale,
        0,
        skew * scale,
        -height * scale,
        6 + ((dx + skew) * 0.5 + Math.max(0, -ny * skew)) * scale,
        6 + (ny - 0.5) * height * scale,
    ]);
    const bitmap = document.createElement("canvas");
    bitmap.width = nx;
    bitmap.height = ny;
    const context = bitmap.getContext("2d"),
        image = context.createImageData(nx, ny);
    let high = 0;
    const cells = new Float64Array(nx * ny);
    for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
            const v = point(x, y).value;
            cells[y * nx + x] = v;
            high = Math.max(high, Math.abs(v));
        }
    const paper = $("stage").classList.contains("paper");
    const start = paper ? [244, 248, 252] : [20, 35, 54];
    for (let n = 0; n < cells.length; n++) {
        const level = Math.asinh((20 * Math.abs(cells[n])) / (high || 1)) / Math.asinh(20);
        const end = cells[n] < 0 ? [255, 113, 78] : [41, 214, 203];
        for (let i = 0; i < 3; ++i) image.data[n * 4 + i] = Math.round(start[i] + (end[i] - start[i]) * level);
        image.data[n * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
    $("layer-value").textContent = Number($("layer").value) + 1 + "/" + grid.dims[c];
    $("grid-info").textContent = "±" + short(high) + " · asinh";
    Object.assign(current, { matrix, bitmap, nx, ny });
    paint(current.x ?? nx / 2, current.y ?? ny / 2);
}
export function setSliceState({ plane, layer } = {}) {
    if (VALID_PLANES.has(plane)) {
        $("plane").value = plane;
    }
    const rawLayer =
        layer != null && layer !== "" && typeof layer !== "boolean" ? Number(layer) : NaN;
    restoredLayer = Number.isFinite(rawLayer) && rawLayer >= 0 ? Math.trunc(rawLayer) : null;
}

export function getSliceState() {
    const plane = VALID_PLANES.has($("plane")?.value) ? $("plane").value : "XY";
    const layer = current ? Number($("layer").value) : restoredLayer;
    return {
        plane,
        layer: Number.isFinite(layer) && layer >= 0 ? Math.trunc(layer) : null,
    };
}

export function slice(grid, reset = true) {
    const [, , axis] = axes();
    const maxLayer = Math.max(0, grid.dims[axis] - 1);
    if (reset || !current || current.grid !== grid) {
        current = { grid };
        $("layer").max = maxLayer;
        if (!reset && restoredLayer !== null) {
            $("layer").value = Math.max(0, Math.min(maxLayer, restoredLayer));
            restoredLayer = null;
        } else {
            restoredLayer = null;
            $("layer").value = Math.floor(grid.dims[axis] / 2);
        }
    }
    draw();
}

export function initSlice({ exportSliceCsv, onChange } = {}) {
    window.addEventListener("wavelens-stage-change", () => {
        if (current) draw();
    });
    $("layer").oninput = () => {
        if (!current) return;
        draw();
        onChange?.();
    };
    $("plane").onchange = () => {
        restoredLayer = null;
        if (current) slice(current.grid, true);
        onChange?.();
    };
    $("slice").onpointerdown = (e) => {
        const box = e.target.getBoundingClientRect();
        const p = current.matrix
            .inverse()
            .transformPoint({
                x: ((e.clientX - box.left) * e.target.width) / box.width,
                y: ((e.clientY - box.top) * e.target.height) / box.height,
            });
        paint(p.x, p.y);
    };
    $("slice").onkeydown = (e) => {
        const step = { ArrowUp: [0, 1], ArrowDown: [0, -1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[e.key];
        if (step) {
            e.preventDefault();
            paint(current.x + step[0], current.y + step[1]);
        }
    };
    $("slice-csv").onclick = async () => {
        const btn = $("slice-csv");
        if (!current || isBusy(btn)) return;
        const { nx, ny } = current;
        if (nx * ny > 500000) {
            notice(
                t(
                    "单层导出上限为 50 万点，请用 Cube 导出完整网格。",
                    "Over 500k samples. Export the Cube grid instead.",
                ),
            );
            return;
        }
        const plane = $("plane").value;
        const layer = Number($("layer").value);
        const filename = "WaveLens-" + plane + "-" + $("layer-value").textContent.split("/")[0] + ".csv";
        if (exportSliceCsv) {
            setBusy(btn, true);
            try {
                const blob = await exportSliceCsv({ plane, layer });
                download(filename, blob, "text/csv;charset=utf-8");
            } catch (e) {
                notice(e.message || String(e));
            } finally {
                setBusy(btn, false);
            }
            return;
        }
        const rows = [["i", "j", "layer", "x_A", "y_A", "z_A", "value"]];
        for (let j = 0; j < ny; j++)
            for (let i = 0; i < nx; i++) {
                const p = point(i, j);
                rows.push([i + 1, j + 1, layer + 1, ...p.r, p.value]);
            }
        csv(filename, rows);
    };
}
