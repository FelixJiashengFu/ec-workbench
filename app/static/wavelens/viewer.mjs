import {
    $,
    t,
    node,
    add,
    button,
    choose,
    fmt,
    notice,
    download,
    preserveFocus,
    focusControl,
    focusableIn,
    setStageBackgroundInert,
    syncExpandButton,
} from "./ui.mjs";
import { BOHR, symbols, xyz, norm, difference, cross, dot } from "./model.mjs";

export const PLUS = "#29d6cb",
    MINUS = "#ff714e";
const styles = {
    ball: { sphere: { scale: 0.245 }, stick: { radius: 0.115 } },
    atoms: { sphere: { scale: 0.29 }, stick: { radius: 0.135 } },
    stick: { stick: { radius: 0.16 } },
    hidden: {},
};
let lib,
    models = [],
    views = [],
    observers = [],
    rotation = false,
    prevScene = null,
    measuring = false,
    picks = [],
    appearanceFrame = null,
    pendingRecolor = false,
    displayToken = 0;
const stageColor = () => getComputedStyle($("stage")).getPropertyValue("--stage-bg").trim();
const yieldFrame = () => new Promise((r) => setTimeout(r, 0));

function writeRgb(target, x, limit) {
    const q = Math.min(1, Math.abs(x) / limit);
    const isNeg = x < 0;
    target.r = Math.round(255 + q * ((isNeg ? 43 : 221) - 255)) / 255;
    target.g = Math.round(255 + q * ((isNeg ? 94 : 55) - 255)) / 255;
    target.b = Math.round(255 + q * ((isNeg ? 214 : 32) - 255)) / 255;
    return target;
}

export function updateMeshColors(mesh, limit, buffer = null, colorLib = lib) {
    const values = mesh?.colors;
    if (!values?.length) return mesh.level > 0 ? PLUS : MINUS;
    let colors = buffer;
    if (!colors || colors.length !== values.length) {
        colors = new Array(values.length);
        const ColorCtor = colorLib?.Color;
        const baseColor = !ColorCtor && colorLib?.CC?.color ? colorLib.CC.color(0) : null;
        for (let i = 0; i < values.length; i++) {
            colors[i] = ColorCtor ? new ColorCtor(0, 0, 0) : baseColor ? baseColor.clone() : { r: 0, g: 0, b: 0 };
        }
    }
    for (let i = 0; i < values.length; i++) {
        writeRgb(colors[i], values[i], limit);
    }
    return colors;
}
function cancelAppearanceFrame() {
    if (appearanceFrame !== null) {
        cancelAnimationFrame(appearanceFrame);
        appearanceFrame = null;
    }
    pendingRecolor = false;
}
export function clearModels() {
    displayToken++;
    cancelAppearanceFrame();
    for (const o of observers) o.disconnect();
    observers = [];
    for (const v of models) {
        v.spin(false);
        v.destroy();
    }
    models = [];
    views = [];
    for (const suffix of ["a", "b"]) $("canvas-" + suffix).replaceChildren();
}
function setup(suffix) {
    const element = $("canvas-" + suffix);
    const viewer = lib.createViewer(element, {
        backgroundColor: stageColor(),
        antialias: true,
        disableFog: true,
        orthographic: true,
    });
    const observer = new ResizeObserver(() => {
        if (element.clientWidth && element.clientHeight) viewer.resize();
    });
    observer.observe(element);
    observers.push(observer);
    element.onkeydown = (e) => {
        const r = { ArrowUp: [-10, "x"], ArrowDown: [10, "x"], ArrowLeft: [-10, "y"], ArrowRight: [10, "y"] }[e.key];
        if (r) viewer.rotate(...r);
        else if (["+", "=", "-"].includes(e.key)) viewer.zoom(e.key === "-" ? 1 / 1.16 : 1.16);
        else if (e.key === "Home") fit();
        else return;
        e.preventDefault();
    };
    return viewer;
}

function angle(a, b) {
    return (Math.acos(Math.max(-1, Math.min(1, dot(a, b) / norm(a) / norm(b)))) * 180) / Math.PI;
}
export function measurement(coords) {
    if (coords.length < 2) return "";
    const [p, q, r, s] = coords;
    const a = difference(p, q);
    if (!r) return fmt(BOHR * norm(a), 4) + " Å";
    const b = difference(r, q);
    if (!s) return fmt(angle(a, b), 2) + "°";
    const c = difference(s, r);
    const n = cross(a, b),
        m = cross(c, b);
    if (norm(n) * norm(m) * norm(b) < 1e-10) return "—";
    return fmt((Math.atan2(dot(cross(n, m), b) / norm(b), dot(n, m)) * 180) / Math.PI, 2) + "°";
}
function showPicks() {
    const root = $("measurements");
    preserveFocus(
        root,
        () => {
            root.hidden = !measuring;
            root.replaceChildren();
            const viewer = models[0],
                atoms = prevScene?.items[0]?.atoms;
            if (!viewer || !atoms) return;
            viewer.removeAllLabels();
            if (measuring) {
                const options = [["", "—"], ...atoms.map((a, i) => [i, symbols[a.z] + (i + 1)])];
                for (let i = 0; i < 4; i++) {
                    const el = node("select");
                    el.dataset.focusKey = "pick:" + i;
                    el.setAttribute("aria-label", t("测量原子 ", "Atom ") + (i + 1));
                    choose(el, options, picks[i] ?? "");
                    el.disabled = i > picks.length;
                    el.onchange = () => {
                        picks = picks.slice(0, i);
                        if (el.value !== "" && !picks.includes(+el.value)) picks.push(+el.value);
                        showPicks();
                    };
                    root.append(el);
                }
                for (const idx of picks) {
                    const a = atoms[idx],
                        [x, y, z] = a.r.map((v) => v * BOHR);
                    viewer.addLabel(symbols[a.z] + (idx + 1), {
                        position: { x, y, z },
                        backgroundColor: "#132638",
                        fontColor: "white",
                        fontSize: 12,
                    });
                }
                const clearBtn = button(
                    t("清空", "Clear"),
                    () => {
                        picks = [];
                        showPicks();
                    },
                    "quiet",
                );
                clearBtn.dataset.focusKey = "clear";
                root.append(node("output", measurement(picks.map((i) => atoms[i].r))), clearBtn);
            }
            viewer.render();
        },
        () => root.querySelector("select:not([disabled])") || $("measure"),
    );
}

function addSurfaces(viewer, surfaces) {
    const shapes = [];
    const limit = Number($("map-limit").value);
    const opacity = Number($("opacity").value) / 100;
    const wireframe = $("wire").checked;
    const hidden = $("style").value === "atoms";
    for (const mesh of surfaces) {
        const { vertices, faces, normals } = mesh;
        const count = vertices.length / 3;
        const vertexArr = new Array(count),
            normalArr = new Array(count);
        for (let i = 0, j = 0; j < count; i += 3, j++) {
            vertexArr[j] = { x: vertices[i], y: vertices[i + 1], z: vertices[i + 2] };
            normalArr[j] = { x: normals[i], y: normals[i + 1], z: normals[i + 2] };
        }
        const colorBuffer = mesh.colors.length ? updateMeshColors(mesh, limit) : null;
        const shape = viewer.addCustom({
            vertexArr,
            normalArr,
            faceArr: faces,
            color: colorBuffer || (mesh.level > 0 ? PLUS : MINUS),
            opacity,
            wireframe,
            hidden,
        });
        shapes.push({ shape, mesh, colorBuffer });
    }
    return shapes;
}

function applyViewAppearance(view, recolor = false) {
    const styleVal = $("style").value;
    const hidden = styleVal === "atoms";
    const opacity = Number($("opacity").value) / 100;
    const wireframe = $("wire").checked;
    const limit = Number($("map-limit").value);
    if (view.item?.atoms?.length) view.viewer.setStyle({}, styles[styleVal]);
    for (const entry of view.shapes) {
        const { shape, mesh } = entry;
        const spec = { opacity, wireframe, hidden };
        if (recolor && mesh.colors.length && limit > 0) {
            entry.colorBuffer = updateMeshColors(mesh, limit, entry.colorBuffer);
            spec.color = entry.colorBuffer;
        }
        shape.updateStyle(spec);
    }
    view.viewer.render();
}

export function updateAppearance({ recolor = false } = {}) {
    if (!views.length) return;
    pendingRecolor ||= recolor;
    if (appearanceFrame !== null) return;
    appearanceFrame = requestAnimationFrame(() => {
        const doRecolor = pendingRecolor;
        appearanceFrame = null;
        pendingRecolor = false;
        for (const view of views) applyViewAppearance(view, doRecolor);
    });
}

function paint(view, item, surfaces, index, fresh) {
    const viewer = view.viewer;
    const sameItem = !fresh && view.item === item;
    if (!sameItem) {
        // Both calls trigger show(). Do them before disposing the old attribute buffers.
        if (!fresh) {
            viewer.setBackgroundColor(stageColor());
            viewer.removeAllLabels().removeAllShapes().removeAllModels();
        }
        if (item.atoms.length) {
            viewer.addModel(xyz(item.atoms), "xyz", { keepH: true });
            viewer.setStyle({}, styles[$("style").value]);
            if (index === 0)
                viewer.setClickable({}, true, (a) => {
                    if (!measuring || picks.length === 4) picks = [];
                    measuring = true;
                    $("measure").setAttribute("aria-expanded", "true");
                    if (!picks.includes(a.index)) picks.push(a.index);
                    showPicks();
                });
        }
        view.shapes = addSurfaces(viewer, surfaces);
        view.item = item;
        view.surfaces = surfaces;
        viewer.render();
        return;
    }
    if (view.surfaces !== surfaces) {
        viewer.removeAllShapes();
        view.shapes = addSurfaces(viewer, surfaces);
        view.surfaces = surfaces;
        if (item.atoms.length) viewer.setStyle({}, styles[$("style").value]);
        viewer.render();
        return;
    }
    applyViewAppearance(view, false);
}

function reset(v, index) {
    const { items, meshes } = prevScene;
    v.setView([0, 0, 0, 0, 0, 0, 0, 1]);
    if (!items[index].atoms.length && meshes[index].length) {
        const points = [];
        for (const mesh of meshes[index]) {
            const pts = mesh.vertices;
            let low = [Infinity, Infinity, Infinity],
                high = [-Infinity, -Infinity, -Infinity];
            for (let i = 0; i < pts.length; i++) {
                low[i % 3] = Math.min(low[i % 3], pts[i]);
                high[i % 3] = Math.max(high[i % 3], pts[i]);
            }
            for (const [x, y, z] of [low, high]) points.push({ x, y, z, elem: "X" });
        }
        v.addModel().addAtoms(points);
        v.setStyle({}, {});
    }
    v.zoomTo();
    v.rotate(-42, "x").rotate(12, "y").rotate(9, "z");
    const target = index === 0 ? "a" : "b",
        host = $("canvas-" + target);
    const aspect = host.clientWidth / (host.clientHeight || 1);
    const extent = [0, 1, 2].map((i) => items[index].atoms.map((a) => a.r[i]));
    const span = norm(extent.map((row) => Math.max(...row) - Math.min(...row))) * BOHR;
    const factor = span <= 6 ? 1.95 : span < 9 ? 1.55 : 1.15;
    v.zoom(factor * Math.min(1, aspect * 1.15)).render();
}
function fit() {
    if (!prevScene) return;
    models.forEach(reset);
}
function spin(next) {
    rotation = next;
    $("rotate").setAttribute("aria-pressed", String(next));
    if (models.length) models[0].spin(next ? "y" : false, 0.38, true);
}
export async function display(scene, resetView = false) {
    cancelAppearanceFrame();
    const need = scene.items.length;
    const old = prevScene;
    if (!lib) lib = await import("../vendor/3dmol-3.0.0.js");
    const fresh = models.length !== need;
    if (fresh) {
        clearModels();
        resetView = true;
        for (let i = 0; i < need; i++) {
            const viewer = setup(i ? "b" : "a");
            models.push(viewer);
            views.push({ viewer, item: null, surfaces: null, shapes: [] });
        }
    }
    const token = ++displayToken;
    const isStale = () => token !== displayToken;
    if (old?.items[0] !== scene.items[0]) picks = [];
    prevScene = scene;
    for (let i = 0; i < views.length; i++) {
        if (i > 0) {
            await yieldFrame();
            if (isStale()) return;
        }
        const view = views[i];
        view.viewer.setViewChangeCallback(null);
        paint(view, scene.items[i], scene.meshes[i], i, fresh);
        if (resetView || old?.items[i] !== scene.items[i]) reset(view.viewer, i);
    }
    if (need === 2) {
        // Share orientation, not origins: centering a different molecule at A's origin can hide it.
        let updating = false;
        models.forEach((v, i) =>
            v.setViewChangeCallback(() => {
                if (updating) return;
                updating = true;
                try {
                    const target = models[1 - i];
                    if (target) target.setView([...target.getView().slice(0, 3), ...v.getView().slice(3)]);
                } finally {
                    updating = false;
                }
            }),
        );
    }
    showPicks();
    spin(rotation);
}
export function initViewer() {
    $("fit").onclick = fit;
    $("rotate").onclick = () => spin(!rotation);
    let manualContrast = false;
    // Repaint only the background. Preserve camera, measurements and computed grids.
    function setPaper(value) {
        $("stage").classList.toggle("paper", value);
        $("background").setAttribute("aria-pressed", String(value));
        const color = stageColor();
        for (const viewer of models) {
            viewer.setBackgroundColor(color);
            viewer.render();
        }
        window.dispatchEvent(new CustomEvent("wavelens-stage-change", { detail: { paper: value } }));
    }
    const followTheme = () => {
        if (manualContrast) return;
        setPaper(document.documentElement.dataset.theme === "light");
    };
    followTheme();
    window.addEventListener("zao-theme-change", followTheme);
    $("background").onclick = () => {
        manualContrast = true;
        setPaper(!$("stage").classList.contains("paper"));
    };
    $("measure").onclick = () => {
        measuring = !measuring;
        $("measure").setAttribute("aria-expanded", String(measuring));
        showPicks();
    };
    function setExpanded(next, { restoreFocus = false } = {}) {
        const expanded = Boolean(next);
        document.body.classList.toggle("expanded", expanded);
        setStageBackgroundInert(expanded);
        syncExpandButton(expanded);
        if (expanded) {
            if (!$("stage").contains(document.activeElement)) focusControl($("expand"));
        } else if (restoreFocus) {
            focusControl($("expand"));
        }
    }
    syncExpandButton(document.body.classList.contains("expanded"));
    $("expand").onclick = () => {
        const next = !document.body.classList.contains("expanded");
        setExpanded(next, { restoreFocus: !next });
    };
    document.addEventListener("keydown", (e) => {
        if (!document.body.classList.contains("expanded") || $("dialog").open) return;
        if (e.key === "Escape") {
            e.preventDefault();
            setExpanded(false, { restoreFocus: true });
            return;
        }
        if (e.key === "Tab") {
            const items = focusableIn($("stage"));
            if (!items.length) return;
            const active = document.activeElement;
            if (!$("stage").contains(active)) {
                e.preventDefault();
                focusControl($("expand")) || focusControl(items[0]);
            } else if (e.shiftKey && active === items[0]) {
                e.preventDefault();
                focusControl(items[items.length - 1]);
            } else if (!e.shiftKey && active === items[items.length - 1]) {
                e.preventDefault();
                focusControl(items[0]);
            }
        }
    });
    document.addEventListener("focusin", (e) => {
        if (!document.body.classList.contains("expanded") || $("dialog").open) return;
        if (!$("stage").contains(e.target)) focusControl($("expand"));
    });
}
function drawHeader(ctx, captionEl, x, maxWidth, fg) {
    const mainText = captionEl?.firstChild?.textContent || "";
    const subText = captionEl?.querySelector("small")?.textContent || "";
    ctx.fillStyle = fg;
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.font = "bold 15px system-ui";
    ctx.fillText(mainText, x + 16, 23, maxWidth);
    ctx.font = "13px monospace";
    ctx.fillText(subText, x + 16, 43, maxWidth);
}
function drawFooter(ctx, width, y, footerH, fg, rightText = "") {
    ctx.save();
    ctx.strokeStyle = fg;
    ctx.globalAlpha = 0.14;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(16, y + 0.5);
    ctx.lineTo(width - 16, y + 0.5);
    ctx.stroke();
    ctx.globalAlpha = 1;

    const midY = y + footerH / 2;
    let lx = 16;
    ctx.font = "12px monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const legend = $("legend");
    const scaleBar = legend?.querySelector(".scale");
    if (scaleBar) {
        const leftLabel = legend.children[0]?.textContent || "";
        const rightLabel = legend.children[2]?.textContent || "";
        ctx.fillStyle = fg;
        if (leftLabel) {
            ctx.fillText(leftLabel, lx, midY);
            lx += ctx.measureText(leftLabel).width + 8;
        }
        const barW = 96,
            barH = 10,
            barY = Math.round(midY - barH / 2);
        const grad = ctx.createLinearGradient(lx, 0, lx + barW, 0);
        grad.addColorStop(0, "#2b5ed6");
        grad.addColorStop(0.5, "#ffffff");
        grad.addColorStop(1, "#dd3720");
        ctx.fillStyle = grad;
        ctx.fillRect(lx, barY, barW, barH);
        ctx.strokeStyle = "rgba(128, 128, 128, 0.4)";
        ctx.strokeRect(lx + 0.5, barY + 0.5, barW - 1, barH - 1);
        lx += barW + 8;
        if (rightLabel) {
            ctx.fillStyle = fg;
            ctx.fillText(rightLabel, lx, midY);
            lx += ctx.measureText(rightLabel).width + 12;
        }
    } else if (legend) {
        for (const span of legend.children) {
            const dot = span.querySelector("b");
            if (dot) {
                ctx.fillStyle = dot.style.background || dot.style.backgroundColor || PLUS;
                ctx.beginPath();
                ctx.arc(lx + 4.5, midY, 4.5, 0, 2 * Math.PI);
                ctx.fill();
                lx += 14;
            }
            const text = span.textContent?.trim() || "";
            if (text) {
                ctx.fillStyle = fg;
                ctx.fillText(text, lx, midY);
                lx += ctx.measureText(text).width + 14;
            }
        }
    }
    const info = rightText || $("grid-info")?.textContent?.trim() || "";
    if (info) {
        ctx.fillStyle = fg;
        ctx.textAlign = "right";
        ctx.fillText(info, width - 16, midY, Math.max(80, width - lx - 24));
    }
    ctx.restore();
}
function canvasToBlob(canvas) {
    return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob)));
}
export async function savePicture(name) {
    const bg = stageColor();
    const fg = getComputedStyle($("stage")).color;
    const headerH = 56,
        footerH = 38;
    if (!$("slice-view").hidden) {
        const src = $("slice");
        const padX = 16;
        const canvas = node("canvas");
        canvas.width = Math.max(src.width + 2 * padX, 480);
        canvas.height = headerH + src.height + footerH;
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        drawHeader(ctx, $("caption-a"), 0, canvas.width - 32, fg);
        ctx.drawImage(src, Math.floor((canvas.width - src.width) / 2), headerH);
        const plane = $("plane")?.value || "";
        const layer = $("layer-value")?.textContent?.trim() || "";
        const gridInfo = $("grid-info")?.textContent?.trim() || "";
        const sliceRight = [plane && layer ? `${plane} ${layer}` : plane || layer, gridInfo].filter(Boolean).join("   ·   ");
        drawFooter(ctx, canvas.width, headerH + src.height, footerH, fg, sliceRight);
        const blob = await canvasToBlob(canvas);
        if (blob) download(name + ".png", blob);
        return;
    }
    if (!models.length) return notice(t("三维图尚不可用。", "3D view unavailable."));
    const images = await Promise.all(
        models.map(
            (v) =>
                new Promise((resolve, reject) => {
                    const img = new Image();
                    img.onload = () => resolve(img);
                    img.onerror = reject;
                    img.src = v.pngURI();
                }),
        ),
    );
    const canvas = node("canvas");
    const width = images.reduce((w, img) => w + img.width, 0);
    const bodyH = Math.max(...images.map((img) => img.height));
    const hasFooter = Boolean($("legend")?.childElementCount || $("grid-info")?.textContent?.trim());
    const foot = hasFooter ? footerH : 0;
    canvas.width = width;
    canvas.height = headerH + bodyH + foot;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    let x = 0;
    images.forEach((img, i) => {
        ctx.drawImage(img, x, headerH);
        drawHeader(ctx, $(i ? "caption-b" : "caption-a"), x, img.width - 32, fg);
        if (i > 0) {
            ctx.save();
            ctx.strokeStyle = fg;
            ctx.globalAlpha = 0.14;
            ctx.beginPath();
            ctx.moveTo(x + 0.5, 12);
            ctx.lineTo(x + 0.5, headerH + bodyH - 12);
            ctx.stroke();
            ctx.restore();
        }
        x += img.width;
    });
    if (hasFooter) drawFooter(ctx, canvas.width, headerH + bodyH, foot, fg);
    const blob = await canvasToBlob(canvas);
    if (blob) download(name + ".png", blob);
}
