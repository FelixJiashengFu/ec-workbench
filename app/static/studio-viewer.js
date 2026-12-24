// Offline viewers. Import the browser bundles only after an explicit request.
(() => {
  "use strict";
  const t = (zh, en) => document.documentElement.lang.startsWith("en") ? en : zh;

  function node(parent, tag, cls, text) {
    const element = document.createElement(tag);
    if (cls) element.className = cls;
    if (text) element.textContent = text;
    parent.append(element);
    return element;
  }

  function button(parent, label, action, primary = false) {
    const b = node(parent, "button", "btn btn-sm " + (primary ? "btn-primary" : "btn-secondary"), label);
    b.type = "button";
    b.addEventListener("click", action);
    return b;
  }

  function isFocusable(el) {
    if (!el || el.isConnected === false || el.disabled || el.hidden) return false;
    if (window.ZaoFocus && typeof window.ZaoFocus.isElementVisibleForFocus === "function") {
      return window.ZaoFocus.isElementVisibleForFocus(el);
    }
    return true;
  }

  function focusEl(el, opts) {
    if (!el || typeof el.focus !== "function") return false;
    if (window.ZaoFocus && typeof window.ZaoFocus.focusProgrammatic === "function") {
      return window.ZaoFocus.focusProgrammatic(el, opts);
    }
    if (!el.hasAttribute("tabindex") && el.tabIndex < 0) {
      el.setAttribute("tabindex", "-1");
    }
    try {
      el.focus(opts);
    } catch {
      el.focus();
    }
    return document.activeElement === el;
  }

  function modal(id, label, title) {
    const opener = document.activeElement;
    const dialog = node(document.body, "dialog", "sv-dialog");
    dialog.id = id;
    dialog.setAttribute("aria-labelledby", id + "-title");
    const bar = node(dialog, "div", "sv-bar");
    const heading = node(bar, "div");
    node(heading, "span", "eyebrow", label);
    node(heading, "h2", "", title).id = id + "-title";
    const closeBtn = button(bar, t("关闭", "Close"), () => dialog.close());
    const body = node(dialog, "div", "sv-body");
    const status = node(body, "div", "sv-status", t("正在加载…", "Loading…"));
    status.setAttribute("role", "status");
    const footer = node(dialog, "div", "sv-bar sv-footer");
    const controller = new AbortController();
    dialog.addEventListener("close", () => {
      controller.abort();
      dialog.remove();
      const active = document.activeElement;
      if (
        opener &&
        opener !== document.body &&
        opener.isConnected &&
        !opener.disabled &&
        typeof opener.focus === "function" &&
        (!active || active === document.body || active === document.documentElement || !active.isConnected)
      ) {
        opener.focus();
      }
    }, { once: true });
    dialog.showModal();
    return { dialog, body, status, footer, closeBtn, signal: controller.signal };
  }

  async function draw({ smiles = "", name = "", referenceImage = null, onApply }) {
    const validReference = typeof referenceImage === "string" && referenceImage.startsWith("data:image/png;base64,")
      ? referenceImage
      : null;
    const { dialog, body, status, footer, signal } = modal(
      "sv-draw", "OpenChemLib", t("绘制与编辑分子", "Draw or edit a molecule"),
    );
    if (validReference) dialog.classList.add("sv-dialog-wide");
    const nameRow = node(body, "div", "sv-controls");
    const nameInput = node(nameRow, "input", "input-text");
    nameInput.type = "text";
    nameInput.maxLength = 128;
    nameInput.autocomplete = "off";
    nameInput.setAttribute("aria-label", t("分子名称", "Molecule name"));
    nameInput.placeholder = t("分子名称（可选）", "Molecule name (optional)");
    nameInput.value = name;
    const field = node(body, "div", "sv-controls");
    const draft = node(field, "input", "input-text");
    draft.setAttribute("aria-label", "SMILES");
    draft.autocomplete = "off";
    draft.spellcheck = false;
    draft.placeholder = t("输入 SMILES 或在下方画图", "Enter SMILES or draw below");
    draft.value = smiles;
    draft.disabled = true;
    let panel;
    if (validReference) {
      const workspace = node(body, "div", "sv-draw-workspace has-reference");
      const refPane = node(workspace, "div", "sv-reference-pane");
      const refHead = node(refPane, "div", "sv-reference-head");
      const refTitle = node(refHead, "span", "", t("原图参考", "Original crop"));
      refTitle.id = "sv-reference-title";
      let zoomed = false;
      const zoomBtn = button(refHead, t("放大", "Zoom"), () => toggleZoom());
      zoomBtn.classList.add("sv-reference-zoom");
      zoomBtn.setAttribute("aria-pressed", "false");
      const refViewport = node(refPane, "div", "sv-reference-viewport");
      refViewport.tabIndex = 0;
      refViewport.setAttribute("role", "region");
      refViewport.setAttribute("aria-labelledby", "sv-reference-title");
      function toggleZoom() {
        zoomed = !zoomed;
        refPane.classList.toggle("is-zoomed", zoomed);
        zoomBtn.setAttribute("aria-pressed", String(zoomed));
        if (!zoomed) {
          refViewport.scrollTop = 0;
          refViewport.scrollLeft = 0;
        }
      }
      const refImg = node(refViewport, "img", "sv-reference-img");
      refImg.src = validReference;
      refImg.alt = t("原始结构裁剪图", "Original structure crop");
      refImg.addEventListener("click", toggleZoom);
      panel = node(workspace, "div", "sv-sketch");
    } else {
      panel = node(body, "div", "sv-sketch");
    }
    node(body, "div", "sv-note", t(
      "选择左侧工具，在画布上点击或拖动绘制。输入 SMILES 后自动更新画布，也可按回车立即载入。请核对电荷和立体化学。",
      "Choose a tool and click or drag on the canvas. Typed SMILES updates the canvas automatically, or press Enter to load immediately. Check charges and stereochemistry.",
    ));
    let editor, Molecule;
    try {
      const ocl = await import("/static/vendor/openchemlib-9.26.0.js");
      if (!dialog.open) return;
      Molecule = ocl.Molecule;
      editor = new ocl.CanvasEditor(panel);
    } catch {
      status.textContent = t("无法加载本机结构编辑器。", "Could not load the local structure editor.");
      return;
    }
    const SMILES_DEBOUNCE_MS = 320;
    let loadTimer = null;
    function clearLoadTimer() {
      if (loadTimer != null) {
        clearTimeout(loadTimer);
        loadTimer = null;
      }
    }
    signal.addEventListener("abort", () => {
      clearLoadTimer();
      editor.destroy();
    }, { once: true });
    const canvases = panel.firstElementChild?.shadowRoot?.querySelectorAll("canvas");
    canvases?.[0]?.setAttribute("aria-label", t("绘图工具", "Drawing tools"));
    canvases?.[1]?.setAttribute("aria-label", t("分子画布", "Molecule drawing canvas"));

    const load = button(field, t("载入", "Load"), () => loadDraft());
    button(footer, t("还原", "Reset"), () => {
      clearLoadTimer();
      nameInput.value = name;
      draft.value = smiles;
      loadDraft();
    });
    const apply = button(footer, t("使用此结构", "Use structure"), () => {
      if (!apply.disabled && !dirty) {
        dialog.close();
        onApply(draft.value, nameInput.value.trim());
      }
    }, true);

    function setDisabled(el, disabled, opts) {
      if (window.ZaoFocus && typeof window.ZaoFocus.setControlDisabled === "function") {
        return window.ZaoFocus.setControlDisabled(el, disabled, opts);
      }
      if (el) el.disabled = Boolean(disabled);
      return false;
    }

    let dirty = false;
    let lastValidSmiles = "";
    function pending(value, { deferLoad = false } = {}) {
      dirty = value;
      // Keep the canvas interactive while typed SMILES is debouncing or invalid.
      setDisabled(apply, true, { fallbacks: [draft], container: dialog });
      if (!deferLoad) {
        setDisabled(load, !value, { fallbacks: [apply, draft], container: dialog });
      }
    }

    function syncDrawing(original) {
      if (dirty || !dialog.open) return;
      const mol = editor.getMolecule();
      setDisabled(apply, true, { fallbacks: [draft], container: dialog });
      if (!mol.getAllAtoms()) {
        lastValidSmiles = "";
        draft.value = "";
        status.textContent = "";
        return;
      }
      try {
        mol.validate();
        const result = mol.toIsomericSmiles();
        if (!result || mol.isFragment()) throw new Error();
        lastValidSmiles = original || result;
        draft.value = lastValidSmiles;
        status.textContent = "";
        apply.disabled = false;
      } catch {
        if (lastValidSmiles) draft.value = lastValidSmiles;
        status.textContent = t("请检查原子价态、立体化学和未完成的结构。", "Check valence, stereochemistry and incomplete structures.");
      }
    }

    function loadDraft() {
      clearLoadTimer();
      if (!dialog.open) return;
      const text = draft.value.trim();
      try {
        if (text.length > 2048 || /[\s,]/.test(text)) throw new Error();
        const mol = text ? Molecule.fromSmiles(text) : new Molecule(0, 0);
        if (text && !mol.getAllAtoms()) throw new Error();
        editor.setMolecule(mol);
        pending(false, { deferLoad: true });
        syncDrawing(text);
        setDisabled(load, true, { fallbacks: [apply, draft], container: dialog });
      } catch {
        pending(true);
        status.textContent = t("无法绘制该 SMILES。请检查或清空后重新载入。", "Cannot draw this SMILES. Correct or clear it, then load again.");
      }
    }

    draft.disabled = false;
    draft.addEventListener("input", () => {
      clearLoadTimer();
      pending(true);
      status.textContent = t("正在同步结构…", "Syncing structure…");
      loadTimer = setTimeout(() => {
        loadTimer = null;
        loadDraft();
      }, SMILES_DEBOUNCE_MS);
    });
    draft.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.isComposing) loadDraft();
    });
    editor.setOnChangeListener(({ type, isUserEvent }) => {
      if (type === "molecule" && isUserEvent) {
        clearLoadTimer();
        if (dirty) {
          dirty = false;
          setDisabled(load, true, { fallbacks: [apply, draft], container: dialog });
        }
        syncDrawing();
      }
    });
    loadDraft();
  }

  function downloadSdf(name, data) {
    const title = String(name || "Molecule").replace(/[\r\n$\x00-\x1f]+/g, " ").slice(0, 80);
    const content = data.conformers.map((conf, i) => {
      const block = conf.molblock.replace(/^[^\n]*/, () => title + " " + (i + 1)).trimEnd();
      return block + "\n>  <ForceField>\n" + data.method + "\n\n>  <Energy_kcal_mol>\n" +
        conf.energy + "\n\n>  <RelativeEnergy_kcal_mol>\n" + conf.relative_energy +
        "\n\n>  <Converged>\n" + Number(conf.converged) + "\n\n$$$$\n";
    }).join("");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([content], { type: "chemical/x-mdl-sdfile" }));
    link.download = "zao-conformers.sdf";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  }

  const CONFORMER_CACHE_LIMIT = 16;
  const DEFAULT_CONFORMER_COUNT = 4;
  const conformerCache = new Map();

  function conformerCacheKey(canonical, smiles, count) {
    const id = (typeof canonical === "string" && canonical.trim()) ||
      (typeof smiles === "string" && smiles.trim()) || "";
    return id + "\0" + count;
  }

  function getCachedConformers(key) {
    if (!conformerCache.has(key)) return null;
    const value = conformerCache.get(key);
    conformerCache.delete(key);
    conformerCache.set(key, value);
    return value;
  }

  function setCachedConformers(key, value) {
    if (conformerCache.has(key)) conformerCache.delete(key);
    conformerCache.set(key, value);
    while (conformerCache.size > CONFORMER_CACHE_LIMIT) {
      const oldest = conformerCache.keys().next().value;
      conformerCache.delete(oldest);
    }
  }

  function conformerLabel(c, i, total) {
    return t("构象 ", "Conformer ") + (i + 1) + " / " + total +
      " · ΔE " + c.relative_energy.toFixed(2) + " kcal/mol" +
      (c.converged ? "" : t(" · 未收敛", " · Unconverged"));
  }

  function select(parent, label, options) {
    const list = node(parent, "select", "input-select input-sm");
    list.setAttribute("aria-label", label);
    for (const [value, text] of options) list.add(new Option(text, value));
    return list;
  }

  function distanceControls(parent, viewer) {
    const box = node(parent, "div", "sv-controls sv-distance");
    node(box, "span", "", t("原子间距", "Distance"));
    const atoms = viewer.selectedAtoms({});
    const choices = [["", "—"], ...atoms.map((atom, i) => [String(i), atom.elem + (i + 1)])];
    const a = select(box, t("原子 A", "Atom A"), choices);
    const b = select(box, t("原子 B", "Atom B"), choices);
    const result = node(box, "output");
    function measure() {
      viewer.removeAllLabels();
      viewer.removeAllShapes();
      const selected = [a.value, b.value].filter((v) => v !== "");
      const current = viewer.selectedAtoms({});
      const [p, q] = selected.map((i) => current[i]);
      for (const i of new Set(selected)) {
        viewer.addLabel(choices[Number(i) + 1][1], {
          position: current[i], fontSize: 12, backgroundColor: "#183353", fontColor: "white",
        });
      }
      result.textContent = "";
      if (p && q && p !== q) {
        const d = Math.hypot(p.x - q.x, p.y - q.y, p.z - q.z);
        result.textContent = d.toFixed(3) + " Å";
        viewer.addCylinder({ start: p, end: q, color: "#df5828", radius: 0.035 });
      }
      viewer.render();
    }
    function clear() {
      a.value = "";
      b.value = "";
      measure();
    }
    button(box, t("清除", "Clear"), clear);
    a.onchange = b.onchange = measure;
    return {
      measure,
      clear,
      pick(atom) {
        if (a.value && b.value) a.value = b.value = "";
        (a.value ? b : a).value = String(atom.index);
        measure();
      },
    };
  }

  function render3D(viewer, body, controls, initialData, energy, { count, onCountChange }) {
    let data = initialData;
    const list = select(controls, t("构象", "Conformer"), []);
    const countSelect = select(controls, t("构象数量", "Conformer count"), [
      ["1", t("1 个构象", "1 conformer")],
      ["4", t("4 个构象", "4 conformers")],
      ["8", t("8 个构象", "8 conformers")],
    ]);
    countSelect.value = String(count);
    countSelect.onchange = () => {
      if (onCountChange) onCountChange(Number(countSelect.value));
    };
    const style = select(controls, t("显示样式", "Style"), [
      ["ball", t("球棍", "Ball and stick")], ["stick", t("棍状", "Sticks")],
      ["space", t("空间填充", "Space filling")],
    ]);
    let initialView = null;
    button(controls, t("重置视角", "Reset view"), () => {
      if (initialView) viewer.setView(initialView.slice());
      else viewer.zoomTo();
      viewer.render();
    });
    let distances;
    function populateList() {
      list.replaceChildren();
      data.conformers.forEach((c, i) => {
        list.add(new Option(conformerLabel(c, i, data.conformers.length), String(i)));
      });
      list.value = "0";
    }
    function updateStyle() {
      const spec = {
        ball: { stick: { radius: 0.13 }, sphere: { scale: 0.27 } },
        stick: { stick: { radius: 0.2 } },
        space: { sphere: { scale: 1 } },
      };
      viewer.setStyle({}, spec[style.value]);
      viewer.render();
    }
    style.onchange = updateStyle;
    function show() {
      const c = data.conformers[Number(list.value)];
      if (!c) return;
      const savedView = initialView ? viewer.getView().slice() : null;
      energy.textContent = data.method + "   E " + c.energy.toFixed(2) + "   ΔE " +
        c.relative_energy.toFixed(2) + " kcal/mol" + (c.converged ? "" : t(" · 未收敛", " · Unconverged"));
      // Clear overlays while the previous model still exists. GLViewer.clear()
      // redraws an empty framebuffer before the replacement is installed.
      viewer.removeAllLabels().removeAllShapes().removeAllModels();
      viewer.addModel(c.molblock, "sdf", { keepH: true });
      distances ||= distanceControls(body, viewer);
      viewer.setClickable({}, true, distances.pick);
      updateStyle();
      if (savedView) {
        viewer.setView(savedView);
      } else {
        viewer.zoomTo();
        initialView = viewer.getView().slice();
      }
      distances.measure();
    }
    list.onchange = show;
    populateList();
    show();
    return {
      selected: () => Number(list.value),
      update(nextData, nextCount) {
        data = nextData;
        if (nextCount != null) countSelect.value = String(nextCount);
        populateList();
        show();
      },
      setCountValue(nextCount) {
        countSelect.value = String(nextCount);
      },
      step(delta) {
        const total = data.conformers.length;
        if (total <= 1) return;
        const current = Number(list.value);
        const next = Math.max(0, Math.min(total - 1, current + delta));
        if (next === current) return;
        list.value = String(next);
        show();
      },
    };
  }

  async function open3D({ name, smiles, canonical, onQuantum }) {
    const { dialog, body, status, footer, closeBtn, signal } = modal(
      "sv-conformers", "3Dmol.js · ETKDGv3", name || t("三维构象", "3D conformers"),
    );
    const bundlePromise = import("/static/vendor/3dmol-3.0.0.js").catch(() => null);
    let currentData = null;
    let currentCount = DEFAULT_CONFORMER_COUNT;
    let viewerApi = null;
    let mounted = false;
    let activeController = null;
    let requestSeq = 0;

    function abortActiveRequest() {
      if (activeController) {
        activeController.abort();
        activeController = null;
      }
    }
    signal.addEventListener("abort", abortActiveRequest, { once: true });

    function guardStatusFocus() {
      const active = document.activeElement;
      if (!active || active === status || !status.contains(active)) return null;
      const stage = body.querySelector(".sv-stage");
      for (const candidate of [stage, closeBtn, dialog]) {
        if (candidate && isFocusable(candidate) && focusEl(candidate)) {
          return candidate;
        }
      }
      return null;
    }

    function setStatusMessage(text) {
      const moved = guardStatusFocus();
      status.replaceChildren();
      status.textContent = text;
      return moved;
    }

    function setLoadedStatus(data) {
      return setStatusMessage(data.unspecified_stereo
        ? t("存在未指定的立体化学。三维坐标仅代表一种可能的构型。", "Unspecified stereochemistry. Coordinates represent one possible configuration.")
        : "");
    }

    function showErrorStatus(error, failedCount) {
      guardStatusFocus();
      status.replaceChildren();
      const message = typeof error?.userMessage === "string"
        ? error.userMessage
        : t("本机计算服务暂不可用。", "Local calculation service unavailable.");
      const retryable = error?.retryable === true;
      if (!retryable) {
        status.textContent = message;
        return null;
      }
      node(status, "span", "", message);
      const actions = node(status, "span", "sv-status-actions");
      const retryBtn = button(actions, t("重试", "Retry"), () => {
        void loadCount(failedCount);
      });
      if (failedCount > 1) {
        button(actions, t("尝试 1 个构象", "Try 1 conformer"), () => {
          void loadCount(1);
        });
      }
      return retryBtn;
    }

    async function fetchConformers(count, reqSignal) {
      const key = conformerCacheKey(canonical, smiles, count);
      const cached = getCachedConformers(key);
      if (cached) return cached;
      let response;
      try {
        response = await fetch("/api/studio/conformers", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles, count }),
          signal: reqSignal,
        });
      } catch (err) {
        if (err?.name === "AbortError" || reqSignal.aborted) throw err;
        throw Object.assign(new Error("Network error"), {
          userMessage: t("本机计算服务暂不可用。", "Local calculation service unavailable."),
          retryable: true,
        });
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || !payload.conformers?.length) {
        const message = typeof payload.detail === "string" ? payload.detail :
          t("该结构无法生成三维构象。", "Could not generate conformers for this structure.");
        const retryable = response.status === 429 || response.status === 408;
        throw Object.assign(new Error(message), {
          userMessage: message,
          httpStatus: response.status,
          retryable,
        });
      }
      setCachedConformers(key, payload);
      return payload;
    }

    function mountViewer(data, lib, count) {
      mounted = true;
      currentData = data;
      currentCount = count;
      const moved = setLoadedStatus(data);
      const controls = node(body, "div", "sv-controls");
      const stage = node(body, "div", "sv-stage");
      const energy = node(footer, "output", "sv-energy");
      button(footer, t("导出全部构象 SDF", "Export all as SDF"), () => downloadSdf(name, currentData), true);
      try {
        if (!lib) throw new Error();
        const background = () => getComputedStyle(stage).getPropertyValue("--viewer-bg").trim();
        const viewer = lib.createViewer(stage, { backgroundColor: background() });
        for (const canvas of stage.querySelectorAll("canvas")) {
          canvas.setAttribute("aria-hidden", "true");
          canvas.setAttribute("tabindex", "-1");
          if (canvas.getAttribute("id") === "undefined") canvas.removeAttribute("id");
        }
        window.addEventListener("zao-theme-change", () => {
          viewer.setBackgroundColor(background());
          viewer.render();
        }, { signal });
        const observer = new ResizeObserver(() => { if (dialog.open) viewer.resize(); });
        observer.observe(stage);
        signal.addEventListener("abort", () => {
          observer.disconnect();
          viewer.destroy();
        }, { once: true });
        viewerApi = render3D(viewer, body, controls, data, energy, {
          count,
          onCountChange: (nextCount) => {
            void loadCount(nextCount);
          },
        });
        if (onQuantum) {
          button(footer, t("用此构象计算波函数", "Use this conformer in WaveLens"), () => {
            onQuantum({ ...currentData, selected: viewerApi.selected() });
          });
        }
        stage.tabIndex = 0;
        stage.setAttribute("role", "application");
        stage.setAttribute("aria-roledescription", t("三维分子模型查看器", "3D molecular viewer"));
        const hint = node(body, "div", "sv-note", t(
          "拖动或用方向键旋转，滚轮或 + / − 缩放，[ / ] 切换构象。点击两个原子测距。相对能量仅在本组内比较。",
          "Drag or use arrow keys to rotate. Scroll or press + / − to zoom, [ / ] to switch conformers. Select two atoms to measure. Compare ΔE within this set only.",
        ));
        hint.id = "sv-hint";
        stage.setAttribute("aria-describedby", hint.id);
        stage.setAttribute("aria-label", t("三维分子模型", "3D molecular model"));
        stage.addEventListener("keydown", (event) => {
          const rotation = { ArrowLeft: [-10, "y"], ArrowRight: [10, "y"], ArrowUp: [-10, "x"], ArrowDown: [10, "x"] };
          if (rotation[event.key]) viewer.rotate(...rotation[event.key]);
          else if (event.key === "+" || event.key === "=") viewer.zoom(1.15);
          else if (event.key === "-") viewer.zoom(1 / 1.15);
          else if (event.key === "[") viewerApi.step(-1);
          else if (event.key === "]") viewerApi.step(1);
          else return;
          event.preventDefault();
        });
      } catch {
        stage.remove();
        controls.remove();
        setStatusMessage(t(
          "当前浏览器无法显示 WebGL 三维图。可下载 SDF 查看坐标和能量。",
          "WebGL preview unavailable. Download the SDF for coordinates and energies.",
        ));
      }
      return moved;
    }

    function focusFirstAvailable(candidates) {
      for (const candidate of candidates) {
        if (candidate && isFocusable(candidate) && focusEl(candidate)) {
          return true;
        }
      }
      return false;
    }

    async function loadCount(count) {
      const seq = ++requestSeq;
      abortActiveRequest();
      const reqController = new AbortController();
      activeController = reqController;
      const activeBefore = document.activeElement;
      const initiatedFromStatus = Boolean(activeBefore && activeBefore !== status && status.contains(activeBefore));
      let handoffEl = null;
      if (viewerApi) viewerApi.setCountValue(count);
      const cacheHit = conformerCache.has(conformerCacheKey(canonical, smiles, count));
      if (!cacheHit) {
        handoffEl = setStatusMessage(t("正在本机生成并优化构象…", "Generating and optimizing conformers locally…"));
      }
      try {
        const conformers = fetchConformers(count, reqController.signal);
        let data, lib;
        if (!mounted) {
          [data, lib] = await Promise.all([conformers, bundlePromise]);
        } else {
          data = await conformers;
        }
        if (seq !== requestSeq || !dialog.open) return;
        if (activeController === reqController) activeController = null;
        if (!mounted) {
          handoffEl = mountViewer(data, lib, count) || handoffEl;
        } else {
          currentData = data;
          currentCount = count;
          handoffEl = setLoadedStatus(data) || handoffEl;
          viewerApi.update(data, count);
        }
        if (initiatedFromStatus) {
          const activeNow = document.activeElement;
          const activeIsBody = !activeNow || activeNow === document.body || activeNow === document.documentElement;
          const stillOnHandoff = Boolean(handoffEl && activeNow === handoffEl);
          if (activeIsBody || stillOnHandoff) {
            focusFirstAvailable([
              body.querySelector(".sv-stage"),
              footer.querySelector("button:not([disabled])"),
              closeBtn,
              dialog,
            ]);
          }
        }
      } catch (error) {
        if (seq !== requestSeq || !dialog.open || reqController.signal.aborted) return;
        if (activeController === reqController) activeController = null;
        if (viewerApi) viewerApi.setCountValue(currentCount);
        const retryBtn = showErrorStatus(error, count);
        if (initiatedFromStatus) {
          const activeNow = document.activeElement;
          const activeIsBody = !activeNow || activeNow === document.body || activeNow === document.documentElement;
          const stillOnHandoff = Boolean(handoffEl && activeNow === handoffEl);
          if (activeIsBody || stillOnHandoff) {
            if (retryBtn && isFocusable(retryBtn)) {
              focusEl(retryBtn);
            } else if (activeIsBody) {
              focusFirstAvailable([body.querySelector(".sv-stage"), closeBtn, dialog]);
            }
          }
        }
      }
    }

    await loadCount(DEFAULT_CONFORMER_COUNT);
  }

  window.StudioViewer = { draw, open3D };
})();
