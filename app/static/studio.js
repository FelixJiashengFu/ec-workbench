(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const english = document.documentElement.lang === "en";
  const t = (zh, en) => english ? en : zh;
  const num = (n, digits = 2) => Number.isFinite(n) ? n.toFixed(digits) : "—";
  const embedded = parent !== window;
  const state = {
    items: [], rows: [], visible: [], picked: new Set(), active: 0, ref: null, smarts: "",
    library: "", demo: false, sort: "index", direction: 1, busy: false,
  };
  const axes = {mw:"MW",logp:"cLogP",qed:"QED",tpsa:"TPSA",fsp3:"Fsp³",rotors:t("可旋转键","Rotors"),
    heavy_atoms:t("重原子","Heavy atoms"),similarity:"Tanimoto",cosine:"ZAO cos"};
  const quantumAxes = {qm_gap:"Δε / eV",qm_homo:"HOMO / eV",qm_lumo:"LUMO / eV"};
  function syncQuantumAxes() {
    const available = state.rows.some(row=>Number.isFinite(row.qm_gap));
    for (const [key,label] of Object.entries(quantumAxes)) {
      if (available) axes[key]=label;
      else delete axes[key];
    }
    for(const id of ["axis-x","axis-y"]) {
      const el=$(id);
      for(const key of Object.keys(quantumAxes)) {
        const opt=el.querySelector('option[value="'+key+'"]');
        if(available && !opt) el.add(new Option(axes[key],key));
        if(!available && opt) {
          if (el.value===key) el.value=id==="axis-x"?"mw":"logp";
          opt.remove();
        }
      }
    }
  }
  const fp = fetch("/static/space.wasm").then(r => r.arrayBuffer()).then(b => WebAssembly.instantiate(b))
    .then(({instance}) => instance.exports).catch(() => null);
  let wasm;
  let sourceTask = null;
  const svgCache = new Map();
  let drawController = null;
  let drawKey = "";
  let drawSeq = 0;
  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  function action(text, run) {
    const button = node("button",text);
    button.type = "button";
    button.onclick = run;
    return button;
  }
  function status(text = "", error = false) {
    const slot = $("source").open ? $("source-status") : $("status");
    slot.textContent = text;
    slot.classList.toggle("error",error);
  }
  async function task(work) {
    if (state.busy) return;
    state.busy = true;
    const controller = new AbortController();
    if ($("source").open) sourceTask = controller;
    $("studio").setAttribute("aria-busy","true");
    status(t("正在处理…","Working…"));
    try { await work(); }
    catch (e) { status(controller.signal.aborted ? "" : e.message || String(e), !controller.signal.aborted); }
    finally {
      sourceTask = null;
      state.busy = false;
      $("studio").setAttribute("aria-busy","false");
    }
  }
  async function request(path, body, headers = {}, binary = false) {
    const config = {cache:"no-store",signal:sourceTask?.signal};
    if (body != null) {
      config.method = "POST";
      config.body = body instanceof FormData ? body : JSON.stringify(body);
      config.headers = body instanceof FormData ? headers : {"Content-Type":"application/json", ...headers};
    }
    const resp = await fetch("/api/" + path, config);
    if (!resp.ok) {
      const error = (await resp.json().catch(() => ({}))).detail;
      throw new Error(typeof error === "string" ? error : error?.[0]?.msg || "HTTP " + resp.status);
    }
    return binary ? resp.blob() : resp.json();
  }

  // The Rust module only receives active bit indices, never structures or identifiers.
  function setPool(rows) {
    if (!wasm || !wasm.reset(rows.length)) return;
    rows.forEach((r, i) => { if (r.valid) r.bits.forEach(b => wasm.mark(i,b)); });
  }
  function reference(index) {
    state.ref = index;
    setPool(state.rows);
    for (const row of state.rows) {
      if (wasm) row.similarity = row.valid && index != null ? wasm.similarity(index,row.index) : null;
      row.gap = null;
    }
    if (state.library) {
      const candidates = state.rows.filter(r => r.valid && r.index !== index && Number.isFinite(r.similarity));
      // Shared ranks for ties. Restrict both rankings to the same eligible candidates.
      for (const r of candidates) {
        const rank = key => 1 + candidates.filter(x => x[key] > r[key]).length;
        r.gap = Math.abs(rank("cosine") - rank("similarity"));
      }
    }
  }
  function resetFilters() {
    ["unique","passes","clean","matches"].forEach(id => $(id).checked = false);
    $("find").value = "";
    $("qed").value = 0;
    state.sort = "index";
    state.direction = 1;
  }
  function normalizeMolecules(items, offset = 0) {
    return items.map((m,i) => {
      if (!m || typeof m.smiles !== "string") throw new Error(t("缺少 SMILES。","Missing SMILES."));
      return {name:String(m.name || "Mol_" + (offset + i + 1)).replace(/[\r\n\t]/g," "),smiles:m.smiles.trim()};
    });
  }
  function reindexAndDedupe(rows) {
    const first = new Map();
    rows.forEach((r, i) => {
      r.index = i;
      if (!r.valid) return;
      r.duplicate_of = first.has(r.canonical) ? first.get(r.canonical) : null;
      if (!first.has(r.canonical)) first.set(r.canonical, i);
    });
  }
  async function analyze(items, {pattern = "", library = "", demo = false, ref = 0, active = 0, warning = "", rescanOnly = false} = {}) {
    if (!items.length || items.length > 200) throw new Error(t("请提供 1 至 200 个分子。","Provide 1–200 molecules."));
    const molecules = normalizeMolecules(items);
    wasm = await fp;
    const {rows} = await request("studio/analyze", {molecules,smarts:pattern || null, draw:false, fingerprints:true,
      query:!wasm && library ? molecules[0].smiles : null});
    if (rows.length !== items.length) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
    sourceTask?.signal.throwIfAborted();
    if (library && !rows[0]?.valid)
      throw new Error(t("原参照分子无法解析，请换一个库内行号。","Cannot parse the original reference. Choose a different library row."));
    if ($("source").open) $("source").close();
    state.items = items.map((m,i) => ({...m,...molecules[i]}));
    state.rows = rows.map((r,i) => ({...r,cosine:library ? items[i].cosine : null,source:items[i].source || "",
      id:items[i].id || "",library_index:library ? items[i].index : null}));
    Object.assign(state,{library,demo,active,smarts:pattern});
    syncQuantumAxes();
    if (!rescanOnly) { state.picked.clear(); resetFilters(); }
    $("smarts").value = pattern;
    $("matches").disabled = !pattern;
    $("matches").checked = !!pattern;
    $("studio").classList.toggle("comparing",!!library);
    reference(rows[ref]?.valid ? ref : rows.find(r => r.valid)?.index ?? null);
    for (const id of ["axis-x","axis-y"]) {
      const opts = Object.entries(axes).filter(([k]) => (k !== "cosine" || library) && (k !== "similarity" || wasm || library));
      const current = $(id).value;
      $(id).replaceChildren(...opts.map(([k,label]) => new Option(label,k)));
      $(id).value = rescanOnly && current ? current : library ? (id === "axis-x" ? "similarity" : "cosine")
        : current && current !== "cosine" && current !== "similarity" ? current : id === "axis-x" ? "mw" : "logp";
    }
    $("context").textContent = library ? "ZAO · " + library + " · " + t("仅对照以下近邻","Ranks within this set")
      : demo ? t("示例数据 · 导入或绘图后将替换示例","Demo · Import or draw to replace this example")
      : t("本机分析 · 手性 Morgan 指纹 · 半径 2 / 2048 位","Local · Chiral Morgan · Radius 2 / 2048 bits");
    status(warning || (wasm ? "" : t("无法加载 WebAssembly，多样性挑选已停用。","WebAssembly unavailable. Diversity picking disabled.")),!wasm || !!warning);
    render();
  }
  async function add(items, warning = "") {
    sourceTask?.signal.throwIfAborted();
    if (!items.length) throw new Error(t("未读到分子。","No molecules found."));
    if (state.library && !confirm(t("添加新结构会退出近邻对照，是否继续？","Leave neighbor comparison and start a new batch?"))) {
      status(); return;
    }
    if (state.demo || state.library || !state.rows.length) return analyze(items, {active:0, warning});
    if (state.items.length + items.length > 200) throw new Error(t("请提供 1 至 200 个分子。","Provide 1–200 molecules."));
    const molecules = normalizeMolecules(items, state.items.length);
    wasm = await fp;
    const {rows} = await request("studio/analyze", {molecules, smarts:null, draw:false, fingerprints:true, query:null});
    if (rows.length !== items.length) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
    sourceTask?.signal.throwIfAborted();
    if ($("source").open) $("source").close();
    const active = state.items.length;
    const addedItems = items.map((m,i) => ({...m,...molecules[i]}));
    const addedRows = rows.map((r,i) => ({...r,cosine:null,source:items[i].source || "",id:items[i].id || "",library_index:null}));
    if (state.smarts) {
      for (const r of state.rows) { r.match = null; r.matched_atoms = []; }
      state.smarts = "";
      $("smarts").value = "";
      $("matches").disabled = true;
      $("matches").checked = false;
    }
    state.items = state.items.concat(addedItems);
    state.rows = state.rows.concat(addedRows);
    reindexAndDedupe(state.rows);
    state.active = active;
    state.picked.clear();
    resetFilters();
    reference(state.rows[state.ref]?.valid ? state.ref : state.rows.find(r => r.valid)?.index ?? null);
    status(warning || (wasm ? "" : t("无法加载 WebAssembly，多样性挑选已停用。","WebAssembly unavailable. Diversity picking disabled.")),!wasm || !!warning);
    render();
  }
  function tags(r) {
    if (!r.valid) return [t("无效","Invalid")];
    return [r.duplicate_of != null ? t("重复","Duplicate") + " #" + (r.duplicate_of + 1) : "",
      r.alerts.length ? "PAINS" : "", r.unspecified_stereo ? t("手性待定","Stereo?") : "",
      r.lipinski_violations ? "Ro5 ×" + r.lipinski_violations : ""].filter(Boolean);
  }
  function visibleRows() {
    const text = $("find").value.trim().toLowerCase();
    const min = Math.max(0,Math.min(1,Number($("qed").value)));
    const rows = state.rows.filter(r => {
      if (text && ![r.name,r.smiles,r.canonical,r.inchikey,r.formula,r.id].some(s => s?.toLowerCase().includes(text))) return false;
      if ($("matches").checked && !r.match) return false;
      if ($("unique").checked && r.duplicate_of != null) return false;
      if ($("passes").checked && (!r.valid || r.lipinski_violations)) return false;
      if ($("clean").checked && (!r.valid || r.alerts.length)) return false;
      return min === 0 || (r.valid && r.qed >= min);
    });
    const key = state.sort;
    return rows.sort((a,b) => {
      if (a[key] == null || b[key] == null) return Number(a[key] == null) - Number(b[key] == null);
      const diff = key === "name" ? a.name.localeCompare(b.name) : a[key] - b[key];
      return diff * state.direction || a.index - b.index;
    });
  }
  function selected() { return state.visible.filter(r => r.valid && state.picked.has(r.index)); }
  function updateSelection() {
    const count = selected().length;
    const total = state.visible.filter(r => r.valid).length;
    $("all").disabled = !total;
    $("all").checked = total > 0 && total === count;
    $("all").indeterminate = count > 0 && count < total;
    $("selected").textContent = t("已选 ","Selected ") + count + " / " + total;
    $("download").disabled = $("send").disabled = $("none").disabled = !count;
    $("quantum-batch").disabled = !count || count>12;
    $("quantum-batch").title = t("勾选 1–12 个分子 · PySCF","Select 1–12 molecules · PySCF");
    $("pick").disabled = !wasm || !total;
    $("rows").querySelectorAll("input").forEach(el => { el.checked = state.picked.has(+el.value); });
    plot();
  }
  function focus(index, scroll = false) {
    state.active = index;
    for (const el of $("rows").children) el.classList.toggle("active",+el.dataset.index === index);
    if (scroll) $("entry-" + index)?.scrollIntoView({block:"nearest"});
    renderDetail();
    plot();
  }
  function render() {
    state.visible = visibleRows();
    const showing = new Set(state.visible.map(r => r.index));
    for (const i of state.picked) if (!showing.has(i)) state.picked.delete(i);
    if (!showing.has(state.active)) state.active = state.visible[0]?.index ?? -1;
    $("caption").textContent = t("可见 ","Showing ") + state.visible.length + " / " + state.rows.length
      + "  ·  " + t("无效 ","Invalid ") + state.rows.filter(r => !r.valid).length
      + "  ·  " + t("重复 ","Duplicates ") + state.rows.filter(r => r.duplicate_of != null).length
      + (state.ref != null ? "  ·  " + t("参照 ","Reference ") + state.rows[state.ref].name : "")
      + (state.smarts ? "  ·  SMARTS " + state.smarts : "");
    for (const btn of document.querySelectorAll("[data-sort]")) {
      const active = state.sort === btn.dataset.sort;
      btn.setAttribute("aria-pressed",String(active));
      btn.closest("th").setAttribute("aria-sort",active ? (state.direction > 0 ? "ascending":"descending") : "none");
      btn.dataset.arrow = active ? (state.direction > 0 ? " ↑":" ↓") : "";
    }
    const fragment = document.createDocumentFragment();
    for (const r of state.visible) {
      const tr = node("tr",null,state.active === r.index ? "active":"");
      tr.dataset.index = r.index;
      tr.id = "entry-" + r.index;
      const check = node("input");
      check.type = "checkbox";
      check.disabled = !r.valid;
      check.value = r.index;
      check.setAttribute("aria-label",t("勾选 ","Select ") + r.name);
      check.onchange = () => {
        if (check.checked) state.picked.add(r.index); else state.picked.delete(r.index);
        updateSelection();
      };
      tr.insertCell().append(check);
      const button = action((r.index === state.ref ? "◆ " : "") + r.name,() => focus(r.index));
      button.title = r.name + " · " + r.smiles;
      tr.insertCell().append(button);
      tr.onclick = e => { if (!e.target.closest("button,input")) focus(r.index); };
      tr.insertCell().textContent = num(r.similarity,3);
      for (const value of [num(r.cosine,3),num(r.gap,0)]) {
        const td = tr.insertCell(); td.className = "zcol"; td.textContent = value;
      }
      for (const value of [num(r.mw,1),num(r.logp),num(r.tpsa,1),num(r.qed,3),tags(r).join(" · ")]) tr.insertCell().textContent = value;
      fragment.append(tr);
    }
    $("rows").replaceChildren(fragment);
    renderDetail();
    updateSelection();
  }
  function showSvg(svg, r) {
    const image = node("img");
    image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    image.alt = r.name + " · " + r.canonical;
    $("picture").replaceChildren(image);
  }
  function abortDraw() {
    drawController?.abort();
    drawController = null;
    drawKey = "";
    drawSeq += 1;
  }
  function renderDetail() {
    const r = state.rows[state.active];
    $("name").textContent = r?.name || t("没有匹配的分子","No matching molecules");
    $("counter").textContent = r ? "#" + (r.index + 1) : "";
    for (const id of ["strings","picture","stats","notice"]) $(id).replaceChildren();
    $("edit").disabled = !r;
    $("view").disabled = !r?.valid;
    $("quantum").disabled = !r?.valid;
    $("reference").disabled = !r?.valid || !!state.library || !wasm || r.index === state.ref;
    if (!r) { abortDraw(); return; }
    function identifier(label, value) {
      if (!value) return;
      const group = node("div");
      group.append(node("small",label),node("code",value),action(t("复制","Copy"),async () => {
        try { await navigator.clipboard.writeText(value); status(t("已复制 ","Copied ") + label); }
        catch { status(t("请选中文字手动复制。","Select the text to copy manually."),true); }
      }));
      $("strings").append(group);
    }
    if (!r.valid) {
      abortDraw();
      $("picture").textContent = r.error;
      identifier("SMILES",r.smiles);
      return;
    }
    const key = r.canonical + "\0" + state.smarts;
    const cached = svgCache.get(key);
    if (cached) {
      abortDraw();
      showSvg(cached, r);
    } else if (!drawController || drawKey !== key) {
      abortDraw();
      const seq = drawSeq;
      const controller = new AbortController();
      drawController = controller;
      drawKey = key;
      fetch("/api/studio/draw", {
        method: "POST",
        cache: "no-store",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({smiles: r.canonical, smarts: state.smarts || null}),
        signal: controller.signal,
      }).then(async resp => {
        if (!resp.ok) {
          const error = (await resp.json().catch(() => ({}))).detail;
          throw new Error(typeof error === "string" ? error : error?.[0]?.msg || "HTTP " + resp.status);
        }
        return resp.json();
      }).then(data => {
        if (seq !== drawSeq) return;
        drawController = null;
        drawKey = "";
        if (data.svg) {
          svgCache.set(key, data.svg);
          const active = state.rows[state.active];
          if (active && active.valid && active.canonical === r.canonical) showSvg(data.svg, active);
        }
      }).catch(err => {
        if (err?.name === "AbortError" || seq !== drawSeq) return;
        drawController = null;
        drawKey = "";
        $("picture").textContent = t("无法渲染结构图。", "Could not render structure.");
      });
    }
    $("notice").textContent = [...tags(r),...r.alerts].join(" · ");
    for (const [key,val] of [
      [t("分子式","Formula"),r.formula],["MW",num(r.mw)],["cLogP",num(r.logp)],
      ["TPSA / Å²",num(r.tpsa)],["HBD / HBA",r.hbd+" / "+r.hba],["QED",num(r.qed,3)],
      ["Fsp³",num(r.fsp3,3)],[axes.rotors,r.rotors],[t("形式电荷","Formal charge"),r.charge],
      [t("精确质量 / Da","Exact mass / Da"),num(r.exact_mass,4)],[axes.heavy_atoms,r.heavy_atoms],["Tanimoto",num(r.similarity,3)],
    ]) {
      const pair = node("div"); pair.append(node("dt",key),node("dd",val)); $("stats").append(pair);
    }
    identifier("SMILES", r.canonical);
    if (Number.isFinite(r.qm_gap)) {
      for (const [key,label] of Object.entries(quantumAxes)) {
        const pair=node("div");pair.append(node("dt",label),node("dd",num(r[key],4)));$("stats").append(pair);
      }
      identifier("WaveLens",r.qm_source);
    }
    identifier("InChIKey",r.inchikey);
    identifier("InChI",r.inchi);
    identifier(t("Murcko 骨架","Murcko scaffold"),r.scaffold);
    if (r.source) identifier(t("数据来源","Source"), r.source + " · " + r.id);
  }
  function plot() {
    const host = $("plot");
    const w = host.clientWidth, h = host.clientHeight;
    const x = $("axis-x").value, y = $("axis-y").value;
    const valid = state.visible.filter(r => Number.isFinite(r[x]) && Number.isFinite(r[y]));
    host.replaceChildren();
    if (!valid.length || !w || !h) return;
    const svgNode = (tag, attrs) => {
      const el = document.createElementNS("http://www.w3.org/2000/svg",tag);
      for (const [key, val] of Object.entries(attrs)) el.setAttribute(key,val);
      return el;
    };
    const svg = svgNode("svg",{viewBox:"0 0 " + w + " " + h, role:"img", "aria-label":axes[x] + " × " + axes[y]});
    host.append(svg);
    function axis(key, horizontal) {
      const values = valid.map(r => r[key]);
      const min = Math.min(...values), max = Math.max(...values);
      const pad = Math.max((max-min)*.08, max === min ? .5 : .001);
      const span = max-min+2*pad, low = min-pad;
      const scale = v => horizontal ? 58+(w-86)*(v-low)/span : h-30-(h-48)*(v-low)/span;
      const steps = horizontal && w<440 ? 2 : 4;
      for (let i=0;i<=steps;i++) {
        const value=low+span*i/steps, a=scale(value);
        svg.append(svgNode("line",horizontal ? {x1:a,x2:a,y1:18,y2:h-30} : {x1:58,x2:w-28,y1:a,y2:a}));
        const label = svgNode("text",horizontal ? {x:a,y:h-8,"text-anchor":"middle"} : {x:50,y:a+4,"text-anchor":"end"});
        label.textContent = num(value,span>20?0:span>2?1:span<.1?3:2);
        svg.append(label);
      }
      return scale;
    }
    const sx = axis(x,true), sy = axis(y,false);
    const coords = valid.map(r => ({cx:sx(r[x]),cy:sy(r[y]),i:r.index}));
    for (const pos of coords) {
      const {cx,cy,i}=pos, r=state.rows[i];
      const circle = svgNode("circle",{cx,cy,r:i===state.active?7:5.5,"data-index":i});
      if (state.picked.has(i)) circle.classList.add("chosen");
      if (i === state.ref) circle.classList.add("ref");
      if (i === state.active) circle.classList.add("active");
      const label=svgNode("title",{});
      label.textContent = r.name + " · " + axes[x] + " " + num(r[x],3) + " · " + axes[y] + " " + num(r[y],3);
      circle.append(label);
      svg.append(circle);
    }
    const point = e => new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    svg.onpointerdown = e => {
      if (e.button !== 0) return;
      const start = point(e), index = e.target.dataset.index;
      const rect = svgNode("rect",{});
      svg.append(rect);
      svg.setPointerCapture(e.pointerId);
      svg.onpointermove = move => {
        const end=point(move);
        rect.setAttribute("x",Math.min(start.x,end.x)); rect.setAttribute("y",Math.min(start.y,end.y));
        rect.setAttribute("width",Math.abs(start.x-end.x)); rect.setAttribute("height",Math.abs(start.y-end.y));
      };
      svg.onpointercancel = () => { rect.remove(); svg.onpointermove = svg.onpointerup = null; };
      svg.onpointerup = up => {
        const end=point(up);
        svg.onpointercancel();
        if (Math.hypot(end.x-start.x,end.y-start.y) < 5) {
          if (index != null) focus(+index,true);
          return;
        }
        const inRect = coords.filter(p => (p.cx-start.x)*(p.cx-end.x)<=0 && (p.cy-start.y)*(p.cy-end.y)<=0);
        state.picked = new Set(inRect.map(p => p.i));
        updateSelection();
      };
    };
  }

  function openSource(mode) {
    if (state.busy) return;
    for (const id of ["catalog","library","input"]) $("source-" + id).hidden = id !== mode;
    $("source-title").textContent = $(mode).textContent;
    $("source-status").textContent = "";
    $("source").showModal();
  }
  function cancelSource() {
    sourceTask?.abort();
    $("source").close();
  }
  $("dismiss").onclick = cancelSource;
  $("source").addEventListener("cancel",cancelSource);
  $("input").onclick = () => openSource("input");
  $("catalog").onclick = () => openSource("catalog");
  $("library").onclick = () => {
    if (state.busy) return;
    openSource("library");
    $("compare").disabled = true;
    $("libraries").replaceChildren();
    task(async () => {
      const {libraries} = await request("libraries");
      const usable = libraries.filter(l => l.usable);
      for (const lib of usable) $("libraries").add(new Option(lib.stem + " · " + lib.n_molecules, lib.stem));
      $("compare").disabled = !usable.length;
      status(usable.length ? "" : t("请先在工作台中编码并生成表征库。","Encode molecules in Workbench to create a library first."));
    });
  };
  $("compare").onclick = () => task(async () => {
    const anchor = +$("anchor").value, limit = +$("limit").value;
    if (!Number.isInteger(anchor) || anchor<1 || !Number.isInteger(limit) || limit<1 || limit>199)
      throw new Error(t("请输入有效行号和 1–199 个近邻。","Enter a positive row and 1–199 neighbors."));
    if (!state.demo && state.items.length && !confirm(t("用库内近邻替换工作室当前批次？原面板输入不变。",
        "Replace the Studio batch with library neighbors? The original panel is unchanged."))) {
      status(); return;
    }
    const params = new URLSearchParams({library:$("libraries").value,index:anchor-1,limit});
    const response = await request("studio/neighbors?" + params);
    await analyze(response.molecules,{library:response.library});
  });
  $("lookup-form").onsubmit = e => {
    e.preventDefault();
    task(async () => {
      $("hits").replaceChildren();
      const source = $("provider").value;
      const query = $("keyword").value.trim();
      const {molecules} = await request("studio/lookup",{source,query},{"X-ZAO-Lookup":source});
      if (!$("source").open || source !== $("provider").value || query !== $("keyword").value.trim()) {
        status(); return;
      }
      for (const item of molecules) {
        const hit = node("div",null,"hit");
        const link = node("a", (source === "pubchem" ? "CID " : "") + item.id);
        link.href = item.url; link.target = "_blank"; link.rel = "noopener noreferrer";
        hit.append(node("strong",item.name),link,action(t("加入","Add"),()=>task(()=>add([item]))),node("code",item.smiles));
        $("hits").append(hit);
      }
      status(molecules.length ? "" : t("没有结构匹配。","No structures found."));
    });
  };
  for (const id of ["keyword","provider"]) $(id).oninput = () => $("hits").replaceChildren();

  function parseLines(text) {
    return text.split(/\r?\n/).map(s => s.trim()).filter(s => s && !s.startsWith("#")).map(s => {
      const quoted = s.match(/^"((?:[^"]|"")*)"\s*,\s*(.+)$/);
      if (quoted) return {name:quoted[1].replaceAll('""','"'), smiles:quoted[2].trim()};
      const comma=s.indexOf(",");
      if (comma>0) return {name:s.slice(0,comma).trim(),smiles:s.slice(comma+1).trim()};
      const [smiles,...name] = s.split(/\s+/);
      return {name:name.join(" "),smiles};
    });
  }
  async function readFile(file) {
    if (file.size > 5 * 1024 * 1024) throw new Error(t("文件上限为 5 MiB。","File limit is 5 MiB."));
    const ext = file.name.split(".").pop().toLowerCase();
    if (ext === "json") {
      const data = JSON.parse(await file.text());
      if (data.format !== "zao-studio/1" || !Array.isArray(data.rows))
        throw new Error(t("请选择工作室导出的 JSON。","Choose a Studio JSON export."));
      return {molecules:data.rows.map(r => ({name:r.name,smiles:r.smiles}))};
    }
    const form = new FormData();
    form.set("file",file);
    if (["csv","smi"].includes(ext)) {
      const data = await request("parse-csv",form);
      const col = data.columns.find(key => /^(name|id|title|名称)$/i.test(key));
      if (!data.columns.some(k => /^(smiles|smi|mol|canonical_smiles)$/i.test(k)))
        throw new Error(t("CSV 需有 SMILES 列，或在编码面板中手动映射。","Add a SMILES column or map it in Encode first."));
      return {molecules:data.rows.map(row => ({name:col ? row[col] : "", smiles:row[data.smiles_col] || ""}))};
    }
    return request("studio/import",form);
  }
  $("load-input").onclick = () => task(async () => {
    const file = $("file").files[0], text = $("lines").value.trim();
    if (file && text) throw new Error(t("请选择文件或粘贴输入中的一种。","Choose either pasted text or a file."));
    const data = file ? await readFile(file) : {molecules:parseLines(text)};
    await add(data.molecules,data.warnings?.join(" "));
    if (!$("source").open) $("lines").value = $("file").value = "";
  });
  function sketch(edit) {
    if (state.busy) return;
    const current = edit && state.rows[state.active];
    StudioViewer.draw({smiles:current?.smiles || "", onApply: smiles => task(async () => {
      if (!current) return add([{smiles,name:"Sketch_" + (state.demo ? 1 : state.items.length + 1)}]);
      if (smiles === current.smiles) { status(); return; }
      if (state.library && !confirm(t("编辑后将退出近邻对照并保留这批结构，是否继续？",
          "Editing exits the ZAO comparison and keeps these structures. Continue?"))) { status(); return; }
      if (state.demo || state.library) {
        const items = state.items.slice();
        items[current.index] = {name:current.name,smiles};
        return analyze(items,{active:current.index,ref:state.ref,pattern:state.smarts});
      }
      const molecules = normalizeMolecules([{name:current.name,smiles}], current.index);
      wasm = await fp;
      const {rows} = await request("studio/analyze", {
        molecules, smarts:state.smarts || null, draw:false, fingerprints:true, query:null,
      });
      if (rows.length !== 1) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
      sourceTask?.signal.throwIfAborted();
      state.items[current.index] = {name:current.name, smiles:molecules[0].smiles};
      state.rows[current.index] = {...rows[0], cosine:null, source:"", id:"", library_index:null};
      syncQuantumAxes();
      reindexAndDedupe(state.rows);
      state.active = current.index;
      state.picked.clear();
      resetFilters();
      $("matches").disabled = !state.smarts;
      $("matches").checked = !!state.smarts;
      reference(state.rows[state.ref]?.valid ? state.ref : state.rows.find(r => r.valid)?.index ?? null);
      status(wasm ? "" : t("无法加载 WebAssembly，多样性挑选已停用。","WebAssembly unavailable. Diversity picking disabled."),!wasm);
      render();
    })});
  }
  function toWaveLens(row, data = {}) {
    if (!row?.valid || state.busy) return;
    const message = {...data,kind:"studio-quantum",name:row.name,smiles:row.canonical || row.smiles};
    if (embedded) parent.postMessage(message, location.origin);
    else {
      try {
        sessionStorage.setItem("zao-wavelens-transfer",JSON.stringify(message));
        location.assign("/#wavelens-import");
      } catch {
        status(t("无法访问会话存储，请从工作台打开分子工作室。","Session storage unavailable. Open Studio from the workbench."),true);
      }
    }
  }
  $("quantum").onclick = () => toWaveLens(state.rows[state.active]);
  $("quantum-batch").onclick = () => {
    const batch=selected().map(r=>({name:r.name,smiles:r.canonical}));
    if (batch.length>0 && batch.length<=12) toWaveLens(selected()[0],{batch});
  };
  if (embedded) window.addEventListener("message",event=>{
    if (event.source!==parent || event.origin!==location.origin || event.data?.kind!=="studio-properties") return;
    const rows=event.data.rows;
    if(!Array.isArray(rows) || rows.length>12 || !rows.length || !rows.every(r=>r && typeof r.smiles==="string" &&
        typeof r.qm_source==="string" && Object.keys(quantumAxes).every(k=>Number.isFinite(r[k])))) return;
    const byStructure=new Map(rows.map(r=>[r.smiles,r]));
    const hits=state.rows.filter(r=>r.valid&&byStructure.has(r.canonical));
    if(!hits.length) return status(t("无匹配结构。","No matching structures."),true);
    for(const r of state.rows) {
      for(const key of [...Object.keys(quantumAxes),"qm_source"]) delete r[key];
      const data=r.valid && byStructure.get(r.canonical);
      if(data) for(const key of [...Object.keys(quantumAxes),"qm_source"])r[key]=data[key];
    }
    syncQuantumAxes();
    $("axis-y").value="qm_gap";
    state.active=hits[0].index;
    status("WaveLens · "+hits.length+" / "+state.rows.length+" · "+rows[0].qm_source);
    render();
  });
  $("view").onclick = () => {
    const row = state.rows[state.active];
    StudioViewer.open3D({...row,onQuantum:data=>toWaveLens(row,data)});
  };
  $("draw").onclick = () => sketch(false);
  $("edit").onclick = () => sketch(true);
  $("reference").onclick = () => { reference(state.active); render(); };
  $("all").onchange = () => {
    state.picked = new Set($("all").checked ? state.visible.filter(r => r.valid).map(r => r.index) : []);
    updateSelection();
  };
  $("none").onclick = () => { state.picked.clear(); updateSelection(); };
  $("pick").onclick = () => {
    const rows = state.visible.filter(r => r.valid);
    const k = +$("k").value;
    if (!Number.isInteger(k) || k < 1 || k > 200) return status(t("请选择 1 至 200 个分子。","Choose 1–200 molecules."),true);
    setPool(rows);
    const n = wasm.pick(Math.max(0,rows.findIndex(r=>r.index===state.ref)), k);
    state.picked = new Set(Array.from({length:n},(_,i) => rows[wasm.selected(i)].index));
    status(t("选出 ","Picked ") + n + t(" 个不同指纹 · Rust / WebAssembly"," distinct fingerprints · Rust / WebAssembly"));
    updateSelection();
  };
  for (const id of ["find","qed","unique","clean","passes","matches"]) $(id).oninput = render;
  function clearSmarts() {
    state.smarts = "";
    for (const r of state.rows) { r.match = null; r.matched_atoms = []; }
    $("smarts").value = "";
    $("matches").disabled = true;
    $("matches").checked = false;
    status();
    render();
  }
  $("clear").onclick = () => {
    resetFilters();
    $("smarts").value = "";
    if (state.smarts) clearSmarts(); else render();
  };
  for (const id of ["axis-x","axis-y"]) $(id).onchange = plot;
  new ResizeObserver(plot).observe($("plot"));
  function rescan(pattern) {
    if (!pattern) {
      if (state.busy) return;
      clearSmarts();
      return;
    }
    if (!state.items.length) return;
    task(async () => {
      const molecules = normalizeMolecules(state.items);
      const {rows} = await request("studio/match", {molecules, smarts:pattern});
      if (rows.length !== state.rows.length) throw new Error(t("返回的分子数不一致。","Molecule count mismatch."));
      sourceTask?.signal.throwIfAborted();
      rows.forEach((m, i) => {
        state.rows[i].match = state.rows[i].valid ? m.match : null;
        state.rows[i].matched_atoms = state.rows[i].valid ? m.matched_atoms : [];
      });
      state.smarts = pattern;
      $("smarts").value = pattern;
      $("matches").disabled = false;
      $("matches").checked = true;
      status();
      render();
    });
  }
  $("find").onkeydown = e => { if (e.key === "Enter" && !e.isComposing) e.preventDefault(); };
  $("search").onsubmit = e => { e.preventDefault(); rescan($("smarts").value.trim()); };
  for (const btn of document.querySelectorAll("[data-sort]")) {
    btn.onclick = () => {
      const key=btn.dataset.sort;
      state.direction = state.sort===key ? -state.direction : key==="name"?1:-1;
      state.sort = key;
      render();
    };
  }
  function csvCell(value) {
    if (value == null) return "";
    if (typeof value === "number") return String(value);
    let text = Array.isArray(value) ? value.join(" | ") : String(value);
    if (/^[\s\uFEFF]*[=+@\-]/u.test(text) || /^[\r\n\t]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"','""') + '"';
  }
  function save(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = node("a"); a.href = url; a.download = filename;
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  function chosenMolecules() { return selected().map(({name,smiles}) => ({name,smiles})); }
  $("download").onclick = () => task(async () => {
    const format = $("format").value;
    const rows = selected().map(({bits,svg,...data}) => data);
    if (!rows.length) { status(); return; }
    let blob;
    if (format === "SDF") {
      blob = await request("studio/export",{molecules:chosenMolecules()},{},true);
    } else if (format === "CSV") {
      const keys = ["name","smiles","canonical","formula","mw","exact_mass","logp","tpsa","hbd","hba","rotors","qed",
        "fsp3","charge","heavy_atoms","unspecified_stereo","scaffold","alerts","lipinski_violations","inchikey","inchi",
        "source","id","match","similarity","cosine","gap","library_index"];
      if (rows.some(r=>Number.isFinite(r.qm_gap))) keys.push("qm_homo","qm_lumo","qm_gap","qm_source");
      const csv = [keys.join(","), ...rows.map(r => keys.map(k=>csvCell(r[k])).join(","))].join("\r\n");
      blob = new Blob(["\uFEFF",csv,"\r\n"],{type:"text/csv;charset=utf-8"});
    } else if (format === "SMI") {
      blob = new Blob(rows.map(r => r.smiles + "\t" + r.name + "\n"),{type:"text/plain"});
    } else {
      const data = {format:"zao-studio/1",fingerprint:"RDKit Morgan r=2, 2048 bits, chirality on",exported_at:new Date().toISOString(),library:state.library,
        reference:state.rows[state.ref]?.smiles || null,smarts:state.smarts,rows};
      blob = new Blob([JSON.stringify(data,null,2)],{type:"application/json"});
    }
    save(blob,"zao-studio." + format.toLowerCase());
    status(t("已导出 ","Exported ") + rows.length + " · " + format);
  });
  $("send").onclick = () => {
    const molecules = chosenMolecules();
    if (state.busy || !molecules.length) return;
    const message = {kind:"studio-import",molecules,target:$("target").value};
    if (embedded) parent.postMessage(message,location.origin);
    else {
      try {
        sessionStorage.setItem("zao-studio-transfer",JSON.stringify(message));
        location.assign("/#studio-import");
      } catch { status(t("请允许会话存储，或导出文件。","Enable session storage or export a file."),true); }
    }
  };
  $("close").onclick = () => {
    if (embedded) parent.postMessage({kind:"studio-close"},location.origin);
    else location.assign("/");
  };
  const demo = async () => analyze((await request("presets")).encode_presets.classic_drugs.items,{demo:true});
  $("demo").onclick = () => {
    if (!state.items.length || state.demo || confirm(t("用示例替换当前工作室批次？","Replace the current Studio batch with the demo?"))) task(demo);
  };
  document.title = t("ZAO · 分子工作室","ZAO · Molecular Studio");
  if (english) {
    document.querySelectorAll("[data-en]").forEach(el => el.textContent = el.dataset.en);
    document.querySelectorAll("[data-ph]").forEach(el => el.placeholder = el.dataset.ph);
  }
  render();
  if (embedded) {
    function start(event) {
      if (event.source !== parent || event.origin !== location.origin || event.data?.kind !== "studio-start") return;
      window.removeEventListener("message",start);
      const {molecules,target} = event.data;
      $("target").value = target;
      task(molecules.length ? () => analyze(molecules) : demo);
    }
    window.addEventListener("message",start);
    parent.postMessage({kind:"studio-ready"},location.origin);
  } else task(demo);
})();
