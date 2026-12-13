/*
 * ZAO 分子工作台 · 「原理与公式」面板
 *
 * 完全离线：公式用浏览器原生 MathML 渲染，不加载任何 CDN / 字体 / 第三方库。
 * 本文件只负责把 SECTIONS 渲染进 #theory-body，并提供目录、搜索、跳转与一个
 * 交互演示，不触碰 app.js 中任何既有逻辑。
 *
 * 每个公式都带来源徽章，诚实区分三种可信度：
 *   impl  与本仓库代码逐行一致（app/server.py、app/egmof_bridge.py 等）
 *   std   教科书 / 原论文中的标准形式（ZAO 或第三方库按此实现，细节以其源码为准）
 *   est   依据官方 2D 架构图与文档整理的示意形式，不是 zao 包源码的逐行转写
 *
 * 也可在 Node 中 require 本文件取出 SECTIONS，供 tests/test_theory_panel.py 校验
 * MathML 的良构性与链接目标。
 */
(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // 极简 MathML 构造器（只产出 MathML Core 支持的元素与属性）
  // ---------------------------------------------------------------------------
  const mi = (s) => `<mi>${s}</mi>`;
  const mn = (s) => `<mn>${s}</mn>`;
  const mo = (s) => `<mo>${s}</mo>`;
  const mt = (s) => `<mtext>${s}</mtext>`;
  const R = (...c) => `<mrow>${c.join("")}</mrow>`;
  const sub = (b, s) => `<msub>${b}${s}</msub>`;
  const sup = (b, s) => `<msup>${b}${s}</msup>`;
  const sbsp = (b, s, p) => `<msubsup>${b}${s}${p}</msubsup>`;
  const frac = (a, b) => `<mfrac>${a}${b}</mfrac>`;
  const sqrt = (...c) => `<msqrt>${c.join("")}</msqrt>`;
  const over = (b, o) => `<mover>${b}${o}</mover>`;
  const under = (b, u) => `<munder>${b}${u}</munder>`;
  const sum = (lo, hi) =>
    hi ? `<munderover><mo>∑</mo>${lo}${hi}</munderover>` : `<munder><mo>∑</mo>${lo}</munder>`;
  const prod = (lo) => `<munder><mo>∏</mo>${lo}</munder>`;
  const par = (...c) => R(mo("("), ...c, mo(")"));
  const brk = (...c) => R(mo("["), ...c, mo("]"));
  const brc = (...c) => R(mo("{"), ...c, mo("}"));
  const nrm = (...c) => R(mo("‖"), ...c, mo("‖"));
  const abs = (...c) => R(mo("|"), ...c, mo("|"));
  const sq = (x) => sup(x, mn("2"));
  const gap = `<mspace width="0.8em"></mspace>`;
  const fn = (name) => `<mi mathvariant="normal">${name}</mi>`;
  const prime = (x) => sup(x, mo("′"));
  const hat = (x) => over(x, mo("^"));
  const bar = (x) => over(x, mo("¯"));
  const RR = mi("ℝ");

  // MathML Core 不支持 mathvariant="bold" / "script" 等，改用 Unicode 数学字母。
  const GREEK_BOLD = { μ: 0x1d6cd, Σ: 0x1d6ba, ε: 0x1d6c6 };
  function boldChar(ch) {
    const c = ch.codePointAt(0);
    if (c >= 65 && c <= 90) return String.fromCodePoint(0x1d400 + c - 65);
    if (c >= 97 && c <= 122) return String.fromCodePoint(0x1d41a + c - 97);
    if (c >= 48 && c <= 57) return String.fromCodePoint(0x1d7ce + c - 48);
    return GREEK_BOLD[ch] ? String.fromCodePoint(GREEK_BOLD[ch]) : ch;
  }
  const vec = (s) => mi([...s].map(boldChar).join(""));
  const cal = (ch) => mi({ C: "𝒞", S: "𝒮", N: "𝒩", L: "ℒ" }[ch]);

  /** 分段函数：左花括号 + 两列表格。 */
  function cases(rows) {
    const body = rows.map((r) => `<mtr>${r.map((c) => `<mtd>${c}</mtd>`).join("")}</mtr>`).join("");
    return R(mo("{"), `<mtable>${body}</mtable>`);
  }

  /** 块级 / 行内公式。 */
  const M = (...c) => `<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">${R(...c)}</math>`;
  const Mi = (...c) => `<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML">${R(...c)}</math>`;

  // ---------------------------------------------------------------------------
  // 版式组件
  // ---------------------------------------------------------------------------
  const KIND = {
    impl: ["与代码一致", "公式与本仓库源码逐项对应，可在下方「源码定位」中核对。"],
    std: ["标准形式", "教科书 / 原论文中的标准写法；ZAO 或第三方库按此思路实现，工程细节以其源码为准。"],
    est: ["依架构图整理", "依据官方 2D 架构图与文档整理的示意形式，不是 zao 包源码的逐行转写。"],
  };

  const escAttr = (s) => String(s).replace(/<[^>]*>/g, "").replace(/"/g, "&quot;");

  function eq(title, mathHtml, note, kind) {
    const badge = kind
      ? `<span class="kind-badge kind-${kind}" title="${KIND[kind][1]}">${KIND[kind][0]}</span>`
      : "";
    const ariaLabel = title ? `公式：${escAttr(title)}` : "数学公式";
    return `<figure class="eq-block">
      <div class="eq-head">${title ? `<span class="eq-title">${title}</span>` : ""}${badge}</div>
      <div class="eq-math" tabindex="0" role="region" aria-label="${ariaLabel}">${mathHtml}</div>
      ${note ? `<figcaption class="eq-note">${note}</figcaption>` : ""}
    </figure>`;
  }

  function symbols(rows, captionText = "符号与含义对照表") {
    return `<div class="sym-table" tabindex="0" role="region" aria-label="${escAttr(captionText)}"><table class="data-table">
      <caption class="sr-only">${captionText}</caption>
      <thead><tr><th scope="col">符号</th><th scope="col">含义</th><th scope="col">工作台中的取值 / 位置</th></tr></thead>
      <tbody>${rows
        .map((r) => `<tr><td class="sym-cell">${r[0]}</td><td>${r[1]}</td><td class="sym-src">${r[2] || "—"}</td></tr>`)
        .join("")}</tbody>
    </table></div>`;
  }

  const jump = (tabBtnId, label) =>
    `<button type="button" class="theory-jump" data-jump="${tabBtnId}">→ ${label}</button>`;
  const srcbar = (items) => `<div class="src-bar">${items.map((s) => `<code>${s}</code>`).join("")}</div>`;
  const callout = (kind, title, body) =>
    `<div class="callout callout-${kind}"><strong>${title}</strong><div>${body}</div></div>`;
  const stage = (no, title, desc, meta) =>
    `<div class="stage-card"><span class="stage-no">${no}</span><strong>${title}</strong><small>${desc}</small>${
      meta ? `<em>${meta}</em>` : ""
    }</div>`;
  const paramBar = (label, value, pct) => `<div class="param-bar">
      <div class="param-bar-head"><span>${label}</span><strong>${value} · ${pct}%</strong></div>
      <div class="param-bar-track"><div class="param-bar-fill" style="width:${Math.max(pct, 1.2)}%"></div></div>
    </div>`;

  // ---------------------------------------------------------------------------
  // 常用符号
  // ---------------------------------------------------------------------------
  const hi = sub(vec("h"), mi("i"));
  const hj = sub(vec("h"), mi("j"));
  const xi = sub(vec("x"), mi("i"));
  const xj = sub(vec("x"), mi("j"));
  // x′ᵢ / h′ᵢ: prime and subscript stacked on the same base (typographically correct)
  const xiP = sbsp(vec("x"), mi("i"), mo("′"));
  const hiP = sbsp(vec("h"), mi("i"), mo("′"));
  const mij = sub(vec("m"), R(mi("i"), mi("j")));
  const dk = sub(mi("d"), mi("k"));
  const R2048 = sup(RR, mn("2048"));
  const bf = (letter, subs) => sub(mi(letter), mt(subs));

  // ---------------------------------------------------------------------------
  // 章节
  // ---------------------------------------------------------------------------
  const SECTIONS = [
    // ------------------------------------------------------------------ 0 总览
    {
      id: "overview",
      no: "0",
      tag: "总览",
      title: "从 SMILES 到 2,048 维 4D 表征：四级流水线",
      keywords: "overview 总览 pipeline 流水线 架构 参数量 4D 权重",
      html: `
      <p>ZAO 是一个<strong>冻结参数</strong>的 4D（3D 构象 × 构象系综）小分子表征基座。工作台里任何一次「开始编码」「开始训练」，本质上都是让 SMILES 走完下面这条流水线，得到一个 2,048 维实向量：</p>

      ${eq(
        "整体映射",
        M(
          mi("f"), mo(":"), mt("SMILES"), mo("⟶"),
          sbsp(brc(sub(cal("C"), mi("k"))), R(mi("k"), mo("="), mn("1")), mi("K")),
          mo("⟶"), vec("z"), mo("∈"), R2048
        ),
        `${Mi(sub(cal("C"), mi("k")))} 是第 <em>k</em> 个 3D 构象（界面默认 ${Mi(mi("K"), mo("="), mn("10"))}），${Mi(vec("z"))} 是构象系综被压缩后的单一分子级向量。<strong>同一分子的 10 个构象共享一个输出向量</strong>，这就是「4D」的含义：表征的不是某个刚性构象，而是构象分布。`,
        "est"
      )}

      <div class="stage-flow">
        ${stage("STAGE 0", "物理构象生成", "非 AI：ETKDGv3 采样 + MMFF94 力场优化 + 按能量排序")}
        ${stage("STAGE 1", "单构象双路编码", "3D EGNN（等变）+ 2D GIN（拓扑）→ 64-Query 池化 → RBF 距离 Transformer", "19.13 M · 8.59%")}
        ${stage("STAGE 2", "构象系综聚合", "玻尔兹曼能量加权 + 6 层宽幅 Transformer（d = 2048）", "203.57 M · 91.41%")}
        ${stage("STAGE 3", "下游出口", "相似度 / PCA、QSAR 建模、骨架跃迁筛选、多模态拼接")}
      </div>

      <h4>2.23 亿参数都花在哪里</h4>
      <div class="param-bars">
        ${paramBar("6 层系综 Transformer（STAGE 2 主层）", "201.46 M", 90.47)}
        ${paramBar("3 层 RBF 距离子结构 Transformer", "15.76 M", 7.08)}
        ${paramBar("投影 / Query / Norm 层", "2.53 M", 1.13)}
        ${paramBar("3 层 3D EGNN", "2.48 M", 1.11)}
        ${paramBar("3 层 2D GIN", "0.47 M", 0.21)}
      </div>

      ${eq(
        "FP32 权重体积",
        M(mn("222,692,486"), mo("×"), mn("4"), mt("&#160;B"), mo("="), mn("890,769,944"), mt("&#160;B"), mo("≈"), mn("890"), mt("&#160;MB")),
        "这就是首次运行需要从 Hugging Face 下载约 890 MB 权重、CI 需要缓存同样体积的原因。计算能力 ≥ 8.0 的 GPU 以 BF16 运行（权重体积减半），更老的卡走 FP32。",
        "impl"
      )}

      ${callout(
        "info",
        "怎么读这一页",
        `想快速上手：先看 <a href="#th-geometry">§8 表征几何</a>（余弦与 PCA 怎么算的）和 <a href="#th-metrics">§11 评价指标</a>。想写论文方法学：按 §1 → §7 顺序读。只关心 MOF：直接跳 <a href="#th-egmof">§13</a>。每个公式右上角的徽章说明它的可信度来源，见页首「读图说明」。`
      )}
      ${srcbar(["zao/model/", "app/server.py · get_windows_transformer()", "docs/architecture/zao_architecture_2d.html"])}
      ${jump("tab-btn-encode", "去「分子编码与分析」试一次")}
      `,
    },

    // ------------------------------------------------------------------ 1 化学域
    {
      id: "domain",
      no: "1",
      tag: "预处理",
      title: "化学域硬约束与分子标准化",
      keywords: "domain 化学域 MW 分子量 MMFF94 标准化 去盐 NaN 过滤 泄漏",
      html: `
      <p>模型只在训练分布内可靠。工作台在「分子结构实时校验预览」里逐条执行下面的约束，不满足的分子不会得到一个不可信的向量，而是该行返回 <code>NaN</code>：</p>

      ${eq(
        "可编码判据",
        M(
          mt("eligible"), par(mi("m")), mo("⟺"),
          par(mn("100"), mo("&lt;"), mt("MW"), mo("&lt;"), mn("1000")), mo("∧"),
          par(sub(mi("N"), mt("atoms+H")), mo("≤"), mn("100")), mo("∧"),
          par(mt("MMFF94 参数存在")), mo("∧"),
          par(mi("E"), mo("∈"), brk(mo("−"), mn("300"), mo(","), mn("3000")))
        ),
        "前三项在预览面板里即时检查（<code>inspect_single_molecule()</code>）；构象能量窗口（kcal/mol）由 ZAO 在构象生成阶段强制，能量异常或无法嵌入 3D 的分子会被拒绝。MW 为严格开区间，单位 Da；原子数含显式氢。",
        "impl"
      )}

      <h4>标准化（Standardization）</h4>
      <p>判据之前，SMILES 会先被标准化：提取最大母核、去盐并中和。后果是一个重要的实验设计约束：</p>
      ${callout(
        "warn",
        "不同盐型会塌缩成同一个分子",
        "盐酸盐、钠盐与游离碱标准化后映射到<strong>同一个标准分子</strong>，表征一致（GPU 构象的极细微随机性除外）。如果数据集里同一化合物的多种盐型被分到训练集和测试集两侧，就是一次隐蔽的数据泄漏——<code>examples/preflight_check.py</code> 要排查的正是这类盐型重复。"
      )}

      ${symbols([
        [Mi(mt("MW")), "平均分子量，RDKit <code>Descriptors.MolWt</code>", "标准化后计算；(100, 1000) Da"],
        [Mi(bf("N", "atoms+H")), "加显式氢后的总原子数", "<code>Chem.AddHs(mol).GetNumAtoms()</code> ≤ 100"],
        [Mi(mi("E")), "MMFF94 构象能量", "[−300, 3000] kcal/mol"],
      ], "可编码域约束符号与含义对照表")}
      ${srcbar(["app/server.py · inspect_single_molecule()", "POST /api/inspect"])}
      ${jump("tab-btn-encode", "去看实时校验预览")}
      `,
    },

    // ------------------------------------------------------------------ 2 构象
    {
      id: "conformer",
      no: "2",
      tag: "STAGE 0",
      title: "构象生成与 MMFF94 力场能量",
      keywords: "conformer 构象 ETKDG MMFF94 力场 能量 RMSD nvMolKit RDKit 静电 键伸缩",
      html: `
      <p>第 0 级完全是<strong>经典物理</strong>，没有神经网络：用距离几何法 ETKDGv3 采样 K = 10 个初始 3D 构象，再用 MMFF94 力场做最多 1000 步能量最小化并按能量排序。GPU 路径（WSL2 <code>nvMolKit</code>）与 CPU 路径（RDKit 多线程）算的是同一套物理。</p>

      ${eq(
        "MMFF94 总能量",
        M(
          bf("E", "MMFF"), mo("="),
          bf("E", "B"), mo("+"), bf("E", "A"), mo("+"), bf("E", "BA"), mo("+"),
          bf("E", "OOP"), mo("+"), bf("E", "T"), mo("+"), bf("E", "vdW"), mo("+"), bf("E", "Q")
        ),
        `七项依次为键伸缩、角弯曲、伸缩-弯曲耦合、面外弯曲、扭转、范德华、静电（Halgren, 1996）。下面给出对构象形状影响最直接的两项。`,
        "std"
      )}

      ${eq(
        "键伸缩项（含三次、四次修正）",
        M(
          bf("E", "B"), mo("="), mn("143.9325"), frac(sub(mi("k"), mt("b")), mn("2")),
          sq(R(fn("Δ"), mi("r"))),
          par(
            mn("1"), mo("+"), sub(mi("c"), mi("s")), fn("Δ"), mi("r"), mo("+"),
            frac(mn("7"), mn("12")), sq(sub(mi("c"), mi("s"))), sq(R(fn("Δ"), mi("r")))
          )
        ),
        `${Mi(fn("Δ"), mi("r"), mo("="), mi("r"), mo("−"), sub(mi("r"), mn("0")))} 是键长偏离平衡值的量；${Mi(sub(mi("c"), mi("s")), mo("="), R(mo("−"), mn("2")))} Å⁻¹ 是立方伸缩常数。谐振子只在平衡点附近成立，高次项让键被拉长时的回复力更符合实际。`,
        "std"
      )}

      ${eq(
        "静电项（带缓冲）",
        M(
          bf("E", "Q"), mo("="), mn("332.0716"),
          sum(R(mi("i"), mo("&lt;"), mi("j"))),
          frac(
            R(sub(mi("q"), mi("i")), sub(mi("q"), mi("j"))),
            R(mi("D"), sup(par(sub(mi("R"), R(mi("i"), mi("j"))), mo("+"), mi("δ")), mi("n")))
          )
        ),
        `${Mi(mi("δ"), mo("="), mn("0.05"))} Å 是缓冲常数，避免原子重合时能量发散；${Mi(mi("n"), mo("="), mn("1"))} 对应常数介电模型；${Mi(mi("D"))} 为介电常数。MMFF 局部电荷 ${Mi(sub(mi("q"), mi("i")))} 同时作为原子特征送入 STAGE 1。`,
        "std"
      )}

      ${eq(
        "构象差异度（重原子 RMSD）",
        M(
          mt("RMSD"), par(mi("A"), mo(","), mi("B")), mo("="),
          sqrt(
            frac(mn("1"), bf("N", "heavy")),
            under(fn("min"), R(vec("R"), mo(","), vec("t"))),
            sum(R(mi("i"), mo("="), mn("1")), bf("N", "heavy")),
            sq(nrm(sbsp(vec("x"), mi("i"), mi("A")), mo("−"), par(vec("R"), sbsp(vec("x"), mi("i"), mi("B")), mo("+"), vec("t"))))
          )
        ),
        "先对两个构象做最优刚性对齐（旋转 R、平移 t），再求对应重原子的均方根偏差。官方架构图记录：预训练语料中同分子构象间的平均重原子 RMSD 约 1.81 Å，这是「构象系综」实际覆盖的几何跨度。",
        "std"
      )}

      ${callout(
        "warn",
        "GPU 构象不是比特级可复现的",
        "<code>nvMolKit</code> 在 GPU 上的随机数流与归约顺序使同一分子两次运行的构象（进而表征）有极细微差异。做严格消融或横向对比时，<strong>只编码一次并复用 <code>.npy</code></strong>。"
      )}
      ${srcbar(["ETKDGv3 + MMFF94 优化", "界面「构象数 (num_conformers)」默认 10", "nvMolKit (WSL2) / RDKit (Windows · macOS)"])}
      ${jump("tab-btn-encode", "调整「构象数」参数")}
      `,
    },

    // ------------------------------------------------------------------ 3 EGNN
    {
      id: "egnn",
      no: "3",
      tag: "STAGE 1",
      title: "3D 几何分支：E(3) 等变图神经网络（EGNN）",
      keywords: "egnn 等变 equivariant 3D 几何 消息传递 message passing E(3) 旋转 平移",
      html: `
      <p>3 层 EGNN（2.48 M 参数，hidden = 256，k = 16 近邻，基于 <code>egnn-pytorch</code>）直接在 3D 坐标上做消息传递。它的价值是<strong>等变性</strong>：把分子整体旋转或平移，标量特征完全不变，坐标特征同步旋转，模型不必靠数据增强去「背」各种姿态。下面是 Satorras 等人（2021）的标准形式，<code>egnn-pytorch</code> 在此之上有若干工程变体。</p>

      ${eq(
        "边消息",
        M(
          mij, mo("="), sub(mi("φ"), mi("e")),
          par(hi, mo(","), hj, mo(","), sq(nrm(xi, mo("−"), xj)), mo(","), sub(mi("a"), R(mi("i"), mi("j"))))
        ),
        `只用原子间<strong>距离的平方</strong>（旋转不变量）而不用绝对坐标，这是等变性的来源。${Mi(sub(mi("a"), R(mi("i"), mi("j"))))} 是 5 类化学键的边特征。`,
        "std"
      )}

      ${eq(
        "坐标更新（等变）",
        M(
          xiP, mo("="), xi, mo("+"), mi("C"),
          sum(R(mi("j"), mo("≠"), mi("i"))),
          par(xi, mo("−"), xj), sub(mi("φ"), mi("x")), par(mij)
        ),
        `坐标只沿<strong>相对位移方向</strong>移动，缩放系数是标量，因此整体旋转平移后的更新结果也同样被旋转平移。${Mi(mi("C"), mo("="), mn("1"), mo("/"), par(mi("N"), mo("−"), mn("1")))} 为归一化常数。`,
        "std"
      )}

      ${eq(
        "节点更新（不变）",
        M(
          sub(vec("m"), mi("i")), mo("="),
          sum(R(mi("j"), mo("∈"), cal("N"), par(mi("i")))), mij, gap,
          hiP, mo("="), sub(mi("φ"), mi("h")), par(hi, mo(","), sub(vec("m"), mi("i")))
        ),
        "k = 16 近邻截断把消息传递的复杂度从 O(N²) 降到 O(Nk)。",
        "std"
      )}

      ${eq(
        "等变性约束",
        M(
          mi("f"), par(vec("R"), vec("x"), mo("+"), vec("t"), mo(","), vec("h")), mo("="),
          par(vec("R"), sub(mi("f"), vec("x")), par(vec("x"), mo(","), vec("h")), mo("+"), vec("t"), mo(","), gap, sub(mi("f"), vec("h")), par(vec("x"), mo(","), vec("h")))
        ),
        `对任意旋转 / 反射 ${Mi(vec("R"), mo("∈"), mi("O"), par(mn("3")))} 与平移 ${Mi(vec("t"))} 成立。输入侧：7 维原子特征 + 9 维局部几何（手性、键角、二面角）+ 5 类键边。`,
        "std"
      )}
      ${srcbar(["egnn-pytorch · 3 层 · hidden_dim=256 · k=16", "输入 feats (B·K,100,7) · coors (B·K,100,3)", "输出 h_out (B·K,100,256)"])}
      `,
    },

    // ------------------------------------------------------------------ 4 GIN
    {
      id: "gin",
      no: "4",
      tag: "STAGE 1",
      title: "2D 拓扑分支：图同构网络（GIN）",
      keywords: "gin 图同构 2D 拓扑 Weisfeiler-Lehman WL 键类型 广播",
      html: `
      <p>3 层 GIN（0.47 M 参数）只看<strong>分子图</strong>（原子 + 5 类键），不看坐标。拓扑不随构象变化，所以它对每个分子<strong>只算一次</strong>，再广播给全部 10 个构象，省下约 10 倍的算力。</p>

      ${eq(
        "GIN 聚合（Xu et al., 2019）",
        M(
          sbsp(vec("h"), mi("v"), R(mo("("), mi("k"), mo(")"))), mo("="),
          sup(mt("MLP"), R(mo("("), mi("k"), mo(")"))),
          par(
            par(mn("1"), mo("+"), sup(mi("ε"), R(mo("("), mi("k"), mo(")")))),
            sbsp(vec("h"), mi("v"), R(mo("("), mi("k"), mo("−"), mn("1"), mo(")"))), mo("+"),
            sum(R(mi("u"), mo("∈"), cal("N"), par(mi("v")))),
            sbsp(vec("h"), mi("u"), R(mo("("), mi("k"), mo("−"), mn("1"), mo(")")))
          )
        ),
        `用<strong>求和</strong>（而非均值或最大值）聚合邻居，配合可学习的 ${Mi(mi("ε"))}，GIN 的区分能力达到 1-WL 图同构检验的上界——这是它能分辨骨架拓扑差异的理论依据。`,
        "std"
      )}

      ${callout(
        "info",
        "为什么要双路？",
        "3D 分支知道「空间上谁离谁近」，2D 分支知道「化学上谁和谁成键」。长链折叠时，共价相连的原子在某些构象里距离很远，纯几何分支会丢掉这类信息，所以两路特征在下一步被一起池化。"
      )}
      ${srcbar(["MolGraphEncoder · 3 层 · 5 种键类型 Embedding", "输出 h_gin (B·K,100,256)"])}
      `,
    },

    // ------------------------------------------------------------------ 5 Query
    {
      id: "query",
      no: "5",
      tag: "STAGE 1",
      title: "64-Query 子结构交叉注意力与几何质心",
      keywords: "query 交叉注意力 cross attention 子结构 池化 质心 centroid 变长",
      html: `
      <p>原子数不固定（≤ 100），下游却需要定长向量。ZAO 用 64 个<strong>可学习的正交 Query</strong> 对 3D + 2D 原子特征做交叉注意力，把变长原子集合压成 64 个「子结构槽位」——可以直观理解为模型自己学出来的 64 类子结构探测器。</p>

      ${eq(
        "交叉注意力池化",
        M(
          vec("Z"), mo("="), fn("softmax"),
          par(frac(R(vec("Q"), sup(vec("K"), mo("⊤"))), sqrt(dk))), vec("V"), gap,
          vec("Q"), mo("="), vec("S"), sub(vec("W"), mi("q")), mo(","), gap,
          vec("K"), mo("="), vec("H"), sub(vec("W"), mi("k")), mo(","), gap,
          vec("V"), mo("="), vec("H"), sub(vec("W"), mi("v"))
        ),
        `${Mi(vec("S"), mo("∈"), sup(RR, R(mn("64"), mo("×"), mi("d"))))} 是 64 个正交初始化的可学习 Query，${Mi(vec("H"))} 是 EGNN 与 GIN 输出拼接后的原子特征。输出 ${Mi(vec("Z"))} 的行数恒为 64，与原子数无关。`,
        "est"
      )}

      ${eq(
        "子结构 3D 质心与距离矩阵（示意）",
        M(
          sub(vec("c"), mi("q")), mo("="), sum(mi("i")), sub(mi("a"), R(mi("q"), mi("i"))), xi, mo(","), gap,
          sub(mi("D"), R(mi("q"), mi("p"))), mo("="), nrm(sub(vec("c"), mi("q")), mo("−"), sub(vec("c"), mi("p")))
        ),
        `官方文档写明「同步计算 64 个子结构 3D 质心与两两欧氏距离 (64×64)」；这里用注意力权重 ${Mi(sub(mi("a"), R(mi("q"), mi("i"))))}（每行和为 1）对原子坐标加权给出一种自然的写法，具体加权方式以 <code>zao</code> 源码为准。得到的 ${Mi(vec("D"))} 是下一步距离偏置注意力的输入——<strong>这是 ZAO 把 3D 几何注入 Transformer 的关键一步</strong>。`,
        "est"
      )}
      ${srcbar(["64 个正交可学习 Query · 0.42 M 参数 (0.19%)", "输出 64 子结构向量 + 64×64 质心距离矩阵"])}
      `,
    },

    // ------------------------------------------------------------------ 6 RBF
    {
      id: "rbf",
      no: "6",
      tag: "STAGE 1",
      title: "RBF 距离偏置注意力与单构象向量",
      keywords: "rbf 高斯 距离偏置 attention bias transformer cls 单构象",
      html: `
      <p>普通 Transformer 的注意力只看内容相似度。ZAO 在注意力 logits 上加了一项<strong>由真实空间距离决定的偏置</strong>，让空间上靠近的子结构更容易互相「看见」。</p>

      ${eq(
        "高斯 RBF 距离展开（16 个中心，0 ~ 20 Å）",
        M(
          sub(mi("ψ"), mi("k")), par(mi("d")), mo("="),
          fn("exp"), par(mo("−"), frac(sq(par(mi("d"), mo("−"), sub(mi("μ"), mi("k")))), R(mn("2"), sq(mi("σ"))))),
          mo(","), gap, mi("k"), mo("="), mn("1"), mo(","), mo("…"), mo(","), mn("16")
        ),
        "把一个连续距离展开成 16 维平滑特征，等价于一组可微的「距离区间指示器」，比直接喂标量距离更容易学。中心 μ<sub>k</sub> 覆盖 0 ~ 20 Å。",
        "est"
      )}

      ${eq(
        "带距离偏置的注意力（示意）",
        M(
          vec("A"), mo("="), fn("softmax"),
          par(frac(R(vec("Q"), sup(vec("K"), mo("⊤"))), sqrt(dk)), mo("+"), vec("B")), mo(","), gap,
          sub(mi("B"), R(mi("q"), mi("p"))), mo("="),
          sum(R(mi("k"), mo("="), mn("1")), mn("16")), sub(mi("w"), mi("k")), sub(mi("ψ"), mi("k")), par(sub(mi("D"), R(mi("q"), mi("p"))))
        ),
        `${Mi(sub(mi("w"), mi("k")))} 为可学习权重。距离近 → RBF 响应大 → 偏置大 → 注意力大。偏置的具体参数化（是否逐头独立等）以 <code>zao</code> 源码为准。`,
        "est"
      )}

      ${eq(
        "单构象输出",
        M(
          sub(vec("z"), mi("k")), mo("="), mt("[CLS]"),
          par(sub(mt("Transformer"), R(mn("3"), mt("&#160;层"))), par(vec("Z"), mo(","), vec("B"))),
          mo("∈"), sup(RR, mn("1024"))
        ),
        "3 层 Transformer（d = 1024，8 头，15.76 M 参数）之后取 [CLS] 位置，每个构象得到一个 1,024 维向量，张量形状 (B, 10, 1024)。",
        "est"
      )}
      ${srcbar(["16 中心高斯 RBF · 0 ~ 20 Å", "3 层 Transformer d=1024 · 8 头 · 15.76 M (7.08%)"])}
      `,
    },

    // ------------------------------------------------------------------ 7 系综
    {
      id: "ensemble",
      no: "7",
      tag: "STAGE 2",
      title: "玻尔兹曼能量加权与 6 层系综 Transformer（90% 参数）",
      keywords: "boltzmann 玻尔兹曼 能量加权 softmax 系综 ensemble transformer 参数量 gelu postnorm 温度",
      html: `
      <p>10 个构象并不同等重要：低能构象在溶液里出现的概率更高。ZAO 用<strong>玻尔兹曼分布</strong>给构象赋权，而不是简单平均。</p>
      ${eq(
        "能量加权（T = 1.0）",
        M(
          sub(mi("w"), mi("k")), mo("="),
          frac(
            R(fn("exp"), par(mo("−"), frac(R(sub(mi("E"), mi("k")), mo("−"), bf("E", "min")), mi("T")))),
            R(sum(R(mi("j"), mo("="), mn("1")), mi("K")), fn("exp"), par(mo("−"), frac(R(sub(mi("E"), mi("j")), mo("−"), bf("E", "min")), mi("T"))))
          )
        ),
        `即 ${Mi(vec("w"), mo("="), fn("softmax"), par(mo("−"), par(vec("E"), mo("−"), bf("E", "min")), mo("/"), mi("T")))}；减去 ${Mi(bf("E", "min"))} 只为数值稳定（softmax 平移不变）。形式与统计力学的玻尔兹曼因子一致，${Mi(mi("T"))} 是以 kcal/mol 为单位的温度型超参：T → 0 只保留最低能构象，T → ∞ 退化为等权平均。官方架构图给出 T = 1.0。`,
        "est"
      )}

      <div class="demo" id="demo-boltzmann">
        <div class="demo-head"><strong>交互演示 · 拖动温度 T，看 10 个构象的权重如何变化</strong><span class="muted-text">能量为演示用的虚构数值（kcal/mol，已按能量升序）</span></div>
        <div class="demo-controls">
          <label for="demo-boltzmann-t">温度 T (kcal/mol) =</label>
          <input id="demo-boltzmann-t" type="range" min="0.05" max="10" step="0.05" value="1" aria-valuetext="1.00 kcal/mol" />
          <span class="demo-t">1.00</span>
          <button type="button" class="btn btn-secondary btn-sm demo-reset">重置为 ZAO 默认 T = 1.0</button>
        </div>
        <div class="demo-bars"></div>
        <div class="demo-stat" role="status" aria-live="polite"></div>
      </div>

      ${eq(
        "系综 Transformer 的输入与输出",
        M(
          vec("z"), mo("="), mt("[CLS]"),
          par(
            sub(mt("Transformer"), R(mn("6"), mt("&#160;层"))),
            par(sbsp(brc(sub(mi("w"), mi("k")), sub(vec("W"), mi("p")), sub(vec("z"), mi("k"))), R(mi("k"), mo("="), mn("1")), mi("K")))
          ),
          mo("∈"), R2048
        ),
        `先用投影 ${Mi(sub(vec("W"), mi("p")), mo(":"), sup(RR, mn("1024")), mo("→"), R2048)}（${Mi(mn("1024"), mo("×"), mn("2048"), mo("+"), mn("2048"), mo("="), mn("2,099,200"))} 参数，对应架构图的 2.10 M）升维，再与可学习的 [CLS] token 一起过 6 层 Post-Norm Transformer。权重 ${Mi(sub(mi("w"), mi("k")))} 在系综层如何注入以 <code>zao</code> 源码为准。`,
        "est"
      )}

      ${eq(
        "Post-Norm 残差块",
        M(
          prime(vec("h")), mo("="), mt("LN"), par(vec("h"), mo("+"), mt("MHA"), par(vec("h"))), mo(","), gap,
          vec("h"), mo("″"), mo("="), mt("LN"), par(prime(vec("h")), mo("+"), mt("FFN"), par(prime(vec("h"))))
        ),
        "d<sub>model</sub> = 2048，8 头，FFN 中间维 4096，激活为 GELU。Post-Norm 把 LayerNorm 放在残差相加之后。",
        "std"
      )}

      ${eq(
        "GELU 激活",
        M(
          mt("GELU"), par(mi("x")), mo("="), mi("x"), mi("Φ"), par(mi("x")), mo("="),
          frac(mi("x"), mn("2")), brk(mn("1"), mo("+"), fn("erf"), par(frac(mi("x"), sqrt(mn("2")))))
        ),
        "相比 ReLU 的硬截断，GELU 按标准正态累积分布 Φ 概率性地保留输入，梯度更平滑（Hendrycks &amp; Gimpel, 2016）。",
        "std"
      )}

      <h4>把「90.47% 的参数」算出来</h4>
      <p>用 PyTorch 标准 <code>TransformerEncoderLayer</code>（d = 2048，8 头，d<sub>ff</sub> = 4096）逐项数一遍：</p>
      ${eq(
        "单层参数量",
        M(
          sub(mi("P"), mt("layer")), mo("="),
          under(R(mn("4"), sq(mi("d")), mo("+"), mn("4"), mi("d")), mt("注意力 QKVO 权重+偏置")), mo("+"),
          under(R(mn("2"), mi("d"), sub(mi("d"), mt("ff")), mo("+"), sub(mi("d"), mt("ff")), mo("+"), mi("d")), mt("FFN 权重+偏置")), mo("+"),
          under(R(mn("4"), mi("d")), mt("2×LayerNorm")), mo("="), mn("33,576,960")
        ),
        "",
        "impl"
      )}
      ${eq(
        "六层合计与占比",
        M(
          mn("6"), mo("×"), mn("33,576,960"), mo("="), mn("201,461,760"), mo("≈"), mn("201.46"), mt("&#160;M"),
          mo("⟹"), frac(mn("201,461,760"), mn("222,692,486")), mo("≈"), mn("90.47"), mo("%")
        ),
        "与官方架构图标注的 201.46 M / 90.47% 精确吻合。换句话说：ZAO 九成以上的容量花在「如何融合构象系综」，而不是「如何读懂单个构象」——这正是它叫 4D 模型而不是 3D 模型的原因。",
        "impl"
      )}
      ${srcbar(["zao/model/ensemble_encoder.py", "(B, 10, 1024) → (B, 2048)", "CC ≥ 8.0 → BF16 · 更老的卡 → FP32"])}
      `,
    },

    // ------------------------------------------------------------------ 8 几何
    {
      id: "geometry",
      no: "8",
      tag: "Tab 1",
      title: "表征几何：L2 范数、余弦相似度与 PCA",
      keywords: "cosine 余弦 相似度 pca svd 主成分 降维 热力图 l2 范数 解释方差",
      html: `
      <p>「分子编码与分析」的三张图背后只有三个公式，都在 <code>app/server.py</code> 里用 NumPy 直接实现：</p>
      ${eq(
        "L2 范数（明细表的「L2 范数」列）",
        M(sub(nrm(vec("z")), mn("2")), mo("="), sqrt(sum(R(mi("i"), mo("="), mn("1")), mn("2048")), sq(sub(mi("z"), mi("i"))))),
        "",
        "impl"
      )}

      ${eq(
        "余弦相似度（热力图）",
        M(
          fn("cos"), par(vec("u"), mo(","), vec("v")), mo("="),
          frac(R(sup(vec("u"), mo("⊤")), vec("v")), R(nrm(vec("u")), nrm(vec("v")))),
          mo("∈"), brk(mo("−"), mn("1"), mo(","), mn("1"))
        ),
        "实现上先把每行单位化（范数 &lt; 1e-12 的行除以 1，避免除零），再做一次 Gram 矩阵乘法 <code>unit @ unit.T</code>，最后 clip 回 [−1, 1] 消除浮点溢出。热力图最多取前 60 个有效分子，保证交互流畅。",
        "impl"
      )}

      ${eq(
        "PCA（2D 化学空间投影）",
        M(
          sub(vec("X"), mi("c")), mo("="), vec("X"), mo("−"), vec("1"), sup(vec("μ"), mo("⊤")), mo(","), gap,
          sub(vec("X"), mi("c")), mo("="), vec("U"), vec("Σ"), sup(vec("V"), mo("⊤")), mo(","), gap,
          vec("Z"), mo("="), sub(vec("X"), mi("c")), sub(vec("V"), mn("2"))
        ),
        `直接对中心化矩阵做 SVD（<code>np.linalg.svd</code>），取右奇异矩阵的前两列 ${Mi(sub(vec("V"), mn("2")))} 做投影，等价于协方差矩阵的前两个特征向量，数值更稳定。`,
        "impl"
      )}
      ${eq(
        "解释方差比（图上 PC1 / PC2 的百分比）",
        M(
          sub(mi("r"), mi("i")), mo("="),
          frac(sq(sub(mi("σ"), mi("i"))), R(sum(mi("j")), sq(sub(mi("σ"), mi("j")))))
        ),
        "⚠️ 2,048 维压到 2 维，两个主成分的解释方差之和通常远低于 100%。<strong>PCA 图上的距离只能定性参考，定量判断请用余弦相似度矩阵</strong>——这是最常见的误读。",
        "impl"
      )}
      ${srcbar(["app/server.py · compute_pca_2d()", "app/server.py · compute_cosine_matrix()"])}
      ${jump("tab-btn-encode", "去生成热力图与 PCA")}
      `,
    },

    // ------------------------------------------------------------------ 9 骨架
    {
      id: "scaffold",
      no: "9",
      tag: "Tab 3",
      title: "Bemis-Murcko 骨架划分与数据泄漏控制",
      keywords: "scaffold murcko 骨架 划分 泄漏 leakage groupkfold groupshufflesplit 交叉验证",
      html: `
      <p>随机划分训练 / 测试集会让「同一母核的类似物」同时出现在两侧，模型只要记住母核就能拿高分，这是 QSAR 报告里最常见的乐观偏差来源。骨架划分强制把同骨架分子绑在同一折里。</p>

      ${eq(
        "Bemis-Murcko 骨架",
        M(cal("S"), par(mi("m")), mo("="), mt("环系"), par(mi("m")), mo("∪"), mt("连接环系的链"), par(mi("m"))),
        "删除所有侧链，保留环系与连接环系的链（Bemis &amp; Murcko, 1996）。<code>murcko</code> 模式保留杂原子与键级；<code>generic</code> 模式进一步把所有原子换成碳、所有键换成单键，聚类更粗、划分更严格。无环分子的骨架为空，界面显示为 (Acyclic)。",
        "std"
      )}

      ${eq(
        "分组约束",
        M(
          mo("∀"), mi("i"), mo(","), mi("j"), mo(":"), gap,
          cal("S"), par(sub(mi("m"), mi("i"))), mo("="), cal("S"), par(sub(mi("m"), mi("j"))), mo("⟹"),
          mt("fold"), par(mi("i")), mo("="), mt("fold"), par(mi("j"))
        ),
        "由 sklearn 的 <code>GroupKFold</code>（K 折）或 <code>GroupShuffleSplit</code>（单次 Train/Test，<code>random_state=42</code> 固定，可复现）保证。独特骨架数少于折数时，后端直接返回错误而不是悄悄降级；训练页开训前也做同样的检查。",
        "impl"
      )}

      ${eq(
        "最大簇占比（界面指标）",
        M(
          sub(mi("ρ"), mt("max")), mo("="),
          frac(
            R(under(fn("max"), mi("s")), abs(brc(mi("i"), mo(":"), cal("S"), par(sub(mi("m"), mi("i"))), mo("="), mi("s")))),
            mi("N")
          ),
          mo("×"), mn("100"), mo("%")
        ),
        `${Mi(sub(mi("ρ"), mt("max")))} 越大，数据集越被单一母核主导，骨架 CV 的折间方差通常也越大。建议在论文里同时报告它与独特骨架数。`,
        "impl"
      )}
      ${srcbar(["zao.scaffold_groups()", "app/server.py · POST /api/scaffold", "sklearn GroupKFold / GroupShuffleSplit"])}
      ${jump("tab-btn-scaffold", "去做骨架划分")}
      `,
    },

    // ------------------------------------------------------------------ 10 下游
    {
      id: "downstream",
      no: "10",
      tag: "Tab 2",
      title: "下游建模：SVM + LightGBM 软投票与 Optuna 调参",
      keywords: "svm svr rbf lightgbm 梯度提升 boosting 集成 投票 optuna tpe 调参 特征块",
      html: `
      <p><code>ZAORegressor</code> / <code>ZAOClassifier</code> 是「<strong>特征拼接 → 两个基学习器 → 软投票</strong>」的流水线，超参由 Optuna 搜索，评分用骨架分组交叉验证。ZAO 的 2,048 维向量在这里只是（很强的）一组特征，可与 ECFP4、MACCS、RDKit 描述符、Mordred 等「特征块」拼接，勾选「自动优选特征块」时，每个块是否启用也作为离散超参被搜索。</p>

      <h4>基学习器 1：RBF 核支持向量机</h4>
      ${eq(
        "ε-不敏感支持向量回归",
        M(
          under(fn("min"), R(vec("w"), mo(","), mi("b"), mo(","), vec("ξ"))), gap,
          frac(mn("1"), mn("2")), sq(nrm(vec("w"))), mo("+"), mi("C"),
          sum(R(mi("i"), mo("="), mn("1")), mi("n")), par(sub(mi("ξ"), mi("i")), mo("+"), sbsp(mi("ξ"), mi("i"), mo("∗"))), gap,
          mt("s.t."), gap, abs(sub(mi("y"), mi("i")), mo("−"), mi("f"), par(xi)), mo("≤"), mi("ε"), mo("+"), sub(mi("ξ"), mi("i"))
        ),
        `只有偏离真值超过 ${Mi(mi("ε"))} 的样本才产生损失，所以解是稀疏的（只有支持向量参与预测）。分类任务对应 SVC，思路相同。`,
        "std"
      )}
      ${eq(
        "RBF 核",
        M(mi("K"), par(vec("x"), mo(","), prime(vec("x"))), mo("="), fn("exp"), par(mo("−"), mi("γ"), sq(nrm(vec("x"), mo("−"), prime(vec("x")))))),
        "把 2,048 维向量隐式映射到无穷维特征空间。核方法天然适合「高维 + 小样本」，正是几十到几千条实验数据配分子表征的典型场景。",
        "std"
      )}

      <h4>基学习器 2：LightGBM 梯度提升</h4>
      ${eq(
        "第 t 棵树的二阶近似目标",
        M(
          sup(cal("L"), R(mo("("), mi("t"), mo(")"))), mo("≃"),
          sum(R(mi("i"), mo("="), mn("1")), mi("n")),
          brk(sub(mi("g"), mi("i")), sub(mi("f"), mi("t")), par(xi), mo("+"), frac(mn("1"), mn("2")), sub(mi("h"), mi("i")), sq(R(sub(mi("f"), mi("t")), par(xi)))),
          mo("+"), mi("Ω"), par(sub(mi("f"), mi("t")))
        ),
        `${Mi(sub(mi("g"), mi("i")))}、${Mi(sub(mi("h"), mi("i")))} 分别是损失对上一轮预测的一阶、二阶导数。`,
        "std"
      )}
      ${eq(
        "最优叶子权重与分裂增益",
        M(
          sbsp(mi("w"), mi("j"), mo("∗")), mo("="), R(mo("−"), frac(sub(mi("G"), mi("j")), R(sub(mi("H"), mi("j")), mo("+"), mi("λ")))), mo(","), gap,
          mt("Gain"), mo("="), frac(mn("1"), mn("2")),
          brk(
            frac(sq(sub(mi("G"), mi("L"))), R(sub(mi("H"), mi("L")), mo("+"), mi("λ"))), mo("+"),
            frac(sq(sub(mi("G"), mi("R"))), R(sub(mi("H"), mi("R")), mo("+"), mi("λ"))), mo("−"),
            frac(sq(par(sub(mi("G"), mi("L")), mo("+"), sub(mi("G"), mi("R")))), R(sub(mi("H"), mi("L")), mo("+"), sub(mi("H"), mi("R")), mo("+"), mi("λ")))
          ),
          mo("−"), mi("γ")
        ),
        "LightGBM 在此之上用 GOSS（保留大梯度样本、对小梯度样本采样）与 EFB（互斥特征捆绑）加速，并采用 leaf-wise 生长，在高维稀疏描述符上通常比 level-wise 收敛更快（Ke et al., 2017）。",
        "std"
      )}

      <h4>软投票集成</h4>
      ${eq(
        "回归与分类的融合",
        M(
          hat(mi("y")), mo("="), sum(mi("m")), sub(mi("α"), mi("m")), sub(hat(mi("y")), mi("m")), mo(","), gap,
          mi("p"), par(mi("c"), mo("∣"), vec("x")), mo("="), sum(mi("m")), sub(mi("α"), mi("m")), sub(mi("p"), mi("m")), par(mi("c"), mo("∣"), vec("x"))
        ),
        `${Mi(sub(mi("α"), mi("m")))} 为各基学习器的权重（投票器默认等权）。两个误差相关性较低的学习器（核方法 + 树模型）取平均，通常比任一单模型更稳健：偏差略升，方差明显下降。`,
        "std"
      )}

      <h4>Optuna 自动调参（TPE）</h4>
      ${eq(
        "树结构 Parzen 估计器",
        M(
          mi("p"), par(vec("x"), mo("∣"), mi("y")), mo("="),
          cases([
            [R(mi("l"), par(vec("x"))), R(mt("若&#160;"), mi("y"), mo("&lt;"), sup(mi("y"), mo("∗")))],
            [R(mi("g"), par(vec("x"))), R(mt("若&#160;"), mi("y"), mo("≥"), sup(mi("y"), mo("∗")))],
          ]),
          mo(","), gap, mt("EI"), par(vec("x")), mo("∝"), frac(R(mi("l"), par(vec("x"))), R(mi("g"), par(vec("x"))))
        ),
        "TPE 不直接建模 p(y|x)，而是分别建模「好结果」与「坏结果」的超参分布，再挑二者比值最大的点（Bergstra et al., 2011）。每次试验的评分是<strong>骨架分组交叉验证</strong>的分数，因此调参过程本身也不泄漏骨架信息。",
        "std"
      )}

      ${callout(
        "warn",
        "界面上的 Parity Plot 是训练集拟合，不是泛化能力",
        "训练页散点图画的是<strong>训练集内</strong>的实测-预测对。判断泛化请看 CV 分数；要报告论文级指标，请用 <code>examples/rigorous_benchmark_ablation.py</code> 在未见骨架的 Holdout 上评估。"
      )}
      ${srcbar(["ZAORegressor / ZAOClassifier", "app/server.py · POST /api/train", "n_trials · cv · search_blocks 界面参数"])}
      ${jump("tab-btn-train", "去训练一个模型")}
      `,
    },

    // ------------------------------------------------------------------ 11 指标
    {
      id: "metrics",
      no: "11",
      tag: "Tab 2",
      title: "评价指标定义",
      keywords: "metrics r2 rmse mae f1 accuracy roc auc 指标 决定系数 准确率",
      html: `
      <p>训练完成后界面给出的指标，逐条定义如下。回归任务显示 R² / RMSE / MAE，分类任务显示准确率与加权 F1；ROC-AUC 在界面里没有，需要走 CLI 脚本。</p>

      ${eq(
        "决定系数 R²",
        M(
          sup(mi("R"), mn("2")), mo("="), mn("1"), mo("−"),
          frac(
            R(sum(mi("i")), sq(par(sub(mi("y"), mi("i")), mo("−"), sub(hat(mi("y")), mi("i"))))),
            R(sum(mi("i")), sq(par(sub(mi("y"), mi("i")), mo("−"), bar(mi("y")))))
          )
        ),
        "可以为负：当模型比「永远预测均值」还差时。",
        "impl"
      )}

      ${eq(
        "RMSE 与 MAE",
        M(
          mt("RMSE"), mo("="), sqrt(frac(mn("1"), mi("n")), sum(mi("i")), sq(par(sub(mi("y"), mi("i")), mo("−"), sub(hat(mi("y")), mi("i"))))), mo(","), gap,
          mt("MAE"), mo("="), frac(mn("1"), mi("n")), sum(mi("i")), abs(sub(mi("y"), mi("i")), mo("−"), sub(hat(mi("y")), mi("i")))
        ),
        "RMSE 对大误差更敏感（平方惩罚），MAE 更抗离群点；并列报告能看出误差分布是否有长尾。",
        "impl"
      )}

      ${eq(
        "准确率与加权 F1",
        M(
          mt("Acc"), mo("="), frac(mn("1"), mi("n")), sum(mi("i")), mi("𝟙"), brk(sub(hat(mi("y")), mi("i")), mo("="), sub(mi("y"), mi("i"))), mo(","), gap,
          sub(mi("F"), mn("1")), mo("="), mn("2"), frac(R(mi("P"), mi("R")), R(mi("P"), mo("+"), mi("R"))), mo(","), gap,
          sbsp(mi("F"), mn("1"), mt("weighted")), mo("="), sum(mi("c")), frac(sub(mi("n"), mi("c")), mi("N")), sbsp(mi("F"), mn("1"), R(mo("("), mi("c"), mo(")")))
        ),
        `${Mi(mi("P"))} 为精确率，${Mi(mi("R"))} 为召回率；加权 F1 按各类样本数加权，缓解类别不平衡带来的误导（<code>zero_division=0</code>）。`,
        "impl"
      )}

      ${eq(
        "ROC-AUC 的概率解释（CLI）",
        M(mt("AUC"), mo("="), mi("P"), par(mi("s"), par(sup(vec("x"), mo("+"))), mo("&gt;"), mi("s"), par(sup(vec("x"), mo("−"))))),
        "随机取一个正样本和一个负样本，模型给正样本更高分的概率。不平衡数据集上应使用它（或 PR-AUC）而不是准确率；界面固定使用模型默认 scoring，要指定 <code>roc_auc</code> 请走 <code>examples/rigorous_benchmark_ablation.py</code>。",
        "std"
      )}
      ${srcbar(["sklearn.metrics · r2_score / root_mean_squared_error / mean_absolute_error / accuracy_score / f1_score", "app/server.py · start_train()"])}
      `,
    },

    // ------------------------------------------------------------------ 12 跃迁
    {
      id: "hopping",
      no: "12",
      tag: "CLI",
      title: "4D 骨架跃迁虚拟筛选判据",
      keywords: "scaffold hopping 骨架跃迁 tanimoto ecfp4 虚拟筛选 相似性 流式 memmap",
      html: `
      <p>骨架跃迁要找的是「<strong>长得不像、但行为像</strong>」的分子：2D 指纹相似度低（新母核，可绕开专利）而 ZAO 4D 相似度高（电子 / 几何性质接近）。</p>

      ${eq(
        "Tanimoto 系数（ECFP4 二进制指纹）",
        M(
          mi("T"), par(mi("A"), mo(","), mi("B")), mo("="), frac(abs(mi("A"), mo("∩"), mi("B")), abs(mi("A"), mo("∪"), mi("B"))),
          mo("="), frac(mi("c"), R(mi("a"), mo("+"), mi("b"), mo("−"), mi("c")))
        ),
        `${Mi(mi("a"))}、${Mi(mi("b"))} 为两个指纹各自置位的比特数，${Mi(mi("c"))} 为共同置位数（Rogers &amp; Hahn, 2010）。`,
        "std"
      )}

      ${eq(
        "筛选判据（默认阈值）",
        M(
          mt("Hit"), mo("="), brc(
            mi("x"), mo(":"), gap, fn("cos"), par(sub(vec("z"), mi("q")), mo(","), sub(vec("z"), mi("x"))), mo("≥"), mn("0.70"), gap, mo("∧"), gap,
            sub(mi("T"), mt("ECFP4")), par(mi("q"), mo(","), mi("x")), mo("≤"), mn("0.35")
          )
        ),
        `${Mi(vec("z"), mo("="), mt("ZAO 向量"))}，${Mi(mi("q"))} 为查询苗头化合物。两个阈值取自 <code>scaffold_hopping_screen.py</code> 的默认值，可通过脚本参数调整。`,
        "impl"
      )}

      ${eq(
        "大库流式编码的计算期内存",
        M(
          sub(mi("O"), mt("mem")), mo("="), mi("O"), par(mt("chunk_size"), mo("×"), mn("2048")), gap, mo("≪"), gap, mi("O"), par(mi("N"), mo("×"), mn("2048"))
        ),
        "<code>ZAOTransformer.stream()</code> + <code>numpy.memmap</code> 让编码期间的内存占用只与分块大小有关、与库规模无关，这是十万～百万级编码可行的原因；结果写入磁盘上的 memmap。",
        "std"
      )}
      ${srcbar(["examples/scaffold_hopping_screen.py", "examples/stream_encode_library.py"])}
      `,
    },

    // ------------------------------------------------------------------ 13 EGMOF
    {
      id: "egmof",
      no: "13",
      tag: "Tab 4",
      title: "EGMOF 条件扩散逆向生成与 WMSE 筛选",
      keywords: "egmof mof 扩散 diffusion ddpm ddim wmse 逆向生成 unet beam 采样 序列",
      html: `
      <p>「MOF 逆向生成」调用独立的 Rust ONNX 引擎 <code>egmof-rs</code>。从模型文件名可以看出三段式结构：<code>prop2desc_unet</code>（目标性质 → 描述符，扩散 UNet）、<code>desc2mof</code> 编解码器（描述符 → MOF 序列，Beam 解码，宽度即界面的 <code>topk</code>）、<code>mof2desc_encoder</code>（把生成的 MOF 回编码为描述符，用于自洽校验）。生成结果是形如 <code>topo+node+edge</code> 的序列，例如 <code>pcu+N101+E1</code>：拓扑 + 金属节点 + 连接边（可为目录中的已知有机单元，或全新的 SELFIES 配体）。</p>

      ${eq(
        "前向加噪过程（标准 DDPM）",
        M(
          mi("q"), par(sub(vec("x"), mi("t")), mo("∣"), sub(vec("x"), R(mi("t"), mo("−"), mn("1")))), mo("="),
          cal("N"), par(sub(vec("x"), mi("t")), mo(";"), gap, sqrt(mn("1"), mo("−"), sub(mi("β"), mi("t"))), sub(vec("x"), R(mi("t"), mo("−"), mn("1"))), mo(","), gap, sub(mi("β"), mi("t")), vec("I"))
        ),
        `${Mi(sub(vec("x"), mn("0")))} 是干净的描述符，逐步加噪到近似标准正态。`,
        "std"
      )}
      ${eq(
        "任意时刻的闭式解与训练目标",
        M(
          sub(vec("x"), mi("t")), mo("="), sqrt(sub(bar(mi("α")), mi("t"))), sub(vec("x"), mn("0")), mo("+"),
          sqrt(mn("1"), mo("−"), sub(bar(mi("α")), mi("t"))), vec("ε"), mo(","), gap,
          sub(bar(mi("α")), mi("t")), mo("="), prod(R(mi("s"), mo("="), mn("1"))), par(mn("1"), mo("−"), sub(mi("β"), mi("s")))
        )
        + M(
          cal("L"), mo("="), sub(mi("E"), R(sub(vec("x"), mn("0")), mo(","), vec("ε"), mo(","), mi("t"))),
          brk(sq(nrm(vec("ε"), mo("−"), sub(vec("ε"), mi("θ")), par(sub(vec("x"), mi("t")), mo(","), mi("t"), mo(","), mi("c")))))
        ),
        `网络 ${Mi(sub(vec("ε"), mi("θ")))} 学习从加噪样本里预测噪声；条件 ${Mi(mi("c"))} 就是界面上填的「目标性质」（如 H₂ 吸附 25.0 g/L）。以上为 ε-预测参数化的标准写法，EGMOF 的具体参数化以其源码为准（Ho et al., 2020）。`,
        "std"
      )}
      ${eq(
        "DDIM 采样（界面默认，确定性）",
        M(
          sub(vec("x"), R(mi("t"), mo("−"), mn("1"))), mo("="),
          sqrt(sub(bar(mi("α")), R(mi("t"), mo("−"), mn("1")))),
          par(frac(R(sub(vec("x"), mi("t")), mo("−"), sqrt(mn("1"), mo("−"), sub(bar(mi("α")), mi("t"))), sub(vec("ε"), mi("θ"))), sqrt(sub(bar(mi("α")), mi("t"))))), mo("+"),
          sqrt(mn("1"), mo("−"), sub(bar(mi("α")), R(mi("t"), mo("−"), mn("1")))), sub(vec("ε"), mi("θ"))
        ),
        "方差项取 0 时采样是确定性的，因此 DDIM 通常能在远少于 1000 步的条件下得到相近质量（Song et al., 2021），这也是界面默认 <code>sampler=ddim, steps=50</code> 的原因。切到 DDPM（1000 步标准采样）会在每步额外注入随机噪声，更慢，但样本更多样。",
        "std"
      )}

      ${eq(
        "WMSE 自洽性判据（示意）",
        M(
          mt("WMSE"), mo("="), frac(
            R(sum(mi("i")), sub(mi("w"), mi("i")), sq(par(sub(mi("d"), mi("i")), mo("−"), sub(hat(mi("d")), mi("i"))))),
            R(sum(mi("i")), sub(mi("w"), mi("i")))
          )
        ),
        `按管线结构推断：${Mi(sub(mi("d"), mi("i")))} 为扩散模型生成的目标描述符，${Mi(sub(hat(mi("d")), mi("i")))} 为把解码出的 MOF 序列经 <code>mof2desc</code> 回编码得到的描述符，两者越接近说明「生成的 MOF 确实对应所要求的性质」。<strong>权重 ${Mi(sub(mi("w"), mi("i")))} 的具体定义以 EGMOF 源码为准。</strong>界面的 <code>wmse_target</code>（默认 0.5）是通过阈值，日志里的 <code>Passed WMSE &lt; …</code> 统计的是通过率。`,
        "est"
      )}

      ${callout(
        "info",
        "WMSE 低 ≠ 实验上可合成",
        "它只衡量生成管线<strong>内部自洽</strong>，不保证热力学稳定性或可合成性。真实筛选还需要 .cif 组装、几何优化（MMFF94 / UFF / xTB），乃至 DFT 与合成可行性评估。"
      )}
      ${srcbar(["app/egmof_bridge.py · build_egmof_rs_command()", "POST /api/egmof/generate", "docs/guides/EGMOF_INTEGRATION.md"])}
      ${jump("tab-btn-egmof", "去 MOF 逆向生成")}
      `,
    },

    // ------------------------------------------------------------------ 14 封端
    {
      id: "capping",
      no: "14",
      tag: "Tab 4",
      title: "[Lr] 连接位点封端化学与置信度判定",
      keywords: "lr 封端 capping cooh pormake 配体 linker selfies 置信度 羧酸根",
      html: `
      <p>EGMOF 用虚原子 <code>[Lr]</code>（铹 Lawrencium，原子序数 103）标记有机配体与金属簇的连接点。ZAO 只接受合法闭合的有机分子，所以必须先把 <code>[Lr]</code> 换成化学上合理的端基。</p>

      ${eq(
        "auto 模式的封端规则",
        M(
          mt("cap"), par(mt("[Lr]"), mo("−"), mi("A")), mo("="),
          cases([
            [mt("−COOH"), R(mt("若&#160;"), mi("A"), mo("="), mt("C"))],
            [mt("−H"), R(mt("若&#160;"), mi("A"), mo("∈"), brc(mt("N"), mo(","), mt("O"), mo(","), mt("S")))],
          ])
        ),
        "依据是 PORMAKE 的组装约定：对羧酸根金属节点，羧基的碳与两个氧<strong>属于金属节点</strong>，所以配体碳上的连接点确实对应一个 −COOH；杂原子上的连接点则直接去金属化为 −H。另有 <code>cooh</code> / <code>h</code> / <code>ch3</code> 三种统一封端模式。",
        "impl"
      )}

      ${eq(
        "PORMAKE 连接点几何",
        M(sub(mi("r"), mt("X")), mo("≈"), mn("0.75"), mt("&#160;Å"), mo("≈"), frac(mn("1"), mn("2")), sub(mi("r"), mt("bond"))),
        "连接点 X 放在距所属原子约半个键长处；组装时节点与配体的两个 X 重合并各自删除，拼出一根完整的键。",
        "impl"
      )}

      <h4>封端置信度：为什么同样是 −COOH，有的标「近似」</h4>
      <p>内置目录的 534 个金属节点里只有约 297 个是<strong>纯羧酸根</strong>连接，其余是芳基 / 卟啉碳（如 <code>N100</code> 铁卟啉）、唑环碳、氮原子或混合方式。因此每个配体带一个置信度标签：</p>
      ${symbols([
        [`<code>high</code>`, "至少一个母体 MOF 只用羧酸根金属节点，−COOH 产物就是真实前驱体", "徽章「封端可信」"],
        [`<code>low</code>`, "所有母体 MOF 的金属节点都不是纯羧酸根，−COOH 只是近似", "徽章「封端近似」"],
        [`<code>unknown</code>`, "节点连接方式未知（如旧版目录）", "徽章「节点未知」"],
        [`<code>null</code>`, "未加 −COOH（全 −H，或用户强制 h / ch3）", "不显示徽章"],
      ], "封端置信度标签与含义对照表")}
      ${callout(
        "info",
        "能通过 RDKit 价键校验 ≠ 就是真实配体前驱体",
        "把生成式 MOF 工作流接到小分子模型时最容易被忽略的一点：化学合法性与化学正确性是两回事，所以目录 schema v2 显式记录了每个金属节点的 <code>metal_links</code> 类型。"
      )}
      ${srcbar(["app/egmof_bridge.py · cap_lr_smiles()", "app/data/egmof_organic_bbs.json (schema v2)", "scripts/build_egmof_bb_catalog.py"])}
      ${jump("tab-btn-egmof", "去提取并校验配体")}
      `,
    },

    // ------------------------------------------------------------------ 15 工程
    {
      id: "engineering",
      no: "15",
      tag: "工程",
      title: "显存、精度与批大小的工程权衡",
      keywords: "显存 vram 精度 fp32 bf16 batch size 工程 性能 吞吐 chunk n_jobs",
      html: `
      <p>界面默认 <code>batch_size=16</code>、<code>chunk_size=500</code>（Windows）/ <code>200</code>（WSL2）、<code>n_jobs=4</code> 不是随意选的，而是 8 GB 显存卡（如 RTX 2080）的安全区：该卡计算能力 &lt; 8.0，只能以 FP32 运行，官方默认的 <code>batch_size=256</code> 容易显存溢出。</p>

      ${eq(
        "权重显存",
        M(
          bf("M", "weights"), mo("="), mi("P"), mo("×"), mi("b"), gap, mo("⟹"), gap,
          mt("FP32:&#160;"), mn("222,692,486"), mo("×"), mn("4"), mo("≈"), mn("890"), mt("&#160;MB"), mo(","), gap,
          mt("BF16:&#160;"), mn("222,692,486"), mo("×"), mn("2"), mo("≈"), mn("445"), mt("&#160;MB")
        ),
        `${Mi(mi("P"))} 为参数量，${Mi(mi("b"))} 为每个参数的字节数。<strong>激活显存则随 ${Mi(mi("B"), mo("×"), mi("K"))} 线性增长</strong>——输入张量形状是 (B·K, 100, ·)，所以 <code>batch_size=16</code> 实际上一次要处理 160 张构象图。`,
        "impl"
      )}

      ${eq(
        "精度与计算能力",
        M(
          mt("dtype"), mo("="),
          cases([
            [mt("BF16"), R(mt("若&#160;CC&#160;"), mo("≥"), mn("8.0"), mt("&#160;（Ampere 及更新架构）"))],
            [mt("FP32"), R(mt("若&#160;CC&#160;"), mo("&lt;"), mn("8.0"), mt("&#160;（如 RTX 2080，CC 7.5）"))],
          ])
        ),
        "BF16 把权重显存减半并可使用 Tensor Core；更老的卡没有原生 BF16 支持，ZAO 回退 FP32。<strong>这只影响速度与显存，不影响表征的正确性。</strong>",
        "impl"
      )}

      ${callout(
        "info",
        "构象生成是 CPU 瓶颈，推理是 GPU 瓶颈",
        "Windows 原生引擎用 RDKit 多线程（<code>n_jobs</code>）生成构象；WSL2 引擎用 <code>nvMolKit</code> 把这一步也搬到 GPU，官方记录约 20× 构象加速。所以大库（千级以上）建议走 WSL2，小批量直接用本机引擎。"
      )}
      ${callout(
        "info",
        "切换引擎时会自动卸载模型",
        "两个引擎各自驻留一份权重会撑爆 8 GB 显存，因此切到 WSL2 或启动 EGMOF 前，后端会先释放本机驻留的 ZAO 模型与 CUDA / MPS 缓存（顶栏的「释放显存」按钮做的是同一件事）。"
      )}
      ${srcbar(["app/server.py · unload_windows_model()", "app/server.py · _pick_local_device()", "POST /api/unload"])}
      ${jump("tab-btn-system", "去看硬件与引擎状态")}
      `,
    },

    // ------------------------------------------------------------------ 16 参考
    {
      id: "references",
      no: "16",
      tag: "参考",
      title: "术语表与参考文献",
      keywords: "references 参考文献 术语 glossary 引用 论文 citation",
      html: `
      <h4>术语速查</h4>
      ${symbols([
        ["4D 表征", "3D 构象 × 构象系综的分子向量", "§0"],
        ["等变 / 不变", "输入旋转平移时，输出随之变换 / 保持不变", "§3"],
        ["骨架 (scaffold)", "删去侧链后的环系 + 连接链，用于分组划分", "§9"],
        ["特征块 (block)", "拼接进模型的一组描述符，如 ZAO、ECFP4、Mordred", "§10"],
        ["WMSE", "EGMOF 的生成自洽误差，低于阈值才视为通过", "§13"],
        ["[Lr]", "EGMOF 中标记配体与金属簇连接点的虚原子", "§14"],
      ], "术语速查与章节位置对照表")}

      <h4>参考文献</h4>
      <ol class="ref-list">
        <li>Halgren, T. A. Merck molecular force field. I–V. <em>J. Comput. Chem.</em> 17, 490–641 (1996).</li>
        <li>Riniker, S. &amp; Landrum, G. A. Better informed distance geometry: using what we know to improve conformation generation. <em>J. Chem. Inf. Model.</em> 55, 2562 (2015)；Wang, S., Witek, J., Landrum, G. A. &amp; Riniker, S. <em>J. Chem. Inf. Model.</em> 60, 2044 (2020)（ETKDGv3）。</li>
        <li>Satorras, V. G., Hoogeboom, E. &amp; Welling, M. E(n) equivariant graph neural networks. <em>ICML</em> (2021).</li>
        <li>Xu, K., Hu, W., Leskovec, J. &amp; Jegelka, S. How powerful are graph neural networks? <em>ICLR</em> (2019).</li>
        <li>Hendrycks, D. &amp; Gimpel, K. Gaussian error linear units (GELUs). arXiv:1606.08415 (2016).</li>
        <li>Bemis, G. W. &amp; Murcko, M. A. The properties of known drugs. 1. Molecular frameworks. <em>J. Med. Chem.</em> 39, 2887 (1996).</li>
        <li>Rogers, D. &amp; Hahn, M. Extended-connectivity fingerprints. <em>J. Chem. Inf. Model.</em> 50, 742 (2010).</li>
        <li>Ke, G. et al. LightGBM: a highly efficient gradient boosting decision tree. <em>NeurIPS</em> (2017).</li>
        <li>Akiba, T. et al. Optuna: a next-generation hyperparameter optimization framework. <em>KDD</em> (2019)；Bergstra, J. et al. Algorithms for hyper-parameter optimization. <em>NeurIPS</em> (2011)（TPE）。</li>
        <li>Ho, J., Jain, A. &amp; Abbeel, P. Denoising diffusion probabilistic models. <em>NeurIPS</em> (2020)；Song, J., Meng, C. &amp; Ermon, S. Denoising diffusion implicit models. <em>ICLR</em> (2021).</li>
        <li>Krenn, M. et al. Self-referencing embedded strings (SELFIES). <em>Mach. Learn.: Sci. Technol.</em> 1, 045024 (2020).</li>
        <li>ZAO 模型权重与代码：<a href="https://huggingface.co/syntheticgestalt/zao" target="_blank" rel="noopener">huggingface.co/syntheticgestalt/zao</a>（SG-TVAR-1.0 协议）。</li>
      </ol>
      ${callout(
        "warn",
        "关于本页的准确性",
        "ZAO 内部实现以官方 <code>zao</code> 包源码为准。本页中标注「依架构图整理」的公式是示意，不应被当作源码转写直接引用；标注「与代码一致」的公式可在本仓库源码中逐项核对。发现不一致，欢迎提 Issue。"
      )}
      `,
    },
  ];

  // ---------------------------------------------------------------------------
  // 渲染与交互
  // ---------------------------------------------------------------------------
  function sectionHtml(sec) {
    return `<article class="theory-section" id="th-${sec.id}" tabindex="-1">
      <header class="theory-section-head">
        <span class="theory-no">${sec.no}</span>
        <div><h3>${sec.title}</h3><span class="theory-tag">${sec.tag}</span></div>
      </header>
      <div class="theory-section-body">${sec.html}</div>
    </article>`;
  }

  function trTheory(key, vars, fallback) {
    if (typeof window !== "undefined" && window.ZAO_I18N && typeof window.ZAO_I18N.t === "function") {
      return window.ZAO_I18N.t(key, vars);
    }
    return fallback;
  }

  function activeSections() {
    if (
      typeof window !== "undefined" &&
      window.ZAO_I18N &&
      window.ZAO_I18N.getLang() === "en" &&
      Array.isArray(window.ZAO_THEORY_SECTIONS_EN)
    ) {
      return window.ZAO_THEORY_SECTIONS_EN;
    }
    return SECTIONS;
  }

  function bindBoltzmannDemo() {
    const root = document.getElementById("demo-boltzmann");
    if (!root) return;
    const energies = [0, 0.35, 0.8, 1.2, 1.9, 2.4, 3.3, 4.1, 5.0, 6.2];
    const slider = root.querySelector("input[type=range]");
    const tOut = root.querySelector(".demo-t");
    const bars = root.querySelector(".demo-bars");
    const stat = root.querySelector(".demo-stat");

    function draw() {
      const T = Number(slider.value);
      const eMin = Math.min(...energies);
      const w = energies.map((e) => Math.exp(-(e - eMin) / T));
      const z = w.reduce((a, b) => a + b, 0);
      const p = w.map((x) => x / z);
      const tFormatted = T.toFixed(2);
      tOut.textContent = tFormatted;
      slider.setAttribute("aria-valuetext", `${tFormatted} kcal/mol`);
      bars.innerHTML = p
        .map(
          (v, i) => `<div class="demo-bar">
            <span class="demo-bar-label">#${i + 1} · ${energies[i].toFixed(2)}</span>
            <div class="demo-bar-track"><div class="demo-bar-fill" style="width:${(v * 100).toFixed(1)}%"></div></div>
            <span class="demo-bar-val">${(v * 100).toFixed(1)}%</span>
          </div>`
        )
        .join("");
      const entropy = -p.reduce((a, v) => a + (v > 0 ? v * Math.log(v) : 0), 0);
      const neff = Math.exp(entropy).toFixed(2);
      stat.textContent = trTheory(
        "theory.boltz_stat",
        { neff, total: energies.length },
        `有效构象数 N_eff = exp(H) = ${neff} / ${energies.length}（H 为权重的香农熵；T 越小越集中在最低能构象）`
      );
    }

    slider.addEventListener("input", draw);
    root.querySelector(".demo-reset").addEventListener("click", () => {
      slider.value = "1";
      draw();
    });
    draw();
  }

  let theoryObserver = null;
  let globalListenersWired = false;
  let theoryDirty = true;
  let renderedLang = null;
  let theoryCountTimer = null;

  function isTheoryActive() {
    return document.getElementById("panel-theory")?.classList.contains("active") === true;
  }

  function currentTheoryLang() {
    return window.ZAO_I18N?.getLang ? window.ZAO_I18N.getLang() : "zh";
  }

  function gotoTheoryTarget(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    if (window.ZaoFocus && typeof window.ZaoFocus.focusProgrammatic === "function") {
      window.ZaoFocus.focusProgrammatic(el, { preventScroll: true });
    } else if (typeof el.focus === "function") {
      if (typeof el.hasAttribute === "function" && !el.hasAttribute("tabindex") && el.tabIndex < 0) {
        el.setAttribute("tabindex", "-1");
      }
      el.focus({ preventScroll: true });
    }
  }

  function ensureTheoryRendered(opts = {}) {
    if (theoryDirty || renderedLang !== currentTheoryLang()) {
      render(opts);
    }
  }

  function applyTheoryFilter(opts = {}) {
    const { debounceCount = false, silent = false } = opts;
    const search = document.getElementById("theory-search");
    const count = document.getElementById("theory-match-count");
    const toc = document.getElementById("theory-toc");
    const list = activeSections();
    const total = trTheory("theory.count_total", { n: list.length }, `共 ${list.length} 节`);
    const q = (search ? search.value : "").trim().toLowerCase();
    let shown = 0;
    list.forEach((s) => {
      const hit = !q || `${s.keywords} ${s.title} ${s.tag}`.toLowerCase().includes(q);
      document.getElementById(`th-${s.id}`)?.classList.toggle("hidden", !hit);
      toc?.querySelector(`[data-toc="${s.id}"]`)?.classList.toggle("hidden", !hit);
      if (hit) shown += 1;
    });
    if (count) {
      const nextText = q
        ? trTheory("theory.count_match", { shown, total: list.length }, `匹配 ${shown} / ${list.length} 节`)
        : total;
      clearTimeout(theoryCountTimer);
      const writeCount = () => {
        if (count.textContent === nextText) return;
        if (silent && window.ZAO_ANNOUNCE && typeof window.ZAO_ANNOUNCE.muteDuring === "function") {
          window.ZAO_ANNOUNCE.muteDuring(() => {
            count.textContent = nextText;
          });
        } else {
          count.textContent = nextText;
        }
      };
      if (debounceCount) {
        theoryCountTimer = setTimeout(writeCount, 300);
      } else {
        writeCount();
      }
    }
  }

  function render(opts = {}) {
    const body = document.getElementById("theory-body");
    const toc = document.getElementById("theory-toc");
    if (!body || !toc) return;
    const scroller = document.querySelector(".main-content");
    const list = activeSections();

    body.innerHTML = list.map(sectionHtml).join("");
    toc.innerHTML = list
      .map(
        (s) =>
          `<a class="toc-item" href="#th-${s.id}" data-toc="${s.id}"><span class="toc-no">${s.no}</span><span>${s.title}</span></a>`
      )
      .join("");

    toc.querySelectorAll(".toc-item").forEach((a) =>
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        gotoTheoryTarget(`th-${a.dataset.toc}`);
      })
    );
    body.querySelectorAll('a[href^="#th-"]').forEach((a) =>
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        gotoTheoryTarget(a.getAttribute("href").slice(1));
      })
    );
    body.querySelectorAll(".theory-jump").forEach((btn) =>
      btn.addEventListener("click", () => {
        const targetId = btn.dataset.jump;
        if (window.ZaoNav && typeof window.ZaoNav.activateTab === "function") {
          window.ZaoNav.activateTab(targetId, { focusTarget: "panel" });
        } else {
          document.getElementById(targetId)?.click();
        }
        scroller?.scrollTo({ top: 0, behavior: "smooth" });
      })
    );

    applyTheoryFilter({ silent: Boolean(opts.silent) });
    bindBoltzmannDemo();

    theoryDirty = false;
    renderedLang = currentTheoryLang();

    if (theoryObserver) {
      theoryObserver.disconnect();
      theoryObserver = null;
    }
    if ("IntersectionObserver" in window) {
      theoryObserver = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            const id = entry.target.id.replace(/^th-/, "");
            toc.querySelectorAll(".toc-item").forEach((a) => {
              const isActive = a.dataset.toc === id;
              a.classList.toggle("active", isActive);
              if (isActive) a.setAttribute("aria-current", "location");
              else a.removeAttribute("aria-current");
            });
          });
        },
        { root: scroller, rootMargin: "-10% 0px -75% 0px", threshold: 0 }
      );
      body.querySelectorAll(".theory-section").forEach((el) => theoryObserver.observe(el));
    }
  }

  function wireGlobalListeners() {
    if (globalListenersWired) return;
    globalListenersWired = true;

    const search = document.getElementById("theory-search");
    if (search) {
      search.addEventListener("input", () => {
        ensureTheoryRendered({ silent: true });
        applyTheoryFilter({ debounceCount: true });
      });
    }

    const tabBtn = document.getElementById("tab-btn-theory");
    if (tabBtn) {
      tabBtn.addEventListener("click", () => ensureTheoryRendered({ silent: true }));
    }
    window.addEventListener("zao-tab-change", (ev) => {
      if (ev?.detail?.panelId === "panel-theory" || isTheoryActive()) {
        ensureTheoryRendered({ silent: true });
      }
    });

    // 深链：#theory 打开本页签，#th-<章节id> 直达某一节（便于在 Issue / 论文里引用）。
    const openFromHash = () => {
      const m = /^#(theory|th-[a-z0-9-]+)$/.exec(location.hash);
      if (!m) return;
      const focusTarget = m[1] === "theory" ? "panel" : "none";
      if (window.ZaoNav && typeof window.ZaoNav.activateTab === "function") {
        window.ZaoNav.activateTab("tab-btn-theory", { focusTarget });
      } else {
        document.getElementById("tab-btn-theory")?.click();
      }
      ensureTheoryRendered({ silent: true });
      if (m[1] !== "theory") gotoTheoryTarget(m[1]);
    };
    window.addEventListener("hashchange", openFromHash);

    window.addEventListener("zao-lang-change", () => {
      theoryDirty = true;
      if (isTheoryActive()) {
        render({ silent: true });
      }
    });

    openFromHash();
    if (isTheoryActive()) {
      ensureTheoryRendered({ silent: true });
    }
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { SECTIONS };
  }
  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", wireGlobalListeners);
    } else {
      wireGlobalListeners();
    }
  }
})();
