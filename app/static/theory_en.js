/*
 * ZAO Molecular Workbench · English "Theory & Formulas" sections
 *
 * Offline MathML Core twin of app/static/theory.js (17 sections: 0–16).
 * Preserves the exact same provenance badges (impl / std / est), source chips,
 * internal anchors, tab jump buttons, and interactive Boltzmann demo.
 */
(() => {
  "use strict";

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

  function cases(rows) {
    const body = rows.map((r) => `<mtr>${r.map((c) => `<mtd>${c}</mtd>`).join("")}</mtr>`).join("");
    return R(mo("{"), `<mtable>${body}</mtable>`);
  }

  const M = (...c) => `<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">${R(...c)}</math>`;
  const Mi = (...c) => `<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML">${R(...c)}</math>`;

  const KIND = {
    impl: ["Matches Code", "Matches this repository's source code line-by-line (verifiable in the source bar below)."],
    std: ["Standard Form", "Standard textbook / paper formulation; ZAO or third-party libraries follow this design."],
    est: ["Architecture Note", "Schematic derived from official 2D diagrams and docs, not verbatim zao package code."],
  };

  const escAttr = (s) => String(s).replace(/<[^>]*>/g, "").replace(/"/g, "&quot;");

  function eq(title, mathHtml, note, kind) {
    const badge = kind
      ? `<span class="kind-badge kind-${kind}" title="${KIND[kind][1]}">${KIND[kind][0]}</span>`
      : "";
    const ariaLabel = title ? `Formula: ${escAttr(title)}` : "Mathematical formula";
    return `<figure class="eq-block">
      <div class="eq-head">${title ? `<span class="eq-title">${title}</span>` : ""}${badge}</div>
      <div class="eq-math" tabindex="0" role="region" aria-label="${ariaLabel}">${mathHtml}</div>
      ${note ? `<figcaption class="eq-note">${note}</figcaption>` : ""}
    </figure>`;
  }

  function symbols(rows, captionText = "Symbol and definition legend") {
    return `<div class="sym-table" tabindex="0" role="region" aria-label="${escAttr(captionText)}"><table class="data-table">
      <caption class="sr-only">${captionText}</caption>
      <thead><tr><th scope="col">Symbol</th><th scope="col">Meaning</th><th scope="col">Value / Location in Workbench</th></tr></thead>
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

  const hi = sub(vec("h"), mi("i"));
  const hj = sub(vec("h"), mi("j"));
  const xi = sub(vec("x"), mi("i"));
  const xj = sub(vec("x"), mi("j"));
  const xiP = sbsp(vec("x"), mi("i"), mo("′"));
  const hiP = sbsp(vec("h"), mi("i"), mo("′"));
  const mij = sub(vec("m"), R(mi("i"), mi("j")));
  const dk = sub(mi("d"), mi("k"));
  const R2048 = sup(RR, mn("2048"));
  const bf = (letter, subs) => sub(mi(letter), mt(subs));

  const SECTIONS_EN = [
    // ------------------------------------------------------------------ 0 Overview
    {
      id: "overview",
      no: "0",
      tag: "Overview",
      title: "From SMILES to 2,048-D 4D Embeddings: The 4-Stage Pipeline",
      keywords: "overview pipeline architecture parameters 4D weights",
      html: `
      <p>ZAO is a <strong>frozen-weight</strong> 4D (3D conformers × conformer ensemble) small-molecule foundation model. Every time you click "Run Encoding" or "Start Training" in the workbench, each SMILES passes through this pipeline to produce a 2,048-dimensional vector:</p>

      ${eq(
        "Overall Mapping",
        M(
          mi("f"), mo(":"), mt("SMILES"), mo("⟶"),
          sbsp(brc(sub(cal("C"), mi("k"))), R(mi("k"), mo("="), mn("1")), mi("K")),
          mo("⟶"), vec("z"), mo("∈"), R2048
        ),
        `${Mi(sub(cal("C"), mi("k")))} is the <em>k</em>-th 3D conformer (default ${Mi(mi("K"), mo("="), mn("10"))}), and ${Mi(vec("z"))} is the single molecule-level vector compressed from the ensemble. <strong>All 10 conformers share one output vector</strong> — that is what "4D" means: representing a conformational distribution rather than a single rigid pose.`,
        "est"
      )}

      <div class="stage-flow">
        ${stage("STAGE 0", "Conformer Generation", "Non-AI: ETKDGv3 sampling + MMFF94 minimization + energy sorting")}
        ${stage("STAGE 1", "Dual-Branch Conformer Encoder", "3D EGNN (equivariant) + 2D GIN (topology) → 64-Query pooling → RBF Transformer", "19.13 M · 8.59%")}
        ${stage("STAGE 2", "Ensemble Aggregation", "Boltzmann energy weighting + 6-layer wide Transformer (d = 2048)", "203.57 M · 91.41%")}
        ${stage("STAGE 3", "Downstream Outputs", "Similarity / PCA, QSAR modeling, scaffold hopping, multimodal fusion")}
      </div>

      <h4>Where the 223M Parameters Live</h4>
      <div class="param-bars">
        ${paramBar("6-layer Ensemble Transformer (STAGE 2 backbone)", "201.46 M", 90.47)}
        ${paramBar("3-layer RBF Distance Substructure Transformer", "15.76 M", 7.08)}
        ${paramBar("Projection / Query / Norm layers", "2.53 M", 1.13)}
        ${paramBar("3-layer 3D EGNN", "2.48 M", 1.11)}
        ${paramBar("3-layer 2D GIN", "0.47 M", 0.21)}
      </div>

      ${eq(
        "FP32 Weight Size",
        M(mn("222,692,486"), mo("×"), mn("4"), mt("&#160;B"), mo("="), mn("890,769,944"), mt("&#160;B"), mo("≈"), mn("890"), mt("&#160;MB")),
        "This is why first-time runs download ~890 MB from Hugging Face. GPUs with Compute Capability ≥ 8.0 run in BF16 (halving weight memory), while older cards and Apple MPS use FP32.",
        "impl"
      )}

      ${callout(
        "info",
        "How to Read This Page",
        `Want a quick start? Jump to <a href="#th-geometry">§8 Representation Geometry</a> (how cosine &amp; PCA work) and <a href="#th-metrics">§11 Metrics</a>. Writing methods? Read §1 → §7 in order. Working on MOFs? Jump to <a href="#th-egmof">§13</a>. Badges in each formula's corner indicate provenance (see legend above).`
      )}
      ${srcbar(["zao/model/", "app/server.py · get_windows_transformer()", "docs/architecture/zao_architecture_2d.html"])}
      ${jump("tab-btn-encode", "Try Encode & Analyze")}
      `,
    },

    // ------------------------------------------------------------------ 1 Domain
    {
      id: "domain",
      no: "1",
      tag: "Preprocess",
      title: "Chemical Domain Constraints & Molecule Standardization",
      keywords: "domain mw molecular weight mmff94 standardization salt NaN filter leakage",
      html: `
      <p>The model is only reliable inside its training distribution. The "Live Structure &amp; Domain Check" enforces these constraints upfront; out-of-domain molecules return <code>NaN</code> rows instead of unreliable vectors:</p>

      ${eq(
        "Eligibility Criterion",
        M(
          mt("eligible"), par(mi("m")), mo("⟺"),
          par(mn("100"), mo("&lt;"), mt("MW"), mo("&lt;"), mn("1000")), mo("∧"),
          par(sub(mi("N"), mt("atoms+H")), mo("≤"), mn("100")), mo("∧"),
          par(mt("MMFF94&#160;params&#160;exist")), mo("∧"),
          par(mi("E"), mo("∈"), brk(mo("−"), mn("300"), mo(","), mn("3000")))
        ),
        "The first three are checked immediately in the preview panel (<code>inspect_single_molecule()</code>); the energy window (kcal/mol) is enforced during conformer generation so unstable or un-embeddable molecules are rejected. MW is a strict open interval in Da; atom count includes explicit hydrogens.",
        "impl"
      )}

      <h4>Standardization</h4>
      <p>Before validation, SMILES are standardized by extracting the largest fragment, desalting, and neutralizing charges — creating an important experimental design rule:</p>
      ${callout(
        "warn",
        "Different Salt Forms Collapse to the Same Molecule",
        "Hydrochloride, sodium salt, and free-base forms map to the <strong>exact same standardized molecule</strong> and identical embeddings. Splitting different salts of the same compound across train and test causes hidden data leakage — use <code>examples/preflight_check.py</code> to catch salt duplicates."
      )}

      ${symbols([
        [Mi(mt("MW")), "Average molecular weight via RDKit <code>Descriptors.MolWt</code>", "Computed post-standardization; (100, 1000) Da"],
        [Mi(bf("N", "atoms+H")), "Total atom count including explicit hydrogens", "<code>Chem.AddHs(mol).GetNumAtoms()</code> ≤ 100"],
        [Mi(mi("E")), "MMFF94 conformer potential energy", "[−300, 3000] kcal/mol"],
      ], "Domain constraint symbols and definitions")}
      ${srcbar(["app/server.py · inspect_single_molecule()", "POST /api/inspect"])}
      ${jump("tab-btn-encode", "Go to Live Domain Check")}
      `,
    },

    // ------------------------------------------------------------------ 2 Conformer
    {
      id: "conformer",
      no: "2",
      tag: "STAGE 0",
      title: "Conformer Generation & MMFF94 Force-Field Energy",
      keywords: "conformer etkdg mmff94 force field energy rmsd nvmolkit rdkit electrostatic bond stretch",
      html: `
      <p>Stage 0 is pure <strong>classical physics</strong>, with no neural nets: ETKDGv3 samples K = 10 initial 3D conformers, which are minimized up to 1,000 steps under MMFF94 and sorted by energy. Both GPU (<code>nvMolKit</code> on WSL2) and CPU (multi-threaded RDKit) implement the same physics.</p>

      ${eq(
        "MMFF94 Total Energy",
        M(
          bf("E", "MMFF"), mo("="),
          bf("E", "B"), mo("+"), bf("E", "A"), mo("+"), bf("E", "BA"), mo("+"),
          bf("E", "OOP"), mo("+"), bf("E", "T"), mo("+"), bf("E", "vdW"), mo("+"), bf("E", "Q")
        ),
        "Seven terms in order: bond stretching, angle bending, stretch-bend coupling, out-of-plane bending, torsion, van der Waals, and electrostatics (Halgren, 1996). Below are the two terms that shape geometry most directly.",
        "std"
      )}

      ${eq(
        "Bond Stretching (with Cubic & Quartic Corrections)",
        M(
          bf("E", "B"), mo("="), mn("143.9325"), frac(sub(mi("k"), mt("b")), mn("2")),
          sq(R(fn("Δ"), mi("r"))),
          par(
            mn("1"), mo("+"), sub(mi("c"), mi("s")), fn("Δ"), mi("r"), mo("+"),
            frac(mn("7"), mn("12")), sq(sub(mi("c"), mi("s"))), sq(R(fn("Δ"), mi("r")))
          )
        ),
        `${Mi(fn("Δ"), mi("r"), mo("="), mi("r"), mo("−"), sub(mi("r"), mn("0")))} is bond-length deviation from equilibrium; ${Mi(sub(mi("c"), mi("s")), mo("="), R(mo("−"), mn("2")))} Å⁻¹ is the cubic stretch constant. Higher-order terms improve restoring forces beyond the harmonic regime.`,
        "std"
      )}

      ${eq(
        "Buffered Electrostatic Term",
        M(
          bf("E", "Q"), mo("="), mn("332.0716"),
          sum(R(mi("i"), mo("&lt;"), mi("j"))),
          frac(
            R(sub(mi("q"), mi("i")), sub(mi("q"), mi("j"))),
            R(mi("D"), sup(par(sub(mi("R"), R(mi("i"), mi("j"))), mo("+"), mi("δ")), mi("n")))
          )
        ),
        `${Mi(mi("δ"), mo("="), mn("0.05"))} Å is the buffering constant preventing divergence at close contact; ${Mi(mi("n"), mo("="), mn("1"))} uses constant dielectric ${Mi(mi("D"))}. MMFF partial charges ${Mi(sub(mi("q"), mi("i")))} also feed into Stage 1 atom features.`,
        "std"
      )}

      ${eq(
        "Conformer Diversity (Heavy-Atom RMSD)",
        M(
          mt("RMSD"), par(mi("A"), mo(","), mi("B")), mo("="),
          sqrt(
            frac(mn("1"), bf("N", "heavy")),
            under(fn("min"), R(vec("R"), mo(","), vec("t"))),
            sum(R(mi("i"), mo("="), mn("1")), bf("N", "heavy")),
            sq(nrm(sbsp(vec("x"), mi("i"), mi("A")), mo("−"), par(vec("R"), sbsp(vec("x"), mi("i"), mi("B")), mo("+"), vec("t"))))
          )
        ),
        "Optimal rigid alignment (rotation R, translation t) followed by root-mean-square deviation over heavy atoms. Official architecture notes report a mean heavy-atom RMSD of ~1.81 Å across conformers of the same molecule during pretraining.",
        "std"
      )}

      ${callout(
        "warn",
        "GPU Conformers Are Not Bit-Reproducible",
        "<code>nvMolKit</code> GPU RNG streams and reduction orders introduce tiny run-to-run differences. For strict ablations or benchmarks, <strong>encode once and reuse the saved <code>.npy</code></strong>."
      )}
      ${srcbar(["ETKDGv3 + MMFF94 minimization", "UI num_conformers defaults to 10", "nvMolKit (WSL2) / RDKit (Windows · macOS)"])}
      ${jump("tab-btn-encode", "Adjust num_conformers")}
      `,
    },

    // ------------------------------------------------------------------ 3 EGNN
    {
      id: "egnn",
      no: "3",
      tag: "STAGE 1",
      title: "3D Geometry Branch: E(3)-Equivariant GNN (EGNN)",
      keywords: "egnn equivariant 3D geometry message passing E(3) rotation translation",
      html: `
      <p>A 3-layer EGNN (2.48 M parameters, hidden = 256, k = 16 neighbors, built on <code>egnn-pytorch</code>) passes messages directly over 3D coordinates. Its key property is <strong>equivariance</strong>: rotating or translating a molecule leaves scalar features invariant while rotating coordinates identically, eliminating pose-augmentation overhead. Below is the standard form (Satorras et al., 2021).</p>

      ${eq(
        "Edge Message",
        M(
          mij, mo("="), sub(mi("φ"), mi("e")),
          par(hi, mo(","), hj, mo(","), sq(nrm(xi, mo("−"), xj)), mo(","), sub(mi("a"), R(mi("i"), mi("j"))))
        ),
        `Depends only on <strong>squared pairwise distances</strong> (rotation-invariant) rather than absolute coordinates. ${Mi(sub(mi("a"), R(mi("i"), mi("j"))))} encodes 5 bond-type edge features.`,
        "std"
      )}

      ${eq(
        "Coordinate Update (Equivariant)",
        M(
          xiP, mo("="), xi, mo("+"), mi("C"),
          sum(R(mi("j"), mo("≠"), mi("i"))),
          par(xi, mo("−"), xj), sub(mi("φ"), mi("x")), par(mij)
        ),
        `Coordinates move strictly along relative displacement vectors scaled by a scalar, ensuring global rotations/translations commute with the update. ${Mi(mi("C"), mo("="), mn("1"), mo("/"), par(mi("N"), mo("−"), mn("1")))} normalizes by atom count.`,
        "std"
      )}

      ${eq(
        "Node Update (Invariant)",
        M(
          sub(vec("m"), mi("i")), mo("="),
          sum(R(mi("j"), mo("∈"), cal("N"), par(mi("i")))), mij, gap,
          hiP, mo("="), sub(mi("φ"), mi("h")), par(hi, mo(","), sub(vec("m"), mi("i")))
        ),
        "k = 16 neighbor cutoff reduces message-passing complexity from O(N²) to O(Nk).",
        "std"
      )}

      ${eq(
        "Equivariance Constraint",
        M(
          mi("f"), par(vec("R"), vec("x"), mo("+"), vec("t"), mo(","), vec("h")), mo("="),
          par(vec("R"), sub(mi("f"), vec("x")), par(vec("x"), mo(","), vec("h")), mo("+"), vec("t"), mo(","), gap, sub(mi("f"), vec("h")), par(vec("x"), mo(","), vec("h")))
        ),
        `Holds for any orthogonal rotation/reflection ${Mi(vec("R"), mo("∈"), mi("O"), par(mn("3")))} and translation ${Mi(vec("t"))}. Inputs combine 7 atom features + 9 local geometry terms (chirality, angles, dihedrals) + 5 bond types.`,
        "std"
      )}
      ${srcbar(["egnn-pytorch · 3 layers · hidden_dim=256 · k=16", "Input feats (B·K,100,7) · coors (B·K,100,3)", "Output h_out (B·K,100,256)"])}
      `,
    },

    // ------------------------------------------------------------------ 4 GIN
    {
      id: "gin",
      no: "4",
      tag: "STAGE 1",
      title: "2D Topology Branch: Graph Isomorphism Network (GIN)",
      keywords: "gin graph isomorphism 2D topology weisfeiler-lehman WL bond broadcast",
      html: `
      <p>A 3-layer GIN (0.47 M parameters) inspects only the <strong>2D molecular graph</strong> (atoms + 5 bond types) without 3D coordinates. Since bond topology is invariant across conformers, GIN runs <strong>once per molecule</strong> and broadcasts to all 10 conformers (~10× compute savings).</p>

      ${eq(
        "GIN Aggregation (Xu et al., 2019)",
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
        `Using <strong>sum</strong> aggregation (instead of mean/max) with learnable ${Mi(mi("ε"))} gives GIN the full discriminative power of the 1-WL graph isomorphism test — explaining its sensitivity to scaffold topology.`,
        "std"
      )}

      ${callout(
        "info",
        "Why Combine 3D + 2D?",
        "The 3D branch tracks spatial proximity, while the 2D branch tracks covalent connectivity. When flexible chains fold, bonded atoms can sit far from non-bonded neighbors; pooling both branches preserves topology and 3D context together."
      )}
      ${srcbar(["MolGraphEncoder · 3 layers · 5 bond-type embeddings", "Output h_gin (B·K,100,256)"])}
      `,
    },

    // ------------------------------------------------------------------ 5 Query
    {
      id: "query",
      no: "5",
      tag: "STAGE 1",
      title: "64-Query Substructure Cross-Attention & 3D Centroids",
      keywords: "query cross attention substructure pooling centroid variable length",
      html: `
      <p>Atom counts vary (≤ 100), yet downstream layers need fixed-size tensors. ZAO uses 64 <strong>learnable orthogonal queries</strong> to cross-attend over combined 3D + 2D atom features, compressing variable-length atoms into 64 learned "substructure slots".</p>

      ${eq(
        "Cross-Attention Pooling",
        M(
          vec("Z"), mo("="), fn("softmax"),
          par(frac(R(vec("Q"), sup(vec("K"), mo("⊤"))), sqrt(dk))), vec("V"), gap,
          vec("Q"), mo("="), vec("S"), sub(vec("W"), mi("q")), mo(","), gap,
          vec("K"), mo("="), vec("H"), sub(vec("W"), mi("k")), mo(","), gap,
          vec("V"), mo("="), vec("H"), sub(vec("W"), mi("v"))
        ),
        `${Mi(vec("S"), mo("∈"), sup(RR, R(mn("64"), mo("×"), mi("d"))))} holds 64 orthogonally initialized queries; ${Mi(vec("H"))} concatenates EGNN and GIN atom features. ${Mi(vec("Z"))} always has 64 rows regardless of molecule size.`,
        "est"
      )}

      ${eq(
        "Substructure 3D Centroids & Distance Matrix (Schematic)",
        M(
          sub(vec("c"), mi("q")), mo("="), sum(mi("i")), sub(mi("a"), R(mi("q"), mi("i"))), xi, mo(","), gap,
          sub(mi("D"), R(mi("q"), mi("p"))), mo("="), nrm(sub(vec("c"), mi("q")), mo("−"), sub(vec("c"), mi("p")))
        ),
        `Official docs state "simultaneously computes 64 substructure 3D centroids and pairwise Euclidean distances (64×64)". Using normalized attention weights ${Mi(sub(mi("a"), R(mi("q"), mi("i"))))} illustrates this natural construction; ${Mi(vec("D"))} then feeds the distance-biased Transformer — <strong>injecting 3D geometry directly into self-attention</strong>.`,
        "est"
      )}
      ${srcbar(["64 orthogonal learnable queries · 0.42 M params (0.19%)", "Outputs 64 substructure vectors + 64×64 centroid distances"])}
      `,
    },

    // ------------------------------------------------------------------ 6 RBF
    {
      id: "rbf",
      no: "6",
      tag: "STAGE 1",
      title: "RBF Distance-Biased Attention & Single-Conformer Vector",
      keywords: "rbf gaussian distance bias attention transformer cls single conformer",
      html: `
      <p>Standard Transformers only attend by feature similarity. ZAO adds a <strong>3D spatial distance bias</strong> to attention logits so nearby substructures interact more strongly.</p>

      ${eq(
        "Gaussian RBF Expansion (16 Centers, 0–20 Å)",
        M(
          sub(mi("ψ"), mi("k")), par(mi("d")), mo("="),
          fn("exp"), par(mo("−"), frac(sq(par(mi("d"), mo("−"), sub(mi("μ"), mi("k")))), R(mn("2"), sq(mi("σ"))))),
          mo(","), gap, mi("k"), mo("="), mn("1"), mo(","), mo("…"), mo(","), mn("16")
        ),
        "Expands a scalar distance into 16 smooth radial bins covering 0–20 Å — far easier for attention layers to learn than a raw scalar distance.",
        "est"
      )}

      ${eq(
        "Distance-Biased Self-Attention (Schematic)",
        M(
          vec("A"), mo("="), fn("softmax"),
          par(frac(R(vec("Q"), sup(vec("K"), mo("⊤"))), sqrt(dk)), mo("+"), vec("B")), mo(","), gap,
          sub(mi("B"), R(mi("q"), mi("p"))), mo("="),
          sum(R(mi("k"), mo("="), mn("1")), mn("16")), sub(mi("w"), mi("k")), sub(mi("ψ"), mi("k")), par(sub(mi("D"), R(mi("q"), mi("p"))))
        ),
        `${Mi(sub(mi("w"), mi("k")))} are learnable weights: smaller distance → stronger RBF response → higher attention weight. Exact per-head parameterization follows the <code>zao</code> source.`,
        "est"
      )}

      ${eq(
        "Single-Conformer Embedding",
        M(
          sub(vec("z"), mi("k")), mo("="), mt("[CLS]"),
          par(sub(mt("Transformer"), R(mn("3"), mt("&#160;layers"))), par(vec("Z"), mo(","), vec("B"))),
          mo("∈"), sup(RR, mn("1024"))
        ),
        "After a 3-layer Transformer (d = 1024, 8 heads, 15.76 M parameters), taking the [CLS] token yields a 1,024-D vector per conformer: shape (B, 10, 1024).",
        "est"
      )}
      ${srcbar(["16-center Gaussian RBF · 0–20 Å", "3-layer Transformer d=1024 · 8 heads · 15.76 M (7.08%)"])}
      `,
    },

    // ------------------------------------------------------------------ 7 Ensemble
    {
      id: "ensemble",
      no: "7",
      tag: "STAGE 2",
      title: "Boltzmann Energy Weighting & 6-Layer Ensemble Transformer (90% Params)",
      keywords: "boltzmann energy weighting softmax ensemble transformer parameters gelu postnorm temperature",
      html: `
      <p>Not all 10 conformers contribute equally: lower-energy poses occur much more frequently in solution. ZAO weights conformers by the <strong>Boltzmann distribution</strong> rather than taking a uniform average.</p>
      ${eq(
        "Energy Weighting (T = 1.0)",
        M(
          sub(mi("w"), mi("k")), mo("="),
          frac(
            R(fn("exp"), par(mo("−"), frac(R(sub(mi("E"), mi("k")), mo("−"), bf("E", "min")), mi("T")))),
            R(sum(R(mi("j"), mo("="), mn("1")), mi("K")), fn("exp"), par(mo("−"), frac(R(sub(mi("E"), mi("j")), mo("−"), bf("E", "min")), mi("T"))))
          )
        ),
        `Equivalently ${Mi(vec("w"), mo("="), fn("softmax"), par(mo("−"), par(vec("E"), mo("−"), bf("E", "min")), mo("/"), mi("T")))}; subtracting ${Mi(bf("E", "min"))} keeps exponentials numerically stable. As T → 0 only the global minimum survives; as T → ∞ weights approach uniform average. Default T = 1.0 kcal/mol.`,
        "est"
      )}

      <div class="demo" id="demo-boltzmann">
        <div class="demo-head"><strong>Interactive Demo · Drag temperature T to watch 10 conformer weights shift</strong><span class="muted-text">Synthetic energies (kcal/mol, sorted ascending)</span></div>
        <div class="demo-controls">
          <label for="demo-boltzmann-t">Temperature T (kcal/mol) =</label>
          <input id="demo-boltzmann-t" type="range" min="0.05" max="10" step="0.05" value="1" aria-valuetext="1.00 kcal/mol" />
          <span class="demo-t">1.00</span>
          <button type="button" class="btn btn-secondary btn-sm demo-reset">Reset to ZAO Default T = 1.0</button>
        </div>
        <div class="demo-bars"></div>
        <div class="demo-stat" role="status" aria-live="polite"></div>
      </div>

      ${eq(
        "Ensemble Transformer Input & Output",
        M(
          vec("z"), mo("="), mt("[CLS]"),
          par(
            sub(mt("Transformer"), R(mn("6"), mt("&#160;layers"))),
            par(sbsp(brc(sub(mi("w"), mi("k")), sub(vec("W"), mi("p")), sub(vec("z"), mi("k"))), R(mi("k"), mo("="), mn("1")), mi("K")))
          ),
          mo("∈"), R2048
        ),
        `First projects ${Mi(sub(vec("W"), mi("p")), mo(":"), sup(RR, mn("1024")), mo("→"), R2048)} (${Mi(mn("1024"), mo("×"), mn("2048"), mo("+"), mn("2048"), mo("="), mn("2,099,200"))} params, 2.10 M), then processes the weighted sequence + [CLS] through 6 Post-Norm Transformer layers.`,
        "est"
      )}

      ${eq(
        "Post-Norm Residual Block",
        M(
          prime(vec("h")), mo("="), mt("LN"), par(vec("h"), mo("+"), mt("MHA"), par(vec("h"))), mo(","), gap,
          vec("h"), mo("″"), mo("="), mt("LN"), par(prime(vec("h")), mo("+"), mt("FFN"), par(prime(vec("h"))))
        ),
        "d<sub>model</sub> = 2048, 8 heads, FFN hidden dim 4096, GELU activation. Post-Norm applies LayerNorm after residual addition.",
        "std"
      )}

      ${eq(
        "GELU Activation",
        M(
          mt("GELU"), par(mi("x")), mo("="), mi("x"), mi("Φ"), par(mi("x")), mo("="),
          frac(mi("x"), mn("2")), brk(mn("1"), mo("+"), fn("erf"), par(frac(mi("x"), sqrt(mn("2")))))
        ),
        "Smooth probabilistic gating via the standard normal CDF Φ instead of ReLU's hard cutoff (Hendrycks &amp; Gimpel, 2016).",
        "std"
      )}

      <h4>Accounting for the "90.47% of Parameters"</h4>
      <p>Counting PyTorch's standard <code>TransformerEncoderLayer</code> (d = 2048, 8 heads, d<sub>ff</sub> = 4096) term by term:</p>
      ${eq(
        "Parameters per Layer",
        M(
          sub(mi("P"), mt("layer")), mo("="),
          under(R(mn("4"), sq(mi("d")), mo("+"), mn("4"), mi("d")), mt("Attention QKVO weights+bias")), mo("+"),
          under(R(mn("2"), mi("d"), sub(mi("d"), mt("ff")), mo("+"), sub(mi("d"), mt("ff")), mo("+"), mi("d")), mt("FFN weights+bias")), mo("+"),
          under(R(mn("4"), mi("d")), mt("2×LayerNorm")), mo("="), mn("33,576,960")
        ),
        "",
        "impl"
      )}
      ${eq(
        "6-Layer Total & Share",
        M(
          mn("6"), mo("×"), mn("33,576,960"), mo("="), mn("201,461,760"), mo("≈"), mn("201.46"), mt("&#160;M"),
          mo("⟹"), frac(mn("201,461,760"), mn("222,692,486")), mo("≈"), mn("90.47"), mo("%")
        ),
        "Matches the architecture diagram's 201.46 M / 90.47% exactly. Over 90% of ZAO's capacity is dedicated to <strong>fusing the conformational ensemble</strong> rather than encoding single conformers — which is why it is a 4D foundation model.",
        "impl"
      )}
      ${srcbar(["zao/model/ensemble_encoder.py", "(B, 10, 1024) → (B, 2048)", "CC ≥ 8.0 → BF16 · Older GPUs / MPS → FP32"])}
      `,
    },

    // ------------------------------------------------------------------ 8 Geometry
    {
      id: "geometry",
      no: "8",
      tag: "Tab 1",
      title: "Representation Geometry: L2 Norm, Cosine Similarity & PCA",
      keywords: "cosine similarity pca svd dimensionality reduction heatmap l2 norm explained variance",
      html: `
      <p>The three visualizations in "Encode &amp; Analyze" rest on three NumPy formulas implemented in <code>app/server.py</code>:</p>
      ${eq(
        "L2 Norm (Table Column)",
        M(sub(nrm(vec("z")), mn("2")), mo("="), sqrt(sum(R(mi("i"), mo("="), mn("1")), mn("2048")), sq(sub(mi("z"), mi("i"))))),
        "",
        "impl"
      )}

      ${eq(
        "Cosine Similarity (Heatmap)",
        M(
          fn("cos"), par(vec("u"), mo(","), vec("v")), mo("="),
          frac(R(sup(vec("u"), mo("⊤")), vec("v")), R(nrm(vec("u")), nrm(vec("v")))),
          mo("∈"), brk(mo("−"), mn("1"), mo(","), mn("1"))
        ),
        "Normalizes rows (dividing norms &lt; 1e-12 by 1 to avoid NaN), computes <code>unit @ unit.T</code>, and clips to [−1, 1] to remove floating-point overshoot. Heatmap caps at the first 60 valid molecules for snappy UI.",
        "impl"
      )}

      ${eq(
        "PCA (2D Chemical Space Projection)",
        M(
          sub(vec("X"), mi("c")), mo("="), vec("X"), mo("−"), vec("1"), sup(vec("μ"), mo("⊤")), mo(","), gap,
          sub(vec("X"), mi("c")), mo("="), vec("U"), vec("Σ"), sup(vec("V"), mo("⊤")), mo(","), gap,
          vec("Z"), mo("="), sub(vec("X"), mi("c")), sub(vec("V"), mn("2"))
        ),
        `Centers embeddings and projects onto the first two right singular vectors ${Mi(sub(vec("V"), mn("2")))} via <code>np.linalg.svd</code> — numerically cleaner than explicit covariance eigendecomposition.`,
        "impl"
      )}
      ${eq(
        "Explained Variance Ratio (PC1 / PC2 %)",
        M(
          sub(mi("r"), mi("i")), mo("="),
          frac(sq(sub(mi("σ"), mi("i"))), R(sum(mi("j")), sq(sub(mi("σ"), mi("j")))))
        ),
        "⚠️ Compressing 2,048 dimensions to 2D captures only part of total variance. <strong>Treat PCA distances qualitatively and use cosine similarity for quantitative decisions</strong>.",
        "impl"
      )}
      ${srcbar(["app/server.py · compute_pca_2d()", "app/server.py · compute_cosine_matrix()"])}
      ${jump("tab-btn-encode", "Generate Heatmap & PCA")}
      `,
    },

    // ------------------------------------------------------------------ 9 Scaffold
    {
      id: "scaffold",
      no: "9",
      tag: "Tab 3",
      title: "Bemis–Murcko Scaffold Split & Leakage Control",
      keywords: "scaffold murcko split leakage groupkfold groupshufflesplit cross validation",
      html: `
      <p>Random train/test splits place close analogues of the same core on both sides, letting models memorize cores and inflating metrics. Scaffold splitting forces all molecules sharing a scaffold into the same fold.</p>

      ${eq(
        "Bemis–Murcko Scaffold",
        M(cal("S"), par(mi("m")), mo("="), mt("rings"), par(mi("m")), mo("∪"), mt("linkers"), par(mi("m"))),
        "Strips terminal side chains while retaining ring systems and connecting linkers (Bemis &amp; Murcko, 1996). <code>murcko</code> preserves heteroatoms and bond orders; <code>generic</code> converts all atoms to carbon and bonds to single (stricter). Acyclic molecules show as (Acyclic).",
        "std"
      )}

      ${eq(
        "Group-Isolation Constraint",
        M(
          mo("∀"), mi("i"), mo(","), mi("j"), mo(":"), gap,
          cal("S"), par(sub(mi("m"), mi("i"))), mo("="), cal("S"), par(sub(mi("m"), mi("j"))), mo("⟹"),
          mt("fold"), par(mi("i")), mo("="), mt("fold"), par(mi("j"))
        ),
        "Enforced via sklearn <code>GroupKFold</code> (K-fold) or <code>GroupShuffleSplit</code> (fixed <code>random_state=42</code>). If unique scaffolds are fewer than requested folds, the backend returns an explicit error instead of silently leaking.",
        "impl"
      )}

      ${eq(
        "Largest Cluster Share (UI Metric)",
        M(
          sub(mi("ρ"), mt("max")), mo("="),
          frac(
            R(under(fn("max"), mi("s")), abs(brc(mi("i"), mo(":"), cal("S"), par(sub(mi("m"), mi("i"))), mo("="), mi("s")))),
            mi("N")
          ),
          mo("×"), mn("100"), mo("%")
        ),
        `Higher ${Mi(sub(mi("ρ"), mt("max")))} means a single core dominates the dataset, increasing fold-to-fold CV variance. Always report both unique scaffold count and largest cluster share in benchmarks.`,
        "impl"
      )}
      ${srcbar(["zao.scaffold_groups()", "app/server.py · POST /api/scaffold", "sklearn GroupKFold / GroupShuffleSplit"])}
      ${jump("tab-btn-scaffold", "Open Scaffold Split")}
      `,
    },

    // ------------------------------------------------------------------ 10 Downstream
    {
      id: "downstream",
      no: "10",
      tag: "Tab 2",
      title: "Downstream Modeling: SVM + LightGBM Soft Voting & Optuna",
      keywords: "svm svr rbf lightgbm gradient boosting ensemble voting optuna tpe tuning feature blocks",
      html: `
      <p><code>ZAORegressor</code> / <code>ZAOClassifier</code> implements "<strong>feature concatenation → two base learners → soft voting</strong>", tuned by Optuna using scaffold-grouped CV. ZAO's 2,048-D embedding can be concatenated with ECFP4, MACCS, RDKit, and Mordred blocks; enabling "Auto-Select Feature Blocks" searches block inclusion jointly.</p>

      <h4>Base Learner 1: RBF-Kernel SVM</h4>
      ${eq(
        "ε-Insensitive Support Vector Regression",
        M(
          under(fn("min"), R(vec("w"), mo(","), mi("b"), mo(","), vec("ξ"))), gap,
          frac(mn("1"), mn("2")), sq(nrm(vec("w"))), mo("+"), mi("C"),
          sum(R(mi("i"), mo("="), mn("1")), mi("n")), par(sub(mi("ξ"), mi("i")), mo("+"), sbsp(mi("ξ"), mi("i"), mo("∗"))), gap,
          mt("s.t."), gap, abs(sub(mi("y"), mi("i")), mo("−"), mi("f"), par(xi)), mo("≤"), mi("ε"), mo("+"), sub(mi("ξ"), mi("i"))
        ),
        `Only samples outside the ${Mi(mi("ε"))}-tube incur loss, yielding sparse support vectors. Classification uses SVC analogously.`,
        "std"
      )}
      ${eq(
        "RBF Kernel",
        M(mi("K"), par(vec("x"), mo(","), prime(vec("x"))), mo("="), fn("exp"), par(mo("−"), mi("γ"), sq(nrm(vec("x"), mo("−"), prime(vec("x")))))),
        "Implicitly maps 2,048-D vectors to an infinite-dimensional space — well-suited to high-dimensional, small-to-medium experimental chemistry datasets.",
        "std"
      )}

      <h4>Base Learner 2: LightGBM Gradient Boosting</h4>
      ${eq(
        "Second-Order Tree Objective at Step t",
        M(
          sup(cal("L"), R(mo("("), mi("t"), mo(")"))), mo("≃"),
          sum(R(mi("i"), mo("="), mn("1")), mi("n")),
          brk(sub(mi("g"), mi("i")), sub(mi("f"), mi("t")), par(xi), mo("+"), frac(mn("1"), mn("2")), sub(mi("h"), mi("i")), sq(R(sub(mi("f"), mi("t")), par(xi)))),
          mo("+"), mi("Ω"), par(sub(mi("f"), mi("t")))
        ),
        `Where ${Mi(sub(mi("g"), mi("i")))} and ${Mi(sub(mi("h"), mi("i")))} are first and second derivatives of the loss with respect to current predictions.`,
        "std"
      )}
      ${eq(
        "Optimal Leaf Weight & Split Gain",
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
        "LightGBM accelerates training via GOSS, EFB, and leaf-wise growth — converging quickly on high-dimensional descriptors (Ke et al., 2017).",
        "std"
      )}

      <h4>Soft-Voting Ensemble</h4>
      ${eq(
        "Blended Prediction",
        M(
          hat(mi("y")), mo("="), sum(mi("m")), sub(mi("α"), mi("m")), sub(hat(mi("y")), mi("m")), mo(","), gap,
          mi("p"), par(mi("c"), mo("∣"), vec("x")), mo("="), sum(mi("m")), sub(mi("α"), mi("m")), sub(mi("p"), mi("m")), par(mi("c"), mo("∣"), vec("x"))
        ),
        `Averaging diverse error modes (kernel + boosted trees) with weights ${Mi(sub(mi("α"), mi("m")))} reduces variance and stabilizes generalization across scaffolds.`,
        "std"
      )}

      <h4>Optuna Tuning (TPE)</h4>
      ${eq(
        "Tree-Structured Parzen Estimator",
        M(
          mi("p"), par(vec("x"), mo("∣"), mi("y")), mo("="),
          cases([
            [R(mi("l"), par(vec("x"))), R(mt("if&#160;"), mi("y"), mo("&lt;"), sup(mi("y"), mo("∗")))],
            [R(mi("g"), par(vec("x"))), R(mt("if&#160;"), mi("y"), mo("≥"), sup(mi("y"), mo("∗")))],
          ]),
          mo(","), gap, mt("EI"), par(vec("x")), mo("∝"), frac(R(mi("l"), par(vec("x"))), R(mi("g"), par(vec("x"))))
        ),
        "Models hyperparameter densities for good vs. bad trials separately and maximizes their ratio (Bergstra et al., 2011). Every trial scores on <strong>scaffold-grouped CV</strong>, preventing leakage during tuning.",
        "std"
      )}

      ${callout(
        "warn",
        "The Parity Plot Shows Training Fit, Not Test Generalization",
        "The scatter plot in Tab 4 reflects <strong>in-sample training fit</strong>. Judge generalization by CV scores, or run <code>examples/rigorous_benchmark_ablation.py</code> for an unseen-scaffold holdout test."
      )}
      ${srcbar(["ZAORegressor / ZAOClassifier", "app/server.py · POST /api/train", "n_trials · cv · search_blocks"])}
      ${jump("tab-btn-train", "Train a Model")}
      `,
    },

    // ------------------------------------------------------------------ 11 Metrics
    {
      id: "metrics",
      no: "11",
      tag: "Tab 2",
      title: "Evaluation Metrics",
      keywords: "metrics r2 rmse mae f1 accuracy roc auc determination coefficient",
      html: `
      <p>Exact definitions of the metrics reported after training: R² / RMSE / MAE for regression, Accuracy &amp; weighted F1 for classification (use the CLI scripts for ROC-AUC).</p>

      ${eq(
        "Coefficient of Determination (R²)",
        M(
          sup(mi("R"), mn("2")), mo("="), mn("1"), mo("−"),
          frac(
            R(sum(mi("i")), sq(par(sub(mi("y"), mi("i")), mo("−"), sub(hat(mi("y")), mi("i"))))),
            R(sum(mi("i")), sq(par(sub(mi("y"), mi("i")), mo("−"), bar(mi("y")))))
          )
        ),
        "Can be negative whenever predictions perform worse than always predicting the sample mean.",
        "impl"
      )}

      ${eq(
        "RMSE & MAE",
        M(
          mt("RMSE"), mo("="), sqrt(frac(mn("1"), mi("n")), sum(mi("i")), sq(par(sub(mi("y"), mi("i")), mo("−"), sub(hat(mi("y")), mi("i"))))), mo(","), gap,
          mt("MAE"), mo("="), frac(mn("1"), mi("n")), sum(mi("i")), abs(sub(mi("y"), mi("i")), mo("−"), sub(hat(mi("y")), mi("i")))
        ),
        "RMSE penalizes large outliers quadratically while MAE reflects median-scale typical errors; reporting both reveals tail errors.",
        "impl"
      )}

      ${eq(
        "Accuracy & Weighted F1",
        M(
          mt("Acc"), mo("="), frac(mn("1"), mi("n")), sum(mi("i")), mi("𝟙"), brk(sub(hat(mi("y")), mi("i")), mo("="), sub(mi("y"), mi("i"))), mo(","), gap,
          sub(mi("F"), mn("1")), mo("="), mn("2"), frac(R(mi("P"), mi("R")), R(mi("P"), mo("+"), mi("R"))), mo(","), gap,
          sbsp(mi("F"), mn("1"), mt("weighted")), mo("="), sum(mi("c")), frac(sub(mi("n"), mi("c")), mi("N")), sbsp(mi("F"), mn("1"), R(mo("("), mi("c"), mo(")")))
        ),
        `${Mi(mi("P"))} = precision, ${Mi(mi("R"))} = recall; weighted F1 weights per-class F1 by class support (<code>zero_division=0</code>).`,
        "impl"
      )}

      ${eq(
        "Probabilistic Interpretation of ROC-AUC (CLI)",
        M(mt("AUC"), mo("="), mi("P"), par(mi("s"), par(sup(vec("x"), mo("+"))), mo("&gt;"), mi("s"), par(sup(vec("x"), mo("−"))))),
        "Probability that a randomly drawn positive scores higher than a randomly drawn negative. Preferred for imbalanced datasets via <code>examples/rigorous_benchmark_ablation.py</code>.",
        "std"
      )}
      ${srcbar(["sklearn.metrics · r2_score / root_mean_squared_error / mean_absolute_error / accuracy_score / f1_score", "app/server.py · start_train()"])}
      `,
    },

    // ------------------------------------------------------------------ 12 Hopping
    {
      id: "hopping",
      no: "12",
      tag: "CLI",
      title: "4D Scaffold-Hopping Virtual Screening Criteria",
      keywords: "scaffold hopping tanimoto ecfp4 virtual screening similarity streaming memmap",
      html: `
      <p>Scaffold hopping finds molecules that "<strong>look different in 2D, yet act alike in 4D</strong>": low 2D fingerprint similarity (novel core) paired with high ZAO 4D similarity.</p>

      ${eq(
        "Tanimoto Coefficient (ECFP4 Binary Fingerprint)",
        M(
          mi("T"), par(mi("A"), mo(","), mi("B")), mo("="), frac(abs(mi("A"), mo("∩"), mi("B")), abs(mi("A"), mo("∪"), mi("B"))),
          mo("="), frac(mi("c"), R(mi("a"), mo("+"), mi("b"), mo("−"), mi("c")))
        ),
        `Where ${Mi(mi("a"))} and ${Mi(mi("b"))} count set bits in each fingerprint and ${Mi(mi("c"))} counts shared bits (Rogers &amp; Hahn, 2010).`,
        "std"
      )}

      ${eq(
        "Screening Criterion (Defaults)",
        M(
          mt("Hit"), mo("="), brc(
            mi("x"), mo(":"), gap, fn("cos"), par(sub(vec("z"), mi("q")), mo(","), sub(vec("z"), mi("x"))), mo("≥"), mn("0.70"), gap, mo("∧"), gap,
            sub(mi("T"), mt("ECFP4")), par(mi("q"), mo(","), mi("x")), mo("≤"), mn("0.35")
          )
        ),
        `${Mi(vec("z"))} = ZAO vector and ${Mi(mi("q"))} = query hit. Thresholds match defaults in <code>scaffold_hopping_screen.py</code> and can be tuned via CLI flags.`,
        "impl"
      )}

      ${eq(
        "Constant Memory for Streaming Encoding",
        M(
          sub(mi("O"), mt("mem")), mo("="), mi("O"), par(mt("chunk_size"), mo("×"), mn("2048")), gap, mo("≪"), gap, mi("O"), par(mi("N"), mo("×"), mn("2048"))
        ),
        "<code>ZAOTransformer.stream()</code> + <code>numpy.memmap</code> keeps peak RAM proportional only to <code>chunk_size</code> rather than total library size N, enabling 100k–1M molecule runs.",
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
      title: "EGMOF Conditional Diffusion & WMSE Filtering",
      keywords: "egmof mof diffusion ddpm ddim wmse inverse design unet beam sampling sequence",
      html: `
      <p>"EGMOF Design" invokes the standalone Rust ONNX engine <code>egmof-rs</code> in three stages: <code>prop2desc_unet</code> (target property → descriptor via diffusion), <code>desc2mof</code> encoder/decoder (descriptor → MOF sequence via Beam Search of width <code>topk</code>), and <code>mof2desc_encoder</code> (re-encodes generated MOFs for self-consistency). Outputs look like <code>pcu+N101+E1</code> (topology + metal SBU + organic/edge linker).</p>

      ${eq(
        "Forward Noising Process (Standard DDPM)",
        M(
          mi("q"), par(sub(vec("x"), mi("t")), mo("∣"), sub(vec("x"), R(mi("t"), mo("−"), mn("1")))), mo("="),
          cal("N"), par(sub(vec("x"), mi("t")), mo(";"), gap, sqrt(mn("1"), mo("−"), sub(mi("β"), mi("t"))), sub(vec("x"), R(mi("t"), mo("−"), mn("1"))), mo(","), gap, sub(mi("β"), mi("t")), vec("I"))
        ),
        `Gradually corrupts a clean descriptor ${Mi(sub(vec("x"), mn("0")))} toward a standard isotropic Gaussian.`,
        "std"
      )}
      ${eq(
        "Closed-Form Marginals & Training Objective",
        M(
          sub(vec("x"), mi("t")), mo("="), sqrt(sub(bar(mi("α")), mi("t"))), sub(vec("x"), mn("0")), mo("+"),
          sqrt(mn("1"), mo("−"), sub(bar(mi("α")), mi("t"))), vec("ε"), mo(","), gap,
          sub(bar(mi("α")), mi("t")), mo("="), prod(R(mi("s"), mo("="), mn("1"))), par(mn("1"), mo("−"), sub(mi("β"), mi("s")))
        )
        + M(
          cal("L"), mo("="), sub(mi("E"), R(sub(vec("x"), mn("0")), mo(","), vec("ε"), mo(","), mi("t"))),
          brk(sq(nrm(vec("ε"), mo("−"), sub(vec("ε"), mi("θ")), par(sub(vec("x"), mi("t")), mo(","), mi("t"), mo(","), mi("c")))))
        ),
        `Network ${Mi(sub(vec("ε"), mi("θ")))} predicts noise given noisy state, step t, and target property condition ${Mi(mi("c"))} (e.g. 25.0 g/L H₂ uptake) (Ho et al., 2020).`,
        "std"
      )}
      ${eq(
        "DDIM Sampling (Deterministic Default)",
        M(
          sub(vec("x"), R(mi("t"), mo("−"), mn("1"))), mo("="),
          sqrt(sub(bar(mi("α")), R(mi("t"), mo("−"), mn("1")))),
          par(frac(R(sub(vec("x"), mi("t")), mo("−"), sqrt(mn("1"), mo("−"), sub(bar(mi("α")), mi("t"))), sub(vec("ε"), mi("θ"))), sqrt(sub(bar(mi("α")), mi("t"))))), mo("+"),
          sqrt(mn("1"), mo("−"), sub(bar(mi("α")), R(mi("t"), mo("−"), mn("1")))), sub(vec("ε"), mi("θ"))
        ),
        "Setting variance to 0 makes DDIM deterministic so ~50 steps rival 1,000-step DDPM (Song et al., 2021) — why defaults use <code>sampler=ddim, steps=50</code>.",
        "std"
      )}

      ${eq(
        "WMSE Self-Consistency Criterion (Schematic)",
        M(
          mt("WMSE"), mo("="), frac(
            R(sum(mi("i")), sub(mi("w"), mi("i")), sq(par(sub(mi("d"), mi("i")), mo("−"), sub(hat(mi("d")), mi("i"))))),
            R(sum(mi("i")), sub(mi("w"), mi("i")))
          )
        ),
        `Compares diffused target descriptor ${Mi(sub(mi("d"), mi("i")))} with re-encoded MOF descriptor ${Mi(sub(hat(mi("d")), mi("i")))}. Lower WMSE (below <code>wmse_target</code> = 0.5) indicates higher cycle consistency.`,
        "est"
      )}

      ${callout(
        "info",
        "Low WMSE ≠ Experimental Synthesizability",
        "WMSE only measures internal model consistency, not thermodynamic stability or synthetic feasibility. Always follow up with .cif assembly, geometry optimization (MMFF94 / UFF / xTB), and DFT / chemical review."
      )}
      ${srcbar(["app/egmof_bridge.py · build_egmof_rs_command()", "POST /api/egmof/generate", "docs/guides/EGMOF_INTEGRATION.md"])}
      ${jump("tab-btn-egmof", "Open EGMOF Design")}
      `,
    },

    // ------------------------------------------------------------------ 14 Capping
    {
      id: "capping",
      no: "14",
      tag: "Tab 4",
      title: "[Lr] Attachment Capping Chemistry & Confidence Flags",
      keywords: "lr capping cooh pormake linker selfies confidence carboxylate",
      html: `
      <p>EGMOF marks metal-cluster attachment points using the dummy atom <code>[Lr]</code> (Lawrencium, Z = 103). Because ZAO expects valid closed-shell organic molecules, <code>[Lr]</code> is replaced with chemically sensible terminal groups.</p>

      ${eq(
        "Auto Capping Rules",
        M(
          mt("cap"), par(mt("[Lr]"), mo("−"), mi("A")), mo("="),
          cases([
            [mt("−COOH"), R(mt("if&#160;"), mi("A"), mo("="), mt("C"))],
            [mt("−H"), R(mt("if&#160;"), mi("A"), mo("∈"), brc(mt("N"), mo(","), mt("O"), mo(","), mt("S")))],
          ])
        ),
        "Matches PORMAKE conventions: for carboxylate metal nodes, the carboxylate carbon &amp; oxygens belong to the node, so C-attached linkers correspond to −COOH acids; heteroatom links demetallate to −H. Uniform <code>cooh</code> / <code>h</code> / <code>ch3</code> modes are also available.",
        "impl"
      )}

      ${eq(
        "PORMAKE Attachment Geometry",
        M(sub(mi("r"), mt("X")), mo("≈"), mn("0.75"), mt("&#160;Å"), mo("≈"), frac(mn("1"), mn("2")), sub(mi("r"), mt("bond"))),
        "Dummy site X sits at roughly half a bond length from its anchor atom; assembly overlaps and removes paired dummy atoms to form a covalent/coordination bond.",
        "impl"
      )}

      <h4>Cap Confidence: Why Some −COOH Caps Are Flagged "Approx Cap"</h4>
      <p>Out of 534 catalog metal nodes, ~297 are <strong>pure carboxylate</strong> connectors; others bind via aryl/porphyrin carbons (e.g. <code>N100</code>), azolates, or nitrogens. Linkers carry a confidence badge:</p>
      ${symbols([
        [`<code>high</code>`, "At least one parent MOF uses pure carboxylate metal nodes — −COOH is exact", "Badge: Exact Cap"],
        [`<code>low</code>`, "No parent MOF uses pure carboxylate nodes — −COOH is approximate", "Badge: Approx Cap"],
        [`<code>unknown</code>`, "Node link class missing (legacy catalog)", "Badge: Unknown Node"],
        [`<code>null</code>`, "No −COOH applied (all −H, or user forced h / ch3)", "No badge shown"],
      ], "Cap confidence badges and meanings")}
      ${callout(
        "info",
        "RDKit Validity ≠ True Precursor Chemistry",
        "Valence validity alone does not guarantee chemical precursor correctness when bridging MOF linkers to small-molecule foundation models — catalog schema v2 tracks <code>metal_links</code> explicitly."
      )}
      ${srcbar(["app/egmof_bridge.py · cap_lr_smiles()", "app/data/egmof_organic_bbs.json (schema v2)", "scripts/build_egmof_bb_catalog.py"])}
      ${jump("tab-btn-egmof", "Extract & Validate Linkers")}
      `,
    },

    // ------------------------------------------------------------------ 15 Engineering
    {
      id: "engineering",
      no: "15",
      tag: "Ops",
      title: "Memory, Precision & Batch-Size Engineering Tradeoffs",
      keywords: "vram memory precision fp32 bf16 batch size engineering throughput chunk n_jobs",
      html: `
      <p>Workbench defaults (<code>batch_size=16</code>, <code>chunk_size=500</code> local / <code>200</code> WSL2, <code>n_jobs=4</code>) sit comfortably inside 8 GB GPUs (e.g. RTX 2080 in FP32) and 16 GB Apple Silicon Macs, avoiding OOM from the library's raw <code>batch_size=256</code> default.</p>

      ${eq(
        "Weight Memory Footprint",
        M(
          bf("M", "weights"), mo("="), mi("P"), mo("×"), mi("b"), gap, mo("⟹"), gap,
          mt("FP32:&#160;"), mn("222,692,486"), mo("×"), mn("4"), mo("≈"), mn("890"), mt("&#160;MB"), mo(","), gap,
          mt("BF16:&#160;"), mn("222,692,486"), mo("×"), mn("2"), mo("≈"), mn("445"), mt("&#160;MB")
        ),
        `Where ${Mi(mi("P"))} is parameter count and ${Mi(mi("b"))} is bytes per weight. <strong>Activation memory scales linearly with ${Mi(mi("B"), mo("×"), mi("K"))}</strong> — input shape is (B·K, 100, ·), so <code>batch_size=16</code> processes 160 conformer graphs per forward pass.`,
        "impl"
      )}

      ${eq(
        "Precision vs. Compute Capability",
        M(
          mt("dtype"), mo("="),
          cases([
            [mt("BF16"), R(mt("if&#160;CC&#160;"), mo("≥"), mn("8.0"), mt("&#160;(Ampere or newer)"))],
            [mt("FP32"), R(mt("if&#160;CC&#160;"), mo("&lt;"), mn("8.0"), mt("&#160;(e.g. RTX 2080, MPS)"))],
          ])
        ),
        "BF16 halves weight footprint on Ampere+ CUDA GPUs; older GPUs and Apple MPS run FP32. <strong>This affects speed and memory only, not representation quality.</strong>",
        "impl"
      )}

      ${callout(
        "info",
        "Conformer Generation Is CPU-Bound; Inference Is GPU/MPS-Bound",
        "On macOS and native Windows, RDKit generates conformers across CPU threads (<code>n_jobs</code>) while PyTorch runs on MPS/CUDA. WSL2 + <code>nvMolKit</code> moves conformers onto NVIDIA GPUs (~20× speedup on large libraries)."
      )}
      ${callout(
        "info",
        "Automatic Model Unloading Between Engines",
        "Before switching to WSL2 or launching EGMOF, the backend frees any resident ZAO model and clears CUDA/MPS caches (the same action as clicking 'Free VRAM' in the top bar)."
      )}
      ${srcbar(["app/server.py · unload_windows_model()", "app/server.py · _pick_local_device()", "POST /api/unload"])}
      ${jump("tab-btn-system", "Inspect Hardware & Engine Status")}
      `,
    },

    // ------------------------------------------------------------------ 16 References
    {
      id: "references",
      no: "16",
      tag: "Refs",
      title: "Glossary & References",
      keywords: "references glossary citation papers",
      html: `
      <h4>Quick Glossary</h4>
      ${symbols([
        ["4D Embedding", "Molecule-level vector aggregated over 3D conformers × ensemble", "§0"],
        ["Equivariant / Invariant", "Rotates/translates identically with input vs. stays unchanged", "§3"],
        ["Scaffold", "Ring systems + linkers after removing side chains", "§9"],
        ["Feature Block", "Descriptor set concatenated into downstream models (ZAO, ECFP4, Mordred)", "§10"],
        ["WMSE", "EGMOF generation cycle-consistency error; lower is better", "§13"],
        ["[Lr]", "Dummy attachment atom marking metal-cluster links in EGMOF", "§14"],
      ], "Quick glossary terms and section references")}

      <h4>References</h4>
      <ol class="ref-list">
        <li>Halgren, T. A. Merck molecular force field. I–V. <em>J. Comput. Chem.</em> 17, 490–641 (1996).</li>
        <li>Riniker, S. &amp; Landrum, G. A. Better informed distance geometry. <em>J. Chem. Inf. Model.</em> 55, 2562 (2015); Wang, S. et al. <em>J. Chem. Inf. Model.</em> 60, 2044 (2020) (ETKDGv3).</li>
        <li>Satorras, V. G., Hoogeboom, E. &amp; Welling, M. E(n) equivariant graph neural networks. <em>ICML</em> (2021).</li>
        <li>Xu, K., Hu, W., Leskovec, J. &amp; Jegelka, S. How powerful are graph neural networks? <em>ICLR</em> (2019).</li>
        <li>Hendrycks, D. &amp; Gimpel, K. Gaussian error linear units (GELUs). arXiv:1606.08415 (2016).</li>
        <li>Bemis, G. W. &amp; Murcko, M. A. The properties of known drugs. 1. Molecular frameworks. <em>J. Med. Chem.</em> 39, 2887 (1996).</li>
        <li>Rogers, D. &amp; Hahn, M. Extended-connectivity fingerprints. <em>J. Chem. Inf. Model.</em> 50, 742 (2010).</li>
        <li>Ke, G. et al. LightGBM: a highly efficient gradient boosting decision tree. <em>NeurIPS</em> (2017).</li>
        <li>Akiba, T. et al. Optuna. <em>KDD</em> (2019); Bergstra, J. et al. TPE. <em>NeurIPS</em> (2011).</li>
        <li>Ho, J. et al. Denoising diffusion probabilistic models. <em>NeurIPS</em> (2020); Song, J. et al. DDIM. <em>ICLR</em> (2021).</li>
        <li>Krenn, M. et al. Self-referencing embedded strings (SELFIES). <em>Mach. Learn.: Sci. Technol.</em> 1, 045024 (2020).</li>
        <li>ZAO weights &amp; code: <a href="https://huggingface.co/syntheticgestalt/zao" target="_blank" rel="noopener">huggingface.co/syntheticgestalt/zao</a> (SG-TVAR-1.0 license).</li>
      </ol>
      ${callout(
        "warn",
        "Accuracy Note",
        "Exact ZAO internals follow the upstream <code>zao</code> package. Formulas badged 'Architecture Note' are conceptual schematics and should not be cited as verbatim code; formulas badged 'Matches Code' can be verified directly in this repo."
      )}
      `,
    },
  ];

  if (typeof window !== "undefined") {
    window.ZAO_THEORY_SECTIONS_EN = SECTIONS_EN;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { SECTIONS_EN };
  }
})();
