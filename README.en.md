# ZAO Molecular Workbench

[简体中文](README.md) · **English**

[![CI](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/FelixJiashengFu/zao-workbench)](https://github.com/FelixJiashengFu/zao-workbench/releases)
[![MIT](https://img.shields.io/badge/workbench-MIT-green.svg)](LICENSE)
![Python 3.12 recommended](https://img.shields.io/badge/Python-3.12-blue.svg)

A local browser and desktop-window interface for SyntheticGestalt ZAO, a model that represents small molecules using multiple conformers. The workbench brings structure checks, molecular encoding, embedding library analysis, property modeling, scaffold splitting, and run history into one place. It runs a local FastAPI service and ships its UI and theory assets with the repository.

**v0.10.0 · 2026-12-15** Send a selected 3D conformer from Molecular Studio to WaveLens to compare HOMO and LUMO. For labeled data, train and evaluate a scaffold holdout in one action. The workbench, Studio and WaveLens now share light and dark themes. [Release notes](https://github.com/FelixJiashengFu/zao-workbench/releases/tag/v0.10.0) · [Changelog](CHANGELOG.md) · [Upstream Python package](https://pypi.org/project/zao/)

**[Illustrated user manual (中文)](docs/USER_MANUAL.md)** · [Quick start](#quick-start) · [Screenshots from a live run](#screenshots-from-a-live-run) · [Features and data flow](#features-and-data-flow) · [Installation and platforms](#installation-and-platforms) · [Troubleshooting and checks](#troubleshooting-and-checks) · [Documentation](#documentation)

## Workflows in v0.10.0

- Press **Ctrl+K** to find a panel, model, library or past job. Switch the baseline, reopen results or load parameters from a history comparison.
- Drop or paste an image into DECIMER, confirm the upload, then review and send selected molecules to Studio. For over 200 entries, choose batches, a uniform sample or an empty canvas.
- Save the cluster CSV to browse members from the scatterplot or cluster list. Sending selections to Predict carries the source library. Train and Predict also suggest matching libraries for you to apply.
- Predict can import measured values and tracks repeated SMILES in occurrence order. After splitting by scaffold, train and predict the holdout in one action. Resetting the session clears local drafts and snapshots while retaining jobs and saved files.

## WaveLens wavefunction analysis

**[Open the interactive workbench](https://felixjiashengfu.github.io/zao-workbench/?lang=en)** · [Local tab](http://127.0.0.1:8765/?lang=en#wavelens) · [Methods, setup and numerical tests](docs/WAVELENS.md#english-guide)

Press **Alt+0** in the workbench or send a selected 3D conformer from Molecular Studio. Compare butadiene's frontier orbitals, examine the α and β channels of triplet oxygen, or map the potential of water on an electron density surface.

![Dual orbital view in WaveLens](docs/screenshots/wavelens-split-en.png)

- **Browser** — Open Cube, Molden, FCHK, WFN/WFX, XYZ and conventional ORCA / Gaussian outputs. Solve a small closed-shell RHF/STO-3G problem, explore signed surfaces, differences, slices, DOS and populations, and export data locally. Input files stay in the browser.
- **Desktop** — An optional isolated PySCF engine adds queued HF and DFT single points. Return batch orbital gaps to the Studio scatterplot or send matched results into regression preflight. Quantum analysis works without ZAO weights.

## Quick start

### Start the server and open the UI

1. Clone the repository and enter its directory. Python 3.12 with `uv` is the recommended setup. Choose a CUDA build for a compatible Windows NVIDIA setup, or a CPU build for a Windows or Linux machine without NVIDIA acceleration. [Platform commands](#installation-and-platforms) · [Install uv](https://docs.astral.sh/uv/getting-started/installation/)
2. From the same virtual environment, run `python -m uvicorn app.server:app --host 127.0.0.1 --port 8765` and open the [local workbench](http://127.0.0.1:8765/).
3. Try structure preview or scaffold splitting first. Both use the installed packages and run without pretrained ZAO weights. Before the first encoding job, obtain Hugging Face access and authenticate in the environment performing inference. [Weight access](#access-the-zao-weights)

### A first UI run

1. Open **Encode & Analyze → Load Preset**. Review the RDKit drawings, molecular weights, atom counts including hydrogen, and MMFF94 coverage. For your own input, check the selected SMILES and name columns after importing the CSV.
2. Open **Scaffold Split → Load Scaffold Comparison Demo (12) → Run Split**. Compare the `generic` and `murcko` definitions, inspect the largest group's share and per-row assignments, then download the CSV.
3. Open **Queue & History** and expand the completed scaffold split. Check the parameters and files. **Load into Panel** lets you inspect or change the inputs first. **Re-run** submits another run.
4. Optionally open **EGMOF Design → Load H₂ Storage Demo MOFs → Extract & Validate Linkers**. This uses the bundled example and linker catalog. Live generation and CIF assembly each have their own runtime requirements. [Workflow guide](docs/guides/WORKFLOW_GUIDE.en.md) · [EGMOF integration guide (Chinese)](docs/guides/EGMOF_INTEGRATION.md)

For a first encoding run, start with a few molecules that passed structure checks and use a recognizable output prefix. Encoding writes an `.npy` array and a companion `.csv`. The result can hand the same library directly to **Similarity Search** or **Cluster & Pick**.

### Molecular Studio

Open **Molecular Studio** from Encode, Predict or Scaffold Split, or use the [standalone page](http://127.0.0.1:8765/static/studio.html) with the server running. An empty panel opens an eight-molecule demo. Enter `c1ccccc1` in SMARTS, choose three molecules with **Pick diverse**, then inspect the conformers or append the selection to a panel.

- **Draw and inspect.** Edit structures with OpenChemLib. Generate conformers locally with RDKit, rotate and measure them in 3Dmol.js, compare relative energies and export 3D SDF.
- **Screen and compare.** Filter descriptors, flag duplicates and PAINS, highlight SMARTS matches and brush a scatterplot. Rust WebAssembly computes Tanimoto scores and MaxMin picks in the browser. Compare fingerprint and ZAO cosine ranks in an existing embedding library.
- **Import and automate.** Read and export multiple formats. Explicit PubChem and ChEMBL lookups send the typed query to the selected service. The optional Rust MCP server and repository skill expose eight read-only tools by default.

Local structure analysis requires neither model weights nor a Rust toolchain. Update an existing environment with `python -m pip install -r requirements.txt` and restart the server. [Studio workflow](docs/MOLECULAR_STUDIO.md#quick-start) · [Sketcher and 3D](docs/STUDIO_VIEWER.md#english) · [Agent integration](docs/AGENT_INTEGRATION.md)

![Salicylic acid and aspirin compared using both fingerprint and embedding similarities](docs/screenshots/studio-comparison-en.png)

<details>
<summary>View screenshots of the picker, structure editor and distance measurement</summary>

![Property filters and diverse selection](docs/screenshots/studio-overview-en.png)
![Structure editing](docs/screenshots/studio-draw-en.png)
![Measuring an aspirin conformer](docs/screenshots/studio-conformers-en.png)

</details>

### Import molecules from a PDF or image

Choose **Read PDF / Image** in Encode, Predict or Scaffold Split. Review [DECIMER.ai](https://github.com/Steinbeck-Lab/DECIMER.ai) crops beside local RDKit drawings, edit the SMILES and select the molecules to append. Existing entries stay in place. [Workflow and self-hosting](docs/guides/WORKFLOW_GUIDE.en.md#extract-smiles-from-structure-drawings)

Only this feature needs a Rust client. Install [stable Rust](https://rustup.rs/) and build it once from the repository root.

```bash
cargo build --release --locked --manifest-path native/decimer/Cargo.toml
```

**Check the destination before sending.** By default, confirming uploads the entire file to `https://decimer.ai`. For confidential material, set `ZAO_DECIMER_URL` to a trusted self-hosted instance before starting Workbench. Ordinary SMILES and CSV imports never contact DECIMER.

![Checking aspirin and caffeine against their source crops and RDKit drawings](docs/screenshots/decimer-en.png)

## Screenshots from a live run

These screenshots show **v0.7.0** running on **Debian GNU/Linux 13, Chromium 156, and CPU**. The browser used a local FastAPI server with Python 3.12.14, PyTorch 2.15.0+cpu, RDKit 2026.9.3, and `zao` 0.1.0. Structure checks, scaffold splitting, and classical-descriptor training ran with the installed dependencies. The environment had no authorized Hugging Face token, and the weight download returned HTTP 401. The illustrated workflows ran without pretrained weights.

### Structure checks

All eight built-in molecules passed the structure and encoding-domain prechecks. The preview shows molecular weight, atom count, and eligibility for each row.

![Built-in sample with live structure checks and 2D drawings](docs/screenshots/01-preview-en.png)

### Scaffold splitting

The default four-fold split with the `generic` definition grouped 12 example molecules into four scaffolds. The largest group held six molecules (50%). The workbench shows per-row assignments and exports a CSV.

![Completed scaffold split showing groups, structures, and output summary](docs/screenshots/02-scaffold-en.png)

### Queue and history

The history view shows a completed operation from the same live run, with its parameters and output file. History records can survive a server restart.

![Completed operation with parameters and files in History](docs/screenshots/03-queue-en.png)

### Theory and formulas

The 17 sections use native browser MathML. The contents, search, and interactive temperature demo work offline. Formula badges indicate code correspondence, standard mathematical forms, or architecture-based illustrations. [Theory and references](docs/THEORY.md)

![Theory and formulas inside the running workbench](docs/screenshots/04-theory-en.png)

### System and files

Check the active runtime, weight-cache status, and local files. The platform and hardware shown are from the Linux verification environment.

![Linux runtime, engine state, and local files in System and Files](docs/screenshots/05-system-en.png)

### Classical-descriptor modeling

The built-in 24-molecule ESOL solubility demo trained a regressor on the CPU with ZAO 4D embeddings and automatic feature-block selection disabled. The run used five Optuna trials, three scaffold folds, and one CPU worker. The parity plot, R², RMSE, and MAE describe training-set fit. The SVM and LightGBM cross-validation scores appear separately. The run also loaded the saved model to predict new inputs and downloaded the CSV. The sample verifies the workflow. Evaluating generalization requires a separate test set.

![Completed ESOL training and evaluation using classical descriptors](docs/screenshots/06-training-en.png)

### MOF demo linker extraction

The built-in H₂ storage sample produced 12 linker rows with sources, capping confidence, and structure checks. The bundled catalog supports this demo without the external `egmof-rs` executable or ONNX weights. [Demo steps and external engine setup (Chinese)](docs/guides/EGMOF_INTEGRATION.md)

![Linker extraction and validation from the built-in MOF sample](docs/screenshots/07-materials-en.png)

### Offline architecture explorers

The 2D view describes tensor flow and model components. The 3D view visualizes relationships between layers. Browser verification covered keyboard node selection in 2D, and rotation and camera reset in 3D. [2D HTML](docs/architecture/zao_architecture_2d.html) · [3D HTML](docs/architecture/zao_architecture_3d.html)

<details>
<summary>View the captured 2D and 3D architecture pages</summary>

![2D architecture explorer with a selected node](docs/screenshots/08-architecture-2d-en.png)

![3D architecture explorer with a rotated camera view](docs/screenshots/08-architecture-3d-en.png)

</details>

The browser run also verified reconnecting to a live training job after a reload, downloading scaffold and prediction CSVs, and switching among four panels at a 390 px viewport width.

## Features and data flow

| Panel | Input and action | Outputs or requirements |
| --- | --- | --- |
| Encode & Analyze | Paste SMILES, load a preset, or import CSV / SMI, then preview and encode | ZAO writes 2,048-dimensional vectors and a companion CSV. The UI displays valid and failed rows, PCA, and a cosine heatmap for up to 60 valid molecules |
| Similarity Search | Select a library and query by an existing row or a new SMILES | Ranks Top-K by cosine similarity, with self-exclusion, a score threshold, and CSV export. New-SMILES queries require an encoding engine |
| Cluster & Pick | Select a library to run seeded k-means and MaxMin selection | Cluster-colored PCA, representative molecules, sizes and mean cosine similarities, plus a diversity subset and CSV. Uses existing vectors |
| Train & Predict | Map structure and target columns, review preflight and scoring suggestions, then train a regressor or classifier | SVM and LightGBM ensemble with Optuna and scaffold-grouped cross-validation. Load a locally signed model and export predictions as CSV |
| Scaffold Split | Compare `generic` and `murcko`, then choose grouped K-fold or train/test splitting | Scaffold structures, group distribution, and per-row assignments available as CSV |
| EGMOF Design | Load the bundled sample or import an EGMOF CSV, then extract and validate organic linkers | Export linkers or send them to another panel. Generation requires external `egmof-rs` and ONNX weights. CIF assembly uses an isolated EGMOF Python environment |
| Queue & History | Track the queue, phases, and logs. Filter completed runs | Download linked outputs. Load or rerun records with replay inputs |
| Theory & Formulas | Search 17 sections, open formula chapters, and use an interactive demo | Offline text and MathML, with `#theory` and `#th-<section>` deep links |
| System & Files | Review runtime, memory, weight-cache indicator, EGMOF status, and local files | Helps locate dependencies, outputs, and trained models |

The workbench, Molecular Studio and WaveLens share a light and dark theme that follows the system by default. Use the sun or moon button to switch all windows on the same origin. The WaveLens contrast button changes only the 3D background. Structure drawings keep a white background for readable atoms and bonds.

The browser remembers your language and theme. Use `?lang=en&theme=dark` for a temporary preview. In narrow windows, scroll the tab strip horizontally or focus a tab and use the left and right arrow keys. Charts and legends provide keyboard focus targets. The top bar's **?** opens keyboard shortcuts.

### Inputs, outputs, and replay

- **Pasting and importing.** Use one SMILES per line or `name,SMILES` in the text areas. Use UTF-8 CSV with `name,smiles` headers and add a target column for training. In an SMI file, start each line with the SMILES. The rest of the line after whitespace becomes the optional name and can contain spaces. [Import and preflight guide](docs/guides/WORKFLOW_GUIDE.en.md)
- **Encoding domain.** The structure check covers standardization, strict molecular-weight bounds `100 < MW < 1000 Da`, at most 100 atoms including explicit hydrogens, and MMFF94 coverage. A molecule may pass this check and still fail 3D conformer generation. Encoding outputs preserve row positions.
- **Embedding libraries.** Put `<name>.npy` and the matching CSV in `outputs/`. The streaming encoder's `<name>_index.csv` works as the companion index as well. Keep the index in matrix row order. Invalid or zero-norm vectors are excluded from valid search results. For a new-SMILES query, use the same encoding settings and vector source as the library. [Example scripts and data](examples/README.md)
- **Splitting and evaluation.** The `generic` definition groups more molecules by shared topology. `murcko` preserves heteroatoms and bond orders. Inspect the size of the largest group and the distribution of target values, then archive the assignment CSV. Model fit metrics come from training data, while cross-validation scores depend on the split and scoring rule. The bundled ESOL sample demonstrates the workflow. [Experiment guide](docs/guides/EXPERIMENT_GUIDE.en.md)
- **Queue and cancellation.** Tasks that reserve the model or an external engine use a shared FIFO queue. In-library search and clustering on existing vectors can run separately and count toward the active total shown in the queue. A queued task can be withdrawn. A local encode or fit may finish a long operation before it reaches a cancellation checkpoint. Reloading the same tab can reconnect to an active job. Open History for finished runs.
- **Replay and archives.** History generally keeps the latest 300 records. Large batches omit inline inputs above 500 rows. The UI can attempt to restore supported runs from a companion CSV when available. Archive original input, split assignments, embeddings and their index, software versions, engine, and parameters.

| Runtime directory | Contents |
| --- | --- |
| `outputs/` | Embeddings and indexes, splits, retrieval and clustering, predictions, and EGMOF exports |
| `models/` | Locally trained `.joblib` checkpoints, signatures, and metadata |
| `jobs/` | Per-job working files and JSON records in `history/` |
| `logs/` | Launcher output in `server.log` and other runtime logs |

Local training uses workspace signing for model files. When migrating, preserve the checkpoint, signature, and metadata, and keep the corresponding workspace key `.zao_model_signing.key` private. To sign a trusted model trained before signing was introduced, run `python -m app.model_io sign models/model-name.joblib`. Review history and outputs before sharing, since they can contain source inputs and targets. [Troubleshooting](docs/TROUBLESHOOTING.md)

### Defaults and performance

| Item | Current workbench default |
| --- | --- |
| Single upload | 50 MiB, with a separate limit for SMILES per request |
| Main SMILES requests | Up to 5,000 rows. The live structure preview checks up to the first 36 |
| Active jobs | 32 by default across running, queued, and independent background jobs |
| Embedding library | Up to 200,000 rows per library. Memory depends on row count and vector dimension |
| Clustering | Defaults to at most 4,000 molecules, sampled with a seed when larger. Cosine silhouette is calculated for up to 1,500 points |
| Encoding | 10 conformers, batch size 16, 4 CPU workers, and a chunk size of 500 locally or 200 on WSL2 |

The API reference lists configuration variables and request ranges. If VRAM runs out, try a smaller batch first and check system memory and chunk size. Results and timing can vary across CPU, CUDA, MPS, and conformer backends. Reuse the same exported vectors and splits for repeated evaluation. [API reference](docs/API_REFERENCE.md)

## Installation and platforms

```bash
git clone https://github.com/FelixJiashengFu/zao-workbench.git
cd zao-workbench
```

| Where it runs | Conformer generation | ZAO model inference |
| --- | --- | --- |
| Native Windows | RDKit CPU | NVIDIA CUDA when available, otherwise CPU |
| Windows with WSL2 Ubuntu | `nvMolKit` GPU in a separately configured Linux environment | CUDA |
| Native macOS | RDKit CPU | MPS on Apple Silicon when available, otherwise CPU |
| Native Linux | RDKit CPU | CUDA when available, otherwise CPU, with browser UI |

### Native Windows

In PowerShell, run the following.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=cu128 torch -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

Use `--torch-backend=cpu` on systems without NVIDIA acceleration. CUDA installation depends on a compatible NVIDIA driver and PyTorch wheel. Create a desktop shortcut with `powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1`. The launcher uses the project's `.venv` and an Edge or Chrome application window when available. Check `logs/server.log` if startup fails. [PyTorch installation](https://pytorch.org/get-started/locally/)

### macOS and Linux

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch -r requirements.txt
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

For a CPU-only Linux install, add `--torch-backend=cpu` to the second command. On macOS, try `.venv/bin/python launch_zao_ui_mac.py` or create a shortcut using `bash scripts/create_shortcut_mac.sh`. The Apple Silicon RDKit compatibility pin is in `requirements.txt`. If macOS metadata disrupts dependency installation on an exFAT drive, move the project to APFS or follow the `pip` steps in Troubleshooting. [Troubleshooting](docs/TROUBLESHOOTING.md)

### Optional WSL2 engine on Windows

Complete the native Windows installation first. In a WSL2 distribution named **Ubuntu**, check that `nvidia-smi -L` can see the GPU, then run the following.

```bash
mkdir -p ~/zao-workspace
uv venv --python 3.12 ~/zao-workspace/.venv
uv pip install --python ~/zao-workspace/.venv/bin/python --torch-backend=cu128 torch "zao[gpu]"
```

The workbench starts its worker using that distribution and `~/zao-workspace/.venv/bin/python`. Ensure that the WSL environment can authenticate to Hugging Face or read an authorized weight cache. Refresh the engine status from Windows when setup is complete. [WSL checks](docs/TROUBLESHOOTING.md) · [Upstream ZAO installation](https://github.com/SyntheticGestalt/zao)

### Access the ZAO weights

Sign in to Hugging Face and accept **SG-TVAR-1.0** on the `syntheticgestalt/zao` model page. Run `hf auth login` with a token that has read access. Use the `hf` executable in the environment installed above, for example after activating the virtual environment. Windows and WSL2 typically have separate home and cache directories, so configure the environment that will run inference.

Cache lookup uses `HF_HUB_CACHE`, then `HF_HOME/hub`, then `~/.cache/huggingface/hub`. The cache indicator reports discovery of a local weight file. Run `smoke_test.py` to check that the model can load and encode. [Hugging Face model page](https://huggingface.co/syntheticgestalt/zao) · [Authentication command](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-auth-login)

## Troubleshooting and checks

Run these commands with the same Python used to install the workbench.

```bash
python scripts/doctor.py --json
python -m unittest discover -s tests -v
python scripts/check_docs_links.py
python smoke_test.py --device auto
```

- **Environment doctor** reports platform, package presence, cache location, directories, and port state. Use `--strict` to check required dependencies and static assets.
- **Unit tests and link checks** can run without weights. Tests that require optional dependencies or Node may skip when those are absent. CI runs static checks on Ubuntu and Windows, with additional Linux CPU HTTP runtime checks, RDKit / SELFIES chemistry tests, and scheduled or manually triggered macOS arm64 checks.
- **The real encoding smoke test** checks for three finite 2,048-dimensional embeddings. It requires all runtime dependencies and accessible weights. Use `--device cpu` to help isolate an accelerator issue. The macOS arm64 real encoding CI job relies on an `HF_TOKEN` from an authorized account.
- **If the UI fails to open**, check `logs/server.log`, `http://127.0.0.1:8765/api/health`, and port occupancy. Keep the server bound to loopback with one process so job tracking and model caching share the same state.
- **If a run has unexpected results**, check **System & Files** and **Queue & History** for the active engine, logs, error messages, and outputs. Include a doctor report with private paths removed and a small reproducer when reporting a problem. [Troubleshooting guide (Chinese)](docs/TROUBLESHOOTING.md) · [Bug report template](.github/ISSUE_TEMPLATE/bug_report.md)

## Documentation

| Find out how to… | Documentation |
| --- | --- |
| Follow a worked example from import through search, clustering and modeling | [Illustrated user manual (Chinese)](docs/USER_MANUAL.md) · [Six-molecule CSV](examples/data/studio_demo_6.csv) |
| Explore without weights, check CSV inputs, split data, or replay a run | [Workflow guide](docs/guides/WORKFLOW_GUIDE.en.md) |
| Prepare data, interpret scores, and reproduce results | [Experiment guide](docs/guides/EXPERIMENT_GUIDE.en.md) · [Examples and data](examples/README.md) |
| Try the MOF demo, external runtime, or CIF environment | [EGMOF integration guide (Chinese)](docs/guides/EGMOF_INTEGRATION.md) |
| Read the formulas and explore model data flow | [Theory and formulas](docs/THEORY.md) · [2D architecture](docs/architecture/zao_architecture_2d.html) · [3D architecture](docs/architecture/zao_architecture_3d.html) |
| Check endpoints and limits or contribute code | [API reference](docs/API_REFERENCE.md) · [Developer guide](docs/DEVELOPMENT.md) · [Contributing](CONTRIBUTING.md) |
| Review version history or cite the project | [Changelog](CHANGELOG.md) · [Citation metadata](CITATION.cff) |

Save the 2D and 3D architecture HTML files locally to interact with them in a browser. Use the marked references when interpreting descriptions of the model. [Upstream source and documentation](https://github.com/SyntheticGestalt/zao)

## License

The workbench source code is MIT-licensed. SyntheticGestalt's upstream `zao` package, weights, and covered outputs and downstream artifacts are governed by **SG-TVAR-1.0**. Section 4.2 limits distribution, and Section 4.3 defines conditions for publishing aggregate statistics. Consult the upstream terms before using or sharing those artifacts. [Workbench MIT license](LICENSE) · [SyntheticGestalt license](https://github.com/SyntheticGestalt/zao/blob/main/LICENSE.md)
