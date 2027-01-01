# EC Workbench · ZAO Molecular Workbench

[简体中文](README.md) · **English**　|　[Try WaveLens](https://felixjiashengfu.github.io/ec-workbench/?lang=en) · [Illustrated manual (中文)](docs/USER_MANUAL.md) · [Example data](examples/README.md) · [Changelog](CHANGELOG.md)

[![CI](https://github.com/FelixJiashengFu/ec-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/ec-workbench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/FelixJiashengFu/ec-workbench)](https://github.com/FelixJiashengFu/ec-workbench/releases)
[![MIT](https://img.shields.io/badge/workbench-MIT-green.svg)](LICENSE)

<a href="https://github.com/FelixJiashengFu/ec-workbench#start-of-content" title="Open the repository and select Star at the top right"><img src=".github/star.svg" width="192" height="36" alt="Star on GitHub · ec-workbench"></a>

Explore one molecule or compare a library. In Molecular Studio, inspect a structure, its isotope pattern and possible protonation states, then choose a 3D conformer for orbital analysis in WaveLens. For a dataset, compare fingerprint neighbors with ZAO multi-conformer embeddings, split the rows by scaffold, train a property model and evaluate it on held-out molecules.

![Side-by-side orbital views in WaveLens](docs/screenshots/wavelens-split-en.png)

> This guide follows the `main` branch. For a release archive, see the [corresponding release notes](https://github.com/FelixJiashengFu/ec-workbench/releases). The application uses the ZAO name. The repository directory is `ec-workbench`.

## Choose a starting point

| What you have | First action | Requirements |
| --- | --- | --- |
| A quantum chemistry file or just a browser | [Open WaveLens](https://felixjiashengfu.github.io/ec-workbench/?lang=en) and compare the HOMO and LUMO of butadiene | Browser only. The hosted site contains WaveLens alone |
| SMILES, CSV, SDF or a sketch | [Start locally](#start-locally) and open Molecular Studio | Workbench dependencies, no ZAO weights |
| Structures with measured labels | Split by scaffold and train with classical descriptors | CPU. Choose **Classic features only** |
| An embedding matrix and its index | Search by library row or cluster the vectors | Reuse existing vectors. New SMILES queries require an encoder |
| Structures to encode from scratch | Preview, resolve invalid rows and run batch encoding | [ZAO weights and inference environment](#weights-and-optional-engines) |

## Start locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Clone the repository, then choose the commands for your platform.

```bash
git clone https://github.com/FelixJiashengFu/ec-workbench.git
cd ec-workbench
uv venv --python 3.12 .venv
```

**Windows · PowerShell**

```powershell
uv pip install --python .venv\Scripts\python.exe --torch-backend=cpu torch -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

With a compatible NVIDIA driver, replace `cpu` with `cu128`. Windows also has a [desktop launcher](launch_zao_ui.pyw) and a [shortcut script](scripts/create_shortcut.ps1).

**macOS / Linux**

```bash
uv pip install --python .venv/bin/python torch -r requirements.txt
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

Apple Silicon can use MPS. macOS includes a [desktop launcher](launch_zao_ui_mac.py). On CPU-only Linux, add `--torch-backend=cpu` to the install command.

Leave the terminal running and open [127.0.0.1:8765](http://127.0.0.1:8765/?lang=en). Keep the server on loopback with a single process so the queue and model cache stay together. After updating the source, rerun the install command in the same environment and restart the server.

## A six-molecule walkthrough

1. Import [studio_demo_6.csv](examples/data/studio_demo_6.csv) in the encoding panel. Confirm the `name` and `smiles` columns, open **Molecular Studio** and select Aspirin in the first row.
2. Choose **Isotopes & pH**. At the default pH range of 6.4–8.4, the neutral mass table shows a peak near **180.04226 Da** at mass number 180. The candidate list includes a deprotonated carboxyl group with net charge −1. Recalculate at pH 1–2 to see a neutral candidate. Copy a candidate or save each result as JSON.
3. The peak table always describes the input structure. Natural isotopes are grouped by nominal mass, with up to 12 peaks shown. Studio shows up to 16 protonation candidates. Their order does not indicate abundance. Supply a single neutral molecule without isotope labels. Studio leaves the original row untouched. [Request and response](docs/API_REFERENCE.md#同位素与质子化)
4. Back in the list, highlight benzene rings with the SMARTS pattern `c1ccccc1`. Choose a reference to compare fingerprint similarities or pick three diverse structures. In the 3D viewer, compare relative energies, select a conformer and send it to WaveLens.

![Inspecting aspirin in Molecular Studio](docs/screenshots/inspector-en.png)

[Studio guide](docs/MOLECULAR_STUDIO.md) · [Drawing and 3D measurements](docs/STUDIO_VIEWER.md) · [Illustrated walkthrough](docs/USER_MANUAL.md)

## From structures to results

### Inspect orbitals and electron density

Press **Alt+0** to enter WaveLens. Open Cube, Molden, FCHK, WFN/WFX, XYZ or supported ORCA and Gaussian outputs. The available views depend on the data in each file. Run RHF/STO-3G for small molecules in the browser, explore orbitals, electrostatic potential, density slices and density of states, then export images and data.

With local PySCF, queue HF or DFT single points, follow each calculation's phase and elapsed time, and retry failures. Check geometry, charge, spin and method before mapping orbital gaps onto a Studio plot. [Formats, methods and numerical checks](docs/WAVELENS.md#english-guide)

### Encode, search and select

Preview standardization, molecular weight, atom count with hydrogens and MMFF94 coverage before encoding. Conformer generation can still fail after the preflight. ZAO produces a 2,048-dimensional vector per encoded molecule. Keep the `.npy` matrix in `outputs/` with its matching `.csv` or `_index.csv` in the same row order.

Batch search reuses duplicate queries and filters Top-K results by cosine score. Use k-means for clustering and MaxMin for diverse picks. Save the cluster CSV to browse and export members by cluster, name or SMILES. In Studio, compare the Tanimoto ranking of Morgan fingerprints with ZAO cosine ranks over the same neighbors.

<details>
<summary>Compare fingerprint and embedding ranks</summary>

![Ranking the same neighbors in Studio](docs/screenshots/studio-comparison-en.png)

</details>

### Evaluate on held-out molecules

Try [24 ESOL rows](examples/data/esol_demo_24.csv) for regression or the [BBB example](examples/data/cns_bbb_demo_30.csv) for classification. Inspect invalid structures, duplicates and conflicting labels. Compare `generic` and `murcko` groups, save the split, then chain training and holdout prediction. The step indicators show progress. Read training fit, cross-validation and holdout scores separately. These small datasets illustrate the workflow.

For CSV or TSV input, check the structure, name and target columns. ESOL should select `logS`. Expand the import review to export skipped records with reasons. **Classic features only** keeps your model name, fold count and tuning budget, and runs without ZAO weights. Choose a training seed and download the training record. Keep the source table and split alongside it. [Walkthrough (中文)](docs/USER_MANUAL.md#训练模型并预测新分子)

With the local server running, open [Holdout validation & model comparison](http://127.0.0.1:8765/?lang=en#holdout-validation) and click **Try ESOL regression** or **Try BBB classification**. Choose **Validate full holdout** on your own predictions to compare with a second CSV. Add training structures to check for overlap. Inspect paired differences (A − B) and 95% intervals for primary metrics, then select a residual point or confusion matrix cell to inspect the molecules. Export all matching rows across pages or download a standalone HTML report with charts and every record. [Data and replay guide](docs/HOLDOUT_VALIDATION.md#english-quick-start)

To replay an audit, run these commands from the repository root in Bash or PowerShell with RDKit installed. Choose a new output directory.

```bash
python scripts/holdout_audit.py --demo esol --output outputs/esol-check
python scripts/holdout_audit.py --demo esol --verify outputs/esol-check/report.json
```

Use **Ctrl+K** to find panels, models, libraries and history. Inspect the source of an artifact, reload parameters or rerun a job. Archive original data and the actual split, since large jobs may omit input rows from history. [Workflow guide](docs/guides/WORKFLOW_GUIDE.en.md) · [Experiment design](docs/guides/EXPERIMENT_GUIDE.en.md)

## Weights and optional engines

| Component | When to use it |
| --- | --- |
| [ZAO](https://github.com/SyntheticGestalt/zao) | Request [weight access](https://huggingface.co/syntheticgestalt/zao), run `hf auth login` in the inference environment and verify with `python smoke_test.py --device auto`. Windows can also use [WSL2 / nvMolKit](docs/TROUBLESHOOTING.md) |
| [Molmass](https://github.com/cgohlke/molmass) · [Dimorphite-DL](https://github.com/durrantlab/dimorphite_dl) | Installed by `requirements.txt` for local isotope patterns and candidate protonation states |
| [PySCF](https://pyscf.org/) | Run single points in an [isolated environment](docs/WAVELENS.md#english-guide) on Linux or macOS. The native Windows server does not automatically use PySCF in WSL |
| [DECIMER.ai](https://github.com/Steinbeck-Lab/DECIMER.ai) | Build the client with `cargo build --release --locked --manifest-path native/decimer/Cargo.toml`. Confirm upload, check candidates against the source image, rename or edit structures. [Workflow guide](docs/guides/WORKFLOW_GUIDE.en.md) |
| [EGMOF](https://github.com/FelixJiashengFu/EGMOF) | Extract linkers from the bundled hydrogen storage example. Live generation requires the Rust engine and ONNX weights. CIF assembly uses a [separate environment](docs/guides/EGMOF_INTEGRATION.md) |
| [Rust MCP and Codex skill](docs/AGENT_INTEGRATION.md) | Connect over stdio. Eight tools are read-only by default. Job submission requires explicit opt-in |

## Data and development

FastAPI serves the [HTTP API](docs/API_REFERENCE.md) and interface locally. Studio uses RDKit, OpenChemLib, 3Dmol.js and the bundled Rust/WASM module. Manual PubChem and ChEMBL lookups send your search terms to the selected database. Confirmed DECIMER uploads go to the configured endpoint. The public WaveLens viewer processes input files in the browser.

Find results in `outputs/`, models, signatures and metadata in `models/`, history in `jobs/history/` and launcher logs in `logs/`. Inspect files for private data before sharing and keep the workspace signing key private. For startup problems, check [server health](http://127.0.0.1:8765/api/health) and [troubleshooting](docs/TROUBLESHOOTING.md).

Activate the virtual environment before running these checks. Some browser and quantum tests skip when their dependencies are absent.

```bash
python scripts/doctor.py --json --strict
python -m unittest discover -s tests -v
python scripts/check_docs_links.py
node --test tests/wavelens/*.test.mjs
```

[Developer guide](docs/DEVELOPMENT.md) · [Theory](docs/THEORY.md) · [2D architecture](docs/architecture/zao_architecture_2d.html) · [3D architecture](docs/architecture/zao_architecture_3d.html) · [Contributing](CONTRIBUTING.md) · [Citation](CITATION.cff)

The workbench code uses the [MIT license](LICENSE). The ZAO package, weights and covered outputs are subject to [SyntheticGestalt SG-TVAR-1.0](https://github.com/SyntheticGestalt/zao/blob/main/LICENSE.md). Read the upstream terms before use or redistribution.
