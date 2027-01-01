# EC Workbench · ZAO 分子工作台

**简体中文** · [English](README.en.md)　|　[在线试用 WaveLens](https://felixjiashengfu.github.io/ec-workbench/) · [图文手册](docs/USER_MANUAL.md) · [示例数据](examples/README.md) · [更新日志](CHANGELOG.md)

[![CI](https://github.com/FelixJiashengFu/ec-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/ec-workbench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/FelixJiashengFu/ec-workbench)](https://github.com/FelixJiashengFu/ec-workbench/releases)
[![MIT](https://img.shields.io/badge/workbench-MIT-green.svg)](LICENSE)

<a href="https://github.com/FelixJiashengFu/ec-workbench#start-of-content" title="打开仓库后，点击右上角的 Star"><img src=".github/star-zh.svg" width="182" height="36" alt="在 GitHub 点星 · ec-workbench"></a>

把一份分子清单带进工作台，可以沿两条路径研究它。选中一个分子，检查结构、同位素峰、质子化状态和三维构象，再用 WaveLens 看轨道。选中一批分子，比较结构指纹与 ZAO 多构象表征的近邻排名，按骨架划分数据，训练模型并在留出集上评估。

![工作台中的丁二烯 HOMO 与轨道能级](docs/screenshots/wavelens-zh.png)

> 本文对应 `main` 分支。使用旧版压缩包的读者请查看[对应版本的说明](https://github.com/FelixJiashengFu/ec-workbench/releases)。软件界面沿用 ZAO 名称，仓库目录为 `ec-workbench`。

## 从哪里开始

| 你的手头有 | 第一步 | 需要的环境 |
| --- | --- | --- |
| 一个量化输出文件，或只想看示例 | [打开 WaveLens](https://felixjiashengfu.github.io/ec-workbench/)，试试丁二烯的 HOMO / LUMO 对照 | 浏览器即可，在线版仅含 WaveLens |
| SMILES、CSV、SDF 或手绘结构 | [在本机启动](#本机启动)，打开分子工作室 | 工作台依赖，无需 ZAO 权重 |
| 带实验标签的分子表 | 做骨架划分，用经典描述符训练，再看留出集误差 | 本机 CPU 即可，点击 **只用经典特征** |
| 配对的向量与索引 | 选择表征库，按库内行检索或聚类 | 无需重新编码，查询新 SMILES 时需要编码引擎 |
| 想从头建立表征库 | 预览结构，处理不合格行，再批量编码 | [ZAO 权重与推理环境](#权重与可选引擎) |

## 本机启动

推荐 Python 3.12 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在终端克隆仓库，随后选一组平台命令。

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

有兼容 NVIDIA 驱动时，可把 `cpu` 换成 `cu128`。桌面启动器为 [launch_zao_ui.pyw](launch_zao_ui.pyw)，也可以用[快捷方式脚本](scripts/create_shortcut.ps1)。

**macOS / Linux**

```bash
uv pip install --python .venv/bin/python torch -r requirements.txt
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

Apple Silicon 可使用 MPS。macOS 另有[桌面启动器](launch_zao_ui_mac.py)。Linux 只用 CPU 时可在安装命令中加入 `--torch-backend=cpu`。

保持终端运行，打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。工作台按本机单进程设计，队列和模型缓存由同一个服务管理。更新源码后，在同一环境重跑安装命令并重启服务。

## 用六个分子走一遍

1. 下载 [studio_demo_6.csv](examples/data/studio_demo_6.csv)，在「分子编码与分析」导入，确认 `name` 和 `smiles` 两列。打开**分子工作室**，选中第一行 Aspirin。
2. 点击**同位素与 pH**。默认范围为 6.4–8.4。峰表中质量数 180 的峰位于约 **180.04226 Da**，候选列表中有羧基去质子化、净电荷为 −1 的结构。改成 pH 1–2 再算一次，示例返回净电荷为 0 的结构。可以复制候选，或把两次结果分别保存为 JSON。
3. 峰表始终对应输入的中性分子。它按质量数合并天然同位素峰，最多显示 12 个。候选结构最多 16 个，排列顺序不表示丰度。该工具接受单个电中性、无同位素标记的分子，原始行保持不变。[算法与 API](docs/API_REFERENCE.md#同位素与质子化)
4. 回到列表，用 SMARTS `c1ccccc1` 高亮苯环。设一个参照分子对照指纹相似度，或用多样性挑选保留三个分子。打开三维视图比较构象与相对能量，选定一个构象后可送到 WaveLens。

![分子工作室中的阿司匹林与同位素分析](docs/screenshots/inspector-zh.png)

[分子工作室指南](docs/MOLECULAR_STUDIO.md) · [结构编辑与三维测距](docs/STUDIO_VIEWER.md) · [六分子完整练习](docs/USER_MANUAL.md)

## 从结构到结果

### 看轨道与电子密度

按 **Alt+0** 进入 WaveLens。导入 Cube、Molden、FCHK、WFN/WFX、XYZ 或支持的 ORCA / Gaussian 输出。可用视图取决于文件里的数据。浏览器可做小分子 RHF/STO-3G，检查轨道、静电势、密度切片和态密度，导出图像与数据。

本机配置 PySCF 后，可将多条结构排队做 HF 或 DFT 单点，逐项查看阶段、耗时和失败原因，重试失败项。将轨道能隙写回工作室散点图前，先核对构象、电荷、自旋和计算方法。[支持的格式、方法与数值验证](docs/WAVELENS.md)

### 建库、检索与挑选

在编码面板检查标准化结果、分子量、加氢后原子数和 MMFF94 参数。通过预筛后仍可能遇到构象生成失败。成功编码得到每个分子的 2,048 维表征。保留 `outputs/` 中的 `.npy` 和同名 `.csv` 或 `_index.csv`，两者必须保持行顺序一致。

批量检索可合并重复查询，按余弦分数筛选 Top-K。聚类使用 k-means，MaxMin 用于挑选多样性子集。保存聚类 CSV 后，可按簇、名称或 SMILES 筛选成员，直接导出筛选结果。工作室可对照 Morgan 指纹的 Tanimoto 排名与同一批近邻的 ZAO 排名。

<details>
<summary>查看两种近邻排名的对照</summary>

![工作室中的指纹与 ZAO 近邻](docs/screenshots/studio-comparison-zh.png)

</details>

### 从标签到留出集评估

用 [ESOL 24 行示例](examples/data/esol_demo_24.csv) 练习回归，或用 [BBB 示例](examples/data/cns_bbb_demo_30.csv) 练习分类。先查无效结构、重复项和冲突标签，再对照 `generic` 与 `murcko` 的分组。保存划分后，串联训练和留出集预测，在步骤栏追踪进度。区分训练拟合、交叉验证与留出集指标，避免用小样例推断泛化能力。

导入 CSV 或 TSV 后，先核对 **SMILES、名称、目标** 三列。对于 ESOL，应看到 `logS`。展开 **核对原始记录与跳过原因**，可导出所有跳过的记录。点击 **只用经典特征** 可在没有 ZAO 权重的情况下训练，保留自己的模型名、折数和调参次数。填写训练随机种子，完成后下载训练记录，另存原始数据和划分表。[操作步骤](docs/USER_MANUAL.md#训练模型并预测新分子)

启动本机服务后，打开[留出集验证与模型比较](http://127.0.0.1:8765/#holdout-validation)，点击 **试用 ESOL 回归** 或 **试用 BBB 分类**。也可从预测结果选择 **用完整留出集验证**，再导入对照模型 CSV 和训练集。工作台按分子结构配对，核查训练集重叠，给出 A − B 的配对差值和主要指标的 95% 区间。在残差图中选点，或点击混淆矩阵中的数字，追查对应分子。可导出跨页筛选结果，或下载包含全量记录和图表的离线 HTML。[输入格式与复算方法](docs/HOLDOUT_VALIDATION.md)

只想复核统计时，在项目根目录用安装了 RDKit 的 Python 运行下列命令。PowerShell 和 Bash 均可，输出目录须为新目录。

```bash
python scripts/holdout_audit.py --demo esol --output outputs/esol-check
python scripts/holdout_audit.py --demo esol --verify outputs/esol-check/report.json
```

**Ctrl+K** 可查找面板、模型、表征库与历史记录。查看任务时可以核对来源、载入参数或复跑。大批次请另存原始输入与实际划分，历史摘要可能省略输入行。[工作流指南](docs/guides/WORKFLOW_GUIDE.md) · [实验设计与评估](docs/guides/EXPERIMENT_GUIDE.md)

## 权重与可选引擎

| 组件 | 用途与启用方式 |
| --- | --- |
| [ZAO](https://github.com/SyntheticGestalt/zao) | 首次编码前在 [Hugging Face](https://huggingface.co/syntheticgestalt/zao) 取得访问权限。在实际推理环境运行 `hf auth login`，再用 `python smoke_test.py --device auto` 验证。Windows 可另配 [WSL2 / nvMolKit](docs/TROUBLESHOOTING.md) |
| [Molmass](https://github.com/cgohlke/molmass) · [Dimorphite-DL](https://github.com/durrantlab/dimorphite_dl) | 随 `requirements.txt` 安装。本机计算天然同位素峰和候选质子化结构 |
| [PySCF](https://pyscf.org/) | 在 Linux 或 macOS 用 [独立环境](docs/WAVELENS.md) 运行单点计算。Windows 原生服务不会自动调用 WSL 的 PySCF |
| [DECIMER.ai](https://github.com/Steinbeck-Lab/DECIMER.ai) | 用 `cargo build --release --locked --manifest-path native/decimer/Cargo.toml` 构建客户端。确认上传 PDF 或图片后，逐项对照原图、改名或编辑结构。[上传与自托管](docs/guides/WORKFLOW_GUIDE.md#从结构图提取-smiles) |
| [EGMOF](https://github.com/FelixJiashengFu/EGMOF) | 内置 H₂ 储氢示例可直接提取配体。现场生成需外部 Rust 引擎和 ONNX 权重，组装 CIF 另用 [隔离环境](docs/guides/EGMOF_INTEGRATION.md) |
| [Rust MCP 与 Codex 技能](docs/AGENT_INTEGRATION.md) | 用 stdio 连接本机助手。默认提供 8 个只读工具，提交计算须单独开启 |

## 数据与开发

FastAPI 在本机提供 [HTTP API](docs/API_REFERENCE.md) 和界面。工作室使用 RDKit、OpenChemLib、3Dmol.js 和仓库自带的 Rust/WASM 模块。手动查 PubChem 或 ChEMBL 会向所选数据库发送查询词。DECIMER 会把确认上传的文件发给配置的服务。公开 WaveLens 页面在浏览器内处理输入。

`outputs/` 存放结果，`models/` 存放模型、签名和元数据，`jobs/history/` 存放任务记录，`logs/` 存放启动日志。分享前检查私有数据，妥善保管工作区签名密钥。排查启动问题时先看 [健康检查](http://127.0.0.1:8765/api/health) 和 [故障排查](docs/TROUBLESHOOTING.md)。

激活上述虚拟环境后运行检查。浏览器和量化测试需要对应依赖，缺少时部分用例会跳过。

```bash
python scripts/doctor.py --json --strict
python -m unittest discover -s tests -v
python scripts/check_docs_links.py
node --test tests/wavelens/*.test.mjs
```

[开发指南](docs/DEVELOPMENT.md) · [原理与公式](docs/THEORY.md) · [2D 架构](docs/architecture/zao_architecture_2d.html) · [3D 架构](docs/architecture/zao_architecture_3d.html) · [贡献](CONTRIBUTING.md) · [引用](CITATION.cff)

工作台代码采用 [MIT 许可](LICENSE)。ZAO 软件包、权重及其许可涵盖的产物另受 [SyntheticGestalt SG-TVAR-1.0](https://github.com/SyntheticGestalt/zao/blob/main/LICENSE.md) 约束。使用或分发前请阅读上游条款。
