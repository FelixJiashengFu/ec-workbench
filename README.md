# ZAO 分子工作台

**简体中文** · [English](README.en.md)

[![CI](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/FelixJiashengFu/zao-workbench)](https://github.com/FelixJiashengFu/zao-workbench/releases)
[![MIT](https://img.shields.io/badge/workbench-MIT-green.svg)](LICENSE)
![推荐 Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)

用本机浏览器或独立应用窗口操作 SyntheticGestalt ZAO 小分子多构象模型。工作台将结构校验、分子编码、表征库分析、性质建模、骨架划分和任务记录集中在一个界面。FastAPI 服务在本机运行，界面与原理页资源随仓库提供。

**v0.10.0 · 2026-12-15** 可从分子工作室把选中的三维构象送入 WaveLens，对照 HOMO 和 LUMO。已有实验标签时，可按骨架划分样本，一键训练并评估留出集。工作台、分子工作室和 WaveLens 共享明暗主题。 [发行说明](https://github.com/FelixJiashengFu/zao-workbench/releases/tag/v0.10.0) · [更新日志](CHANGELOG.md) · [上游 Python 包](https://pypi.org/project/zao/)

**[使用说明书 · 六分子实操](docs/USER_MANUAL.md)** · [快速开始](#快速开始) · [实测截图](#实测截图) · [功能与数据流](#功能与数据流) · [安装与平台](#安装与平台) · [排查与自检](#排查与自检) · [文档索引](#文档索引)

## v0.10.0 工作流

- 按 **Ctrl+K** 查找面板、模型、表征库或历史任务。历史对比中可以换基准、查看结果或载入参数。
- 在 DECIMER 中拖入或粘贴图片，确认上传后复核识别结果，可把勾选的分子送入工作室。超过 200 条时可分批、均匀抽样或打开空白画布。
- 聚类时保存 CSV，即可从散点或簇列表打开分页成员列表。将选中分子发往预测会带上来源库，也可在训练或预测面板手动采纳其他匹配库。
- 预测支持导入真实值列，编辑时按 SMILES 及相同 SMILES 的出现顺序匹配。骨架划分后可一键训练并预测留出集。重置会话会清空本地草稿与快照，保留后台任务和已保存文件。

## WaveLens 波函数分析

**[打开交互版](https://felixjiashengfu.github.io/zao-workbench/)** · [本机入口](http://127.0.0.1:8765/#wavelens) · [图解、安装和数值验证](docs/WAVELENS.md)

在工作台按 **Alt+0**，或从分子工作室把选中的 3D 构象送入 WaveLens。打开丁二烯的 HOMO / LUMO 双窗、检查三重态氧的 α / β 能级，或在水分子电子密度表面查看静电势。

![在 ZAO 主界面打开 WaveLens](docs/screenshots/wavelens-zh.png)

- **浏览器**可直接读取 Cube、Molden、FCHK、WFN/WFX、XYZ 与常规 ORCA / Gaussian 输出。在本标签页计算小分子 RHF/STO-3G，选择等值面、差分、切片、DOS 或电荷表，导出图片与数据。输入文件不上传。
- **本机 ZAO** 可选安装独立 PySCF 引擎，排队执行 HF 或 DFT 单点。勾选多条结构后可把轨道能隙写回化学空间散点图，或将同一方法的结果作为回归标签送入建模预检。量化分析无需 ZAO 权重。

## 快速开始

### 装好服务并打开界面

1. 克隆仓库，进入项目目录。推荐用 `uv` 创建 Python 3.12 环境。Windows NVIDIA 用户可选 CUDA 安装，Windows 无 NVIDIA 的用户和 Linux CPU 用户可选 CPU 安装。 [各平台命令](#安装与平台) · [uv 安装](https://docs.astral.sh/uv/getting-started/installation/)
2. 在同一个虚拟环境中运行 `python -m uvicorn app.server:app --host 127.0.0.1 --port 8765`，打开浏览器访问 [本机工作台](http://127.0.0.1:8765/)。
3. 从下方的结构预览或骨架划分开始。它们使用已安装的工具包，无需下载 ZAO 权重。首次编码前需取得 Hugging Face 权重访问权限并在实际运行推理的环境中登录。 [权重访问](#访问-zao-权重)

### 从界面走通一次

1. **分子编码与分析 → 载入示例。** 先查看 RDKit 绘制的二维结构及分子量、含氢原子数、MMFF94 检查结果。换成自己的 CSV 时，检查页面选择的 SMILES 列和名称列。
2. **骨架划分工具 → 载入骨架对比示例 (12 分子) → 执行划分。** 比较 `generic` 与 `murcko` 两种定义，查看最大簇占比和各行所属折，再通过页面按钮下载 CSV。
3. **任务与历史 → 展开骨架划分记录。** 核对输入参数和输出文件。选择「载入面板」后可先检查或修改参数。选择「重新运行」会提交新任务。
4. 可选打开 **MOF 逆向生成 → 载入 H₂ 储氢示例 MOF → 提取并校验配体**。此流程使用仓库内的示例与配体目录，现场生成与 CIF 组装各有独立的环境要求。 [工作流指南](docs/guides/WORKFLOW_GUIDE.md) · [EGMOF 集成指南](docs/guides/EGMOF_INTEGRATION.md)

实际编码时，先用少量已通过结构检查的分子运行，给输出起一个容易识别的前缀。界面生成 `.npy` 和配套 `.csv`，可直接将该表征库带到「相似性检索」或「聚类与挑选」。

### 分子工作室

在分子编码、性质预测或骨架划分面板点击 **分子工作室**，也可以在服务运行后打开[独立页面](http://127.0.0.1:8765/static/studio.html)。从空面板进入会载入 8 个示例。试试在 SMARTS 框输入 `c1ccccc1`，再用 **多样性挑选** 选出 3 个分子，查看三维构象或送回工作台。

- **画结构与复核构象**。OpenChemLib 二维编辑，RDKit 在本机生成构象，3Dmol.js 支持旋转、测距、比较相对能量和导出三维 SDF。
- **筛选与对照**。按性质筛选、结构去重、PAINS 提醒、SMARTS 高亮和散点框选。Rust WebAssembly 在浏览器计算指纹相似度与 MaxMin 挑选。已有表征库可对照 Tanimoto 与 ZAO 余弦排名。
- **数据与助手**。可读写多种分子格式。手动查询 PubChem 或 ChEMBL 时会向所选数据库发送关键词。另提供可选的 Rust MCP 服务和仓库级 Codex 技能，默认 8 个只读工具。

本地分析无需模型权重或 Rust 工具链。旧环境请先用 `python -m pip install -r requirements.txt` 更新依赖并重启服务。[完整操作与开源组件](docs/MOLECULAR_STUDIO.md) · [三维与绘图](docs/STUDIO_VIEWER.md) · [MCP 和技能](docs/AGENT_INTEGRATION.md)

![工作室使用本机编码库对照水杨酸与阿司匹林的两种相似度](docs/screenshots/studio-comparison-zh.png)

<details>
<summary>查看多样性挑选、结构编辑与三维测距实测截图</summary>

![结构筛选与多样性挑选](docs/screenshots/studio-overview-zh.png)
![二维结构编辑](docs/screenshots/studio-draw-zh.png)
![阿司匹林三维构象及原子间距](docs/screenshots/studio-conformers-zh.png)

</details>

### 从 PDF 或图片导入分子

在分子编码、性质预测或骨架划分面板点击 **识别 PDF / 图片**。用 [DECIMER.ai](https://github.com/Steinbeck-Lab/DECIMER.ai) 提取候选 SMILES，对照原图和本机 RDKit 绘图，修改后勾选要追加的分子。已有输入会保留。[操作与自托管说明](docs/guides/WORKFLOW_GUIDE.md#从结构图提取-smiles)

仅此功能需要 Rust 客户端。安装 [Rust 稳定版](https://rustup.rs/) 后，在项目根目录构建一次。

```bash
cargo build --release --locked --manifest-path native/decimer/Cargo.toml
```

**上传前请核对地址。** 默认在确认后将整个文件发送到 `https://decimer.ai`。保密资料请使用可信的自托管服务，启动工作台前设置 `ZAO_DECIMER_URL`。普通 SMILES 和 CSV 导入不调用 DECIMER。

![工作台中对照原图与 RDKit 结构，复核阿司匹林和咖啡因](docs/screenshots/decimer-zh.png)

## 实测截图

这些截图来自 **v0.7.0** 在 **Debian GNU/Linux 13、Chromium 156、CPU** 上的实测。浏览器连接本机 FastAPI 服务，使用 Python 3.12.14、PyTorch 2.15.0+cpu、RDKit 2026.9.3 和 `zao` 0.1.0。结构校验、骨架划分和经典描述符建模均通过真实依赖运行。本次环境没有获授权的 Hugging Face token，权重下载请求返回 HTTP 401，因此截图中的工作流均在无预训练权重的条件下完成。

### 分子结构校验

载入内置样例后，8 个分子均通过二维结构与编码域预筛。页面逐行显示分子量、原子数及校验状态。

![载入内置示例后的分子结构校验与二维结构预览](docs/screenshots/01-preview-zh.png)

### 骨架划分

以 `generic` 骨架定义执行默认 4 折划分。12 个示例分子分为 4 个骨架组，最大组占 6 个分子（50%）。界面给出每行所属的折，并导出 CSV。

![实际执行骨架划分后的分组、结构和输出摘要](docs/screenshots/02-scaffold-zh.png)

### 任务与历史

在同次实测中打开已完成的任务记录，查看参数和结果文件。历史记录可以跨服务重启保留。

![已完成任务的历史记录、参数与文件](docs/screenshots/03-queue-zh.png)

### 原理与公式

17 节内容在浏览器中用原生 MathML 渲染。章节目录、搜索和温度交互演示可离线使用，公式徽章标记源码对应、标准公式或架构示意来源。 [原理文档与参考文献](docs/THEORY.md)

![实际工作台中的原理与公式面板](docs/screenshots/04-theory-zh.png)

### 环境与文件管理

这里可核对当前运行环境、权重缓存以及本地文件。图中的平台及硬件状态来自本次 Linux 实测。

![Linux 实测环境、引擎状态和本地文件](docs/screenshots/05-system-zh.png)

### 经典描述符建模

在「性质预测建模」载入 24 分子 ESOL 水溶性示例，关闭 ZAO 4D 表征和自动优选特征块，以经典描述符在 CPU 上训练回归模型。使用 5 次 Optuna 尝试、3 个骨架折和 1 个 CPU 工作进程。拟合图和 R²、RMSE、MAE 来自训练集，SVM 与 LightGBM 的交叉验证分数单独显示。实测还载入已保存的模型预测新输入并下载 CSV。样例用来验证工作流，评估对未见数据的泛化能力需另留测试集。

![ESOL 使用经典描述符完成训练后的模型和评估结果](docs/screenshots/06-training-zh.png)

### MOF 示例配体提取

载入仓库内置的 H₂ 储氢示例并提取配体，实际返回 12 个配体条目，显示来源、封端置信度和结构校验。示例使用本地目录，无需 `egmof-rs` 或 ONNX 模型。 [运行步骤与外部引擎配置](docs/guides/EGMOF_INTEGRATION.md)

![通过内置 MOF 示例提取并校验配体](docs/screenshots/07-materials-zh.png)

### 离线架构图

2D 图展示资料中的张量流和模型组件，3D 图用立体布局表达各层关系。浏览器实测覆盖 2D 节点键盘选择与 3D 视角旋转、重置。 [2D HTML](docs/architecture/zao_architecture_2d.html) · [3D HTML](docs/architecture/zao_architecture_3d.html)

<details>
<summary>查看 2D 与 3D 架构实测截图</summary>

![在浏览器中打开并选中节点的 2D 架构图](docs/screenshots/08-architecture-2d-zh.png)

![在浏览器中旋转视角后的 3D 架构图](docs/screenshots/08-architecture-3d-zh.png)

</details>

浏览器还验证了真实训练任务刷新后重新连接、骨架和预测 CSV 下载，以及 390 px 窄视口下四个面板的切换。

## 功能与数据流

| 面板 | 输入与主要操作 | 结果或依赖 |
| --- | --- | --- |
| 分子编码与分析 | 粘贴 SMILES、载入预设或导入 CSV / SMI，预览结构后运行编码 | ZAO 编码输出 2,048 维向量与配套 CSV。页面显示有效与失败行、PCA 投影及最多 60 个有效分子的余弦热力图 |
| 相似性检索 | 选择已存在的表征库，按行选择库内查询分子，或输入新 SMILES | 返回按余弦相似度排序的 Top-K，可排除自身、设分数阈值与导出 CSV。新 SMILES 查询需要可用编码引擎 |
| 聚类与挑选 | 选择表征库，以固定随机种子执行 k-means 与 MaxMin 挑选 | 按簇着色的 PCA、各簇代表分子、大小与平均余弦相似度，另有多样性子集和 CSV。使用现成向量 |
| 性质预测建模 | CSV 选择结构列与目标列，检查数据预检与评分建议，训练回归或分类模型 | SVM 与 LightGBM 集成，支持 Optuna 和骨架分组交叉验证。可加载本机已签名模型并导出预测 CSV |
| 骨架划分工具 | 对照 `generic` 与 `murcko`，选择分组 K 折或训练／测试划分 | 骨架结构、分布和逐行划分标签，可保存 CSV |
| MOF 逆向生成 | 载入内置示例或 EGMOF 导出的 CSV，提取并校验有机配体 | 可导出配体并带入其他面板。生成依赖外部 `egmof-rs` 与 ONNX 权重，CIF 组装需要隔离的 EGMOF Python 环境 |
| 任务与历史 | 查看队列、任务阶段与日志，筛选已结束任务 | 可下载历史输出，并对具备复现参数的记录载入面板或重跑 |
| 原理与公式 | 搜索 17 节原理，浏览离线公式、章节链接与交互演示 | 支持 `#theory` 与 `#th-<章节>` 链接 |
| 环境与文件管理 | 检查平台引擎、内存、权重缓存标记、EGMOF 状态和本地文件 | 便于排查运行依赖并定位输出与模型 |

主工作台、分子工作室和 WaveLens 使用同一套亮色与暗色主题，默认跟随系统。点击顶栏的月亮或太阳切换，同一地址打开的窗口会同步更新。WaveLens 的背景按钮可单独调整三维视图。结构式绘图保留白底，便于辨认原子与化学键。

浏览器会保存语言与主题偏好。用 `?lang=en&theme=dark` 可以临时预览。窄窗口下可左右滚动导航栏，或聚焦标签后使用左右方向键。分类图例和交互图表提供键盘焦点，顶栏 **?** 可查看快捷键。

### 输入、输出与复跑

- **粘贴与导入**。文本框支持逐行 SMILES，或每行 `名称,SMILES`。CSV 建议用 UTF-8 和表头 `name,smiles`，训练时再增加目标列。SMI 文件每行先写 SMILES，空白之后的整段文字作为名称，可保留名称里的空格。 [输入与预检指南](docs/guides/WORKFLOW_GUIDE.md)
- **编码域**。结构筛查检查标准化、分子量严格满足 `100 < MW < 1000 Da`、显式加氢后原子数 `≤ 100` 和 MMFF94 参数。检查通过表示结构符合预筛规则，生成三维构象仍可能失败。编码导出保留对应的行位置。
- **向量库**。将 `<名称>.npy` 与同名 `.csv` 放在 `outputs/`。流式编码的 `<名称>_index.csv` 也可作为配套索引。保持索引行序和向量矩阵一致。无效或零范数向量不会出现在有效检索结果中。对新 SMILES 查询，使用与库一致的编码参数和向量来源。 [数据与脚本说明](examples/README.md)
- **划分与评估**。`generic` 合并环骨架拓扑相同的更多分子，`murcko` 保留杂原子与键级。比较最大簇占比，检查目标分布，并保存实际划分 CSV。训练页拟合指标来自训练数据，交叉验证分数受所选指标和折数影响。仓库中的 ESOL 样例用于展示操作步骤。 [实验指南](docs/guides/EXPERIMENT_GUIDE.md)
- **队列与取消**。占用模型或外部计算引擎的任务按提交顺序进入共享队列。使用已有向量的库内检索与聚类可单独运行，并计入面板显示的活跃任务总数。取消排队中的任务可撤回提交。本机训练或编码进入长计算时，取消请求可能要等到下一检查点才完成。刷新同一标签页可尝试重连任务，已结束的任务从历史打开。
- **复跑资料**。任务历史通常保留最近 300 条。大批次历史会省略超过 500 行的内联输入，有配套 CSV 时界面可按任务类型尝试恢复。归档时保留原始数据、划分 CSV、向量与配套索引、软件版本、引擎和参数。

| 运行目录 | 内容 |
| --- | --- |
| `outputs/` | 编码向量和索引、骨架划分、检索与聚类、预测及 EGMOF 导出 |
| `models/` | 本机训练的 `.joblib`、`.sig` 与 `.meta.json` |
| `jobs/` | 任务工作文件与 `history/` 中的 JSON 历史记录 |
| `logs/` | 桌面启动器写入的 `server.log` 等运行日志 |

本机训练的模型用工作区签名校验。迁移时保留模型、签名和元数据，并私下保存配套的工作区签名密钥 `.zao_model_signing.key`。确认来源的早期本地模型可用 `python -m app.model_io sign models/模型名.joblib` 补签名。历史和输出可包含原始输入或目标值，分享前请检查文件内容。 [故障排查](docs/TROUBLESHOOTING.md)

### 默认容量与性能

| 项目 | 当前工作台默认值 |
| --- | --- |
| 单次上传 | 50 MiB，另有独立的 SMILES 数限制 |
| 接收 SMILES 的主要请求 | 每次最多 5,000 行，结构预览最多检查前 36 条 |
| 活跃任务 | 默认 32 项，包含运行中、排队与独立后台任务 |
| 表征库 | 单库上限 200,000 行，实际内存用量取决于行数和向量维度 |
| 聚类 | 样本上限默认 4,000，超过时按种子抽样。余弦轮廓系数仅计算至 1,500 个点 |
| 编码参数 | 界面默认 10 个构象、批大小 16、CPU 并发 4、分块大小为本机 500 或 WSL2 200 |

环境变量及对应 API 范围见接口文档。显存不足时优先尝试减小批大小，同时留意系统内存和分块。CPU、CUDA、MPS 与不同构象后端的数值和耗时都可能有差别。重复评估时复用同一份已导出的向量与划分。 [API 参考](docs/API_REFERENCE.md)

## 安装与平台

```bash
git clone https://github.com/FelixJiashengFu/zao-workbench.git
cd zao-workbench
```

| 运行位置 | 构象生成 | ZAO 模型推理 |
| --- | --- | --- |
| Windows 本机 | RDKit CPU | CUDA 可用时走 NVIDIA GPU，否则 CPU |
| Windows 配合 WSL2 Ubuntu | `nvMolKit` GPU，需配置单独的 Linux 环境 | CUDA |
| macOS 本机 | RDKit CPU | Apple Silicon 上优先 MPS，其他情况按可用运行时回退 CPU |
| Linux 本机 | RDKit CPU | CUDA 可用时走 GPU，否则 CPU。可用浏览器操作 |

### Windows 本机

在 PowerShell 中创建环境、安装依赖并启动服务。

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=cu128 torch -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

无 NVIDIA GPU 时使用 `--torch-backend=cpu`。CUDA 安装需匹配可用的 NVIDIA 驱动与 PyTorch wheel。用 `powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1` 创建桌面快捷方式。启动器使用项目的 `.venv`，优先打开 Edge 或 Chrome 应用窗口，有问题先查看 `logs/server.log`。 [PyTorch 安装](https://pytorch.org/get-started/locally/)

### macOS 与 Linux

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch -r requirements.txt
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

Linux CPU 安装可给第二行加上 `--torch-backend=cpu`。在 macOS 上，可直接执行 `.venv/bin/python launch_zao_ui_mac.py`，或运行 `bash scripts/create_shortcut_mac.sh` 创建桌面入口。Apple Silicon 的 RDKit 兼容版本由 `requirements.txt` 约束。若项目位于 exFAT 外接盘并遇到 AppleDouble 元数据导致的安装错误，可将项目移到 APFS，或按故障排查手册使用 `pip`。 [故障排查](docs/TROUBLESHOOTING.md)

### Windows 上的可选 WSL2 引擎

在 Windows 先完成本机安装。进入名为 **Ubuntu** 的 WSL2 发行版，确认 `nvidia-smi -L` 能识别 GPU 后安装推理环境。

```bash
mkdir -p ~/zao-workspace
uv venv --python 3.12 ~/zao-workspace/.venv
uv pip install --python ~/zao-workspace/.venv/bin/python --torch-backend=cu128 torch "zao[gpu]"
```

后端使用该发行版及 `~/zao-workspace/.venv/bin/python`。WSL 中也需要可访问的权重缓存或登录凭据。完成后在 Windows 工作台刷新引擎状态。 [WSL 检查与故障排查](docs/TROUBLESHOOTING.md) · [上游 ZAO 安装说明](https://github.com/SyntheticGestalt/zao)

### 访问 ZAO 权重

在 Hugging Face 的 `syntheticgestalt/zao` 模型页登录并接受 **SG-TVAR-1.0**，再用具备读取权限的 token 执行 `hf auth login`。使用前面安装的环境中的 `hf`，例如激活虚拟环境后运行。Windows 和 WSL2 通常使用不同的 home 和缓存，按实际推理环境配置。

缓存优先级为 `HF_HUB_CACHE`、`HF_HOME/hub`、`~/.cache/huggingface/hub`。环境视图的缓存标记表示本地发现权重文件。要确认能否加载并编码，请运行实际的 `smoke_test.py`。 [Hugging Face 模型页](https://huggingface.co/syntheticgestalt/zao) · [登录命令](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-auth-login)

## 排查与自检

用安装工作台依赖的同一 Python 运行这些自检命令。

```bash
python scripts/doctor.py --json
python -m unittest discover -s tests -v
python scripts/check_docs_links.py
python smoke_test.py --device auto
```

- **环境体检**报告平台、包、权重缓存、目录和端口。可用 `--strict` 检查必需依赖与静态资源。
- **轻量测试和链接检查**可在未装权重的环境运行。依赖特定包或 Node 的用例会在缺项时跳过。仓库 CI 在 Ubuntu 和 Windows 运行静态检查，另有 Linux CPU HTTP 运行时检查、RDKit / SELFIES 化学测试和定时或手动触发的 macOS arm64 检查。
- **真实编码冒烟**用三条示例检查 `(3, 2048)` 输出和有限数值。需要完整依赖和可加载的权重。可用 `--device cpu` 区分加速后端与权重问题。macOS arm64 的真实冒烟 job 依赖仓库的 `HF_TOKEN` 和已获许可的账号。
- **页面打不开**时先检查 `logs/server.log`、`http://127.0.0.1:8765/api/health` 及端口占用。应用按单机单进程设计，保持环回地址和单个服务进程，以便状态、队列和模型缓存一致。
- **服务正常但不了解结果**时先核对「环境与文件管理」与「任务与历史」里的引擎、日志、错误和输出。报告问题可附去掉私有路径的 doctor JSON 及最小输入。 [故障排查手册](docs/TROUBLESHOOTING.md) · [问题模板](.github/ISSUE_TEMPLATE/bug_report.md)

## 文档索引

| 我想了解 | 文档 |
| --- | --- |
| 第一次使用，从六分子 CSV 做到检索、聚类与预测 | [图文使用说明书](docs/USER_MANUAL.md) · [六分子练习文件](examples/data/studio_demo_6.csv) |
| 无权重体验、CSV 预检、划分和复跑 | [实用工作流指南](docs/guides/WORKFLOW_GUIDE.md) |
| 实验数据准备、评估指标与复现记录 | [实验指南](docs/guides/EXPERIMENT_GUIDE.md) · [示例与数据](examples/README.md) |
| MOF 示例、外部引擎与 CIF 环境 | [EGMOF 集成指南](docs/guides/EGMOF_INTEGRATION.md) |
| 查看理论、参数和张量流程 | [原理与公式](docs/THEORY.md) · [2D 架构](docs/architecture/zao_architecture_2d.html) · [3D 架构](docs/architecture/zao_architecture_3d.html) |
| 查看端点、输入上限或参与开发 | [API 参考](docs/API_REFERENCE.md) · [开发者手册](docs/DEVELOPMENT.md) · [贡献指南](CONTRIBUTING.md) |
| 查看历史版本与引用格式 | [更新日志](CHANGELOG.md) · [引用信息](CITATION.cff) |

2D、3D 架构页面可保存到本机后用浏览器打开。原理与架构中的模型描述应按其所标注的来源解读。 [上游源码与说明](https://github.com/SyntheticGestalt/zao)

## 许可

工作台源代码采用 MIT 许可。上游 `zao` 软件包、权重及其许可覆盖的输出和下游产物受 SyntheticGestalt 的 **SG-TVAR-1.0** 约束。许可第 4.2 节限制分发，第 4.3 节规定了可公开的汇总统计信息及其条件。使用或分享这些产物前请查阅原文。 [工作台 MIT 许可](LICENSE) · [SyntheticGestalt 许可原文](https://github.com/SyntheticGestalt/zao/blob/main/LICENSE.md)
