# 更新日志 · Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 的结构与 [语义化版本](https://semver.org/lang/zh-CN/) 约定。日期格式 `YYYY-MM-DD`。

> 版本号目前用于标记工作台自身的能力里程碑；`zao` 软件包与模型权重独立发版，不在本日志范围内。

---

## [Unreleased]

## [0.11.0] — 2027-01-02

### Added

- 训练导入支持 TSV、分号分隔表、带 BOM 的 UTF-16 和按行排列的分子清单。增加名称列、原始记录预览、跳过原因和导出功能。
- 增加可撤销的经典特征设置、训练种子、可下载的训练记录及 `doctor.py --check-training` 本机训练环境检查。
- 留出集新增残差与预测对照图、分类混淆矩阵、逐类指标、分组等权损失、未见母体与新骨架子集。支持按条件跨页导出、离线 HTML 和 [命令行复算](scripts/holdout_audit.py)。
- 新增[留出集验证与模型比较](docs/HOLDOUT_VALIDATION.md)。可按结构配对两份预测，核查训练结构、母体与骨架重叠，按骨架、指定分组或独立行计算配对 Bootstrap 区间，导出逐行 CSV 与 JSON 记录。
- 增加离线 ESOL / BBB 双模型示例及 `POST /api/holdout/validate`。消融脚本支持 `--ablation --audit-dir`，保留外层划分组和实际选用的特征块。
- 新增多模型批量筛选（`POST /api/predict/batch`）、任务血缘追踪（`chain_id`、`batch_id`、`session_id`）、命名会话与可编辑配方串联。
- 分子工作室接入 Molmass 和 Dimorphite-DL，可按 pH 范围检查候选质子化状态、查看天然同位素峰、复制结构并导出 JSON。[接口与边界](docs/API_REFERENCE.md#同位素与质子化)
- 工作室支持批量清理、撤销与重做、分批回写和筛选状态保留。DECIMER 支持原图对照、筛选、改名和二维编辑。
- 工作流显示步骤、前置检查与结果操作，聚类支持按筛选条件批量导出成员。WaveLens 增加批量进度与重试、稳定化收敛预设、视图快照持久化、多模式返回跟踪、等值面偏好和能级交互。
- 统一双语 label-first ARIA 辅助函数与 WCAG 2.5.3 守卫、共享状态播报器，并将工作台、工作室、DECIMER 与 Source 弹窗迁移到 `ZaoFocus` 焦点管理。

### Changed

- 验证时按请求复用结构与母体计算，可主动停止。最近预测可作为 A 或 B，训练结构可从当前训练表复制。
- 批量余弦检索按块计算并复用重复查询。优化库发现、聚类索引、结构解析、历史缓存和前端请求取消。
- WaveLens 优化双电子积分筛选、密度矩阵求值、等值面生成和线程间数据传递；通知与状态横幅叠加 `--glass` 背景满足 WCAG AA 对比度。
- 历史记录接口同时支持 `batch_id`、`chain_id` 与 `session_id` 联合筛选并返回全局 `batch_counts`；多模型批量预测接入统一血缘字段。
- 分子工作室改进散点图悬停卡（可悬停、`Escape` 关闭、ARIA 关联）、MPO 细项无障碍披露、范围筛选折叠态告警与浅色纸面令牌，并将图例筛选态与 `.is-active` 样式解耦。
- DECIMER 步骤条提升对比度与完成状态辨识度，行更新改为原地协调；留出集文件输入统一为单一 `aria-labelledby` 并接入共享状态播报器；历史链卡片以同级披露按钮替代嵌套 `summary` 按钮。

### Fixed

- 预测面板在窄屏上自动换行展示长特征组合，避免模型摘要撑宽整个页面。
- 避免把名称、编号或分组列默认选为目标。导入时保留原记录序号，拒绝错误编码与列数不一致的行。训练与预测串联时保留当前表的映射、清理结果和用户确认的模型名。
- 带标签的预测在导出时保留回归数值精度与数值类别标签。留出集真实值恒定时以 `null` 表示未定义的 R²。
- 修复 WaveLens 对话框在桌面视口下被裁切导致操作按钮超出可视区域的问题（`#wavelens-frame` 限高并在窄屏恢复自适应）。
- 修复多 PR 整合中的配方弹窗同步、当前表映射复用、会话切换重置与 QED 双框联动问题。
- 修复历史回放与来源跳转、分批回写丢行、对话框焦点、键盘导航及语言切换问题。隔离测试替身与 Playwright 资源清理，防止污染后续 HTTP 与化学测试。

## [0.10.0] — 2026-12-15

### Added

- 新增[六分子实操手册](docs/USER_MANUAL.md)，附可下载的练习数据和从结构筛选到预测的操作示例。
- 命令面板支持跳转到模型、表征库与历史任务。历史对比支持切换基准、查看结果和载入参数。
- DECIMER 增加拖放、粘贴与批量复核。分子工作室支持分批浏览、均匀抽样、近邻参照切换和多次添加检索结果。
- 增加簇成员分页与散点检视、表征库匹配建议、预测验证标签导入与回放，以及按任务 ID 追踪的骨架划分、训练和留出预测串联。
- 支持批量相似性检索、按所选行复制 SMILES 或导出 CSV，并可在浏览器内恢复草稿和结果快照。
- 波函数分析 WaveLens（Alt+0）接入分子工作室、任务记录和回归建模。支持具体构象交接、批量单点、规范 SMILES 对齐与量化属性散点图。
- 增加浏览器 RHF/STO-3G、可选 PySCF 单点和静电势、分子轨道对照、实空间差分、二维切片、DOS、布居分析及多格式导出。公开交互页与本机共享前端代码。[方法与限制](docs/WAVELENS.md)
- WaveLens 增加离线数值回归、独立 PySCF 参考数据、浏览器测试与可选的 ORCA 交叉验证。[English guide](docs/WAVELENS.md#english-guide)

### Changed

- 主面板、分子工作室、WaveLens、弹窗与两张离线架构图统一亮暗配色、字体、按钮和键盘焦点样式。主题可随系统或同源窗口的选择即时更新，切换不会重新加载分子或计算结果。
- 窄窗口将侧栏改为横向标签栏，支持左右方向键。任务状态和草稿操作仍可访问。
- 本机训练可分块编码并复用已保存的表征库。相似性检索和聚类在后台加载矩阵。大型表格支持分页，密集散点图可切换至 Canvas 渲染。
- 根据硬件和数据预检结果推荐参数。增加字段校验、图表键盘操作和减少动态效果支持。

### Fixed

- 分子工作室在散点图实际绘图尺寸未改变时保留原图，避免重复重绘干扰首次框选。
- 搜索和预测在预检期间阻止重复提交。取消串联时按任务 ID 处理，避免误操作其他任务。
- 修正清理输入、撤销和复跑时验证标签的对应关系。重置草稿会清除列映射和旧标签，采纳表征库建议后刷新页面可恢复选择。

### Security

- 加强本机服务与 EGMOF 配置的访问检查，限制 CSV 行扫描与结构图渲染数量。[本机访问限制](docs/API_REFERENCE.md#本机访问限制)

## [0.9.0] — 2026-12-12

### Added

- 增加双语分子工作室，可从分子编码、性质预测和骨架划分进入。支持本机二维绘图、SMARTS 子结构高亮、描述符与重复检查、PAINS 提醒、三维构象测距、SDF 和 SELFIES 等格式。
- 增加 Rust WebAssembly 指纹相似性与 MaxMin 挑选，支持在已有 ZAO 近邻中比较两种排名。数据库查询使用 PubChem 和 ChEMBL 的 Science Skills 脚本，需用户主动发起。
- 提供可选 Rust MCP 服务与仓库技能，默认只读，可按需启用编码和相似性检索任务。
- 分子编码、性质预测和骨架划分支持从 PDF 和结构图导入分子。可选 Rust 客户端连接 DECIMER.ai 或自托管服务，上传前确认目标地址。可对照原图和本机 RDKit 绘图，编辑、校验并勾选需要追加的 SMILES。
- 训练数据可一键清理与去重。编码和骨架划分可移除不合格输入，支持撤销并防止清空全部有效数据。

### Changed

- CSV、SMI 和 EGMOF 表格解析移到工作线程。目标列类型分析复用不同取值的解析结果。
- 改进焦点恢复，支持键盘滚动表格与日志。按 `Alt+/` 可查看快捷键。
- GitHub Actions 按提交 SHA 固定版本，Dependabot 每周检查工作流依赖。

## [0.8.0] — 2026-12-11

### Added

- 性质预测结果支持排序、按数值范围筛选和逐行勾选。检索命中、聚类代表、MaxMin 挑选结果和 EGMOF 配体也可按所选分子传入下游面板。预测结果支持先编码所选分子，再使用新生成的库聚类。
- 骨架划分支持映射目标列，可按划分结果筛选样本并送入训练。历史复跑会恢复名称、SMILES 和目标值。超过 500 行时从该次导出的 CSV 恢复。
- WSL2 批处理和 EGMOF CIF 组装显示分阶段进度。任务提交失败、轮询中断和训练预检失败时，界面显示具体原因。

### Changed

- 浏览分子库优先读取索引元数据。缺少有效性标记时分块扫描矩阵。并发浏览同一库时可复用索引，并发检索时可复用向量。索引或矩阵更新后缓存会刷新。
- 历史记录列表与统计共用一次扫描，记录数未超过保留上限时跳过清理排序。改进深浅主题的文字对比度，以及 2D、3D 架构图的状态播报、键盘操作和可悬停提示。

### Security

- 四个命令行示例统一处理 CSV 公式前缀，并保留数值。预检导出会在写入前报告多余字段或处理后重名的表头。
- 打开本机文件夹和关闭工作台服务的接口默认校验环回连接。远程部署需要显式启用主机控制。[访问控制说明](docs/API_REFERENCE.md#本机访问限制)

## [0.7.0] — 2026-12-10

### Added

- 新增中英双语操作指南，覆盖无需预训练权重的结构校验、骨架划分、描述符建模、文件导出与历史复跑。中英文 README 更新为本机 Chromium 实测截图。
- CI 新增 Linux CPU 完整运行环境，验证 FastAPI、RDKit、文件上传与应用路由。任务面板可查看独立后台任务及其进度。

### Fixed

- FIFO 队列与后台任务统一执行活动任务上限。线程启动失败会释放名额，同秒发起的搜索、聚类和骨架划分使用各自的导出路径。
- 历史记录写入使用独立临时文件，避免并发写入冲突。检索复跑定位原记录中的库内行，预测复跑会检查模型是否仍可用。
- 处理 CSV 和 SMI 导入中的格式错误与带空格标题。修复检索筛选期间的旧选项、界面草稿保存和部分键盘交互。
- 桌面启动器根据本机健康端点确认后端就绪，环境体检与工作台使用相同的权重缓存解析规则。EGMOF CIF 组装可保留虚拟环境 Python 入口。
- 顶栏显示工作台版本，系统明细继续显示上游 `zao` 软件包版本。3D 架构图修复触摸拖动和指针取消，并支持系统减弱动态效果偏好。

## [0.6.0] — 2026-12-09

### Added

- 异步任务支持取消、结构化进度、连接失败重试及页面刷新后重连。
- 新增编码、检索、聚类与训练结果的跨面板操作，以及任务历史的载入与重跑。
- 编码、训练和聚类面板新增智能推荐，训练 CSV 支持预检。

### Changed

- 图表采用事件委托，编码表格分页，隐藏标签按需绘制，后台暂停轮询。
- 控件统一忙碌态和访问性状态，慢请求的旧响应由前端丢弃。

- 表征库支持服务端筛选与分页，后台遥测使用轻量接口，系统探测、库索引和历史读取复用缓存。
- 优化相似度与 PCA 计算，支持大表格、散点图和原理面板按需渲染。
- 改善键盘标签导航、图表和表单的可读性，完善状态播报、焦点样式和主题色。

### Fixed

- 加固本机请求来源检查与 EGMOF 配置校验，限制上传大小、队列长度和完成任务缓存。
- 模型检查点采用签名校验。升级前创建且确认可信的本地模型可运行 `python -m app.model_io sign models` 重新签名。
- 统一 CSV 导出安全处理，校验骨架划分参数和输出路径。
- 取消同名训练时保留此前保存的模型，快速从聚类切换到检索时自动加载分子列表。

## [0.5.0] — 2026-12-07

### Added

- **离线中英双语界面切换（`中 / EN`）**：顶栏胶囊新增语言切换按钮，支持零刷新实时切换全站 9 个功能面板、图表、弹窗、任务队列、历史记录与后端动态文案；语言偏好持久化到 `localStorage`（键 `zao-lang`），支持 `?lang=zh` / `?lang=en` 临时覆盖；完全离线零外链（`app/static/i18n.js`）。
- **英文版「原理与公式」（17 节全量）**：新增 `app/static/theory_en.js`，与中文版 17 节结构、原生 MathML 公式、来源可信度徽章、锚点、跳转按钮和玻尔兹曼温度交互演示完全对齐，随语言开关实时切换。
- **测试**：新增 `tests/test_i18n.py`（10 个用例，校验脚本加载顺序、无外链资源、中英键与占位符一致、英文词典与英文原理页无残留汉字、MathML 结构完整）以及 macOS ExFAT `._*` 过滤与 `HF_HUB_CACHE` 探测单测。

### Fixed

- **macOS ExFAT 外接盘 AppleDouble (`._*`) 兼容**：`app/history.py`、`app/similarity.py`、`app/server.py` 跳过 macOS 在 ExFAT 卷上生成的 `._*` 元数据文件，并捕获 `UnicodeDecodeError`，避免 `/api/history`、表征库发现与文件列表报错。
- **自定义 Hugging Face 缓存路径探测**：`app/server.py` 的 `check_hf_weights_cached()` 与 `scripts/doctor.py` 现依次尊重 `HF_HUB_CACHE` 与 `HF_HOME` 环境变量（适配权重存放在外接硬盘的场景），未设置时保持回退到 `~/.cache/huggingface/hub`。

## [0.4.0] — 2026-12-07

### Added

- **相似性检索与虚拟筛选**（新标签页「相似性检索」）：`outputs/` 中每一对 `<stem>.npy` + `<stem>.csv` 都会被识别为表征库。可用库内分子或新 SMILES 作查询（新分子先经本机引擎编码），按余弦相似度返回 Top-K，支持最低相似度阈值、排除查询自身、2D 结构与 CSV 导出。编码失败（全 NaN）的行永远不会被检索到。新端点：`GET /api/libraries`、`GET /api/libraries/{stem}/molecules`、`POST /api/search`。
- **化学空间聚类与 MaxMin 多样性挑选**（新标签页「聚类与挑选」）：L2 归一化后做 k-means++（`n_init` 次重启取惯性最小），输出每簇规模、代表分子（离中心最近）、簇内平均余弦、余弦轮廓系数（≤ 1,500 分子时计算）、按簇着色的 PCA 散点；MaxMin 贪心挑选两两最远的子集并报告最小 / 平均余弦距离。超过 `max_molecules` 时按种子随机抽样。新端点：`POST /api/cluster`。
- **可见的任务队列**：`app/jobqueue.py` 的 `FifoJobLock` 取代原先的 `threading.Lock`——依旧一次只跑一个占用模型的任务，但严格按提交顺序授予，并可随时报告运行中 / 排队中的任务。新端点 `GET /api/queue`；顶栏新增队列胶囊、侧栏徽标与底部进度线。检索库内分子与聚类只用现成向量，不进入队列。
- **持久化运行历史**：`app/history.py` 在每个任务结束时写一条 JSON 到 `jobs/history/`（类型、引擎、参数、关键指标、输出文件、耗时、错误），默认保留最近 300 条。新标签页「任务与历史」支持按类型 / 状态筛选、展开查看、下载输出与删除。新端点：`GET /api/history`、`GET /api/history/{job_id}`、`DELETE /api/history/{job_id}`、`POST /api/history/clear`。
- **页间同款玻璃界面**：新增 `app/static/glass.css`（在 `styles.css` 之后加载），夜间为深海军蓝星空、日间为浅蓝灰纸面，悬浮毛玻璃胶囊顶栏与侧栏、珊瑚色强调、分段控件与开关、分子结构置于暖色纸面卡片。侧栏按「工作流 / 拓展 / 记录」分组。
- 测试：`tests/test_similarity.py`（库发现为纯标准库；数值部分需 numpy）、`tests/test_history_queue.py`（纯标准库，含 FIFO 顺序与互斥的并发测试）、`tests/test_library_api.py`（用轻量的 torch / zao 替身跑真实 FastAPI 路由；缺 fastapi / httpx / rdkit 时自动跳过）。

- 表征库也识别 `examples/stream_encode_library.py` 的输出：`<prefix>.npy` + `<prefix>_index.csv`（`index,name,smiles,ok`），向量维度直接从 `.npy` 头读取（不依赖 numpy）；`.npy` 与索引行数不一致时标记为不可用。

### Changed

- 编码、训练、预测、EGMOF 生成与 CIF 组装都会写入运行历史；队列中显示的任务标签如「编码 8 个分子」。
- 余弦热力图与各散点图不再硬编码浅色配色：改用 `--heat-lo` / `--heat-hi` 与 `chart-*` 样式类，随主题切换并在切换时重绘热力图。
- 聚类散点的分类色经色盲安全校验（亮 / 暗两套，均通过相邻对 CVD ΔE ≥ 8 与常规视觉 ΔE ≥ 15）；超过 8 簇时其余合并为「其他」灰色，并以图例、悬停提示与簇列表作为颜色之外的辨识手段。

## [0.3.0] — 2026-12-06

### Added

- **应用内「原理与公式」标签页**：17 节、50 余个公式块，覆盖构象生成与 MMFF94、EGNN / GIN、64-Query 注意力与 RBF 距离偏置、玻尔兹曼系综 Transformer、PCA / 骨架划分、SVM + LightGBM + Optuna、评价指标、骨架跃迁判据、EGMOF 的 DDPM / DDIM / WMSE、`[Lr]` 封端、显存与精度。公式用浏览器原生 MathML 离线渲染（无 CDN、无构建步骤）；支持搜索、目录滚动跟随、`#theory` / `#th-<章节>` 深链接。
- **公式来源徽章**：「与代码一致 / 标准形式 / 依架构图整理」三档，区分可在本仓库源码逐项核对的公式、教科书标准写法与依官方架构图整理的示意。
- **玻尔兹曼权重交互演示**：拖动温度 T，实时查看 10 个构象的权重与有效构象数 `N_eff = exp(H)`。
- **亮 / 暗色主题**：顶栏主题开关；默认跟随系统 `prefers-color-scheme`，选择存入 `localStorage`（键 `zao-theme`），`?theme=dark|light` 可临时覆盖；`app/static/theme.js` 在 `<head>` 同步执行以避免闪烁。
- `docs/THEORY.md`：原理页的 Markdown / LaTeX 孪生版（含 mermaid 流水线图与英文摘要）。
- `tests/test_theory_panel.py`：16 个用例，覆盖静态接线（标签与面板配对、既有标签不丢失、无外链资源、脚本加载顺序）与内容护栏（用 Node 加载 `theory.js`，校验 MathML 结构、徽章类型、锚点、跳转按钮、「源码定位」引用的函数确实存在）；本机没有 `node` 时自动跳过。
- README 新增截图 `07-theory-overview.png`、`08-theory-boltzmann-demo.png`、`09-theory-dark.png`。

- **EGMOF 任务取消与超时**：新增 `POST /api/jobs/{job_id}/cancel` 与面板上的「取消」按钮；`/api/egmof/generate`、`/api/egmof/build-cif` 新增 `timeout_sec`（默认 1800 s）。
- **本机访问防护**：`app/local_guard.py` 拒绝非本机 `Host`（DNS rebinding）和带外站 `Origin` 的写请求（CSRF），可用 `ZAO_ALLOWED_HOSTS` 放行；`/api/egmof/config` 保存前校验路径是否存在、是否可执行；EGMOF 请求列表加了长度上限。
- **跨平台冒烟自检**：`smoke_test.py` 自动按 CUDA → Apple MPS → CPU 选择设备，新增 `--device auto|cuda|mps|cpu`。
- **首个零依赖测试套件**：`tests/` 使用标准库 `unittest`，覆盖设备选择、环境体检与文档链接检查，不需要 torch / ZAO / RDKit / 模型权重。
- **轻量 CI**：`.github/workflows/ci.yml` 在 push 与 PR 时执行语法编译、单元测试、环境体检与文档链接检查。
- **真实编码冒烟 job**：`macos-arm64.yml` 新增 `real-smoke`，在 Apple Silicon runner 上安装 `torch` / `zao` / RDKit、下载 gated 的 `syntheticgestalt/zao` 权重并运行 `python smoke_test.py --device auto`（可手动指定 `mps` / `cpu`）。依赖仓库 secret `HF_TOKEN`（账号须已接受 `SG-TVAR-1.0`），缺失时优雅跳过；`actions/cache@v6` 缓存约 890 MB 权重，`PYTORCH_ENABLE_MPS_FALLBACK=1` 容忍缺少 MPS kernel 的算子。
- **环境体检脚本** `scripts/doctor.py`：一次性列出平台、Python、依赖、权重缓存、运行时目录与端口状态，支持 `--json`。
- **文档层**：`CONTRIBUTING.md`、`CHANGELOG.md`、`docs/API_REFERENCE.md`、`docs/TROUBLESHOOTING.md`、`docs/DEVELOPMENT.md`、`examples/README.md`。
- **仓库元数据**：PR / Issue 模板、`CODEOWNERS`、`.editorconfig`、`CITATION.cff`。
- **EGMOF 封端置信度**：目录升级到 schema v2，新增从 PORMAKE 构筑单元库推出的 `metal_links`（金属节点连接方式）。提取的配体带 `cap_confidence` / `cap_note`，母体 MOF 的金属节点不是纯羧酸根时（如 `N100` 铁卟啉）标注「封端近似」；配体 CSV 新增同名列。
- **化学 CI**：`ci.yml` 新增 `chemistry-tests` job，只装 RDKit + SELFIES，并以 `ZAO_REQUIRE_CHEM=1` 强制运行原先在 CI 中被跳过的封端化学测试；新增全目录封端不变量测试。

### Fixed

- EGMOF 子进程原先在读完 stdout 之后才调用 `wait(timeout=600)`，子进程卡死时超时永远不会触发，并会一直占着全局任务锁、阻塞所有 ZAO 任务。现在由独立线程读取输出，超时或取消时终止整个子进程树（POSIX 进程组 / Windows `taskkill /T`）。
- EGMOF 输出文件名只精确到秒，同一秒内的两次请求会互相覆盖；现在附带任务 ID 或随机后缀。
- 移除了 EGMOF 仓库自动探测中硬编码的个人临时目录。
- `docs/API_REFERENCE.md` 补齐 EGMOF 的 7 个端点与取消接口。
- `smoke_test.py` 原先硬编码 `device="cuda"`，在 macOS（MPS / CPU）与纯 CPU Linux 上无法运行；现与 `app.server._pick_local_device()` 的设备优先级一致。
- `nvMolKit` 不可用时自检脚本不再中断，改为报告「unavailable」。

### Changed

- **界面视觉打磨**（纯 CSS，追加在 `styles.css` 末尾）：渐变顶栏分隔线与品牌图标、导航激活条、卡片悬停阴影、按钮 / 输入过渡、标签切换动画、滚动条，并支持 `prefers-reduced-motion` 与打印样式。不改动任何既有标签页、元素 ID 或后端接口。
- `README.md` / `README.en.md`：新增徽章行、「原理与公式」章节（mermaid 流水线图、17 节目录、截图）、第 6 个功能模块与主题说明；文档索引表新增 `THEORY.md` 入口。
- `docs/DEVELOPMENT.md` / `CONTRIBUTING.md` / `docs/TROUBLESHOOTING.md`：补充目录地图、原理页维护约定（徽章不得虚标、`theory.js` 与 `THEORY.md` 同步）与 MathML 浏览器要求。
- `CITATION.cff` 版本升为 0.3.0。
- `README.md` / `README.en.md` 新增「开发环境自检与 CI」与「文档与工程资源」章节。
- CI 的 `actions/checkout` 与 `actions/setup-python` 升级到 **v7**（Node 24 运行时），消除 Node.js 20 弃用告警；`python-version: '3.12'` 输入保持兼容。
- **CI 拆分**：PR 快车道 `ci.yml` 只跑 `ubuntu-latest` + `windows-latest`；Apple Silicon 覆盖移到 `macos-arm64.yml`（每周一 03:17 UTC 定时 + `workflow_dispatch` 手动触发），避开 GitHub 托管 arm64 runner 排队 / 取消对 PR 的干扰。新增 arm64 架构断言，以及 `rdkit==2026.9.1` pin、无硬编码 CUDA、`workflow` 平台配置的回归护栏测试。
- 合并后清理了已并入 `main` 的旧分支 `fix/cross-platform-smoke-test` 与 `fix/macos-mps-display-and-rdkit`。

---

## [0.2.0] — 2026-11-30

### Added

- **macOS 支持**：本机引擎在 Apple Silicon 上自动使用 PyTorch MPS 加速，Intel Mac 回退 CPU；无需 WSL2 / CUDA（[#1](https://github.com/FelixJiashengFu/zao-workbench/pull/1)）。
- `launch_zao_ui_mac.py` 跨平台启动器与 `scripts/create_shortcut_mac.sh` 桌面快捷方式脚本。
- 前端改为平台中性标签，顶栏在非 Windows 平台隐藏/禁用 WSL2 入口。
- 后端跨平台 RAM / GPU / WSL2 探测守护逻辑。
- 中英文实验指南补充 macOS 安装与 exFAT 外接盘的 `pip` 绕行方案。

### Fixed

- 顶栏在 macOS 上错误显示 NVIDIA / CUDA 状态的问题：改为准确报告 Apple MPS 状态（[#2](https://github.com/FelixJiashengFu/zao-workbench/pull/2)）。
- Apple Silicon 上 RDKit 2026.9.2 / 2026.9.3 的 Murcko 骨架提取失败：在 `requirements.txt` 中把 macOS arm64 固定到 `rdkit==2026.9.1`（[rdkit#9836](https://github.com/rdkit/rdkit/issues/9836)）。

---

## [0.1.0] — 2026-11-29

首个公开版本。

### Added

- **ZAO 分子工作台**：为 SyntheticGestalt ZAO（4D 多构象小分子基础模型）提供无黑框的本地桌面 GUI，FastAPI 后端 + 原生 HTML/CSS/JS 前端，MIT 开源。
- **双引擎调度**：Windows 原生引擎（RDKit CPU 构象 + CUDA 推理）与 WSL2 `nvMolKit` 全 GPU 引擎一键切换，切换时自动卸载本机模型、清理 CUDA 显存。
- **四大功能模块**：分子编码与分析（2,048 维 `.npy` / `.csv`、余弦相似度热力图、2D PCA）、性质预测建模（`ZAORegressor` / `ZAOClassifier` + Optuna）、骨架划分与防泄漏检查、环境与文件管理。
- **进阶脚本** `examples/`：数据体检、严谨基准与消融、大库流式编码、4D 骨架跃迁虚拟筛选，附 3 个教学数据集。
- **中英双语 README** 与实验实战指南、2D / 3D 离线交互式技术架构图。

---

> `v0.3.0` 是本仓库首个发布的 [GitHub Release](https://github.com/FelixJiashengFu/zao-workbench/releases/tag/v0.3.0)；`0.1.0` / `0.2.0` 只是本日志中的历史里程碑，当时未打 tag，其内容已并入 0.3.0 的发布说明。此后按 `vX.Y.Z` 打 tag。

[Unreleased]: https://github.com/FelixJiashengFu/ec-workbench/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/FelixJiashengFu/ec-workbench/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/FelixJiashengFu/zao-workbench/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/FelixJiashengFu/zao-workbench/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/FelixJiashengFu/zao-workbench/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/FelixJiashengFu/zao-workbench/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/FelixJiashengFu/zao-workbench/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/FelixJiashengFu/zao-workbench/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/FelixJiashengFu/zao-workbench/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/FelixJiashengFu/zao-workbench/releases/tag/v0.3.0
