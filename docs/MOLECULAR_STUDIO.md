# 分子工作室 · Molecular Studio

[使用指南](#从一张图开始) · [English](#quick-start) · [编辑器与三维操作](STUDIO_VIEWER.md) · [插件与技能](AGENT_INTEGRATION.md) · [API](API_REFERENCE.md#分子工作室)

## 从一张图开始

1. 在分子编码面板点「识别 PDF / 图片」，按 [DECIMER 操作指南](guides/WORKFLOW_GUIDE.md#从结构图提取-smiles) 复核后追加。也可以直接粘贴 SMILES，或跳过这步，在空面板打开「分子工作室」查看示例。
2. 点击「分子工作室」。打开时复制当前面板的分子列表，原来的草稿、训练状态和任务保留在工作台。每批最多 200 行。空面板的 8 个示例仅用于演示，第一次导入或绘图时会替换示例。
3. 在 SMARTS 框输入 `c1ccccc1` 并点「匹配子结构」。结果只显示命中的分子，二维图标出首个匹配。取消「仅匹配项」即可连同未命中者一起比较。也可以输入 `C(=O)O` 匹配包括羧酸和酯在内的结构。
4. 选择任意一行，点击「设为参照」。横轴改为 Tanimoto，纵轴选 QED。点击散点查看分子，拖动框选，或用表格中的复选框选择。切换筛选条件时，被隐藏的分子会取消勾选。
5. 点击「多样性挑选」选择指纹差异大的结构，或自行勾选。将已选行导出，或在底栏选「分子编码」「性质预测」「骨架划分」并点击「追加已选分子」。同名分子加序号，新增骨架行的目标值留空。关闭工作室会丢弃未导出的工作室批次。

[独立工作室](http://127.0.0.1:8765/static/studio.html) 也可以直接打开。使用自定义端口时改用实际端口。独立页面在同一标签页通过会话存储将选中项传回工作台。主页面的工作室使用同源窗口消息，在应用内完成交接。

## 从名称、文件或手绘结构开始

| 输入 | 操作与边界 |
| --- | --- |
| SMILES / CSV / SMI | 单行支持 `名称,SMILES`、`SMILES 名称` 和裸 SMILES。CSV 识别 smiles、smi、mol、canonical_smiles 列，其他列名请先在主面板映射。 |
| SDF / SD / MOL | 以 UTF-8 读取标题和结构。原三维坐标、构象系列、实验属性列不会随导入保留，请保存原文件。无法解析的记录会提示。 |
| InChI / SELFIES | 使用 `.inchi` 或 `.selfies`，每行一个编码，可在空白后加名称。工作室中文件选择上限为 5 MiB。 |
| 绘制与编辑 | 新建结构或编辑当前分子，复核原子价、键型、同位素和立体化学。修改结构后原有向量不再对应，需重新编码。 |
| PubChem / ChEMBL | 选择数据源，输入化合物名、PubChem CID 或 ChEMBL ID，点击「查询」。查看来源链接和结构，手动选择「加入」。同名结果需核对盐型及立体化学。 |

**数据边界**。筛选、绘图、构象和向量对照均使用本机资源。「查询数据库」只向所选服务发送输入的关键词及查询所需参数。库、文档、整批 SMILES 不会自动上传。单独的 DECIMER 识别会在用户确认后上传完整文件。工作台草稿和结果导出会包含结构。MCP 工具返回的内容可能进入客户端模型上下文。

数据库查询使用 [Google DeepMind Science Skills](https://github.com/google-deepmind/science-skills) 的两个原版脚本，依赖 `polite-http==0.1.5`。更新现有环境时运行 `python -m pip install -r requirements.txt`。若环境中缺少包，工作台会尝试本机 uv 的离线缓存，不会自动联网安装。查询有 25 秒时限，逐个发起。使用数据请核对 [PubChem 引用规则](https://pubchem.ncbi.nlm.nih.gov/docs/citation-guidelines)、[PUG REST 说明](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest) 与 [ChEMBL 使用条款](https://chembl.gitbook.io/chembl-interface-documentation/about)。

## 量化结果与化学空间

单个分子可从详情页打开 **波函数分析**，也可在 **查看 3D 构象** 中使用当前构象。返回时保留工作室批次。勾选 1–12 行后点 **批量量化计算**，使用本机 PySCF 计算并将结果按规范 SMILES 写回散点图。可在两条坐标轴选择 HOMO、LUMO 或 Δε。若分子来自表征库，还可对照 ZAO 余弦相似度。量化列只对这次选择和已算结构有效，请及时导出 CSV。详见 [WaveLens 方法和操作](WAVELENS.md)。

## 如何判断结果

| 项目 | 计算方式 | 解释限制 |
| --- | --- | --- |
| 描述符 | RDKit 计算分子量、精确质量、Wildman–Crippen cLogP、TPSA、HBD/HBA、可旋转键、Fsp³、形式电荷与重原子数 | 按输入结构计算，包括盐与对离子。不同软件的氢键受体和旋转键规则可能不同。 |
| 结构核对 | 异构规范 SMILES 判断精确重复，保留立体化学。另列 InChI、InChIKey、Murcko 骨架和未指派的四面体手性中心 | 不自动合并互变异构体或中和电荷。去重保留当前批次首次出现的结构。 |
| QED、五规则与 PAINS | [RDKit QED](https://www.rdkit.org/docs/source/rdkit.Chem.QED.html)。五规则分别计 MW > 500、cLogP > 5、HBD > 5、HBA > 10。PAINS 使用 RDKit FilterCatalog。 | 启发式提示，不能推断活性、安全性或合成可行性。ZAO 编码条件由主面板另行检查。 |
| 相似性 | RDKit 生成半径 2、含手性、2048 位的 [Morgan 指纹](https://www.rdkit.org/docs/RDKit_Book.html)。浏览器用 Rust/WASM 计算置位集合交集大小除以并集大小。 | 相同位集可能来自指纹碰撞。相似度 1 不能替代结构核对。 |
| 多样性 | 从可见的参照分子开始，否则以当前排序中首个有效分子为起点。按 [MaxMin](https://www.rdkit.org/docs/source/rdkit.SimDivFilters.rdSimDivPickers.html) 思路逐步选出到已选集合最小距离最大的分子，距离为 1 − Tanimoto。 | 同分时按当前顺序优先，不重复选相同位集，返回数可能小于请求数。与聚类页的向量距离挑选互补。 |

### 对照二维指纹与 ZAO 近邻

打开「ZAO 近邻对照」，选择本机已经编码的表征库，填写原始行号（从 1 开始）及近邻数。工作台先按 ZAO 余弦相似度取最多 199 条有效近邻，再在这批候选上计算 Tanimoto。两个排名均排除参照行和无法分析的结构，分数相同时共享名次。点击「排名差」查看绝对名次差大的分子。筛选后名次仍以原候选集为准。

此操作回答的是**在 ZAO 选出的邻居中，哪些分子按二维结构看最不一样**。截断后的排名差不能用来估算全库召回率。向量库的表征来源、分子标准化和构象参数都会影响结果。相似性分数不能证明分子具有相同性质。

### 导出与复核

CSV 适合查看选中行的结构、描述符与排名。SMI 便于再次导入。JSON 还保存参照、SMARTS 和来源，重新导入时仅读取名称与 SMILES 并重新计算。工作室底栏的 SDF 重新生成二维坐标及性质。三维窗口的 SDF 保留实际构象、力场能量和收敛状态，详见[三维说明](STUDIO_VIEWER.md)。如需保留不可解析的原始记录，请另存输入文件。

## Quick start

Open **Molecular Studio** beside the DECIMER button in Encode, Predict or Scaffold Split. An empty panel starts with a replaceable eight-molecule demo. Draw with OpenChemLib, import up to 200 records, or explicitly look up a compound by name or ID. Database queries send the typed query to the selected provider via the two pinned local Science Skills clients. Review the [database terms](../integrations/science-skills/NOTICE.md). The local tools do not need ZAO weights.

Use the name filter, a SMARTS such as `c1ccccc1`, or property filters. Choose a reference and change the scatterplot axes. Drag a rectangle, check rows or use the browser's Rust MaxMin picker. The picker uses chiral radius-2 Morgan fingerprints (2048 bits) and skips identical bit sets. QED, PAINS and rule-of-five checks are review aids. They do not establish activity or safety.

**ZAO neighbors** uses an existing library. Enter a one-based source row. The table compares embedding cosine and fingerprint Tanimoto ranks within the same ZAO shortlist. Ties share ranks. This is a local comparison, not a full-library recall metric. Export selected records as CSV, SMI, JSON or 2D SDF. Reimport reads structures and names only. The [3D viewer](STUDIO_VIEWER.md) exports conformers separately. **Append selected** retains existing panel input. Export your work before leaving Studio.

## 开源项目取舍与复现

| 项目 | 在本项目中的用途或取舍 |
| --- | --- |
| [OpenChemLib JS](https://github.com/cheminfo/openchemlib-js) · [3Dmol.js](https://github.com/3dmol/3Dmol.js) | 已随仓库提供本机版本，按需加载编辑器和 WebGL 查看器。[版本、许可证和校验值](STUDIO_VIEWER.md#offline-assets-and-provenance) |
| [RDKit](https://github.com/rdkit/rdkit) · [SELFIES](https://github.com/the-matter-lab/selfies) | 复用已安装的工具包。RDKit 的原生解析与构象计算在有超时限制的独立进程中执行。 |
| [Science Skills](https://github.com/google-deepmind/science-skills) · [ChEMBL Python client](https://github.com/chembl/chembl_webresource_client) | 采用前者的 PubChem 和 ChEMBL 脚本，避免同时维护两套 ChEMBL 客户端。[脚本来源](../integrations/science-skills/NOTICE.md) |
| [MCP Rust SDK](https://github.com/modelcontextprotocol/rust-sdk) | 构建本机 stdio 服务及配套[项目技能](AGENT_INTEGRATION.md)，将分析、预检和库查询开放给支持该协议的客户端。 |
| [DECIMER.ai](https://github.com/Steinbeck-Lab/DECIMER.ai) | 延续已有的 Rust 识别客户端；用户先复核候选，工作室再读取当前面板的分子。 |
| [mols2grid](https://github.com/cbouy/mols2grid) · [ChemPlot](https://github.com/mcsorkun/ChemPlot) | 借鉴联动筛选和化学空间可视化的交互。使用已有浏览器界面和可解释的描述符坐标，没有引入额外笔记本或降维依赖。 |
| [Ketcher](https://github.com/epam/ketcher) · [Open Babel](https://github.com/openbabel/openbabel) | 评估了额外编辑器和格式转换工具。当前输入由 OpenChemLib 与 RDKit 覆盖，避免重复打包与新增系统安装。 |
| [Cheminee](https://github.com/rdkit-rs/cheminee) · [datamol](https://github.com/datamol-io/datamol) · [ChEMBL Structure Pipeline](https://github.com/chembl/ChEMBL_Structure_Pipeline) | 大规模索引、额外处理层和数据库入库标准化各有用途。单机 200 行复核保留原始盐型、同位素和立体化学。 |
| [Chemprop](https://github.com/chemprop/chemprop) | 作为额外预测模型候选。训练需要独立数据和评价设计，当前工作流沿用现有 ZAO 模型与分组交叉验证。 |

浏览器直接加载仓库内的 `app/static/space.wasm`，用户无需安装 Rust。该模块没有外部导入，只接收 RDKit 生成的指纹位索引。开发者可在项目根目录用稳定版 Rust 与 Node 重建和检查。

```bash
rustup target add wasm32-unknown-unknown
sh native/space/build.sh
node native/space/check.cjs
```
