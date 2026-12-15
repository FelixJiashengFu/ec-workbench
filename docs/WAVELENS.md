# WaveLens · 波函数分析

[在线工作台](https://felixjiashengfu.github.io/zao-workbench/) · [本机 ZAO](http://127.0.0.1:8765/#wavelens) · [English guide](#english-guide) · [验证与重现](#验证与重现)

![ZAO 工作台内的波函数分析](screenshots/wavelens-zh.png)

## 先看一个 π 轨道

打开页面后显示 1,3-丁二烯。坐标是演示用输入，计算采用 PySCF 2.15.0 的 PBE0/6-31G(d) 单点，未优化结构。所显示的量化数据来自电子结构计算。ZAO 模型的 2,048 维表征用于另一条分析路径。

1. 选择 **双窗对照**。左侧为 HOMO，右侧为 LUMO。拖动一侧可同步旋转，滚轮缩放。以相同的等值比较结点。青色和橙色表示波函数正负相位。翻转整条轨道的符号不改变它的密度。
2. 选择 **差分场**。默认显示 $|\psi_B|^2-|\psi_A|^2$。正区表示第二条轨道概率密度更大。丁二烯的对称性使正负区域质心几乎重合，即便两个区域的积分都明显非零。这个量没有包含激发态弛豫或组态混合。若要研究真正的差分密度，导入相同坐标系下两份已算好的电子密度 Cube，使用 **场相减 B − A**。
3. 打开 **二维切片**，改成 XZ，再用滑块扫过分子中心。点击或用方向键移动探针。底栏显示真实笛卡尔坐标与带符号的原始数值。每层独立用 asinh 拉伸颜色。斜网格的 XY、XZ、YZ 指文件三条基矢，不一定是正交的实验室轴。
4. 打开 **示例 → 水 → 表面映射**。默认给电子密度 $0.001\ e/a_0^3$ 等值面着色。色标蓝端为负电势，红端为正电势。可改变色标范围。极值取自三角网格顶点，经三线性插值得到。色标裁剪只改变显示。能量换算针对一个正单位试探电荷。
5. 打开 **三重态氧气**，分别选择 α 和 β。检查两套能级和自旋密度。**电荷与键级** 显示 Mulliken、Löwdin 电荷和 Mayer 键级。如数据只包含占据轨道，将不显示虚轨道能量或能隙。
6. 在三维区点击原子，或者点 **测量** 后用下拉框依次选取 2、3、4 个原子，读取距离、角和有符号二面角。键盘聚焦三维区后可用方向键旋转、加减键缩放、Home 复位。无 WebGL 时仍可用切片和导出。

![双相对照](screenshots/wavelens-split-en.png)

甲醛算例的静电势和原子布居可放在一起复核。在下图的色标约定下，氧原子一侧呈蓝色，羰基碳和氢一侧以红色为主。两种电荷方案对同一原子的分配并不完全一致。

![甲醛的静电势与原子布居](screenshots/wavelens-esp.png)

## 用自己的结构

| 使用场景 | 路径 | 计算位置 |
| --- | --- | --- |
| 有坐标或波函数 | 打开文件，或拖入一个或多个文件 | 浏览器后台线程 |
| 只有 XYZ | **新建计算**，粘贴原子数、注释行和 Å 坐标，复核电荷、多重度后运行 | 浏览器 RHF，或本机 PySCF |
| 有 SMILES、结构图或 SDF | 在 ZAO 打开 **分子工作室**，复核结构后进入 **波函数分析** | 先用本机 RDKit 生成构象 |
| 要指定一个构象 | 在工作室点 **查看 3D 构象 → 用此构象计算波函数** | 保留该构象的 MolBlock 坐标，不重新嵌入 |
| 要在外部程序计算 | 从计算窗口保存 ORCA `.inp` 或 Gaussian `.gjf` | 在独立安装的外部程序中复核并执行 |
| 要在其他软件继续分析 | 导出 Molden 或单通道 Cube，交给 Multiwfn 等工具 | 自行安装的工具，工作台不执行任意菜单命令 |

### 试一次浏览器计算

在线版 **新建计算** 中可直接粘贴下面三行坐标及前两行头部。选择电荷 0、多重度 1，在浏览器计算。RHF/STO-3G 总能量应接近 −74.96292795 Eh。改变几何后计算结果会随之改变。该实验只求指定几何的能量和轨道。

```text
3
Water / angstrom
O    0.00000  0.00000  0.00000
H   -0.75695  0.58588  0.00000
H    0.75695  0.58588  0.00000
```

浏览器求解器仅用于小分子预览。限 H–Ne、闭壳层单重态、最多 36 个 STO-3G 基函数，至少一个空轨道。它在独立 Worker 中直接求解 RHF，计算一、双电子积分，用重叠矩阵正交化、高斯基组、Jacobi 对角化与 Pulay DIIS 迭代。超过 80 步仍不收敛时拒绝输出。受限解可能不稳定，收敛本身不能保证得到了最低能态。小基组的轨道能隙不能替代光谱或实验。比较材料时还需检查电子态、溶剂、构象和基组收敛性。

### 安装可选的 PySCF 引擎

在已配置的 ZAO 根目录运行。单独的环境让 PySCF 和 ZAO 分别管理其数值依赖。浏览器版、文件解析和预计算示例无需此步骤。

```bash
uv venv --python 3.12 .venv-wavelens
uv pip install --python .venv-wavelens/bin/python --only-binary=:all: -r requirements-wavelens.txt
```

本机 ZAO 会依次检查 `ZAO_QUANTUM_PYTHON` 指定的绝对路径、仓库内的 `.venv-wavelens` 和运行服务的解释器。只配置可信任的 Python。macOS 和 Linux 依赖对应架构的 PySCF 二进制轮子。Windows 用户可直接使用浏览器算例和 RHF，或在 WSL/Linux 环境运行包含 PySCF 的整套工作台。Windows 本机服务不会自动调用 WSL 中的解释器。

- 本机使用 CPU，支持 HF、PBE0、B3LYP 以及 STO-3G、6-31G(d)、def2-SVP。多重度为 1 时用受限形式，其余为非受限形式。开壳层需自行选择合理的自旋态并检查 ⟨S²⟩。本机单点限 H–Ar、48 个原子、160 个电子、400 个基函数、300 秒。解释器已配置不代表依赖全部可用。
- 可选 **计算静电势**，在 40³ 网格上用核势减去电子分布的库仑势。保留 float32 网格，映射时用双精度插值。改变 A 的等值面分辨率不会提高静电势源网格分辨率。更精细的映射可导入独立的 B 场。
- 任务使用 ZAO 队列。同一时刻只运行一项重计算。可取消等待或正在计算的任务。**任务与历史 → 查看结果** 能重新打开已完成的计算，包含几何、轨道和可选的静电势。历史记录按工作台规则保留和清除。
- 浏览器只在点击本机操作后向同源服务发送所需数据。导入和浏览器计算使用内存，刷新前请显式导出。**WaveLens JSON** 保存可重新打开的单点结果。**分析记录 JSON** 保存输入哈希、网格参数、算法和读数，复现还需要原始输入文件。双窗导出 Cube / OBJ 对应 A，差分导出当前差分场。PNG 保存当前视图。CSV、JSON 和输入文件可能包含结构，请自行决定分享范围。

## 从分子工作室返回 ZAO

1. 通过编码、预测或骨架划分面板进入分子工作室。勾选 1–12 条结构，点 **批量量化计算**，检查规范 SMILES 去重结果，再明确选择方法与基组。批量路径需要本机 PySCF。每种结构生成最多 8 个 ETKDGv3 候选，选择已收敛候选里力场能最低的一项。未指明立体化学、自由基、非中性和超限结构会跳过。离子和开壳层请逐个复核。
2. 每项分别进入 ZAO 队列。停止后已完成结果仍保留。关闭页面不会提交剩余结构，已提交的任务可以从任务页处理。**写回工作室散点图** 将这批结果按规范 SMILES 匹配到原来的列表，替换上一批量化列。相同结构的重复行共享数值，失败行为空。下拉轴可选 HOMO、LUMO 或 Δε，与 QED、Tanimoto 或已有的 ZAO 近邻余弦对照。编辑分子后旧量化值失效。
3. **送回 ZAO** 追加分子名和 SMILES 到编码、预测或骨架划分。只传分子身份，ZAO 编码仍按模型自己的方式生成构象。自定义输入必须核对文件附带的 SMILES 是否对应几何。
4. **传给 ZAO 建模** 可选择能隙、HOMO、LUMO 或中性体系偶极矩模长。按方法、基组、电荷与多重度筛选，同 SMILES 保留第一项。轨道标签限受限计算，至少两行才能传入。已有训练数据会先确认。此操作只载入标签并预检。小批量演示数据不足以证明模型泛化能力。请避免同一分子的构象跨训练集与测试集，并检查独立骨架数量。

![量化数值回到分子工作室](screenshots/wavelens-studio.png)

## 读取约定与数值边界

| 输入 | 能读到什么 | 使用时留意 |
| --- | --- | --- |
| Cube / CUB | 单场、NVAL、多 MO 交错值、D 指数、非正交网格 | Z 最快，轴数全负时沿用 WaveCraft 的 Å 约定，三轴须同号。标量单位由输入决定。上限 800 万个值，最多 128 个通道 |
| Molden / ORCA `.molden.input` | GTO、实轨道、占据数、α/β、能级 | s、p、sp、5D/6D、7F/10F。保留 orca_2mkl 的 Title，程序据此区分归一化和 f 相位约定 |
| Gaussian FCH / FCHK | 分子取向、能级、SCF 分子轨道、可选偶极矩与电荷 | 有匹配的 s–f 系数时重建轨道。密度按已读轨道占据数计算，不自动读取相关密度矩阵 |
| WFN / WFX | 原始笛卡尔高斯函数到 g，已存储的轨道和密度 | WFN 的自旋标签通常不明确。WFX 支持显式 α/β。仅使用显式轨道，不补 EDF 芯电子或缺失的空轨道 |
| ORCA / Gaussian 输出 | 正常结束的常规分子计算中最后打印的坐标和能级，部分文件含电荷、键级 | 可能只打印少数空轨道。文本能级表不足以重建轨道形状。多任务、非标准和截断输出建议用独立波函数文件 |
| XYZ | 单帧笛卡尔坐标，单位 Å | 不会猜测拓扑、质子化或自旋。渲染器按几何推断的连接只作示意 |

单个文件至多 128 MiB，工作区最多 16 项、总输入 256 MiB。Molden / FCHK 至多 1,600 个基函数。大矩阵、密网格及多面片可能需要更多浏览器内存。每相等值面至多 25 万个顶点。若界面报告截断，优先增加源网格覆盖范围。默认给解析轨道的各轴两边留约 5.5 bohr，弥散体系可能需要更大外部 Cube。

- 实空间积分用完整网格张量积梯形权重与 $|\det A|$，$A$ 的列为网格步矢。解析函数在核附近的尖峰可能无法由均匀格点解析。比较积分与电子数、轨道范数时请提高网格密度做收敛检验。等值面采用每个体元六个四面体的线性插值，法向按 $A^{-T}$ 变换。触及边界时不报封闭体积。
- 同一体系下的双窗对照给出归一重叠 $\langle A,B\rangle/(\|A\|\|B\|)$ 和绝对值函数的归一重叠。两个不同来源相减要求格点一致，或显式将 B 插值到 A 且完整覆盖。没有坐标对齐、周期延拓或外推。原始轨道差可选整体符号校正，不能解决简并子空间的任意旋转。
- DOS 是所选自旋已加载的能级以高斯核展宽后的局部视窗，σ 以 eV 计，曲线纵向按峰值缩放。Mulliken 与 Löwdin 电荷取决于基组和布居方案。Mayer 键级表默认筛选 ≥0.10，导出包含源文件可用的原子对。带电体系的偶极矩依赖原点。

## 验证与重现

五个公开示例来自[生成脚本](../scripts/wavelens_examples.py)中列出的坐标。PySCF 的 AO 求值和密度矩阵提供独立参考。重跑时简并轨道可能发生旋转，单条轨道也可能整体变号。若重新生成示例，请同时更新对应的逐点参考。

| 检查 | 本次本机结果 | 测试位置 |
| --- | --- | --- |
| 5 个体系的前线轨道与密度 | 原子附近偏轴点的最大绝对差 < 1.1 × 10⁻¹⁴（各自原子单位） | [数值测试](../tests/wavelens/science.test.mjs) |
| 5 个静电势网格，每个取 4 点 | 对照 `int1e_rinv` 的最大绝对差 < 4.2 × 10⁻⁹ a.u.，未计入曲面插值误差 | [参考值生成](../scripts/wavelens_examples.py) |
| 浏览器 RHF 与 PySCF，8 个固定几何 | 总能量最大绝对差 < 4 × 10⁻¹³ Eh，同一 STO-3G 参数 | [RHF 参考值](../tests/wavelens/rhf.json) |
| ORCA 6.1.1，5 份计算，每份取 94 点 | Molden / WFX 的密度最大绝对差 < 1.7 × 10⁻⁹，WFN / WFX < 4.0 × 10⁻⁸，单位 e/bohr³ | [本机交叉检查](../scripts/verify_wavelens_orca.mjs) |
| $e^{-r^2}=e^{-1}$，边长 4 bohr 的 41³ 网格 | 球面积相对误差约 0.050%，体积约 0.256% | 正负相、斜网格和截断另有测试 |

上述结果检查代码与文件约定的一致性。它们不代表基组误差、实验精度或任意外部文件的准确性。

```bash
# 仓库根目录，Node.js 22+ 和 Python 3.12
node --test tests/wavelens/*.test.mjs
python -m unittest tests.test_wavelens -v
python scripts/build_wavelens.py /tmp/zao-wavelens-demo
python -m http.server 8120 --directory /tmp/zao-wavelens-demo --bind 127.0.0.1

# 可选，使用单独配置的 PySCF 解释器，重新计算并写入五个示例和参考值
.venv-wavelens/bin/python scripts/wavelens_examples.py

# 可选，使用自己安装并获许可的 ORCA 及同目录下的 orca_2mkl、orca_2aim
node scripts/verify_wavelens_orca.mjs /path/to/orca
```

## English guide

[Open the interactive page](https://felixjiashengfu.github.io/zao-workbench/?lang=en) or choose **WaveLens** in the desktop sidebar with **Alt+0**. The site publishes a restricted list of static assets. It does not connect to a ZAO server, run ZAO inference, collect SMILES or upload input files. The desktop module uses the same browser code plus explicitly requested local operations. Export work before refreshing. The optional PySCF single points include structure and wavefunction data in local History.

- **Explore** the precomputed PBE0/6-31G(d) cases. Compare the two frontier orbitals in synchronized views. In Difference, $|B|^2-|A|^2$ illustrates a single-orbital redistribution. For a difference of independently calculated densities use **B − A** on matched grids. A global sign flip is optional for real MO amplitudes. The code does not register different geometries or extrapolate outside the second grid. Use **Map** to view electrostatic potential on the 0.001 a.u. density surface in the examples. Negative potential is blue. Positive potential is red.
- **Open** Cube, Molden, FCHK, WFN/WFX, standard completed ORCA/Gaussian text outputs, XYZ, or a WaveLens single-point JSON file. Spherical and Cartesian Gaussian shells through f are supported for conventional Molden/FCHK. AIM primitives through g are supported. Occupied-only data has no inferred virtual orbitals. Keep the orca_2mkl title for correct primitive normalization. Printed energies alone cannot yield 3D orbitals. Coordinates in a Cube with all three negative axis counts are treated as Å. Check scalar units and grid extent.
- **Calculate** a small closed-shell singlet from an XYZ geometry directly in the browser. The CPU worker runs RHF/STO-3G for H–Ne up to 36 basis functions. This modest basis is for exploration. Confirm the charge and multiplicity for each geometry. No geometry optimization is performed. To run HF, PBE0 or B3LYP on desktop, use the isolated PySCF installation commands above on a supported Linux/macOS system. A trusted absolute `ZAO_QUANTUM_PYTHON` overrides automatic detection. The local limits are 48 atoms, 160 electrons, 400 basis functions and 300 seconds. Windows users can run the browser solver or run the complete app in a supported Linux environment.
- **Connect** a reviewed Studio conformer directly or select up to 12 entries for queued, neutral closed-shell single points. **Plot in Studio** joins successful results by canonical SMILES and adds three descriptor axes. Repeated structures receive the same values. Failure cells remain blank. Compare against an existing ZAO neighborhood or load matching single-point labels into regression preflight. The modeling dataset requires sufficient diverse groups. No training starts on import.
- **Export** PNG, WaveLens result JSON, a source-hash analysis record, Cartesian XYZ, single-field Cube, OBJ meshes and CSV tables. Export Molden for Multiwfn or input decks for ORCA and Gaussian. Verify keywords and state before running external software. No external executable is bundled.

## 来源与许可

- 波函数工作流参考 [WaveCraft v4.0.13](https://github.com/yangdw2024/WaveCraft/tree/8df1f512759977e51bef162eb80a435262c2d95e)。ZAO 使用本仓库的浏览器解析、四面体等值面、求解器和队列。保留[上游 MIT 声明](../app/static/wavelens/NOTICE.txt)及 [3Dmol.js 许可](../app/static/vendor/LICENSES.txt)。没有内嵌 WaveCraft 的 Rust 服务、SSH、AI 代理或 Multiwfn 二进制。
- 数据格式参见 [Molden](https://www.theochem.ru.nl/molden/molden_format.html)、[Gaussian 格式化检查点](https://wild.life.nctu.edu.tw/~jsyu/compchem/g09/g09ur/f_formchk.htm)、[WFX](https://aim.tkgristmill.com/wfxformat.html)、[Cube 格式约定](https://h5cube-spec.readthedocs.io/en/latest/cubeformat.html)与 [ORCA 转换工具](https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/utilities.html)。不同导出器可能采用不同的归一化、单位和轨道顺序。
- 数值方法参见 [PySCF SCF](https://pyscf.org/user/scf.html)、[PySCF Molden](https://pyscf.org/_modules/pyscf/tools/molden.html)、[PySCF 体数据](https://pyscf.org/_modules/pyscf/tools/cubegen.html)、[高斯积分递推的教学推导](https://joshuagoings.com/2017/04/28/integrals/)及 [Hehre、Stewart 与 Pople 的 STO-nG 工作](https://doi.org/10.1063/1.1672392)。H–Ne 的 STO-3G 数值采用 PySCF 2.15.0 随附的 EMSL Basis Set Exchange 表。
