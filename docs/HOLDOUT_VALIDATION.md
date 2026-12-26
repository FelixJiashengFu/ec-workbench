# 留出集验证与模型比较

[English quick start](#english-quick-start) · [本机验证面板](http://127.0.0.1:8765/#holdout-validation) · [HTTP API](API_REFERENCE.md#holdoutvalidationrequest--apiholdoutvalidate)

两个模型在同一批留出分子上的误差相差多大？先固定评价终点、实验条件、单位和留出名单，再比较两份预测。若已用这些分子选过模型、调过阈值或筛过特征，请另留独立数据做最终评价。

## 从一份结果开始

1. [启动工作台](../README.md#本机启动)，在「分子性质预测建模」展开 **留出集验证与模型比较**。点击 **试用 ESOL 回归** 或 **试用 BBB 分类** 即可查看示例。两组数据均为教学用途，A、B 分别是使用 8 个 RDKit 描述符和 Morgan 指纹的随机森林，无需下载 ZAO 权重。
2. 在自己的带标签预测结果中点击 **用完整留出集验证**。工作台把整份结果带入 A，忽略当前排序、筛选和勾选。也可直接载入 A 表，添加 B 表或选择 **载入最近预测为 B**。只给 A 表时能查看单个模型的表现。
3. 如有共同训练集，载入实际参与拟合的分子清单。**复制当前训练表** 只取当前表的 SMILES，之后改列或清洗不会同步到副本，请自行核对训练来源。若 A、B 用了不同训练集，分别核查每份训练清单，并记录差异。面板无法从预测表推断训练成员。
4. 选择重采样单位，填写终点与单位，点击 **验证留出集**。先看纳入数、排除数和训练集重叠，再看指标与区间。点击损失分段筛选分子，或将当前页送到分子工作室复核结构。
5. **导出筛选结果** 包含当前排序下全部匹配行，跨越所有页。**下载逐分子 CSV** 与验证记录 JSON 保留所有源记录。**下载离线报告** 包含两份模型的诊断图表、方法、摘要和完整行表，双击 HTML 可查看或打印。示例和直接载入的工作台副本可在每个来源下点 **保存输入 CSV**，文件保留实际提交的 UTF-8 字节。请另存自己的输入和划分依据。导出物含结构、名称与标签，分享前请检查保密要求。

![ESOL 教学示例中的配对区间、重叠核查和逐分子损失](screenshots/holdout-validation-zh.png)

## 准备预测表

CSV 使用 UTF-8、逗号分隔和唯一的表头。下表仅演示列名和格式，数值为虚构示例。

```csv
name,smiles,actual,prediction,group
sample_1,CCO,-1.0,-1.2,batch_01
sample_2,C1CC1,-2.0,-1.7,batch_02
```

- A、B 都需要 `smiles`、`actual`、`prediction`。可用旧版消融导出的 `predicted` 替代 `prediction`。`name` 可选，`group` 用于自定义重采样。训练表只需 `smiles`。各表的尺寸上限见 [API 说明](API_REFERENCE.md#holdoutvalidationrequest--apiholdoutvalidate)。
- 回归填写有限数值。分类填写最终类别，先用独立验证数据确定分类阈值。将概率放进 `prediction` 会把它当成类别。分类标签中的 `ND` 等文本也会被视作类别，缺失值请留空。
- 配对依据是 RDKit 规范化的异构 SMILES。忽略原子映射号，保留已指定的立体化学、同位素、电荷和各片段。A、B 行序及名称可以不同，分子集合必须相同。程序先检查整表，重复结构、无效 SMILES、真实标签不一致或指定组不一致都会阻止配对。单表保留重复测量并计数。
- 仅真实值和所需预测均可用的行参与计分。查看 `included`、`excluded_reason`、`row` 和 `reference_row`，按从 1 开始的数据记录序号回查。某个模型在特定化学系列上集中失效时，完整配对上的分数可能过于乐观。

## 核查训练集重叠

提供训练表后，工作台按下列优先级为每一行分配一个互斥类别。总数包含排除行，分层平均绝对误差或误分类率仅基于纳入行。重叠行仍会计入可评估的总分。

| 标记 | 解读 |
| --- | --- |
| `seen_structure` | 训练集中出现过相同的规范化结构。先排查重复实验与划分泄漏 |
| `same_parent` | 两者经 RDKit FragmentParent 和 Uncharger 处理后相同。复核盐型与电荷差异 |
| `shared_scaffold` | 共享非立体 Murcko 骨架，或同属无环组 |
| `new_scaffold` | 在所提供的训练表中没有以上匹配 |
| `unchecked` | 未提供训练表，无法判断 |

母体核查不合并互变异构体，也不改变 A、B 的配对身份。骨架核查使用 [RDKit Murcko](https://www.rdkit.org/docs/source/rdkit.Chem.Scaffolds.MurckoScaffold.html)，保留杂原子与键型。无环结构统一记为 `[acyclic]`，同属该组不能证明两者具有相同环系。新骨架也不能排除近似物、实验批次或数据预处理导致的信息泄漏。

## 从总分定位到分子

**回归**　残差等于预测值减实验值。上方的 A/B 菜单切换模型，右侧可切换残差图和预测对照图。点击图上的点，或用滑块及方向键按来源顺序逐条查看，再点 **查看这条记录**。重叠的点也可用键盘区分。中位数和 P90 按绝对误差计算，在排序后第 `(n−1)p` 个位置线性插值，位置从 0 开始。

![ESOL 七个留出分子的有符号残差、误差分位数与单行定位](screenshots/holdout-residuals-zh.png)

**分类**　混淆矩阵的行表示实际类别，列表示预测类别。在 BBB 示例的 A 表，点击右上角的 `1`，可定位到实际为 `0`、预测为 `1` 的一条记录。精确率分母为预测该类的次数，召回率分母为实际该类的次数。分母为零时显示破折号。逐类 F1 为两倍命中数除以两种次数之和。超过 10 个类别时只列出有记录的组合。

![BBB 留出集的实际与预测类别组合及逐类精确率、召回率和 F1](screenshots/holdout-confusion-zh.png)

**分组**　展开 **分组误差与训练集重叠的影响**，比较全体可评估样本、未见母体和新骨架子集。未见母体包含共享骨架与新骨架两类。各组等权时，每组先求平均损失，再给每组相同权重。例如有 3 行的一组 MAE 为 1，只有 1 行的另一组 MAE 为 5，按行平均为 2，各组等权为 3。分组表按 A 的平均损失降序排列，每页 10 组，另可导出所有组。切片和等权结果只用于描述，不重新估计区间。

**筛选**　图表选择、文字搜索和行筛选可组合使用。可按 A 或 B 的损失、绝对损失差排序，或返回 A 表的原始顺序。筛选只影响下方分子表和筛选导出。停止验证后输入仍在，修改设置会使旧结果失效。

## 如何选择重采样单位

| 选择 | 何时使用 |
| --- | --- |
| `murcko`，界面默认 | 以非立体 Murcko 骨架为独立单位。同一骨架的分子一起抽取，全部无环分子合为一个单位 |
| `provided`，CSV 的 `group` 列 | 已知实验批次、系列或外层划分组。所有预测表都要提供非空组标识，A、B 中同一分子的组标识必须一致 |
| `row`，独立行 | 有依据认为每行独立时使用。重复测量或同系列化合物可能使逐行重采样的区间偏窄 |

设纳入后有 G 个单位，每轮有放回地抽取 G 个单位，保留每个入选单位的全部记录及重复次数。按行等权计分，因此大组中的分子对总分影响更大。A、B 共用每轮抽样，直接对每轮的 A − B 求区间。方法参见[整组重采样](https://pmc.ncbi.nlm.nih.gov/articles/PMC5965657/)和[配对与百分位区间](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)。工作台用 [Python 实现](../app/validation_stats.py)计算第 2.5 和 97.5 百分位，按 `(重采样次数 − 1) × 分位概率` 线性插值。

默认种子 42，重采样 1,000 次。少于 5 个单位、仅点估计或该项重采样未全部得到有限值时，不报告对应区间。5 个单位是程序设置的显示下限，少量单位、组大小悬殊或组间相关都会影响区间可靠性。区间只反映固定模型在这份留出数据上重采样的变异，不包含重新训练、重新调参或重新划分的波动。

| 任务 | 提供 95% 区间的指标 | 仅点估计 |
| --- | --- | --- |
| 回归 | MAE、RMSE、平均偏差（预测减真实） | R²、Spearman ρ（并列值取平均秩） |
| 分类 | 准确率 | 平衡准确率、宏平均 F1、MCC |

比较 **A − B** 时，MAE、RMSE 为负表示 A 误差较小，准确率为正表示 A 正确率较高。平均偏差要结合零点判断。分类的平衡准确率和宏平均 F1 按留出集实际出现的类别计算。真实值恒定时 R² 无定义，分母为零时 MCC 无定义。区间跨零表示这次比较的方向仍有不确定性，不能据此断定两模型等效。

若模型把所有分子判成同一类，面板会提示该模型的 MCC 无定义。对照 `audit.support` 的真实类别和 `audit.prediction_counts` 的各模型预测计数。如果两模型的逐行误分类标记完全相同，配对准确率差值会恒为零，不能据此推断它们在新分子上等效。

逐分子损失使用绝对误差或误分类标记（正确为 0，错误为 1），两者均为越小越好。损失比较按相对容差 `1e-12` 判定并列。少数大误差可能主导 RMSE，即使多数分子的损失都较小，也应检查异常行。

## 复算同一次实验

在仓库根目录打开 PowerShell 或 Bash，用安装了 RDKit 的 Python 执行下列命令，无需启动服务器、加载模型或联网。`--output` 必须指向新目录。

```bash
python scripts/holdout_audit.py --demo esol --output outputs/esol-check
python scripts/holdout_audit.py --demo esol --verify outputs/esol-check/report.json
```

示例输出 `7/7 complete rows in 6 units.`。将 `esol` 换成 `bbb` 并更换目录即可复算分类。也可提供自己的文件，`--reference` 和 `--training` 可选。

```bash
python scripts/holdout_audit.py --current a.csv --reference b.csv --training train.csv --task-type regression --target logS --seed 42 --resamples 1000 --output outputs/trial
python scripts/holdout_audit.py --current a.csv --reference b.csv --training train.csv --verify outputs/trial/report.json
```

输出包含 `report.json`、全部 `rows.csv`，分组时另有 `units.csv`。验证网页导出的 `holdout-validation.json` 时，向 `--verify` 传入它和同一组输入。验证会读取报告中的设置并复算，核对输入摘要、方法、包含 RDKit 版本的审计信息、训练重叠、指标、诊断和逐行结果。只改显示文件名不影响核对。返回码 0 表示成功，1 表示可复算但结果不同，2 表示参数、文件或计算错误。核对结果用于检查一致性，无法证明报告来源。

[示例脚本](../examples/README.md#配对验证与消融实验)说明如何再生成教学数据或运行带权重的 ZAO 消融。消融使用 `--ablation --audit-dir` 输出两份预测表、训练结构表与 `report.json`。程序把外层划分使用的通用骨架或 `--group-col` 编为组号。复算时选择 `provided` 并沿用 `--random-state`。按时间列分组只约束同组样本，不保证训练时间早于测试时间。

在仓库根目录运行下列代码，可从同一组文件核对输入摘要并复算指标，无需重新训练。

```python
import json
from pathlib import Path
from app.validation import validate_holdout

folder = Path("outputs/esol_audit")
saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))

def csv_text(name):
    return (folder / name).read_bytes().decode("utf-8")

result = validate_holdout(
    csv_text("A.csv"),
    reference_csv=csv_text("B.csv"),
    training_csv=csv_text("training.csv"),
    task_type=saved["task_type"],
    target=saved["target"],
    grouping=saved["method"]["unit"],
    seed=saved["statistics"]["seed"],
    resamples=saved["statistics"]["resamples"],
)
assert result["sha256"] == saved["sha256"]
metric = "mae" if saved["task_type"] == "regression" else "accuracy"
print(result["statistics"]["metrics"][metric])
```

摘要对提交的 UTF-8 文本计算。保留 BOM 和换行符有助于逐字节复核。比较不同版本时一并记录 Python、RDKit 和工作台版本。自动搜索可能不采用 ZAO 特征，解读消融前先检查 `benchmark.models.A.used_zao` 和 `selected_blocks`。

## English quick start

Start the [local server](../README.en.md) and open [Holdout validation & model comparison](http://127.0.0.1:8765/?lang=en#holdout-validation). Click **Try ESOL regression** or **Try BBB classification** for a small teaching example. Model A uses eight RDKit descriptors and model B uses Morgan fingerprints. Both are random forests.

Load one or two UTF-8 CSVs with `smiles,actual,prediction`. Use class labels for classification. For paired analysis, supply the same unique structures and observed targets in both tables. Names and row order can differ. An optional training CSV with `smiles` identifies exact, parent and scaffold overlaps. Overlapping rows remain in the scores. Inspect missing predictions and exclusions before interpreting the complete pairs.

Choose non-stereo Murcko scaffolds (default), matching `group` IDs in both files, or independent rows. Reuse the **CSV group column** for the [ablation CLI](../examples/rigorous_benchmark_ablation.py) output. Check whether A actually selected ZAO in `benchmark.models.A.used_zao`. The Python snippet above replays either task from its audit directory.

A and B share each bootstrap draw. Lower MAE and RMSE favor A when A − B is negative. Higher accuracy favors A when the difference is positive. The 95% percentile intervals apply to MAE, RMSE, mean signed bias and accuracy, conditional on the fitted models. Fewer than five units yield point estimates only. Small samples give unstable intervals. Export JSON and the full row CSV, then retain the original inputs separately.

Use the residual chart or confusion cells to locate individual records. The signed residual is prediction minus observation. Equal-unit loss averages the mean loss of each group. The main scores still weight rows equally. Selecting a chart item changes the row preview and filtered CSV. The full CSV, JSON and standalone HTML report keep all records, including exclusions.

From the repository root in Bash or PowerShell, run the following commands with Python and RDKit. Supply a fresh output directory. Use **Save input CSV** for snapshots and demos to retain their exact bytes. To verify a report downloaded from the UI, pass its JSON file with the original demo or CSV inputs. Replay checks the hashes, method, RDKit audit, overlap, scores, diagnostics and rows.

```bash
python scripts/holdout_audit.py --demo bbb --output outputs/bbb-check
python scripts/holdout_audit.py --demo bbb --verify outputs/bbb-check/report.json
```
