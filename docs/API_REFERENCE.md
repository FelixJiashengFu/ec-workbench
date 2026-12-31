# 后端 API 速查 · API Reference

工作台前端由 FastAPI 托管在 `http://127.0.0.1:8765/`。本文汇总应用路由、请求字段与异步任务的生命周期。FastAPI 的交互式文档在 `/docs`，其默认页面从 CDN 加载 Swagger UI。离线可直接读取 `/openapi.json`。

> 配套阅读：[DEVELOPMENT.md](DEVELOPMENT.md)（目录地图与新增端点流程）、[TROUBLESHOOTING.md](TROUBLESHOOTING.md)（报错排查）。

---

## 1. 端点总览

| 方法 | 路径 | 作用 | 返回 |
| --- | --- | --- | --- |
| `GET` | `/` | 返回 `app/static/index.html` 单页界面 | `text/html` |
| `GET` | `/favicon.ico` | 应用图标 | `image/x-icon` |
| `GET` | `/api/health` | 存活探针 | `{status: "ok", pid}` |
| `GET` | `/api/system` | 平台 / GPU / 内存 / 引擎 / 文件列表总览 | 见 §3 |
| `GET` | `/api/system/telemetry` | 轻量实时遥测（仅 GPU / 内存 / 模型加载状态，不做目录扫描） | `{gpu, ram, windows: {model_loaded}}` |
| `GET` | `/api/presets` | 内置示例分子、24 分子 ESOL 数据、骨架示例 | `{encode_presets, train_demo_esol, scaffold_preset}` |
| `POST` | `/api/inspect` | 校验 SMILES 并渲染 2D 结构 SVG | 最多 36 个分子的检查结果 |
| `POST` | `/api/studio/analyze` | 描述符、重复、SMARTS 与指纹 | `{rows}` |
| `POST` | `/api/studio/draw` | 单个分子的 2D 结构 SVG（支持可选 SMARTS 高亮） | `{svg, match, matched_atoms}` |
| `POST` | `/api/studio/match` | 批量 SMARTS 子结构匹配（不计算描述符、指纹或 SVG） | `{rows}` |
| `POST` | `/api/studio/largest-fragment` | 显式提取 RDKit 最大有机片段（移除游离反离子） | `{rows}` |
| `POST` | `/api/studio/inspect` | 天然同位素峰与指定 pH 下的候选质子化状态 | `{formula, ph_min, ph_max, peaks, variants}` |
| `POST` | `/api/studio/conformers` | ETKDGv3 本机构象 | `{method, energy_unit, seed, canonical, charge, radical_electrons, unspecified_stereo, conformers}` |
| `GET` | `/api/quantum/status` | 本机 PySCF 解释器与可选参数 | `{configured, methods, bases, max_atoms, max_electrons, timeout}` |
| `POST` | `/api/quantum/calculate` | 提交固定几何单点 | HTTP 202，`{job_id}` |
| `POST` | `/api/studio/import` | 解析 MOL、SDF、InChI 或 SELFIES | `{molecules, warnings}` |
| `POST` | `/api/studio/export` | 重新生成二维坐标、写出结构与描述符 | `chemical/x-mdl-sdfile` |
| `GET` | `/api/studio/neighbors` | 已编码库中的参照行与近邻 | `{library, valid_count, molecules}` |
| `POST` | `/api/studio/lookup` | 经用户操作向所选公开数据库请求结构 | `{molecules}` |
| `GET` | `/api/decimer/status` | 检查 Rust 客户端和目标地址，不访问网络 | `{available, endpoint, reason, max_bytes, build_command}` |
| `POST` | `/api/decimer/recognize` | 提交一个文件，取回结构裁片与 SMILES | `application/x-ndjson` 事件流，见 §5 |
| `POST` | `/api/parse-csv` | 解析 CSV、TSV、SMI、TXT | 列建议、文件格式、原始行与 `target_profiles` |
| `POST` | `/api/preflight` | 审计训练数据的化学域、骨架与目标分布 | 合格率、重复母核、标签冲突、推荐折数等 |
| `POST` | `/api/encode` | 启动 4D 编码任务 | `{job_id}` |
| `POST` | `/api/train` | 启动建模 / 调参任务 | `{job_id}` |
| `POST` | `/api/predict` | 启动新分子预测任务 | `{job_id}` |
| `POST` | `/api/holdout/validate` | 配对验证预测表并核查训练集重叠（同步） | 逐行记录、指标、重采样区间、诊断与方法 |
| `GET` | `/api/jobs/{job_id}` | 查询异步任务状态与结果 | 任务对象 |
| `POST` | `/api/jobs/{job_id}/cancel` | 请求取消排队中或运行中的任务 | `{ok, status}` |
| `POST` | `/api/scaffold` | 骨架划分与防泄漏检查（同步） | 骨架统计 + 划分 CSV |
| `GET` | `/api/download/{folder}/{filename}` | 下载 `outputs/` 或 `models/` 中的文件 | 文件流 |
| `POST` | `/api/open-folder` | 在系统文件管理器打开目录 | `{ok, path}` |
| `POST` | `/api/unload` | 卸载本机模型并清理显存 | `{ok, was_loaded, gpu}` |
| `POST` | `/api/shutdown` | 关闭后端服务进程 | `{ok: true}` |
| `GET` | `/api/libraries` | 列出 `outputs/` 中的表征库（`.npy` + 同名 `.csv`），含分子数、维度与是否可用 | `{libraries, usable_count, outputs_dir}` |
| `POST` | `/api/libraries/best-match` | 扫描 `outputs/` 中可用的缓存索引，返回覆盖率最高的表征库（同分按最新修改时间排序，受数量与时间预算保护） | `{best, library, matched, total, unmatched, invalid_hits, coverage, dim, scanned, truncated}` |
| `POST` | `/api/libraries/{stem}/match` | 统计输入 SMILES 在指定表征库有效行中的命中数 | `{library, matched, total, unmatched, invalid_hits, dim}` |
| `GET` | `/api/libraries/{stem}/molecules` | 分页 / 筛选获取某个库的分子名称（`?q=&offset=0&limit=200&include_smiles=false`），标记编码失败的行 | `{library, molecules, total, filtered_total, offset, limit, has_more}` |
| `POST` | `/api/search` | 余弦相似度检索（库内分子或新 SMILES 作查询） | `{job_id}` |
| `POST` | `/api/cluster` | k-means++ 聚类 + MaxMin 多样性挑选 | `{job_id}` |
| `GET` | `/api/queue` | 模型任务队列、正在处理的独立任务和提交容量 | `{running, queued, total, background, active_total, capacity}` |
| `GET` | `/api/history` | 运行历史与统计，支持 `limit`、`offset`、`kind`、`status`、关键词 `q` 与 `include_replay`（默认 `true`） | `{records, stats, total, offset, limit, has_more}` |
| `GET` | `/api/cluster/members` | 按簇浏览已保存的聚类 CSV，支持名称、SMILES 与行号筛选 | `{csv_name, cluster_id, q, offset, limit, total, cluster_total, has_more, items}` |
| `POST` | `/api/cluster/members/export` | 单次请求流式导出选中簇成员为防公式注入 CSV | `text/csv` 流式下载 |
| `GET` | `/api/history/{job_id}` | 单条历史记录 | 记录对象；不存在时 404 |
| `GET` | `/api/history/{job_id}/result` | 重新打开成功任务的结果，来源为快照或可还原的输出文件 | `{job_id, kind, result, source}` |
| `DELETE` | `/api/history/{job_id}` | 删除一条历史记录（不删除输出文件） | `{ok}` |
| `POST` | `/api/history/clear` | 清空历史记录（不删除输出文件） | `{ok, removed}` |
| `GET` | `/api/egmof/status` | 探测 `egmof-rs`、ONNX 模型目录与隔离 CIF 环境 | 环境对象 |
| `POST` | `/api/egmof/config` | 校验并保存 EGMOF 路径到 `egmof_config.json` | 环境对象；路径不存在 / 不可执行时 400 |
| `GET` | `/api/egmof/demo` | 12 条 H₂ 储氢示例 MOF | `{mofs}` |
| `POST` | `/api/egmof/parse-mof-csv` | 解析上传的 `egmof-rs` 输出 CSV / 纯文本 | `{row_count, mofs}` |
| `POST` | `/api/egmof/extract-linkers` | 拆解、封端、去重并校验有机配体（同步） | 提取结果 + 可选配体 CSV |
| `POST` | `/api/egmof/generate` | 启动 `egmof-rs` 条件生成任务 | `{job_id}` |
| `POST` | `/api/egmof/build-cif` | 在隔离 EGMOF Python 环境中组装 `.cif` | `{job_id}` |

`engine="windows"` 是本机引擎的兼容字段值。本机编码按 CUDA、Apple MPS、CPU 的次序选择可用设备，构象生成走 CPU。`engine="wsl2"` 需要 Windows 上配置好的 WSL2 Ubuntu 环境。其他平台传 `wsl2` 返回 400。

---

## 2. 请求模型（Pydantic）

各端点的 JSON 请求体见下表。Pydantic 在进入路由函数前校验类型与数值范围，失败时返回 422。上传端点接收 `multipart/form-data`。

### `InspectRequest` — `/api/inspect`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `smiles` | `list[str]` | 必填 | SMILES 列表 |
| `names` | `list[str] \| null` | `null` | 名称列表，缺省为 `Mol_1 ...` |

### `EncodeRequest` — `/api/encode`

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `engine` | `str` | `"windows"` | `windows` / `wsl2` |
| `smiles` | `list[str]` | 必填 | 至少一个 |
| `names` | `list[str] \| null` | `null` | 长度不符时自动重建 |
| `num_conformers` | `int` | `10` | `1–50` |
| `batch_size` | `int` | `16` | `1–128` |
| `chunk_size` | `int` | `200` | `10–5000` |
| `n_jobs` | `int` | `4` | `1–16` |
| `save_prefix` | `str` | `"zao_embeddings"` | 经 `safe_filename()` 净化 |

### `TrainRequest` — `/api/train`

训练使用 `engine`、`smiles`、`num_conformers`、`batch_size`、`chunk_size` 和 `n_jobs`，类型和默认值与编码一致。训练专用字段如下。

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `y` | `list[Any]` | 必填 | 回归值或分类标签 |
| `task_type` | `str` | `"regression"` | `regression` / `classification` |
| `model_name` | `str` | `"zao_model"` | 保存到 `models/` |
| `on_conflict` | `str` | `"version"` | 重名冲突策略：`version`（自动顺延 `_v2`/`_v3`）、`fail`（返回 HTTP 409 与建议名称）、`overwrite`（显式覆盖原模型） |
| `n_trials` | `int` | `10` | `5–200`，Optuna 试验次数 |
| `seed` | `int \| null` | `null` | 严格整数 0–2,147,483,647，传给本机或 WSL2 估计器的 `random_state`。页面初始为 42，清空等同 `null` |
| `cv` | `int` | `5` | `2–10`，内折数 |
| `scoring` | `str \| null` | `null` | 自定义评分指标，`auto` 使用引擎默认值 |
| `search_blocks` | `bool` | `true` | 搜索特征块组合 |
| `use_zao` | `bool` | `true` | 是否拼接 ZAO 表征 |
| `use_mordred` | `bool` | `false` | 是否加入 Mordred 描述符 |
| `library` | 字符串或 `null` | `null` | 指定已保存的表征库名（去掉 `.npy`）。启用 `use_zao` 时可复用匹配行 |

`engine` 取 `windows`（本机，包括 macOS 与 Linux）或 `wsl2`。空白、缺失、复合对象及非有限的回归目标在入队前返回 HTTP 400，提示从 1 开始的行号。选择经典特征时将 `use_zao`、`use_mordred` 和 `search_blocks` 设为 `false`，并清空 `library`。

训练成功后，任务结果和 `models/*.meta.json` 中的 `training_record` 使用 `ec-workbench.training.v1` 格式。它包含引擎、运行库版本、样本数、骨架组数、是否请求了向量库和训练参数。`input_sha256` 对按原顺序组成的 `{"task_type": ..., "smiles": [...], "y": [...]}` 计算，`groups_sha256` 对相同顺序的分组列表计算。两者使用 `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)` 后的 UTF-8 字节。记录里的摘要不包含向量库内容或模型文件。复现仍需保存原始输入、划分、环境及实际使用的向量库。旧任务可没有该字段。

### `PredictRequest` — `/api/predict`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `model_name` | `str` | 必填 | `models/` 中已保存的模型 |
| `smiles` | `list[str]` | 必填 | 待预测分子 |
| `names` | `list[str] \| null` | `null` | 可选名称 |
| `library` | 字符串或 `null` | `null` | 指定要复用的表征库名（去掉 `.npy`） |
| `targets` | 数组或 `null` | `null` | 与 `smiles` 等长的留出标签，允许字符串、数字与缺失值 |
| `target_col` | 字符串或 `null` | `null` | 真实值列名，最长 128 字符。传入标签时默认使用 `target` |

传入 `targets` 后，预测 CSV 会增加 `actual` 和 `residual`。回归任务的残差为预测值减真实值。分类任务中，预测正确记 0，错误记 1。缺少可比较的值时残差留空。

带标签的回归预测会在返回行与 CSV 中保留可复算的浮点精度。真实值恒定时，留出集 R² 为 `null`。

### `HoldoutValidationRequest` — `/api/holdout/validate`

以 `application/json` 发送 CSV 文本。服务在本机同步计算，无需模型文件或 ZAO 权重。每份 CSV 限 4 MiB、5,000 条数据、256 列，采用 UTF-8 和逗号分隔。列名忽略大小写和首尾空格，不能重复或留空。每条 SMILES 最多 2,048 个字符。

| 字段 | 默认 | 约束 |
| --- | --- | --- |
| `current_csv` | 必填 | A 表含 `smiles,actual,prediction`，`name` 可选。`predicted` 是 `prediction` 的兼容别名 |
| `reference_csv` | `null` | B 表格式相同，分子集合与真实标签须一致，每个分子仅一行 |
| `training_csv` | `null` | 用于重叠核查的训练结构表，至少含 `smiles` 列 |
| `task_type` | 必填 | `regression` 或 `classification`，分类预测填写类别标签 |
| `target` | 空字符串 | 终点和单位的说明，最多 128 字符。程序不会转换单位 |
| `grouping` | `murcko` | `murcko` 按非立体 Murcko 骨架，`row` 按行，`provided` 按预测表非空 `group` 列，同一分子的组标识须一致 |
| `seed` | `42` | 整数 0–2,147,483,647 |
| `resamples` | `1000` | 仅点估计填 0，或填整数 100–5,000。纳入的单位数乘以重采样次数最多 5,000,000 |

```json
{
  "task_type": "regression",
  "target": "logS",
  "current_csv": "smiles,actual,prediction,group\nCCO,-1,-1.2,g1\nC1CC1,-2,-1.7,g2\n",
  "reference_csv": "smiles,actual,prediction,group\nC1CC1,-2,-1.4,g2\nOCC,-1,-0.6,g1\n",
  "training_csv": "smiles\nc1ccccc1\n",
  "grouping": "provided",
  "resamples": 0
}
```

上例中两份表的行序不同，`CCO` 与 `OCC` 会配对。应得到 `statistics.metrics.mae` 的 A 值约 0.25、B 值约 0.50、差值约 −0.25。响应的 `schema` 为 `ec-workbench.holdout.v1`。`audit` 记录纳入和排除计数，`training` 记录重叠与分层损失，`rows` 保留 A 表的所有行及其对应的 B 表行号。`method`、`sha256` 和版本号用于复核。区间缺失或指标无定义时相应字段为 `null`。

`rows` 增加标准化后的 `observed`、`estimated_a`、`estimated_b` 以及回归的 `residual_a`、`residual_b`（预测值减实验值）。排除行的这些字段为 `null`，原始 `actual`、`prediction` 和 `reference` 保留，未提供 B 时 B 的相应字段也为 `null`。

| `diagnostics` 字段 | 含义 |
| --- | --- |
| `models.A` 与可选的 `models.B` | 回归提供绝对误差中位数、P90、最大值和高估、相等、低估的个数。分类提供非空混淆单元 `cells` 与逐类 `classes`，缺少分母的精确率或召回率为 `null` |
| `subsets` | `complete` 及提供训练表时的 `unseen_parent` 和 `new_scaffold`。每个条目含 `n`、`loss_a`、`loss_b`、`delta`。损失为 MAE 或误分类率，差值为 A − B |
| `units` | 每组的键、纳入行数和损失，按行重采样时为空数组 |
| `equal_unit_loss` | 各组平均损失的算术平均，`n` 为组数。无分组时与全体纳入行一致。不会影响主统计量和置信区间 |

字段校验失败返回 HTTP 422。格式错误、无法配对、没有可评估记录或重采样超出预算返回 HTTP 400。服务监测客户端断开，结构处理与重采样在检查点停止。详见[配对规则、区间与复算](HOLDOUT_VALIDATION.md)。

### `ScaffoldRequest` — `/api/scaffold`

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `smiles` | `list[str]` | 必填 | 至少一个 |
| `names` | `list[str] \| null` | `null` | 可选名称 |
| `scaffold_type` | `str` | `"generic"` | `generic` / `murcko` |
| `targets` | 数组或 `null` | `null` | 与 `smiles` 逐行对应，允许数值、字符串和空值 |
| `target_col` | `str \| null` | `null` | 目标列名，最多 128 字符。有目标值时默认使用 `target`。导出时与固定列重名会追加 `_target` |
| `split_mode` | `str` | `"kfold"` | `kfold` / `shuffle`，旧客户端值 `train_test` 等同 `shuffle` |
| `n_splits` | `int` | `5` | `2–20` |
| `test_size` | `float` | `0.2` | `0.05–0.95`（开区间） |

### EGMOF 请求模型

`EgmofConfigRequest` 使用四个字符串字段 `egmof_rs_bin`、`models_dir`、`egmof_repo_dir`、`egmof_python_bin`，默认空串表示自动探测。可执行程序名须符合白名单，文件须存在或能由 `PATH` 查到，POSIX 上还须有执行权限。显式填写的目录须包含对应的 ONNX 文件与 `metadata.json`，或 EGMOF 的 `src/egmof/builder/build_MOFs.py`。此端点会整份更新配置，提交时保留仍在用的字段。[EGMOF 集成指南](guides/EGMOF_INTEGRATION.md)

`EgmofGenerateRequest` — `/api/egmof/generate`：

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `target` | `float` | `25.0` | 目标性质值 |
| `num_samples` | `int` | `64` | `1–2048` |
| `sampler` | `str` | `"ddim"` | `ddim` / `ddpm` |
| `steps` | `int` | `50` | `1–1000` |
| `topk` | `int` | `5` | `1–20`，beam 宽度 |
| `temperature` | `float` | `1.0` | `(0, 5]` |
| `max_len` | `int` | `64` | `8–256` |
| `wmse_target` | `float` | `0.5` | `(0, 50]` |
| `device` | `str` | `"auto"` | `auto` / `cpu` / `dml`（非 Windows 上 `dml` 回退 CPU） |
| `seed` | `int` | `42` | |
| `capping_mode` | `str` | `"auto"` | `auto` / `h` / `cooh` / `ch3` |
| `deduplicate` | `bool` | `true` | 按封端后 SMILES 去重 |
| `timeout_sec` | `int` | `1800` | `30–86400`，超时后强制终止整个子进程树 |

`EgmofExtractRequest` — `/api/egmof/extract-linkers`：`mofs`（字符串或 `{filename, wmse, pred_value}`，最多 5000 条）、`capping_mode`、`deduplicate`、`save_csv`。返回的每个配体字段见 [EGMOF 集成指南](guides/EGMOF_INTEGRATION.md)。

`EgmofBuildCifRequest` — `/api/egmof/build-cif`：`mof_names`（最多 500 条，每条不超过 4096 个字符）、`opt_engine`（`mmff` / `uff` / `xtb`）、`timeout_sec`（同上）。

输出文件名形如 `egmof_mofs_<时间戳>_<job_id>.csv`，同一秒内的多个请求不会互相覆盖。

### `SearchRequest` — `/api/search`

| 字段 | 类型 | 默认 | 约束 / 说明 |
| --- | --- | --- | --- |
| `library` | `str` | 必填 | 表征库名（`.npy` 的文件名去掉扩展名）；含 `/`、`\`、`..` 时 400 |
| `query_smiles` | `str \| None` | `None` | 新分子查询：先用本机引擎编码（进入任务队列） |
| `query_index` | `int \| None` | `None` | 库内查询使用 CSV 行号（从 0 开始）。单条查询传 `query_index` 或 `query_smiles` |
| `query_smiles_list` | 字符串数组或 `null` | `null` | 批量查询，优先于单条参数。默认最多 50 条，可通过 `ZAO_MAX_BATCH_SEARCH_QUERIES` 调整 |
| `query_names` | 字符串数组或 `null` | `null` | 与批量查询逐行对应的名称。省略或长度不符时自动编号 |
| `top_k` | `int` | `20` | `1–200` |
| `min_score` | `float` | `-1.0` | `-1–1`，低于此余弦相似度的命中被截断 |
| `exclude_self` | `bool` | `True` | 库内查询时排除查询分子自身 |
| `render_svg` | `bool` | `True` | 是否为每条命中渲染 2D 结构 |
| `num_conformers` / `batch_size` / `n_jobs` | `int` | `10` / `16` / `4` | 仅在编码新查询分子时使用 |
| `save_csv` | `bool` | `True` | 写出 `outputs/search_<库>_<时间>.csv` |

单条检索返回 `{library, library_size, query_label, query_svg, query_is_new, returned, top_score, hits: [{rank, index, name, smiles, score, svg}], output_csv_name}`。

批量检索结果中 `batch` 为 `true`，`query_count` 是查询数，`queries` 包含各查询的命中结果，`returned` 为总命中数。为避免大批量检索响应与历史侧车膨胀，命中的 2D SVG 按库行号去重并放入顶层 `svg_by_index` 映射（单条命中对象不再重复内联 `svg`），按排名优先顺序最多渲染 `svg_cap` 个唯一结构（默认 36，可通过 `ZAO_MAX_BATCH_SEARCH_SVG_RENDER` 调整），实际渲染数量通过 `svg_rendered_count` 返回。

### `GET /api/cluster/members`

必填 `csv_name`（输出目录下的 `cluster_*.csv` 文件名）和 `cluster_id`（从 0 开始）。可传 `q`、`offset`（默认 0）、`limit`（默认 24，受 `ZAO_MAX_SMILES_PER_REQUEST` 限制）和 `render_svg`（默认 false，单页最多绘制 36 个结构）。`total` 为筛选后的成员数，`cluster_total` 为该簇总数。返回的 `index` 是原库的零基行号，搜索时用 `#1` 表示第一行。后端按文件指纹缓存每簇行字节偏移索引，热缓存翻页仅读取请求窗口内的行。

### `POST /api/cluster/members/export`

请求体为 `ClusterMembersExportRequest`：`csv_name`、`cluster_id`、可选筛选词 `q`、`select_all`（默认 `true`）、`selected_keys`（`select_all=false` 时生效，格式 `"{index}:{smiles}"`）和 `excluded_keys`（`select_all=true` 时生效）。执行与 `GET /api/cluster/members` 相同的路径校验后，基于缓存的簇偏移索引单次流式返回 RFC 4180 CSV（`\r\n` 换行、带公式注入防护、`Content-Disposition: attachment; filename="<stem>_c<cluster_id+1>_members.csv"`）。

### `ClusterRequest` — `/api/cluster`

| 字段 | 类型 | 默认 | 约束 / 说明 |
| --- | --- | --- | --- |
| `library` | `str` | 必填 | 同上 |
| `k` | `int` | `6` | `2–50`，可用分子至少为 `k` |
| `seed` | `int` | `0` | `0–10000`，k-means++ 播种与抽样 |
| `n_init` | `int` | `4` | `1–20`，重启次数，取惯性最小者 |
| `pick_count` | `int` | `12` | `1–500`，MaxMin 挑选数 |
| `max_molecules` | `int` | `4000` | `10–50000`，超过则按种子随机抽样 |
| `render_svg` / `save_csv` | `bool` | `True` | 同上；挑选集只为前 24 个渲染结构 |

结果：`{n_molecules, library_size, k, inertia, silhouette, clusters: [{id, size, share, mean_similarity, representative}], picked: [{…, cluster}], n_picked, pick_spread: {min_distance, mean_distance}, pca: {points: [{x, y, c, name, smiles, index, rep, pick}], explained_ratio}, output_csv_name}`。`silhouette` 在分子数 > 1,500 或簇数不足时为 `null`。

### `OpenFolderRequest` — `/api/open-folder`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `folder` | `str` | `"outputs"` | `outputs` / `models`，其他值回退到仓库根目录 |

---

## 3. `/api/system` 返回结构

```jsonc
{
  "platform": "Windows",              // Windows / Darwin / Linux
  "workbench_version": "0.10.0",       // Workbench 版本，区别于 windows.zao 所报告的 Python 包版本
  "gpu": { /* nvidia-smi 遥测，macOS 另外提供 apple_mps 可用状态 */ },
  "ram": { /* 平台相关的可用内存信息 */ },
  "hardware_profile": { /* tier、engine、batch_size、chunk_size、n_jobs 等推荐值 */ },
  "windows": {
    "torch": "2.x", "cuda": "12.8", "cuda_available": true,
    "zao": "0.1.x", "model_loaded": false, "weights_cached": true
  },
  "wsl2": { "available": false, "error": "WSL2 仅支持 Windows 系统" },
  "egmof": { /* EGMOF 路径与可用状态，不调用二进制探测版本 */ },
  "outputs": [ /* outputs/ 最近 25 个文件 */ ],
  "models":  [ /* models/ 中已保存的模型 */ ]
}
```

查询参数 `?refresh_wsl=true` 可强制重新探测 WSL2（默认使用缓存，避免每次轮询都启动 `wsl.exe`）。

---

### 训练数据预检

`POST /api/preflight` 接收 `smiles` 数组以及可选的 `names`、`y` 和 `max_rows`。默认最多抽样 500 行，`max_rows` 可设为 20–2000。时间预算也可能导致提前返回。用 `evaluated_rows` 检查实际覆盖行数。其他结果包括 `sampled`、`pass_rate`、`target_conflicts`、`generic_scaffolds` 和 `recommended_cv`。提供 `y` 时还返回 `target_profile`。

## 4. 异步任务模型

`/api/encode`、`/api/train`、`/api/predict`、`/api/search`、`/api/cluster`、`/api/egmof/generate` 和 `/api/egmof/build-cif` 立即返回 `{"job_id": "..."}`，实际计算在后台线程执行。前端轮询 `/api/jobs/{job_id}`：

```jsonc
{
  "job_id": "a1b2c3d4e5",
  "kind": "encode",              // encode / train / predict / search / cluster / egmof_generate / egmof_cif
  "status": "queued",            // queued / running / cancelling / done / error / cancelled
  "queue_position": 1,           // 1 表示排在第一位，0 表示不在等待队列
  "cancellable": true,
  "progress": {"phase": "queued", "current": 0, "total": 0, "percent": 0.0},
  "logs": ["[12:00:01] ..."],    // 当前任务日志快照
  "result": null,                // done 时为结果对象
  "error": null                  // error 或 cancelled 时可包含原因
}
```

用 Bash 调用健康检查、读取预设，并提交一次无需权重的结构预览。PowerShell 可用 `Invoke-RestMethod`，或调用 `curl.exe` 并采用适合该终端的引号。

```bash
curl -fsS http://127.0.0.1:8765/api/health
curl -fsS http://127.0.0.1:8765/api/presets
curl -fsS -X POST http://127.0.0.1:8765/api/inspect \
  -H "Content-Type: application/json" \
  -d '{"smiles":["O=C(O)c1ccc(C(=O)O)cc1"],"names":["Terephthalic acid"]}'
```

异步任务提交后，以返回的 ID 替换 `/api/jobs/{job_id}` 中的占位符。可每 1 秒查询一次，在 `status` 为 `done`、`error` 或 `cancelled` 时停止。`logs` 是快照，渲染时按上次已显示的长度追加，或直接替换当前显示内容。服务重启或完成任务的内存记录被清理后，轮询会返回 404，可查询磁盘历史。

取消时调用 `POST /api/jobs/{job_id}/cancel`。排队任务立即移出队列并进入 `cancelled`。运行中任务先进入 `cancelling`，在下一处安全检查点停止，EGMOF 和 WSL2 子进程任务会终止子进程树。对同一任务重复取消或取消已结束任务会返回当前状态。队列条目同时返回 `job_status`、`queue_position`、`cancellable` 和 `progress`。`total` 只统计模型任务队列内的 `running` 与 `queued`，`active_total` 还包括 `background` 中的库内检索与聚类等任务。

`GET /api/history` 默认（`include_replay=true`）返回的记录可包含 `replay`；传入 `include_replay=false` 时会省略 `replay` 并附带布尔字段 `has_replay`（供前端列表按需调用 `GET /api/history/{job_id}` 加载完整复现数据）。旧记录可能没有 `replay`。超过 500 行时，记录会省略大数组，有可用 CSV 时可从 `source_csv` 恢复。历史保留最近 300 条，`limit` 默认 50 且限制在 1–300。

超过历史内联行数限制的预测任务也可用 `GET /api/history/{job_id}?restore_inputs=true` 从预测 CSV 恢复名称、SMILES 和可选的真实值列。文件缺失返回 404，表头或行数不匹配返回 400。

带目标列的大批量骨架划分可通过 `GET /api/history/{job_id}?restore_inputs=true` 从导出的 CSV 恢复名称、SMILES 和逐行目标值。

### 本机访问限制

所有路由都经过 `app/local_guard.py`：

- 默认接受环回主机名或地址 `127.0.0.1`、`localhost`、`::1`，以及测试用的 `testserver`。
- `POST`、`PUT`、`PATCH`、`DELETE` 携带的 `Origin` 须与请求的主机名和有效端口一致。中间件也会拒绝 `Sec-Fetch-Site: cross-site` 的写请求。

被拒绝的请求返回 403 与 JSON `detail`。本地脚本通常只需使用默认地址。`ZAO_ALLOWED_HOSTS` 可在启动前配置额外主机名，其作用仅限于主机校验。添加非环回主机名时，`/api/egmof/config` 禁止 HTTP 路径配置更新，除非部署者显式设置 `ZAO_ALLOW_REMOTE_EGMOF_CONFIG`。

> WSL2 引擎的任务由 `app/wsl_worker.py` 在 WSL2 Ubuntu 的虚拟环境中执行，请求与结果通过 `jobs/` 下的 JSON 文件交换；切换引擎前会先调用 `unload_windows_model()` 释放本机显存。

---

## 5. 上传与下载细节

- `/api/parse-csv` 与 `/api/egmof/parse-mof-csv` 接收 `multipart/form-data` 的 `file` 字段，默认文件内容上限为 50 MiB。以下规则适用于分子表 `/api/parse-csv`，留出验证仍使用上文的严格 UTF-8 逗号表。
- 支持 UTF-8（可带 BOM）与带 BOM 的 UTF-16，`.csv` 按表头识别逗号、分号或制表符，`.tsv` 固定使用制表符。表头去除两侧空白后须唯一且非空。列数须与表头一致，空值请保留单元格。错误编码、空表和行宽错误返回 HTTP 400。
- `.smi` 逐行解析，忽略空行和 `#` 注释。第一个空白分隔项为 SMILES，余下文本是可选名称。`.txt` 包含已识别结构列表头时按表格处理，其余按分子列表处理。
- `columns`、`rows`、`row_count` 描述源表，`smiles_col` 优先识别 `smiles`、`canonical_smiles`、`isomeric_smiles`、`smi`、`mol`，否则退回首列。`name_col` 与 `suggested_target` 可为 `null`。目标建议跳过常见名称、标识、分组、批次、结构和抽样内全空的列。表格的 `target_candidates` 仍保留结构列以外的列，供手动改选。
- `source` 包含 `format`（`csv`、`semicolon`、`tsv`、`smi`）、`encoding`、`smiles_header` 和 `profile_rows`。`target_profiles` 最多使用前 5,000 条记录。表格上限为 250,000 行、1,024 列、2,000,000 个单元格，按行展开的列名 UTF-8 累计上限为 64 MiB。超出时拒绝而不截断，下游请求另受分子数量上限约束。
- `/api/download/{folder}/{filename}` 仅允许 `outputs`、`models` 两个目录，并校验解析后的路径仍在目录内，防止路径穿越。

### 分子工作室

`/api/studio/analyze` 接受 JSON。除 `molecules` 外均可省略。以下请求以第一项为参照，同时提取指纹置位索引和首个子结构匹配。

```json
{
  "molecules": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {"name": "Ethanol", "smiles": "CCO"}],
  "query": "CC(=O)Oc1ccccc1C(=O)O",
  "smarts": "c1ccccc1",
  "draw": true,
  "fingerprints": true
}
```

- 每批 1–200 行，名称最长 256 字符，SMILES 上限 2048 字符，每个结构最多 128 个解析原子。无效分子保留 `index`、`valid=false` 和 `error`。有效项返回描述符、结构标识、`alerts`、`duplicate_of`、`similarity`、`match`、`matched_atoms` 和可选图形。未提供查询时，对应结果为 `null`。SMARTS 上限 256 字符和 64 个原子。指纹参数和筛选依据见[操作指南](MOLECULAR_STUDIO.md)。
- `/draw` 接受 `{"smiles":"CCO","smarts":null}`，为单个有效分子返回 320×190 的 RDKit SVG、匹配标志和命中原子索引。
- `/match` 接受 `{"molecules":[...],"smarts":"c1ccccc1"}`，仅执行 SMARTS 子结构匹配并返回 `{rows:[{index,match,matched_atoms}]}`，不计算描述符、指纹或 SVG。
- `/conformers` 使用 `{"smiles":"CCCO","count":4}`。一次 1–8 个候选，输入为连通结构，加氢后最多 120 个原子。返回包含 `molblock`、`energy`、`relative_energy`、`converged` 的列表，按能量升序排列。去重后可能少于请求数。
- `/import` 接收 multipart 的 `file` 字段，扩展名为 `.mol`、`.sd`、`.sdf`、`.inchi` 或 `.selfies`，UTF-8、最大 5 MiB。只取结构和名称。CSV、TSV 与 SMI 沿用 `/api/parse-csv`。`/export` 接受与分析相同的 `molecules`。这四项化学操作使用本机独立工作进程，每个服务进程最多并发两个，25 秒超时，忙时 429，超时 408。
- `/neighbors?library=demo&index=0&limit=30` 的 `index` 是原始库行号，从 0 开始。首行为参照，其后按余弦值降序排列，`limit` 为 1–199。无效参照返回 400。不会提交模型任务。
- `/lookup` 需遵循主机控制策略，并提供单个 `X-ZAO-Lookup` 请求头，值与 `{"source":"pubchem","query":"aspirin"}` 中的 `source` 一致。来源为 `pubchem` 或 `chembl`，关键词最长 100 字符。只发送单个关键词或 ID，禁止客户端传 URL 或脚本路径。并发或频繁请求返回 429，客户端不可用返回 503。详见[使用条款和来源](../integrations/science-skills/NOTICE.md)。

### 同位素与质子化

在工作室选中一个分子，点击 **同位素与 pH**。以下请求使用阿司匹林，两个 pH 字段均可省略。

```http
POST /api/studio/inspect
Content-Type: application/json

{"smiles":"CC(=O)Oc1ccccc1C(=O)O","ph_min":6.4,"ph_max":8.4}
```

- 结构须为一个连通、净电荷为零、未标记同位素的分子。pH 范围满足 `0 ≤ ph_min ≤ ph_max ≤ 14`。无效输入返回 HTTP 422。请求在本地 Studio 工作进程中执行。
- `formula` 为输入的分子式。`peaks` 来自 [Molmass](https://github.com/cgohlke/molmass)，按质量数 `nominal` 合并同位素组成，`mass` 是该组的质量中心（Da），`intensity` 以最强峰为 100。取相对强度至少 0.01% 的最强 12 个峰，按质量排序。这里计算的是天然丰度下的中性分子分布，不包含电离、加合离子或碎裂。
- `variants` 来自 [Dimorphite-DL](https://github.com/durrantlab/dimorphite_dl)，每个候选包含规范 `smiles`、`formula` 和形式净电荷 `charge`，上限为 16 个。候选不提供比例、优势状态或实测 pKa。改变 pH 会影响候选，峰表始终对应原始输入。
- 响应包含实际 `ph_min` 和 `ph_max`。界面可复制单个候选并导出带输入 SMILES 的 JSON。此操作不会替换工作室里的结构。

### WaveLens 单点计算

两个量化端点沿用本机 Host、Origin 与客户端地址检查，参见上文的本机访问限制。状态接口只检查解释器配置，不启动求解器。Web Worker 的文件导入和浏览器 RHF 不访问这些端点。

```json
{
  "name": "Water",
  "smiles": "O",
  "atoms": [["O", 0, 0, 0], ["H", -0.75695, 0.58588, 0], ["H", 0.75695, 0.58588, 0]],
  "charge": 0, "multiplicity": 1, "method": "HF", "basis": "sto-3g", "esp": true
}
```

- `atoms` 中每行为元素符号和三维 Å 坐标。1–48 个 H–Ar 原子，坐标绝对值不超过 500 Å，核间距至少 0.25 Å。电子数 1–160，基函数数目最多 400，必须保留虚轨道。基组维数在独立进程中检查。
- `charge` 取 −5 到 5，`multiplicity` 取 1 到 7，均为整数。默认 0 和 1。需符合电子数奇偶性。`method` 取 `HF`（默认）、`PBE0` 或 `B3LYP`。`basis` 取 `sto-3g`、`6-31g*`（默认）或 `def2-svp`。`esp` 默认 false，启用时另存 40³ 个小端 float32 静电势样本（Base64），内部格点以 bohr 表示。
- `name`、`smiles` 和 `geometry` 是可选标识，不参与能量计算。调用方负责核对身份。禁止把可执行文件、路径、命令或自定义基组作为求解参数。
- 当前环境不允许操作时返回 403，非法结构或参数返回 422，队列满返回 429，未配置引擎返回 503。通过 `GET /api/jobs/{job_id}` 跟踪，使用 `POST /api/jobs/{job_id}/cancel` 中止。任务类型为 `quantum`。求解阶段超时 300 秒。失败或取消不会生成可用波函数。
- 成功的 `result` 使用 `zao.wavelens/1`，含 Molden 文本、能量（Eh）、偶极矩向量（D）、电荷对（Mulliken、Löwdin，单位 e）、Mayer 键级（原子下标从 0 开始）、自旋、收敛信息和可选静电势。`GET /api/history/{job_id}/result` 可重读。原始波函数只进本机结果快照，不写入简短的历史摘要。[使用指南](WAVELENS.md)

### DECIMER 结构识别

- 在项目根目录运行 `cargo build --release --locked --manifest-path native/decimer/Cargo.toml`。默认使用 `native/decimer/target/release/zao-decimer`（Windows 加 `.exe`）。可将 `ZAO_DECIMER_BIN` 设为可信可执行文件的绝对路径。安装检查失败时 `available=false`，`reason` 为 `missing`、`configuration` 或 `unavailable`。
- `ZAO_DECIMER_URL` 默认值为 `https://decimer.ai`。只接受 HTTPS 源地址或本机环回 HTTP 源地址，如 `http://127.0.0.1:8090`。勿添加用户名、密码、路径、查询参数或片段。客户端禁止重定向。两个端点均沿用主机控制权限检查。
- 客户端获取状态并向用户展示 `endpoint`。用户同意后，向 `/api/decimer/recognize` 发送 `Content-Type: application/octet-stream`、准确的 `Content-Length`、值为该地址的 `X-ZAO-DECIMER-Consent` 请求头和原始文件字节。文件名由 Rust 根据内容生成。每个工作台进程一次处理一个请求，忙时返回 429，缺少同意或地址改变时返回 403。缺少长度、超限和内容类型不符分别返回 411、413、415。
- 对成功响应按 UTF-8 逐行解析 JSON。中间事件为 `{"type":"progress","stage":"segment","count":0}`。最后一行是 `type=done` 或 `type=error`（含 `message`）。流中断且缺少终态时按失败处理。此次导入不会创建 ZAO 队列任务。关闭连接可取消，Rust 在获得远端任务 ID 后会尽力请求删除，删除未确认时在结果中提示。
- 完成事件包含 `pages`、`pages_processed`、`truncated`、`structures_dropped`、`warnings`、`results`。每个候选项含从 0 开始的 `index`、从 1 开始的 `page`、`smiles`、`confidence`、`valid`、`incomplete`、`is_structure` 和 `crop`。裁片为 PNG 数据 URI，缺失或超限时为 `null`。单张最多 3 MiB、1200 万像素，合计最多 12 MiB、2400 万像素，按 Base64 编码前计算。工作台调用本机 `/api/inspect` 复核候选和编辑结果。[操作指南](guides/WORKFLOW_GUIDE.md#从结构图提取-smiles)

### 可配置上限

下列环境变量在启动前设置，接受正整数。

| 环境变量 | 默认 | 作用 |
| --- | ---: | --- |
| `ZAO_MAX_UPLOAD_BYTES` | CSV 为 `52428800`，DECIMER 为 `104857600` | 显式配置后同时限制两者，DECIMER 硬上限为 100 MiB |
| `ZAO_MAX_SMILES_PER_REQUEST` | `5000` | 多数 JSON 分子请求的数组长度上限 |
| `ZAO_MAX_QUEUE_SIZE` | `32` | 重任务等待队列容量 |
| `ZAO_MAX_RETAINED_JOBS` | `50` | 已完成任务的内存记录上限 |

---

## 6. 错误码

| 状态码 | 典型场景 |
| --- | --- |
| `400` | SMILES 为空、`engine` 非法、非 Windows 传 `wsl2`、骨架组不足、CSV 表头重复或数据列超出表头、非法下载目录 |
| `403` | 主机校验或跨站写校验失败，远程模式下尝试更新 EGMOF 路径 |
| `404` | `job_id` 不存在、下载文件不存在、待打开的目录不存在 |
| `409` | 请求取消当前不可取消的任务 |
| `413` | 上传文件大于限制 |
| `422` | 请求体字段类型错误或越界（Pydantic 自动校验） |
| `429` | 重任务队列已满或后台任务提交达到上限 |
| `500` | 同步 HTTP 处理出现未捕获的异常 |
| `503` | 系统文件管理器不可用或启动失败 |

已接受的后台任务可通过 HTTP 200 返回 `status: "error"` 和 `error`。调用方应同时检查 HTTP 状态和任务状态。

---

## 7. 安全边界

- 默认绑定环回地址 **`127.0.0.1`**。本机访问限制校验请求头，服务缺少用户认证，应按单用户本地应用部署。
- `/api/shutdown` 会停止服务，`/api/open-folder` 会调用文件管理器。默认情况下，这两个接口仅在服务限定本机访问且连接来自环回地址时可用。远程部署须同时配置允许的主机名和 `ZAO_ALLOW_REMOTE_HOST_CONTROL=1` 才能启用这两个接口。
- `/api/unload` 会清除本机编码模型缓存。
- 运行结果保存在工作区的 `outputs/`、`models/`、`jobs/` 等目录，本机配置和运行目录均已在 `.gitignore` 中排除。
