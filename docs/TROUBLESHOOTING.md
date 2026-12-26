# 故障排查手册 · Troubleshooting

先在启动工作台所用的 Python 环境中运行体检。使用自定义端口时，给体检命令加 `--port`。

```bash
python scripts/doctor.py             # 人类可读
python scripts/doctor.py --json      # 便于附到 Issue / CI
python scripts/doctor.py --strict    # 运行环境不完整时返回非零退出码
python scripts/doctor.py --check-training --strict  # 离线加载本机训练依赖并提取测试骨架
```

普通体检只检查模块是否存在。`--check-training` 会在同一个 Python 解释器的子进程里加载 ZAO、LightGBM、Optuna 和 RDKit，检查一个简单的 Murcko 骨架，最多等待 45 秒。它不下载模型，也不运行训练。`--json` 结果中可查看 `training_runtime.ok` 和 `detail`。与 `--strict` 合用时，子进程失败会令体检返回 1。它只检查本机，WSL2 环境需要单独验证。

服务运行时，可以查询健康状态和环境状态。

```bash
curl -s http://127.0.0.1:8765/api/health
curl -s "http://127.0.0.1:8765/api/system?refresh_wsl=true"
```

---

## 1. 安装与环境

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'zao'` | 常见原因是装包和启动用了不同的 Python | 在启动环境中运行 `python -m pip show zao`。先选择适合平台的 PyTorch，再安装包含 `zao` 的 `requirements.txt`。[安装与平台](../README.md#本机启动) |
| NVIDIA 机器上 `torch.cuda.is_available()` 为 `False` | 当前环境采用 CPU 版 PyTorch，或驱动与 CUDA wheel 不匹配 | 运行 `nvidia-smi`，并查看 `torch.version.cuda`。按驱动与操作系统选择受支持的 PyTorch wheel。[PyTorch 安装选择器](https://pytorch.org/get-started/locally/) |
| macOS 上训练时提示 `libomp.dylib` 加载失败 | LightGBM 的 OpenMP 运行库缺失或架构不匹配 | 在与 Python 架构相同的终端检查 `brew list --versions libomp`。若使用 Homebrew 且未安装，运行 `brew install libomp`，重启工作台并复查 `--check-training` |
| macOS 在外置卷上安装报 `RECORD` 或 `._*` 文件错误 | exFAT 上的 AppleDouble 伴随文件可能干扰解包 | 将工作区和新虚拟环境放到 APFS 卷后重装。[安装与平台](../README.md#本机启动) |
| Apple Silicon 上 Murcko 骨架提取报错 | RDKit 的部分 macOS arm64 wheel 有已知回归 | 用 `python -m pip show rdkit` 核对版本，应用 `requirements.txt` 对该平台的版本固定。[RDKit #9836](https://github.com/rdkit/rdkit/issues/9836) |
| 首次编码报 401 或 403 | 匿名下载、账号尚未接受协议或令牌缺少授权 | 在模型页确认访问许可，再以运行工作台的账号执行 `hf auth login`。`doctor.py` 会报告缓存位置与文件是否存在。[Hugging Face 模型页](https://huggingface.co/syntheticgestalt/zao) |

---

## 2. 启动与界面

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `Address already in use: 8765` | 现有工作台或其他程序占用端口 | 用 `GET /api/health` 确认是否已有工作台。有任务时先检查 **任务与历史**。如端口属于其他应用，改用 `--port 8766` 并访问相应网址 |
| 双击快捷方式没反应 / 窗口一闪而过 | 启动器找不到 venv、或后端起不来 | 在仓库根目录手动跑 `python -m uvicorn app.server:app --host 127.0.0.1 --port 8765` 看完整栈；Windows 用 `.venv\Scripts\python.exe` |
| macOS 提示「无法打开，因为来自身份不明的开发者」 | Gatekeeper 拦截 `.command` | 系统设置 → 隐私与安全性 → 仍要打开；或直接用终端命令启动 |
| 前端能开但接口或静态资源 404 | 浏览器打开了单独的 HTML 文件或其他进程监听了该端口 | 从仓库根目录运行 Uvicorn 后通过服务地址打开。先确认 `/api/health` 返回 `status: "ok"`。[开发者手册](DEVELOPMENT.md) |
| 接口返回 403「已拒绝非本机请求」 | 请求未通过主机名或来源校验 | 用工作台的同一个本地地址和端口打开界面。[本机访问限制](API_REFERENCE.md#本机访问限制) |
| EGMOF 生成或 CIF 组装长时间无进展 | 外部子进程可能在等待或未输出日志 | 查看任务日志与状态。可取消并等待终态，重新提交前按操作耗时设置超时。[EGMOF 集成指南](guides/EGMOF_INTEGRATION.md) |
| 「原理与公式」页的公式显示成纯文字或排版错乱 | 浏览器 / WebView 过旧，不支持 MathML Core（公式离线渲染，不依赖任何 CDN） | 使用 Chrome / Edge 109 及以上（2023-01 起原生支持），Firefox / Safari 也可；先更新系统浏览器 |
| 暗色主题没生效，或想固定成亮色 | 主题默认跟随系统，选择保存在浏览器 `localStorage`（键 `zao-theme`） | 点顶栏主题开关；或加 `?theme=light` / `?theme=dark` 临时覆盖；清除站点数据可恢复「跟随系统」 |
| 顶栏设备状态与预期不一致 | NVIDIA 遥测、PyTorch 设备和权重缓存分别探测 | 用 `/api/system` 核对 `gpu`、`windows.cuda_available`、`windows.weights_cached` 和 `hardware_profile`。Apple Silicon 查 `gpu.apple_mps` |

---

## 3. 编码与显存

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `CUDA out of memory` | 批量、构象数或同时运行的 GPU 进程超出显存 | 等当前任务结束后用顶栏 **释放显存**，缩小 `batch_size` 再重试。先用少量输入确认峰值，必要时降低 `num_conformers` |
| Windows 上 WSL2 引擎显示「不可用」 | `Ubuntu` 发行版、`~/zao-workspace/.venv`、`nvmolkit` 或 WSL 内 GPU 探测异常 | 用 `wsl --list --verbose` 检查发行版，再在 WSL 中检查 `nvidia-smi -L` 和对应虚拟环境，最后请求 `/api/system?refresh_wsl=true`。[安装与平台](../README.md#本机启动) |
| 切换到 WSL2 后本机显存没释放 | 互斥逻辑依赖 `unload_windows_model()` | 手动调 `POST /api/unload`，返回 `was_loaded` 与最新 `gpu` 状态；若仍占用，重启服务 |
| 任务长时间处于 `running` 或 `cancelling` | 某个批次、底层训练步骤或外部进程仍在运行 | 查看实时日志或 `/api/jobs/{job_id}`。运行中取消需等待批次或安全检查点。重启服务前检查其他任务并保存已有结果 |
| 编码结果出现 `NaN` 行 | 输入域检查、构象生成或其他单行计算失败 | 查看逐行状态并复查输入，与同名 CSV 保持行对齐。静态检查包括 `100 < MW < 1000` Da、含氢总原子数不超过 100、MMFF94 参数可用。[操作指南](guides/WORKFLOW_GUIDE.md) |

---

## 4. 数据、训练与预测

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| CSV 导入后 SMILES 列选错 | 表头未匹配常见名称，解析回退到第一列 | 改表头或在界面手动指定。使用 UTF-8 与唯一表头，确保 CSV 数据列数和表头一致。[上传与下载细节](API_REFERENCE.md#5-上传与下载细节) |
| 中文/乱码表头 | 编码非 UTF-8 | 解析用 `utf-8-sig`；把文件另存为 UTF-8（带 BOM 也可） |
| 骨架划分报「独特骨架数少于折数」 | 骨架组数小于 `GroupKFold` 折数 | 从结果面板的示例验证操作，再将折数降至不大于你的骨架组数。单次 `shuffle` 也至少需两个骨架组 |
| 训练拟合图表现好，验证分数很低 | 拟合图使用训练集，验证分数受骨架分组和样本规模影响 | 分别记录训练拟合、交叉验证与独立测试的结果。内置 24 条 ESOL 数据用来验证工作流程。[实验指南](guides/EXPERIMENT_GUIDE.md) |
| 预测时模型未列出或签名校验失败 | 模型文件、对应签名或工作区密钥缺失，或文件内容与签名不匹配 | 先核对 `/api/system` 的 `models` 列表。对于自己训练的模型，在同一工作区用 `python -m app.model_io verify models/模型名.joblib` 检查。模型迁移需保留 `.joblib`、`.joblib.sig`、`.meta.json` 和受保护的原工作区密钥，或在目标工作区重新训练 |
| 历史无法恢复完整输入 | 旧记录缺少 replay，或大批量输入被裁剪且没有可用源 CSV | 从原始文件导入。输出仍在磁盘时，可展开历史记录下载对应文件。[恢复输入和保留结果](guides/WORKFLOW_GUIDE.md#恢复输入并保留结果) |

---

## 5. 自检、测试与 CI

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `python smoke_test.py` 报 `--device cuda requested ... is False` | 显式指定了本机没有的后端 | 用默认 `auto`（CUDA → MPS → CPU）或 `--device cpu` |
| `python smoke_test.py` 在 macOS 上导入 `nvMolKit` 失败 | Windows 专属可选后端不存在 | 新版自检只报告 `unavailable`，不会中断；升级到含跨平台自检的提交 |
| CI 红在 `check_docs_links.py` | 文档里的相对链接指向不存在的文件 | 本地跑 `python scripts/check_docs_links.py`，它会列出文件与行号 |
| `unittest` 在 CI 报缺少 torch / zao | 静态检查与已安装运行环境的 job 有不同依赖 | 在 `static-checks` 查是否误导入运行依赖，在 `runtime-tests` 查安装步骤和 `pip check`。[测试与 CI 分层](DEVELOPMENT.md#6-测试与-ci-分层) |
| macOS arm64 工作流未分配 runner | GitHub 托管池可能暂时缺少可用机器 | 查看 Actions 的排队日志和错误原因。在 runner 未启动时可以手动重跑工作流 |
| `real-smoke` job 显示跳过、日志有 `HF_TOKEN secret is not set` | 仓库未配置 Hugging Face token | 在 Settings → Secrets and variables → Actions 添加 `HF_TOKEN`；token 所属账号须先在 [Hugging Face 模型页](https://huggingface.co/syntheticgestalt/zao) 接受 `SG-TVAR-1.0` 协议 |
| 真实冒烟报 401 / `gated repo` | 权重是受协议保护的私有下载，裸请求返回 401；或 token 账号未接受协议、token 无 `read` 权限 | 换用已接受协议的账号生成的 read token；更新 `HF_TOKEN` 后重跑 |
| `real-smoke` 在 MPS 上报算子未实现 / 设备错误 | 个别 PyTorch 算子缺少 MPS kernel，`zao` 官方参数表也未正式列出 `mps` | 工作流已设 `PYTORCH_ENABLE_MPS_FALLBACK=1`；仍失败时手动触发并把 `device` 设为 `cpu` 复跑，若 CPU 通过即可判定是 MPS 环境问题而非代码回归 |

---

## 6. 仍然没解决？

请按 [Bug Report 模板](../.github/ISSUE_TEMPLATE/bug_report.md) 提交，附上：

1. `python scripts/doctor.py --json` 输出（可删去敏感路径）；
2. 平台、Python / PyTorch / ZAO / RDKit 版本；
3. 完整报错栈与 `/api/jobs/{job_id}` 的 `logs` / `error`；
4. 复现步骤与最小 SMILES / CSV 样例。
