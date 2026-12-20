# 开发者手册 · Development Guide

本页说明工作台的数据流、API 与前端改动位置，以及如何在本地和 CI 验证修改。

---

## 1. 目录地图

```
ec-workbench/
├── app/
│   ├── server.py          # FastAPI 后端：路由、任务调度、RDKit 校验、训练/预测
│   ├── advisor.py         # 硬件推荐、标签分布和数据预检
│   ├── similarity.py      # 表征库发现、余弦检索、k-means++、MaxMin
│   ├── jobqueue.py        # FifoJobLock：先进先出的单任务锁，供 /api/queue 内省
│   ├── history.py         # jobs/history/ 下的运行历史读写（仅标准库）
│   ├── local_guard.py     # 本机 Host 与跨站写校验
│   ├── model_io.py        # 模型签名、校验和本机密钥管理
│   ├── egmof_bridge.py    # EGMOF 环境探测、配体提取和隔离子进程
│   ├── csv_safety.py      # CSV 导出值清理
│   ├── hf_cache.py        # Hugging Face 检查点缓存定位
│   ├── wsl_worker.py      # WSL2 Ubuntu 侧 GPU worker（读写 jobs/ 下 JSON）
│   ├── make_icon.py       # 生成 zao.ico
│   ├── zao.ico
│   └── static/            # 零构建前端：index.html / app.js / styles.css / glass.css / i18n.js / theory.js / theory_en.js / theme.js
│       ├── glass.css      # 页间同款玻璃界面：两套主题的设计变量与组件样式（在 styles.css 之后加载）
│       ├── i18n.js        # 离线中英双语词典、DOM 翻译与动态文案切换（zao-lang / ?lang=zh|en）
│       ├── theory.js      # 「原理与公式」页：章节数据、MathML 公式、来源徽章、玻尔兹曼演示
│       ├── theory_en.js   # 「原理与公式」英文版 17 节数据与 MathML 公式
│       └── theme.js       # 亮 / 暗色主题（在 <head> 同步执行，避免闪烁）
├── docs/
│   ├── API_REFERENCE.md       # 路由、请求模型与任务生命周期
│   ├── DEVELOPMENT.md         # 本文
│   ├── THEORY.md              # 原理与公式（应用内「原理与公式」页的 Markdown 孪生版）
│   ├── TROUBLESHOOTING.md     # 按症状排查
│   ├── guides/                # 中英双语实验实战指南
│   ├── architecture/          # 离线可用的 2D / 3D 交互式架构图
│   └── screenshots/           # README 与指南的界面实测截图
├── .github/workflows/         # ci.yml（PR 快车道）/ macos-arm64.yml（定时 + 手动）
├── examples/                  # 4 个进阶 CLI 脚本 + 3 个教学数据集
├── scripts/
│   ├── create_shortcut.ps1 / create_shortcut_mac.sh
│   ├── doctor.py              # 零依赖环境体检
│   └── check_docs_links.py    # 零依赖 Markdown 相对链接检查
├── tests/                     # 零第三方依赖 unittest 套件（test_theory_panel.py 与 test_i18n.py 另需 node，缺失则跳过）
├── smoke_test.py              # 需真实依赖的端到端编码自检
├── launch_zao_ui.pyw          # Windows 无黑框启动器
├── launch_zao_ui_mac.py       # macOS 启动器
├── requirements.txt
├── CONTRIBUTING.md / CHANGELOG.md / CITATION.cff
└── README.md / README.en.md
```

`.gitignore` 排除生成的 `outputs/`、`models/`、`jobs/`、`logs/`、特征缓存和本机签名密钥。`jobs/history/` 存放已结束任务的摘要及可重放输入，完整产物保存在 `outputs/` 或 `models/`。训练保存 `.joblib`、`.joblib.sig` 和 `.meta.json`，预测先验证模型文件签名再加载。[模型文件排查](TROUBLESHOOTING.md#4-数据训练与预测)

---

## 2. 数据流（一次编码）

```
SMILES (前端 / CSV / 预设)
   │  POST /api/inspect → RDKit 2D SVG + MW / H 数 / MMFF94 校验
   ▼
POST /api/encode → 创建 job_id（queued）
   │
   ├─ engine="windows"（本机）→ app/server.py 后台线程
   │      get_windows_transformer() → ZAOTransformer(device=_pick_local_device())
   │      conformer_backend="cpu" → 10 构象 → 2,048 维 .npy/.csv
   │
   └─ engine="wsl2"（仅 Windows）→ unload_windows_model() 释放本机显存
          → run_wsl_job() 写 jobs/<id>/request.json
          → app/wsl_worker.py 在 WSL2 venv 中调用 nvMolKit 全 GPU 构象
          → 写回 result.json，后端读回并汇总
   ▼
余弦相似度矩阵 + 2D PCA → 前端 app.js 绘图
   ▼
GET /api/jobs/<id> 轮询：queued → running → done | error
取消分支：queued → cancelled，或 running → cancelling → cancelled
```

- 本机编码按 CUDA、Apple MPS、CPU 的顺序选择设备。设备选择位于 `server.py::_pick_local_device()`，CLI 自检参照 `smoke_test.py::pick_device()`。
- WSL2 或 EGMOF 中需要模型槽位的任务启动前先释放本机编码模型缓存。涉及缓存卸载、使用和重新加载时，应通过任务槽位协调。
- 需要本机模型或外部进程的异步工作走 FIFO 队列。库内检索与聚类在独立后台线程运行，受共享活跃任务容量限制。`/api/queue` 同时暴露这两类工作，骨架划分与配体提取走同步路由。
- 用户取消长任务时，前端持续查询，直到收到终态。后端把终态、参数和产物索引写入磁盘历史。对应的完整结果仍由任务状态接口和输出文件提供。

---

## 3. 本地开发循环

```bash
# 1) 环境体检（无需 zao）
python scripts/doctor.py

# 2) 启动后端（需按 README 安装完整依赖）
python -m uvicorn app.server:app --host 127.0.0.1 --port 8765 --reload

# 3) 改动后跑四道零依赖门禁
python -m compileall -q app examples scripts tests smoke_test.py
python -m py_compile launch_zao_ui.pyw launch_zao_ui_mac.py
python -m unittest discover -s tests -v
python scripts/check_docs_links.py
python scripts/doctor.py --json

# 4) 有完整环境时再跑真实编码
python smoke_test.py
```

`--reload` 便于开发；注意它会重启进程并清空内存中的 job 字典，长任务调试时建议关掉。

---

## 4. 新增一个 API 端点的步骤

1. 在 `app/server.py` 的请求模型区加 `BaseModel`（字段带 `Field(...)` 约束）。
2. 写路由函数，定义同步与异步边界。需要异步的端点可参考 `start_encode`，沿用任务注册、取消、状态收尾与历史记录逻辑。
3. 在 `app/static/app.js` 加前端调用与状态展示；`index.html` 加控件；`styles.css` 补样式。
4. 更新 [API_REFERENCE.md](API_REFERENCE.md) 的端点表、请求字段表与错误码。
5. 用户可见变化同步 `README.md` + `README.en.md`，并在 [CHANGELOG.md](../CHANGELOG.md) 的 `Unreleased` 记一笔。
6. 涉及平台差异时，在 PR 描述里写明 Windows / macOS / Linux 三条路径各自的验证方式。

---

## 5. 前端约定

- 无构建步骤：原生 HTML + CSS + JavaScript，不引入 npm / CDN；`app/static/` 由 FastAPI 的 `StaticFiles` 挂载。
- 非 Windows 平台隐藏 WSL2 相关控件（依据 `/api/system` 返回），标签使用平台中性措辞。
- `done`、`error`、`cancelled` 是轮询终态。`cancelling` 应继续轮询。任务页维护模型任务队列与后台任务的状态，页面可见性会影响轮询频率。
- 截图放 `docs/screenshots/`，使用实际工作台界面，注明演示数据、平台、后端和功能是否完成。架构图 HTML 从 `docs/architecture/` 离线打开。
- 「原理与公式」页的全部内容在 `app/static/theory.js` 的 `SECTIONS` 数组里；每个公式用 `eq(标题, 公式, 说明, 徽章)` 声明，徽章必须是 `impl`（与代码一致）/ `std`（标准形式）/ `est`（依架构图整理）之一——**只有能在本仓库源码中逐项核对的才可标 `impl`**。「源码定位」里写的 `文件 · 函数()` 必须真实存在（测试会检查）。改了 `theory.js` 请同步 `docs/THEORY.md`。
- MathML 注意事项：不要用 `mathvariant` 的 bold / script（MathML Core 不支持，改用 Unicode 数学字母，如 𝐡 𝒞 ℝ）；不留空 token；`msub` / `msup` 恰好两个子元素；一元负号要单独放进 `<mrow>`，否则会按二元运算符加间距。
- `theme.js` 在页面加载早期设置 `data-theme`。主题变量与组件样式分别见 `styles.css` 和随后加载的 `glass.css`。

---

## 6. 测试与 CI 分层

| 层 | 位置 | 依赖 | 目的 |
| --- | --- | --- | --- |
| 语法编译 | CI `compileall` | 无 | 拦住低级语法错误 |
| 基础单元测试 | `tests/` + `unittest` | Python 标准库，部分前端检查需 Node.js | 设备选择、体检、可访问性、任务锁与工作流约束 |
| 文档检查 | `scripts/check_docs_links.py` | 仅标准库 | 拦住坏掉的相对链接 |
| 环境体检 | `scripts/doctor.py --json` | 仅标准库 | 报告依赖 / 权重 / 端口状态 |
| API 集成 | `tests/` 的路由测试 | 完整 CPU 环境和 `httpx`，部分用例对模型调用使用替身 | 离线检查 CSV、检索、聚类、历史、取消和队列 |
| 浏览器回归 | `tests/test_frontend_browser.py` | Playwright 与 Chromium | 使用真实前端和受控 API 响应，检查导入、复跑、焦点和窄屏导航 |
| 端到端冒烟 | `smoke_test.py` | torch + zao + RDKit + 权重 | 真实编码出 `(3, 2048)` 有限向量 |

CI 按依赖拆分如下。

| 工作流 / Job | 触发 | Runner | 用途 |
| --- | --- | --- | --- |
| [`ci.yml`](../.github/workflows/ci.yml) · `static-checks` | push 到 main、PR、手动 | `ubuntu-latest`、`windows-latest` | 编译、基础测试、文档链接、体检及冒烟脚本帮助 |
| `ci.yml` · `chemistry-tests` | 同上 | `ubuntu-latest` | 安装 RDKit 与 SELFIES，运行 EGMOF 目录和封端测试 |
| `ci.yml` · `runtime-tests` | 同上 | `ubuntu-latest` | 安装 CPU 运行依赖与 `httpx`，离线运行 API 测试 |
| [`macos-arm64.yml`](../.github/workflows/macos-arm64.yml) · `arm64-checks` | 周一 03:17 UTC、手动 | `macos-latest`（Apple Silicon） | 基础检查与架构断言 |
| `macos-arm64.yml` · `real-smoke` | 同上，手动可用 `run_real_smoke=false` 关闭 | `macos-latest`（Apple Silicon） | 安装运行依赖，使用经授权的权重做真实编码 |

浏览器用例可在当前 Python 环境中独立运行。已有 `chromium` 或 `chromium-browser` 命令时，测试优先使用系统 Chromium。

```bash
uv pip install playwright
python -m playwright install chromium
python -m unittest tests.test_frontend_browser -v
```

`real-smoke` 依赖有模型访问权限的账号与仓库设置。

1. 在仓库 Settings → Secrets and variables → Actions 设置 `HF_TOKEN`。令牌所属账号需要已接受模型条款并获准读取权重。[Hugging Face 模型卡](https://huggingface.co/syntheticgestalt/zao)
2. 工作流尝试缓存 Hugging Face 下载目录 `~/.cache/huggingface/hub`。
3. 未配置 secret 时，凭据检测步骤记录跳过原因，后续安装与冒烟步骤跳过。
4. 手动触发可指定 `device`（`auto` / `mps` / `cpu`）定位问题；`auto` 在 Apple Silicon 上选 MPS，并设置 `PYTORCH_ENABLE_MPS_FALLBACK=1` 以容忍个别缺少 MPS kernel 的算子。

> `zao` 的 `ZAOTransformer` 把 `device` 字符串直接交给 `torch.device()`，官方参数表只列了 `auto` / `cuda` / `cpu`，但 `mps` 在 PyTorch 侧是合法设备；若 MPS 路径报错，先用 `device=cpu` 复跑以区分「环境问题」与「代码问题」。

---

## 7. 发布检查清单

- [ ] `CHANGELOG.md` 的 `Unreleased` 归入新版本，日期与版本号符合 SemVer。
- [ ] 中英 README 的安装命令、截图与链接全部核对；`python scripts/check_docs_links.py` 通过。
- [ ] PR CI（Ubuntu / Windows）全绿，`macos-arm64.yml` 最近一次定时或手动运行全绿；若 `HF_TOKEN` 已配置，确认 `real-smoke` 真实跑出 `(3, 2048)` 而非 skip。
- [ ] 确认 `outputs/`、`models/`、权重、`.npy`、`.joblib` 未被提交（`git status --ignored` 抽查）。
- [ ] 打 tag、写 Release Notes，注明对应的 `zao` 版本与权重协议要求。
- [ ] 同步 `app/__init__.py` 的工作台版本和 `CITATION.cff` 的 `version`、`date-released`。界面和 `/api/system` 读取工作台版本，`windows.zao` 报告已安装的上游包版本。
- [ ] 从 `CHANGELOG.md` 对应小节生成 Release Notes，用 `gh release create vX.Y.Z --notes-file …` 发布。
- [ ] 若改动了启动器，Windows `.lnk` 与 macOS `.command` 两条路径各实测一次。

---

## 8. 相关文档

- [CONTRIBUTING.md](../CONTRIBUTING.md) — 分支、提交、PR 清单
- [API_REFERENCE.md](API_REFERENCE.md) — 端点与请求模型
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — 故障排查
- [工作台操作指南](guides/WORKFLOW_GUIDE.md)
- [guides/EXPERIMENT_GUIDE.md](guides/EXPERIMENT_GUIDE.md) — 6 条科研实验路线
- [examples/README.md](../examples/README.md) — 进阶脚本速查
- [THEORY.md](THEORY.md) — 原理与公式（应用内「原理与公式」页的 Markdown 版）
