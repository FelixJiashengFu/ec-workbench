# 贡献指南 · Contributing

欢迎把 ZAO 分子工作台打磨得更好 🦋。这份指南说明如何搭环境、如何改代码、以及提交 PR 前必须过哪些关卡。本项目是本地桌面科研工具，**稳定性与可复现性优先于炫技**。

> English summary: set up a Python 3.12 venv, keep `tests/` dependency-free, run the four gates below before every PR, and update both READMEs when user-facing behaviour changes.

---

## 0. 一分钟速览

```bash
git clone https://github.com/FelixJiashengFu/ec-workbench.git
cd ec-workbench
python -m venv .venv                      # 或 uv venv --python 3.12 .venv
python -m pip install -r requirements.txt # 需按 README 先装 torch + zao
python scripts/doctor.py                  # 零依赖环境体检，先跑这个
python -m unittest discover -s tests -v   # 零依赖单元测试
```

四道本地门禁（PR CI 在 `ubuntu-latest` / `windows-latest` 两平台自动跑前四道零依赖检查；macOS arm64 由 `macos-arm64.yml` 每周定时 + 手动触发覆盖）：

| 门禁 | 命令 | 是否需要 ZAO / 权重 |
| --- | --- | --- |
| 语法编译 | `python -m compileall -q app examples scripts tests smoke_test.py launch_zao_ui.pyw launch_zao_ui_mac.py` | 否 |
| 单元测试 | `python -m unittest discover -s tests -v` | 否 |
| 文档链接 | `python scripts/check_docs_links.py` | 否 |
| 环境体检 | `python scripts/doctor.py --json` | 否（`--strict` 才要求依赖齐全） |
| 真实编码冒烟 | `python smoke_test.py` | **是**，需 `torch` + `zao` + HF 权重 |

真实编码冒烟已放进 [`macos-arm64.yml`](.github/workflows/macos-arm64.yml) 的 `real-smoke` job（每周定时 + 手动触发）：在 Apple Silicon runner 上装 `torch` / `zao` / RDKit、下载权重并跑 `python smoke_test.py --device auto`。前置条件是仓库 secret `HF_TOKEN`，且该账号已在 Hugging Face 接受 `SG-TVAR-1.0` 协议；未配置时 job 打印 skip 提示并成功结束，不浪费 macOS 分钟数。手动触发可用 `device` 输入（`auto` / `mps` / `cpu`）或 `run_real_smoke=false` 隔离问题。

---

## 1. 开发环境

- **Python 3.12**（Windows / macOS 均以此为准；WSL2 侧支持 3.11–3.14）。
- `requirements.txt` 包含 `zao` 和工作台依赖。按平台选择 PyTorch 构建，再安装工作台依赖。 [平台安装](README.md#安装与平台) · [Installation and platforms](README.en.md#installation-and-platforms)
- 权重来自 `syntheticgestalt/zao`（`SG-TVAR-1.0` 协议），需先在 Hugging Face 同意协议并 `hf auth login`。**仓库不包含也不分发权重**。
- 启动调试：`python -m uvicorn app.server:app --host 127.0.0.1 --port 8765`，浏览器打开 `http://127.0.0.1:8765/`。

---

## 2. 分支与提交规范

- 从 `main` 切分支，命名用 `feat/xxx`、`fix/xxx`、`docs/xxx`、`test/xxx`、`refactor/xxx`、`ci/xxx`、`chore/xxx`。
- 提交信息用 [Conventional Commits](https://www.conventionalcommits.org/)：`feat:` / `fix:` / `docs:` / `test:` / `ci:` / `refactor:` / `perf:` / `chore:`，必要时加范围，如 `fix(server): ...`。
- 一个 PR 只解决一件事。纯文档改动不要夹带行为变更；行为变更必须同时带测试或验证记录。
- 不要在提交中包含 `outputs/`、`models/`、`jobs/`、`logs/`、`.venv/`、权重与 `.npy` 等运行时产物（`.gitignore` 已覆盖）。

---

## 3. 测试要求

- `tests/` **必须保持零第三方依赖**：只用标准库 `unittest`，通过 stub / 临时目录注入外部世界。CI 不安装 torch、ZAO、RDKit，也不下载权重。
- 唯一的例外是 EGMOF 封端化学：相关测试用 `skipUnless(HAS_CHEM)` 守卫，在零依赖 job 中跳过；CI 另有一个只装 RDKit + SELFIES 的 `chemistry-tests` job，并设置 `ZAO_REQUIRE_CHEM=1`，缺依赖时直接失败而不是静默跳过。本地复现：`pip install rdkit selfies` 后运行 `ZAO_REQUIRE_CHEM=1 python -m unittest tests.test_egmof_bridge -v`。
- 除上面的化学例外外，`tests/test_theory_panel.py` 还会调用 `node`（不是 Python 依赖）加载前端 `theory.js` 校验 MathML；未安装 `node` 时这部分用例自动跳过，GitHub 托管的 Ubuntu / Windows runner 自带 Node，所以 CI 里会真正执行。
- 新增纯逻辑（设备选择、路径处理、解析、检查器）请同步补测试；把重型 import 放进函数内部，让模块本身可被零依赖导入——`smoke_test.py` 就是这个模式。
- 涉及真实模型的改动，在 PR 描述里贴出 `python smoke_test.py` 的真实输出（含设备、耗时、shape）；无法运行时明确写出原因。
- 修改 `app/server.py` 的路由或请求字段，必须同步更新 [docs/API_REFERENCE.md](docs/API_REFERENCE.md)。

---

## 4. PR 检查清单

- [ ] 本地四道门禁全部通过（含 `python scripts/check_docs_links.py`）。
- [ ] 用户可见的行为变化已同步 `README.md` **与** `README.en.md`。
- [ ] 新增/修改的 API 已同步 `docs/API_REFERENCE.md`。
- [ ] 面向用户的版本变化已写入 [CHANGELOG.md](CHANGELOG.md) 的 `Unreleased`。
- [ ] 跨平台考虑：Windows（CUDA 原生 + WSL2）、macOS（Apple Silicon MPS / Intel CPU）、Linux（CPU）三条路径中，至少说明本次改动影响哪条、如何验证。
- [ ] 新增截图放 `docs/screenshots/`，尽量压缩；大 GIF 会拖慢克隆。
- [ ] 改了 `app/static/theory.js`？同步 `docs/THEORY.md`，并确认没有「虚标」来源徽章：只有能在本仓库源码逐项核对的公式才可标「与代码一致」。
- [ ] PR 描述写明「问题 → 改动 → 本地验证 → 未验证项」，不要只写「更新了一些文件」。

---

## 5. 文档约定

- 顶层 `README.md`（简体中文）与 `README.en.md`（English）**互为镜像**：章节结构保持一致，链接各自指向对应语言的文件。
- `docs/` 下的深度指南以中文为主；面向国际读者的速查内容写进 `README.en.md` 或 `docs/*.en.md`。
- 架构图 HTML 必须**离线双击可用**：不引用 CDN，不依赖本地服务器。
- 「原理与公式」有两份孪生内容：应用内 `app/static/theory.js` 与 Markdown 版 `docs/THEORY.md`，改一处请同步另一处；公式用浏览器原生 MathML，不引入 KaTeX / MathJax 等 CDN 或 npm 依赖。
- 文档里出现命令行时标注平台（PowerShell / bash），并写清是在仓库根目录还是 WSL2 的 `~/zao-workspace` 下执行。

---

## 6. 代码风格

- Python 文件统一 `from __future__ import annotations`；公开函数带类型注解；4 空格缩进。
- 平台判断用 `platform.system()`（项目已有 `IS_WINDOWS` / `IS_MACOS` / `IS_LINUX` 常量），不要用 `os.name` 猜测 GPU 能力。
- 推理设备选择统一走 `app.server._pick_local_device()`（CUDA → MPS → CPU）；CLI 自检脚本的等价实现见 `smoke_test.pick_device()`。**不要新增硬编码 `device="cuda"`**。
- WSL2 / `nvMolKit` 相关代码只在 Windows 分支可达；macOS 上没有 WSL2，任何探测都要能优雅返回「不可用」。
- 异步任务走 `/api/jobs/{job_id}` 轮询模型，长时间计算不要阻塞请求线程。
- 前端 `app/static/` 保持零构建、零 npm 依赖，双击 `index.html` 之外由 FastAPI 托管即可。

---

## 7. 反馈与 Issue

- Bug 报告请走 [Bug Report 模板](.github/ISSUE_TEMPLATE/bug_report.md)，附上 `python scripts/doctor.py --json` 输出（注意删掉敏感路径）、平台、Python/PyTorch/ZAO 版本与完整报错栈。
- 功能建议走 [Feature Request 模板](.github/ISSUE_TEMPLATE/feature_request.md)，说明科研场景与期望的可验证结果。
- 安全边界：本工作台只监听 `127.0.0.1`，**没有认证机制**，请勿暴露到公网或局域网；相关说明见 [docs/API_REFERENCE.md](docs/API_REFERENCE.md)。

---

## 8. 许可证与第三方资产

- 本仓库的前端、FastAPI 后端、启动器与示例脚本采用 **MIT License**（见 [LICENSE](LICENSE)）。
- `zao` 软件包与 `syntheticgestalt/zao` 预训练权重归 SyntheticGestalt 所有，受 `SG-TVAR-1.0` 约束；`nvMolKit` 为 WSL2 GPU 后端依赖。贡献时不要把任何第三方代码、权重或专有数据复制进仓库。
