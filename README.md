# GrowBench

横向评测 Pi 的记忆方案：同一模型、同一套公开测试集、同一把尺子。

- **主框架**：[ProsusAI/MemEval](https://github.com/ProsusAI/MemEval)
  （固定 `807ae6d7d8a5b76f6fe964d5a581d96c036e2ac4`，不改其核心代码：
  runner / evaluation / locomo / systems registry 全部原样）。
- **测试集与评分**：LoCoMo 官方测试集 `locomo10.json`（10 段对话、
  1986 个问题），MemEval 的 F1 评分（可另开 LLM judge，默认关）。
- **参赛系统**（都是 Pi `@earendil-works/pi-coding-agent@1.10.0` +
  同一模型 `deepseek-v4.1-flash`，经 OpenCode Go 通道）：
  - `pi_grow_lite`：Pi + Pi-Grow Lite 扩展
    （[May5921/pi-mem](https://github.com/May5921/pi-mem)
    `refactor/minimal-grow@fd401e48`，单文件扩展，记忆是
    `~/.pi/agent/grow-lite` 下的 Markdown）。
  - `pi_agents_md`：Pi 无扩展，明确指示模型把长期事实维护进
    workspace 的 `AGENTS.md`。
  - `pi_native`：Pi 无扩展、无任何持久化指示（对照组）。
- **补充测试**：经验迁移（`adapters/experience_transfer.py`，唯一自研
  部分）：训练会话踩坑+反馈，测试会话同类不同结构任务，隐藏自动化
  测试判定。LoCoMo 测对话记忆，测不了编程经验迁移，所以补这一块。

## 选型结论

选 MemEval 为主框架：它已有 system registry（丢一个文件进
`systems/` 就是一个参赛系统）、统一 runner、LoCoMo 加载与 F1/judge
评分，我们只需写 Pi 适配器，不重造评测轮子。未选其他路线的原因：

- 继续自研 harness 做主评测：题目自造、无外部基准可比，结论说服力
  弱——已归档（见下）。
- [HUST-AI-HYZ/MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench)
  （ICLR 2026）：学术最强，但无插件机制、模型路由写死
  GPT/Claude/Gemini，接 DeepSeek 必须 fork 改 `agent.py` 分发与路由，
  依赖全家桶在 Actions 上不可直接装。
- [OpenDataBox/MemoryData](https://github.com/OpenDataBox/MemoryData)：
  数据集与评分器可复用，但无扩展接口，加新方法要改 4571 行单体
  `AgentWrapper`，且顶部无条件 import torch/transformers。
- [AML-memory/agent-memory-leaderboard](https://github.com/AML-memory/agent-memory-leaderboard)：
  官方测试集不公开、公开 pipeline 入口有崩溃 bug、无许可证，
  本地无法复现官方分数。

一个已知的框架摩擦：MemEval 的 `systems/__init__.py` 会自动 import
全部 system 文件，上游参赛者的适配器在顶层 import 各自的重依赖
（如 simplemem），不装 benchmark extras 时 import-all 会失败。
GrowBench 的做法是在 CI checkout 里剪掉未参赛的 system 文件
（只留 `_helpers.py` 等下划线文件与我们的三个 `pi_*.py`），
MemEval 核心代码一行不改。另：`agents_memory/locomo.py` 顶层
import `httpx`，所以核心依赖之外还要装 `httpx`。

## 协议（运行前写死）

每段对话一个独立的临时 HOME + workspace，三组条件除记忆机制外一致：

1. **Ingest**：按 session 顺序逐个 Pi 调用，同一个持久 session
   （`pi --session <file>`，Pi 1.10.0 实测支持）。prompt 三组相同地
   给出带时间戳的 session transcript；差别只有持久化指示：
   grow 组加载扩展、靠其学习策略写记忆（无额外指示）；agents_md 组
   明确指示维护 `AGENTS.md`；native 组无指示。
2. **QA**：每题全新 Pi session（`--no-session`）、同一 workspace，
   统一短答 prompt（借 MemEval fullcontext 模板规则：最短答案、
   exact words、无则 `None`），答案交 MemEval `_qa_results` 评分。
   QA 可并行预答（默认 4 并发，`GROWBENCH_QA_PARALLEL` 可调），
   评分仍走 MemEval 原路径。
3. **隔离与预算**：真实 key 只进本地隔离代理进程
   （`harness/proxy.py`，只听 `127.0.0.1`，强制改写 model、统计
   token、超预算返回 429）；Pi 只拿到 dummy key，`models.json`
   的 baseUrl 指向代理且含 `/v1`。CI 里 secret 只注入代理启动步骤。
   每分片预算写死：LoCoMo 分片 250 万 token / 2000 次代理调用，
   经验迁移分片 50 万 / 500；job timeout 350 / 120 分钟。
4. **记录**：每阶段 Pi 调用数、耗时、代理 token 用量、失败原因写
   sidecar JSON；失败题目记空答案并记录原因，不崩整轮。聚合报告
   只含真实运行过的系统（mock 运行会被标记并排除出排行榜）。

注意一个口径：ingest 用持久 session，意味着写记忆时模型能看到
此前所有 session 的上下文；QA 是全新 session，测的是持久化下来的
记忆。`GROWBENCH_INGEST_MODE=fresh` 可切换为每 session 新调用
（更严的跨会话口径），但默认与排行榜口径是 persistent，切换后
结果不可与默认口径混比。

## 复现

GitHub Actions（手动触发 `workflow_dispatch`）：

- `profile=small`：1 段对话（conv-26，199 题）× 所选系统，先跑这个。
- `profile=full`：10 段对话全量，matrix 分片并行（max-parallel 6）。
- `systems`：逗号分隔，默认三组全跑；`skip_judge` 默认 true；
  `run_experience` 默认 true；`mock=true` 时用假模型冒烟流水线
  （结果不进排行榜）。

本地冒烟（不跑真实模型）：

```sh
python3 -m unittest tests.test_adapters -v   # 假 pi 端到端 + 判定逻辑
python3 adapters/slice_locomo.py --list      # 下载官方数据并列出对话
python3 adapters/slice_locomo.py --index 0 --out data/conv-0.json
```

本地完整复现一个分片（需要自己的 OpenCode Go key，只进代理进程）：

```sh
git clone https://github.com/ProsusAI/MemEval.git
git -C MemEval checkout 807ae6d7d8a5b76f6fe964d5a581d96c036e2ac4
git clone https://github.com/May5921/pi-mem.git pi-grow-lite
git -C pi-grow-lite fetch origin refactor/minimal-grow
git -C pi-grow-lite checkout fd401e48
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.10.0
python3 -m pip install openai numpy python-dotenv tqdm httpx
cp adapters/pi_systems.py MemEval/src/agents_memory/systems/_pi_common.py
cp adapters/pi_grow_lite.py adapters/pi_native.py adapters/pi_agents_md.py MemEval/src/agents_memory/systems/
find MemEval/src/agents_memory/systems -name '*.py' ! -name '_*' ! -name 'pi_*.py' -delete
OPENCODE_GO_API_KEY=... python3 -m harness.proxy --budget 2500000 --max-calls 2000 &
python3 adapters/slice_locomo.py --index 0 --out data/conv-0.json
OPENAI_API_KEY=dummy GROWBENCH_PI_EXTENSION_DIR=$PWD/pi-grow-lite \
  GROWBENCH_SIDECAR_DIR=$PWD/results PYTHONPATH=MemEval/src \
  python3 MemEval/scripts/run_full_benchmark.py \
    --data-file data/conv-0.json --systems pi_grow_lite \
    --llm-model deepseek-v4.1-flash --skip-judge --output-dir results
python3 adapters/experience_transfer.py --system pi_grow_lite \
  --out results/experience-pi_grow_lite.json
python3 adapters/aggregate.py --artifacts results --out .
```

## 代码布局

- `adapters/pi_systems.py`：三组共享的 MemEval 适配器实现（协议在
  文件头注释）；`adapters/pi_grow_lite.py` 等三个薄文件决定 system 名，
  CI 里复制进 MemEval 的 `systems/`（共享实现改名为 `_pi_common.py`，
  下划线文件被 registry 跳过）。
- `adapters/slice_locomo.py`：下载官方 `locomo10.json` 并按 index
  切单段对话供 matrix 分片，不改数据内容。
- `adapters/experience_transfer.py`：经验迁移补充测试（4 对任务，
  虚构；隐藏测试只在 scorer 侧，不进被测环境）。
- `adapters/aggregate.py`：合并分片 JSON 出 Markdown 报告 +
  `leaderboard.json`（F1 分类别、token、耗时、失败案例）。
- `harness/proxy.py`：隔离代理（旧 harness 中唯一继续使用的部分）。

## 旧自研 harness 已归档

`harness/` 下的旧自研评测（自造 A–F 维度题库、`run_contestant.py`、
`tasks.py`、`aggregate.py`、`contestants.json`、`config.json` 的旧
权重口径）已被新方案取代，保留作历史参考、不再维护，详见
`harness/SUPERSEDED.md`。例外：`harness/proxy.py`（及它依赖的
`harness/config.py` 读 `config.json` 的 model/upstream 字段）仍在
新方案中使用。
