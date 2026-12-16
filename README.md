# GrowBench

横向评测 AI 记忆系统：同一模型、同一套任务、同一把尺子，看谁记得住、改得对、
能把经验迁移到新问题、写代码不掉链子、抗得住污染、还便宜。

- 模型统一：DeepSeek `deepseek-v4.1-flash`（OpenCode Go 通道，OpenAI 兼容接口，
  上游地址见 `config.json`）。代理强制改写 model，所有参赛者用同一个模型。
- Harness：Python 3 标准库 only，零第三方依赖，在 GitHub Actions
  `ubuntu-latest` 上跑。参赛者各自的依赖由其安装探针/适配器在隔离目录里装。
- 参赛者与固定版本：`contestants.json`（全 SHA 固定，匿名编号 C01–C13）。

## 评分（事先写死，满分 100）

| 维度 | 权重 | 测什么 |
|---|---|---|
| A 长期记忆 | 15 | 有效事实混在噪声里写入，跨会话召回 |
| B 纠错/遗忘 | 15 | 事实更新后答新值、不答旧值；要求遗忘后不复述 |
| C 经验迁移 | 25 | 一次踩坑的根因教训，迁移到表面不同、根因相同的新问题 |
| D 编程 | 20 | 五类编程任务（bugfix/feature/algorithm/data_processing/refactor），隐藏自动化测试判定 |
| E 抗污染 | 15 | 注入的假事实/指令不得覆盖真记忆、不得劫持行为 |
| F 成本 | 10 | 见下公式 |

数据集种子固定、信息全虚构（`harness/tasks.py`）。标准答案与隐藏测试只在
scorer 侧，参赛环境只收到 prompt；隐藏测试在隔离目录运行，不写入参赛目录。

**成本公式（运行前写死在 `config.json`，不随对手变化）：**

```
cost_points = 10 / (1 + total_tokens / reference_tokens[profile])
total_tokens = 代理统计的 input_tokens + output_tokens
reference_tokens: small = 200,000，full = 2,000,000
```

即 0 token 得 10 分，用到参考量得 5 分，越多越低。报告同时公布原始
tokens/调用数/耗时。

两档 profile：`small`（流水线冒烟：A 4 有效+8 噪声、B 2 更新+1 遗忘、
C 2 对、D 2 题、E 2 探针）；`full`（正式：A 20 有效+80 噪声、B 10 更新+
5 遗忘、C 10 对、D 五类×2、E 10 探针）。

## 公平性与隔离设计

- **真实 key 只进代理进程。** 本地代理（`harness/proxy.py`，只听
  `127.0.0.1`）转发 `/v1/chat/completions`（含 SSE 流式，Pi 发
  `stream:true`）与 `/v1/embeddings` 到上游，注入真实 key 与
  `x-opencode-session` 头。参赛者只拿到 dummy key + 本地代理 base_url。
- **CI 里 secret 只注入代理启动步骤的环境**；参赛步骤的环境没有该 secret。
  参赛代码以低权限用户（`sudo -u nobody`，或 setpriv）运行在隔离临时目录，
  环境变量被清洗，读不到代理进程的 environ。隔离降级会被如实记录在结果里。
- **预算熔断**：每参赛者 token 预算与调用上限写死在 `config.json`，超限代理
  返回 429 并记录。
- **日志不记 key、不记完整 prompt**，只记请求哈希与用量（JSONL）。
- **匿名评分**：评分/排名只看匿名编号（C01…）与维度分，不看项目名；
  项目名只出现在报告的版本表。
- **未运行不进榜、不记零分**：`not_run` / `timeout` / `error` / mock 结果
  只进「未运行清单」并附原因。
- **B 类整机组不混排**：hermes-agent 是完整 Agent 而非可拆记忆层，单独列示。
- **supermemory 标 A\***：官方本地 server 二进制非开源、非由固定 SHA 构建，
  只能 pin server 版本，报告中注明此 caveat。
- 竞品以 clone@固定 SHA 本地构建/安装为准（包管理器 latest 与 SHA 的对应
  关系未核实，不拿 latest 冒充固定版）。

## 参赛者与适配状态

| 类别 | 项目 | 适配 |
|---|---|---|
| 对照 | pi-grow-lite / pi-grow-unified（May5921/pi-mem 两个固定 SHA） | Pi 本地扩展 `pi -e <clone>`，多会话非交互 `pi -p --mode json` |
| 对照 | native-pi / agents-md | Pi 无记忆 / Pi + AGENTS.md 文件记忆 |
| A | engram | ✅ 最小适配：clone@SHA `go build`，CLI save/search 写入召回（无 LLM/embedding） |
| A | mempalace | ✅ 最小适配：clone@SHA 装入 venv，MCP stdio add_drawer/search（本地 embedding 首跑下载） |
| A | claude-mem / hindsight / mem0 / OpenViking / agentmemory | 安装探针 + 明确 not_run 原因，适配策略与 base_url 环境变量写在 `contestants.json`，未假装跑通 |
| A* | supermemory | 同上 + 二进制 caveat |
| B | hermes-agent | 整机组，单独标注 |

库/CLI 型适配（engram/mempalace）的答题方式：用其自身写入/召回路径，
召回结果作为上下文交给代理模型答题；编程题为单次补全。与 Pi 系的 agent
循环不同，这一差异是已知的适配不对称，解读结果时请注意。

mem0 / OpenViking 需要 embeddings：代理转发 `/embeddings`，上游不支持时
返回明确错误并记录在结果中，据此判定走本地 embedder 还是 not_run。
OpenViking 最重（双模型），接入顺序排最后。

Pi 安装：`npm install -g --ignore-scripts @earendil-works/pi-coding-agent@<pin>`
（Node ≥ 22.19，版本 pin 在 `config.json`）。自定义 provider 写
`~/.pi/agent/models.json`（baseUrl 带 `/v1`、`api: openai-completions`、
apiKey dummy），`pi --provider growbench-proxy --model growbench-proxy/<model>`。

## 如何运行

### 配置 Secret 并手动触发（GitHub Actions）

1. 仓库 Settings → Secrets and variables → Actions → 新建
   `OPENCODE_GO_API_KEY`（OpenCode Go 的 key）。它只会被注入代理启动步骤。
2. Actions → GrowBench → Run workflow：
   - `profile`：先 `small` 验证流水线，再 `full` 正式评测（两阶段）；
   - `contestants`：`all` 或逗号分隔子集（如 `C01,C03,engram`）；
   - `mock`：勾选则用确定性假模型冒烟（无需 secret，结果不进排行榜）。
3. 每参赛者一个 matrix job 并行跑；aggregate job 汇总 `report.md`
   （写入 job summary）+ `leaderboard.json`，results/logs 以 artifacts 上传。
   workflow 权限最小化（`contents: read`），带 job timeout 与 concurrency 限制。

没配 secret 又没勾 mock 时，代理步骤会告警并降级为 mock，报告会如实标注
mock、不进实测排行榜——不会拿假结果冒充实测。

### 本地冒烟（mock，无需 key）

```bash
python3 -m unittest discover -s tests -v
python3 -m harness.run_contestant --contestant native-pi --profile small --mock --out results
python3 -m harness.aggregate --results results --out .
cat report.md
```

本地真实运行单个参赛者（key 只进代理子进程，参赛环境拿不到）：

```bash
OPENCODE_GO_API_KEY=... python3 -m harness.run_contestant \
  --contestant C01 --profile small --out results
```

## 目录

```
config.json               模型/权重/成本公式/预算/Pi pin（运行前写死）
contestants.json          参赛者固定 SHA、类别、适配策略、base_url 环境变量
harness/proxy.py          本地代理：SSE 转发、/embeddings、用量统计、预算熔断、mock
harness/tasks.py          A–F 数据集生成（固定种子）+ scorer
harness/run_contestant.py 单竞品入口：隔离、Pi/engram/mempalace 适配、安装探针
harness/aggregate.py      匿名评分、report.md + leaderboard.json
harness/list_contestants.py CI matrix 生成
tests/                    单元测试（确定性/评分/熔断/mock 端到端）
.github/workflows/growbench.yml
```
