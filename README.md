# PaperAgent — 多 Agent 学术论文调研系统

> 给定一篇**种子论文**，自动追踪相关工作并生成结构化的领域**调研报告**（Markdown）。
> 基于 **LangGraph** 的多 Agent 协作（Orchestrator-Worker 模式），对标 ArchiDocGen 的「多 Agent 协作生成文档」范式，迁移到学术调研场景。

## 动机

我即将加入 KiMI Lab (HKUST-GZ)，实验室代表工作之一是 **ArchiDocGen**（ACL Industry 2025）：Outline Agent 生成大纲 → 每个章节独立检索 + 生成 → Polishing Agent 审核润色。本项目用 **LangGraph** 复现这种多 Agent 协作模式，但场景改为**学术论文调研**。

解决一个真实痛点：本科生进入新领域时不知道该读什么论文、论文之间是什么关系、领域的 gap 在哪里。输入一篇种子论文，系统输出一份「领域地图」式调研报告。

## 系统架构

```mermaid
flowchart TD
    S([START]) --> BOOT["Bootstrap<br/>Semantic Scholar 解析种子论文<br/>+ references/citations 上下文"]
    BOOT --> PLAN["📋 Planner Agent<br/>V4-Pro · 结构化输出<br/>生成 5–7 个章节大纲"]
    PLAN --> FAN{{"fan_out<br/>Send API 并行分发"}}
    FAN --> SW1["Section Worker #1"]
    FAN --> SW2["Section Worker #2"]
    FAN --> SWN["Section Worker #N"]
    SW1 --> MERGE["completed_sections<br/>operator.add 归约"]
    SW2 --> MERGE
    SWN --> MERGE
    MERGE --> WRT["✍️ Writer Agent<br/>V4-Pro · 综合生成报告"]
    WRT --> E([END: Markdown 报告])

    subgraph "Section Worker 子图（每个章节一个，并行运行）"
        direction TB
        RET["🔍 Retriever<br/>Tavily 检索 + 去重 + 排序"] --> RD["📖 Reader<br/>V4-Flash · Problem/Method/Contribution/Limitation"]
        RD --> CRT{"🔎 Critic<br/>覆盖度判断"}
        CRT -- "NEED_MORE（≤2 轮）" --> RET
        CRT -- "PASS" --> FIN["📦 Finalize → SectionContent"]
    end
```

**数据流**：种子论文 → Planner 生成大纲 → 每个章节作为一个 Worker 并行运行（Retriever 用 **Tavily** 检索 → Reader 结构化提取 → Critic 审核；不充分则补充检索，最多 2 轮）→ 所有章节归约到 `completed_sections` → Writer 整合为报告。

> **检索后端**：默认用 **Tavily**（联网覆盖全面，已内置可用 key），无需额外配置即可跑通。Semantic Scholar 作为可选增强（配了 `SEMANTIC_SCHOLAR_API_KEY` 时用于更丰富的元数据/引用图谱），不配也能用。

## 与 ArchiDocGen 的设计对应

| ArchiDocGen（文档生成） | PaperAgent（学术调研） | 说明 |
|---|---|---|
| Outline Agent | **Planner Agent** | 都先产出文档/调研的结构大纲 |
| 每个章节独立「检索 + 生成」 | **Section Worker**（Retriever + Reader） | 都按章节切分、各自检索资料 |
| Polishing Agent | **Critic Agent**（+ Writer） | 都有审核/润色环节；Critic 负责审核覆盖度并触发补充 |
| 多 Agent 协作生成文档 | 多 Agent 协作生成调研报告 | 同一 Orchestrator-Worker 范式 |
| 文档语料 | 学术论文（Semantic Scholar / Tavily） | 检索对象不同 |

## v1.1 编排升级（自适应编排）

v1.0 的编排是**静态**的：所有章节走相同流程、Critic 固定上限、章节互不通信、Writer 一次性生成。
v1.1 让**编排层变聪明**——对标 ArchiDocGen 的三个关键设计（SeCoT 按章节类型走不同路径、SectionAgent
迭代聚焦、PolishAgent 全局一致性审核），迁移到学术调研：

### ① 难度感知路由（Difficulty-Aware Routing）
Planner 为每个章节标注 `difficulty ∈ {simple, medium, hard}` 与 `section_type`，不同难度走不同深度的子路径：

- **simple**（研究背景/定义）：Retriever → Reader 轻量提取（仅 contribution，跳过额外联网）→ 直接 Finalize，**不走 Critic**。
- **medium**：Retriever → Reader → Critic（最多 1 轮补充）→ Finalize。
- **hard**（方法对比/研究空白）：Retriever(top-10) → Reader → Critic（最多 3 轮）→ **CrossChecker**（交叉验证）→ Finalize。

> 把 ~40% 的 simple 章节做得快而省，把资源集中到 hard 章节。

### ② 动态迭代深度（Adaptive Iteration）
Critic 不再固定「最多 2 轮」，而是输出 **覆盖度分数 0.0–1.0**：覆盖度 ≥ 0.8 立即 PASS（早停），否则按难度的轮次预算（simple 0 / medium 1 / hard 3）决定是否继续补充检索。简单章节快速通过，复杂章节深入挖掘。

### ③ 跨章节知识共享（Cross-Section Sharing）
新增 `shared_paper_pool`，章节按难度**分波执行**（simple → medium → hard）。后启动的波次能复用已完成章节检索到的论文：减少重复检索（省 Tavily 配额），并让 hard 章节利用 simple 章节的「侦察成果」。每个 Worker 收到的是共享池的**只读快照**。

### ④ Writer 三阶段生成（Draft → Consistency → Polish）
对标 ArchiDocGen 的 Outline→Content→Polish：
- **Stage 1 Draft**：每个章节并行生成草稿（单次 prompt 更短，告别超时）。
- **Stage 2 Consistency**：一个 **ConsistencyAgent** 审查所有草稿间的一致性（矛盾描述 / 同文不同述 / 引用编号），输出修正建议——PolishAgent 的直接对标。
- **Stage 3 Polish**：应用修正，添加概述 / 方法对比表 / 时间线 / 研究空白 / **全局去重编号**的参考文献。

### 新增 Agent

| Agent | 模型 | 触发时机 | 职责 |
|---|---|---|---|
| **CrossChecker**（新） | V4-Flash | hard 章节 Critic PASS 之后 | 交叉验证论文，标注分歧/共识/开放问题 |
| **ConsistencyAgent**（新） | V4-Pro | Writer Stage 2 | 审查所有章节草稿的跨章节一致性 |

### v1.1 架构

```mermaid
flowchart TD
    S([START]) --> BOOT["Bootstrap 解析种子"]
    BOOT --> PLAN["📋 Planner<br/>大纲 + 难度/类型标注"]
    PLAN --> W1{{"Wave 1: simple<br/>Send 并行"}}
    W1 --> POOL1["shared_paper_pool 更新"]
    POOL1 --> W2{{"Wave 2: medium<br/>Send 并行（带共享池）"}}
    W2 --> POOL2["shared_paper_pool 更新"]
    POOL2 --> W3{{"Wave 3: hard<br/>Send 并行（带共享池）"}}
    W3 --> SORT["🗂️ sort_sections<br/>全局去重编号 [n]"]
    SORT --> DRAFT{{"Stage 1: Draft<br/>各章节并行"}}
    DRAFT --> CONSIST["Stage 2: ConsistencyAgent"]
    CONSIST --> POLISH["Stage 3: Polish + 组装"]
    POLISH --> E([END])

    subgraph "Section Worker（按难度路由）"
        direction TB
        ENTRY["route_by_difficulty"] -->|simple| SP["Retriever→Reader(轻)→Finalize"]
        ENTRY -->|medium| MP["Retriever→Reader→Critic(≤1, 覆盖度驱动)→Finalize"]
        ENTRY -->|hard| HP["Retriever(top10)→Reader→Critic(≤3)→CrossChecker→Finalize"]
    end
```

### v1.0 vs v1.1 对比

| 维度 | v1.0 | v1.1 |
|---|---|---|
| 章节流程 | 全部相同 | 按难度走 simple/medium/hard 三条路径 |
| Critic 迭代 | 固定最多 2 轮 | 覆盖度分数驱动 + 难度感知上限（0/1/3） |
| 章节通信 | 完全独立并行 | 分波执行 + 共享论文池（省检索） |
| Writer | 单次大 prompt 生成整篇 | Draft（并行）→ Consistency → Polish |
| 引用编号 | 按章节局部 | 全局去重编号 |
| 一致性审核 | 无 | ConsistencyAgent（对标 PolishAgent） |

**向后兼容**：`--mode v1` 走原始单波单 Writer 流程（默认 `v1.1`）。

## Agent 设计决策

- **Planner**（`V4-Pro`）：分析种子标题/摘要/参考文献，生成 5–7 个章节，每章带 2–3 条面向 Semantic Scholar 的检索 query。用 function-calling 结构化输出保证 schema。
- **Retriever**：对每条 query 调 **Tavily** 检索（联网覆盖全面），结果按 `log(引用数) + 近年加权 + 有无摘要` 打分，**跨来源按标题去重**（同一篇论文的 blog / 项目页 / arXiv 视作一篇），每章保留 5–8 篇。补充轮会**钉住**已检索论文（保留 Reader 提取结果），仅用新论文竞争剩余名额。Semantic Scholar 仅在配置了 key 时作为元数据增强。
- **Reader**（`V4-Flash`）：批量（每 6 篇）从 abstract 提取 Problem / Method / Contribution / Limitation；无 abstract 的论文先用 Tavily 兜底补摘要，仍无则字段留空、Writer 回退到标题。
- **Critic**（`V4-Pro`）：判断章节覆盖度，PASS 或 NEED_MORE（带 1–3 条补充 query），最多 2 轮补充检索，到顶后强制接受当前覆盖。
- **Writer**（`V4-Pro`，8192 tokens）：按章节综合，输出含「方法对比表 / 研究时间线 / 研究空白 / 参考文献」的结构化报告，引用按 `[n]` 编号。

## 安装与运行

### 1. 环境（Conda 管 env，uv 管依赖）

```bash
conda create -n paperagent python=3.12 -y && conda activate paperagent
uv pip install -r requirements.txt   # 或 pip install -r requirements.txt
```

> 项目已在 `vb` 环境（Python 3.12，langgraph 1.2 / langchain-openai 1.3）下验证。

### 2. 配置 API Key

默认 key（SiliconFlow + Tavily）已内置于 `paper_agent/config.py`，**开箱即用、无需额外配置**。推荐用环境变量覆盖（尤其分享/部署前）：

```bash
export SILICONFLOW_API_KEY="sk-..."
export TAVILY_API_KEY="tvly-..."
# 可选：配了 Semantic Scholar key 才会用它做元数据/引用增强（不配也能跑，默认走 Tavily）
export SEMANTIC_SCHOLAR_API_KEY="..."
```

### 3. 运行

```bash
# CLI
python -m paper_agent.main --seed "ReAct Synergizing Reasoning and Acting in Language Models"
python -m paper_agent.main --seed "2210.03629" --output out.md --verbose

# 交互式 Rich Demo
python -m paper_agent.demo
```

参数：`--seed`（标题 / Semantic Scholar ID / arXiv 链接或 ID）、`--output`、`--verbose`、`--no-cache`、`--mode v1.1|v1`（编排模式，默认 `v1.1` 自适应；`v1` 走原始单波单 Writer 流程）。

报告默认写到 `output/`；所有外部 API 调用缓存到 `data/cache/`（离线可复现）。

## 测试

- `python -m paper_agent.main --seed "<种子论文>"` —— **真实联网端到端**：Tavily 检索 + SiliconFlow LLM 全流程真实运行，报告写到 `output/`。
- `python tests/offline_e2e.py` —— **离线端到端**：Tavily 用真实 fixture 论文替代（不联网、不消耗配额），LLM Agent 与 LangGraph 全流程真实运行，用于快速回归。

## 示例输出

以 **ReAct**（Yao et al., 2022）为种子论文、离线 fixture（S2 用真实论文 fixture，LLM/图真实运行）生成。
Planner 产出 7 个章节（Foundations / Tool-Augmented LMs / The ReAct Paradigm / Planning & Search /
Self-Reflection / Benchmarks / Open Challenges），每章 5 篇论文，Writer 综合 17813 字符报告。节选：

```markdown
# LLM-Based Reasoning-and-Acting Agents

The ReAct paradigm (Yao et al., 2022) crystallizes a powerful idea: interleaving verbal reasoning
traces with concrete actions that query external tools, then grounding subsequent reasoning on the
returned observations. This synergy reduces hallucination and improves decision-making compared to
pure chain-of-thought reasoning or acting alone. … ReAct sits at the intersection of several rapidly
evolving research threads. Foundational work on chain-of-thought prompting [1] showed that explicitly
writing out intermediate reasoning steps dramatically boosts LLM performance on complex tasks. …
Parallel efforts in tool use, exemplified by Toolformer [3], taught LMs to call external APIs … but
without the deliberative reasoning that decides when and why to invoke a tool. ReAct unifies these lines …

## 方法对比
| Method | Key Idea | Strength | Limitation |
|--------|----------|----------|------------|
| Chain-of-Thought [1] | Prompt with step-by-step reasoning exemplars | Simple, large gains on math/commonsense | Single-path brittleness; no external grounding |
| Self-Consistency [2] | Sample many CoT paths, pick most common answer | Reduces variance, improves accuracy | High inference cost; still no external tools |
| Toolformer [3] | Self-supervised learning to insert API calls | Tool use without human annotation | Fixed API set; no explicit reasoning for when to call |
| Tree of Thoughts [4] | Search over tree of intermediate thoughts (BFS/DFS) | Lookahead & backtracking, solves planning tasks | Computationally expensive |
| Reflexion [5] | Verbal feedback in episodic memory guides retries | Learns from mistakes without weight updates | Depends on feedback quality |
| ReAct (Yao et al., 2022) | Interleave reasoning traces with tool actions | Synergy reduces hallucination | Single-path; no built-in search/memory |
```

报告还含 `## 研究时间线`（按年份列出里程碑）、`## 研究空白与未来方向`、`## 参考文献`。
（完整报告由 `tests/offline_e2e.py` 生成到 `output/`，可重跑获取最新版本。）

## 工程约束达成情况

- ✅ 外部 API 调用缓存到 `data/cache/`（JSON，按请求哈希；失败结果不缓存）
- ✅ **Tavily 为主要检索后端**，单次运行硬上限 200 次真实调用（月配额 1000）
- ✅ Semantic Scholar 调用间隔 ≥ 1.5s（锁外节流，不阻塞并行 worker），429/5xx 指数退避重试（最多 5 次，支持 `Retry-After` 数字/日期两种格式），4xx 不重试；仅在有 key 时启用
- ✅ 论文无摘要时跳过 Reader、Writer 回退标题；LLM 结构化输出有重试 + 兜底，网络抖动自动重试
- ✅ `--verbose` / `--seed` / `--output` / `--no-cache` 参数支持

## 已知问题与局限

- **检索质量取决于 Tavily 网页结果**：Tavily 返回的是网页（arXiv 摘要页、博客、项目页等），不是结构化论文元数据，因此 `authors`/`citationCount` 常缺失、`year` 靠正则解析。配 `SEMANTIC_SCHOLAR_API_KEY` 可获得更准的作者/引用/参考文献（S2 作为增强，匿名池在某些网络下会 429）。
- 仅用网页摘要（+ tldr）做结构化提取，未读取论文全文。
- Reader/Critic/Writer 的质量受模型与 prompt 影响，偶有重复 query 或过度 NEED_MORE（已用 2 轮上限 + 强制 PASS 兜底）。
- `config.py` 内嵌了默认 API key 以便开箱即用；**分享/部署前请改用环境变量并轮换 key**。

## 未来方向

- 接入论文全文（PDF 解析，如 Mineru）提升 Reader 精度
- 引用图谱可视化（references/citations 构建网络）
- ~~Writer 按章节并行生成后合并~~（v1.1 已实现：Draft→Consistency→Polish 三阶段）
- 自适应分波策略可学习化（按检索结果动态决定波次划分，而非固定难度）
- 支持「强推理 vs 轻量」模型可配置切换（已预留 `config.ROLE_MODELS`）

## 项目结构

```
paper_agent/
├── agents/        # planner / retriever / reader / critic / writer / crosscheck / consistency
├── graph/         # state · main_graph(v1+v1.1+build_app) · section_subgraph(v1) · section_subgraph_v11 · writer_pipeline
├── tools/         # semantic_scholar · tavily_search · cache · llm
├── config.py      # 所有配置（key、模型、路径、限流、v1.1 编排旋钮）
├── main.py        # CLI 入口（--mode v1.1|v1）
└── demo.py        # Rich 交互式演示
tests/offline_e2e.py   # 离线端到端测试（Tavily 用 fixture，LLM/图真实运行；含 v1 烟雾测试）
```
