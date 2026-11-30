# agent-runtime-lab

用假模型 + 假工具，验证 Agent 执行内核的两件事：

1. **链路**：追问 → 工具调用 → 人工等待 → 结果回填 → 继续决策
2. **可靠性**：服务重启后能否从检查点恢复，且不重复执行副作用

不依赖 LangChain / LangGraph / Dify，也没有真实大模型调用。全部用可编程假模型驱动，所以每个场景都可复现、可断言。

***

## 快速开始

```bash
cd agent-runtime-lab
pip install -r requirements.txt
```

三个入口：

```bash
# 1. 主链路：追问 → 挂起 → 服务崩溃 → 重启 → 恢复 → 继续决策 → 终答
#    真实起 HTTP 服务、真实 kill 进程、真实重启
python run_demo.py

# 2. 同上，但不起服务，纯进程内跑（更快，适合改代码后回归）
python run_demo.py --in-process

# 3. 幂等 / 失败语义 / 多轮等待（15 项断言）
python verify_idempotency.py
```

也可以手动起服务自己 curl：

```bash
python server.py        # http://127.0.0.1:8000 ，接口文档见 /docs
```

***

## 文件结构

| 文件                      | 职责            | 关键内容                                                               |
| ----------------------- | ------------- | ------------------------------------------------------------------ |
| `llm_mock.py`           | 可编程假模型        | `ModelDecision` 三种出口；`ScriptedLLM`（按脚本逐条吐）、`MultiStageLLM`（按消息阶段吐） |
| `tools_mock.py`         | 假工具 + 工具网关    | 工具契约（description 给模型看，schema 给服务端校验）；统一结果信封；`operation_id` 幂等      |
| `runtime.py`            | Run 状态机 + 持久化 | 六张表；checkpoint 落盘；`resume_token` 生成与一次性消费；三层幂等                     |
| `loop.py`               | 决策 Loop       | `advance_loop()` 核心循环；`resume_and_continue()` 带补充输入恢复              |
| `server.py`             | HTTP 壳        | REST 接口 + `/debug/kill` 崩溃模拟                                       |
| `run_demo.py`           | 编排脚本          | 子进程管理 + 跨进程重启演示                                                    |
| `verify_idempotency.py` | 断言脚本          | 幂等 / 失败 / 多轮等待 15 项检查                                              |

数据落在 `.data/runtime.db`（演示用）和 `.data/verify.db`（验证脚本用），删掉即可重置。

***

## 核心设计

### 三层结构

```
loop.py      单轮怎么推进       决策 Loop / 三出口 / 工具结果回填
runtime.py   任务怎么跨轮存活    Run 状态机 / checkpoint / resume / 幂等
*_mock.py    模型和工具长什么样  假模型脚本 + 工具契约
```

### Run 状态机

```
queued → running ──┬─→ completed
                   ├─→ failed
                   └─→ waiting_human ──(resume_token + 补充输入)──→ running
```

`waiting_human` 是一等状态：进程不阻塞、不轮询，直接落库退出。重启后靠 `resume_token` 找回。

### 三种退出条件

| 模型决策         | Loop 行为                          | Run 终态          |
| ------------ | -------------------------------- | --------------- |
| `final`      | 追加 assistant 消息，停止               | `completed`     |
| `question`   | 追加 assistant 消息，生成 resume\_token | `waiting_human` |
| `tool_calls` | 执行工具、结果带 `tool_call_id` 回填、继续下一轮 | 继续 `running`    |

超过 `max_steps` 或模型/工具抛不可恢复错误 → `failed`。

### 三层幂等

| 层级 | 键                                               | 解决的问题                             |
| -- | ----------------------------------------------- | --------------------------------- |
| 入口 | `turn_id` + 内容指纹                                | 前端重试导致的重复提交；同键不同内容返回 `CONFLICT`   |
| 恢复 | `resume_token`（一次性）                             | 同一个恢复请求重复投递；二次使用返回 `ALREADY_USED` |
| 工具 | `operation_id = {run_id}:{step}:{tool_call_id}` | 崩溃重放导致副作用重复执行                     |

`operation_id` 是**确定性派生**的，所以崩溃重放时能算出同一个值，台账才对得上。幂等靠 SQLite 里的 `tool_effects` 台账，不是内存缓存——`verify_idempotency.py` 里专门用全新的 `ToolRegistry()` 恢复来证明这一点。

### 关键约束

- 模型只发意图，不执行代码；执行权始终在服务端
- 工具失败返回结构化错误信封 `{"ok": false, "error": {...}}`，不抛异常穿透 Loop
- 恢复时复用台账里的结果，绝不重跑已执行的工具
- 每 Step 边界提交 checkpoint，状态先落库后对外可见

***

## HTTP 接口

| 方法   | 路径                     | 说明                                          |
| ---- | ---------------------- | ------------------------------------------- |
| POST | `/scripts`             | 注册假模型脚本（stage\_1/2/3 三段）                    |
| GET  | `/scripts`             | 列出已注册脚本                                     |
| POST | `/runs`                | 创建 Run 并推进，返回 `completed` 或 `waiting_human` |
| POST | `/resumes`             | `resume_token` + `human_input` 恢复           |
| GET  | `/runs`                | 列表，支持 `status` / `session_id` 过滤            |
| GET  | `/runs/{run_id}`       | 单条详情，含完整 messages                           |
| GET  | `/runs/{run_id}/steps` | 每步决策与工具结果（可观测性）                             |
| POST | `/debug/kill`          | 进程自杀，模拟崩溃                                   |
| GET  | `/health`              | 健康检查                                        |

创建 Run：

```bash
curl -X POST http://127.0.0.1:8000/runs \
  -H "Content-Type: application/json" \
  -d '{"script_id":"demo_full","session_id":"s1","user_input":"患者 p_001 上次就诊是什么时候？"}'
```

返回 `waiting_human` 时带 `resume_token`，拿它恢复：

```bash
curl -X POST http://127.0.0.1:8000/resumes \
  -H "Content-Type: application/json" \
  -d '{"resume_token":"<上一步返回的>","human_input":"门诊"}'
```

***

## 验证结果

`python run_demo.py` 的完整链路：

```
POST /runs            → waiting_human, 拿到 resume_token
kill 进程             → SQLite 里 status/step_index/messages 完好
重启新进程            → 读同一份 SQLite
POST /resumes         → 拼入补充输入 → 调工具 → 终答 → completed
再次 POST /resumes    → 409，token 已消费
```

`python verify_idempotency.py`：15/15 通过

- 同 turn\_id 提交 3 次 → 1 个 Run、1 次副作用；不同内容 → CONFLICT
- 重启后恢复，副作用仍为 1 次（不重放）
- 同一 token 二次使用 → ALREADY\_USED
- 模型异常 → failed 且原因落库，失败态不可回退
- 追问两次才给答案（question → question → final）

***

## 已知简化（不适用于生产）

- 假模型按脚本/阶段返回，不是真实推理；`MultiStageLLM` 靠"有几条 user 消息、有没有 tool 消息"判断阶段，真实场景应由 Run 元数据记录 `script_id`
- `server.py` 的 `/resumes` 用默认脚本重建模型，没按 Run 存脚本 ID
- SQLite 单连接 + `check_same_thread=False`，只够单进程演示
- 只有 `waiting_human` 走通；`waiting_tool` / `waiting_approval` 状态已在状态机里留位但未实现
- 无鉴权、无限流、无 TTL 过期回收

这些是有意留白的，因为它们属于选型阶段要对比的部分：框架能不能把 Run 语义、检查点存储、幂等控制交还给我们。

***

## 下一步

用这套 HTTP 协议当横评尺子，同一批用例跑 LangGraph（重点看 interrupt / resume / checkpointer）、Dify、Coze Studio：

- `waiting_human` 对应它们的什么原语？能不能等价替换？
- checkpoint 能不能导出、换存储？
- `operation_id` 这种工具级幂等能不能插进去？
- 等待 7 天后恢复、期间上下文已变，各方案怎么做、代价多少？
