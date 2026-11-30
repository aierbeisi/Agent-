# -*- coding: utf-8 -*-
"""决策 Loop：把 Runtime + 模型 + 工具 串成一个完整循环。

核心循环（while 驱动，模型只发指令，Runtime 执行）：

    while Run.status == running:
        1. 组装 Context Snapshot（messages + tool specs）
        2. 调模型决策 → ModelDecision
        3. 分类处理：
           - final       → Run.completed，返回回答
           - question    → Run.waiting_human，生成 resume_token，暂停
           - tool_calls  → Runtime 执行工具（带幂等），结果回填 messages，继续下一轮

设计要点：
    - 循环的方向盘在 Runtime 手里：模型只说要干什么，不执行任何代码
    - 每 Step 结束必须落 checkpoint，确保跨进程恢复不丢状态
    - 工具执行结果必须带 tool_call_id 回填，否则模型不知道这是谁的观察
    - 异常不穿透 Loop：工具失败 → 结构化错误 → 回填 → 模型有机会调整
"""

import json
import traceback
from typing import Any, Callable

from llm_mock import ModelDecision
from runtime import Runtime, RunState
from tools_mock import ToolRegistry, dumps


class LoopResult:
    """Loop 执行结果（终态）。"""

    def __init__(
        self,
        status: str,        # completed / waiting_human / failed / max_steps
        run_id: str,
        answer: str | None = None,
        resume_token: str | None = None,
        question: str | None = None,
        step_index: int = 0,
        error: str | None = None,
        trace: list[dict] | None = None,
    ):
        self.status = status
        self.run_id = run_id
        self.answer = answer
        self.resume_token = resume_token
        self.question = question
        self.step_index = step_index
        self.error = error
        self.trace = trace or []

    def __repr__(self):
        return f"LoopResult(status={self.status}, run_id={self.run_id}, step={self.step_index})"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "run_id": self.run_id,
            "answer": self.answer,
            "resume_token": self.resume_token,
            "question": self.question,
            "step_index": self.step_index,
            "trace": self.trace,
        }


def advance_loop(
    runtime: Runtime,
    run_id: str,
    llm,
    registry: ToolRegistry,
    max_steps: int = 10,
    verbose: bool = True,
    on_kill: Callable | None = None,
) -> LoopResult:
    """从当前 checkpoint 开始推进 Run，直到进入终态或挂起。

    这是整个系统的核心循环。一次调用要么：
        - 把 Run 推到 completed → 返回完成态
        - 推到 waiting_human → 返回挂起态（携带 resume_token）
        - 推到 failed → 返回失败态

    on_kill：可选钩子。在每步开始前调用，用于"模拟崩溃"实验
        （比如 exp3 那样在第 N 步副作用落库后、checkpoint 提交前 kill）。
    """
    state = runtime.get_state(run_id)
    if state is None:
        return LoopResult("failed", run_id, error="Run 不存在")

    if state.status in ("completed", "failed", "cancelled", "expired"):
        return LoopResult(state.status, run_id, answer=state.result, step_index=state.step_index)

    if state.status == "waiting_human":
        return LoopResult(
            "waiting_human", run_id,
            resume_token=state.resume_token,
            question=state.waiting_reason,
            step_index=state.step_index,
        )

    if state.status not in ("running", "queued"):
        return LoopResult("failed", run_id, error=f"未知状态：{state.status}")

    # 确保是 running
    if state.status == "queued":
        runtime.transition_to_running(run_id)
        state.status = "running"

    messages = list(state.messages)
    tool_specs = registry.spec()
    step_index = state.step_index
    trace: list[dict] = []

    if verbose:
        print(f"\n▶ [{run_id}] 开始推进，当前 checkpoint step_index={step_index}")

    while state.status == "running" and step_index < max_steps:
        step = step_index + 1

        # ── step 1: 调模型 ────────────────────────────────────
        if verbose:
            print(f"  🧠 第 {step} 轮：把 {len(messages)} 条消息 + {len(tool_specs)} 个工具交给模型")

        try:
            decision = llm.chat(messages, tools=tool_specs, step=step)
        except Exception as exc:
            err = f"模型调用失败：{type(exc).__name__}: {exc}"
            if verbose:
                print(f"  ❌ {err}")
            trace.append({"step": step, "error": err})
            runtime.transition_to_failed(run_id, err)
            return LoopResult("failed", run_id, step_index=step_index, trace=trace)

        trace.append({"step": step, "decision": decision.summary() if hasattr(decision, "summary") else decision.kind})

        # ── step 2: 分类处理 ──────────────────────────────────

        # 出口 A：最终回答
        if decision.kind == "final":
            messages.append({"role": "assistant", "content": decision.text})
            runtime.save_step(run_id, step,
                              {"kind": "final", "text": decision.text},
                              [],
                              messages)
            runtime.transition_to_completed(run_id, decision.text)
            if verbose:
                print(f"  ✅ 模型给出终答，Run 完成")
            return LoopResult("completed", run_id,
                              answer=decision.text,
                              step_index=step, trace=trace)

        # 出口 B：追问，挂起等用户补充
        if decision.kind == "question":
            messages.append({"role": "assistant", "content": decision.text})
            runtime.save_step(run_id, step,
                              {"kind": "question", "text": decision.text},
                              [],
                              messages)
            token = runtime.transition_to_waiting_human(run_id, decision.text)
            if verbose:
                print(f"  ❓ 模型追问，Run 挂起等补充。resume_token={token}")
            return LoopResult("waiting_human", run_id,
                              resume_token=token,
                              question=decision.text,
                              step_index=step, trace=trace)

        # 出口 C：请求执行工具
        if decision.kind == "tool_calls":
            observations: list[dict] = []

            for call_idx, call in enumerate(decision.tool_calls):
                op_id = f"{run_id}:{step}:{call.id}"

                # 幂等：先查是否已有结果（崩溃恢复时不重放）
                cached = runtime.get_tool_effect(op_id)
                if cached is not None:
                    obs = cached
                    if verbose:
                        print(f"  ↺ {call.name} 复用已有结果（不重放副作用）")
                    observations.append({
                        "tool": call.name, "reused": True,
                        "operation_id": op_id, "result": obs,
                    })
                else:
                    # 执行
                    if verbose:
                        print(f"  ⚙️ 执行工具 {call.name}({dumps(call.args)})")
                    obs = registry.execute(call.name, call.args, operation_id=op_id)

                    # 副作用台账落库
                    runtime.record_tool_effect(
                        run_id, step, op_id, call.name, call.args, obs
                    )

                    observations.append({
                        "tool": call.name, "reused": False,
                        "operation_id": op_id, "result": obs,
                    })
                    if verbose:
                        print(f"     → {dumps(obs)}")

                # 结果回填 messages（必须带 call.id 对齐）
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": json.dumps(obs, ensure_ascii=False),
                })

            # 💥 崩溃模拟点：如果设置了 on_kill，副作用已落库但 checkpoint 还没提交
            if on_kill:
                on_kill(run_id, step)

            # checkpoint 落盘
            runtime.save_step(
                run_id, step,
                {
                    "kind": "tool_calls",
                    "calls": [
                        {"id": c.id, "name": c.name, "args": c.args}
                        for c in decision.tool_calls
                    ],
                },
                observations,
                messages,
            )
            step_index = step

            # 保持 running，继续下一轮
            continue

        # 未知 kind
        err = f"未知的模型决策 kind：{decision.kind}"
        runtime.transition_to_failed(run_id, err)
        return LoopResult("failed", run_id, error=err, step_index=step_index, trace=trace)

    # 循环退出但没完成 → max_steps
    err = f"达到最大步数 {max_steps}，强制停止"
    runtime.transition_to_failed(run_id, err)
    if verbose:
        print(f"  ⚠️ {err}")
    return LoopResult("max_steps", run_id, error=err, step_index=step_index, trace=trace)


def resume_and_continue(
    runtime: Runtime,
    resume_token: str,
    human_input: str,
    llm,
    registry: ToolRegistry,
    max_steps: int = 10,
    verbose: bool = True,
) -> LoopResult:
    """用 resume_token + 用户补充输入 恢复 Run 并继续推进。

    这是"追问→等待→补充→继续决策"链路里最关键的一步。
    """
    state, outcome = runtime.resume_with_token(resume_token, human_input)
    if state is None:
        return LoopResult("failed", "",
                          error=f"resume 失败：{outcome}")

    if verbose:
        print(f"\n🔑 resume_token={resume_token}, 补充输入=\"{human_input}\"")

    # 恢复后继续推进
    return advance_loop(
        runtime, state.run_id, llm, registry,
        max_steps=max_steps, verbose=verbose,
    )
