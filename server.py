# -*- coding: utf-8 -*-
"""FastAPI 服务：把 Runtime + Loop 暴露成 HTTP 接口。

核心接口：
    POST /scripts          # 上传一个假模型脚本（告诉服务"这次跑的时候模型该说什么"）
    POST /runs             # 创建 Run，立即跑，返回结果（可能是 completed 或 waiting_human）
    POST /resumes          # 用 resume_token + human_input 恢复 waiting_human 的 Run
    GET  /runs/{run_id}    # 查询 Run 状态
    GET  /runs             # 列出所有 Run
    POST /debug/kill       # 让服务进程自杀（模拟崩溃）

为什么要 /scripts：
    不同的验证场景需要不同的假模型脚本。比如：
        - 完整链路场景脚本：question → tool_call → final
        - 幂等场景脚本：直接 final
        - 多轮等待场景：question → question → tool_call → final
    我们不想把脚本硬编码在 server 里，而是让外部编排脚本（run_demo.py）
    先 POST 一个脚本配置，再 POST /runs 时引用它。
"""

import json
import os
import signal
import sys
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from llm_mock import (
    MultiStageLLM,
    ScriptedLLM,
    final,
    question,
    tool_call as make_tool_call,
)
from loop import LoopResult, advance_loop, resume_and_continue
from runtime import Runtime
from tools_mock import ToolRegistry

# ── 全局实例 ────────────────────────────────────────────────────────────
runtime = Runtime()
registry = ToolRegistry()

# 脚本管理：script_id → 可调用的 LLM 实例
_scripts: dict[str, Any] = {}


# ── FastAPI App ────────────────────────────────────────────────────────
app = FastAPI(title="Agent Runtime Lab", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ────────────────────────────────────────────
class ScriptItem(BaseModel):
    """脚本片段：描述模型在某阶段应该返回什么。

    kind:
        final       → {"kind": "final", "text": "..."}
        question    → {"kind": "question", "text": "..."}
        tool_calls  → {"kind": "tool_calls", "calls": [{"id": "c1", "name": "xxx", "args": {...}}]}
    """
    kind: str
    text: str | None = None
    calls: list[dict] | None = None


class ScriptCreate(BaseModel):
    script_id: str
    stage_1: list[ScriptItem] = Field(default_factory=list)
    stage_2: list[ScriptItem] = Field(default_factory=list)
    stage_3: list[ScriptItem] = Field(default_factory=list)


class RunCreate(BaseModel):
    script_id: str | None = None    # 引用预设脚本；不传则用默认脚本
    session_id: str = "demo-session"
    turn_id: str | None = None      # 入口幂等键（可选）
    user_input: str
    max_steps: int = 10


class ResumeCreate(BaseModel):
    resume_token: str
    human_input: str
    max_steps: int = 10


class RunResponse(BaseModel):
    run_id: str
    status: str
    answer: str | None = None
    question: str | None = None
    resume_token: str | None = None
    step_index: int = 0
    error: str | None = None
    trace: list[dict] = Field(default_factory=list)


# ── 脚本构造 ──────────────────────────────────────────────────────────
def _build_decision(item: dict):
    """把 JSON 描述的脚本片段转成 ModelDecision。"""
    kind = item["kind"]
    if kind == "final":
        return final(item.get("text", ""))
    if kind == "question":
        return question(item.get("text", ""))
    if kind == "tool_calls":
        calls = item.get("calls", [])
        first = calls[0] if calls else {"id": "c_default", "name": "noop", "args": {}}
        return make_tool_call(first["id"], first["name"], **first.get("args", {}))
    raise ValueError(f"未知 kind: {kind}")


def _build_llm(script_id: str | None = None):
    """根据 script_id 构建对应的假模型。"""
    if script_id and script_id in _scripts:
        return _scripts[script_id]

    # 默认脚本：一个能跑通完整链路的例子
    return MultiStageLLM(
        stage_1=[question("请问您指的是门诊还是住院记录？")],
        stage_2=[make_tool_call("c1", "patient.visits.query",
                                patient_id="p_001", visit_type="outpatient")],
        stage_3=[final("p_001 最近一次门诊：2026-11-22 上午，心内科，诊断高血压2级。")],
    )


# ── 路由 ──────────────────────────────────────────────────────────────
@app.post("/scripts")
def create_script(item: ScriptCreate):
    """注册一个假模型脚本。"""
    llm = MultiStageLLM(
        stage_1=[_build_decision(i.model_dump()) for i in item.stage_1],
        stage_2=[_build_decision(i.model_dump()) for i in item.stage_2],
        stage_3=[_build_decision(i.model_dump()) for i in item.stage_3],
    )
    _scripts[item.script_id] = llm
    return {"script_id": item.script_id, "stages": [len(s) for s in [item.stage_1, item.stage_2, item.stage_3]]}


@app.get("/scripts")
def list_scripts():
    """列出所有已注册的脚本。"""
    return list(_scripts.keys())


@app.post("/runs", response_model=RunResponse)
def create_run(body: RunCreate):
    """创建 Run 并立即推进（一次到底或挂起）。"""
    run_id, outcome = runtime.create_run(
        session_id=body.session_id,
        user_input=body.user_input,
        turn_id=body.turn_id,
    )

    if outcome == "CONFLICT":
        raise HTTPException(status_code=409, detail="同 turn_id 对应不同内容（CONFLICT）")
    if outcome == "REPLAYED":
        state = runtime.get_state(run_id)
        return RunResponse(
            run_id=run_id,
            status="REPLAYED",
            answer=state.result if state else None,
            step_index=state.step_index if state else 0,
        )

    llm = _build_llm(body.script_id)
    result = advance_loop(
        runtime, run_id, llm, registry,
        max_steps=body.max_steps, verbose=False,
    )
    return _result_to_response(result)


@app.post("/resumes", response_model=RunResponse)
def resume_run(body: ResumeCreate):
    """用 resume_token + human_input 恢复 waiting_human 的 Run。"""
    # 先校验 token 是否有效
    state, outcome = runtime.resume_with_token(body.resume_token, body.human_input)
    if state is None:
        if outcome == "ALREADY_USED":
            raise HTTPException(status_code=409, detail="resume_token 已被消费（一次性）")
        if outcome == "NOT_FOUND":
            raise HTTPException(status_code=404, detail="resume_token 不存在")
        raise HTTPException(status_code=400, detail=f"resume 失败：{outcome}")

    # token 有效，构建 LLM 并继续推进
    llm = _build_llm()
    result = advance_loop(
        runtime, state.run_id, llm, registry,
        max_steps=body.max_steps, verbose=False,
    )
    return _result_to_response(result)


@app.get("/runs")
def list_runs(status: str | None = None, session_id: str | None = None):
    states = runtime.list_runs(session_id=session_id, status=status)
    return [
        {
            "run_id": s.run_id,
            "session_id": s.session_id,
            "status": s.status,
            "step_index": s.step_index,
            "resume_token": s.resume_token,
            "waiting_reason": s.waiting_reason,
            "result": s.result,
        }
        for s in states
    ]


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    state = runtime.get_state(run_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Run 不存在")
    return {
        "run_id": state.run_id,
        "session_id": state.session_id,
        "status": state.status,
        "step_index": state.step_index,
        "resume_token": state.resume_token,
        "waiting_reason": state.waiting_reason,
        "messages": state.messages,
        "result": state.result,
        "error": state.error,
    }


@app.get("/runs/{run_id}/steps")
def get_run_steps(run_id: str):
    """查看每个 Step 的决策和工具执行结果（可观测性）。"""
    state = runtime.get_state(run_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Run 不存在")
    rows = runtime._conn.execute(
        "SELECT * FROM steps WHERE run_id=? ORDER BY step_index", (run_id,)
    ).fetchall()
    return [
        {
            "step_index": r["step_index"],
            "decision": json.loads(r["decision"]),
            "observations": json.loads(r["observations"]),
        }
        for r in rows
    ]


@app.post("/debug/kill")
def debug_kill():
    """让服务进程自杀（模拟崩溃）。

    设计：先正常返回 200，然后延迟 500ms 再 kill，
    保证 HTTP 响应能完整发出去，不会让客户端读到半断的连接。
    """
    import threading

    def _do_kill():
        time.sleep(0.5)
        # 先 commit 让 SQLite checkpoint 落盘
        try:
            runtime._conn.commit()
            runtime._conn.close()
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=_do_kill, daemon=True).start()
    return {"killed": True}


@app.get("/")
def index():
    """根路径：给人看的入口索引（服务本身是纯 API，没有页面）。"""
    return {
        "service": "agent-runtime-lab",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "POST /scripts": "注册假模型脚本（stage_1 / stage_2 / stage_3）",
            "GET /scripts": "列出已注册脚本",
            "POST /runs": "创建 Run 并推进，返回 completed 或 waiting_human",
            "POST /resumes": "resume_token + human_input 恢复挂起的 Run",
            "GET /runs": "Run 列表，支持 status / session_id 过滤",
            "GET /runs/{run_id}": "单条 Run 详情（含 messages）",
            "GET /runs/{run_id}/steps": "每步决策与工具结果",
            "POST /debug/kill": "让进程自杀，模拟崩溃",
        },
    }


@app.get("/health")
def health():
    return {"ok": True, "scripts": list(_scripts.keys())}


# ── 辅助 ──────────────────────────────────────────────────────────────
def _result_to_response(result: LoopResult) -> RunResponse:
    return RunResponse(
        run_id=result.run_id,
        status=result.status,
        answer=result.answer,
        question=result.question,
        resume_token=result.resume_token,
        step_index=result.step_index,
        error=getattr(result, "error", None),
        trace=result.trace,
    )


# ── 启动入口 ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
