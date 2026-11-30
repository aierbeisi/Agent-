# -*- coding: utf-8 -*-
"""验证 2：重复消息处理（三层幂等）+ 失败语义 + 多轮等待。

主链路（追问→崩溃→重启→恢复→终答）已在 run_demo.py 验证过。
这个脚本补上任务里另一半要求："重复消息处理"。

六个验证点：
    A. 入口幂等：同 turn_id 提交 3 次 → 1 个 Run、1 次副作用
    B. 同 turn_id 不同内容 → CONFLICT，不允许覆盖
    C. 重启后恢复不重放副作用（已发过的短信不会再发一次）
    D. 模型调用失败 → Run 进入 failed 并记录原因
    E. 多轮等待：question → question → final，token 可多次生成但每次只能用一次
    F. 同一 token 重复使用 → ALREADY_USED

运行：
    python verify_idempotency.py
"""

from pathlib import Path

from llm_mock import MultiStageLLM, ScriptedLLM, final, question, tool_call
from loop import advance_loop, resume_and_continue
from runtime import Runtime
from tools_mock import ToolRegistry

DB = Path(__file__).with_name(".data") / "verify.db"

_results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    _results.append((name, ok, detail))
    print(f"  {'✅ PASS' if ok else '❌ FAIL'}  {name}")
    if detail:
        print(f"        {detail}")


def effect_count(rt: Runtime, run_id: str, tool: str) -> int:
    row = rt._conn.execute(
        "SELECT COUNT(*) c FROM tool_effects WHERE run_id=? AND tool_name=?",
        (run_id, tool),
    ).fetchone()
    return row["c"]


def fresh_runtime() -> Runtime:
    if DB.exists():
        DB.unlink()
    return Runtime(DB)


# ── A + B：入口幂等 ────────────────────────────────────────────
def test_ingress_idempotency():
    print("\n▶ A/B 入口幂等（同 turn_id 只办一次）")
    rt = fresh_runtime()
    reg = ToolRegistry()

    # 脚本：发短信（有副作用）→ 终答
    def make_llm():
        return MultiStageLLM(
            stage_1=[tool_call("c1", "patient.contact.send",
                               patient_id="p_001", message="请复测血压")],
            stage_3=[final("已发送复测提醒。")],
        )

    # 第 1 次：真正创建并跑完
    rid, outcome = rt.create_run("s_a", "提醒 p_001 复测血压", turn_id="turn_A")
    first = advance_loop(rt, rid, make_llm(), reg, verbose=False)
    check("首次提交 → CREATED 且完成",
          outcome == "CREATED" and first.status == "completed",
          f"outcome={outcome}, status={first.status}")

    # 第 2、3 次：重复提交
    outs = []
    for _ in range(2):
        rid_x, o = rt.create_run("s_a", "提醒 p_001 复测血压", turn_id="turn_A")
        outs.append((rid_x, o))

    check("重复提交 → REPLAYED 且复用同一 run_id",
          all(o == "REPLAYED" and r == rid for r, o in outs),
          f"outcomes={[o for _, o in outs]}")

    run_total = rt._conn.execute(
        "SELECT COUNT(*) c FROM runs WHERE session_id='s_a'").fetchone()["c"]
    check("只产生 1 个 Run", run_total == 1, f"runs={run_total}")
    check("只产生 1 次副作用", effect_count(rt, rid, "patient.contact.send") == 1,
          f"effects={effect_count(rt, rid, 'patient.contact.send')}")

    # B：同 turn_id 不同内容
    rid_c, o_c = rt.create_run("s_a", "换一个问题：查 p_002", turn_id="turn_A")
    check("同 turn_id 不同内容 → CONFLICT",
          o_c == "CONFLICT" and rid_c == "", f"outcome={o_c}")

    rt.close()


# ── C：重启后不重放副作用 ──────────────────────────────────────
def test_resume_no_side_effect_replay():
    print("\n▶ C 重启恢复不重放已执行副作用")
    rt = fresh_runtime()
    reg = ToolRegistry()

    rid, _ = rt.create_run("s_c", "提醒 p_001 复测血压，然后问要不要通知家属")
    llm1 = MultiStageLLM(
        stage_1=[tool_call("c1", "patient.contact.send",
                           patient_id="p_001", message="请复测血压")],
        stage_3=[question("是否同时通知家属？")],
    )
    r1 = advance_loop(rt, rid, llm1, reg, verbose=False)
    token = r1.resume_token
    check("step1 发短信 + step2 追问 → 挂起",
          r1.status == "waiting_human" and token is not None,
          f"status={r1.status}, step={r1.step_index}")
    check("崩溃前副作用 = 1 次",
          effect_count(rt, rid, "patient.contact.send") == 1)

    # 模拟进程重启：丢弃所有内存对象，只保留 SQLite
    rt.close()
    rt2 = Runtime(DB)
    reg2 = ToolRegistry()          # 全新的、内存里没有去重记录的工具注册表

    llm2 = MultiStageLLM(stage_3=[final("已发送复测提醒，未通知家属。")])
    r2 = resume_and_continue(rt2, token, "不用通知", llm2, reg2, verbose=False)

    check("恢复后完成",
          r2.status == "completed", f"status={r2.status}, answer={r2.answer}")
    check("重启恢复后副作用仍为 1 次（未重放）",
          effect_count(rt2, rid, "patient.contact.send") == 1,
          f"effects={effect_count(rt2, rid, 'patient.contact.send')}")

    # F：同一个 token 再用一次
    state, outcome = rt2.resume_with_token(token, "再试一次")
    check("同一 token 重复使用 → ALREADY_USED",
          state is None and outcome == "ALREADY_USED", f"outcome={outcome}")

    rt2.close()


# ── D：失败语义 ────────────────────────────────────────────────
def test_failure_semantics():
    print("\n▶ D 模型失败 → Run 进入 failed")
    rt = fresh_runtime()
    reg = ToolRegistry()

    rid, _ = rt.create_run("s_d", "查 p_001 血压")
    llm = ScriptedLLM([RuntimeError("upstream 503 service unavailable")])
    r = advance_loop(rt, rid, llm, reg, verbose=False)

    state = rt.get_state(rid)
    check("状态 = failed 且原因落库",
          r.status == "failed" and state.status == "failed" and state.error,
          f"status={state.status}, error={state.error}")

    # 失败态不可再推进
    r2 = advance_loop(rt, rid, ScriptedLLM([final("不该到这里")]), reg, verbose=False)
    check("failed 终态不可回退/再推进",
          r2.status == "failed", f"status={r2.status}")
    rt.close()


# ── E：多轮等待 ────────────────────────────────────────────────
def test_multi_round_waiting():
    print("\n▶ E 多轮等待（追问两次才给答案）")
    rt = fresh_runtime()
    reg = ToolRegistry()

    rid, _ = rt.create_run("s_e", "帮我安排随访")
    llm = MultiStageLLM(
        stage_1=[question("请问随访方式是电话还是门诊？")],
        # 第 2、3 条 user 消息进来时都走 stage_2
        stage_2=[question("请确认随访时间：上午还是下午？"),
                 final("已安排：门诊随访，上午。")],
    )

    r1 = advance_loop(rt, rid, llm, reg, verbose=False)
    check("第 1 次追问 → 挂起并给 token",
          r1.status == "waiting_human" and r1.resume_token, f"step={r1.step_index}")

    r2 = resume_and_continue(rt, r1.resume_token, "电话", llm, reg, verbose=False)
    check("补充后再次追问 → 仍是 waiting_human（多轮等待可行）",
          r2.status == "waiting_human" and r2.resume_token != r1.resume_token,
          f"step={r2.step_index}")

    r3 = resume_and_continue(rt, r2.resume_token, "上午", llm, reg, verbose=False)
    check("第二次补充后完成",
          r3.status == "completed" and r3.step_index == 3,
          f"status={r3.status}, step={r3.step_index}, answer={r3.answer}")

    rt.close()


def main():
    print("=" * 68)
    print("验证 2：重复消息处理 / 失败语义 / 多轮等待")
    print("=" * 68)

    test_ingress_idempotency()
    test_resume_no_side_effect_replay()
    test_failure_semantics()
    test_multi_round_waiting()

    passed = sum(1 for _, ok, _ in _results if ok)
    total = len(_results)
    print("\n" + "-" * 68)
    print(f"结果：{passed}/{total} 项通过")
    for name, ok, _ in _results:
        if not ok:
            print(f"  ❌ {name}")
    print("-" * 68)


if __name__ == "__main__":
    main()
