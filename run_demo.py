# -*- coding: utf-8 -*-
"""编排脚本：跨进程重启恢复的完整演示。

链路：
    1. 启动 server（子进程）
    2. 注册假模型脚本（question → tool_call → final）
    3. POST /runs → 模型追问，Run 挂起 waiting_human，拿到 resume_token
    4. POST /debug/kill → 服务崩溃
    5. 等 1 秒 → 启动新 server（读同一份 SQLite）
    6. POST /resumes → 用 resume_token + 补充输入恢复 → 继续查资料 → 给出终答
    7. 验证：Run 状态 = completed，回答正确

运行：
    pip install -r requirements.txt
    python run_demo.py

不依赖任何第三方 HTTP 库——只用 Python 标准库 subprocess + urllib。
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
SERVER_PORT = 8000

# 项目根目录
ROOT = Path(__file__).parent


# ── HTTP 工具 ──────────────────────────────────────────────────────
def _req(method: str, path: str, body: dict | None = None, timeout: int = 10) -> dict:
    data = json.dumps(body).encode("utf-8") if body else None
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body_text = e.read().decode("utf-8", errors="replace") if e.fp else ""
        raise RuntimeError(f"HTTP {e.code} {method} {path}: {body_text}")
    except Exception as e:
        raise RuntimeError(f"{method} {path} 失败: {e}")


def _wait_for_server(timeout: int = 15) -> bool:
    """轮询 /health 直到 server 起来。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            _req("GET", "/health", timeout=2)
            return True
        except Exception:
            time.sleep(0.3)
    return False


# ── Server 进程管理 ──────────────────────────────────────────────
class Server:
    def __init__(self, port: int = SERVER_PORT):
        self.port = port
        self.proc: subprocess.Popen | None = None

    def start(self):
        if self.proc and self.proc.poll() is None:
            print("  ⚠️ Server 已在运行")
            return
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py")],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if not _wait_for_server():
            raise RuntimeError("Server 启动超时")
        print(f"  ✅ Server 已启动 (pid={self.proc.pid})")

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self.proc = None
        print("  💀 Server 进程已终止")

    def is_alive(self) -> bool:
        if not self.proc:
            return False
        return self.proc.poll() is None


# ── 打印辅助 ──────────────────────────────────────────────────────
def _p(label: str, result=None, indent: int = 2):
    prefix = " " * indent
    print(f"{prefix}{label}")
    if result is not None:
        text = json.dumps(result, ensure_ascii=False, indent=indent + 2)
        print(text)


# ── 核心演示 ──────────────────────────────────────────────────────
def demo_full_pipeline():
    print("=" * 72)
    print("🚀 跨进程恢复完整演示：追问 → 等待 → 崩溃 → 重启 → 补充 → 继续")
    print("=" * 72)

    server = Server()

    try:
        # ── 步骤 1：启动 Server ──────────────────────────────────
        print("\n📦 步骤 1：启动 Server")
        server.start()

        # ── 步骤 2：注册假模型脚本 ──────────────────────────────
        print("\n📜 步骤 2：注册多阶段假模型脚本")
        print("  脚本逻辑：")
        print("    stage_1 → 追问'请问是门诊还是住院？'")
        print("    stage_2 → 带补充输入回来 → 调 patient.visits.query")
        print("    stage_3 → 已有工具结果 → 给出终答")

        script = {
            "script_id": "demo_full",
            "stage_1": [{"kind": "question", "text": "请问您指的是门诊还是住院记录？"}],
            "stage_2": [
                {"kind": "tool_calls", "calls": [
                    {"id": "c1", "name": "patient.visits.query",
                     "args": {"patient_id": "p_001", "visit_type": "outpatient"}}
                ]}
            ],
            "stage_3": [
                {"kind": "final", "text": "p_001 最近一次门诊：2026-11-22 上午，心内科，诊断高血压2级，建议复诊。"}
            ],
        }
        _req("POST", "/scripts", script)
        print("  ✅ 脚本已注册")

        # ── 步骤 3：创建 Run → 模型追问，Run 挂起 ────────────────
        print("\n💬 步骤 3：POST /runs → 模型追问，Run 挂起")
        create_body = {
            "script_id": "demo_full",
            "session_id": "demo-session-1",
            "user_input": "患者 p_001 上次就诊是什么时候？",
        }
        result = _req("POST", "/runs", create_body)
        _p("返回:", result)

        assert result["status"] == "waiting_human", f"期望 waiting_human，实际 {result['status']}"
        run_id = result["run_id"]
        resume_token = result["resume_token"]
        question = result["question"]
        print(f"\n  ✅ Run 挂起：")
        print(f"     run_id      = {run_id}")
        print(f"     resume_token= {resume_token}")
        print(f"     追问内容    = '{question}'")

        # 查一下 Run 状态
        state = _req("GET", f"/runs/{run_id}")
        print(f"\n  📋 Run 落库状态:")
        print(f"     status       = {state['status']}")
        print(f"     step_index   = {state['step_index']}")
        print(f"     messages 数  = {len(state['messages'])}")
        print(f"     resume_token = {state['resume_token']}")

        # ── 步骤 4：让服务崩溃 ──────────────────────────────────
        print("\n💥 步骤 4：直接 kill Server 进程（模拟崩溃）")
        server.kill()
        time.sleep(0.5)  # 等 SQLite flush
        print("  ✅ 服务已崩溃退出")

        # 验证：用另一个进程的 Python 直接查 SQLite，确认 checkpoint 完好
        print("\n🔍 步骤 4.5：直接查 SQLite → 确认 checkpoint 完好")
        import sqlite3
        db_path = ROOT / ".data" / "runtime.db"
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT run_id, status, step_index, resume_token, messages FROM runs WHERE run_id=?", (run_id,)).fetchone()
        conn.close()
        print(f"     SQLite: run_id={row[0]}, status={row[1]}, step_index={row[2]}")
        print(f"     resume_token={row[3]}")
        msgs = json.loads(row[4])
        print(f"     messages 序列({len(msgs)}条):")
        for i, m in enumerate(msgs, 1):
            content = m["content"] if "content" in m else ""
            if len(content) > 50:
                content = content[:50] + "..."
            print(f"       {i}. {m['role']}: {content}")

        # ── 步骤 5：重启 Server ─────────────────────────────────
        print("\n🔄 步骤 5：启动新 Server 进程（读同一份 SQLite）")
        server.proc = None  # 清掉旧进程引用
        server.start()

        # ── 步骤 6：用 resume_token + 补充输入恢复 ───────────────
        print("\n🔑 步骤 6：POST /resumes → resume_token + human_input")
        print(f"  resume_token = {resume_token}")
        print(f"  human_input  = '门诊'")

        # 注意：resumes 接口目前没有 script_id 参数，会用默认脚本
        # 我们需要先确保默认脚本和刚才注册的 demo_full 一致
        # 更干净的做法是让 resumes 也带 script_id，这里先临时重新注册
        _req("POST", "/scripts", script)

        resume_body = {
            "resume_token": resume_token,
            "human_input": "门诊",
        }
        result = _req("POST", "/resumes", resume_body)
        _p("返回:", result)

        assert result["status"] == "completed", f"期望 completed，实际 {result['status']}"
        answer = result["answer"]
        print(f"\n  ✅ Run 恢复并完成！")
        print(f"     最终回答: {answer}")
        print(f"     step_index: {result['step_index']}")

        # ── 步骤 7：最终验证 ────────────────────────────────────
        print("\n✅ 步骤 7：最终验证")
        state = _req("GET", f"/runs/{run_id}")
        print(f"  Run.status       = {state['status']}  (期望 completed)")
        print(f"  Run.step_index   = {state['step_index']}  (期望 3)")
        print(f"  Run.result       = {state['result'][:60]}...")

        # 查看 steps 历史
        steps = _req("GET", f"/runs/{run_id}/steps")
        print(f"\n  📋 完整 Step 历史 ({len(steps)} 步):")
        for s in steps:
            d = s["decision"]
            kind = d.get("kind", "?")
            if kind == "tool_calls":
                names = [c["name"] for c in d.get("calls", [])]
                print(f"    step {s['step_index']}: {kind} → {', '.join(names)}")
            else:
                print(f"    step {s['step_index']}: {kind}")

        # 验证 resume_token 一次性消费
        print(f"\n  🔐 验证 resume_token 一次性消费:")
        try:
            _req("POST", "/resumes", {"resume_token": resume_token, "human_input": "再次尝试"})
            print("    ❌ token 还能使用（BUG！）")
        except RuntimeError as e:
            print(f"    ✅ token 已失效（{e}）")

        print("\n" + "=" * 72)
        print("🎉 演示通过！完整链路验证成功：")
        print("   追问 → 挂起 → checkpoint 落库 → 服务崩溃 → 重启 → resume_token 恢复 → 继续决策 → 终答")
        print("=" * 72)

    finally:
        server.kill()


# ── 快速脚本演示（不启 HTTP 服务）────────────────────────────────
def demo_in_process():
    """纯进程内演示：不用 HTTP，直接调 Runtime + Loop。

    验证同一套逻辑能跑，只是崩溃模拟是手动 raise SystemExit 然后重新 import。
    """
    print("\n" + "=" * 72)
    print("🧪 进程内演示（不启 Server，直接调 Runtime + Loop）")
    print("=" * 72)

    # 清空旧 DB
    db = ROOT / ".data" / "runtime.db"
    if db.exists():
        db.unlink()

    from llm_mock import MultiStageLLM, question, tool_call, final
    from loop import advance_loop, resume_and_continue
    from runtime import Runtime
    from tools_mock import ToolRegistry

    rt = Runtime()
    reg = ToolRegistry()

    llm = MultiStageLLM(
        stage_1=[question("请问是门诊还是住院？")],
        stage_2=[tool_call("c1", "patient.visits.query", patient_id="p_001", visit_type="outpatient")],
        stage_3=[final("p_001 最近一次门诊：2026-11-22 上午，心内科。")],
    )

    # 创建 Run
    rid, outcome = rt.create_run("s_inproc", "查 p_001 上次就诊")
    print(f"\n创建 Run: {rid} ({outcome})")

    # 推进 → 模型追问
    res = advance_loop(rt, rid, llm, reg, verbose=True)
    print(f"\n→ 首次推进: status={res.status}, resume_token={res.resume_token}")
    assert res.status == "waiting_human"
    token = res.resume_token

    # 模拟：Runtime 对象被销毁（进程重启），然后重建
    del rt
    del reg
    del llm

    print("\n💥 进程崩溃，Runtime 对象销毁……")
    time.sleep(0.5)

    # "新进程"启动 → Runtime 从 SQLite 重建
    rt2 = Runtime()
    reg2 = ToolRegistry()
    llm2 = MultiStageLLM(
        stage_1=[question("请问是门诊还是住院？")],
        stage_2=[tool_call("c1", "patient.visits.query", patient_id="p_001", visit_type="outpatient")],
        stage_3=[final("p_001 最近一次门诊：2026-11-22 上午，心内科。")],
    )

    print("🔄 新进程 Runtime 重建完成")

    # 用 token 恢复
    res2 = resume_and_continue(
        rt2, token, "门诊", llm2, reg2, verbose=True,
    )
    print(f"\n→ 恢复并继续: status={res2.status}")
    assert res2.status == "completed"
    print(f"   最终回答: {res2.answer}")

    rt2.close()
    print("\n✅ 进程内演示通过")


# ── 入口 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-process", action="store_true",
                        help="只跑进程内演示（不启 HTTP 服务）")
    args = parser.parse_args()

    if args.in_process:
        demo_in_process()
    else:
        demo_full_pipeline()
