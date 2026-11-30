# -*- coding: utf-8 -*-
"""Runtime 核心：Run 状态机 + SQLite Checkpoint + Resume。

职责：
    - Run 生命周期（created → queued → running → waiting → completed/failed）
    - 每 Step 边界持久化（checkpoint）
    - 进入 waiting_human 时生成 resume_token 并落库
    - 跨进程重启后：resume_token + human_input → 加载 checkpoint → 拼入补充输入 → 继续决策
    - 幂等：三层（入口 turn_id / Run / 工具 operation_id）
    - 工具副作用不重放

状态机：
    created → queued → running
                         ├─ waiting_human      （等用户补充）
                         ├─ waiting_tool       （等异步工具回调，本次验证不深拆）
                         ├─ waiting_approval   （等审批，本次验证不深拆）
                         ↓ resume（带 human_input）
                       running → completed / failed / cancelled / expired
"""

import hashlib
import json
import secrets
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# 默认数据库路径（server 和脚本共用同一份 SQLite）
DEFAULT_DB = Path(__file__).with_name(".data") / "runtime.db"


# ── SQLite Schema ─────────────────────────────────────────────────────────
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
    run_id          TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    user_input      TEXT NOT NULL,
    status          TEXT NOT NULL,          -- created/queued/running/waiting_human/completed/failed/cancelled/expired
    step_index      INTEGER NOT NULL DEFAULT 0,  -- 已完成的 checkpoint 游标
    messages        TEXT NOT NULL,          -- JSON：可续跑的最小消息序列
    result          TEXT,                   -- 最终回答（completed 时有）
    error           TEXT,                   -- 失败原因（failed 时有）
    resume_token    TEXT,                   -- 等待时生成的恢复令牌
    waiting_reason  TEXT,                   -- 等待原因：模型追问原文
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS steps(
    run_id          TEXT NOT NULL,
    step_index      INTEGER NOT NULL,
    decision        TEXT NOT NULL,          -- JSON：该 step 的模型决策
    observations    TEXT NOT NULL,          -- JSON：该 step 的工具执行结果列表
    PRIMARY KEY(run_id, step_index)
);

CREATE TABLE IF NOT EXISTS tool_effects(
    operation_id    TEXT PRIMARY KEY,        -- 幂等主键：不允许重复的副作用
    run_id          TEXT NOT NULL,
    step_index      INTEGER NOT NULL,
    tool_name       TEXT NOT NULL,
    args            TEXT NOT NULL,
    result          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resumes(
    resume_token    TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    used            INTEGER NOT NULL DEFAULT 0,  -- 0=未消费 1=已消费（一次性）
    human_input     TEXT,
    resumed_at      TEXT
);

CREATE TABLE IF NOT EXISTS ingress(
    turn_id         TEXT PRIMARY KEY,        -- 入口幂等键
    session_id      TEXT NOT NULL,
    fingerprint     TEXT NOT NULL,           -- 同 turn_id 不同内容必须冲突
    run_id          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
"""


# ── 数据类 ──────────────────────────────────────────────────────────────
@dataclass
class RunState:
    """Run 的最小可续跑状态（Checkpoint 就是这个的 JSON 序列化）。"""

    run_id: str
    session_id: str
    status: str
    step_index: int
    messages: list[dict]
    resume_token: str | None = None
    waiting_reason: str | None = None
    result: str | None = None
    error: str | None = None


# ── 工具函数 ────────────────────────────────────────────────────────────
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _new_run_id() -> str:
    return "run_" + uuid.uuid4().hex[:10]


def _new_resume_token() -> str:
    return secrets.token_urlsafe(16)


# ── Runtime ────────────────────────────────────────────────────────────
class Runtime:
    """Run 生命周期管理器。"""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ── 连接管理 ──────────────────────────────────────────────
    def close(self):
        self._conn.close()

    def _row_to_state(self, row: sqlite3.Row) -> RunState:
        return RunState(
            run_id=row["run_id"],
            session_id=row["session_id"],
            status=row["status"],
            step_index=row["step_index"],
            messages=json.loads(row["messages"]),
            resume_token=row["resume_token"],
            waiting_reason=row["waiting_reason"],
            result=row["result"],
            error=row["error"],
        )

    # ── Run 创建（含入口幂等检查）───────────────────────────────
    def create_run(
        self,
        session_id: str,
        user_input: str,
        turn_id: str | None = None,
    ) -> tuple[str, str]:
        """创建新 Run。返回 (run_id, outcome)。

        outcome ∈ CREATED / REPLAYED / CONFLICT
        """
        if turn_id:
            existing = self._conn.execute(
                "SELECT * FROM ingress WHERE turn_id=?", (turn_id,)
            ).fetchone()
            if existing:
                fp = _fingerprint(user_input)
                if existing["fingerprint"] != fp:
                    return "", "CONFLICT"
                return existing["run_id"], "REPLAYED"

        run_id = _new_run_id()
        messages = [{"role": "user", "content": user_input}]
        now = _now()
        self._conn.execute(
            """INSERT INTO runs
               (run_id, session_id, user_input, status, step_index, messages, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (run_id, session_id, user_input, "queued", 0,
             json.dumps(messages, ensure_ascii=False), now, now),
        )
        if turn_id:
            self._conn.execute(
                "INSERT INTO ingress(turn_id, session_id, fingerprint, run_id) VALUES (?,?,?,?)",
                (turn_id, session_id, _fingerprint(user_input), run_id),
            )
        self._conn.commit()
        return run_id, "CREATED"

    # ── 状态读取 ──────────────────────────────────────────────
    def get_state(self, run_id: str) -> RunState | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return self._row_to_state(row) if row else None

    def list_runs(self, session_id: str | None = None, status: str | None = None) -> list[RunState]:
        sql = "SELECT * FROM runs WHERE 1=1"
        params: list = []
        if session_id:
            sql += " AND session_id=?"
            params.append(session_id)
        if status:
            sql += " AND status=?"
            params.append(status)
        sql += " ORDER BY created_at DESC"
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_state(r) for r in rows]

    # ── Step 持久化 ────────────────────────────────────────────
    def save_step(
        self,
        run_id: str,
        step_index: int,
        decision: dict,
        observations: list[dict],
        messages: list[dict],
    ):
        """保存一个 checkpoint（Step 边界）。"""
        now = _now()
        self._conn.execute(
            """UPDATE runs SET step_index=?, messages=?, updated_at=? WHERE run_id=?""",
            (step_index, json.dumps(messages, ensure_ascii=False), now, run_id),
        )
        self._conn.execute(
            """INSERT OR REPLACE INTO steps(run_id, step_index, decision, observations)
               VALUES (?,?,?,?)""",
            (run_id, step_index,
             json.dumps(decision, ensure_ascii=False),
             json.dumps(observations, ensure_ascii=False)),
        )
        self._conn.commit()

    def record_tool_effect(
        self,
        run_id: str,
        step_index: int,
        operation_id: str,
        tool_name: str,
        args: dict,
        result: dict,
    ) -> bool:
        """落一条工具副作用台账。返回 True 表示新记录，False 表示已存在（不重放）。"""
        existing = self._conn.execute(
            "SELECT operation_id FROM tool_effects WHERE operation_id=?", (operation_id,)
        ).fetchone()
        if existing:
            return False
        self._conn.execute(
            """INSERT INTO tool_effects(operation_id, run_id, step_index, tool_name, args, result)
               VALUES (?,?,?,?,?,?)""",
            (operation_id, run_id, step_index, tool_name,
             json.dumps(args, ensure_ascii=False),
             json.dumps(result, ensure_ascii=False)),
        )
        self._conn.commit()
        return True

    def get_tool_effect(self, operation_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM tool_effects WHERE operation_id=?", (operation_id,)
        ).fetchone()
        if not row:
            return None
        return json.loads(row["result"])

    # ── 状态转移 ──────────────────────────────────────────────
    def _transition(self, run_id: str, new_status: str, **kwargs):
        now = _now()
        fields = ["status", "updated_at"]
        values: list[Any] = [new_status, now]

        if new_status == "running":
            fields.append("resume_token")
            fields.append("waiting_reason")
            values.append(None)
            values.append(None)

        for k, v in kwargs.items():
            if k == "resume_token":
                fields.append("resume_token")
                values.append(v)
            elif k == "waiting_reason":
                fields.append("waiting_reason")
                values.append(v)
            elif k == "result":
                fields.append("result")
                values.append(v)
            elif k == "error":
                fields.append("error")
                values.append(v)

        placeholders = ",".join(f"{f}=?" for f in fields)
        self._conn.execute(
            f"UPDATE runs SET {placeholders} WHERE run_id=?",
            values + [run_id],
        )
        self._conn.commit()

    def transition_to_running(self, run_id: str):
        self._transition(run_id, "running")

    def transition_to_waiting_human(self, run_id: str, question: str) -> str:
        """进入等待人工补充状态，生成 resume_token 并落库。"""
        token = _new_resume_token()
        self._transition(run_id, "waiting_human",
                         resume_token=token, waiting_reason=question)
        self._conn.execute(
            "INSERT INTO resumes(resume_token, run_id) VALUES (?,?)",
            (token, run_id),
        )
        self._conn.commit()
        return token

    def transition_to_completed(self, run_id: str, result: str):
        self._transition(run_id, "completed", result=result)

    def transition_to_failed(self, run_id: str, error: str):
        self._transition(run_id, "failed", error=error)

    # ── Resume：用 token + human_input 恢复 ──────────────────────
    def resume_with_token(self, resume_token: str, human_input: str) -> tuple[RunState | None, str]:
        """恢复一个 waiting_human 的 Run。

        返回 (RunState or None, outcome)
        outcome ∈ RESUMED / ALREADY_USED / NOT_FOUND
        """
        row = self._conn.execute(
            "SELECT * FROM resumes WHERE resume_token=?", (resume_token,)
        ).fetchone()
        if not row:
            return None, "NOT_FOUND"
        if row["used"]:
            return None, "ALREADY_USED"

        run_id = row["run_id"]
        state = self.get_state(run_id)
        if not state:
            return None, "NOT_FOUND"

        # 标记 token 已消费（一次性）
        self._conn.execute(
            "UPDATE resumes SET used=1, human_input=?, resumed_at=? WHERE resume_token=?",
            (human_input, _now(), resume_token),
        )

        # 关键！把用户补充输入拼回 messages
        state.messages.append({"role": "user", "content": human_input})

        # 转回 running
        self._conn.execute(
            """UPDATE runs SET messages=?, status='running', resume_token=NULL,
               waiting_reason=NULL, updated_at=? WHERE run_id=?""",
            (json.dumps(state.messages, ensure_ascii=False), _now(), run_id),
        )
        self._conn.commit()

        state.status = "running"
        state.resume_token = None
        state.waiting_reason = None
        return state, "RESUMED"

    # ── 调试：找所有未完成的 Run ────────────────────────────────
    def find_unfinished_runs(self) -> list[RunState]:
        rows = self._conn.execute(
            "SELECT * FROM runs WHERE status IN ('queued','running','waiting_human') ORDER BY created_at"
        ).fetchall()
        return [self._row_to_state(r) for r in rows]
