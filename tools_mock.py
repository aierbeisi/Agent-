# -*- coding: utf-8 -*-
"""假工具 + 极简工具注册表。

设计要点：
    1. 工具对外暴露的是"契约"（name / description / inputSchema / risk / 是否幂等），
       description 是写给模型看的，Schema 是给 Runtime 校验用的。
    2. 执行结果永远返回统一信封，绝不抛异常穿透 Loop：
           {"ok": true,  "data": ...}
           {"ok": false, "error": {"code": "...", "message": "..."}}
    3. 有副作用的工具按 operation_id 去重：同一个动作重复送达，也只做一次。
"""

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

# 共享线程池：只为了给工具加"超时"
_EXECUTOR = ThreadPoolExecutor(max_workers=4)

# ── 模拟业务数据（真实系统里这是外部服务，不是 Runtime 本身）─────────────────
PATIENT_DB = {
    "p_001": {
        "name": "张某某",
        "visits": [
            {"date": "2026-11-22", "type": "outpatient", "diagnosis": "高血压2级", "department": "心内科"},
            {"date": "2026-10-08", "type": "inpatient", "diagnosis": "急性上呼吸道感染", "department": "呼吸科"},
        ],
        "bp": {"sbp": 132, "dbp": 86, "at": "2026-11-20 08:30"},
    },
    "p_002": {
        "name": "李某某",
        "visits": [
            {"date": "2026-11-15", "type": "outpatient", "diagnosis": "糖尿病", "department": "内分泌科"},
        ],
        "bp": {"sbp": 118, "dbp": 74, "at": "2026-11-21 09:10"},
    },
}

TOOL_SPECS = [
    {
        "name": "patient.visits.query",
        "description": "查询患者就诊记录（门诊或住院）。只读。患者不存在时返回错误。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string", "description": "患者编号，如 p_001"},
                "visit_type": {"type": "string", "enum": ["outpatient", "inpatient"], "description": "就诊类型"},
            },
            "required": ["patient_id"],
        },
        "risk": "low",
        "idempotent": True,
        "requires_approval": False,
        "timeout_ms": 800,
    },
    {
        "name": "patient.facts.query",
        "description": "查询患者某类事实数据（如最近一次血压）。只读。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "fact_key": {"type": "string", "enum": ["bp"]},
            },
            "required": ["patient_id"],
        },
        "risk": "low",
        "idempotent": True,
        "requires_approval": False,
        "timeout_ms": 800,
    },
    {
        "name": "patient.contact.send",
        "description": "给患者发送一条通知短信。有副作用！必须带 operation_id 去重，同一 operation_id 只会真正发送一次。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "message": {"type": "string", "description": "短信正文"},
            },
            "required": ["patient_id", "message"],
        },
        "risk": "high",
        "idempotent": False,  # 业务本身不幂等，靠 operation_id 去重
        "requires_approval": True,
        "timeout_ms": 800,
    },
]


class ToolError(Exception):
    """业务侧可知的错误——可转成结构化错误返回给模型，不需要炸掉 Loop。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _err(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


class ToolRegistry:
    """工具注册表 + 执行器。

    operation_id：调用方给的"动作身份"。
        同一个 operation_id 第二次进来，直接返回第一次的结果，不重复执行。
        这就是"请求可以重复送，动作不能重复做"的最小实现。
    """

    def __init__(self):
        self._spec_map = {s["name"]: s for s in TOOL_SPECS}
        self.effects: list[dict] = []   # 真实副作用记录，实验里用来断言"只做了一次"
        self._done: dict[str, dict] = {}   # operation_id → 结果（进程内去重）

    # ── 给模型看的工具清单（只暴露必要字段）─────────────────────────
    def spec(self) -> list:
        return [
            {
                "name": s["name"],
                "description": s["description"],
                "inputSchema": s["inputSchema"],
            }
            for s in TOOL_SPECS
        ]

    # ── 给 Runtime 看的完整契约 ────────────────────────────────
    def get_spec(self, name: str) -> dict | None:
        return self._spec_map.get(name)

    # ── 核心：执行 ──────────────────────────────────────────────
    def execute(self, name: str, args: dict, operation_id: str | None = None) -> dict:
        spec = self._spec_map.get(name)
        if spec is None:
            return _err("UNKNOWN_TOOL", f"未注册的工具：{name}")

        # 1. 参数校验（最小版：只检查必填项）
        missing = [k for k in spec["inputSchema"].get("required", []) if k not in args]
        if missing:
            return _err("INVALID_ARGS", f"缺少必填参数：{missing}")

        # 2. 幂等：同一个 operation_id 直接复用结果
        if operation_id and operation_id in self._done:
            return self._done[operation_id]

        # 3. 真正执行
        try:
            future = _EXECUTOR.submit(self._dispatch, name, args, operation_id)
            data = future.result(timeout=spec["timeout_ms"] / 1000)
            result = {"ok": True, "data": data}
        except FutureTimeout:
            return _err("TIMEOUT", f"工具 {name} 超过 {spec['timeout_ms']}ms 未返回")
        except ToolError as exc:
            return _err(exc.code, exc.message)
        except Exception as exc:
            return _err("TOOL_ERROR", f"{type(exc).__name__}: {exc}")

        if operation_id:
            self._done[operation_id] = result
        return result

    # ── 内部派发 ──────────────────────────────────────────────
    def _dispatch(self, name: str, args: dict, operation_id: str | None):
        if name == "patient.visits.query":
            return self._query_visits(args)
        if name == "patient.facts.query":
            return self._query_facts(args)
        if name == "patient.contact.send":
            return self._send_contact(args, operation_id)
        raise ToolError("UNKNOWN_TOOL", f"未注册的工具：{name}")

    # ── 各工具实现 ──────────────────────────────────────────────
    @staticmethod
    def _query_visits(args: dict) -> list:
        pid = args["patient_id"]
        vtype = args.get("visit_type")
        if pid not in PATIENT_DB:
            raise ToolError("NOT_FOUND", f"患者 {pid} 不存在")
        visits = PATIENT_DB[pid]["visits"]
        if vtype:
            visits = [v for v in visits if v["type"] == vtype]
        return visits

    @staticmethod
    def _query_facts(args: dict) -> dict:
        pid = args["patient_id"]
        if pid not in PATIENT_DB:
            raise ToolError("NOT_FOUND", f"患者 {pid} 不存在")
        key = args.get("fact_key", "bp")
        if key not in PATIENT_DB[pid]:
            raise ToolError("UNSUPPORTED_FACT", f"暂不支持的事实类型：{key}")
        return PATIENT_DB[pid][key]

    def _send_contact(self, args: dict, operation_id: str | None) -> dict:
        pid = args["patient_id"]
        if pid not in PATIENT_DB:
            raise ToolError("NOT_FOUND", f"患者 {pid} 不存在")
        effect = {
            "operation_id": operation_id,
            "tool": "patient.contact.send",
            "patient_id": pid,
            "message": args.get("message", ""),
        }
        self.effects.append(effect)
        return {"sent": True, "effect_no": len(self.effects), "to": pid}


def dumps(obj) -> str:
    """紧凑打印，不转义中文。"""
    return json.dumps(obj, ensure_ascii=False)
