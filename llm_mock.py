# -*- coding: utf-8 -*-
"""可编程假模型（Mock LLM）。

Runtime 验证不需要真实模型——真实模型贵、慢、还不稳定。
这里的假模型完全按脚本吐结果，想让它在第几步说什么就说什么，
于是"追问→补充→继续决策"、"死循环"、"非法输出"这些场景才可复现。

设计要点：
    - 模型只返回结构化意图，不执行任何代码
    - 三种出口：final（最终回答）/ question（追问）/ tool_calls（要调工具）
    - 多阶段脚本：第一次进来吐 question，带补充输入回来吐 tool_call 或 final
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """模型提出的一次工具调用请求（只是请求，执行权在 Runtime）。"""

    id: str
    name: str
    args: dict = field(default_factory=dict)


@dataclass
class ModelDecision:
    """统一后的模型输出，只有三种合法形态。

    kind:
        final       —— 最终回答，Loop 结束
        question    —— 追问用户，Loop 挂起等补充
        tool_calls  —— 请求服务端执行工具
    """

    kind: str
    text: str = ""
    tool_calls: list = field(default_factory=list)


def final(text: str) -> ModelDecision:
    return ModelDecision(kind="final", text=text)


def question(text: str) -> ModelDecision:
    return ModelDecision(kind="question", text=text)


def tool_call(call_id: str, name: str, **args) -> ModelDecision:
    return ModelDecision(kind="tool_calls", tool_calls=[ToolCall(call_id, name, args)])


class ScriptedLLM:
    """按脚本逐条吐结果的假模型。

    脚本可以是 ModelDecision，也可以是 Exception（模拟超时/限流/上游挂了）。
    脚本用尽还被调用 → 抛出 RuntimeError（本身就是要暴露的 bug）。
    """

    def __init__(self, script: list, name: str = "mock-llm"):
        self.name = name
        self.script = list(script)
        self.call_count = 0

    def chat(self, messages: list, tools: list | None = None, step: int = 1) -> ModelDecision:
        self.call_count += 1
        if not self.script:
            raise RuntimeError(f"[{self.name}] 脚本已用尽，但 Loop 仍在请求模型")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class MultiStageLLM:
    """多阶段脚本模型——验证"等待用户补充后继续决策"的核心工具。

    和 ScriptedLLM 的区别：
        - 第一次进来（messages 里只有原始 user_input）→ 按 stage_1 脚本吐
        - 带补充输入回来（messages 里有两条 user 消息）→ 按 stage_2 脚本吐
        - 之后（messages 里已经有 tool 结果了）→ 按 stage_3 脚本吐

    这样才能精确模拟：追问 → 补充 → 查资料 → 最终回答 的完整链路。
    """

    def __init__(
        self,
        stage_1: list | ModelDecision | None = None,   # 首轮：只有原始用户输入
        stage_2: list | ModelDecision | None = None,   # 带补充输入回来
        stage_3: list | ModelDecision | None = None,   # 已有工具结果
        name: str = "multi-stage-llm",
    ):
        self.name = name
        self._stages = [
            self._normalize(stage_1 or []),
            self._normalize(stage_2 or []),
            self._normalize(stage_3 or []),
        ]
        self.call_count = 0

    @staticmethod
    def _normalize(s) -> list:
        if s is None:
            return []
        if isinstance(s, ModelDecision):
            return [s]
        return list(s)

    def _pick_stage(self, messages: list) -> int:
        """根据 messages 内容推断当前是第几阶段。

        判断规则（简单够用）：
            - messages 只有 1 条 user → stage 1
            - messages 有 2+ 条 user 且没有 tool 消息 → stage 2（用户补了信息）
            - messages 里已有 tool 消息 → stage 3（已进入工具调用轮）
        """
        user_msgs = [m for m in messages if m.get("role") == "user"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]

        if tool_msgs:
            return 2  # stage_3（索引 2）
        if len(user_msgs) >= 2:
            return 1  # stage_2（索引 1）
        return 0  # stage_1（索引 0）

    def chat(self, messages: list, tools: list | None = None, step: int = 1) -> ModelDecision:
        self.call_count += 1
        stage_idx = self._pick_stage(messages)
        script = self._stages[stage_idx]

        if not script:
            raise RuntimeError(
                f"[{self.name}] 第 {stage_idx + 1} 阶段脚本为空，但 Loop 在请求模型"
            )

        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
