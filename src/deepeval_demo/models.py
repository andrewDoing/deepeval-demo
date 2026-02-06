from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: Any
    success: bool = True
    error: str | None = None


@dataclass
class AgentTurnResult:
    user_message: str
    assistant_message: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class AgentRunResult:
    turns: list[AgentTurnResult]
    final_response: str
    memory: dict[str, Any]