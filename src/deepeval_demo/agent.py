from __future__ import annotations

import re

from deepeval_demo.models import AgentRunResult, AgentTurnResult
from deepeval_demo.retriever import LexicalRetriever
from deepeval_demo.tools import ToolExecutor


_ORDER_ID_PATTERN = re.compile(r"\bA\d{3}\b", re.IGNORECASE)


class DemoAgent:
    def __init__(self) -> None:
        self.tools = ToolExecutor()
        self.retriever = LexicalRetriever()
        self.memory: dict[str, str] = {}

    def run_multiturn(self, turns: list[str]) -> AgentRunResult:
        results: list[AgentTurnResult] = []
        for message in turns:
            result = self.run_turn(message)
            results.append(result)
        final_response = results[-1].assistant_message if results else ""
        return AgentRunResult(turns=results, final_response=final_response, memory=dict(self.memory))

    def run_turn(self, user_message: str) -> AgentTurnResult:
        normalized = user_message.lower()
        tool_calls = []

        order_id = self._extract_order_id(user_message)
        if order_id:
            self.memory["last_order_id"] = order_id

        retrieved = self.retriever.retrieve(user_message, k=3)
        retrieved_ids = [chunk.chunk_id for chunk in retrieved]

        if "status" in normalized and (order_id or self.memory.get("last_order_id")):
            target_order = order_id or self.memory["last_order_id"]
            call = self.tools.run("get_order_status", {"order_id": target_order})
            tool_calls.append(call)
            response = self._render_status(call.result)
            return AgentTurnResult(user_message, response, tool_calls, retrieved_ids)

        if "cancel" in normalized and (order_id or self.memory.get("last_order_id")):
            target_order = order_id or self.memory["last_order_id"]
            call = self.tools.run(
                "cancel_order",
                {"order_id": target_order, "reason": "Requested by user"},
            )
            tool_calls.append(call)
            response = str(call.result.get("message", "Cancellation attempted."))
            return AgentTurnResult(user_message, response, tool_calls, retrieved_ids)

        if any(word in normalized for word in ["policy", "refund", "return", "shipping"]):
            topic = self._policy_topic(normalized)
            call = self.tools.run("lookup_policy", {"topic": topic})
            tool_calls.append(call)
            policy = str(call.result.get("policy", "No policy available."))
            self.memory["last_policy"] = policy
            response = policy
            return AgentTurnResult(user_message, response, tool_calls, retrieved_ids)

        if "summarize" in normalized and self.memory.get("last_policy"):
            policy = self.memory["last_policy"]
            response = f"Summary: {policy}"
            return AgentTurnResult(user_message, response, tool_calls, retrieved_ids)

        if "search" in normalized or "latest" in normalized:
            call = self.tools.run("web_search", {"query": user_message})
            tool_calls.append(call)
            response = str(call.result.get("summary", "No search summary."))
            return AgentTurnResult(user_message, response, tool_calls, retrieved_ids)

        if retrieved:
            response = f"Based on docs: {retrieved[0].text}"
        else:
            response = "I do not have enough context."
        return AgentTurnResult(user_message, response, tool_calls, retrieved_ids)

    @staticmethod
    def _extract_order_id(text: str) -> str | None:
        match = _ORDER_ID_PATTERN.search(text)
        if not match:
            return None
        return match.group(0).upper()

    @staticmethod
    def _policy_topic(normalized_user_message: str) -> str:
        if "refund" in normalized_user_message:
            return "refunds"
        if "cancel" in normalized_user_message:
            return "cancellations"
        if "shipping" in normalized_user_message:
            return "shipping"
        return "returns"

    @staticmethod
    def _render_status(status_result: dict[str, object]) -> str:
        if not status_result.get("found"):
            return str(status_result.get("message", "Order not found."))
        return (
            f"Order {status_result['order_id']} is {status_result['status']} "
            f"with ETA {status_result['eta']}."
        )