from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from deepeval_demo.models import ToolCallRecord


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arguments: dict[str, str]


_INITIAL_ORDERS = {
    "A100": {"status": "shipped", "eta": "2026-02-10", "can_cancel": False},
    "A101": {"status": "processing", "eta": "2026-02-12", "can_cancel": True},
    "A102": {"status": "delivered", "eta": "2026-02-01", "can_cancel": False},
}

_POLICIES = {
    "returns": "Returns are accepted within 30 days if items are unused.",
    "refunds": "Refunds are processed in 5 to 7 business days after approval.",
    "cancellations": "Orders can be canceled within 30 minutes unless already shipped.",
    "shipping": "Standard shipping takes 3 to 5 business days.",
}


TOOL_SPECS = {
    "get_order_status": ToolSpec(
        name="get_order_status",
        description="Get order shipping status and ETA by order id",
        arguments={"order_id": "string"},
    ),
    "cancel_order": ToolSpec(
        name="cancel_order",
        description="Attempt to cancel an order",
        arguments={"order_id": "string", "reason": "string"},
    ),
    "lookup_policy": ToolSpec(
        name="lookup_policy",
        description="Lookup a store policy by topic",
        arguments={"topic": "string"},
    ),
    "web_search": ToolSpec(
        name="web_search",
        description="Search public web results for broad queries",
        arguments={"query": "string"},
    ),
}


class ToolExecutor:
    def __init__(self) -> None:
        self._orders = deepcopy(_INITIAL_ORDERS)

    def run(self, name: str, arguments: dict[str, str]) -> ToolCallRecord:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return ToolCallRecord(
                name=name,
                arguments=arguments,
                result=None,
                success=False,
                error=f"Unknown tool: {name}",
            )
        try:
            result = handler(arguments)
            return ToolCallRecord(name=name, arguments=arguments, result=result)
        except Exception as exc:  # pragma: no cover - defensive catch
            return ToolCallRecord(
                name=name,
                arguments=arguments,
                result=None,
                success=False,
                error=str(exc),
            )

    def _tool_get_order_status(self, arguments: dict[str, str]) -> dict[str, str | bool]:
        order_id = arguments.get("order_id", "").upper().strip()
        if order_id not in self._orders:
            return {"found": False, "message": f"Order {order_id} was not found."}
        return {"found": True, "order_id": order_id, **self._orders[order_id]}

    def _tool_cancel_order(self, arguments: dict[str, str]) -> dict[str, str | bool]:
        order_id = arguments.get("order_id", "").upper().strip()
        reason = arguments.get("reason", "user requested")
        if order_id not in self._orders:
            return {"canceled": False, "message": f"Order {order_id} was not found."}
        order = self._orders[order_id]
        if not order["can_cancel"]:
            return {
                "canceled": False,
                "order_id": order_id,
                "message": f"Order {order_id} cannot be canceled because it is {order['status']}",
            }
        order["status"] = "canceled"
        order["can_cancel"] = False
        return {
            "canceled": True,
            "order_id": order_id,
            "reason": reason,
            "message": f"Order {order_id} canceled.",
        }

    def _tool_lookup_policy(self, arguments: dict[str, str]) -> dict[str, str]:
        topic = arguments.get("topic", "").lower().strip()
        if topic not in _POLICIES:
            return {"topic": topic, "policy": "No exact policy found."}
        return {"topic": topic, "policy": _POLICIES[topic]}

    def _tool_web_search(self, arguments: dict[str, str]) -> dict[str, str]:
        query = arguments.get("query", "")
        return {"query": query, "summary": "Mock search: no live web calls in this demo."}