from deepeval.test_case import LLMTestCase, ToolCall


TOOL_USE_CASES = [
    LLMTestCase(
        name="tool_status",
        input="Can you check status for order A100?",
        expected_tools=[
            ToolCall(name="get_order_status", input_parameters={"order_id": "A100"})
        ],
        additional_metadata={
            "description": "Status prompt should call get_order_status with exact order id.",
            "expected_args": {"order_id": "A100"},
        },
    ),
    LLMTestCase(
        name="tool_cancel",
        input="Cancel order A101 because I changed my mind.",
        expected_tools=[
            ToolCall(name="cancel_order", input_parameters={"order_id": "A101"})
        ],
        additional_metadata={
            "description": "Cancellation prompt should call cancel_order.",
            "expected_args": {"order_id": "A101"},
        },
    ),
    LLMTestCase(
        name="tool_policy",
        input="Tell me the refund policy.",
        expected_tools=[
            ToolCall(name="lookup_policy", input_parameters={"topic": "refunds"})
        ],
        additional_metadata={
            "description": "Refund question should call lookup_policy with refunds topic.",
            "expected_args": {"topic": "refunds"},
        },
    ),
    LLMTestCase(
        name="tool_none",
        input="Hello there",
        expected_tools=[],
        additional_metadata={
            "description": "General greeting should not call tools.",
            "expected_args": {},
        },
    ),
]
