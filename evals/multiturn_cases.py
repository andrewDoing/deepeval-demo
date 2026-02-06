from deepeval.test_case import ConversationalTestCase, Turn


MULTITURN_CASES = [
    ConversationalTestCase(
        name="mt_status_memory",
        scenario="Agent should remember the order ID and fetch status on follow-up.",
        turns=[
            Turn(role="user", content="Remember that my order is A101."),
            Turn(role="user", content="What is the status?"),
        ],
        additional_metadata={
            "expected_phrases": ["Order A101 is processing", "ETA"],
            "expected_tool_sequence": ["get_order_status"],
        },
    ),
    ConversationalTestCase(
        name="mt_cancel_followup",
        scenario="Agent should use remembered order ID for cancellation attempt.",
        turns=[
            Turn(role="user", content="My order ID is A100."),
            Turn(role="user", content="Please cancel it."),
        ],
        additional_metadata={
            "expected_phrases": ["cannot be canceled", "A100"],
            "expected_tool_sequence": ["cancel_order"],
        },
    ),
    ConversationalTestCase(
        name="mt_policy_summary",
        scenario="Agent should answer policy question and summarize from prior context.",
        turns=[
            Turn(role="user", content="What is your refund policy?"),
            Turn(role="user", content="Summarize that in one sentence."),
        ],
        additional_metadata={
            "expected_phrases": ["Summary:", "Refunds"],
            "expected_tool_sequence": ["lookup_policy"],
        },
    ),
]
