from deepeval.test_case import LLMTestCase


RETRIEVAL_CASES = [
    LLMTestCase(
        name="ret_refund_timing",
        input="How long does a refund take?",
        additional_metadata={
            "description": "Refund timing query should retrieve refund chunk.",
            "golden_chunk_ids": ["policy_refunds"],
        },
    ),
    LLMTestCase(
        name="ret_cancel_window",
        input="Can I cancel an order after it ships?",
        additional_metadata={
            "description": "Cancellation query should retrieve cancellation policy.",
            "golden_chunk_ids": ["policy_cancellations"],
        },
    ),
    LLMTestCase(
        name="ret_shipping_speed",
        input="How many days is standard shipping?",
        additional_metadata={
            "description": "Shipping speed query should retrieve at least one shipping chunk.",
            "golden_chunk_ids": ["shipping_standard"],
        },
    ),
    LLMTestCase(
        name="ret_store_hours",
        input="What are your store hours?",
        additional_metadata={
            "description": "Store schedule query should retrieve hours chunk.",
            "golden_chunk_ids": ["hours_store"],
        },
    ),
]
