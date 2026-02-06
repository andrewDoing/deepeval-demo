from deepeval_demo.agent import DemoAgent


def test_agent_multiturn_memory_and_status() -> None:
    agent = DemoAgent()
    run = agent.run_multiturn(["My order is A101", "What is the status?"])
    assert "A101" in run.final_response
    assert "processing" in run.final_response.lower()


def test_agent_uses_policy_tool() -> None:
    agent = DemoAgent()
    turn = agent.run_turn("Tell me the refund policy")
    assert turn.tool_calls
    assert turn.tool_calls[0].name == "lookup_policy"
    assert "refund" in turn.assistant_message.lower()