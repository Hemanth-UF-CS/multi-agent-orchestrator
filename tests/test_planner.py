import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")

from agents import planner  # noqa: E402


def task(task_id, role, description="Evaluate source material"):
    return {"id": task_id, "description": description, "agent_type": role}


def model_output(monkeypatch, payload):
    response = SimpleNamespace(
        usage=SimpleNamespace(total_tokens=7),
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
    )
    client = Mock()
    client.chat.completions.create.return_value = response
    monkeypatch.setattr(planner.openai, "OpenAI", lambda **_kwargs: client)
    return client.chat.completions.create


def test_planner_keeps_a_valid_plan_and_passes_retry_feedback(monkeypatch):
    create = model_output(monkeypatch, {"tasks": [
        task(1, "retriever"), task(2, "executor"), task(3, "verifier")
    ]})
    planned = planner.planner_node({
        "question": "What does KV cache store?",
        "verification_feedback": "Define storage shape.",
    })

    assert [item["agent_type"] for item in planned["subtasks"]] == ["retriever", "executor", "verifier"]
    assert json.loads(create.call_args.kwargs["messages"][1]["content"]) == {
        "question": "What does KV cache store?",
        "prior_verification_feedback": "Define storage shape.",
    }


@pytest.mark.parametrize("payload", [
    {"unexpected": [task(1, "retriever"), task(2, "verifier")]},
    {"tasks": [task(1, "retriever"), task(2, "executor")]},
    {"tasks": [task(1, "verifier"), task(2, "retriever"), task(3, "verifier")]},
    {"tasks": [task(1, "executor"), task(2, "retriever"), task(3, "verifier")]},
    {"tasks": [task(1, "retriever"), task(1, "verifier")]},
    {"tasks": [task(1, "retriever", "  "), task(2, "verifier")]},
    {"tasks": [task(i, "retriever") for i in range(1, 6)] + [task(6, "verifier")]},
])
def test_invalid_plan_still_routes_to_a_verifier(monkeypatch, payload):
    model_output(monkeypatch, payload)

    planned = planner.planner_node({"question": "What does KV cache store?"})

    assert [item["agent_type"] for item in planned["subtasks"]] == ["retriever", "verifier"]
    assert planned["subtasks"][0]["description"] == "What does KV cache store?"
