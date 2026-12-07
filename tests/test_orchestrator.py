"""Offline tests: routing, retry limit, graph wiring and tools. No API calls are made."""

import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")

import pytest  # noqa: E402

import orchestrator  # noqa: E402
from config import settings  # noqa: E402
from tools import calculator  # noqa: E402


def _task(kind):
    return {"id": 1, "description": "x", "agent_type": kind, "result": None, "done": False}


@pytest.mark.parametrize("kind", ["retriever", "executor", "verifier"])
def test_dispatch_routes_to_the_next_subtask(kind):
    state = {"current_task_idx": 1, "subtasks": [_task("retriever"), _task(kind)]}
    assert orchestrator.dispatch_router(state) == kind


def test_dispatch_aggregates_when_subtasks_are_done():
    assert orchestrator.dispatch_router({"current_task_idx": 2, "subtasks": [_task("retriever")] * 2}) == "aggregate"


def test_unknown_agent_type_falls_back_to_retriever():
    assert orchestrator.dispatch_router({"current_task_idx": 0, "subtasks": [_task("poet")]}) == "retriever"


def _plans(n):
    return [{"agent": "planner", "event": "result"}] * n


def test_failed_verification_replans_until_the_retry_limit():
    limit = settings.max_planner_retries
    assert orchestrator.route_after_verify({"verification_passed": False, "trace": _plans(1)}) == "planner"
    assert orchestrator.route_after_verify({"verification_passed": False, "trace": _plans(limit)}) == "planner"
    assert orchestrator.route_after_verify({"verification_passed": False, "trace": _plans(limit + 1)}) == "aggregate"


def test_passed_verification_aggregates():
    assert orchestrator.route_after_verify({"verification_passed": True, "trace": _plans(1)}) == "aggregate"


def test_graph_compiles_with_every_agent():
    nodes = set(orchestrator.build_graph().get_graph().nodes)
    assert {"planner", "dispatch", "retriever", "executor", "verifier", "aggregate"} <= nodes


def test_executor_calculator_is_the_safe_one():
    assert calculator("6 * 7") == "42"
    assert calculator("__import__('os')").startswith("Error")


def test_graph_retries_and_keeps_each_specialist_update_once(monkeypatch):
    def planner(state):
        return {
            "subtasks": [_task("retriever"), _task("executor"), _task("verifier")],
            "current_task_idx": 0,
            "trace": [{"agent": "planner", "event": "result"}],
        }

    def retriever(state):
        return {
            "current_task_idx": 1,
            "retriever_results": ["source"],
            "trace": [{"agent": "retriever", "event": "result"}],
        }

    def executor(state):
        return {
            "current_task_idx": 2,
            "executor_results": ["calculation"],
            "trace": [{"agent": "executor", "event": "result"}],
        }

    seen = []

    def verifier(state):
        seen.append((state["retriever_results"], state["executor_results"]))
        return {
            "verification_passed": False,
            "trace": [{"agent": "verifier", "event": "result"}],
        }

    monkeypatch.setattr(settings, "max_planner_retries", 2)
    monkeypatch.setattr(orchestrator, "planner_node", planner)
    monkeypatch.setattr(orchestrator, "retriever_node", retriever)
    monkeypatch.setattr(orchestrator, "executor_node", executor)
    monkeypatch.setattr(orchestrator, "verifier_node", verifier)

    output = orchestrator.run_orchestrator("Explain this with evidence.")
    assert seen == [(["source"] * n, ["calculation"] * n) for n in (1, 2, 3)]
    assert [entry["agent"] for entry in output["trace"]] == [
        "planner", "retriever", "executor", "verifier"
    ] * 3 + ["aggregator"]
    assert output["verification_passed"] is False
