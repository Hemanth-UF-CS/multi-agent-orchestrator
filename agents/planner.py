"""
Planner agent — decomposes the user question into an ordered list of subtasks
and assigns each to the appropriate specialist (retriever, executor, verifier).

Specialists operate on task descriptions and accumulated results. The planner
and verifier also receive the original question.
"""

import json
import logging
from typing import Any

import openai
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from config import settings
from state import AgentType, OrchestratorState, SubTask
from tracing import make_entry, timed

logger = logging.getLogger(__name__)

_PLANNER_SYSTEM = """\
You are a task planner for a multi-agent system. Given a question, decompose it
into an ordered list of 2–5 subtasks. Each subtask must be:

- Atomic: accomplishable by a single specialist agent in one pass.
- Typed: assigned to exactly one agent type:
    • "retriever" — for finding facts, definitions, or document-grounded information.
    • "executor"  — for calculations, reasoning over gathered facts, or synthesis.
    • "verifier"  — for checking consistency, completeness, and correctness of results.

Rules:
- Always end with a "verifier" subtask.
- Keep descriptions concise — one sentence each.
- Order matters: retrievers before executors, verifier last.

Return a JSON object with a "tasks" array. Use distinct positive integer IDs.
Example:
{"tasks": [
  {"id": 1, "description": "Look up the definition of KV cache.", "agent_type": "retriever"},
  {"id": 2, "description": "Explain why KV cache reduces latency.", "agent_type": "executor"},
  {"id": 3, "description": "Verify the explanation is complete and accurate.", "agent_type": "verifier"}
]}
"""


class SubTaskSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: int = Field(gt=0, strict=True)
    description: str = Field(min_length=1, max_length=500)
    agent_type: AgentType


class PlanSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[SubTaskSchema] = Field(min_length=2, max_length=5)

    @model_validator(mode="after")
    def validate_plan(self):
        role_order = {"retriever": 0, "executor": 1, "verifier": 2}
        roles = [task.agent_type for task in self.tasks]
        if roles[-1] != "verifier" or roles.count("verifier") != 1:
            raise ValueError("plan must end with exactly one verifier")
        if roles != sorted(roles, key=role_order.__getitem__):
            raise ValueError("retrievers must precede executors")
        if len({task.id for task in self.tasks}) != len(self.tasks):
            raise ValueError("task IDs must be distinct")
        return self


def planner_node(state: OrchestratorState) -> dict[str, Any]:
    question = state["question"]
    payload = {"question": question}
    if feedback := state.get("verification_feedback"):
        payload["prior_verification_feedback"] = feedback

    logger.info("Planner: decomposing question")

    client = openai.OpenAI(api_key=settings.openai_api_key)

    with timed() as t:
        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": _PLANNER_SYSTEM},
                {"role": "user", "content": json.dumps(payload)},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )

    tokens = resp.usage.total_tokens if resp.usage else 0
    raw = resp.choices[0].message.content or "{}"

    try:
        plan = PlanSchema.model_validate_json(raw)
        subtasks: list[SubTask] = [
            SubTask(
                id=task.id,
                description=task.description,
                agent_type=task.agent_type,
                result=None,
                done=False,
            )
            for task in plan.tasks
        ]
    except ValidationError:
        logger.warning("Planner output failed plan validation, using fallback route")
        subtasks = [
            SubTask(id=1, description=question, agent_type="retriever", result=None, done=False),
            SubTask(id=2, description="Verify the answer is complete.", agent_type="verifier", result=None, done=False),
        ]

    logger.info("Planner produced %d subtasks", len(subtasks))

    trace_entry = make_entry(
        agent="planner",
        event="result",
        data={"subtasks": [f"[{s['agent_type']}] {s['description']}" for s in subtasks]},
        latency_ms=t[0],
        tokens=tokens,
    )

    return {
        "subtasks": subtasks,
        "current_task_idx": 0,
        "trace": [trace_entry],
        "tokens_used": {"planner": tokens},
    }
