"""Structured plan format (Pydantic).

The planner is forced to output steps in this schema. `tool` is restricted
to the tools that actually exist, so the estimator can always look it up.
The planner's own guess about call counts is deliberately not part of the
schema: the estimator uses calls per step observed in the registry.

An empty plan is valid and means "answer directly": the run is just the
final-answer call.
"""
from __future__ import annotations

from enum import Enum
from typing import Type

from pydantic import BaseModel, Field, create_model, model_validator


class PlanStep(BaseModel):
    step_id: int = Field(ge=1)
    tool: str
    input_description: str
    required: bool = True  # used by the tier ladder (Tier 2 drops required=False)


class Plan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)  # empty = answer directly

    @model_validator(mode="after")
    def _unique_ids(self) -> "Plan":
        ids = [s.step_id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step_id values must be unique")
        return self

    @property
    def tools(self) -> list[str]:
        return [s.tool for s in self.steps]

    def without_optional(self) -> "Plan":
        return Plan(steps=[s for s in self.steps if s.required])


def make_plan_schema(tool_names: list[str]) -> Type[BaseModel]:
    """Build the schema handed to the LLM, with `tool` as an enum.

    Use this with `llm.with_structured_output(schema)`, then convert the
    result with `to_plan()`.
    """
    if not tool_names:
        raise ValueError("at least one tool is required")
    ToolName = Enum("ToolName", {n: n for n in tool_names}, type=str)
    Step = create_model(
        "Step",
        step_id=(int, Field(ge=1, description="1, 2, 3, ... in execution order")),
        tool=(ToolName, Field(description="The tool this step uses")),
        input_description=(str, Field(description="What the tool is asked to do")),
        required=(bool, Field(description="False if the task can still be answered without this step")),
    )
    return create_model("AgentPlan", steps=(list[Step], Field(
        description="Steps in execution order. Leave empty if the task can be answered "
                    "directly without any tool.")))


def to_plan(structured: BaseModel) -> Plan:
    data = structured.model_dump(mode="json")
    return Plan.model_validate(data)
