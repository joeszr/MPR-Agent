"""Request, response and comparison contracts for the bounded agent."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from rf_copilot.jobs.models import JobStatus
from rf_copilot.rag.answer import Answer
from rf_copilot.rag.schemas import Contract, RetrievalFilter
from rf_copilot.sim.schemas import ExperimentRequest, Metric

AgentStatus = Literal['answered', 'waiting', 'clarify', 'no_evidence', 'budget_exhausted',
                      'error']


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    session_id: UUID | None = None
    question: str = Field(min_length=1, max_length=2000)
    filters: RetrievalFilter | None = None


class JobSummary(Contract):
    job_id: UUID
    status: JobStatus
    config: dict[str, Any]
    output_power_db_ref: float | None = None
    metrics: dict[str, Metric] = Field(default_factory=dict)


class Comparison(Contract):
    jobs: list[JobSummary]
    param_diff: dict[str, tuple[Any, Any]] = Field(default_factory=dict)
    metric_delta: dict[str, float | None] = Field(default_factory=dict)
    incompatible_reasons: list[str] = Field(default_factory=list)


class AgentResponse(Contract):
    session_id: UUID
    status: AgentStatus
    answer: Answer | None = None
    report: str | None = None
    job_ids: list[UUID] = Field(default_factory=list)
    trace_ids: list[UUID] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class SearchKnowledgeArgs(Contract):
    query: str = Field(min_length=1, max_length=500)
    filters: RetrievalFilter | None = None


class SubmitSimulationArgs(ExperimentRequest):
    """A submission is one experiment request with one or two configurations."""


class GetExperimentArgs(Contract):
    job_id: UUID


class CompareExperimentsArgs(Contract):
    job_ids: list[UUID] = Field(min_length=2, max_length=2)
