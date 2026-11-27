"""HTTP routes and shared request dependencies."""

from fastapi import Request

from rf_copilot.jobs.service import ExperimentService


def get_service(request: Request) -> ExperimentService:
    return request.app.state.service
