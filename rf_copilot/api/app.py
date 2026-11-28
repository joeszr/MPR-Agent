"""FastAPI application factory and production assembly."""

import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis import Redis
from starlette.exceptions import HTTPException as StarletteHTTPException

from rf_copilot.agent.workflow import build_agent
from rf_copilot.config.settings import Settings
from rf_copilot.db.session import make_session_factory
from rf_copilot.jobs.dispatch.redis_queue import RedisJobQueue
from rf_copilot.jobs.cache import ResultCache
from rf_copilot.jobs.repository import JobRepository
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.rag.runtime import build_retriever
from .routes import experiments, health, meta, questions

logger = logging.getLogger(__name__)


def _request_id(request: Request) -> str:
    return getattr(request.state, 'request_id', None) or str(uuid4())


def _error(request: Request, status_code: int, code: str, message: str) -> JSONResponse:
    request_id = _request_id(request)
    return JSONResponse(
        status_code=status_code,
        content={'error': {'code': code, 'message': message, 'request_id': request_id}},
        headers={'X-Request-ID': request_id},
    )


def create_app(service: ExperimentService | None, agent=None, settings=None,
               retriever=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        close = getattr(app.state, 'close', None)
        if close is not None:
            close()

    app = FastAPI(title='RF Copilot API', version='0.1.0', lifespan=lifespan)
    app.state.service = service
    app.state.agent = agent
    app.state.settings = settings
    app.state.retriever = retriever

    @app.middleware('http')
    async def attach_request_id(request: Request, call_next):
        incoming = request.headers.get('X-Request-ID')
        request_id = incoming if incoming and len(incoming) <= 128 else str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers['X-Request-ID'] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        first = errors[0] if errors else {}
        location = '.'.join(str(part) for part in first.get('loc', ()))
        message = first.get('msg', 'invalid request')
        if location:
            message = f'{location}: {message}'
        return _error(request, 422, 'invalid_request', message)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        codes = {404: 'not_found', 405: 'method_not_allowed', 409: 'session_busy',
                 422: 'invalid_request', 503: 'service_unavailable'}
        return _error(request, exc.status_code, codes.get(exc.status_code, 'http_error'),
                      str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):
        logger.exception('unhandled error request_id=%s', _request_id(request))
        return _error(request, 500, 'internal_error', 'internal server error')

    app.include_router(health.router)
    app.include_router(meta.router)
    app.include_router(experiments.router)
    app.include_router(questions.router)
    return app


def build() -> FastAPI:
    """Assemble real dependencies from environment settings for uvicorn --factory."""
    settings = Settings()
    if settings.dispatcher != 'redis':
        raise RuntimeError("dispatcher='celery' requires the optional Celery dispatcher")
    session_factory = make_session_factory(settings.database_url)
    redis_client = Redis.from_url(settings.redis_url, socket_connect_timeout=3,
                                  socket_timeout=3)
    service = ExperimentService(
        JobRepository(session_factory), RedisJobQueue(redis_client, prefix=settings.queue_prefix),
        ResultCache(redis_client, prefix=settings.result_prefix, ttl_s=settings.result_ttl_s))
    retriever = build_retriever(settings, redis_client)
    agent = build_agent(settings, session_factory, service, retriever=retriever)
    app = create_app(service, agent=agent, settings=settings, retriever=retriever)
    app.state.session_factory = session_factory
    app.state.redis_client = redis_client
    app.state.close = agent.close if agent is not None else None
    return app
