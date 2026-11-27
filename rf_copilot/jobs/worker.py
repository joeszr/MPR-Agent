"""Single-consumer worker with spawn-process isolation and hard deadlines."""

import logging
import multiprocessing
import time
from datetime import datetime, timezone
from typing import Any, Callable, Literal
from uuid import UUID, uuid4

from redis import Redis
from redis.exceptions import RedisError

from rf_copilot.config.settings import Settings
from rf_copilot.db.session import make_session_factory
from rf_copilot.sim.schemas import ExperimentRequest
from .cache import ResultCache
from .dispatch.redis_queue import RedisJobQueue
from .repository import JobRepository

logger = logging.getLogger(__name__)


def _execute(sender, fn, arg) -> None:
    try:
        sender.send(('ok', fn(arg)))
    except BaseException as exc:
        sender.send(('error', f'{type(exc).__name__}: {exc}'[:64]))
    finally:
        sender.close()


def run_with_timeout(fn: Callable, arg: Any, timeout_s: float) -> tuple[
        Literal['ok', 'timeout', 'error'], Any]:
    if timeout_s <= 0:
        raise ValueError('time limit must be positive')
    context = multiprocessing.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_execute, args=(sender, fn, arg))
    started = time.monotonic()
    try:
        process.start()
        sender.close()
        # Drain the pipe before joining, so large results cannot block the child.
        if receiver.poll(max(0, timeout_s - (time.monotonic() - started))):
            try:
                result = receiver.recv()
            except EOFError:
                return 'error', 'child_exited_without_result'
            process.join(max(0, timeout_s - (time.monotonic() - started)))
            return result if not process.is_alive() else ('timeout', None)
        return 'timeout', None
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
            process.join()
            process.close()
        receiver.close()
        sender.close()


def _simulate_request(payload: dict) -> list:
    from rf_copilot.sim.engine import simulate
    request = ExperimentRequest.model_validate(payload)
    return [simulate(config) for config in request.configs]


def run_job(job_id: UUID, repo: JobRepository, cache: ResultCache, *,
            time_limit_s: float = 120.0) -> Literal[
                'succeeded', 'failed', 'timed_out', 'not_claimed']:
    token = uuid4()
    if not repo.claim(job_id, token, datetime.now(timezone.utc)):
        return 'not_claimed'
    job = repo.get(job_id)
    try:
        outcome, value = run_with_timeout(_simulate_request, job.request, time_limit_s)
    except Exception as exc:
        outcome, value = 'error', f'{type(exc).__name__}: {exc}'[:64]
    status = {'ok': 'succeeded', 'timeout': 'timed_out', 'error': 'failed'}[outcome]
    result = value if outcome == 'ok' else None
    error = None if outcome == 'ok' else ('timeout' if outcome == 'timeout' else str(value)[:64])
    if not repo.finish(job_id, token, status, result, error):
        return 'not_claimed'
    if status == 'succeeded':
        try:
            cache.put(job.request_hash, result)
        except Exception:
            logger.warning('job succeeded but caching failed job_id=%s', job_id, exc_info=True)
    logger.info('finished job_id=%s status=%s', job_id, status)
    return status


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings()
    factory = make_session_factory(settings.database_url)
    client = Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=10)
    queue = RedisJobQueue(client, prefix=settings.queue_prefix)
    cache = ResultCache(client, prefix=settings.result_prefix, ttl_s=settings.result_ttl_s)
    repo = JobRepository(factory)
    recovered = False
    try:
        while True:
            try:
                if not recovered:
                    queue.recover_processing()
                    recovered = True
                job_id = queue.reserve(5)
                if job_id is not None:
                    run_job(job_id, repo, cache, time_limit_s=settings.job_time_limit_s)
                    queue.ack(job_id)
            except RedisError:
                recovered = False
                logger.warning('queue unavailable; retrying', exc_info=True)
                time.sleep(2)
            except Exception:
                # Leave the message in processing; the database state decides recovery.
                logger.exception('worker iteration failed')
                recovered = False
                time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        client.close()
        factory.kw['bind'].dispose()


if __name__ == '__main__':
    main()
