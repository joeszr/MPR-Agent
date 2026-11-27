"""Fault drills using the local portable services instead of Docker Compose.

Three scripts mirror the plan: Redis unavailable during submission, a worker that
dies after claiming a job, and a stopped scheduler.  Each drill records a
timeline and the final database state.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from redis import Redis
from sqlalchemy import make_url, text

from rf_copilot.db.session import make_session_factory
from rf_copilot.jobs.cache import ResultCache
from rf_copilot.jobs.dispatch.redis_queue import RedisJobQueue
from rf_copilot.jobs.reconcile import reconcile
from rf_copilot.jobs.repository import JobRepository
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.jobs.worker import run_job
from rf_copilot.sim.schemas import ExperimentRequest

ROOT = Path(__file__).resolve().parents[2]
REDIS_URL = 'redis://127.0.0.1:6379/0'
DEAD_REDIS_URL = 'redis://127.0.0.1:6390/0'
QUEUE_PREFIX = 'rf:eval:drill:queue'
RESULT_PREFIX = 'rf:eval:drill:result'
CONFIG = {
    'waveform': 'cp', 'profile_id': 'fr1_100m_30k_legacy_v1',
    'rb_start': 0, 'rb_count': 1, 'mod_order': 256, 'pa_model': 'HZW_HB',
    'seed': 42, 'trials': 1, 'threshold_profile_id': 'legacy_cp_v1',
    'engine_version': 'engine-v1',
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--database-url', required=True)
    args = parser.parse_args(argv)
    _guard(args.database_url)
    session_factory = make_session_factory(args.database_url)
    repo = JobRepository(session_factory)
    redis_client = Redis.from_url(REDIS_URL, socket_connect_timeout=3, socket_timeout=3)
    dead_client = Redis.from_url(DEAD_REDIS_URL, socket_connect_timeout=1, socket_timeout=1)
    cache = ResultCache(redis_client, prefix=RESULT_PREFIX, ttl_s=86400)
    queue = RedisJobQueue(redis_client, prefix=QUEUE_PREFIX)
    logger = logging.getLogger('rf_copilot.jobs.service')
    previous_level = logger.level
    logger.setLevel(logging.CRITICAL)
    drills = []
    try:
        drills.append(_redis_outage(repo, session_factory, dead_client, queue, cache))
        drills.append(_worker_killed(repo, session_factory, queue, cache))
        drills.append(_scheduler_stopped(repo, session_factory, dead_client, queue, cache))
    finally:
        logger.setLevel(previous_level)
        session_factory.kw['bind'].dispose()
    output = {'drills': drills, 'redis_url': REDIS_URL,
              'dead_redis_url': DEAD_REDIS_URL, 'queue_prefix': QUEUE_PREFIX}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'drills': [{key: drill[key] for key in ('name', 'passed', 'observed')}
                                 for drill in drills]}, ensure_ascii=False, indent=2))
    return 0


def _redis_outage(repo, session_factory, dead_client, queue, cache) -> dict:
    _truncate(session_factory)
    timeline = [_event('提交时 Redis 不可用')]
    dead_queue = RedisJobQueue(dead_client, prefix=QUEUE_PREFIX)
    service = ExperimentService(repo, dead_queue, ResultCache(dead_client, prefix=RESULT_PREFIX))
    request = _request()
    job = service.submit(request)
    timeline.append(_event(f'提交返回 status={job.status} dispatch_pending={job.dispatch_pending}'))
    read_back = service.get(job.id)
    timeline.append(_event(f'从 PostgreSQL 回源 status={read_back.status}'))
    requeued = reconcile(queue, repo, datetime.now(timezone.utc), running_grace_s=150)
    timeline.append(_event(f'Redis 恢复后 reconcile={requeued}'))
    final = run_job(job.id, repo, cache, time_limit_s=60)
    timeline.append(_event(f'worker 完成 status={final}'))
    stored = repo.get(job.id)
    passed = (job.status == 'queued' and job.dispatch_pending and read_back.status == 'queued'
              and requeued['requeued'] >= 1 and stored.status == 'succeeded')
    return {'name': 'redis_outage', 'passed': passed,
            'expected': '提交保持 queued/dispatch_pending；查询回源；恢复后补投并完成',
            'observed': f'提交={job.status}/{job.dispatch_pending}，回源={read_back.status}，'
                        f"补投={requeued['requeued']}，最终={stored.status}",
            'timeline': timeline}


def _worker_killed(repo, session_factory, queue, cache) -> dict:
    _truncate(session_factory)
    job, _ = repo.get_or_create(_request(seed=43))
    token = uuid4()
    started = datetime.now(timezone.utc)
    assert repo.claim(job.id, token, started)
    timeline = [_event('worker 领取任务后停止，未写终态')]
    next_tick = started + timedelta(seconds=10)
    counts = reconcile(queue, repo, next_tick, running_grace_s=5)
    timeline.append(_event(f'reconcile(grace=5s, +10s)={counts}'))
    stored = repo.get(job.id)
    second_finish = repo.finish(job.id, token, 'succeeded', [], None)
    timeline.append(_event(f'旧 token 写回={second_finish}，最终 status={stored.status}'))
    passed = stored.status == 'timed_out' and second_finish is False
    return {'name': 'worker_killed', 'passed': passed,
            'expected': '超过 grace 后标为 timed_out，旧 token 不能再写终态',
            'observed': f"status={stored.status}，error_code={stored.error_code}，"
                        f'旧 token 写回={second_finish}',
            'timeline': timeline}


def _scheduler_stopped(repo, session_factory, dead_client, queue, cache) -> dict:
    _truncate(session_factory)
    dead_queue = RedisJobQueue(dead_client, prefix=QUEUE_PREFIX)
    service = ExperimentService(repo, dead_queue)
    job = service.submit(_request(seed=44))
    timeline = [_event('scheduler 停止且 Redis 不可用：任务保持 queued')]
    assert repo.get(job.id).status == 'queued'
    counts = reconcile(queue, repo, datetime.now(timezone.utc), running_grace_s=150)
    timeline.append(_event(f'scheduler 恢复后 reconcile={counts}'))
    dispatched = repo.get(job.id)
    final = run_job(job.id, repo, cache, time_limit_s=60)
    timeline.append(_event(f'worker 完成 status={final}'))
    stored = repo.get(job.id)
    passed = (dispatched.status == 'queued' and dispatched.dispatch_pending is False
              and stored.status == 'succeeded')
    return {'name': 'scheduler_stopped', 'passed': passed,
            'expected': '恢复前保持 queued；恢复后补投并由 worker 完成',
            'observed': f"恢复前={dispatched.status}，补投={counts['requeued']}，"
                        f'最终={stored.status}',
            'timeline': timeline}


def _request(seed: int = 42) -> ExperimentRequest:
    return ExperimentRequest(configs=[CONFIG | {'seed': seed}])


def _truncate(session_factory) -> None:
    with session_factory() as session, session.begin():
        session.execute(text('TRUNCATE TABLE jobs'))


def _event(message: str) -> dict:
    return {'at': datetime.now(timezone.utc).isoformat(), 'event': message}


def _guard(url: str) -> None:
    database = make_url(url).database or ''
    if not database.endswith(('_eval', '_test')):
        raise ValueError('fault drills require a scratch database ending in _eval or _test')


if __name__ == '__main__':
    sys.exit(main())
