"""Periodic database-driven dispatch and stale-running reconciliation."""

import argparse
import logging
import time
from datetime import datetime, timedelta, timezone

from redis import Redis

from rf_copilot.config.settings import Settings
from rf_copilot.db.session import make_session_factory
from .dispatch.redis_queue import RedisJobQueue
from .repository import JobRepository

logger = logging.getLogger(__name__)


def reconcile(queue: RedisJobQueue, repo: JobRepository, now: datetime, *,
              running_grace_s: float = 150, batch_size: int = 1000) -> dict[str, int]:
    if batch_size <= 0:
        raise ValueError('batch size must be positive')
    counts = {'requeued': 0, 'timed_out': repo.expire_running(
        now - timedelta(seconds=running_grace_s))}
    after = None
    while True:
        jobs = repo.queued(batch_size, after=after)
        if not jobs:
            break
        for job in jobs:
            try:
                if job.dispatch_pending or not queue.contains(job.id):
                    queue.enqueue(job.id)
                    repo.mark_dispatched(job.id)
                    counts['requeued'] += 1
            except Exception:
                logger.warning('could not reconcile queued job_id=%s', job.id, exc_info=True)
        after = jobs[-1].created_at, jobs[-1].id
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interval', type=float, default=settings.reconcile_interval_s)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('--interval must be positive')
    factory = make_session_factory(settings.database_url)
    client = Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=3)
    repo, queue = JobRepository(factory), RedisJobQueue(client, prefix=settings.queue_prefix)
    try:
        while True:
            try:
                counts = reconcile(queue, repo, datetime.now(timezone.utc),
                                   running_grace_s=settings.running_grace_s)
                if any(counts.values()):
                    logger.info('reconciled %s', counts)
            except Exception:
                logger.exception('reconciliation failed; retrying next interval')
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        client.close()
        factory.kw['bind'].dispose()


if __name__ == '__main__':
    main()
