"""Latency benchmark: submission, queueing, computation and end-to-end.

Cold and warm cache groups are kept separate.  ``compute_ms`` never includes a
cache-hit record, so a warm GET cannot be mistaken for simulation speed.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx
from redis import Redis

from .metrics import percentile

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {
    'waveform': 'cp', 'profile_id': 'fr1_100m_30k_legacy_v1',
    'rb_start': 0, 'rb_count': 1, 'mod_order': 256, 'pa_model': 'HZW_HB',
    'seed': 42, 'trials': 1, 'threshold_profile_id': 'legacy_cp_v1',
    'engine_version': 'engine-v1',
}


def summarize(records: list[dict]) -> dict:
    misses = [record for record in records if not record['cache_hit']]
    return {
        'n': len(records),
        'hit_basis': 'job_id',  # hits are measured by mark_deduplicated, not assumed
        'cache_hits': sum(1 for record in records if record['cache_hit']),
        'hit_rate': round(sum(1 for record in records if record['cache_hit'])
                          / len(records), 6) if records else None,
        'failures': sum(1 for record in records if record['status'] != 'succeeded'),
        'submit_ms': _segment(records, 'submit_ms'),
        'queue_ms': _segment(records, 'queue_ms'),
        'compute_ms': _segment(misses, 'compute_ms'),
        'llm_ms': _segment(records, 'llm_ms'),
        'e2e_ms': _segment(records, 'e2e_ms'),
    }


def _segment(records: list[dict], key: str) -> dict:
    values = [record[key] for record in records
              if record.get(key) is not None]
    return {'p50': percentile(values, 0.5), 'p95': percentile(values, 0.95), 'n': len(values)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requests', type=int, default=50)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--cache', nargs='+', choices=('cold', 'warm'), default=['cold', 'warm'])
    parser.add_argument('--duplicate-ratio', type=float, default=0.2)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--result-prefix', default='rf:eval:result')
    parser.add_argument('--redis-url', default='redis://127.0.0.1:6379/0')
    parser.add_argument('--timeout', type=float, default=180.0)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    groups = run(args)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'groups': groups}, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8')
    print(json.dumps([{key: group[key] for key in ('cache', 'concurrency', 'requests',
                                                   'summary')}
                      for group in groups], ensure_ascii=False, indent=2))
    return 0


def run(args) -> list[dict]:
    redis_client = Redis.from_url(args.redis_url, socket_connect_timeout=3, socket_timeout=3)
    groups = []
    with httpx.Client(base_url=args.base_url, timeout=30) as client:
        for cache_index, cache in enumerate(args.cache):
            if cache == 'cold':
                _clear_cache(redis_client, args.result_prefix)
            for concurrency in args.concurrency:
                base_seed = 1000 + cache_index * 10000 + concurrency * 100
                payloads = _payloads(args.requests, args.duplicate_ratio, base_seed)
                if cache == 'warm':
                    _prewarm(client, payloads, args.timeout)
                records = _measure(client, payloads, concurrency, args.timeout,
                                   cache == 'warm')
                groups.append({'cache': cache, 'concurrency': concurrency,
                               'requests': args.requests,
                               'duplicate_ratio': args.duplicate_ratio,
                               'records': records, 'summary': summarize(records)})
    return groups


def _payloads(requests: int, duplicate_ratio: float, base_seed: int) -> list[dict]:
    total = requests
    duplicates = int(round(total * duplicate_ratio))
    unique = total - duplicates
    payloads = []
    for index in range(unique):
        payloads.append(_payload(base_seed + index))
    for index in range(duplicates):
        payloads.append(payloads[index % unique])
    return payloads


def _payload(seed: int) -> dict:
    config = CONFIG | {'seed': seed}
    return {'configs': [config]}


def _prewarm(client: httpx.Client, payloads: list[dict], timeout: float) -> None:
    unique = []
    seen = set()
    for payload in payloads:
        key = json.dumps(payload, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(payload)

    def submit(payload: dict) -> str:
        response = client.post('/v1/experiments', json=payload)
        response.raise_for_status()
        return response.json()['job_id']

    with ThreadPoolExecutor(max_workers=8) as pool:
        job_ids = list(pool.map(submit, unique))
    for job_id in job_ids:
        _wait(client, job_id, time.monotonic() + timeout)


def _measure(client: httpx.Client, payloads: list[dict], concurrency: int,
             timeout: float, warm: bool) -> list[dict]:
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(_one, client, payload, warm, timeout) for payload in payloads]
        return mark_deduplicated([future.result() for future in futures])


def mark_deduplicated(records: list[dict]) -> list[dict]:
    """Label hits from what happened, not from the group name.

    In a cold group, repeated payloads hit the content-hash dedupe and get an existing
    job_id back. Only the earliest submission of each job_id is a miss; the rest are hits
    whose queue and compute time belong to that first submission and must not be counted
    again. Warm-group records are already hits (their jobs exist before the group starts).
    """
    first_seen: dict[str, int] = {}
    for index in sorted(range(len(records)), key=lambda i: records[i]['submitted_at']):
        first_seen.setdefault(records[index]['job_id'], index)
    marked = []
    for index, record in enumerate(records):
        record = {key: value for key, value in record.items() if key != 'submitted_at'}
        if first_seen[record['job_id']] != index and not record['cache_hit']:
            record |= {'cache_hit': True, 'queue_ms': None, 'compute_ms': None}
        marked.append(record)
    return marked


def _one(client: httpx.Client, payload: dict, warm: bool, timeout: float) -> dict:
    started = time.monotonic()
    response = client.post('/v1/experiments', json=payload)
    response.raise_for_status()
    submit_ms = (time.monotonic() - started) * 1000
    job_id = response.json()['job_id']
    job = _wait(client, job_id, started + timeout)
    e2e_ms = (time.monotonic() - started) * 1000
    cache_hit = warm
    queue_ms = None if cache_hit else _between(job.get('created_at'), job.get('started_at'))
    compute_ms = None if cache_hit else _between(job.get('started_at'), job.get('finished_at'))
    return {'job_id': job_id, 'seed': payload['configs'][0]['seed'], 'submitted_at': started,
            'cache_hit': cache_hit, 'status': job.get('status'),
            'submit_ms': round(submit_ms, 3), 'queue_ms': _round(queue_ms),
            'compute_ms': _round(compute_ms), 'llm_ms': 0.0, 'e2e_ms': round(e2e_ms, 3)}


def _wait(client: httpx.Client, job_id: str, deadline: float) -> dict:
    while True:
        response = client.get(f'/v1/experiments/{job_id}')
        response.raise_for_status()
        job = response.json()
        if job['status'] in ('succeeded', 'failed', 'timed_out'):
            return job
        if time.monotonic() > deadline:
            return job
        time.sleep(0.2)


def _between(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() * 1000


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def _clear_cache(client: Redis, prefix: str) -> None:
    keys = list(client.scan_iter(f'{prefix}:*'))
    if keys:
        client.delete(*keys)


if __name__ == '__main__':
    sys.exit(main())
