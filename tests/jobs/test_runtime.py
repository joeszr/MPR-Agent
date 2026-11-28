"""End-to-end HTTP, worker and scheduler processes on isolated resources."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


def test_http_worker_scheduler_result(repo, test_database_url, redis_client,
                                      redis_prefix, make_request):
    with socket.socket() as port_socket:
        port_socket.bind(('127.0.0.1', 0))
        port = port_socket.getsockname()[1]
    env = os.environ | {
        'DATABASE_URL': test_database_url,
        'QUEUE_PREFIX': f'{redis_prefix}:queue',
        'RESULT_PREFIX': f'{redis_prefix}:result',
        # The job pipeline is under test, not retrieval: loading BGE-M3 takes ~40 s.
        'RETRIEVAL_MODE': 'bm25',
    }
    # Temporary output lives on E and is automatically removed, even on failure.
    with tempfile.TemporaryDirectory(prefix='.task4-', dir=ROOT) as temp_dir, \
            tempfile.TemporaryFile(dir=temp_dir) as output:
        processes = []
        try:
            commands = [
                ['uvicorn', 'rf_copilot.api.app:build', '--factory', '--host',
                 '127.0.0.1', '--port', str(port)],
                ['rf_copilot.jobs.worker'],
                ['rf_copilot.jobs.reconcile', '--interval', '.2'],
            ]
            for command in commands:
                processes.append(subprocess.Popen(
                    [sys.executable, '-m', *command], cwd=ROOT, env=env,
                    stdout=output, stderr=output))
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=3) as client:
                deadline = time.monotonic() + 30
                while True:
                    assert all(process.poll() is None for process in processes)
                    try:
                        if client.get('/ready').status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    assert time.monotonic() < deadline, 'API failed to become ready'
                    time.sleep(.1)
                response = client.post('/v1/experiments',
                                       json=make_request().model_dump(mode='json'))
                assert response.status_code == 202
                job_id = response.json()['job_id']
                deadline = time.monotonic() + 30
                while True:
                    result = client.get(f'/v1/experiments/{job_id}').json()
                    if result['status'] in ('succeeded', 'failed', 'timed_out'):
                        break
                    assert time.monotonic() < deadline, 'worker failed to finish'
                    time.sleep(.1)
                assert result['status'] == 'succeeded', result
                assert result['result'][0]['trials']
                assert result['result'][0]['output_power_db_ref'] is not None
                repeat = client.post('/v1/experiments',
                                     json=make_request().model_dump(mode='json'))
                assert repeat.json()['job_id'] == job_id
                assert redis_client.exists(f"{redis_prefix}:result:{result['request_hash']}")
                print(json.dumps({'status': result['status'], 'result': result['result']},
                                 ensure_ascii=False))
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait(timeout=10)
