"""Reusable delivery contract for task dispatchers."""


class DispatcherContract:
    def test_duplicate_delivery_runs_once(self, queue, repo, cache, make_request):
        from rf_copilot.jobs.worker import run_job
        job, _ = repo.get_or_create(make_request())
        queue.enqueue(job.id)
        queue.enqueue(job.id)
        outcomes = []
        for _ in range(2):
            reserved = queue.reserve(1)
            outcomes.append(run_job(reserved, repo, cache))
            queue.ack(reserved)
        assert sorted(outcomes) == ['not_claimed', 'succeeded']
        assert repo.get(job.id).status == 'succeeded'
