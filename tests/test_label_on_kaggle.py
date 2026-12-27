"""Waiting for Kaggle: a long queue or a short outage must not fail the night."""

import pytest

from scripts import label_on_kaggle as job


@pytest.fixture
def answers(monkeypatch):
    """Play back status answers, 30 pretend seconds apart. The last one repeats."""
    clock = [0.0]
    monkeypatch.setattr(job.time, "time", lambda: clock[0])
    monkeypatch.setattr(job.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    def play(*replies):
        left = list(replies)

        def kaggle(*args):
            reply = left.pop(0) if len(left) > 1 else left[0]
            if isinstance(reply, Exception):
                raise reply
            return f'{job.KERNEL} has status "KernelWorkerStatus.{reply}"'

        monkeypatch.setattr(job, "kaggle", kaggle)
        return clock

    return play


def test_waits_through_a_two_hour_queue(answers):
    clock = answers(*["QUEUED"] * 240, *["RUNNING"] * 20, "COMPLETE")
    job.wait()
    assert clock[0] > 2 * 3600


def test_a_short_outage_is_not_a_failure(answers):
    down = RuntimeError("502 Bad Gateway")
    answers(*[down] * (job.MAX_FAILED_CHECKS - 1), "RUNNING", *[down] * (job.MAX_FAILED_CHECKS - 1), "COMPLETE")
    job.wait()


def test_a_long_outage_fails(answers):
    answers(RuntimeError("401 Unauthorized"))
    with pytest.raises(RuntimeError, match="401"):
        job.wait()


@pytest.mark.parametrize("status", ["ERROR", "CANCEL_ACKNOWLEDGED"])
def test_a_failed_run_fails(answers, status):
    answers("RUNNING", status)
    with pytest.raises(RuntimeError, match="run failed"):
        job.wait()


def test_gives_up_in_the_end(answers):
    answers("QUEUED")
    with pytest.raises(TimeoutError, match="QUEUED"):
        job.wait()
