"""Tests of detached student training jobs with real local processes."""

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from senpai import training
from senpai.config import Config


@pytest.fixture
def student(tmp_path: Path):
    cfg = Config(
        role="student",
        student_name="alice",
        target_repo="owner/name",
        advisor_branch="programme",
        wandb_entity="example",
        wandb_project="toy",
        workdir=tmp_path,
        state_dir=tmp_path / "state",
    )
    yield cfg
    if job := training.running(cfg):
        training.stop(job, training.STOPPED)


def wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "Timed out waiting for training job"
        time.sleep(0.02)


def test_a_finished_job_reports_its_exit_code_and_log(student: Config):
    training.start(student, 1, 'echo "$WANDB_ENTITY/$WANDB_PROJECT"; exit 7', 5)
    wait_for(lambda: not training.running(student))
    key, text = training.check(student, 1)
    assert key == "job:0001"
    assert "exit code 7" in text and "example/toy" in text
    assert training.check(student, 2) is None
    training.start(student, 1, "true", 5)
    wait_for(lambda: not training.running(student))
    assert training.check(student, 1)[0] == "job:0002"


def test_a_job_runs_until_its_last_process_ends(student: Config):
    training.start(student, 1, "(while [ ! -f go ]; do sleep 0.05; done) & exit 7", 5)
    job = training.latest(student)
    wait_for((job["dir"] / "outcome").exists)
    assert training.running(student)
    assert training.check(student, 1) is None
    (student.workdir / "go").touch()
    wait_for(lambda: not training.running(student))
    assert "exit code 7" in training.check(student, 1)[1]


def test_a_process_that_reuses_the_pid_is_not_the_job(student: Config):
    job = training.start(student, 1, "kill -9 $PPID", 5)
    wait_for(lambda: not training.running(student))
    record = job["dir"] / "job.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"pid": os.getpid()}))
    assert not training.running(student)
    assert "has ended: killed" in training.check(student, 1)[1]


def test_a_stall_is_reported_once_per_log_size(student: Config):
    command = 'python3 -c "print(1); import time; time.sleep(60)"'
    log = training.start(student, 1, command, 5)["dir"] / "log.txt"
    wait_for(lambda: log.read_text() == "1\n")  # Python writes it at once
    assert training.check(student, 1) is None
    os.utime(log, (0, 0))
    assert training.check(student, 1)[0] == "job:0001:stall:2"


def test_a_timeout_kills_a_job_that_ignores_sigterm(
    student: Config, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(training, "STOP_SECONDS", 0.5)
    command = "trap '' TERM; echo ready; while :; do sleep 0.05; done"
    log = training.start(student, 1, command, 0)["dir"] / "log.txt"
    wait_for(lambda: log.read_text() == "ready\n")
    key, text = training.check(student, 1)
    assert key == "job:0001" and "timed out after 0 minutes" in text
    wait_for(lambda: not training.running(student))


def test_a_stopped_job_is_not_reported(student: Config):
    job = training.start(student, 1, "echo ready; sleep 60", 5)
    wait_for(lambda: (job["dir"] / "log.txt").read_text() == "ready\n")
    training.stop(job, training.STOPPED)
    assert not training.running(student)
    assert training.check(student, 1) is None
    assert (job["dir"] / "log.txt").read_text() == "ready\n"
