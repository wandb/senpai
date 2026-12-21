"""Tests of detached student training jobs with real local processes."""

import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fastmcp.exceptions import ToolError

from senpai import tools, training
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
        stall_minutes=1,
    )
    tools.cfg = cfg
    yield cfg
    training.stop(cfg)
    del tools.cfg


def wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "Timed out waiting for training job"
        time.sleep(0.02)


def test_training_exit_reports_code_and_log(student: Config):
    meta = training.start(student, 'echo "$WANDB_ENTITY/$WANDB_PROJECT"; exit 7', 5)
    wait_for(lambda: not training.running(student))
    key, text = training.check(student)
    assert key == f"job:{meta['id']}:exit"
    assert "exit code 7" in text and "example/toy" in text


def test_training_stall_reports_once_per_log_size(student: Config):
    meta = training.start(student, "while [ ! -f go ]; do sleep 0.05; done; echo ok; sleep 60", 5)
    assert training.check(student, now=meta["started"] + 59) is None
    stalled = training.check(student, now=meta["started"] + 60)
    assert stalled[0] == f"job:{meta['id']}:stall:0"
    (student.workdir / "go").touch()
    wait_for(lambda: training.tail(student) == "ok\n")
    growth = (student.state_dir / "job" / "log.txt").stat().st_mtime
    assert training.check(student, now=growth + 59) is None
    assert training.check(student, now=growth + 60)[0] == f"job:{meta['id']}:stall:3"


def test_timeout_and_stop_kill_the_process_group(student: Config):
    meta = training.start(student, "trap '' TERM; echo $$; exec sleep 60", 5)
    wait_for(lambda: bool(training.tail(student)))
    child = int(training.tail(student))
    assert os.getpgid(child) == meta["pid"]
    key, text = training.check(student, now=meta["started"] + 300)
    assert key == f"job:{meta['id']}:timeout" and "timed out" in text
    wait_for(lambda: not training.alive(child))

    tools.run_training("sleep 60", 5)
    with pytest.raises(ToolError, match="already running"):
        tools.run_training("false", 1)
    tools.stop_training()
    with pytest.raises(ToolError, match="No training job"):
        tools.stop_training()
