"""Offline student controller tests and live tests with a real repository and model."""

import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from senpai import github, training
from senpai.config import Config
from senpai.controller import checkout, deliver, git, run, session_id, sync_student
from senpai.events import load_cursor, poll
from senpai.pi import PACKAGE, write_system_prompt


@pytest.fixture
def student(tmp_path: Path):
    """A student whose clone comes from a local remote with two experiments."""
    cfg = Config(
        role="student",
        student_name="alice",
        target_repo="owner/name",
        advisor_branch="programme",
        wandb_entity="example",
        wandb_project="toy",
        workdir=tmp_path / "target",
        state_dir=tmp_path / "state",
    )
    cfg.workdir.mkdir()
    git(cfg, "init", "--bare", "../origin.git")
    git(cfg, "init", "-b", cfg.advisor_branch)
    git(cfg, "config", "user.name", "Alice")
    git(cfg, "config", "user.email", "alice@example.com")
    git(cfg, "config", "commit.gpgsign", "false")
    git(cfg, "commit", "--allow-empty", "-m", "Base")
    git(cfg, "remote", "add", "origin", "../origin.git")
    git(cfg, "push", "origin", "HEAD:refs/heads/alice/1", "HEAD:refs/heads/alice/2")
    yield cfg
    if job := training.running(cfg):
        training.stop(job, training.STOPPED)


def experiment(number: int) -> dict:
    return {"number": number, "headRefName": f"alice/{number}"}


def test_a_student_keeps_its_checkout_and_job_within_an_experiment(student: Config):
    sync_student(student, experiment(1))
    assert git(student, "branch", "--show-current") == "alice/1"
    notes = student.workdir / "notes.txt"
    notes.write_text("Not committed.")
    training.start(student, 1, "sleep 60", 5)
    git(student, "checkout", "--detach")

    checkout(student)  # a restart
    sync_student(student, experiment(1))

    assert git(student, "branch", "--show-current") == ""
    assert notes.exists() and training.running(student)


def test_a_new_experiment_starts_clean_and_stops_the_old_job(student: Config):
    sync_student(student, experiment(1))
    (student.workdir / "notes.txt").write_text("Not committed.")
    git(
        student,
        "branch",
        "alice/2",
        git(student, "commit-tree", "HEAD^{tree}", "-m", "Old"),
    )
    training.start(student, 1, "sleep 60", 5)

    sync_student(student, experiment(2))

    assert git(student, "branch", "--show-current") == "alice/2"
    assert git(student, "log", "-1", "--format=%s") == "Base"
    assert git(student, "status", "--porcelain") == ""
    assert not training.running(student)


def test_a_closed_experiment_stops_its_job(student: Config):
    sync_student(student, experiment(1))
    training.start(student, 1, "sleep 60", 5)
    sync_student(student, None)
    assert not training.running(student)


def test_a_student_has_one_session_per_experiment(student: Config):
    sessions = [session_id(student, pr) for pr in (None, experiment(1), experiment(2))]
    assert len(set(sessions)) == 3
    assert session_id(student, experiment(1)) == sessions[1]


def test_agents_do_not_share_directories(student: Config):
    blank = {"workdir": None, "state_dir": None}
    alice = replace(student, **blank)
    advisor = replace(student, role="advisor", student_name="", **blank)
    assert alice.workdir == Path("target/alice").resolve()
    assert alice.state_dir == Path("state/alice").resolve()
    assert advisor.workdir == Path("target/advisor").resolve()
    assert advisor.state_dir == Path("state/advisor").resolve()
    with pytest.raises(ValueError, match="student_name"):
        replace(student, student_name="")


def notes(cfg: Config, number: int) -> list[str]:
    """The texts of the advisor's comments on a pull request or issue."""
    posted = github.api(cfg, "GET", f"issues/{number}/comments")
    split = [github.split_comment(comment["body"]) for comment in posted]
    return [text for author, text in split if author == "advisor"]


def test_a_student_waits_for_the_advisor_to_create_the_branch(
    cfg: Config, tmp_path: Path
):
    advisor = replace(
        cfg,
        advisor_branch=f"{cfg.advisor_branch}-new",
        workdir=tmp_path / "advisor",
        poll_seconds=1,
    )
    student = replace(
        advisor, role="student", student_name="alice", workdir=tmp_path / "alice"
    )
    late = threading.Timer(3, checkout, [advisor])
    late.start()
    checkout(student)
    late.join()
    for clone in (advisor, student):
        assert git(clone, "branch", "--show-current") == clone.advisor_branch
        assert (clone.workdir / "program.md").exists()


def test_the_advisor_process_assigns_an_idle_student(cfg: Config, tmp_path: Path):
    state_dir = tmp_path / "advisor-state"
    launch = {
        "target_repo": cfg.target_repo,
        "advisor_branch": cfg.advisor_branch,
        "wandb_entity": "example",
        "wandb_project": "toy",
        "students": ["alice"],
        "workdir": str(tmp_path / "clone"),
        "state_dir": str(state_dir),
        "advisor_model": cfg.advisor_model,
        "poll_seconds": 2,
    }
    (tmp_path / "launch.yaml").write_text(yaml.safe_dump(launch))
    command = [sys.executable, "-m", "senpai", "--role", "advisor"]
    command += ["--config_path", tmp_path / "launch.yaml"]
    with (tmp_path / "advisor.log").open("w") as log:
        advisor = subprocess.Popen(
            command, cwd=PACKAGE.parent, stdout=log, stderr=subprocess.STDOUT
        )
        deadline = time.monotonic() + 300
        # the cursor file appears when the first turn has settled
        while not (state_dir / "cursor.json").exists() and time.monotonic() < deadline:
            assert advisor.poll() is None, (tmp_path / "advisor.log").read_text()
            time.sleep(2)
        advisor.terminate()
        advisor.wait()
    [pr] = github.programme(cfg)["experiments"]
    assert sorted(pr["labels"]) == ["status:wip", "student:alice"]
    assert pr["headRefName"].startswith(f"alice/{cfg.advisor_branch}/")
    assert list(json.loads((state_dir / "cursor.json").read_text())) == [
        "reminder:idle:alice"
    ]


def test_a_human_message_is_steered_into_a_running_turn(
    cfg: Config, open_issue: Callable[..., int]
):
    cfg.students, cfg.poll_seconds = [], 1
    write_system_prompt(cfg)
    slow = open_issue("A slow task", "Run the shell command `sleep 10`.")
    due = poll(cfg, {}, github.programme(cfg))
    late = open_issue(
        "A second task",
        "Use the comment tool to post the word banana on this issue.",
    )
    cursor = {}

    turn = deliver(cfg, cursor, due, session_id(cfg, None))

    assert [event.key for event in due] == [f"issue:{slow}"]
    assert turn.steered == 1
    assert set(cursor) == {f"issue:{slow}", f"issue:{late}"}
    assert load_cursor(cfg) == cursor
    assert "banana" in " ".join(notes(cfg, late)).lower()
    assert poll(cfg, cursor, github.programme(cfg)) == []


def test_three_failed_turns_stop_the_controller(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-key")
    hasty = replace(
        cfg,
        students=["alice"],
        workdir=cfg.workdir / "clone",
        poll_seconds=1,
    )
    with pytest.raises(RuntimeError, match="3 turns in a row failed"):
        run(hasty)
    assert load_cursor(hasty) == {}
