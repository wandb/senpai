"""Offline student controller tests and live tests with a real repository and model."""

import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from senpai import github, training
from senpai.config import Config
from senpai.controller import (
    checkout,
    deliver,
    follow_up,
    git,
    git_output,
    run,
    session_scope,
    sync_student,
)
from senpai.events import load_cursor, poll, record
from senpai.pi import PACKAGE, write_system_prompt


@pytest.fixture
def student(tmp_path: Path):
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
    cfg.state_dir.mkdir()
    yield cfg
    training.stop(cfg)


def assignment(number: int) -> dict:
    pr = {
        "number": number,
        "title": "Wider",
        "body": "Try more units.",
        "headRefName": f"alice/{number}",
        "labels": ["student:alice", "status:wip"],
        "comments": [],
    }
    return {"experiments": [pr], "issues": []}


def init_repo(cfg: Config) -> None:
    git(cfg, "init", "--bare", "../origin.git")
    git(cfg, "init", "-b", cfg.advisor_branch)
    git(cfg, "config", "user.name", "Alice")
    git(cfg, "config", "user.email", "alice@example.com")
    git(cfg, "config", "commit.gpgsign", "false")
    git(cfg, "commit", "--allow-empty", "-m", "Base")
    git(cfg, "remote", "add", "origin", "../origin.git")
    git(
        cfg, "push", "origin", cfg.advisor_branch,
        "HEAD:refs/heads/alice/1", "HEAD:refs/heads/alice/2",
    )


def test_student_sync_and_restart_manage_branch_and_job(student: Config):
    init_repo(student)
    assert session_scope(student, assignment(1)) == "alice/pr-1"
    assert session_scope(student, {"experiments": []}) == "alice"

    sync_student(student, assignment(1))
    assert git_output(student, "branch", "--show-current") == "alice/1"
    (student.workdir / "train.py").write_text("epochs = 10\n")
    job = training.start(student, "sleep 60", 5)

    checkout(student)
    sync_student(student, assignment(1))
    assert git_output(student, "branch", "--show-current") == "alice/1"
    assert training.running(student)

    sync_student(student, {"experiments": []})
    assert not training.alive(job["pid"])
    assert git_output(student, "branch", "--show-current") == "programme"


def test_student_follow_ups_stop_after_two_per_revision(student: Config):
    snapshot = assignment(1)
    [pr] = snapshot["experiments"]
    cursor = {}
    for attempt in (1, 2):
        event = follow_up(student, snapshot, cursor)
        assert event.key == f"followup:1:0:{attempt}"
        record(student, cursor, [event])
    assert follow_up(student, snapshot, cursor) is None

    pr["comments"].append({"databaseId": 12, "body": "<!-- senpai advisor review -->\nRetry."})
    assert follow_up(student, snapshot, cursor).key == "followup:1:12:1"
    training.start(student, "sleep 60", 5)
    assert follow_up(student, snapshot, cursor) is None


def notes(cfg: Config, number: int) -> list[str]:
    """The texts of the advisor's comments on a pull request or issue."""
    posted = github.api(cfg, "GET", f"issues/{number}/comments")
    split = [github.split_comment(comment["body"]) for comment in posted]
    return [text for author, _, text in split if author == "advisor"]


def test_checkout_clones_and_creates_a_missing_advisor_branch(cfg: Config):
    new = replace(
        cfg, advisor_branch=f"{cfg.advisor_branch}-new", workdir=cfg.workdir / "clone"
    )
    checkout(new)
    checkout(new)  # a restart finds the clone
    github.delete_branch(new, new.advisor_branch)  # fails when it was not created
    head = subprocess.run(
        ["git", "-C", new.workdir, "branch", "--show-current"],
        capture_output=True,
        text=True,
    )
    assert head.stdout.strip() == new.advisor_branch
    assert (new.workdir / "program.md").exists()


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
    [pr] = github.open_experiments(cfg)
    assert sorted(github.label_names(pr)) == ["status:wip", "student:alice"]
    assert pr["head"]["ref"].startswith(f"alice/{cfg.advisor_branch}/")
    assert list(json.loads((state_dir / "cursor.json").read_text())) == ["idle:alice"]


def test_a_human_message_is_steered_into_a_running_turn(
    cfg: Config, open_issue: Callable[..., int]
):
    cfg.students, cfg.poll_seconds = [], 1
    write_system_prompt(cfg)
    slow = open_issue("A slow task", "Run the shell command `sleep 10`.")
    due = poll(cfg, {})
    late = open_issue(
        "A second task",
        "Use the comment tool to post the word banana on this issue.",
    )
    cursor = {}

    turn = deliver(cfg, cursor, due)

    assert [event.key for event in due] == [f"issue:{slow}"]
    assert turn.steered == 1
    assert set(cursor) == {f"issue:{slow}", f"issue:{late}"}
    assert load_cursor(cfg) == cursor
    assert "banana" in " ".join(notes(cfg, late)).lower()
    assert poll(cfg, cursor) == []


def test_three_aborted_turns_stop_the_controller(cfg: Config):
    hasty = replace(
        cfg,
        students=["alice"],
        workdir=cfg.workdir / "clone",
        poll_seconds=1,
        turn_deadline_minutes=0.02,
    )
    with pytest.raises(RuntimeError, match="3 turns in a row were aborted"):
        run(hasty)
    assert load_cursor(hasty) == {}
