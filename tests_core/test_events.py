"""Tests of the events: plain ones on hand-made data, then one on a live programme."""

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from senpai import github, tools, training
from senpai.config import Config
from senpai.events import Event, load_cursor, poll, record

WIP = ["student:alice", "status:wip"]
REVIEW = ["student:alice", "status:review"]
RESULT = "<!-- senpai student:alice -->\nval_loss 0.12"
FEEDBACK = "<!-- senpai advisor -->\nKeep the seeds."


@pytest.fixture
def advisor(tmp_path: Path) -> Config:
    return Config(
        role="advisor",
        target_repo="owner/name",
        advisor_branch="programme",
        wandb_entity="example",
        wandb_project="toy",
        students=["alice"],
        workdir=tmp_path,
        state_dir=tmp_path,
    )


@pytest.fixture
def student(advisor: Config):
    cfg = replace(advisor, role="student", student_name="alice")
    yield cfg
    if job := training.running(cfg):
        training.stop(job, training.STOPPED)


def item(
    number: int, labels: list[str], *comments: str, student: str = "", body: str = ""
) -> dict:
    """A pull request or issue as `github.programme` returns it."""
    return {
        "number": number,
        "title": "Wider",
        "body": body,
        "headRefName": "alice/programme/wider",
        "labels": labels,
        "student": student,
        "comments": [
            {"databaseId": number * 100 + n, "body": comment}
            for n, comment in enumerate(comments)
        ],
    }


def programme(*experiments: dict, issues: list[dict] | None = None) -> dict:
    return {"experiments": list(experiments), "issues": issues or []}


def keys(events: list[Event]) -> list[str]:
    return [event.key for event in events]


def test_a_reminder_is_repeated_while_it_holds(advisor: Config):
    cursor = {}
    [idle] = poll(advisor, cursor, programme())
    assert idle == Event(
        "reminder:idle:alice", "Student alice is idle. Assign it an experiment."
    )
    record(advisor, cursor, [idle])
    assert poll(advisor, cursor, programme()) == []
    cursor[idle.key] = time.time() - 31 * 60
    assert poll(advisor, cursor, programme()) == [idle]


def test_a_reminder_is_due_at_once_when_it_holds_again(advisor: Config):
    cursor = {"reminder:idle:alice": time.time(), "comment:5": 1.0}
    assert poll(advisor, cursor, programme(item(1, WIP, student="alice"))) == []
    assert cursor == {"comment:5": 1.0}
    assert keys(poll(advisor, cursor, programme())) == ["reminder:idle:alice"]


def test_the_advisor_hears_of_reviews_and_what_others_wrote(advisor: Config):
    pr = item(1, REVIEW, RESULT, FEEDBACK, "Try 64 units.", student="alice")
    where = 'pull request #1 "Wider" of alice'
    cursor = {}
    events = poll(advisor, cursor, programme(pr))
    assert events == [
        Event(
            "reminder:review:1",
            f"You have the next move on {where}. It is at status:review.",
        ),
        Event("comment:100", f"student:alice commented on {where}:\n\nval_loss 0.12"),
        Event(
            "comment:102", f"A human commented on {where}:\n\nTry 64 units.", human=True
        ),
    ]
    record(advisor, cursor, events)
    assert poll(advisor, cursor, programme(pr)) == []


def test_an_issue_goes_to_the_agent_that_it_names(advisor: Config, student: Config):
    issues = [
        item(7, [], "And dropout.", body="Try weight decay."),
        item(8, ["student:alice"], student="alice", body="Stop your run."),
    ]
    found = programme(item(1, WIP, student="bob"), issues=issues)
    advisor.students = []
    events = poll(advisor, {}, found)
    assert keys(events) == ["issue:7", "comment:700"]
    assert all(event.human for event in events)
    assert events[0].text == 'A human opened issue #7 "Wider":\n\nTry weight decay.'
    assert events[1].text == 'A human commented on issue #7 "Wider":\n\nAnd dropout.'
    assert keys(poll(student, {}, found)) == ["issue:8"]


def test_a_student_hears_of_its_next_move_and_the_answers(student: Config):
    pr = item(1, WIP, RESULT, FEEDBACK, student="alice", body="Use 32.")
    cursor = {}
    events = poll(student, cursor, programme(pr))
    assert keys(events) == ["reminder:wip:1", "comment:101"]
    assert "Branch: alice/programme/wider\n\nUse 32." in events[0].text
    record(student, cursor, events)
    assert poll(student, cursor, programme(pr)) == []

    # a closed experiment that a human opens again
    assert poll(student, cursor, programme()) == []
    assert keys(poll(student, cursor, programme(pr))) == ["reminder:wip:1"]


def test_a_student_is_not_reminded_while_its_job_runs(student: Config):
    pr = programme(item(1, WIP, student="alice"))
    job = training.start(student, 1, "while [ ! -f go ]; do sleep 0.05; done", 5)
    assert poll(student, {}, pr) == []
    (student.workdir / "go").touch()
    while training.alive(job):
        time.sleep(0.05)
    assert keys(poll(student, {}, pr)) == ["reminder:wip:1", "job:0001"]


def test_the_cursor_is_read_back_from_its_file(advisor: Config, tmp_path: Path):
    cursor = {"comment:5": 1.0}
    record(advisor, cursor, [Event("issue:7", "A human opened issue #7.")])
    assert set(cursor) == {"comment:5", "issue:7"}
    assert load_cursor(advisor) == cursor
    assert load_cursor(replace(advisor, state_dir=tmp_path / "empty")) == {}


def test_what_a_stranger_writes_is_left_out(
    advisor: Config, monkeypatch: pytest.MonkeyPatch
):
    """The test repository has no strangers, so this uses a hand-made reply."""

    def wrote(number: int, association: str, viewer: bool = False, *comments) -> dict:
        return {
            "number": number,
            "databaseId": number,
            "authorAssociation": association,
            "viewerDidAuthor": viewer,
            "labels": {"nodes": []},
            "comments": {"nodes": comments},
        }

    said = [wrote(5, "NONE"), wrote(6, "COLLABORATOR"), wrote(7, "NONE", True)]
    found = {
        "experiments": {"nodes": [wrote(1, "MEMBER", False, *said), wrote(2, "NONE")]},
        "issues": {"nodes": [wrote(3, "CONTRIBUTOR"), wrote(4, "OWNER")]},
    }
    reply = {"data": {"repository": found}}
    monkeypatch.setattr(github, "gh", lambda *command, **options: reply)
    left = github.programme(advisor)
    assert [pr["number"] for pr in left["experiments"]] == [1]
    assert [c["databaseId"] for c in left["experiments"][0]["comments"]] == [6, 7]
    assert [issue["number"] for issue in left["issues"]] == [4]


def test_a_failed_read_is_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    gh = tmp_path / "gh"
    gh.write_text('#!/bin/sh\n[ -f "$0.up" ] && echo \'{"ok": 1}\' || exit 1\n')
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setattr(time, "sleep", lambda _: (tmp_path / "gh.up").touch())
    with pytest.raises(RuntimeError, match="gh api user"):
        github.gh("user")
    assert github.gh("user", tries=2) == {"ok": 1}


def test_a_live_programme_becomes_events(cfg: Config, open_issue: Callable[..., int]):
    tools.assign_experiment("alice", "Wider hidden layer", "Width helps.", "Use 32.")
    [pr] = github.programme(cfg)["experiments"]
    alice = replace(cfg, role="student", student_name="alice")
    github.post_comment(alice, pr["number"], "val_loss 0.12")
    github.set_status(cfg, pr, "review")
    github.api(cfg, "POST", f"issues/{pr['number']}/comments", body="Try 64 units.")
    issue = open_issue("Regularise", "Try weight decay.")
    open_issue("For bob", "Stop your run.", "student:bob")

    events = poll(cfg, {}, github.programme(cfg))

    posted = github.api(cfg, "GET", f"issues/{pr['number']}/comments")
    result, human = [comment["id"] for comment in posted]
    assert [(event.key, event.human) for event in events] == [
        ("reminder:idle:bob", False),
        (f"reminder:review:{pr['number']}", False),
        (f"comment:{result}", False),
        (f"comment:{human}", True),
        (f"issue:{issue}", True),
    ]
