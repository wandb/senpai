"""Tests of the events: plain ones on hand-made data, then one on a live programme."""

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from senpai import github, tools, training
from senpai.config import Config
from senpai.events import (
    Event,
    advisor_events,
    load_cursor,
    poll,
    record,
    student_events,
)

WIP = ["student:alice", "status:wip"]
REVIEW = ["student:alice", "status:review"]
RESULT = "<!-- senpai student:alice result -->\nval_loss 0.12"


def advisor(tmp_path: Path) -> Config:
    return Config(
        role="advisor",
        target_repo="owner/name",
        advisor_branch="programme",
        wandb_entity="example",
        wandb_project="toy",
        students=["alice", "bob"],
        state_dir=tmp_path,
    )


@pytest.fixture
def student(tmp_path: Path):
    cfg = replace(
        advisor(tmp_path),
        role="student",
        student_name="alice",
        workdir=tmp_path,
        stall_minutes=1,
    )
    yield cfg
    training.stop(cfg)


def item(number: int, labels: list[str], *comments: str, body: str = "") -> dict:
    """A pull request or issue as `github.programme` returns it."""
    return {
        "number": number,
        "title": "Wider",
        "body": body,
        "labels": labels,
        "comments": [
            {"databaseId": number * 100 + n, "body": comment}
            for n, comment in enumerate(comments)
        ],
    }


def keys(events: list[Event]) -> list[str]:
    return [event.key for event in events]


def test_an_idle_student_is_reported_every_nudge_minutes(tmp_path: Path):
    cfg = advisor(tmp_path)
    programme = {
        "experiments": [item(1, ["student:alice", "status:wip"])],
        "issues": [],
    }
    [idle] = advisor_events(cfg, programme, {}, now=1000)
    assert idle == Event("idle:bob", "Student bob is idle. Assign it an experiment.")
    cursor = {"idle:bob": 1000}
    assert advisor_events(cfg, programme, cursor, now=1000 + 29 * 60) == []
    assert keys(advisor_events(cfg, programme, cursor, now=1000 + 30 * 60)) == [
        "idle:bob"
    ]


def test_a_student_is_reported_as_soon_as_its_experiment_ends(tmp_path: Path):
    cfg = advisor(tmp_path)
    cursor = {"idle:alice": 1000, "idle:bob": 1000}
    busy = {"experiments": [item(1, ["student:alice", "status:wip"])], "issues": []}
    assert advisor_events(cfg, busy, cursor, now=1001) == []
    assert cursor == {"idle:bob": 1000}
    free = {"experiments": [], "issues": []}
    assert keys(advisor_events(cfg, free, cursor, now=1002)) == ["idle:alice"]


def test_results_are_reported_once_and_only_under_review(tmp_path: Path):
    cfg = replace(advisor(tmp_path), students=[])
    wip = {
        "experiments": [item(1, ["student:alice", "status:wip"], RESULT)],
        "issues": [],
    }
    assert advisor_events(cfg, wip, {}, now=0) == []
    review = {"experiments": [item(1, REVIEW, RESULT, RESULT + "!")], "issues": []}
    [ready] = advisor_events(cfg, review, {}, now=0)
    assert ready.key == "comment:101" and not ready.human
    assert ready.text == (
        'Results are ready for review on pull request #1 "Wider" of alice:'
        "\n\nval_loss 0.12!"
    )
    assert advisor_events(cfg, review, {"comment:101": 5}, now=0) == []


def test_a_comment_without_the_marker_is_a_human_message(tmp_path: Path):
    cfg = replace(advisor(tmp_path), students=[])
    note = "<!-- senpai advisor note -->\nKeep the seeds."
    programme = {"experiments": [item(1, REVIEW, note, "Try 64 units.")], "issues": []}
    [message] = advisor_events(cfg, programme, {}, now=0)
    assert message == Event(
        "comment:101",
        'A human commented on pull request #1 "Wider" of alice:\n\nTry 64 units.',
        human=True,
    )


def test_an_issue_is_a_human_message_unless_it_names_a_student(tmp_path: Path):
    cfg = replace(advisor(tmp_path), students=[])
    labels = ["senpai:programme"]
    issues = [
        item(7, labels, "And dropout.", body="Try weight decay."),
        item(8, [*labels, "student:bob"], "Now.", body="Stop your run."),
    ]
    events = advisor_events(cfg, {"experiments": [], "issues": issues}, {}, now=0)
    assert keys(events) == ["issue:7", "comment:700"]
    assert all(event.human for event in events)
    assert events[0].text == 'A human opened issue #7 "Wider":\n\nTry weight decay.'
    assert events[1].text == 'A human commented on issue #7 "Wider":\n\nAnd dropout.'


def test_student_events_cover_assignment_review_human_and_restart(student: Config):
    review = "<!-- senpai advisor review -->\nTry 64 units."
    pr = item(1, WIP, review, "Try weight decay.", body="Use 32.")
    pr["headRefName"] = "alice/programme/wider"
    issues = [
        item(7, ["senpai:programme"], "For advisor."),
        item(8, ["senpai:programme", "student:bob"], "For bob."),
        item(9, ["senpai:programme", "student:alice"], body="Stop your run."),
    ]
    programme = {"experiments": [pr], "issues": issues}
    events = student_events(student, programme, {}, now=0)
    assert [(e.key, e.human) for e in events] == [
        ("assigned:1", False),
        ("comment:100", False),
        ("comment:101", True),
        ("issue:9", True),
    ]
    assert "alice/programme/wider" in events[0].text and "Use 32." in events[0].text
    cursor = {e.key: 1.0 for e in events}
    [restarted] = poll(student, cursor, snapshot=programme, restarted="restarted:boot1")
    assert restarted.key == "restarted:boot1:1"
    pr["labels"] = REVIEW
    assert poll(student, cursor, snapshot=programme, restarted="restarted:boot1") == []


def test_student_events_include_training_exit(student: Config):
    meta = training.start(student, "exit 7", 5)
    os.waitpid(meta["pid"], 0)
    assert student_events(student, {"experiments": [], "issues": []}, {}, now=0) == []
    [event] = student_events(student, {"experiments": [item(1, WIP)], "issues": []}, {"assigned:1": 1}, now=0)
    assert event.key == f"job:{meta['id']}:exit" and "exit code 7" in event.text


def test_the_cursor_is_read_back_from_its_file(tmp_path: Path):
    cfg = advisor(tmp_path)
    cursor = {"comment:5": 1.0}
    record(cfg, cursor, [Event("idle:bob", "Student bob is idle.")])
    assert set(cursor) == {"comment:5", "idle:bob"}
    assert load_cursor(cfg) == cursor
    assert load_cursor(replace(cfg, state_dir=tmp_path / "empty")) == {}


def test_a_live_programme_becomes_events(cfg: Config, open_issue: Callable[..., int]):
    tools.assign_experiment("alice", "Wider hidden layer", "Width helps.", "Use 32.")
    [pr] = github.open_experiments(cfg)
    alice = replace(cfg, role="student", student_name="alice")
    github.post_comment(alice, pr["number"], "result", "val_loss 0.12")
    github.set_status(cfg, pr, "review")
    github.api(cfg, "POST", f"issues/{pr['number']}/comments", body="Try 64 units.")
    issue = open_issue("Regularise", "Try weight decay.")
    open_issue("For bob", "Stop your run.", "student:bob")

    events = poll(cfg, {})

    posted = github.api(cfg, "GET", f"issues/{pr['number']}/comments")
    result, human = [comment["id"] for comment in posted]
    assert [(event.key, event.human) for event in events] == [
        ("idle:bob", False),
        (f"comment:{result}", False),
        (f"comment:{human}", True),
        (f"issue:{issue}", True),
    ]
    where = f'pull request #{pr["number"]} "Wider hidden layer" of alice'
    assert (
        events[1].text == f"Results are ready for review on {where}:\n\nval_loss 0.12"
    )
    assert events[2].text == f"A human commented on {where}:\n\nTry 64 units."
    assert (
        events[3].text
        == f'A human opened issue #{issue} "Regularise":\n\nTry weight decay.'
    )
