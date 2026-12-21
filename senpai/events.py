"""Turn GitHub and training state into events and remember what was delivered.

The cursor is a dict from an event's key to the time it was delivered. It is kept
in `<state_dir>/cursor.json`. Without the file every event is delivered again.
"""

import json
import time
from dataclasses import dataclass

from senpai import github, training
from senpai.config import Config


@dataclass
class Event:
    key: str  # names the event in the cursor
    text: str  # what the agent is told
    human: bool = False  # a human wrote it, so it is steered into a running turn


def student_of(item: dict) -> str:
    """The student named by an item's `student:` label. Blank when there is none."""
    for label in item["labels"]:
        if label.startswith("student:"):
            return label.removeprefix("student:")
    return ""


def student_experiment(cfg: Config, programme: dict) -> dict | None:
    for pr in programme["experiments"]:
        if student_of(pr) == cfg.student_name:
            return pr
    return None


def latest_comment(item: dict, kind: str) -> dict | None:
    for comment in reversed(item["comments"]):
        if github.split_comment(comment["body"])[1] == kind:
            return comment
    return None


def human_comments(item: dict, where: str) -> list[Event]:
    events = []
    for comment in item["comments"]:
        author, _, text = github.split_comment(comment["body"])
        if not author:
            text = f"A human commented on {where}:\n\n{text}"
            events.append(Event(f"comment:{comment['databaseId']}", text, human=True))
    return events


def human_issues(issues: list[dict], student: str = "") -> list[Event]:
    events = []
    for issue in issues:
        if student_of(issue) != student:
            continue
        where = f'issue #{issue["number"]} "{issue["title"]}"'
        text = f"A human opened {where}:\n\n{issue['body']}"
        events.append(Event(f"issue:{issue['number']}", text, human=True))
        events += human_comments(issue, where)
    return events


def advisor_events(
    cfg: Config, programme: dict, cursor: dict, now: float
) -> list[Event]:
    """The events the advisor is due: idle students, new results and human messages.

    A student with an experiment is dropped from the cursor, so the advisor hears
    about it as soon as it is idle again.
    """
    busy = {student_of(pr) for pr in programme["experiments"]}
    idle = []
    for student in cfg.students:
        key = f"idle:{student}"
        if student in busy:
            cursor.pop(key, None)
        elif now - cursor.get(key, float("-inf")) >= cfg.nudge_minutes * 60:
            text = f"Student {student} is idle. Assign it an experiment."
            idle.append(Event(key, text))
    events = []
    for pr in programme["experiments"]:
        where = f'pull request #{pr["number"]} "{pr["title"]}" of {student_of(pr)}'
        if "status:review" in pr["labels"] and (result := latest_comment(pr, "result")):
            text = github.split_comment(result["body"])[2]
            text = f"Results are ready for review on {where}:\n\n{text}"
            events.append(Event(f"comment:{result['databaseId']}", text))
        events += human_comments(pr, where)
    events += human_issues(programme["issues"])
    return idle + [event for event in events if event.key not in cursor]


def student_events(
    cfg: Config, programme: dict, cursor: dict, now: float, restarted: str = ""
) -> list[Event]:
    pr = student_experiment(cfg, programme)
    wip = pr is not None and "status:wip" in pr["labels"]
    events = []
    if pr is not None:
        where = f'pull request #{pr["number"]} "{pr["title"]}"'
        if wip:
            branch = pr.get("headRefName", "")
            text = f"You were assigned {where}.\nBranch: {branch}\n\n{pr['body']}"
            events.append(Event(f"assigned:{pr['number']}", text))
            if review := latest_comment(pr, "review"):
                text = github.split_comment(review["body"])[2]
                text = f"Changes were requested on {where}:\n\n{text}"
                events.append(Event(f"comment:{review['databaseId']}", text))
        if job := training.check(cfg, now):
            events.append(Event(*job))
        events += human_comments(pr, where)
    events += human_issues(programme["issues"], cfg.student_name)
    due = [event for event in events if event.key not in cursor]
    if due or not restarted or not wip:
        return due

    key = f"{restarted}:{pr['number']}"
    if key in cursor or training.running(cfg):
        return []
    text = (
        f"The controller restarted while {where} is still status:wip "
        "with no training job running. Inspect the checkout and continue."
    )
    return [Event(key, text)]


def poll(
    cfg: Config, cursor: dict, *, snapshot: dict | None = None, restarted: str = ""
) -> list[Event]:
    """Return the events this agent is due, reusing a GitHub snapshot if supplied."""
    programme = github.programme(cfg) if snapshot is None else snapshot
    now = time.time()
    if cfg.role == "student":
        return student_events(cfg, programme, cursor, now, restarted)
    return advisor_events(cfg, programme, cursor, now)


def load_cursor(cfg: Config) -> dict[str, float]:
    path = cfg.state_dir / "cursor.json"
    return json.loads(path.read_text()) if path.exists() else {}


def record(cfg: Config, cursor: dict, delivered: list[Event]) -> None:
    """Mark events as delivered, in the cursor and in its file."""
    now = time.time()
    cursor.update({event.key: now for event in delivered})
    (cfg.state_dir / "cursor.json").write_text(json.dumps(cursor, indent=1))
