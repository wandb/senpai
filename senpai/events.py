"""Turn GitHub and training state into events and remember what was delivered.

A reminder says that this agent has the next move. It is repeated for as long as
that is true. Every other event is delivered once.

The cursor is a dict from an event's key to the time it was delivered. It is kept
in `<state_dir>/cursor.json`. Without the file every event is delivered again.
"""

import json
import time
from dataclasses import dataclass

from senpai import github, training
from senpai.config import Config, save

REMINDER = "reminder:"  # the keys of reminders start with this


@dataclass
class Event:
    key: str  # names the event in the cursor
    text: str  # what the agent is told
    human: bool = False  # a human wrote it, so it is steered into a running turn


def comments(cfg: Config, item: dict, where: str) -> list[Event]:
    """The comments on a pull request or issue that this agent did not write."""
    events = []
    for comment in item["comments"]:
        author, text = github.split_comment(comment["body"])
        if author != cfg.author:
            text = f"{author or 'A human'} commented on {where}:\n\n{text}"
            events.append(Event(f"comment:{comment['databaseId']}", text, not author))
    return events


def issues(cfg: Config, programme: dict) -> list[Event]:
    """The issues for this agent. The advisor gets those without a student's label."""
    events = []
    for issue in programme["issues"]:
        if issue["student"] == cfg.student_name:
            where = f'issue #{issue["number"]} "{issue["title"]}"'
            text = f"A human opened {where}:\n\n{issue['body']}"
            events.append(Event(f"issue:{issue['number']}", text, human=True))
            events += comments(cfg, issue, where)
    return events


def advisor_events(cfg: Config, programme: dict) -> list[Event]:
    events = []
    busy = {pr["student"] for pr in programme["experiments"]}
    for student in cfg.students:
        if student not in busy:
            text = f"Student {student} is idle. Assign it an experiment."
            events.append(Event(f"{REMINDER}idle:{student}", text))
    for pr in programme["experiments"]:
        where = f'pull request #{pr["number"]} "{pr["title"]}" of {pr["student"]}'
        if "status:review" in pr["labels"]:
            text = f"You have the next move on {where}. It is at status:review."
            events.append(Event(f"{REMINDER}review:{pr['number']}", text))
        events += comments(cfg, pr, where)
    return events + issues(cfg, programme)


def student_events(cfg: Config, programme: dict) -> list[Event]:
    events = []
    if pr := github.experiment_of(programme, cfg.student_name):
        where = f'pull request #{pr["number"]} "{pr["title"]}"'
        if "status:wip" in pr["labels"] and not training.running(cfg):
            text = (
                f"You have the next move on {where}. It is at status:wip and no "
                f"training job is running.\nBranch: {pr['headRefName']}\n\n{pr['body']}"
            )
            events.append(Event(f"{REMINDER}wip:{pr['number']}", text))
        if news := training.check(cfg, pr["number"]):
            events.append(Event(*news))
        events += comments(cfg, pr, where)
    return events + issues(cfg, programme)


def poll(cfg: Config, cursor: dict, programme: dict) -> list[Event]:
    """The events this agent is due. Forgets the reminders that no longer hold."""
    if cfg.role == "advisor":
        events = advisor_events(cfg, programme)
    else:
        events = student_events(cfg, programme)
    for key in cursor.keys() - {event.key for event in events}:
        if key.startswith(REMINDER):
            del cursor[key]
    repeat_after = time.time() - cfg.nudge_minutes * 60
    return [
        event
        for event in events
        if event.key not in cursor
        or (event.key.startswith(REMINDER) and cursor[event.key] <= repeat_after)
    ]


def load_cursor(cfg: Config) -> dict[str, float]:
    path = cfg.state_dir / "cursor.json"
    return json.loads(path.read_text()) if path.exists() else {}


def record(cfg: Config, cursor: dict, delivered: list[Event]) -> None:
    """Mark events as delivered, in the cursor and in its file."""
    now = time.time()
    cursor.update({event.key: now for event in delivered})
    save(cfg.state_dir / "cursor.json", json.dumps(cursor, indent=1))
