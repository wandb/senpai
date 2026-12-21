"""Turn the state of GitHub into events for an agent, and remember what was delivered.

The cursor is a dict from an event's key to the time it was delivered. It is kept
in `<state_dir>/cursor.json`. Without the file every event is delivered again.
"""

import json
import time
from dataclasses import dataclass

from senpai import github
from senpai.config import Config


@dataclass
class Event:
    key: str  # names the event in the cursor
    text: str  # what the agent is told
    human: bool = False  # a human wrote it, so it is steered into a running turn


def student_of(item: dict) -> str:
    """The student named by an item's `student:` label. Blank when there is none."""
    prefix = "student:"
    names = [name for name in item["labels"] if name.startswith(prefix)]
    return names[0].removeprefix(prefix) if names else ""


def human_comments(item: dict, where: str) -> list[Event]:
    events = []
    for comment in item["comments"]:
        author, _, text = github.split_comment(comment["body"])
        if not author:
            text = f"A human commented on {where}:\n\n{text}"
            events.append(Event(f"comment:{comment['databaseId']}", text, human=True))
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
        results = [
            comment
            for comment in pr["comments"]
            if github.split_comment(comment["body"])[1] == "result"
        ]
        if results and "status:review" in pr["labels"]:
            text = github.split_comment(results[-1]["body"])[2]
            text = f"Results are ready for review on {where}:\n\n{text}"
            events.append(Event(f"comment:{results[-1]['databaseId']}", text))
        events += human_comments(pr, where)
    for issue in programme["issues"]:
        if student_of(issue):
            continue  # addressed to that student
        where = f'issue #{issue["number"]} "{issue["title"]}"'
        text = f"A human opened {where}:\n\n{issue['body']}"
        events.append(Event(f"issue:{issue['number']}", text, human=True))
        events += human_comments(issue, where)
    return idle + [event for event in events if event.key not in cursor]


ROLE_EVENTS = {"advisor": advisor_events}


def poll(cfg: Config, cursor: dict) -> list[Event]:
    """Read GitHub and return the events this agent is due."""
    return ROLE_EVENTS[cfg.role](cfg, github.programme(cfg), cursor, time.time())


def load_cursor(cfg: Config) -> dict[str, float]:
    path = cfg.state_dir / "cursor.json"
    return json.loads(path.read_text()) if path.exists() else {}


def record(cfg: Config, cursor: dict, delivered: list[Event]) -> None:
    """Mark events as delivered, in the cursor and in its file."""
    now = time.time()
    cursor.update({event.key: now for event in delivered})
    (cfg.state_dir / "cursor.json").write_text(json.dumps(cursor, indent=1))
