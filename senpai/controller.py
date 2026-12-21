"""The controller loop: poll for events and deliver them to the agent in turns."""

import subprocess
import time
import uuid

from senpai import events
from senpai.config import Config
from senpai.pi import Turn, console, run_turn, write_system_prompt

MAX_ABORTED_TURNS = 3  # this many aborted turns in a row stop the controller


def git(cfg: Config, *command: str, check: bool = True) -> int:
    command = ["git", "-C", cfg.workdir, *command]
    return subprocess.run(command, check=check).returncode


def checkout(cfg: Config) -> None:
    """Clone the target repository into the working directory, on the advisor branch.

    The advisor creates the advisor branch from the base branch when it is missing.
    """
    if not (cfg.workdir / ".git").exists():
        # the clone, and the pushes the agent makes from it, use the login of `gh`
        helper = "credential.helper=!gh auth git-credential"
        url = f"https://github.com/{cfg.target_repo}.git"
        subprocess.run(["git", "clone", "-c", helper, url, cfg.workdir], check=True)
    git(cfg, "fetch", "origin")
    branch = cfg.advisor_branch
    remote = f"refs/remotes/origin/{branch}"
    missing = git(cfg, "show-ref", "--verify", "--quiet", remote, check=False)
    if missing and cfg.role == "advisor":
        git(cfg, "push", "origin", f"origin/{cfg.base_branch}:refs/heads/{branch}")
    git(cfg, "checkout", branch)


def session_id(cfg: Config, scope: str) -> str:
    """The pi session of a scope. It is the same after a restart."""
    name = f"{cfg.target_repo}/{cfg.advisor_branch}/{scope}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def deliver(cfg: Config, cursor: dict, due: list[events.Event]) -> Turn:
    """Run one turn on the due events. Record what reached the agent if it settles."""
    sent = list(due)

    def human_messages() -> list[str]:
        known = {event.key for event in sent}
        new = [e for e in events.poll(cfg, cursor) if e.human and e.key not in known]
        sent.extend(new)
        return [event.text for event in new]

    console.print("events: " + ", ".join(event.key for event in due))
    prompt = "\n\n---\n\n".join(event.text for event in due)
    turn = run_turn(cfg, session_id(cfg, cfg.name), prompt, human_messages)
    if not turn.aborted:
        events.record(cfg, cursor, sent[: len(due) + turn.steered])
    return turn


def run(cfg: Config) -> None:
    """Run one controller until it is killed, or until too many turns abort in a row."""
    checkout(cfg)
    write_system_prompt(cfg)
    cursor = events.load_cursor(cfg)
    aborted = 0
    while aborted < MAX_ABORTED_TURNS:
        due = events.poll(cfg, cursor)
        if not due:
            time.sleep(cfg.poll_seconds)
            continue
        aborted = aborted + 1 if deliver(cfg, cursor, due).aborted else 0
    raise RuntimeError(f"{MAX_ABORTED_TURNS} turns in a row were aborted")
