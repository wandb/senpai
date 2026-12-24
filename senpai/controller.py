"""The controller loop: poll for events and deliver them to the agent in turns."""

import subprocess
import time
import uuid

from senpai import events, github, training
from senpai.config import Config
from senpai.pi import Turn, console, run_turn, write_system_prompt

MAX_FAILED_TURNS = 3  # this many failed turns in a row stop the controller


def git(cfg: Config, *command: str) -> str:
    command = ["git", "-C", cfg.workdir, *command]
    return subprocess.check_output(command, text=True).strip()


def checkout(cfg: Config) -> None:
    """Clone the target on the advisor branch. A restart keeps the clone as it is.

    The advisor creates a missing advisor branch, and a student waits for it.
    """
    if (cfg.workdir / ".git").exists():
        return
    if cfg.role == "advisor" and not github.advisor_branch_exists(cfg):
        github.create_advisor_branch(cfg)
    while not github.advisor_branch_exists(cfg):
        console.print(f"waiting for the branch {cfg.advisor_branch}")
        time.sleep(cfg.poll_seconds)
    # the clone, and the pushes the agent makes from it, use the login of `gh`
    command = ["git", "clone", "-c", "credential.helper=!gh auth git-credential"]
    command += ["--branch", cfg.advisor_branch]
    command += [f"https://github.com/{cfg.target_repo}.git", cfg.workdir]
    subprocess.run(command, check=True)


def sync_student(cfg: Config, pr: dict | None) -> None:
    """Move the checkout to a new experiment, and stop the job of an old one.

    The clone remembers its experiment, so the student is free to change branches.
    """
    job = training.running(cfg)
    if job and (pr is None or job["pr"] != pr["number"]):
        training.stop(job, training.STOPPED)
    if pr is None:
        return
    number, branch = str(pr["number"]), pr["headRefName"]
    if git(cfg, "config", "--default", "", "senpai.experiment") != number:
        git(cfg, "fetch", "origin", branch)
        git(cfg, "checkout", "-f", "-B", branch, f"origin/{branch}")
        git(cfg, "clean", "-fd")
        git(cfg, "config", "senpai.experiment", number)


def session_id(cfg: Config, pr: dict | None) -> str:
    """The pi session of an agent, or of a student's experiment. Restarts keep it."""
    scope = f"{cfg.name}/pr-{pr['number']}" if pr else cfg.name
    name = f"{cfg.target_repo}/{cfg.advisor_branch}/{scope}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def deliver(cfg: Config, cursor: dict, due: list[events.Event], session: str) -> Turn:
    """Run one turn on the due events. Record what reached the agent unless it fails."""
    sent = list(due)

    def human_messages() -> list[str]:
        known = {event.key for event in sent}
        found = events.poll(cfg, cursor, github.programme(cfg))
        new = [event for event in found if event.human and event.key not in known]
        sent.extend(new)
        return [event.text for event in new]

    console.print("events: " + ", ".join(event.key for event in due))
    prompt = "\n\n---\n\n".join(event.text for event in due)
    turn = run_turn(cfg, session, prompt, human_messages)
    if not turn.failed:
        events.record(cfg, cursor, sent[: len(due) + turn.steered])
    return turn


def run(cfg: Config) -> None:
    """Run one controller until it is killed, or until too many turns fail in a row."""
    checkout(cfg)
    write_system_prompt(cfg)
    cursor = events.load_cursor(cfg)
    failed = 0
    while failed < MAX_FAILED_TURNS:
        programme = github.programme(cfg)
        pr = None
        if cfg.role == "student":
            pr = github.experiment_of(programme, cfg.student_name)
            sync_student(cfg, pr)
        due = events.poll(cfg, cursor, programme)
        if not due:
            time.sleep(cfg.poll_seconds)
            continue
        turn = deliver(cfg, cursor, due, session_id(cfg, pr))
        failed = failed + 1 if turn.failed else 0
    raise RuntimeError(f"{failed} turns in a row failed, the last one: {turn.failed}")
