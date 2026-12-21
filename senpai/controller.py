"""The controller loop: poll for events and deliver them to the agent in turns."""

import subprocess
import time
import uuid

from senpai import events, github, training
from senpai.config import Config
from senpai.pi import Turn, console, run_turn, write_system_prompt

MAX_ABORTED_TURNS = 3  # this many aborted turns in a row stop the controller
MAX_FOLLOW_UPS = 2  # per assignment revision


def git(cfg: Config, *command: str, check: bool = True) -> int:
    command = ["git", "-C", cfg.workdir, *command]
    return subprocess.run(command, check=check).returncode


def git_output(cfg: Config, *command: str) -> str:
    output = subprocess.check_output(["git", "-C", cfg.workdir, *command], text=True)
    return output.strip()


def checkout(cfg: Config) -> None:
    """Start on the advisor branch, keeping a student's checkout on restart.

    The advisor creates the advisor branch from the base branch when it is missing.
    """
    fresh = not (cfg.workdir / ".git").exists()
    if fresh:
        # the clone, and the pushes the agent makes from it, use the login of `gh`
        helper = "credential.helper=!gh auth git-credential"
        url = f"https://github.com/{cfg.target_repo}.git"
        subprocess.run(["git", "clone", "-c", helper, url, cfg.workdir], check=True)
    git(cfg, "fetch", "origin")
    branch = cfg.advisor_branch
    if cfg.role == "advisor":
        remote = f"refs/remotes/origin/{branch}"
        if git(cfg, "show-ref", "--verify", "--quiet", remote, check=False):
            git(cfg, "push", "origin", f"origin/{cfg.base_branch}:refs/heads/{branch}")
    if fresh or cfg.role == "advisor":
        git(cfg, "checkout", branch)


def sync_student(cfg: Config, snapshot: dict) -> None:
    """Keep the checkout and training job tied to the current assignment."""
    pr = events.student_experiment(cfg, snapshot)
    current = git_output(cfg, "branch", "--show-current")
    if pr is None:
        training.stop(cfg)
        if current != cfg.advisor_branch:
            git(cfg, "checkout", "-f", cfg.advisor_branch)
        return

    branch = pr["headRefName"]
    if current == branch:
        return
    training.stop(cfg)
    git(cfg, "fetch", "origin", branch)
    local = f"refs/heads/{branch}"
    if git(cfg, "show-ref", "--verify", "--quiet", local, check=False):
        git(cfg, "checkout", "-f", "-b", branch, f"origin/{branch}")
    else:
        git(cfg, "checkout", "-f", branch)


def session_scope(cfg: Config, snapshot: dict) -> str:
    if cfg.role == "student" and (pr := events.student_experiment(cfg, snapshot)):
        return f"{cfg.name}/pr-{pr['number']}"
    return cfg.name


def session_id(cfg: Config, scope: str) -> str:
    """The pi session of a scope. It is the same after a restart."""
    name = f"{cfg.target_repo}/{cfg.advisor_branch}/{scope}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def follow_up(cfg: Config, snapshot: dict, cursor: dict) -> events.Event | None:
    """Nudge a student that settled without starting training or submitting a result."""
    if cfg.role != "student":
        return None
    pr = events.student_experiment(cfg, snapshot)
    if pr is None or "status:wip" not in pr["labels"] or training.running(cfg):
        return None
    review = events.latest_comment(pr, "review")
    rev = review["databaseId"] if review else 0
    result = events.latest_comment(pr, "result")
    if result and result["databaseId"] > rev:
        return None
    for attempt in range(1, MAX_FOLLOW_UPS + 1):
        key = f"followup:{pr['number']}:{rev}:{attempt}"
        if key not in cursor:
            text = (
                f'Pull request #{pr["number"]} "{pr["title"]}" is still status:wip, '
                "with no training job running and no result submitted. Continue the work, "
                "start training, submit your result, or post a comment explaining "
                "why you stopped."
            )
            return events.Event(key, text)
    return None


def deliver(
    cfg: Config, cursor: dict, due: list[events.Event], scope: str | None = None
) -> Turn:
    """Run one turn on the due events. Record what reached the agent if it settles."""
    sent = list(due)

    def human_messages() -> list[str]:
        known = {event.key for event in sent}
        new = [e for e in events.poll(cfg, cursor) if e.human and e.key not in known]
        sent.extend(new)
        return [event.text for event in new]

    console.print("events: " + ", ".join(event.key for event in due))
    prompt = "\n\n---\n\n".join(event.text for event in due)
    turn = run_turn(cfg, session_id(cfg, scope or cfg.name), prompt, human_messages)
    if not turn.aborted:
        events.record(cfg, cursor, sent[: len(due) + turn.steered])
    return turn


def run(cfg: Config) -> None:
    """Run one controller until it is killed, or until too many turns abort in a row."""
    checkout(cfg)
    write_system_prompt(cfg)
    cursor = events.load_cursor(cfg)
    boot = f"restarted:{uuid.uuid4().hex[:8]}"
    settled = False
    aborted = 0
    while aborted < MAX_ABORTED_TURNS:
        snapshot = github.programme(cfg)
        if cfg.role == "student":
            sync_student(cfg, snapshot)
        due = events.poll(cfg, cursor, snapshot=snapshot, restarted=boot)
        if not due and settled and (nudge := follow_up(cfg, snapshot, cursor)):
            due.append(nudge)
        if not due:
            boot = ""
            settled = False
            time.sleep(cfg.poll_seconds)
            continue
        turn = deliver(cfg, cursor, due, scope=session_scope(cfg, snapshot))
        settled = not turn.aborted
        if settled:
            aborted = 0
            boot = ""
        else:
            aborted += 1
    raise RuntimeError(f"{MAX_ABORTED_TURNS} turns in a row were aborted")
