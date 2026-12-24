"""Detached training jobs, one at a time, that outlive the turn and the controller.

Each job has a directory `<state_dir>/jobs/<id>` with its record `job.json`, its
output `log.txt`, and `outcome`, which says how it ended.
"""

import fcntl
import json
import os
import signal
import subprocess
import time
from collections import deque
from contextlib import suppress
from pathlib import Path

from senpai.config import Config, save

WRAPPER = 'sh -c "$1"; echo "exit code $?" > "$2"'
STOPPED = "stopped"  # the outcome of a job that nobody needs to hear about
STOP_SECONDS = 25  # a job gets this long to end after SIGTERM, and after SIGKILL
LOG_LINES = 80  # how much of the log the student is shown


def start(cfg: Config, pr: int, command: str, timeout_minutes: float) -> dict:
    """Start a job for a pull request in the target checkout."""
    jobs = cfg.state_dir / "jobs"
    job = jobs / f"{len(list(jobs.glob('*'))) + 1:04}"
    job.mkdir(parents=True)
    env = {
        "WANDB_ENTITY": cfg.wandb_entity,
        "WANDB_PROJECT": cfg.wandb_project,
        "PYTHONUNBUFFERED": "1",  # else a healthy run looks stalled
    }
    with (job / "log.txt").open("w") as log:
        # the job inherits the lock, and holds it until its last process has ended
        fcntl.flock(log, fcntl.LOCK_EX)
        process = subprocess.Popen(
            ["sh", "-c", WRAPPER, "_", command, job / "outcome"],
            cwd=cfg.workdir,
            env=os.environ | env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    record = {
        "pr": pr,
        "command": command,
        "pid": process.pid,
        "started": time.time(),
        "timeout_minutes": timeout_minutes,
    }
    save(job / "job.json", json.dumps(record))
    return record | {"dir": job}


def latest(cfg: Config) -> dict | None:
    """The record and the directory of the newest job."""
    path = max(cfg.state_dir.glob("jobs/*/job.json"), default=None)
    return json.loads(path.read_text()) | {"dir": path.parent} if path else None


def alive(job: dict) -> bool:
    """Whether a process of the job still holds the lock on its log."""
    with (job["dir"] / "log.txt").open() as log:
        try:
            fcntl.flock(log, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def running(cfg: Config) -> dict | None:
    job = latest(cfg)
    return job if job and alive(job) else None


def stop(job: dict, outcome: str) -> None:
    """End every process of a job, politely at first."""
    (job["dir"] / "outcome").write_text(outcome)
    # the job can end by itself just before a signal; macOS then says EPERM
    with suppress(ProcessLookupError, PermissionError):
        for sent in (signal.SIGTERM, signal.SIGKILL):
            os.killpg(job["pid"], sent)
            deadline = time.time() + STOP_SECONDS
            while alive(job) and time.time() < deadline:
                time.sleep(0.1)


def tail(log: Path) -> str:
    with log.open(errors="replace") as lines:
        return "".join(deque(lines, maxlen=LOG_LINES))


def check(cfg: Config, pr: int) -> tuple[str, str] | None:
    """The event key and text when the job of a pull request has ended or stalled.

    A job that is past its time limit is stopped here.
    """
    job = latest(cfg)
    if job is None or job["pr"] != pr:
        return None
    name, log, outcome = job["dir"].name, job["dir"] / "log.txt", job["dir"] / "outcome"
    minutes = job["timeout_minutes"]
    if alive(job) and time.time() - job["started"] > minutes * 60:
        stop(job, f"timed out after {minutes:g} minutes")
    if alive(job):
        written = log.stat()
        if time.time() - written.st_mtime < cfg.stall_minutes * 60:
            return None
        key = f"job:{name}:stall:{written.st_size}"
        news = f"has written nothing to its log for {cfg.stall_minutes:g} minutes"
    else:
        ending = outcome.read_text().strip() if outcome.exists() else "killed"
        if ending == STOPPED:
            return None
        key, news = f"job:{name}", f"has ended: {ending}"
    command = job["command"]
    return key, f"Training job {name} {news}.\nCommand: {command}\n\n{tail(log)}"
