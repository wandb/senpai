"""One detached training job per student, tracked across controller restarts."""

import json
import os
import shutil
import signal
import subprocess
import time
import uuid
from collections import deque
from contextlib import suppress

from senpai.config import Config

WRAPPER = r"""
trap "" HUP
sh -c "$1"
code=$?
printf "%d\n" "$code" > "$2.tmp" && mv "$2.tmp" "$2"
"""


def _reap(pid: int) -> None:
    # macOS needs an exited wrapper reaped before we signal its process group.
    with suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def alive(pid: int) -> bool:
    _reap(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def running(cfg: Config) -> bool:
    job = cfg.state_dir / "job"
    meta = job / "meta.json"
    return (
        meta.exists()
        and not (job / "exit_code").exists()
        and not (job / "timed_out").exists()
        and alive(json.loads(meta.read_text())["pid"])
    )


def start(cfg: Config, command: str, timeout_minutes: float) -> dict:
    if running(cfg):
        raise RuntimeError("A training job is already running.")
    job = cfg.state_dir / "job"
    if job.exists():
        shutil.rmtree(job)
    job.mkdir(parents=True)
    env = {"WANDB_ENTITY": cfg.wandb_entity, "WANDB_PROJECT": cfg.wandb_project}
    started = time.time()
    with (job / "log.txt").open("wb") as log:
        process = subprocess.Popen(
            ["sh", "-c", WRAPPER, "_", command, job / "exit_code"],
            cwd=cfg.workdir,
            env=os.environ | env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    meta = {
        "id": uuid.uuid4().hex[:8],
        "command": command,
        "pid": process.pid,
        "started": started,
        "timeout_minutes": timeout_minutes,
    }
    (job / "meta.json").write_text(json.dumps(meta))
    return meta


def kill_group(pid: int) -> None:
    _reap(pid)
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGTERM)
        for _ in range(40):
            if not alive(pid):
                os.killpg(pid, 0)  # A child may have outlived the shell.
            time.sleep(0.05)
        os.killpg(pid, signal.SIGKILL)


def stop(cfg: Config) -> bool:
    was_running = running(cfg)
    meta = cfg.state_dir / "job" / "meta.json"
    if meta.exists():
        kill_group(json.loads(meta.read_text())["pid"])
        shutil.rmtree(meta.parent)
    return was_running


def tail(cfg: Config, lines: int = 80) -> str:
    log = cfg.state_dir / "job" / "log.txt"
    if not log.exists():
        return ""
    with log.open(errors="replace") as stream:
        return "".join(deque(stream, maxlen=lines))


def check(cfg: Config, now: float | None = None) -> tuple[str, str] | None:
    """Return a stable event key and the training update for the student."""
    job = cfg.state_dir / "job"
    path = job / "meta.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    exit_code, timed_out = job / "exit_code", job / "timed_out"
    now = time.time() if now is None else now
    timeout, started = meta["timeout_minutes"], meta["started"]

    def event(kind: str, message: str) -> tuple[str, str]:
        return f"job:{meta['id']}:{kind}", f"{message}\n{meta['command']}\n\n{tail(cfg)}"

    if not exit_code.exists() and not timed_out.exists():
        if now - started >= timeout * 60:
            kill_group(meta["pid"])
            timed_out.touch()
        elif not alive(meta["pid"]) and not exit_code.exists():
            # The wrapper died without publishing an exit code.
            tmp = job / "exit_code.tmp"
            tmp.write_text("-1\n")
            tmp.replace(exit_code)

    if exit_code.exists():
        code = exit_code.read_text().strip()
        detail = "exited unexpectedly" if code == "-1" else "finished"
        return event("exit", f"Training {detail} with exit code {code}.")
    if timed_out.exists():
        return event("timeout", f"Training timed out after {timeout} minutes.")

    stat = (job / "log.txt").stat()
    last_growth = stat.st_mtime if stat.st_size else started
    if now - last_growth < cfg.stall_minutes * 60:
        return None
    message = f"No log growth for {cfg.stall_minutes} minutes."
    return event(f"stall:{stat.st_size}", message)
