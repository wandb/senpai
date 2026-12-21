"""Run one agent turn by driving `pi --mode rpc` over JSON lines."""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from senpai.config import Config

PACKAGE = Path(__file__).parent
PI = PACKAGE.parent / "node_modules/.bin/pi"
ABORT_GRACE_SECONDS = 60  # pi is killed when an abort takes longer than this
console = Console()


@dataclass
class Turn:
    text: str  # the agent's last message
    aborted: str  # why the controller stopped the turn; blank when the agent ended it
    steered: int = 0  # how many steered messages reached the agent


def find_program(cfg: Config) -> Path:
    if cfg.program_path:
        return cfg.workdir / cfg.program_path
    found = [*cfg.workdir.glob("program.md"), *cfg.workdir.glob("*/program.md")]
    if len(found) != 1:
        raise ValueError(f"expected one program.md, found {found}; set program_path")
    return found[0]


def write_system_prompt(cfg: Config) -> None:
    """Write the file pi appends: role prompt, target program.md and launch context."""
    program = find_program(cfg)
    launch = (PACKAGE / "prompts/LAUNCH.md").read_text()
    parts = [
        (PACKAGE / f"prompts/{cfg.role.upper()}.md").read_text(),
        f"# Target programme: `{program.relative_to(cfg.workdir)}`",
        program.read_text(),
        launch.format(cfg=cfg, students=", ".join(cfg.students)),
    ]
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    (cfg.state_dir / "system.md").write_text("\n\n".join(parts))


def environment(cfg: Config) -> dict[str, str]:
    """The environment of pi and of the tool server that pi starts from mcp.json."""
    return os.environ | {
        "PI_CODING_AGENT_DIR": str(PACKAGE / "pi"),
        "PI_SKIP_VERSION_CHECK": "1",
        "SENPAI_PYTHON": sys.executable,
        "SENPAI_ROOT": str(PACKAGE.parent),
        "SENPAI_CONFIG": json.dumps(asdict(cfg), default=str),
    }


def start(cfg: Config, session_id: str) -> subprocess.Popen:
    """Start pi on a session. The session is created when it does not exist yet."""
    command = [PI, "--mode", "rpc", "--model", cfg.model, "--no-context-files"]
    command += ["--session-id", session_id]
    command += ["--session-dir", cfg.state_dir / "sessions"]
    command += ["--append-system-prompt", cfg.state_dir / "system.md"]
    command += ["--skill", PACKAGE / "skills/shared"]
    if cfg.skills_path:
        command += ["--skill", cfg.skills_path]
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=cfg.workdir,
        env=environment(cfg),
    )


def send(pi: subprocess.Popen, **command) -> None:
    pi.stdin.write(json.dumps(command).encode() + b"\n")
    pi.stdin.flush()


def read_records(pi: subprocess.Popen, records: queue.Queue) -> None:
    for line in pi.stdout:
        records.put(json.loads(line))
    records.put(None)


def show(record: dict) -> None:
    match record["type"]:
        case "tool_execution_start":
            args = escape(json.dumps(record["args"])[:200])
            console.print(f"[cyan]{record['toolName']}[/] {args}")
        case "tool_execution_end" if record["isError"]:
            console.print(f"[red]{record['toolName']} failed")
        case "compaction_start" | "auto_retry_start":
            console.print(f"[yellow]{record['type']}")


def run_turn(
    cfg: Config,
    session_id: str,
    prompt: str,
    new_messages: Callable[[], list[str]] = list,
) -> Turn:
    """Send one prompt to a session. Return when the agent settles or is aborted.

    `new_messages` is called every `poll_seconds`. Its messages are steered into
    the running turn, in order. One sent as the turn ends may not reach the agent.
    """
    console.rule(f"{cfg.name} turn")
    pi = start(cfg, session_id)
    records = queue.Queue()
    threading.Thread(target=read_records, args=(pi, records), daemon=True).start()
    send(pi, type="prompt", message=prompt)
    started = heard = polled = time.monotonic()
    aborted = ""
    kill_at = float("inf")
    queued = steered = 0
    while True:
        now = time.monotonic()
        if not aborted:
            if now - started > cfg.turn_deadline_minutes * 60:
                aborted = f"the turn passed {cfg.turn_deadline_minutes:g} minutes"
            elif now - heard > cfg.silence_minutes * 60:
                aborted = f"pi was silent for {cfg.silence_minutes:g} minutes"
            if aborted:
                console.print(f"[red]aborting: {aborted}")
                send(pi, type="abort")
                kill_at = now + ABORT_GRACE_SECONDS
            elif now - polled > cfg.poll_seconds:
                polled = now
                for message in new_messages():
                    send(pi, type="steer", message=message)
        if now > kill_at:
            pi.kill()
        try:
            record = records.get(timeout=1)
        except queue.Empty:
            continue
        if record is None:
            code = pi.wait()
            if not aborted:
                raise RuntimeError(f"pi exited with code {code} during a turn")
            return Turn(text="", aborted=aborted)
        if record["type"] == "response" and not record["success"]:
            raise RuntimeError(f"pi refused {record['command']}: {record['error']}")
        if record["type"] == "agent_settled":
            break
        if record["type"] == "queue_update":
            # a message that leaves pi's steering queue has reached the agent
            steered += max(0, queued - len(record["steering"]))
            queued = len(record["steering"])
        heard = now
        show(record)
    send(pi, type="get_last_assistant_text")
    reply = records.get(timeout=60)
    while reply.get("command") != "get_last_assistant_text":
        reply = records.get(timeout=60)
    pi.stdin.close()
    pi.wait()
    # pi omits the key when the turn has no assistant text
    text = reply["data"].get("text") or ""
    console.print(Panel(escape(text), title="aborted" if aborted else "settled"))
    return Turn(text=text, aborted=aborted, steered=steered)
