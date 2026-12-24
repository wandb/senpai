"""Tests of the pi turn runner. Most call a real model and need GEMINI_API_KEY."""

import json
import queue
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from senpai.config import Config
from senpai.pi import read_records, run_turn, send, start, write_system_prompt


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    workdir = tmp_path / "target"
    workdir.mkdir()
    (workdir / "program.md").write_text("# Toy\n\nThe project codeword is zanzibar.\n")
    cfg = Config(
        role="student",
        student_name="alice",
        target_repo="example/toy",
        advisor_branch="advisor",
        wandb_entity="example",
        wandb_project="toy",
        workdir=workdir,
        state_dir=tmp_path / "state",
        student_model="google/gemini-3.1-flash-lite",
        poll_seconds=1,
    )
    write_system_prompt(cfg)
    return cfg


def write_skill(directory: Path, name: str) -> None:
    (directory / name).mkdir(parents=True)
    (directory / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: A test skill.\n---\nNothing to do.\n"
    )


def test_turn_sees_the_program_and_the_launch_context(cfg: Config):
    prompt = "Reply with the project codeword and your student name, nothing else."
    turn = run_turn(cfg, str(uuid.uuid4()), prompt)
    assert "zanzibar" in turn.text.lower()
    assert "alice" in turn.text.lower()
    assert not turn.failed


def test_session_resumes_in_a_new_process(cfg: Config):
    session = str(uuid.uuid4())
    run_turn(cfg, session, "Remember the number 4821. Reply with OK.")
    turn = run_turn(cfg, session, "Which number did I ask you to remember?")
    assert "4821" in turn.text


def test_steer_reaches_a_running_turn(cfg: Config):
    prompt = "Run the shell command `sleep 8`, then reply with the single word done."
    steer = "Change of plan: after the command, reply with the single word pineapple."
    steers = iter([[steer]])
    turn = run_turn(cfg, str(uuid.uuid4()), prompt, lambda: next(steers, []))
    assert "pineapple" in turn.text.lower()


def test_deadline_fails_a_turn(cfg: Config):
    cfg.turn_deadline_minutes = 0.1
    prompt = "Run the shell command `sleep 300`, then reply with done."
    started = time.monotonic()
    turn = run_turn(cfg, str(uuid.uuid4()), prompt)
    assert "0.1 minutes" in turn.failed
    assert time.monotonic() - started < 60


def test_a_turn_without_a_model_fails(cfg: Config, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-key")
    assert "API key" in run_turn(cfg, str(uuid.uuid4()), "Reply with OK.").failed


def test_a_turn_without_the_tool_server_fails(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-key")
    monkeypatch.setattr(sys, "executable", "false")
    turn = run_turn(cfg, str(uuid.uuid4()), "Reply with OK.")
    assert "MCP servers need attention" in turn.failed


def test_a_record_that_is_cut_short_ends_the_records():
    records = queue.Queue()
    printf = ["printf", '{"type": "agent_start"}\\n{"ty']
    pi = subprocess.Popen(printf, stdout=subprocess.PIPE)
    with pytest.raises(json.JSONDecodeError):
        read_records(pi, records)
    assert [records.get(), records.get()] == [{"type": "agent_start"}, None]


def test_skills_load_from_the_runner_and_the_configured_target_path(cfg: Config):
    write_skill(cfg.workdir / "skills", "configured-skill")
    write_skill(cfg.workdir / ".pi/skills", "untrusted-pi-skill")
    write_skill(cfg.workdir / ".agents/skills", "untrusted-agents-skill")
    cfg.skills_path = "skills"
    pi = start(cfg, str(uuid.uuid4()))
    send(pi, type="get_commands")
    reply = json.loads(pi.stdout.readline())
    pi.stdin.close()
    pi.wait()
    names = [command["name"] for command in reply["data"]["commands"]]
    assert "skill:alphaxiv-paper-lookup" in names
    assert "skill:configured-skill" in names
    assert "skill:untrusted-pi-skill" not in names
    assert "skill:untrusted-agents-skill" not in names
