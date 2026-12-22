"""Fixtures of the live tests: a fresh programme in a real GitHub repository.

They need SENPAI_TEST_REPO in `.env`: a throwaway repository with a `main` branch
that `gh` can write to. The tests through pi also need GEMINI_API_KEY.
"""

import os
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from dotenv import load_dotenv

from senpai import github, tools
from senpai.config import Config

load_dotenv()


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """An advisor on a fresh advisor branch of the test repository."""
    workdir = tmp_path / "target"
    workdir.mkdir()
    (workdir / "program.md").write_text("# Toy\n\nLower the validation loss.\n")
    cfg = Config(
        role="advisor",
        target_repo=os.environ["SENPAI_TEST_REPO"],
        advisor_branch=f"test-{uuid.uuid4().hex[:8]}",
        wandb_entity="example",
        wandb_project="toy",
        students=["alice", "bob"],
        workdir=workdir,
        state_dir=tmp_path / "state",
        advisor_model="google/gemini-3.1-flash-lite",
    )
    github.create_advisor_branch(cfg)
    monkeypatch.setattr(tools, "cfg", cfg, raising=False)
    yield cfg
    for start in (
        cfg.advisor_branch,
        f"alice/{cfg.advisor_branch}",
        f"bob/{cfg.advisor_branch}",
    ):
        for branch in github.api(cfg, "GET", f"git/matching-refs/heads/{start}"):
            github.api(cfg, "DELETE", f"git/{branch['ref']}")


@pytest.fixture
def open_issue(cfg: Config) -> Callable[..., int]:
    """Open a human issue in the programme and return its number."""
    label = f"senpai:{cfg.advisor_branch}"
    numbers = []

    def open_issue(title: str, body: str, *labels: str) -> int:
        issue = github.api(
            cfg, "POST", "issues", title=title, body=body, labels=[label, *labels]
        )
        numbers.append(issue["number"])
        return issue["number"]

    yield open_issue
    for number in numbers:
        github.api(cfg, "PATCH", f"issues/{number}", state="closed")
    github.api(cfg, "DELETE", f"labels/{label}")
