"""One local advisor and student complete a live experiment on GitHub and W&B."""

import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from senpai import github, training
from senpai.config import Config
from senpai.pi import PACKAGE


@pytest.mark.skipif(
    not os.getenv("WANDB_API_KEY")
    or not (os.getenv("GEMINI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")),
    reason="Set WANDB_API_KEY and either GEMINI_API_KEY or ANTHROPIC_API_KEY",
)
def test_the_advisor_merges_a_student_experiment(cfg: Config, tmp_path: Path):
    import wandb

    default = cfg.advisor_model if os.getenv("GEMINI_API_KEY") else "anthropic/claude-sonnet-5:medium"
    model = os.getenv("SENPAI_TEST_MODEL", default)
    launch = {
        "target_repo": cfg.target_repo,
        "advisor_branch": cfg.advisor_branch,
        "wandb_entity": os.getenv("WANDB_ENTITY") or wandb.Api().default_entity,
        "wandb_project": os.getenv("WANDB_PROJECT", "senpai-toy-acceptance"),
        "students": ["alice"],
        "advisor_model": model,
        "student_model": model,
        "poll_seconds": 2,
        "stall_minutes": 5,
        "max_training_minutes": 10,
    }
    (tmp_path / "launch.yaml").write_text(yaml.safe_dump(launch))

    def logs() -> str:
        return "\n".join(f"{p.name}\n{p.read_text()}" for p in tmp_path.glob("*.log"))

    processes = []
    try:
        for role, name in [("advisor", "advisor"), ("student", "alice")]:
            command = [sys.executable, "-m", "senpai", "--role", role]
            if role == "student":
                command += ["--student_name", name]
            command += ["--config_path", tmp_path / "launch.yaml"]
            command += ["--workdir", tmp_path / name]
            command += ["--state_dir", tmp_path / f"{name}-state"]
            with (tmp_path / f"{name}.log").open("w") as log:
                process = subprocess.Popen(
                    command, cwd=PACKAGE.parent, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes.append(process)

        path = f"pulls?state=all&base={cfg.advisor_branch}&per_page=20"
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            assert all(p.poll() is None for p in processes), logs()
            for pr in github.api(cfg, "GET", path):
                if not pr["merged_at"] or "student:alice" not in github.label_names(pr):
                    continue
                # The advisor posts its review and deletes the branch after merging.
                branch = pr["head"]["ref"]
                refs = github.api(cfg, "GET", f"git/matching-refs/heads/{branch}")
                if any(ref["ref"] == f"refs/heads/{branch}" for ref in refs):
                    continue
                check_comments(cfg, pr["number"], launch)
                return
            time.sleep(2)
        pytest.fail(f"Timed out waiting for Alice's merge and branch deletion\n{logs()}")
    finally:
        for process in processes:
            training.kill_group(process.pid)
            process.wait()
        training.stop(replace(cfg, state_dir=tmp_path / "alice-state"))


def check_comments(cfg: Config, number: int, launch: dict) -> None:
    posted = github.api(cfg, "GET", f"issues/{number}/comments")
    comments = [github.split_comment(comment["body"]) for comment in posted]
    runs = f"https://wandb.ai/{launch['wandb_entity']}/{launch['wandb_project']}/runs/"
    assert any(runs in text for a, k, text in comments if (a, k) == ("student:alice", "result"))
    assert any((a, k) == ("advisor", "review") for a, k, _ in comments)
