"""Live tests of the tools against a real GitHub repository."""

import base64
import json
import os
import re
import subprocess
import uuid

import pytest
from fastmcp.exceptions import ToolError

from senpai import github, tools
from senpai.config import Config
from senpai.controller import git
from senpai.pi import PI, environment, run_turn, write_system_prompt


def assign(student: str = "alice") -> dict:
    """Assign an experiment and return it."""
    reply = tools.assign_experiment(
        student, "Wider hidden layer!", "Width helps.", "Use 32."
    )
    return tools.open_experiment(int(re.search(r"#(\d+)", reply)[1]))


def pull(number: int) -> dict:
    return github.api(tools.cfg, "GET", f"pulls/{number}")


def head(number: int) -> str:
    return pull(number)["head"]["sha"]


def comments(number: int) -> list[str]:
    found = github.api(tools.cfg, "GET", f"issues/{number}/comments")
    return [comment["body"] for comment in found]


def write_file(branch: str, path: str, text: str) -> None:
    content = base64.b64encode(text.encode()).decode()
    github.api(
        tools.cfg,
        "PUT",
        f"contents/{path}",
        message=f"Write {path}",
        content=content,
        branch=branch,
    )


def labels(number: int) -> list[str]:
    return sorted(tools.open_experiment(number)["labels"])


def test_assign_opens_a_labelled_pull_request(cfg: Config):
    pr = assign()
    branch = f"alice/{cfg.advisor_branch}/wider-hidden-layer-"
    assert pr["headRefName"].startswith(branch)
    assert pr["student"] == "alice"
    assert labels(pr["number"]) == ["status:wip", "student:alice"]
    assert "Width helps." in pr["body"] and "Use 32." in pr["body"]


def test_assign_refuses_a_busy_or_unknown_student(cfg: Config):
    pr = assign()
    with pytest.raises(
        ToolError, match=f"already has the open experiment #{pr['number']}"
    ):
        tools.assign_experiment("alice", "Another idea", "It helps.", "Try it.")
    with pytest.raises(ToolError, match="carol is not a student"):
        tools.assign_experiment("carol", "Another idea", "It helps.", "Try it.")
    assert len(github.programme(cfg)["experiments"]) == 1


def test_request_changes_returns_the_experiment_to_its_student(cfg: Config):
    pr = assign()
    with pytest.raises(ToolError, match="not at status:review"):
        tools.request_changes(pr["number"], "Run three seeds.")
    github.set_status(cfg, pr, "review")
    tools.request_changes(pr["number"], "Run three seeds.")
    assert labels(pr["number"]) == ["status:wip", "student:alice"]
    assert comments(pr["number"]) == ["<!-- senpai advisor -->\nRun three seeds."]


def test_merge_squashes_the_reviewed_commit(cfg: Config):
    pr = assign()
    number, reviewed = pr["number"], head(pr["number"])
    with pytest.raises(ToolError, match="not at status:review"):
        tools.merge_experiment(number, reviewed, "Merged: lower loss.")
    github.set_status(cfg, pr, "review")
    write_file(pr["headRefName"], "notes.md", "wider is better\n")
    with pytest.raises(RuntimeError, match="Head branch was modified"):
        tools.merge_experiment(number, reviewed, "Merged: lower loss.")
    assert comments(number) == []

    tools.merge_experiment(number, head(number), "Merged: lower loss.")
    assert pull(number)["merged"]
    assert comments(number) == ["<!-- senpai advisor -->\nMerged: lower loss."]
    merged = github.api(cfg, "GET", f"contents/notes.md?ref={cfg.advisor_branch}")
    assert base64.b64decode(merged["content"]) == b"wider is better\n"


def test_merge_conflict_changes_nothing(cfg: Config):
    pr = assign()
    write_file(pr["headRefName"], "notes.md", "the student's notes\n")
    write_file(cfg.advisor_branch, "notes.md", "the advisor's notes\n")
    github.set_status(cfg, pr, "review")
    with pytest.raises(RuntimeError, match="conflict|not mergeable"):
        tools.merge_experiment(pr["number"], head(pr["number"]), "Merged.")
    assert labels(pr["number"]) == ["status:review", "student:alice"]
    assert comments(pr["number"]) == []


def test_close_frees_the_student_and_its_title(cfg: Config):
    pr = assign()
    tools.close_experiment(pr["number"], "A dead end.")
    closed = pull(pr["number"])
    assert closed["state"] == "closed" and not closed["merged"]
    assert comments(pr["number"]) == ["<!-- senpai advisor -->\nA dead end."]
    with pytest.raises(ToolError, match="not an open experiment"):
        tools.close_experiment(pr["number"], "A dead end.")
    assert assign()["headRefName"] != pr["headRefName"]


def test_comment_is_marked_with_its_author(cfg: Config):
    pr = assign()
    tools.comment(pr["number"], "Keep the data seeds fixed.")
    cfg.role, cfg.student_name = "student", "alice"
    tools.comment(pr["number"], "Understood.")
    assert comments(pr["number"]) == [
        "<!-- senpai advisor -->\nKeep the data seeds fixed.",
        "<!-- senpai student:alice -->\nUnderstood.",
    ]


def checkout_experiment(cfg: Config) -> dict:
    """Assign Alice an experiment and clone its branch as the student."""
    pr = assign()
    cfg.role, cfg.student_name = "student", "alice"
    cfg.workdir /= "checkout"
    command = ["gh", "repo", "clone", cfg.target_repo, cfg.workdir, "--", "--depth=1"]
    command += ["-c", "credential.helper=!gh auth git-credential"]
    command += ["-c", "user.name=Alice", "-c", "user.email=alice@example.com"]
    command += ["-c", "commit.gpgsign=false", "--branch", pr["headRefName"]]
    subprocess.run(command, check=True)
    return pr


def test_submit_checks_preconditions_and_moves_to_review(cfg: Config):
    pr = checkout_experiment(cfg)
    tools.run_training("sleep 60", 5)
    try:
        with pytest.raises(ToolError, match="already running"):
            tools.run_training("true", 5)
        with pytest.raises(ToolError, match="still running"):
            tools.submit_result([], "Done.")
    finally:
        tools.stop_training()
    with pytest.raises(ToolError, match="No training job"):
        tools.stop_training()

    (cfg.workdir / "notes.txt").write_text("Notes")
    with pytest.raises(ToolError, match="dirty"):
        tools.submit_result([], "Done.")
    git(cfg, "add", "notes.txt")
    git(cfg, "commit", "-m", "Notes")
    with pytest.raises(ToolError, match="Push your commit first"):
        tools.submit_result([], "Done.")
    git(cfg, "push", "origin", "HEAD")

    tools.submit_result([], "The model did not fit in memory.")
    assert labels(pr["number"]) == ["status:review", "student:alice"]
    with pytest.raises(ToolError, match="no experiment at status:wip"):
        tools.submit_result([], "Again.")
    with pytest.raises(ToolError, match="no experiment at status:wip"):
        tools.run_training("true", 5)
    [result] = comments(pr["number"])
    assert github.split_comment(result)[0] == "student:alice"
    assert git(cfg, "rev-parse", "HEAD") in result
    assert "The model did not fit in memory." in result


@pytest.mark.skipif(
    not os.getenv("SENPAI_TEST_WANDB_RUN"),
    reason="Set SENPAI_TEST_WANDB_RUN to entity/project/run_id with numeric metrics",
)
def test_submit_reads_a_live_wandb_run(cfg: Config):
    import wandb

    pr = checkout_experiment(cfg)
    path = os.environ["SENPAI_TEST_WANDB_RUN"]
    cfg.wandb_entity, cfg.wandb_project, run_id = path.split("/")
    run = wandb.Api().run(path)
    with pytest.raises(ValueError, match="Could not find run"):
        tools.submit_result([uuid.uuid4().hex], "Missing run.")
    tools.submit_result([run_id], "Wider is better.")
    [body] = comments(pr["number"])
    assert run_id in body and run.url in body and run.state in body
    metrics = [
        f"  - {key}: {value}"
        for key, value in sorted(run.summary.items())
        if not key.startswith("_") and type(value) in (int, float)
    ]
    assert (
        metrics
        and [line for line in body.splitlines() if line.startswith("  - ")] == metrics
    )
    assert labels(pr["number"]) == ["status:review", "student:alice"]


def test_pi_connects_the_tools_of_each_role(cfg: Config):
    def served() -> list[str]:
        command = [PI, "mcp", "list", "--json"]
        listed = subprocess.run(
            command, env=environment(cfg), capture_output=True, text=True, check=True
        )
        [server] = json.loads(listed.stdout)["servers"]
        return server["tools"]

    advisor_tools = served()
    cfg.role, cfg.student_name = "student", "alice"
    assert sorted(served()) == [
        "comment",
        "run_training",
        "stop_training",
        "submit_result",
    ]
    assert sorted(advisor_tools) == [
        "assign_experiment",
        "close_experiment",
        "comment",
        "merge_experiment",
        "request_changes",
    ]


def test_an_advisor_turn_assigns_an_experiment(cfg: Config):
    write_system_prompt(cfg)
    prompt = (
        "Assign bob an experiment titled 'Cosine schedule' with the hypothesis"
        " 'A cosine learning rate schedule lowers val_loss' and the instructions"
        " 'Add a cosine schedule to train.py'. Then reply with the single word done."
    )
    run_turn(cfg, str(uuid.uuid4()), prompt)
    [pr] = github.programme(cfg)["experiments"]
    assert pr["title"] == "Cosine schedule"
    assert pr["headRefName"].startswith(f"bob/{cfg.advisor_branch}/cosine-schedule-")
    assert sorted(pr["labels"]) == ["status:wip", "student:bob"]
