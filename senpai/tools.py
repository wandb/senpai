"""GitHub and training tools, served to pi as the MCP server `senpai`.

pi starts this module from `senpai/pi/mcp.json`. The controller passes the launch
configuration in the `SENPAI_CONFIG` environment variable.
"""

import json
import os
import re
import subprocess

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from senpai import github, training
from senpai.config import Config

cfg: Config  # set when the server starts


def open_experiment(pr: int, status: str = "") -> dict:
    """Return an open experiment. Refuse when it is not one or not in `status`."""
    found = github.api(cfg, "GET", f"pulls/{pr}")
    if found["state"] != "open" or found["base"]["ref"] != cfg.advisor_branch:
        raise ToolError(f"#{pr} is not an open experiment of {cfg.advisor_branch}.")
    if status and f"status:{status}" not in github.label_names(found):
        raise ToolError(f"#{pr} is not at status:{status}.")
    return found


def student_pr(student: str) -> dict | None:
    for pr in github.open_experiments(cfg):
        if f"student:{student}" in github.label_names(pr):
            return pr
    return None


def assign_experiment(
    student: str, title: str, hypothesis: str, instructions: str
) -> str:
    """Assign a new experiment to an idle student.

    Opens a pull request on a new branch with the hypothesis and the instructions
    as its body. The student starts work when it sees the pull request.
    """
    if student not in cfg.students:
        roster = ", ".join(cfg.students)
        raise ToolError(f"{student} is not a student. The students are {roster}.")
    if pr := student_pr(student):
        raise ToolError(f"{student} already has the open experiment #{pr['number']}.")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]
    branch = f"{student}/{cfg.advisor_branch}/{slug}"
    github.create_branch(cfg, branch, f"Start experiment: {title}")
    body = f"## Hypothesis\n\n{hypothesis}\n\n## Instructions\n\n{instructions}"
    pr = github.api(
        cfg,
        "POST",
        "pulls",
        title=title,
        body=body,
        head=branch,
        base=cfg.advisor_branch,
    )
    labels = [f"student:{student}", "status:wip"]
    github.api(cfg, "PUT", f"issues/{pr['number']}/labels", labels=labels)
    return f"Opened #{pr['number']} for {student} on branch {branch}."


def request_changes(pr: int, feedback: str) -> str:
    """Send an experiment under review back to its student with feedback."""
    experiment = open_experiment(pr, "review")
    github.post_comment(cfg, pr, "review", feedback)
    github.set_status(cfg, experiment, "wip")
    return f"#{pr} is back with its student at status:wip."


def merge_experiment(pr: int, summary: str) -> str:
    """Squash-merge an experiment under review into the advisor branch.

    Posts the summary on the pull request and deletes its branch.
    """
    experiment = open_experiment(pr, "review")
    if not github.merges_cleanly(cfg, pr):
        target = cfg.advisor_branch
        raise ToolError(f"#{pr} has a merge conflict with {target}. Nothing changed.")
    github.api(cfg, "PUT", f"pulls/{pr}/merge", merge_method="squash")
    github.post_comment(cfg, pr, "review", summary)
    github.delete_branch(cfg, experiment["head"]["ref"])
    return f"Merged #{pr} into {cfg.advisor_branch}."


def close_experiment(pr: int, reason: str) -> str:
    """Close an experiment without merging. Posts the reason and deletes its branch."""
    experiment = open_experiment(pr)
    github.post_comment(cfg, pr, "review", reason)
    github.api(cfg, "PATCH", f"pulls/{pr}", state="closed")
    github.delete_branch(cfg, experiment["head"]["ref"])
    return f"Closed #{pr}."


def run_training(command: str, timeout_minutes: float) -> str:
    """Start a detached training job in the target checkout and return at once."""
    if training.running(cfg):
        raise ToolError("A training job is already running.")
    limit = cfg.max_training_minutes
    if not 0 < timeout_minutes <= limit:
        raise ToolError(f"timeout_minutes must be positive and at most {limit}.")
    job = training.start(cfg, command, timeout_minutes)
    log = cfg.state_dir / "job" / "log.txt"
    return f"Started training job {job['id']} (pid {job['pid']}). Log: {log}"


def stop_training() -> str:
    """Stop the running training job and its child processes."""
    if not training.stop(cfg):
        raise ToolError("No training job is running.")
    return "Stopped training."


def wandb_runs(run_ids: list[str]) -> str:
    """List each run and its numeric summary metrics for the result comment."""
    if not run_ids:
        return "No W&B run IDs provided."

    import wandb

    lines = []
    try:
        api = wandb.Api()
        for run_id in run_ids:
            run = api.run(f"{cfg.wandb_entity}/{cfg.wandb_project}/{run_id}")
            lines.append(f"- [{run_id}]({run.url}) ({run.state})")
            for key, value in sorted(run.summary.items()):
                if key.startswith("_") or isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    lines.append(f"  - {key}: {value}")
    except (wandb.Error, ValueError) as error:
        runs = ", ".join(run_ids)
        raise ToolError(f"Could not read W&B runs {runs}: {error}") from error
    return "\n".join(lines)


def submit_result(wandb_run_ids: list[str], summary: str) -> str:
    """Submit the pushed experiment commit, W&B metrics and summary for review."""
    pr = student_pr(cfg.student_name)
    if pr is None:
        raise ToolError(
            f"No open experiment for {cfg.student_name} on {cfg.advisor_branch}."
        )
    number = pr["number"]
    if "status:wip" not in github.label_names(pr):
        raise ToolError(f"#{number} is not at status:wip.")
    if training.running(cfg):
        raise ToolError("A training job is still running.")

    def git(*args: str) -> str:
        command = ["git", "-C", cfg.workdir, *args]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            raise ToolError(done.stderr.strip())
        return done.stdout.strip()

    if git("status", "--porcelain"):
        raise ToolError("The checkout is dirty. Commit or remove the changes first.")
    branch = pr["head"]["ref"]
    if git("branch", "--show-current") != branch:
        raise ToolError(f"Check out the experiment branch {branch} first.")
    sha = git("rev-parse", "HEAD")
    if sha != pr["head"]["sha"]:
        raise ToolError(
            f"HEAD does not match #{number}. Push your commit to {branch} first."
        )

    runs = wandb_runs(wandb_run_ids)
    body = f"Commit: {sha}\n\n## W&B runs\n\n{runs}\n\n## Summary\n\n{summary}"
    github.post_comment(cfg, number, "result", body)
    github.set_status(cfg, pr, "review")
    return f"Submitted #{number} for review."


def comment(number: int, body: str) -> str:
    """Post a comment on a pull request or an issue."""
    github.post_comment(cfg, number, "note", body)
    return f"Commented on #{number}."


ROLE_TOOLS = {
    "advisor": [
        assign_experiment,
        request_changes,
        merge_experiment,
        close_experiment,
        comment,
    ],
    "student": [run_training, stop_training, submit_result, comment],
}

if __name__ == "__main__":
    cfg = Config(**json.loads(os.environ["SENPAI_CONFIG"]))
    server = FastMCP("senpai")
    for tool in ROLE_TOOLS[cfg.role]:
        server.tool(tool)
    server.run(show_banner=False)
