"""GitHub and training tools, served to pi as the MCP server `senpai`.

pi starts this module from `senpai/pi/mcp.json`. The controller passes the launch
configuration in the `SENPAI_CONFIG` environment variable.
"""

import json
import os
import re
import subprocess
import uuid

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from senpai import github, training
from senpai.config import Config

cfg: Config  # set when the server starts


def open_experiment(number: int, status: str = "") -> dict:
    """Return an open experiment. Refuse when it is not one or not in `status`."""
    for pr in github.programme(cfg)["experiments"]:
        if pr["number"] == number:
            if status and f"status:{status}" not in pr["labels"]:
                raise ToolError(f"#{number} is not at status:{status}.")
            return pr
    raise ToolError(f"#{number} is not an open experiment of {cfg.advisor_branch}.")


def own_experiment() -> dict:
    """Return this student's experiment. Refuse unless the next move is the student's."""
    pr = github.experiment_of(github.programme(cfg), cfg.student_name)
    if pr is None or "status:wip" not in pr["labels"]:
        raise ToolError(f"{cfg.student_name} has no experiment at status:wip.")
    return pr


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
    if pr := github.experiment_of(github.programme(cfg), student):
        raise ToolError(f"{student} already has the open experiment #{pr['number']}.")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]
    # the last part keeps a title that is used again off the old branch
    branch = f"{student}/{cfg.advisor_branch}/{slug}-{uuid.uuid4().hex[:6]}"
    github.create_experiment_branch(cfg, branch, f"Start experiment: {title}")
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
    github.post_comment(cfg, pr, feedback)
    github.set_status(cfg, experiment, "wip")
    return f"#{pr} is back with its student at status:wip."


def merge_experiment(pr: int, commit: str, summary: str) -> str:
    """Squash-merge an experiment under review into the advisor branch.

    `commit` is the full SHA that you reviewed. GitHub refuses the merge when the
    branch has moved since, or when it conflicts with the advisor branch. Posts
    the summary on the pull request.
    """
    open_experiment(pr, "review")
    github.api(cfg, "PUT", f"pulls/{pr}/merge", merge_method="squash", sha=commit)
    github.post_comment(cfg, pr, summary)
    return f"Merged #{pr} into {cfg.advisor_branch}."


def close_experiment(pr: int, reason: str) -> str:
    """Close an experiment without merging it, and post the reason."""
    open_experiment(pr)
    github.api(cfg, "PATCH", f"pulls/{pr}", state="closed")
    github.post_comment(cfg, pr, reason)
    return f"Closed #{pr}."


def run_training(command: str, timeout_minutes: float) -> str:
    """Start a detached training job in the target checkout and return at once."""
    pr = own_experiment()
    if training.running(cfg):
        raise ToolError("A training job is already running.")
    limit = cfg.max_training_minutes
    if not 0 < timeout_minutes <= limit:
        raise ToolError(f"timeout_minutes must be positive and at most {limit:g}.")
    job = training.start(cfg, pr["number"], command, timeout_minutes)
    return f"Started training job {job['dir'].name}. Log: {job['dir']}/log.txt"


def stop_training() -> str:
    """Stop the running training job and its child processes."""
    job = training.running(cfg)
    if not job:
        raise ToolError("No training job is running.")
    training.stop(job, training.STOPPED)
    return f"Stopped training job {job['dir'].name}. Log: {job['dir']}/log.txt"


def wandb_runs(run_ids: list[str]) -> str:
    """List each run and its numeric summary metrics for the result comment."""
    if not run_ids:
        return "No W&B run IDs provided."

    import wandb  # slow to import, and pi waits for this server to start

    lines = []
    api = wandb.Api()
    for run_id in run_ids:
        run = api.run(f"{cfg.wandb_entity}/{cfg.wandb_project}/{run_id}")
        lines.append(f"- [{run_id}]({run.url}) ({run.state})")
        for key, value in sorted(run.summary.items()):
            if key.startswith("_") or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                lines.append(f"  - {key}: {value}")
    return "\n".join(lines)


def submit_result(wandb_run_ids: list[str], summary: str) -> str:
    """Submit the pushed experiment commit, W&B metrics and summary for review."""
    pr = own_experiment()
    if training.running(cfg):
        raise ToolError("A training job is still running.")

    def git(*args: str) -> str:
        command = ["git", "-C", cfg.workdir, *args]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode:
            raise ToolError(done.stderr.strip())
        return done.stdout.strip()

    if git("status", "--porcelain"):
        raise ToolError("The checkout is dirty. Commit or remove the changes first.")
    branch, sha = pr["headRefName"], git("rev-parse", "HEAD")
    if git("branch", "--show-current") != branch:
        raise ToolError(f"Check out the experiment branch {branch} first.")
    # the pull request itself shows a push only seconds later
    if not git("ls-remote", "origin", f"refs/heads/{branch}").startswith(sha):
        raise ToolError(f"HEAD is not the head of {branch}. Push your commit first.")

    runs = wandb_runs(wandb_run_ids)
    body = f"Commit: {sha}\n\n## W&B runs\n\n{runs}\n\n## Summary\n\n{summary}"
    github.post_comment(cfg, pr["number"], body)
    github.set_status(cfg, pr, "review")
    return f"Submitted #{pr['number']} for review."


def comment(number: int, body: str) -> str:
    """Post a comment on a pull request or an issue."""
    github.post_comment(cfg, number, body)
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
