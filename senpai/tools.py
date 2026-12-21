"""The tools that change GitHub state, served to pi as the MCP server `senpai`.

pi starts this module from `senpai/pi/mcp.json`. The controller passes the launch
configuration in the `SENPAI_CONFIG` environment variable.
"""

import json
import os
import re

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from senpai import github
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
    for pr in github.open_experiments(cfg):
        if f"student:{student}" in github.label_names(pr):
            raise ToolError(
                f"{student} already has the open experiment #{pr['number']}."
            )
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
    "student": [comment],
}

if __name__ == "__main__":
    cfg = Config(**json.loads(os.environ["SENPAI_CONFIG"]))
    server = FastMCP("senpai")
    for tool in ROLE_TOOLS[cfg.role]:
        server.tool(tool)
    server.run(show_banner=False)
