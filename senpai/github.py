"""A thin wrapper over the `gh` command for the target repository."""

import json
import re
import subprocess
import time

from senpai.config import Config

MARKER = re.compile(r"<!-- senpai (\S+) -->\s*")
TRUSTED = {"OWNER", "MEMBER", "COLLABORATOR"}  # nobody else can direct the agents
ITEM = """
        number title body authorAssociation viewerDidAuthor
        labels(first: 20) { nodes { name } }
        comments(last: 50) {
          nodes { databaseId body authorAssociation viewerDidAuthor }
        }
"""
PROGRAMME = """
query($owner: String!, $name: String!, $base: String!, $label: String!) {
  repository(owner: $owner, name: $name) {
    experiments: pullRequests(states: OPEN, baseRefName: $base, first: 50) {
      nodes { headRefName ITEM }
    }
    issues(states: OPEN, labels: [$label], first: 50) {
      nodes { ITEM }
    }
  }
}
"""


def gh(*command: str, body: dict | None = None, tries: int = 1):
    """Run `gh api` with a JSON body and return its JSON reply."""
    command = ["gh", "api", *command]
    if body:
        command += ["--input", "-"]
    for attempt in range(tries):
        if attempt:
            time.sleep(10)
        done = subprocess.run(
            command,
            input=json.dumps(body),
            capture_output=True,
            text=True,
            check=False,
        )
        if not done.returncode:
            return json.loads(done.stdout or "null")
    raise RuntimeError(f"{' '.join(command)}: {done.stderr.strip()}")


def api(cfg: Config, method: str, path: str, **body):
    """Call the GitHub REST API on a path under the target repository."""
    return gh("--method", method, f"repos/{cfg.target_repo}/{path}", body=body)


def programme(cfg: Config) -> dict[str, list[dict]]:
    """One snapshot of the programme: its open experiments and its open human issues.

    Each item has its number, title, body, label names, student and last 50 comments.
    What people without write access to the repository wrote is left out.
    """
    owner, name = cfg.target_repo.split("/")
    variables = {
        "owner": owner,
        "name": name,
        "base": cfg.advisor_branch,
        "label": f"senpai:{cfg.advisor_branch}",
    }

    def trusted(items: list[dict]) -> list[dict]:
        return [
            item
            for item in items
            if item["viewerDidAuthor"] or item["authorAssociation"] in TRUSTED
        ]

    def flat(item: dict) -> dict:
        labels = [label["name"] for label in item["labels"]["nodes"]]
        students = [name for name in labels if name.startswith("student:")]
        return item | {
            "labels": labels,
            "student": students[0].removeprefix("student:") if students else "",
            "comments": trusted(item["comments"]["nodes"]),
        }

    query = PROGRAMME.replace("ITEM", ITEM)
    found = gh("graphql", body={"query": query, "variables": variables}, tries=5)
    return {
        kind: [flat(item) for item in trusted(items["nodes"])]
        for kind, items in found["data"]["repository"].items()
    }


def experiment_of(programme: dict, student: str) -> dict | None:
    for pr in programme["experiments"]:
        if pr["student"] == student:
            return pr
    return None


def set_status(cfg: Config, pr: dict, status: str) -> None:
    """Replace the status label of a pull request. GitHub creates missing labels."""
    kept = [name for name in pr["labels"] if not name.startswith("status:")]
    labels = [*kept, f"status:{status}"]
    api(cfg, "PUT", f"issues/{pr['number']}/labels", labels=labels)


def post_comment(cfg: Config, number: int, body: str) -> None:
    """Comment on a pull request or issue, marked as written by this agent."""
    marked = f"<!-- senpai {cfg.author} -->\n{body}"
    api(cfg, "POST", f"issues/{number}/comments", body=marked)


def split_comment(body: str) -> tuple[str, str]:
    """The author and text of a comment. A human's comment has no author."""
    marked = MARKER.match(body)
    return (marked[1], body[marked.end() :]) if marked else ("", body)


def advisor_branch_exists(cfg: Config) -> bool:
    # GitHub matches on the start of the name
    found = api(cfg, "GET", f"git/matching-refs/heads/{cfg.advisor_branch}")
    return f"refs/heads/{cfg.advisor_branch}" in [branch["ref"] for branch in found]


def create_advisor_branch(cfg: Config) -> None:
    """Create the advisor branch from the base branch."""
    base = api(cfg, "GET", f"git/ref/heads/{cfg.base_branch}")["object"]["sha"]
    api(cfg, "POST", "git/refs", ref=f"refs/heads/{cfg.advisor_branch}", sha=base)


def create_experiment_branch(cfg: Config, branch: str, message: str) -> None:
    """Create a branch one empty commit ahead of the advisor branch.

    A pull request cannot open on a branch that has no commit of its own.
    """
    head = api(cfg, "GET", f"git/ref/heads/{cfg.advisor_branch}")["object"]["sha"]
    tree = api(cfg, "GET", f"git/commits/{head}")["tree"]["sha"]
    commit = api(cfg, "POST", "git/commits", message=message, tree=tree, parents=[head])
    api(cfg, "POST", "git/refs", ref=f"refs/heads/{branch}", sha=commit["sha"])
