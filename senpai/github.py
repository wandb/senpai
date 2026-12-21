"""A thin wrapper over the `gh` command for the target repository."""

import json
import re
import subprocess
import time

from senpai.config import Config

MARKER = re.compile(r"<!-- senpai (\S+) (\w+) -->\s*")
ITEM = """
        number title body
        labels(first: 20) { nodes { name } }
        comments(last: 50) { nodes { databaseId body } }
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


def gh(*command: str, body: dict | None = None):
    """Run `gh api` with a JSON body and return its JSON reply."""
    command = ["gh", "api", *command]
    if body:
        command += ["--input", "-"]
    done = subprocess.run(
        command, input=json.dumps(body), capture_output=True, text=True
    )
    if done.returncode:
        raise RuntimeError(f"{' '.join(command)}: {done.stderr.strip()}")
    return json.loads(done.stdout or "null")


def api(cfg: Config, method: str, path: str, **body):
    """Call the GitHub REST API on a path under the target repository."""
    return gh("--method", method, f"repos/{cfg.target_repo}/{path}", body=body)


def programme(cfg: Config) -> dict[str, list[dict]]:
    """One snapshot of the programme: its open experiments and its open human issues.

    Each item has its number, title, body, label names and last 50 comments.
    """
    owner, name = cfg.target_repo.split("/")
    variables = {
        "owner": owner,
        "name": name,
        "base": cfg.advisor_branch,
        "label": f"senpai:{cfg.advisor_branch}",
    }

    def flat(item: dict) -> dict:
        labels = [label["name"] for label in item["labels"]["nodes"]]
        return item | {"labels": labels, "comments": item["comments"]["nodes"]}

    query = PROGRAMME.replace("ITEM", ITEM)
    found = gh("graphql", body={"query": query, "variables": variables})
    return {
        kind: [flat(item) for item in items["nodes"]]
        for kind, items in found["data"]["repository"].items()
    }


def open_experiments(cfg: Config) -> list[dict]:
    """The open pull requests whose base is the advisor branch."""
    return api(cfg, "GET", f"pulls?state=open&base={cfg.advisor_branch}&per_page=100")


def label_names(item: dict) -> list[str]:
    return [label["name"] for label in item["labels"]]


def set_status(cfg: Config, pr: dict, status: str) -> None:
    """Replace the status label of a pull request. GitHub creates missing labels."""
    kept = [name for name in label_names(pr) if not name.startswith("status:")]
    labels = [*kept, f"status:{status}"]
    api(cfg, "PUT", f"issues/{pr['number']}/labels", labels=labels)


def post_comment(cfg: Config, number: int, kind: str, body: str) -> None:
    """Comment on a pull request or issue, marked as written by this agent."""
    marked = f"<!-- senpai {cfg.author} {kind} -->\n{body}"
    api(cfg, "POST", f"issues/{number}/comments", body=marked)


def split_comment(body: str) -> tuple[str, str, str]:
    """The author, kind and text of a comment. A human's comment has no author."""
    marked = MARKER.match(body)
    return (marked[1], marked[2], body[marked.end() :]) if marked else ("", "", body)


def create_branch(cfg: Config, branch: str, message: str) -> None:
    """Create a branch one empty commit ahead of the advisor branch.

    A pull request cannot open on a branch that has no commit of its own.
    """
    head = api(cfg, "GET", f"git/ref/heads/{cfg.advisor_branch}")["object"]["sha"]
    tree = api(cfg, "GET", f"git/commits/{head}")["tree"]["sha"]
    commit = api(cfg, "POST", "git/commits", message=message, tree=tree, parents=[head])
    api(cfg, "POST", "git/refs", ref=f"refs/heads/{branch}", sha=commit["sha"])


def delete_branch(cfg: Config, branch: str) -> None:
    api(cfg, "DELETE", f"git/refs/heads/{branch}")


def merges_cleanly(cfg: Config, number: int) -> bool:
    """Whether a pull request has no merge conflict. GitHub works this out lazily."""
    for _ in range(15):
        mergeable = api(cfg, "GET", f"pulls/{number}")["mergeable"]
        if mergeable is not None:
            return mergeable
        time.sleep(2)
    raise RuntimeError(f"GitHub did not say whether #{number} merges cleanly")
