# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: senpai

"""Render and transport launch-time instructions."""

import binascii
import re
from collections.abc import Mapping
from base64 import b64decode
from pathlib import Path
from typing import Literal

from senpai_agent.agent_markdown import read_agent_markdown, strip_spdx_header

INSTRUCTIONS_ROOT = Path(__file__).resolve().parent.parent / "system_instructions"
LAUNCH_CONTEXT_TEMPLATE = INSTRUCTIONS_ROOT / "SENPAI-LAUNCH-CONTEXT.md"
LAUNCH_CONTEXT_ENV = "SENPAI_LAUNCH_CONTEXT_B64"
PLACEHOLDER = re.compile(r"{{([A-Z_][A-Z0-9_]*)}}")
ROLE_TEMPLATE_VALUES = {
    "advisor": (
        "GH_REPO",
        "ADVISOR_BRANCH",
        "WANDB_ENTITY",
        "WANDB_PROJECT",
        "STUDENT_NAMES",
        "NODES_PER_STUDENT",
        "GPUS_PER_STUDENT_NODE",
    ),
    "student": (
        "GH_REPO",
        "ADVISOR_BRANCH",
        "WANDB_ENTITY",
        "WANDB_PROJECT",
        "STUDENT_NAME",
    ),
}


def _render(path: Path, values: Mapping[str, str]) -> str:
    template = read_agent_markdown(path)
    missing = sorted(set(PLACEHOLDER.findall(template)) - values.keys())
    if missing:
        raise ValueError(f"Missing {path.name} values: {', '.join(missing)}")
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], template).strip()


def render_role_prompt(
    path: Path,
    role: Literal["advisor", "student"],
    env: Mapping[str, str],
) -> str:
    """Render one role charter from explicitly allowlisted non-secret values."""

    values = {
        "ROLE": role,
        **{
            name: env[name]
            for name in ROLE_TEMPLATE_VALUES[role]
            if env.get(name)
        },
    }
    return _render(path, values)


def render_launch_context(
    *,
    role: Literal["advisor", "student"],
    github_repo: str,
    wandb_entity: str,
    wandb_project: str,
    backend: str,
    nodes_per_student: int,
    gpus_per_student_node: int,
    timeout_minutes: float,
    max_epochs: int,
    tag: str,
    advisor_branch: str,
    target_base: str,
    gh_history_scope: str,
    students: list[str],
    training_image: str = "",
    autonomous_training: bool = False,
) -> str:
    """Render authoritative runtime and isolation rules."""

    return _render(
        LAUNCH_CONTEXT_TEMPLATE,
        {
            "ROLE": role,
            "GH_REPO": github_repo,
            "WANDB_ENTITY": wandb_entity,
            "WANDB_PROJECT": wandb_project,
            "BACKEND": backend,
            "NODES_PER_STUDENT": str(nodes_per_student),
            "GPUS_PER_STUDENT_NODE": str(gpus_per_student_node),
            "TRAINING_EXECUTION": (
                "remote Kubernetes MPIJob" if nodes_per_student > 1
                else "remote Kubernetes Job" if training_image
                else "local process in the student pod"
            ),
            "TRAINING_IMAGE": training_image or "default (selected by the target for remote training)",
            "RUN_LIMITS": (
                "The advisor and students choose training and evaluation duration. "
                "No per-command timeout or fixed epoch ceiling applies. Omit spec.timeout_seconds. "
                "Respect assignment budgets and any overall campaign deadline."
                if autonomous_training
                else f"Hard limits for each training run: `{timeout_minutes:g}` minutes "
                f"wall-clock and `{max_epochs}` epochs. Do not bypass or extend these limits."
            ),
            "TAG": tag,
            "ADVISOR_BRANCH": advisor_branch,
            "TARGET_BASE": target_base or "<default>",
            "GH_HISTORY_SCOPE": gh_history_scope,
            "STUDENTS": ", ".join(students),
        },
    )


def load_operator_instructions(value: str) -> str:
    """Load optional human guidance without granting it system authority."""

    if not value:
        return ""
    path = Path(value)
    text = read_agent_markdown(path) if path.exists() else strip_spdx_header(value)
    return text.strip()


def decode_launch_context(encoded: str) -> str:
    """Decode the mandatory authoritative context at process startup."""

    if not encoded:
        raise ValueError(f"{LAUNCH_CONTEXT_ENV} is required")
    try:
        context = b64decode(encoded, validate=True).decode()
    except (binascii.Error, UnicodeDecodeError, ValueError) as error:
        raise ValueError(
            f"{LAUNCH_CONTEXT_ENV} must be valid base64-encoded UTF-8"
        ) from error
    if not context.strip():
        raise ValueError(f"{LAUNCH_CONTEXT_ENV} must not be empty")
    return context.strip()
