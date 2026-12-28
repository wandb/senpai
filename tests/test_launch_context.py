import base64

import pytest
import yaml
from launch_test_support import REVISION, launch, launch_args, render_role

from senpai_agent.launch_context import (
    INSTRUCTIONS_ROOT,
    PLACEHOLDER,
    render_role_prompt,
)
from senpai_agent.program_context import ProgramSystemPrompt
from senpai_agent.system_instructions import SenpaiSystemInstructions


def test_default_fleet_is_four_students_with_one_single_gpu_node_each():
    args = launch.Args(
        tag="defaults",
        target_repo_url="https://github.com/example/problem.git",
    )

    assert args.n_students == 4
    assert args.nodes_per_student == 1
    assert args.gpus_per_student_node == 1
    assert args.program_path == ""
    assert args.timeout_minutes == 30
    assert args.max_epochs == 50


@pytest.mark.parametrize("backend", ["kubernetes", "docker", "aws"])
def test_launch_context_records_resolved_runtime_facts(backend):
    args = launch_args(
        tag="foil-run",
        advisor_branch="research-v2",
        target_repo_branch="main",
        nodes_per_student=2,
        gpus_per_student_node=3,
        timeout_minutes=12.5,
        max_epochs=7,
    )

    context = launch.build_launch_context(
        args,
        args.tag,
        ["fern", "frieren"],
        backend=backend,
        role="advisor",
    )

    assert "resolved by the Senpai launcher" in context
    assert "override conflicting compute or run-limit claims" in context
    assert f"Compute backend: `{backend}`" in context
    assert (
        "Training capacity per student: `2` worker nodes x `3` GPUs per node"
        in context
    )
    assert "Role: `advisor`" in context
    assert "GitHub repository: `example/problem`" in context
    assert "W&B project: `wandb-applied-ai-team/senpai-v1`" in context
    assert (
        "Hard limits for each training run: `12.5` minutes wall-clock and `7` epochs"
        in context
    )
    assert "research tag `foil-run`" in context
    assert "advisor branch `research-v2`" in context
    assert "base branch `main`" in context
    assert "fern, frieren" in context
    assert "{{" not in context


def test_launch_context_keeps_role_identity_without_blocking_peer_source_access():
    args = launch_args(tag="bounded", advisor_branch="research")

    advisor = launch.build_launch_context(
        args,
        args.tag,
        ["fern", "stark"],
        backend="kubernetes",
        role="advisor",
    )
    student = launch.build_launch_context(
        args,
        args.tag,
        ["stark"],
        backend="kubernetes",
        role="student",
    )

    assert "Role: `advisor`" in advisor
    assert "Role: `student`" in student
    assert "fern, stark" in advisor
    assert "fern" not in student
    assert "stark" in student
    assert "read other students' PRs and branches targeting `research`" in student
    assert "Students must never modify, commit to, or push another student's branch" in student


@pytest.mark.parametrize(
    ("nodes", "image", "execution"),
    [
        (1, "", "local process in the student pod"),
        (1, f"docker.io/example/training@sha256:{'b' * 64}", "remote Kubernetes Job"),
        (2, f"ghcr.io/example/training@sha256:{'c' * 64}", "remote Kubernetes MPIJob"),
    ],
)
def test_launch_context_tells_students_where_training_runs(nodes, image, execution):
    configmap, _deployment, _secret = render_role(
        "student", launch_args(nodes_per_student=nodes, training_image=image)
    )
    context = base64.b64decode(yaml.safe_load(configmap)["data"][launch.LAUNCH_CONTEXT_ENV]).decode()

    assert f"Training execution: {execution}." in context
    if image:
        assert f"Training image: `{image}`" in context


@pytest.mark.parametrize("role", ["advisor", "student"])
@pytest.mark.parametrize("history_scope", ["branch", "fresh", "repo"])
def test_each_role_receives_authoritative_launch_context(role, history_scope):
    args = launch_args(
        advisor_branch="research",
        nodes_per_student=2,
        gpus_per_student_node=8,
        timeout_minutes=20,
        max_epochs=9,
        gh_history_scope=history_scope,
        extra_instructions="Prefer small, measurable experiments.",
    )

    configmap, _deployment, _secret = render_role(role, args)
    data = yaml.safe_load(configmap)["data"]
    context = base64.b64decode(
        data[launch.LAUNCH_CONTEXT_ENV], validate=True
    ).decode()
    operator = base64.b64decode(
        data["EXTRA_INSTRUCTIONS_B64"], validate=True
    ).decode()

    assert "Compute backend: `kubernetes`" in context
    assert (
        "Training capacity per student: `2` worker nodes x `8` GPUs per node"
        in context
    )
    assert f"Role: `{role}`" in context
    assert "GitHub repository: `example/problem`" in context
    assert "Advisor branch: `research`" in context
    assert "W&B project: `wandb-applied-ai-team/senpai-v1`" in context
    assert "Students in scope: `fern`" in context
    assert data["GH_HISTORY_SCOPE"] == history_scope
    assert f"GitHub history scope: `{history_scope}`" in context
    assert "Advisors may modify only `research` plus PR branches assigned" in context
    assert "unless the GitHub history scope is `repo`" in context
    assert "other PRs and branches in `example/problem`" in context
    assert (
        "Hard limits for each training run: `20` minutes wall-clock and `9` epochs"
        in context
    )
    assert "SENPAI_TIMEOUT_MINUTES" not in data
    assert "SENPAI_MAX_EPOCHS" not in data
    assert data["SENPAI_PROGRAM_SOURCE_COMMIT"] == REVISION
    assert "Prefer small, measurable experiments." not in context
    assert operator == "Prefer small, measurable experiments."


def test_launch_context_source_is_combined():
    root = launch.ROOT / "system_instructions"

    assert (root / "SENPAI-LAUNCH-CONTEXT.md").is_file()
    assert not (root / "SENPAI-LAUNCH-RUNTIME.md").exists()
    assert not (root / "SENPAI-LAUNCH-ISOLATION.md").exists()


@pytest.mark.parametrize("role", ["advisor", "student"])
@pytest.mark.parametrize("path", ["senpai/program.md", 'équipe "A"/program.md'])
def test_each_role_receives_the_configured_program_path(role, path):
    configmap, _deployment, _secret = render_role(
        role,
        launch_args(program_path=path),
    )

    data = yaml.safe_load(configmap)["data"]
    assert data["SENPAI_PROGRAM_PATH"] == path
    assert data["SENPAI_PROGRAM_CONTEXT_FILE"] == (
        "/var/run/senpai-context/program-context.b64"
    )
    assert len(data["SENPAI_PROGRAM_CONTENT_SHA256"]) == 64
    assert "SENPAI_PROGRAM_CONTEXT_B64" not in data


@pytest.mark.parametrize(
    ("role", "template", "students", "role_identity", "other_identity"),
    [
        (
            "advisor",
            "ADVISOR.md",
            ["fern", "frieren"],
            "Students in scope: `fern, frieren`",
            "stark",
        ),
        (
            "student",
            "STUDENT.md",
            ["stark"],
            "Students in scope: `stark`",
            "fern",
        ),
    ],
)
def test_launch_context_owns_role_scoped_runtime_identity(
    role,
    template,
    students,
    role_identity,
    other_identity,
):
    env = {
        "GH_REPO": "acme/widgets",
        "ADVISOR_BRANCH": "research",
        "WANDB_ENTITY": "acme",
        "WANDB_PROJECT": "cfd",
        "STUDENT_NAMES": "fern,frieren",
        "STUDENT_NAME": "stark",
        "NODES_PER_STUDENT": "1",
        "GPUS_PER_STUDENT_NODE": "2",
        "WANDB_API_KEY": "wandb-secret-sentinel",
        "GITHUB_TOKEN": "github-secret-sentinel",
        "EXTRA_INSTRUCTIONS_B64": "mutable-operator-sentinel",
    }

    role_prompt = render_role_prompt(INSTRUCTIONS_ROOT / template, role, env)
    launch_context = launch.build_launch_context(
        launch_args(
            advisor_branch="research",
            nodes_per_student=1,
            gpus_per_student_node=2,
            target_repo_url="https://github.com/acme/widgets.git",
            wandb_entity="acme",
            wandb_project="cfd",
        ),
        "test-track",
        students,
        backend="kubernetes",
        role=role,
    )
    system_prompt = SenpaiSystemInstructions(
        harness="Harness.",
        role=role_prompt,
        program=ProgramSystemPrompt(
            program_path="program.md",
            source_commit=REVISION,
            content="Programme.",
        ),
        launch=launch_context,
    ).prompt

    assert "## Runtime identity" not in role_prompt
    assert "GitHub repository:" not in role_prompt
    assert "W&B project:" not in role_prompt
    assert "## Runtime identity" in system_prompt
    assert f"Role: `{role}`" in system_prompt
    assert "GitHub repository: `acme/widgets`" in system_prompt
    assert "Advisor branch: `research`" in system_prompt
    assert "W&B project: `acme/cfd`" in system_prompt
    assert role_identity in system_prompt
    assert other_identity not in system_prompt
    assert PLACEHOLDER.search(system_prompt) is None
    for excluded in (
        "WANDB_API_KEY",
        "wandb-secret-sentinel",
        "GITHUB_TOKEN",
        "github-secret-sentinel",
        "EXTRA_INSTRUCTIONS_B64",
        "mutable-operator-sentinel",
    ):
        assert excluded not in system_prompt


def test_advisor_role_prompt_retains_multinode_capacity_values(tmp_path):
    template = tmp_path / "ADVISOR.md"
    template.write_text(
        "Capacity: {{NODES_PER_STUDENT}} x {{GPUS_PER_STUDENT_NODE}}\n"
    )

    with pytest.raises(
        ValueError,
        match=(
            "Missing ADVISOR.md values: "
            "GPUS_PER_STUDENT_NODE, NODES_PER_STUDENT"
        ),
    ):
        render_role_prompt(template, "advisor", {})

    assert render_role_prompt(
        template,
        "advisor",
        {
            "NODES_PER_STUDENT": "2",
            "GPUS_PER_STUDENT_NODE": "8",
        },
    ) == "Capacity: 2 x 8"


def test_role_prompt_never_renders_a_secret_placeholder(tmp_path):
    template = tmp_path / "ADVISOR.md"
    template.write_text("Token: {{GITHUB_TOKEN}}\n")

    with pytest.raises(ValueError, match="Missing ADVISOR.md values: GITHUB_TOKEN"):
        render_role_prompt(
            template,
            "advisor",
            {"GITHUB_TOKEN": "github-secret-sentinel"},
        )


def test_role_prompt_rejects_an_unmapped_placeholder_containing_a_digit(tmp_path):
    template = tmp_path / "STUDENT.md"
    template.write_text("Value: {{VALUE2}}\n")

    with pytest.raises(ValueError, match="Missing STUDENT.md values: VALUE2"):
        render_role_prompt(template, "student", {})


def test_role_prompt_does_not_render_placeholders_introduced_by_values(tmp_path):
    template = tmp_path / "ADVISOR.md"
    template.write_text("GPUs: {{GPUS_PER_STUDENT_NODE}}\n")

    rendered = render_role_prompt(
        template,
        "advisor",
        {
            "GPUS_PER_STUDENT_NODE": "{{WANDB_PROJECT}}",
            "WANDB_PROJECT": "must-not-be-rendered",
        },
    )

    assert rendered == "GPUs: {{WANDB_PROJECT}}"


@pytest.mark.parametrize("role", ["advisor", "student"])
def test_autonomous_local_training_lets_the_team_choose_duration_and_epochs(role):
    args = launch_args(autonomous_training=True)
    launch.validate_args(args)
    configmap, _, _ = render_role(role, args)
    data = yaml.safe_load(configmap)["data"]
    context = base64.b64decode(data[launch.LAUNCH_CONTEXT_ENV]).decode()

    assert "advisor and students choose" in context
    assert "No per-command timeout or fixed epoch ceiling" in context
    assert "Omit spec.timeout_seconds" in context
    assert "hard training limits" not in context
    assert "Hard limits for each training run" not in context
    assert "SENPAI_MAX_TRAINING_TIMEOUT_SECONDS" not in data
    if role == "student":
        assert data["SENPAI_AUTONOMOUS_TRAINING"] == "1"


@pytest.mark.parametrize(
    "remote", [{"nodes_per_student": 2}, {"training_image": f"example/worker:sha-{REVISION}"}]
)
def test_remote_workers_cannot_opt_out_of_training_deadlines(remote):
    with pytest.raises(SystemExit, match="autonomous_training requires local"):
        launch.validate_args(launch_args(autonomous_training=True, **remote))

    configmap, _, _ = render_role("student", launch_args(timeout_minutes=20, **remote))
    data = yaml.safe_load(configmap)["data"]
    assert "SENPAI_AUTONOMOUS_TRAINING" not in data
    assert data["SENPAI_MAX_TRAINING_TIMEOUT_SECONDS"] == "1200"
