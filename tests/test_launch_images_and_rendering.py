import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from git_workflow_support import commit_file, git, repository
from launch_test_support import (
    ADVISOR_IMAGE,
    CUSTOM_OPENAI_MODEL,
    ROOT,
    REVISION,
    STUDENT_IMAGE,
    launch,
    launch_args,
    launch_helpers,
    render_role,
    run_launch,
)


def test_default_config_exposes_every_model_profile_and_effort():
    config = yaml.safe_load(launch.SENPAI_CONFIG.read_text())

    assert {
        name
        for profile in ("advisor", "student", "smart", "fast", "frontier")
        for name in (f"{profile}_model", f"{profile}_reasoning_effort")
    } <= set(config)
    assert {
        "advisor_model": "anthropic/claude-opus-5-5",
        "advisor_reasoning_effort": "xhigh",
        "student_model": "anthropic/claude-opus-5-5",
        "student_reasoning_effort": "high",
        "smart_model": "anthropic/claude-opus-5-5",
        "smart_reasoning_effort": "xhigh",
        "fast_model": "anthropic/claude-sonnet-5",
        "fast_reasoning_effort": "medium",
        "frontier_model": "anthropic/claude-opus-5-5",
        "frontier_reasoning_effort": "max",
        "compaction_trigger_tokens": 600_000,
        "compaction_trigger_events": 400,
    }.items() <= config.items()
    assert config["program_path"] == ""
    assert "custom_secret_env_names" not in config
    assert launch_args().custom_secret_env_names == []
    assert config["senpai_repo_url"] == "https://github.com/wandb/senpai.git"
    assert config["senpai_repo_revision"] == ""
    assert "repo_url" not in config
    assert "repo_revision" not in config


def test_yaml_config_parses_secret_names_as_lists(monkeypatch, tmp_path):
    config_path = tmp_path / "senpai.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "tag": "config-test",
                "target_repo_url": "https://github.com/example/problem.git",
                "custom_secret_env_names": ["HF_TOKEN", "DATASET_LICENSE_KEY"],
                "image_pull_secrets": ["ghcr", "coreweave"],
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["launch.py"])

    args = launch.sp.parse(launch.Args, config_path=str(config_path))

    assert args.custom_secret_env_names == ["HF_TOKEN", "DATASET_LICENSE_KEY"]
    assert args.image_pull_secrets == ["ghcr", "coreweave"]


@pytest.mark.parametrize("secret_names", [[], ["ghcr", "docker-hub", "coreweave"]])
def test_launch_renders_image_pull_secrets_for_every_pod(secret_names):
    result = run_launch(
        "--advisor", "--advisor_image", ADVISOR_IMAGE,
        "--student_image", STUDENT_IMAGE,
        "--senpai_repo_revision", REVISION,
        "--capacity_observer",
        "--executor_image", f"ghcr.io/wandb/senpai-executor@sha256:{'b' * 64}",
        *(["--image_pull_secrets", *secret_names] if secret_names else []),
    )

    assert result.returncode == 0, result.stderr
    rendered = re.sub(r"^--- .+ ---$", "---", result.stdout, flags=re.MULTILINE)
    deployments = [
        document for document in yaml.safe_load_all(rendered)
        if isinstance(document, dict) and document.get("kind") == "Deployment"
    ]
    assert len(deployments) == 3
    for deployment in deployments:
        assert deployment["spec"]["template"]["spec"]["imagePullSecrets"] == [
            {"name": name} for name in secret_names
        ]


def test_launch_rejects_the_retired_gpu_option_instead_of_abbreviating_it():
    result = run_launch("--gpus_per_student", "8")

    assert result.returncode == 2
    assert "unrecognized arguments: --gpus_per_student 8" in result.stderr


@pytest.mark.parametrize(
    "image",
    [
        f"ghcr.io/wandb/senpai:sha-{'a' * 40}",
        f"ghcr.io/wandb/senpai@sha256:{'b' * 64}",
        f"registry.example:5000/team/senpai@sha256:{'c' * 64}",
    ],
)
def test_image_reference_accepts_only_full_source_sha_tags_or_digests(image):
    assert launch_helpers.is_immutable_image_reference(image)


@pytest.mark.parametrize(
    "image",
    [
        "",
        "ghcr.io/wandb/senpai:latest",
        "ghcr.io/wandb/senpai:sha-deadbeef",
        f"ghcr.io/wandb/senpai:sha-{'A' * 40}",
        f"ghcr.io/wandb/senpai@sha256:{'b' * 63}",
    ],
)
def test_image_reference_rejects_mutable_or_incomplete_pins(image):
    assert not launch_helpers.is_immutable_image_reference(image)


def test_digest_image_reference_rejects_source_sha_tags():
    assert launch_helpers.is_digest_image_reference(
        f"ghcr.io/wandb/senpai@sha256:{'b' * 64}"
    )
    assert not launch_helpers.is_digest_image_reference(
        f"ghcr.io/wandb/senpai:sha-{REVISION}"
    )


def test_multinode_executor_requires_a_registry_digest():
    result = run_launch(
        "--advisor_image",
        ADVISOR_IMAGE,
        "--student_image",
        STUDENT_IMAGE,
        "--nodes_per_student",
        "2",
        "--executor_image",
        f"ghcr.io/wandb/senpai-executor:sha-{REVISION}",
    )

    assert result.returncode != 0
    assert "--executor_image must use an immutable @sha256 digest" in result.stderr


@pytest.mark.parametrize(
    "registry",
    ["ghcr.io/acme", "docker.io/acme", "registry.example:5000/acme/team"],
)
def test_custom_training_image_is_independent_of_senpai_revision(registry):
    training_image = f"{registry}/trainer@sha256:{'c' * 64}"
    result = run_launch(
        "--advisor_image", ADVISOR_IMAGE, "--student_image", STUDENT_IMAGE,
        "--senpai_repo_revision", REVISION,
        "--training_image", training_image,
        "--executor_image", f"ghcr.io/wandb/senpai-executor@sha256:{'b' * 64}",
        "--image_pull_secrets", "training-registry",
    )

    assert result.returncode == 0, result.stderr
    rendered = re.sub(r"^--- .+ ---$", "---", result.stdout, flags=re.MULTILINE)
    documents = [doc for doc in yaml.safe_load_all(rendered) if isinstance(doc, dict)]
    config = next(doc["data"] for doc in documents if doc["kind"] == "ConfigMap")
    assert config["SENPAI_TRAINING_IMAGE"] == training_image
    assert config["SENPAI_REPO_REVISION"] == REVISION
    assert json.loads(config["SENPAI_IMAGE_PULL_SECRETS"]) == ["training-registry"]
    pod = next(doc for doc in documents if doc["kind"] == "Deployment")["spec"]["template"]["spec"]
    assert {container["name"] for container in pod["containers"]} == {
        "student", "kubernetes-executor"
    }


@pytest.mark.parametrize(
    "training_image,expected_error",
    [
        ("docker.io/acme/trainer:latest", "--training_image must use an immutable @sha256 digest"),
        (f"docker.io/acme/trainer@sha256:{'c' * 64}", "--executor_image must use an immutable @sha256 digest"),
    ],
)
def test_custom_training_requires_pinned_training_and_executor_images(training_image, expected_error):
    result = run_launch(
        "--advisor_image", ADVISOR_IMAGE, "--student_image", STUDENT_IMAGE,
        "--training_image", training_image,
    )

    assert result.returncode != 0
    assert expected_error in result.stderr


def test_source_revision_is_derived_from_a_full_sha_tag():
    image = f"ghcr.io/wandb/senpai:sha-{REVISION}"

    assert launch_helpers.source_revision_for_image(image) == REVISION


def test_digest_image_requires_an_explicit_source_revision():
    image = f"ghcr.io/wandb/senpai@sha256:{'b' * 64}"

    assert launch_helpers.source_revision_for_image(image, REVISION) == REVISION
    with pytest.raises(
        ValueError, match="require an explicit senpai_repo_revision"
    ):
        launch_helpers.source_revision_for_image(image)


def test_explicit_revision_must_match_the_source_sha_tag():
    image = f"ghcr.io/wandb/senpai:sha-{REVISION}"

    with pytest.raises(ValueError, match="does not match"):
        launch_helpers.source_revision_for_image(image, "b" * 40)


def test_dry_run_binds_each_role_image_to_the_derived_source_revision():
    result = run_launch(
        "--advisor",
        "--advisor_image",
        ADVISOR_IMAGE,
        "--student_image",
        STUDENT_IMAGE,
    )

    assert result.returncode == 0, result.stderr
    rendered_yaml = re.sub(r"^--- .+ ---$", "---", result.stdout, flags=re.MULTILINE)
    documents = [
        document
        for document in yaml.safe_load_all(rendered_yaml)
        if isinstance(document, dict)
    ]
    deployments = {
        document["metadata"]["labels"]["role"]: document
        for document in documents
        if document.get("kind") == "Deployment"
    }
    assert {
        role: deployment["spec"]["template"]["spec"]["containers"][0]["image"]
        for role, deployment in deployments.items()
    } == {"advisor": ADVISOR_IMAGE, "student": STUDENT_IMAGE}
    assert {
        document["data"]["SENPAI_REPO_REVISION"]
        for document in documents
        if document.get("kind") == "ConfigMap"
    } == {REVISION}


@pytest.mark.parametrize("role", ["advisor", "student"])
def test_runner_repository_is_explicit_in_every_role_configmap(role):
    args = launch_args(
        senpai_repo_url="https://github.com/example/senpai-fork.git"
    )

    configmap, _deployment, _secret = render_role(role, args)
    config = yaml.safe_load(configmap)["data"]

    assert config["SENPAI_REPO_URL"] == args.senpai_repo_url
    assert config["SENPAI_REPO_REVISION"] == REVISION
    assert config["TARGET_REPO_URL"] == args.target_repo_url


def test_launch_rejects_role_images_from_different_source_revisions():
    result = run_launch(
        "--advisor_image",
        ADVISOR_IMAGE,
        "--student_image",
        f"ghcr.io/wandb/senpai-student:sha-{'b' * 40}",
    )

    assert result.returncode != 0
    assert "same source revision" in result.stderr


@pytest.mark.parametrize("role", ["advisor", "student"])
def test_launch_rejects_a_mutable_image_for_either_role(role):
    images = {"advisor": ADVISOR_IMAGE, "student": STUDENT_IMAGE}
    images[role] = f"ghcr.io/wandb/senpai-{role}:latest"

    result = run_launch(
        "--advisor_image",
        images["advisor"],
        "--student_image",
        images["student"],
    )

    assert result.returncode != 0
    assert f"--{role}_image must be an immutable digest" in result.stderr


@pytest.mark.parametrize("role", ["advisor", "student"])
def test_role_bootstrap_verifies_both_checkout_and_image_source_revision(role):
    _configmap, deployment, _secret = render_role(role)
    command = yaml.safe_load(deployment)["spec"]["template"]["spec"]["containers"][
        0
    ]["args"][0]

    assert (
        'fetch --depth 1 "$SENPAI_REPO_URL" "$SENPAI_REPO_REVISION"' in command
    )
    assert 'test "$(git rev-parse HEAD)" = "$SENPAI_REPO_REVISION"' in command
    assert (
        'test "$SENPAI_IMAGE_REVISION" = "$SENPAI_REPO_REVISION"' in command
    )


@pytest.mark.parametrize("role", ["advisor", "student"])
def test_role_bootstrap_reuses_runner_checkout_without_touching_target(role, tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source, _remote, revision = repository(source_root)

    _configmap, deployment, _secret = render_role(role)
    command = yaml.safe_load(deployment)["spec"]["template"]["spec"]["containers"][
        0
    ]["args"][0]
    workspace_root = tmp_path / "workspace"
    runner = workspace_root / "senpai"
    bootstrap = "set -e\numask 022\n" + command[
        command.index("askpass=") : command.index("exec bash")
    ]
    bootstrap = bootstrap.replace("/tmp/senpai-git-askpass", str(tmp_path / "askpass"))
    bootstrap = bootstrap.replace(
        "/tmp/senpai-supervisor.", str(tmp_path / "handoff.")
    )
    bootstrap = bootstrap.replace("/workspace", str(workspace_root))
    umask_output = tmp_path / "umask"
    handoff_output = tmp_path / "handoffs"
    bootstrap += '''
test "${GITHUB_TOKEN+x}${GH_TOKEN+x}${WANDB_API_KEY+x}${EXA_API_KEY+x}" = ""
printf '%s\\n' "$SENPAI_GITHUB_TOKEN_FILE" "$SENPAI_WANDB_API_KEY_FILE" "$SENPAI_EXA_API_KEY_FILE" >> "$HANDOFF_OUTPUT"
umask > "$UMASK_OUTPUT"
'''
    env = os.environ | {
        "GITHUB_TOKEN": "github-fixture",
        "GH_TOKEN": "github-alias-fixture",
        "WANDB_API_KEY": "wandb-fixture",
        "EXA_API_KEY": "exa-fixture",
        "SENPAI_IMAGE_REVISION": revision,
        "SENPAI_REPO_REVISION": revision,
        "SENPAI_REPO_URL": str(source),
        "UMASK_OUTPUT": str(umask_output),
        "HANDOFF_OUTPUT": str(handoff_output),
    }

    subprocess.run(["bash", "-c", bootstrap], check=True, env=env)
    first_handoffs = [Path(path) for path in handoff_output.read_text().splitlines()]
    for path in first_handoffs:
        path.unlink()
    first_handoffs[0].parent.rmdir()
    target = runner / "target"
    target.mkdir()
    git(target, "init", "--quiet")
    git(target, "config", "user.name", "Student")
    git(target, "config", "user.email", "student@example.com")
    target_revision = commit_file(target, "state.txt", "committed\n", "state")
    (target / "state.txt").write_text("in progress\n")
    target_status = git(target, "status", "--short")
    git(runner, "remote", "set-url", "origin", str(tmp_path / "stale.git"))

    subprocess.run(["bash", "-c", bootstrap], check=True, env=env)

    assert git(target, "rev-parse", "HEAD") == target_revision
    assert git(target, "status", "--short") == target_status
    assert (target / "state.txt").read_text() == "in progress\n"
    assert git(runner, "remote", "get-url", "origin") == str(source)
    assert git(runner, "rev-parse", "HEAD") == revision
    new_handoffs = [Path(path) for path in handoff_output.read_text().splitlines()[3:]]
    assert len(new_handoffs) == 3
    handoff_dir = new_handoffs[0].parent
    assert handoff_dir != first_handoffs[0].parent
    assert handoff_dir.stat().st_mode & 0o777 == 0o700
    for path, expected in zip(
        new_handoffs, ("github-fixture", "wandb-fixture", "exa-fixture"), strict=True
    ):
        assert path.parent == handoff_dir
        assert path.read_text() == expected
        assert path.stat().st_mode & 0o777 == 0o600
    assert int(umask_output.read_text().strip(), 8) == 0o22


def test_multinode_kubectl_wrapper_can_be_reinstalled(tmp_path):
    entrypoint = (ROOT / "k8s" / "entrypoint-student.sh").read_text()
    wrapper = entrypoint[
        entrypoint.index('    proxy_dir="$LOGDIR/bin"') : entrypoint.index(
            "    for _ in $(seq 1 180)"
        )
    ]
    script = f"set -e\numask 077\n{wrapper}"
    env = os.environ | {"LOGDIR": str(tmp_path / "state")}

    subprocess.run(["bash", "-c", script], check=True, env=env)
    subprocess.run(["bash", "-c", script], check=True, env=env)

    kubectl = tmp_path / "state" / "bin" / "kubectl"
    assert kubectl.stat().st_mode & 0o777 == 0o500
    assert kubectl.read_text() == (
        '#!/bin/sh\nexec "$SENPAI_PYTHON" -P -m senpai_agent.kubernetes_executor kubectl "$@"\n'
    )
    assert list(kubectl.parent.glob(".kubectl.*")) == []


@pytest.mark.parametrize(
    "gate",
    ["relative/start-gate", "/tmp/start-gate", "/mnt/shared/../escape"],
)
def test_start_gate_must_be_a_normalized_path_beneath_the_shared_pvc(gate):
    args = launch_args(pvc_mount_path="/mnt/shared", start_gate_path=gate)

    with pytest.raises(SystemExit, match="shared PVC"):
        launch.validate_timing_args(args)


def test_start_gate_is_rendered_when_it_is_beneath_the_shared_pvc():
    args = launch_args(
        pvc_mount_path="/mnt/shared",
        start_gate_path="/mnt/shared/gates/start",
    )

    launch.validate_timing_args(args)
    configmap, _deployment, _secret = render_role("student", args)

    assert yaml.safe_load(configmap)["data"]["SENPAI_START_GATE_PATH"] == (
        "/mnt/shared/gates/start"
    )


@pytest.mark.parametrize(
    "path",
    ["/program.md", "../program.md", "senpai/../program.md", "policy.md"],
)
def test_launch_rejects_a_program_path_outside_the_target_repo(path):
    result = run_launch("--program_path", path)

    assert result.returncode != 0
    assert "--program_path" in result.stderr


def test_launcher_captures_program_before_the_remote_ref_disappears(
    tmp_path, monkeypatch
):
    workspace, remote, _head = repository(tmp_path)
    program_path = 'équipe "A"/program.md'
    (workspace / program_path).parent.mkdir()
    source_commit = commit_file(
        workspace, program_path, "Stable launch policy.\n", "add policy"
    )
    git(workspace, "push", "origin", f"{source_commit}:refs/heads/research")
    monkeypatch.setattr(launch, "github_repository_url", lambda _repo: str(remote))

    snapshot = launch.load_launch_program_snapshot(
        "https://github.com/acme/widgets.git", "research", "", "github-token"
    )
    git(remote, "update-ref", "-d", "refs/heads/research")

    assert snapshot.source_commit == source_commit
    assert snapshot.program_path == program_path
    assert snapshot.content == "Stable launch policy."


@pytest.mark.parametrize("role", ["advisor", "student"])
def test_program_secret_is_immutable_and_projected_read_only(role):
    program = launch.ProgramSystemPrompt(
        program_path="program.md",
        source_commit=REVISION,
        content="Test launch research policy.",
    )
    name, manifest = launch_helpers.render_program_context_secret(
        "test-track", launch.encode_program_system_prompt(program)
    )
    document = yaml.safe_load(manifest)
    assert document["immutable"] is True
    encoded = base64.b64decode(document["data"]["program-context"]).decode()
    assert launch.decode_program_system_prompt(encoded) == program
    configmap, deployment, _credentials = render_role(role)
    config = yaml.safe_load(configmap)["data"]
    pod_template = yaml.safe_load(deployment)["spec"]["template"]
    assert pod_template["metadata"]["annotations"][
        "senpai.wandb.com/program-context-secret"
    ] == name
    pod = pod_template["spec"]
    volume = next(
        item for item in pod["volumes"] if item["name"] == "program-context"
    )
    assert volume["secret"] == {
        "secretName": name,
        "items": [{"key": "program-context", "path": "program-context.b64"}],
    }
    mount = next(
        item for item in pod["containers"][0]["volumeMounts"]
        if item["name"] == "program-context"
    )
    assert mount == {
        "name": "program-context",
        "mountPath": "/var/run/senpai-context",
        "readOnly": True,
    }
    assert config["SENPAI_PROGRAM_CONTENT_SHA256"] == program.content_sha256
    assert config["SENPAI_PROGRAM_SOURCE_COMMIT"] == program.source_commit


def test_program_secret_payload_and_name_stay_within_kubernetes_limits():
    program = launch.ProgramSystemPrompt(
        program_path="program.md",
        source_commit=REVISION,
        content="x" * (256 * 1024),
    )
    name, manifest = launch_helpers.render_program_context_secret(
        "t" * 63, launch.encode_program_system_prompt(program)
    )
    assert len(name) <= 63
    assert launch.decode_program_system_prompt(
        base64.b64decode(yaml.safe_load(manifest)["data"]["program-context"]).decode()
    ) == program
    with pytest.raises(ValueError, match="1 MiB"):
        launch_helpers.render_program_context_secret(
            "track", "x" * (1024 * 1024 + 1)
        )


def test_launch_secret_contains_each_credential_and_both_roles_reference_it():
    expected_values = {
        "github-token": "github",
        "anthropic-api-key": "anthropic",
        "exa-api-key": "exa",
        "wandb-api-key": "wandb",
    }

    _configmap, _deployment, secret = render_role("advisor")
    secret_document = yaml.safe_load(secret)
    assert {
        key: base64.b64decode(value).decode()
        for key, value in secret_document["data"].items()
    } == expected_values

    for role in ("advisor", "student"):
        _configmap, deployment, _secret = render_role(role)
        container = yaml.safe_load(deployment)["spec"]["template"]["spec"][
            "containers"
        ][0]
        references = {
            item["name"]: item["valueFrom"]["secretKeyRef"]
            for item in container["env"]
        }
        assert references == {
            "GITHUB_TOKEN": {
                "name": "senpai-launch-secrets-test-track",
                "key": "github-token",
            },
            "ANTHROPIC_API_KEY": {
                "name": "senpai-launch-secrets-test-track",
                "key": "anthropic-api-key",
            },
            "EXA_API_KEY": {
                "name": "senpai-launch-secrets-test-track",
                "key": "exa-api-key",
            },
            "WANDB_API_KEY": {
                "name": "senpai-launch-secrets-test-track",
                "key": "wandb-api-key",
            },
        }


def test_secret_env_refs_preserve_environment_names_and_secret_keys():
    fragment = launch.secret_env_refs(
        [("OPENAI_API_KEY", "openai-api-key"), ("HF_TOKEN", "HF_TOKEN")],
        "launch-secret",
    )

    assert yaml.safe_load("env:\n" + fragment) == {
        "env": [
            {
                "name": "OPENAI_API_KEY",
                "valueFrom": {
                    "secretKeyRef": {
                        "name": "launch-secret",
                        "key": "openai-api-key",
                    }
                },
            },
            {
                "name": "HF_TOKEN",
                "valueFrom": {
                    "secretKeyRef": {
                        "name": "launch-secret",
                        "key": "HF_TOKEN",
                    }
                },
            },
        ]
    }
    assert launch.secret_env_refs([], "launch-secret") == ""


def test_custom_secrets_are_shared_by_both_roles_without_entering_configmaps():
    names = ["HF_TOKEN", "DATASET_LICENSE_KEY"]
    args = launch_args(custom_secret_env_names=names)

    for role in ("advisor", "student"):
        configmap, deployment, secret = render_role(role, args)
        config = yaml.safe_load(configmap)["data"]
        secret_data = yaml.safe_load(secret)["data"]
        environment = yaml.safe_load(deployment)["spec"]["template"]["spec"][
            "containers"
        ][0]["env"]
        references = {
            item["name"]: item["valueFrom"]["secretKeyRef"]
            for item in environment
            if item["name"] in names
        }

        assert config["SENPAI_CUSTOM_SECRET_ENV_NAMES"] == ",".join(names)
        assert all(name not in config for name in names)
        assert {
            name: base64.b64decode(secret_data[name]).decode() for name in names
        } == {name: f"{name.lower()}-secret" for name in names}
        assert references == {
            name: {
                "name": "senpai-launch-secrets-test-track",
                "key": name,
            }
            for name in names
        }


def test_role_model_configuration_preserves_the_configured_efforts():
    args = launch_args(
        advisor_model="openai/gpt-5.6-sol",
        advisor_reasoning_effort="max",
        student_model="anthropic/claude-opus-4-8",
        student_reasoning_effort="medium",
        smart_model="anthropic/claude-sonnet-4-6",
        smart_reasoning_effort="high",
        fast_model="openai/gpt-5.6-mini",
        fast_reasoning_effort="none",
        frontier_model="openai/gpt-5.6-sol",
        frontier_reasoning_effort="max",
        compaction_trigger_tokens=180_000,
        compaction_trigger_events=600,
    )

    advisor_config, _deployment, _secret = render_role("advisor", args)
    student_config, _deployment, _secret = render_role("student", args)
    advisor = yaml.safe_load(advisor_config)["data"]
    student = yaml.safe_load(student_config)["data"]

    assert advisor["SENPAI_OPENHANDS_MODEL"] == args.advisor_model
    assert advisor["SENPAI_OPENHANDS_REASONING_EFFORT"] == "max"
    assert student["SENPAI_OPENHANDS_MODEL"] == args.student_model
    assert student["SENPAI_OPENHANDS_REASONING_EFFORT"] == "medium"
    for config in (advisor, student):
        assert config["SENPAI_OPENHANDS_SMART_MODEL"] == args.smart_model
        assert config["SENPAI_OPENHANDS_SMART_REASONING_EFFORT"] == "high"
        assert config["SENPAI_OPENHANDS_FAST_MODEL"] == args.fast_model
        assert config["SENPAI_OPENHANDS_FAST_REASONING_EFFORT"] == "none"
        assert config["SENPAI_OPENHANDS_FRONTIER_MODEL"] == args.frontier_model
        assert config["SENPAI_OPENHANDS_FRONTIER_REASONING_EFFORT"] == "max"
        assert config["SENPAI_COMPACTION_TRIGGER_TOKENS"] == "180000"
        assert config["SENPAI_COMPACTION_TRIGGER_EVENTS"] == "600"
        assert config["SENPAI_CHILD_COMPACTION_TRIGGER_TOKENS"] == "180000"
        assert config["SENPAI_CHILD_COMPACTION_TRIGGER_EVENTS"] == "600"


def test_each_role_gets_its_own_compaction_trigger_and_children_the_shared_one():
    args = launch_args(
        compaction_trigger_tokens=160_000,
        compaction_trigger_events=500,
        advisor_compaction_trigger_tokens=800_000,
        student_compaction_trigger_events=300,
    )

    advisor_config, _deployment, _secret = render_role("advisor", args)
    student_config, _deployment, _secret = render_role("student", args)
    advisor = yaml.safe_load(advisor_config)["data"]
    student = yaml.safe_load(student_config)["data"]

    assert advisor["SENPAI_COMPACTION_TRIGGER_TOKENS"] == "800000"
    assert advisor["SENPAI_COMPACTION_TRIGGER_EVENTS"] == "500"
    assert student["SENPAI_COMPACTION_TRIGGER_TOKENS"] == "160000"
    assert student["SENPAI_COMPACTION_TRIGGER_EVENTS"] == "300"
    for config in (advisor, student):
        assert config["SENPAI_CHILD_COMPACTION_TRIGGER_TOKENS"] == "160000"
        assert config["SENPAI_CHILD_COMPACTION_TRIGGER_EVENTS"] == "500"


def test_role_compaction_triggers_parse_from_yaml_and_cli(monkeypatch, tmp_path):
    config_path = tmp_path / "senpai.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "tag": "config-test",
                "target_repo_url": "https://github.com/example/problem.git",
                "compaction_trigger_tokens": 160_000,
                "advisor_compaction_trigger_tokens": 800_000,
            }
        )
    )
    monkeypatch.setattr(
        sys, "argv", ["launch.py", "--student_compaction_trigger_events", "300"]
    )

    args = launch.sp.parse(launch.Args, config_path=str(config_path))

    assert args.advisor_compaction_trigger_tokens == 800_000
    assert args.advisor_compaction_trigger_events is None
    assert args.student_compaction_trigger_tokens is None
    assert args.student_compaction_trigger_events == 300
    assert launch.compaction_trigger(args, "student", "tokens") == (
        "compaction_trigger_tokens",
        160_000,
    )


def test_students_receive_the_training_log_stall_interval_from_the_launch_config():
    _config, _deployment, _secret = render_role("advisor")
    student_config, _deployment, _secret = render_role("student")
    student = yaml.safe_load(student_config)["data"]
    advisor = yaml.safe_load(_config)["data"]

    assert student["SENPAI_TRAINING_LOG_STALL_SECONDS"] == "1800"
    assert "SENPAI_TRAINING_LOG_STALL_SECONDS" not in advisor

    tuned, _deployment, _secret = render_role(
        "student", launch_args(training_log_stall_seconds=2400)
    )
    assert yaml.safe_load(tuned)["data"]["SENPAI_TRAINING_LOG_STALL_SECONDS"] == "2400"

    with pytest.raises(SystemExit, match="training_log_stall_seconds must be at least 1"):
        launch.validate_timing_args(launch_args(training_log_stall_seconds=0))


def test_launch_rejects_a_compaction_trigger_below_provider_minimum():
    args = launch_args(compaction_trigger_tokens=49_999)

    with pytest.raises(SystemExit, match="must be at least 50000"):
        launch.validate_model_config(args)


def test_launch_rejects_an_event_trigger_the_condenser_cannot_split():
    args = launch_args(compaction_trigger_events=11)

    with pytest.raises(SystemExit, match="must be at least 12"):
        launch.validate_model_config(args)


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("advisor_compaction_trigger_tokens", 49_999, "at least 50000"),
        ("advisor_compaction_trigger_events", 11, "at least 12"),
        ("student_compaction_trigger_tokens", 49_999, "at least 50000"),
        ("student_compaction_trigger_events", 11, "at least 12"),
    ],
)
def test_launch_applies_the_compaction_minimums_to_each_role(setting, value, message):
    with pytest.raises(SystemExit, match=f"--{setting} must be {message}"):
        launch.validate_model_config(launch_args(**{setting: value}))


def test_a_students_only_launch_ignores_the_advisor_compaction_trigger():
    launch.validate_model_config(
        launch_args(advisor=False, advisor_compaction_trigger_tokens=49_999)
    )


def custom_openai_launch_args(**overrides) -> launch.Args:
    model = "custom_openai/served-model"
    values = {
        "student_model": model,
        "student_reasoning_effort": "xhigh",
        "smart_model": model,
        "smart_reasoning_effort": "xhigh",
        "fast_model": model,
        "fast_reasoning_effort": "low",
        "custom_openai_base_url": "https://inference.example.test/v1",
        "custom_openai_context_tokens": 262_144,
        "custom_openai_max_output_tokens": 65_536,
    }
    values.update(overrides)
    return launch_args(**values)


def test_launch_warns_when_the_token_trigger_is_not_below_the_input_limit(capsys):
    # The SDK caps the condenser's trigger at the 196,608-token input limit, so
    # a 200000 trigger would leave no headroom for token-count error.
    launch.validate_model_config(
        custom_openai_launch_args(compaction_trigger_tokens=200_000)
    )

    warning = capsys.readouterr().err
    assert "WARNING: --compaction_trigger_tokens 200000" in warning
    assert "input limit of 196608 tokens" in warning


def test_launch_stays_quiet_when_the_token_trigger_leaves_headroom(capsys):
    launch.validate_model_config(
        custom_openai_launch_args(compaction_trigger_tokens=160_000)
    )

    assert capsys.readouterr().err == ""


def test_a_large_advisor_trigger_on_a_native_model_beside_custom_openai_students(
    capsys,
):
    launch.validate_model_config(
        custom_openai_launch_args(
            advisor_model="openai/gpt-6-astra",
            advisor_compaction_trigger_tokens=800_000,
            frontier_model="openai/gpt-6-astra",
            compaction_trigger_tokens=160_000,
        )
    )

    assert capsys.readouterr().err == ""


def test_the_warning_names_the_role_setting_a_custom_openai_role_uses(capsys):
    launch.validate_model_config(
        custom_openai_launch_args(
            compaction_trigger_tokens=160_000,
            student_compaction_trigger_tokens=200_000,
        )
    )

    warning = capsys.readouterr().err
    assert "WARNING: --student_compaction_trigger_tokens 200000" in warning
    assert warning.count("WARNING:") == 1


def test_custom_openai_children_are_checked_against_the_shared_trigger(capsys):
    launch.validate_model_config(
        custom_openai_launch_args(
            compaction_trigger_tokens=200_000,
            student_compaction_trigger_tokens=160_000,
        )
    )

    warning = capsys.readouterr().err
    assert "WARNING: --compaction_trigger_tokens 200000" in warning
    assert "student_compaction_trigger_tokens" not in warning


def test_openai_ultra_launch_value_is_rejected():
    args = launch_args(
        frontier_model="openai/gpt-5.6-sol",
        frontier_reasoning_effort="ultra",
    )

    with pytest.raises(SystemExit, match="choose one of"):
        launch.validate_model_config(args)


@pytest.mark.parametrize(
    "model", ["anthropic/claude-opus-5-5", "openai/gpt-6-astra", "openai/gpt-6.3-astra"]
)
def test_launch_accepts_max_for_every_model_profile(model):
    args = launch_args(
        advisor_model=model,
        advisor_reasoning_effort="max",
        student_model=model,
        student_reasoning_effort="max",
        smart_model=model,
        smart_reasoning_effort="max",
        fast_model=model,
        fast_reasoning_effort="max",
        frontier_model=model,
        frontier_reasoning_effort="max",
    )

    launch.validate_model_config(args)


@pytest.mark.parametrize("nodes_per_student", [1, 2])
def test_each_student_receives_only_its_own_wandb_tag(nodes_per_student):
    result = run_launch(
        "--names", "fern,frieren",
        "--student_prefix", "track",
        "--advisor_branch", "noam",
        "--nodes_per_student", str(nodes_per_student),
        "--senpai_repo_revision", REVISION,
        "--advisor_image", ADVISOR_IMAGE,
        "--student_image", STUDENT_IMAGE,
        "--executor_image", f"ghcr.io/wandb/senpai-executor@sha256:{'b' * 64}",
    )

    assert result.returncode == 0, result.stderr
    rendered = re.sub(r"^--- .+ ---$", "---", result.stdout, flags=re.MULTILINE)
    documents = [
        document for document in yaml.safe_load_all(rendered)
        if isinstance(document, dict)
    ]
    configmaps = {
        document["metadata"]["name"]: document["data"]
        for document in documents if document.get("kind") == "ConfigMap"
    }
    students = {
        document["metadata"]["labels"]["student"]: document
        for document in documents
        if document.get("kind") == "Deployment"
        and document["metadata"]["labels"]["role"] == "student"
    }

    assert set(students) == {"track-fern", "track-frieren"}
    for student_name, deployment in students.items():
        for container in deployment["spec"]["template"]["spec"]["containers"]:
            environment = {}
            for source in container["envFrom"]:
                environment.update(configmaps[source["configMapRef"]["name"]])
            environment.update({
                item["name"]: item.get("value") for item in container.get("env", [])
            })
            assert environment["WANDB_TAGS"].split(",") == [
                "senpai", "noam", student_name
            ]


def test_wandb_gateway_is_rendered_for_every_role():
    model = "wandb/zai-org/GLM-5.2"
    args = launch_args(
        advisor_model=model,
        advisor_reasoning_effort="max",
        student_model=model,
        student_reasoning_effort="max",
        smart_model=model,
        smart_reasoning_effort="max",
        fast_model=model,
        fast_reasoning_effort="max",
        frontier_model=model,
        frontier_reasoning_effort="max",
        wandb_entity="research-team",
        wandb_project="mlxfast",
    )

    for role in ("advisor", "student"):
        configmap, _deployment, _secret = render_role(role, args)
        config = yaml.safe_load(configmap)["data"]
        assert config["SENPAI_OPENHANDS_MODEL"] == model
        assert config["WANDB_ENTITY"] == "research-team"
        assert config["WANDB_PROJECT"] == "mlxfast"

    launch.validate_model_config(args)


def custom_openai_args(**overrides) -> launch.Args:
    return launch_args(
        **{
            "student_model": CUSTOM_OPENAI_MODEL,
            "student_reasoning_effort": "xhigh",
            "smart_model": CUSTOM_OPENAI_MODEL,
            "smart_reasoning_effort": "xhigh",
            "fast_model": CUSTOM_OPENAI_MODEL,
            "fast_reasoning_effort": "low",
            "frontier_model": "anthropic/claude-fable-5-1",
            "frontier_reasoning_effort": "max",
            "custom_openai_base_url": "https://inference.example.test/v1",
            "custom_openai_context_tokens": 100_000,
            "custom_openai_canonical_model": "deepseek/deepseek-v4.1-flash",
            **overrides,
        }
    )


def test_custom_openai_endpoint_is_rendered_for_every_role_that_uses_it():
    args = custom_openai_args()

    for role in ("advisor", "student"):
        configmap, deployment, secret = render_role(role, args)
        config = yaml.safe_load(configmap)["data"]
        environment = yaml.safe_load(deployment)["spec"]["template"]["spec"][
            "containers"
        ][0]["env"]
        assert {
            key: value for key, value in config.items() if "CUSTOM_OPENAI" in key
        } == {
            "SENPAI_CUSTOM_OPENAI_BASE_URL": "https://inference.example.test/v1",
            "SENPAI_CUSTOM_OPENAI_CONTEXT_TOKENS": "100000",
            "SENPAI_CUSTOM_OPENAI_MAX_OUTPUT_TOKENS": "65536",
            "SENPAI_CUSTOM_OPENAI_CANONICAL_MODEL": "deepseek/deepseek-v4.1-flash",
        }
        assert {
            "name": "CUSTOM_OPENAI_API_KEY",
            "valueFrom": {
                "secretKeyRef": {
                    "name": "senpai-launch-secrets-test-track",
                    "key": "custom-openai-api-key",
                }
            },
        } in environment
        assert "custom-openai-api-key" in yaml.safe_load(secret)["data"]

    launch.validate_model_config(args)
    assert launch.custom_openai_served_model(args) == (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    )
    assert launch.custom_openai_efforts(args) == ["low", "xhigh"]


def test_roles_without_custom_openai_models_omit_the_endpoint():
    configmap, _deployment, _secret = render_role(
        "advisor",
        custom_openai_args(
            smart_model="anthropic/claude-opus-5-5",
            fast_model="anthropic/claude-sonnet-5",
            fast_reasoning_effort="medium",
        ),
    )

    assert not any(
        "CUSTOM_OPENAI" in key for key in yaml.safe_load(configmap)["data"]
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"custom_openai_base_url": ""}, "custom_openai_base_url must be an http"),
        (
            {"custom_openai_base_url": "inference.example.test/v1"},
            "custom_openai_base_url must be an http",
        ),
        ({"custom_openai_context_tokens": 0}, "context_tokens must exceed"),
        ({"custom_openai_max_output_tokens": 0}, "must be positive"),
        ({"custom_openai_max_output_tokens": 100_000}, "context_tokens must exceed"),
        (
            {
                "custom_openai_context_tokens": 40_000,
                "custom_openai_max_output_tokens": 32_768,
            },
            "by at least 16384",
        ),
        (
            {"fast_model": "custom_openai/Qwen/Qwen3-Coder"},
            "share one served model",
        ),
    ],
)
def test_launch_rejects_an_incomplete_custom_openai_endpoint(overrides, message):
    with pytest.raises(SystemExit, match=message):
        launch.validate_model_config(custom_openai_args(**overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"advisor_reasoning_effort": "extreme"}, "choose one of"),
        ({"student_model": "openai/gpt-6-astra", "student_reasoning_effort": "none"}, "unsupported for"),
        (
            {
                "advisor_model": "anthropic/claude-opus-4-8",
                "advisor_reasoning_effort": "ultra",
            },
            "choose one of",
        ),
        (
            {
                "advisor_model": "openai/gpt-5.60",
                "advisor_reasoning_effort": "max",
            },
            "unsupported for",
        ),
    ],
)
def test_launch_rejects_unsupported_reasoning_effort(overrides, message):
    with pytest.raises(SystemExit, match=message):
        launch.validate_model_config(launch_args(**overrides))


@pytest.mark.parametrize(
    ("model", "provider_env", "secret_key"),
    [
        ("anthropic/claude-opus-4-8", "ANTHROPIC_API_KEY", "anthropic-api-key"),
        ("openai/gpt-5.6-sol", "OPENAI_API_KEY", "openai-api-key"),
        ("wandb/zai-org/GLM-5.2", "WANDB_API_KEY", "wandb-api-key"),
        (CUSTOM_OPENAI_MODEL, "CUSTOM_OPENAI_API_KEY", "custom-openai-api-key"),
    ],
)
def test_roles_mount_only_the_provider_used_by_their_models(
    model, provider_env, secret_key
):
    args = launch_args(
        advisor_model=model,
        student_model=model,
        smart_model=model,
        fast_model=model,
        frontier_model=model,
    )

    _configmap, deployment, secret = render_role("advisor", args)
    secret_keys = set(yaml.safe_load(secret)["data"])
    environment = yaml.safe_load(deployment)["spec"]["template"]["spec"][
        "containers"
    ][0]["env"]
    environment_names = [item["name"] for item in environment]

    assert secret_keys == {"github-token", secret_key, "exa-api-key", "wandb-api-key"}
    assert len(environment_names) == len(set(environment_names))
    assert set(environment_names) == {
        "GITHUB_TOKEN",
        provider_env,
        "EXA_API_KEY",
        "WANDB_API_KEY",
    }


def test_role_mounts_include_its_main_model_and_shared_profiles_only():
    args = launch_args(
        advisor_model="anthropic/claude-opus-4-8",
        student_model="openai/gpt-5.6",
        smart_model="anthropic/claude-opus-4-8",
        fast_model="anthropic/claude-haiku-4-5",
        frontier_model="anthropic/claude-opus-4-8",
        frontier_reasoning_effort="xhigh",
    )

    mounted = {}
    for role in ("advisor", "student"):
        _configmap, deployment, _secret = render_role(role, args)
        environment = yaml.safe_load(deployment)["spec"]["template"]["spec"][
            "containers"
        ][0]["env"]
        mounted[role] = {item["name"] for item in environment}

    common = {"GITHUB_TOKEN", "ANTHROPIC_API_KEY", "EXA_API_KEY", "WANDB_API_KEY"}
    assert mounted["advisor"] == common
    assert mounted["student"] == common | {"OPENAI_API_KEY"}


def test_pod_template_hash_covers_complete_config_and_secret_content():
    config = "kind: ConfigMap\ndata:\n  POLL_INTERVAL: '60'\n"
    secret = launch_helpers.render_launch_secret(
        "track",
        "github",
        "exa",
        "wandb",
        anthropic_api_key="anthropic",
        openai_api_key="openai",
        custom_secrets={},
    )

    first = launch_helpers.pod_template_hash(config, secret)

    assert first == launch_helpers.pod_template_hash(config, secret)
    assert first != launch_helpers.pod_template_hash(
        config.replace("'60'", "'120'"), secret
    )
    assert first != launch_helpers.pod_template_hash(
        config, secret.replace("d2FuZGI=", "bmV3LXdhbmRi")
    )


@pytest.mark.parametrize("role", ["advisor", "student"])
def test_rendered_role_annotation_matches_its_effective_content_hash(role):
    configmap, deployment, secret = render_role(role)

    annotation = yaml.safe_load(deployment)["spec"]["template"]["metadata"][
        "annotations"
    ]["senpai.wandb.com/content-hash"]

    program = launch.ProgramSystemPrompt(
        program_path="program.md",
        source_commit=REVISION,
        content="Test launch research policy.",
    )
    _name, program_secret = launch_helpers.render_program_context_secret(
        "test-track", launch.encode_program_system_prompt(program)
    )
    assert annotation == launch_helpers.pod_template_hash(
        configmap, secret, program_secret
    )
