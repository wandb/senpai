<!--
SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
SPDX-License-Identifier: Apache-2.0
SPDX-PackageName: senpai
-->

# SENPAI

***[reseearch preview]*** -- Paper: [*SENPAI: Self-ExperimentatioN for Physical AI—An Observability-Based Research Harness*](https://openreview.net/forum?id=g0bJFA9gVT)

SENPAI is an semi-autonomous ML research loop - an `Advisor` proposes and reviews experiments; `Students` implement one assigned experiment each, train, and return evidence through GitHub and W&B. SENPAI works best with occasional steering from a domain-expert, steering happens by opening a Github Issue.

SENPAI is problem-agnostic. It runs against a separate target repository, and every experiment branch, commit, and PR lands there—not in this runner repository.


## News
- **[August 2026] MLX.fast challenge:** SENPAI places 7th in MLX.fast - an inference optimization speedup challenge on Mac for Poolside's Laguna 2.1 XS 30B LLM
- **[July 2026]   ICML 2026:** [*SENPAI: Self-ExperimentatioN for Physical AI—An Observability-Based Research Harness*](https://openreview.net/forum?id=g0bJFA9gVT) was presented at the AI for Science Workshop; see the [project site](https://wandb.github.io/senpai/).
- **[June 2026]   ICLR 2026:** Kagent, a SENPAI variant, placed fourth in the [GRaM competition](https://gram-competition.github.io/).

## Quick start

Kubernetes is currently the turnkey deployment path. The GitHub-based coordination protocol is infrastructure-independent, but Docker and direct-host operation still require manual bootstrap; see [Other deployment environments](#other-deployment-environments).

### 1. Prerequisites

- Python 3.13, [uv](https://docs.astral.sh/uv/), Git, and `kubectl`.
- A Kubernetes context and existing namespace with outbound access to GitHub, Anthropic, Exa, and W&B. Your identity must be able to manage Deployments, ConfigMaps, Secrets, ServiceAccounts, Roles, and RoleBindings there.
- An existing PVC with enough space for the dataset, plus concurrent mounts from every scheduled node—normally `ReadWriteMany`, unless your storage driver explicitly supports another multi-node topology. The launcher mounts this claim but does not create it; role state stays on each pod's node-local `emptyDir` volume.
- NVIDIA GPU nodes, the Kubernetes NVIDIA device plugin, and a host driver compatible with the selected training image (CUDA 13 for the shipped student image).
- A target GitHub repository that Senpai can clone and modify.
- Immutable advisor and student images reachable by every cluster node. Remote training also requires the matching executor image.

### 2. Install Senpai

```bash
git clone https://github.com/wandb/senpai.git
cd senpai
uv sync --locked
```

For development, include the test dependencies:

```bash
uv sync --locked --extra dev
```

### 3. Add credentials

```bash
cp example.env .env
```

Fill in the values in the gitignored `.env` file. Model-provider keys are
required when any configured model uses that provider:

```dotenv
GITHUB_TOKEN=
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
CUSTOM_OPENAI_API_KEY=
EXA_API_KEY=
WANDB_API_KEY=
```

| Credential | Required access |
|---|---|
| `GITHUB_TOKEN` | Target-repository Contents, Pull requests, and Issues read/write. A classic token with `repo` scope also works. GitHub CLI authentication is the fallback when this value is absent. |
| `ANTHROPIC_API_KEY` | Required when an `anthropic/...` model is configured. Every default profile uses Anthropic. |
| `OPENAI_API_KEY` | Required when an `openai/...` model is configured. |
| `CUSTOM_OPENAI_API_KEY` | Required when a `custom_openai/...` model is configured. Senpai sends it as the bearer token to `custom_openai_base_url`. |
| `EXA_API_KEY` | General-web and publication search through the credential-isolated `exa_search` tool. |
| `WANDB_API_KEY` | Read/write access to the configured W&B entity and project. |

To add a credential, put its value in `.env` and list its name in the launch
configuration:

```dotenv
HF_TOKEN=abc123
```

```yaml
custom_secret_env_names: [HF_TOKEN]
```

The credential is available to every advisor, student, and delegated child;
its value is redacted from tool output and traces.

`k8s/launch.py` reads shell environment variables first and then the repository-root `.env`; only the GitHub token also falls back to `gh auth token`. Direct Docker or host execution must export or pass credentials explicitly.

The launcher places credentials in a per-launch Kubernetes Secret. Bootstrap
writes GitHub, W&B, and Exa keys to owner-only files in a fresh private directory.
The supervisor consumes and unlinks those files, passes each key through a
one-use descriptor, and drops its stored credentials after starting the worker.
The controller keeps Exa authentication in trusted runtime memory. Root agents
and search children use `exa_search`; terminals and training no longer receive
`EXA_API_KEY`. All delegated runtimes carry Exa through private descriptors
so a general-purpose child can still delegate to a search grandchild. The key
never enters tool parameters or conversation secrets. W&B remains available to
research tools, terminals, training, and tracing. GitHub credentials remain
private to the controller.

Delegated model keys travel through a private descriptor and are resolved in
memory. They do not enter the child environment, except when the same key is
also an intentionally available service credential. In particular, W&B inference
still shares `WANDB_API_KEY` with W&B research and tracing. Separating those
identities is a later change. Linux credential holders disable process dumping;
this reduces inspection risk but does not isolate mutually untrusted processes
that share a UID.

### 4. Prepare the target repository

The target repository needs one concise `program.md` describing the research goal, metrics, data, constraints, allowed edits, and target-specific guidance.

A useful structure is:

- `## Mission` — Explain why the research is being run and name the primary target metric or metrics being optimized.
- `## Data` — Describe where the data lives, its type and structure, train/validation/test splits, and important nuances, exclusions, or caveats.
- `## Evaluation` — Define each evaluation metric concretely and, when using W&B, give its exact logged name, such as `val/loss` rather than "validation loss."
- `## Files` — List the key data-loading, preprocessing, training, scoring, and evaluation files, briefly describing each and whether agents may edit it.
- `## Research` — Add useful task or domain background and possible research directions without prescribing a narrow approach that limits the agents' creativity.

Put it at the repository root. If it lives elsewhere, set `program_path` in `senpai.yaml` or pass `--program_path` at launch. Senpai appends the selected file to every agent's system prompt.

The target repository must be different from the SENPAI runner repository.

### 5. Configure the launch

Copy the checked-in defaults and replace the W&B, branch, PVC, and resource values for your environment:

```bash
cp senpai.yaml senpai.local.yaml
```

The most important settings are:

```yaml
target_repo_branch: main
advisor_branch: senpai-research
program_path: ""  # auto-discover, or set e.g. senpai/program.md

wandb_entity: your-team
wandb_project: your-project

custom_secret_env_names: [HF_TOKEN]  # values come from .env

advisor_model: anthropic/claude-opus-5-5
advisor_reasoning_effort: xhigh
student_model: anthropic/claude-opus-5-5
student_reasoning_effort: high

smart_model: anthropic/claude-opus-5-5
smart_reasoning_effort: xhigh
fast_model: anthropic/claude-sonnet-5
fast_reasoning_effort: medium
frontier_model: anthropic/claude-opus-5-5
frontier_reasoning_effort: max
compaction_trigger_tokens: 600000
compaction_trigger_events: 400

pvc_claim_name: your-existing-pvc
pvc_mount_path: /mnt/data

n_students: 1
nodes_per_student: 1
gpus_per_student_node: 1
cpu_per_gpu: 8
memory_gi_per_gpu: 64
controller_node_selector: []  # e.g. [compute.coreweave.com/node-pool=cpu]

timeout_minutes: 30
max_epochs: 50
```

When upgrading an existing launch configuration, replace `gpus_per_student: N`
with `nodes_per_student: 1` and `gpus_per_student_node: N`. Replace the
`--gpus_per_student N` CLI option with `--gpus_per_student_node N` as well. The
old key and option are no longer accepted. Without a custom `training_image`,
single-node students train in their own GPU pod. More than one node or a custom
training image enables remote supervised training and requires an executor image.

OpenHands uses LiteLLM, so LLM provider names are required as prefixes. For
example, configure Claude Opus 5.5 as `anthropic/claude-opus-5-5`. Anthropic
`reasoning_effort: max` on Claude Opus 5.5, Fable 5.1, Fable 5, Opus 5, and
Sonnet 5 stays provider-native and is sent as `output_config.effort: max`; it
does not enable OpenAI Pro mode.

Use `openai/gpt-6.3-astra` for GPT-6.3 Astra. It accepts `low`, `medium`,
`high`, `xhigh`, and `max`. At `max`, GPT-6.3 Astra runs in standard mode.
The older `openai/gpt-6-astra` and GPT-5.6 profiles use Pro mode at `max`.
Both Astra profiles use stored Responses, explicit 30-minute prompt caching,
and native compaction. They allow 922,000 input tokens and 128,000 output
tokens in a 1,050,000-token context window.

`compaction_trigger_tokens` sets the compaction trigger, 600000 by default. OpenAI
and Anthropic apply it natively for their models. Every other model, including
`wandb/` and `custom_openai/` ones, uses the OpenHands summarizing condenser,
which compacts when the counted input exceeds `compaction_trigger_tokens` (or
the model's input limit, if that is smaller) or when the conversation view
holds more than `compaction_trigger_events` events (default 400). The view
holds what the model sees: the system prompt, messages, actions and
observations; hook executions do not count. A condensation keeps the first four
events and the most recent events that fit in half of whichever limit fired,
the event window or the token cap. The default suits the default Claude models'
1,000,000-token input. Set `compaction_trigger_tokens` below a smaller model's
input limit so LiteLLM's approximate token count has room to err, for example
160000 on a 196,608-token input limit; the launcher warns when it is not below
a `custom_openai/` endpoint's limit.

OpenAI compactions appear as `ResponsesCompactionEvent` entries in the
conversation log. The advisor saves a snapshot with `update_research_state`
and can search `$SENPAI_OPENHANDS_STATE_DIR/research-state.json` for exact
identifiers and decisions. Compaction never queues the file as a new message.

The advisor and students can compact at different sizes.
`advisor_compaction_trigger_tokens` and `student_compaction_trigger_tokens`, and
the matching `advisor_compaction_trigger_events` and
`student_compaction_trigger_events`, set that role's own conversation. A role
without its own value uses `compaction_trigger_tokens` or
`compaction_trigger_events`. Agents on the smart, fast, and frontier profiles
always use the shared values, whichever role starts them: delegated children,
the merge supervisor, and its code reviewer, which also sizes its embedded diff
and discussion from that token trigger. Those profiles run the same models in
every pod, so a trigger sized for the advisor's window never reaches a smaller
helper model. The launcher applies the minimums to each role's values. It warns
about a `custom_openai/` input limit only for the settings that `custom_openai/`
profiles use. This example runs the advisor on GPT-6.3 Astra alongside
DeepSeek students and helpers.

```yaml
advisor_model: openai/gpt-6.3-astra
frontier_model: openai/gpt-6.3-astra
student_model: custom_openai/deepseek-ai/DeepSeek-V4.1-Flash-1017
student_reasoning_effort: xhigh
smart_model: custom_openai/deepseek-ai/DeepSeek-V4.1-Flash-1017
smart_reasoning_effort: xhigh
fast_model: custom_openai/deepseek-ai/DeepSeek-V4.1-Flash-1017
fast_reasoning_effort: low
custom_openai_base_url: https://inference.example.ts.net/v1
custom_openai_context_tokens: 262144     # 196,608-token input limit with the default output budget
compaction_trigger_tokens: 160000        # students and every child agent
advisor_compaction_trigger_tokens: 600000
```

The advisor compacts natively at 600,000 tokens of its 1,050,000-token window.
Students and every child agent compact at 160,000, including the advisor's
frontier children on Astra.

If using W&B Inference use `wandb/` provider as the provider. For example `wandb/zai-org/GLM-5.2`, SENPAI
uses `WANDB_API_KEY` for auth.

For a self-hosted OpenAI-compatible chat-completions server, such as vLLM or
SGLang, prefix the served model ID with `custom_openai/`. Every
`custom_openai/` profile uses the same endpoint, served model, and
`CUSTOM_OPENAI_API_KEY`:

```yaml
student_model: custom_openai/deepseek-ai/DeepSeek-V4.1-Flash-1017
student_reasoning_effort: xhigh
fast_model: custom_openai/deepseek-ai/DeepSeek-V4.1-Flash-1017
fast_reasoning_effort: low
custom_openai_base_url: https://inference.example.ts.net/v1
custom_openai_context_tokens: 100000      # the server's --max-model-len
custom_openai_max_output_tokens: 32768    # per request, including reasoning; default 65536
custom_openai_canonical_model: deepseek/deepseek-v4.1-flash
```

Senpai sends the profile's effort as the request's top-level `reasoning_effort`
and passes it through unchanged, so use values the server accepts. For example,
DeepSeek V4.1 rejects `medium`. SGLang rejects a request when its input plus
`max_tokens` exceeds the context window; vLLM shrinks `max_tokens` to fit.
Senpai therefore limits input to
`custom_openai_context_tokens - custom_openai_max_output_tokens`. OpenHands
condenses history when its local token count passes that limit or the view
passes 80 events, and again when the server rejects a request as too long,
because the local count can differ from the server's. That input limit must be
at least 16,384 tokens, the smallest window OpenHands accepts. Lower the default output
budget of 65,536 for a server with a small window. `custom_openai_canonical_model`
is optional. It selects OpenHands model features for the served model. For
DeepSeek V4.1, `deepseek/deepseek-v4.1-flash` returns each turn's
`reasoning_content` to the server between tool calls. Preflight lists the
endpoint's `/models` from the launch machine. It checks that the configured
model is served and, when the server reports `max_model_len`, that the context
setting does not exceed it. It then sends a one-token chat request for each
configured `custom_openai/` effort, so an effort the server rejects stops the
launch.

The defaults in `senpai.yaml` describe W&B's deployment and should not be copied unchanged into another environment. Every setting can also be overridden on the command line. `--tag` and `--target_repo_url` are required unless your chosen config file supplies them.

Deployments require advisor and student images built from the same SENPAI revision, pinned by digest or `sha-<40-character-commit>` tag. Remote training requires an `executor_image` pinned by `@sha256` digest because that sidecar owns the scoped Kubernetes credential. Digest-pinned Senpai images also require the full matching `senpai_repo_revision`. The source commit must be fetchable from `senpai_repo_url`; its public default is read-only and needs no PR permission. Override it only when using images built from another SENPAI repository. `target_repo_url` is the separate, required repository where agents create commits and PRs.

### 6. Run preflight

```bash
uv run python k8s/launch.py \
  --config_path senpai.local.yaml \
  --tag first-run \
  --target_repo_url https://github.com/OWNER/TARGET.git \
  --preflight_only
```

Preflight authenticates GitHub, Exa, W&B, and every model provider referenced by
the configured model profiles. It also verifies GitHub Contents write access,
resolves the target branch, and rejects student labels already carrying active
assignments. It deliberately skips image validation and makes no cluster
changes. A real launch additionally verifies immutable image syntax and that
both role images identify the same source revision.

### 7. Launch

For a SENPAI commit whose images have been published:

```bash
revision=$(git rev-parse HEAD)

uv run python k8s/launch.py \
  --config_path senpai.local.yaml \
  --tag first-run \
  --target_repo_url https://github.com/OWNER/TARGET.git \
  --advisor \
  --names frieren \
  --advisor_image "ghcr.io/wandb/senpai-advisor:sha-$revision" \
  --student_image "ghcr.io/wandb/senpai-student:sha-$revision"
```

For supervised two-node training, add:

```bash
  --nodes_per_student 2 \
  --gpus_per_student_node 8 \
  --cpu_per_gpu 15 \
  --memory_gi_per_gpu 110 \
  --senpai_repo_revision "$revision" \
  --executor_image "ghcr.io/wandb/senpai-executor@sha256:<manifest-digest>"
```

The cluster must provide the MPIJob API with `runPolicy.suspend` support and
a shared writable PVC. Each student controller remains CPU-only and may
supervise one workload at a time. Before submission, Senpai publishes the clean assignment `HEAD` as a
per-student Git bundle on the PVC. The target launcher submits one MPIJob using
the generated identity and configured worker shape. See the
[target launcher contract](#remote-training-launcher-contract) for the exact
inputs and manifest requirements.

Only the executor sidecar receives a projected Kubernetes token. Its socket
broker accepts the reserved MPIJob, injects ownership, pod hardening, and an
exact-commit bundle checkout, binds the W&B/source annotations, persists the
created UID, and uses UID-preconditioned activation and deletion. It caps every
pod template's `activeDeadlineSeconds` at the workload's remaining time, because
some clusters admit GPU pods outside a ReplicaSet only with a pod deadline. It
also applies `--student_scheduler_name` and `--student_node_selector` to GPU
worker pods. Workloads are
created suspended, so a late ambiguous API request cannot start GPU pods. The
model-facing student has no Kubernetes token or real `kubectl`; its
`kubectl apply -f -` command is a validated socket proxy. A target launcher must
submit the manifest and exit; it must not call `kubectl get`, `wait`, or `logs`.
The supervisor owns polling and cleanup after submission. Generated workload
names reserve space for the MPI launcher's and highest-index worker's suffixes,
so long research and student names still produce valid Kubernetes DNS labels.

`get_training_status` includes a bounded `kubernetes_diagnostics` snapshot while
a workload runs, refreshed at most once every 30 seconds and again at completion.
Live diagnostic reads run separately from status polling, so slow logs do not
delay status or deadline checks.
It includes pod placement, scheduling and container states, recent init and
training logs, and bounded Kubernetes events for the exact workload and pod UIDs.
The snapshot preserves each pod and container state before allocating space to
error messages, events, and log excerpts. Logs from failed and running containers
come before completed containers. Each excerpt retains its beginning and end.
The GPU summary distinguishes the original allocation from GPU requests of
nonterminal pods that are scheduled or still pending. These counts describe
Kubernetes requests, not GPU utilization. W&B completion does not release a
workload while evaluation or cleanup processes are still running.

`get_training_status` also returns `kubernetes_pod_snapshot`, refreshed by the same
background diagnostic cycle without truncating its structured fields. Each successful
capture includes its timestamp, training ID, source commit, workload UID and owned
Pod UIDs.
For each main and init container, `image` is the image reference in the admitted Pod
specification; `imageID` is the value reported by the Kubernetes container runtime.
When `training_image` overrides the target image, `image` records the resulting Pod
image reference. `imageID` is null when Kubernetes has not reported it. Its format
and digest semantics
depend on the container runtime. Do not infer it from the requested image reference
or assume the two strings use the same digest representation.

This evidence is available to the controller after Pod startup, not to a worker
before it starts. The snapshot's `terminal_complete` flag describes terminal status
coverage, so it is normally false while training runs. A successful read has
`capture_error=null`; a failed capture replaces older live evidence with an empty
Pod list, a new timestamp and an explicit error. No snapshot means no capture has
been persisted yet. Check freshness and identity before using it as evidence.
At completion, the last live snapshot retains its original timestamp; use the
terminal receipt below for the final capture. Neither observation releases an
execution hold or authorizes training.

At release, `get_training_status` also includes `kubernetes_pod_receipt`: a structured
snapshot bound to the training ID, source commit and exact workload UID. It records
each observed Pod UID, owner, node, phase, and container image reference, imageID,
restart count, current and previous states, exit code and timestamps. The executor
stores each receipt beside its state file in
`<state-stem>.receipts/<sha256(training_id)>.json`; later reservations do not overwrite
it. Existing receipts are never backfilled with later observations.
The receipt and live snapshot are separate from the 8 KiB diagnostic text.

`complete` requires the expected worker/launcher count and terminal container status
with restart counts and termination timestamps. It describes the observed Pods,
not deleted historical Pods, training-process retries, or scientific quality. Missing
Pods, partial status and API errors are explicit and never imply zero restarts.
Pod-status capture has a 10-second wait limit and a 256-Pod/4-MiB inventory limit.
Normal release waits for receipt persistence. Forced cancellation, deadline expiry
and failed activation attempt capture before deletion; their snapshots can still show
Running containers. If receipt storage fails, the executor reports the failure and
continues forced cleanup so storage exhaustion cannot retain live GPUs indefinitely.

Workload events expose validation failures before the MPI controller creates any
pods. A launcher pod owned through a Job is included only when both owner UIDs
lead to the reserved MPIJob. Log-read failures appear in diagnostics
instead of disappearing silently. These reads stay inside the executor broker;
students receive neither Kubernetes credentials nor namespace-wide read access.
When a smoke run stalls before W&B starts, inspect these diagnostics first.

### Bring your own training image

Build and publish your training image before launch. Set `training_image` to run
training in that image while Senpai supplies the student agent and executor.
Your image keeps its Python, CUDA, and installed dependencies; it does not need
Senpai, OpenHands, or Git. Use a Linux image that supports your worker
architecture, GPU driver, and training command. Multi-node images must also
provide the MPI runtime required by their target launcher.

Any registry reachable by the cluster works, including GitHub Container Registry,
Docker Hub, and CoreWeave Container Registry. Supply an immutable digest:

```yaml
# Add to senpai.local.yaml alongside the Senpai role images and source revision.
training_image: ghcr.io/OWNER/training@sha256:<manifest-digest>
executor_image: ghcr.io/wandb/senpai-executor@sha256:<manifest-digest>
image_pull_secrets: [training-registry]
```

For Docker Hub, use `docker.io/OWNER/training@sha256:<manifest-digest>`.
For CoreWeave Container Registry, use your namespace's full registry endpoint
and repository with `@sha256:<manifest-digest>`. See the
[CWIC registry examples](https://github.com/coreweave/cwic#container-registry)
for namespace login and digest lookup. The training image has no Senpai
revision requirement. `student_image` still selects the Senpai agent runtime.

Create any private-registry pull secrets in the launch namespace before launch,
following the [Kubernetes registry credential instructions](https://kubernetes.io/docs/tasks/configure-pod-container/pull-image-private-registry/).
The Secret must contain registry credentials; Kubernetes cannot use a local
Docker credential helper. `image_pull_secrets` lists the Secret names. Senpai
attaches these references to its pods and remote training pods; agents cannot
select other pull secrets. Omit the list for public images or when cluster-managed
authentication suffices.

Custom-image launches use a CPU student controller and separate GPU pods:
one-node runs submit a Kubernetes Job; multi-node runs submit an MPIJob. The
student terminal stays in Senpai's environment. `run_training` executes a
target-owned submitter, which follows the
[remote training launcher contract](#remote-training-launcher-contract).
Commit training code before running it; Senpai checks out that exact commit in
the training pod. An empty `training_image` keeps the existing training behavior.

### Build the student image on your own base image

Use this image for many short GPU tasks in a specific environment. An example
is kernel work against a competition's judge image. Each single-node student
pod keeps its GPU. The student's terminal, tests, and training run in that
environment. Use `training_image` for long training runs. Each run then starts
in a new GPU pod, and other work can use the GPU between runs.
`Dockerfile.student-on-base` installs Senpai
beside the base image's software in its own Python 3.14 environment, without
Senpai's copy of PyTorch. The student's target environment uses the base
image's interpreter, `/usr/bin/python3` by default, and sees every package
installed for it, including editable installs. When the base image keeps its
packages in a virtual environment, set the `TARGET_PYTHON` build argument to
that environment's interpreter, for example `/opt/sglang/bin/python3` in
SGLang's images. Packages a student installs go into a separate environment under the
student's home directory, where they take precedence over the base image's
copies. Install them with `pip` or `python -m pip`; both reuse the base image's
packages, while `uv pip` cannot see those packages and installs duplicates. When
target code must match the base image exactly, as a judge's does, do not
install a different version of a package the base image provides. The base
image must be Debian or Ubuntu and must not already define UID or GID 10001.

Build and publish the image yourself, from the Senpai revision you will
launch, and keep it in your own registry: it is your target's image, not
Senpai's. Senpai's CI builds `Dockerfile.student-on-base` on a small Debian
base so it keeps working, but publishes nothing from it.

```bash
git clone https://github.com/wandb/senpai.git && cd senpai
git checkout <the 40-character revision you will launch>
docker build --file Dockerfile.student-on-base \
  --build-arg BASE_IMAGE=<registry>/<image>@sha256:<base-digest> \
  --build-arg TARGET_PYTHON=/usr/bin/python3 \
  --build-arg SENPAI_SOURCE_REVISION="$(git rev-parse HEAD)" \
  --tag <your-registry>/<your-image>:<tag> .
docker push <your-registry>/<your-image>:<tag>
```

`SENPAI_SOURCE_REVISION` must be the revision you launch; a student pod
refuses to start when the image's revision differs from `senpai_repo_revision`.
Launch by digest, and name private registries in `image_pull_secrets` as for
`training_image`:

```yaml
student_image: <your-registry>/<your-image>@sha256:<manifest-digest>
senpai_repo_revision: <the 40-character revision you built from>
advisor_image: ghcr.io/wandb/senpai-advisor:sha-<the same revision>
```

### Advisory cluster capacity

Add `--capacity_observer true` to install a dedicated observer. It uses the same
immutable `--executor_image` and source revision, including for single-node
fleets. Both root roles receive `get_cluster_capacity`, which reads a sanitized
ConfigMap snapshot. Without an observer it returns unknown.
It never reserves resources, clears an assignment hold, or authorizes a launch.

With no arguments, the tool reports capacity for the complete configuration in
the snapshot: worker resources, node selectors, tolerations, and preemption policy.
Supply `expected_requirements` to check that configuration against an intended
workload. A mismatch returns unknown with the observed requirements and no counts.
The check compares configuration values; it does not recalculate capacity or
change the workload. Version 1 snapshots lack the complete configuration and
return unknown as invalid.

The observed worker shape comes from `--nodes_per_student`,
`--gpus_per_student_node`, `--cpu_per_gpu`, and `--memory_gi_per_gpu`. Configure
`--capacity_node_selector key=value ...` and
`--capacity_tolerations '{"key":"nvidia.com/gpu","operator":"Exists","effect":"NoSchedule"}'`
to describe the intended workers. These options affect observation only; they do
not change training manifests. Omitted tolerations inherit the GPU toleration
for local single-node training. Remote training observation defaults to no
tolerations; configure these to match the submitted workers.
Explicit tolerations replace these defaults. Use `capacity_tolerations: []` in
YAML or `--capacity_tolerations` without values for an empty override. Enable
`--capacity_hpc_verification true` only where the operator confirms CoreWeave's
preemptible HPC-verification policy. That policy requires the verification
namespace, exact priority class, priority -1, and verification workload name;
other low-priority workloads remain occupied capacity.

The observer subtracts effective requests for all nonterminal Pods, including
CPU-only workloads, bound Pending Pods, concurrent init sidecars, Pod overhead,
and allocated resources during resize. It checks GPU, CPU, and memory on each
Ready, uncordoned node that matches the configured selector and tolerations.
It reports physical availability separately from verified preemptible capacity.
Unbound Pending demand is separate from reservations. Resize accounting retains
the largest declared, allocated, or actuated request, which can conservatively
overcount an infeasible resize. Pod slots, affinity, topology, quota, PVC placement,
launcher overhead, and concurrent submissions remain unassessed. The scheduler
is authoritative; enough resource-fit nodes do not guarantee admission.

The observer waits 30 seconds between collection attempts. API response sizes
and pagination are bounded. A process timer limits collection to 25 seconds and
the full collection/publication attempt to 40 seconds. The tool reports the
observation time and age. ConfigMap directory
projection can add delivery delay; snapshots older than 120 seconds, incomplete
reads, malformed data, and collection failures return unknown without capacity
counts. The projection uses no `subPath`, so kubelet can refresh it.

Installation requires an operator who can create cluster-scoped RBAC and
delegate list access to Nodes and Pods across namespaces. Only the observer's
ServiceAccount receives those permissions, plus get/update access to its one
precreated snapshot ConfigMap. It cannot read Secrets or mutate training jobs.
The observer receives no model, GitHub, W&B, or target-repository credentials;
model containers receive only the read-only sanitized snapshot. Existing
student executor permissions and the apply-only kubectl proxy stay unchanged.

The cutoff stops the observer with the tagged fleet while counting only
`app=senpai` controllers for readiness. It does not gain cluster-wide cleanup
permissions. The launcher prints an operator cleanup command for the observer's
ClusterRole and ClusterRoleBinding, scoped by application, research tag, and
namespace labels; remove those after terminating the fleet.

If a controller state write reports disk-space or quota exhaustion, an active
Kubernetes monitor retries result writes with backoff and reports the pending
write to container stderr. It keeps an observed terminal outcome until it can persist
that outcome, release the workload, and persist the release acknowledgement.
Cancellation and timeout delete the owned workload before waiting for state
storage to recover. The student slot remains occupied until those writes
succeed. Optional diagnostic writes can be skipped without failing the workload. Closing the
controller interrupts storage retries; after storage recovers, restart recovery
uses the last durable record and the existing workload UID. A terminal decision
that could not be persisted cannot survive process loss, so broker deadlines
and normal recovery rules still apply.

The launcher creates routing labels, a launch credential Secret, a separate immutable program-context Secret, role ConfigMaps, and Deployments. Students using remote training also receive one namespaced ServiceAccount, Role, and RoleBinding. It does not create the namespace, PVC, Service, or cluster-wide RBAC.

Student launches are create-only. Before the first write, the launcher rejects
an existing student Deployment, any matching controller Pod, or any matching
nonterminal Job. It checks MPIJobs only when the cluster provides that API;
multi-node students require it. The launcher then creates the per-tag Secret as
an atomic, durable, immutable reservation before it changes GitHub labels or
branches. An advisor-only apply cannot change the Secret data after a student
launch wins the reservation race. It creates each student resource separately
and creates the Deployment last. It never applies changes over an existing
student resource.

A launch that contains students requires an unused tag and per-tag Secret. A
concurrent launch, a tag already used by an advisor-only launch, or an orphaned
resource fails closed. If a launch fails after it reserves the tag, inspect
every resource with that `research-tag` before cleanup. Remove the stale
resources, including `secret/senpai-launch-secrets-<tag>`, only when no
controller or training workload from that launch is still active. Then use a
fresh tag or retry the fully cleaned tag. Dry runs do not query or reserve the
cluster.

The operator's Kubernetes identity must be able to get Deployments; list Pods
and Jobs; discover namespaced APIs; and create Secrets, ConfigMaps, and
Deployments. When the MPIJob API is installed, the identity must also list
MPIJobs so every launch can reject an orphaned workload. Multi-node launches
require that API and create permission for the rendered ServiceAccount, Role,
and RoleBinding. The operator must also hold the permissions delegated by the
Role in that namespace: `create/get/patch/delete` on Jobs and MPIJobs,
`get/list` on Pods, `get` on `pods/log`, and `list` on Events. Otherwise, Role
creation requires explicit `escalate` permission and RoleBinding creation
requires `bind` permission on the referenced Role, in addition to create
permission. See [Kubernetes RBAC delegation restrictions](https://kubernetes.io/docs/reference/access-authn-authz/rbac/#privilege-escalation-prevention-and-bootstrapping).
Advisor launch and reconciliation retain their existing apply permissions
until an immutable student reservation owns the tag.

Inspect and stop the launch:

```bash
kubectl get deployments,pods -l research-tag=first-run
kubectl logs -f deployment/senpai-first-run-frieren -c student
kubectl delete deployments -l research-tag=first-run
kubectl delete jobs -l research-tag=first-run
kubectl delete configmaps,secrets,serviceaccounts,roles,rolebindings -l research-tag=first-run
```

For a multi-node launch, delete `jobs,mpijobs` instead of only `jobs`.

Use `--kube_context` and `--namespace` when the desired cluster is not your current default. Use `--dry_run` to render redacted manifests without checking credentials or writing to the cluster.

## Experiment workflow

GitHub is both the coordination layer and the durable scientific notebook. W&B is the metric and artifact record.

```mermaid
flowchart LR
    H["Advisor records hypothesis, baseline, and acceptance rule"]
    P["Typed draft PR<br/>student:name + status:wip"]
    I["Student implements and commits"]
    T["Supervised training<br/>W&B metrics"]
    R["Structured result<br/>status:review"]
    D["Advisor merges, closes, requests a revision, or sends feedback"]

    H --> P --> I --> T --> R --> D
    D -->|revision| I
```

0. `sync_advisor_branch` fetches the advisor branch into the advisor checkout. Merges happen through the GitHub API, so the checkout holds no credential and does not observe them on its own; the advisor runs this before basing an assignment on the branch, and before publishing so it can rebase local commits onto merged work. Authenticated Git stays in a disposable repository: the checkout receives the objects over a local file fetch and never a token.
1. The advisor creates a falsifiable assignment with the exact required research-base SHA, baseline metrics, expected mechanism, implementation scope, and stopping rules.
2. `create_assignment` creates the student branch and draft PR, embeds a typed assignment record, and applies the routing labels.
3. The assigned student receives one OpenHands conversation for that assignment revision. New PR comments and reviews steer it after the current agent step.
4. The student commits the exact implementation, launches supervised training, records every referenced run in W&B, and uses `post_assignment_comment` for material progress, questions, blockers, or replies. Each typed comment wakes the advisor without changing the PR head, draft state, or labels.
5. The student calls `submit_experiment_result`; the tool validates and publishes the branch before changing the PR to `status:review`.
6. The advisor compares the evidence, then uses the corresponding operation-specific tool to queue a review and merge of a reproducible winner, close a useful negative result, request a new revision, or send non-revision feedback.

Students may borrow peer code on the same advisor branch. Record the source
PR and commit, validate the integration, and write only to the assigned branch
within its allowed scope.

Use `post_peer_comment` for targeted discussion and `broadcast_message` for
breakthroughs that could help other students. Broadcasts reach all other open
assignments on that advisor branch, regardless of draft state or workflow
status. Messages include the sender's PR link and arrive at a safe conversation
boundary. They are optional research context, not authority to change assignments,
holds, or budgets. See the [messaging contract](SPEC.md#github-workflow-tools).

Rollout requires the updated runner and new prompt snapshots. Existing
conversations keep their captured prompts and reject changed snapshots on restart.

When the advisor requires code on GitHub before training or review, use `push_experiment_commit`. It pushes the exact current local commit (HEAD) to the existing GitHub branch for the experiment PR. Commit all changes first. Supply:

- `assignment.pr_number`: the experiment PR number.
- `assignment.assignment_id`: the assignment ID in the advisor's current assignment record on that PR.
- `assignment.revision_id`: the revision ID for the current instructions in that record.
- `assignment.expected_pr_head_sha`: the Git commit identifier (SHA) currently at the head of the GitHub PR.
- `local_commit_sha`: the identifier of the exact current local commit (HEAD) to push.

The tool checks the assigned student, branch, base commit and current instructions. It requires every tracked file to be committed (untracked files may stay) and refuses to overwrite other commits. After pushing, it verifies the new GitHub PR head and checks that the assignment record is unchanged. Retrying the same push is safe, even with the original pre-push PR head SHA.

Pushing does not remove a hold or authorize training. The tool leaves comments, labels and draft state unchanged, and it does not submit a result. It rejects closed PRs and assignment revisions that already have a final experiment result. If the assignment changes during the push, the commit can reach GitHub before the final check fails. Read the current PR and assignment instructions before continuing; do not roll back the push or bypass the tool.

The structured result records its terminal status, exact result commit, W&B run IDs and URLs, bounded conclusion, and baseline/candidate metric comparison when available. Once published for an assignment revision and head, that evidence is immutable: exact duplicate publication is an idempotent replay, while changed evidence requires a new commit or revision. Non-revision feedback continues the same student conversation; a revision request intentionally creates a fresh revision identity and conversation.

Both controllers accept PR events only when the head belongs to the target repository and the PR author currently has write access. Fork PRs and PRs from authors without write access do not route assignments, reviews, or PR feedback. Each poll makes one extra permission request per distinct author of a same-repository PR targeting the advisor branch. Permission results are shared within that poll and refreshed on the next poll. A failed or invalid permission response invalidates the entire GitHub snapshot, including human Issues, so it cannot report a busy student as available. Local child and training-monitor events continue through their independent mailboxes. The added API cost and latency have not been measured in a live launch.

The [GitHub collaborator permission API](https://docs.github.com/en/rest/collaborators/collaborators#get-repository-permissions-for-a-user) reports effective access across repository, team, organization, and enterprise grants. Senpai accepts `permission: write` or `admin`; GitHub maps the `maintain` role to `write` and `triage` to `read`. The `role_name` field does not authorize a PR. Fine-grained tokens need repository Metadata read access for this endpoint. Keep the configured target owner/repository name current after a repository rename.

An authorized open assignment PR reserves its student while it has `status:wip` or `status:review`. Merging or closing the PR releases that reservation. A successful permission lookup reporting that the author lacks write access makes the mailbox report the student as available. Assignment creation still refuses a new assignment while another open PR has that student's label and `status:wip` or `status:review`; resolve that PR before reassigning the student. Sibling assignment mutations within one worker are serialized end to end, including advisor-base publication and student preflight, push, and result publication. Across advisor and student workers, exact assignment, revision, head, and branch-lease preconditions detect stale work; if a revision wins during result publication, SENPAI restores the current revision's WIP routing before returning the stale-result error.

On authorized PRs, comments from verified GitHub owners, members, and collaborators steer the advisor and reach the student. Submitted reviews and inline comments also reach the student. The system ignores untrusted authors, unrecognized bots, and advisor protocol comments. `get_prs` can still retrieve the complete discussion explicitly. If the configured research base changes while an experiment is running, SENPAI emits `research_base_changed` with the assignment's `required_base_sha` and the live `current_base_sha` without cancelling the assignment. When reviewing its terminal result, the advisor either requests a revision on the current base or records why that exact result remains valid with `accept_result_on_current_base`; `merge_experiment` still verifies the live SHA immediately before merging.

A revision request may retain the assignment's recorded base SHA or select the
exact live base SHA. Retain the recorded SHA when a follow-up must preserve the
tested source, including when the advisor only published research notes. This
does not exempt documentation from source checks: the result must still contain
the selected base commit, and merging onto a changed live base still requires
`accept_result_on_current_base`. Selecting a new base requires the student to
incorporate it before running the revised experiment.

Before each assignment or PR-feedback turn, the student controller authenticates
and hydrates the exact assignment head and recorded baseline into
`refs/senpai/assignment/` without resetting the checkout. A revision can
atomically record an explicitly accepted live baseline SHA. Divergent local
history and dirty work are preserved and reported once; an unchanged assignment
reminder does not repeatedly wake the model, while changed refs, local work, or
new feedback still do.

A tool call whose arguments fail validation is answered with the failing field,
the schema at that field, the tool's required fields and one valid example
payload, for Senpai's tools and for the OpenHands terminal and file editor
alike, so the next call can be corrected without guessing.

`get_prs` returns complete PR bodies and discussions. Up to five PRs are returned in context by default; larger selections become a Markdown artifact outside the target checkout so long histories do not pollute the main conversation.

`fetch_branch` lets a student or the advisor fetch one branch of the target
repository, such as a PR's head branch or the advisor branch, into
`refs/remotes/origin/<branch>` of its checkout without changing the checkout. The
agent shells hold no GitHub credential, so `git fetch` and `git pull` are denied
there with a pointer to this tool, as are `git ls-remote`, `git clone` and
`git submodule update --remote` when they target `origin` (other repositories
stay reachable by URL); the fetch runs with the controller's token in a disposable repository and
the checkout receives the objects over a local file fetch, as `sync_advisor_branch`
does for the advisor.

`get_pr_source` lets advisors and students inspect private PR code using the
runtime's credentials. Supply the exact PR base and head SHAs from `get_prs` to
list changed files, then select paths to retrieve complete source and text diffs
in a private artifact outside the target checkout. The reader supports merged
PRs, verifies blob identities, and checks that the PR has not moved before
returning. It accepts at most 100 changed files and eight selected paths, with
256 KiB per source file and 2 MiB per API response. It reports the comparison
merge base separately from the PR base tip. Binary and oversized sources fail
explicitly; the tool does not silently truncate review evidence.

## Long-running training and monitoring

Students do not start GPU work, stream logs, sleep, or poll through the terminal, and the terminal policy denies a GPU job detached with `nohup`, `setsid` or a trailing `&`. Four typed tools make training a durable controller operation:

| Tool | Contract |
|---|---|
| `run_training` | Accepts structured `argv`, `cwd`, a timeout (unless `autonomous_training` is enabled) and `expected_exit_codes` (default `[0]`; a gate that exits 3 when its check fails declares `[0, 3]` so the run is recorded as finished, not failed; local runs only, a remote workload's Kubernetes condition decides). It refuses a worktree whose tracked files differ from `HEAD`, naming them; untracked files such as results, plots and scratch scripts do not block (ignored paths are neither named nor stored). It stores those files (up to 1 MiB each, 2,000 files and 64 MiB per snapshot; the rest are named only) in a snapshot commit whose parent is `HEAD` under `refs/senpai/snapshots/<sha>`, and records `source_commit`, `worktree_snapshot`, the first twenty `untracked_paths` and `untracked_count` in the run record and the observation. Snapshot refs accumulate for the life of the checkout, one per distinct worktree state, and appear in `git log --all`. A Kubernetes worker runs from `HEAD` without the untracked files; a remote launch whose `argv` names one is refused. It supervises either a local process group or one broker-owned Kubernetes workload without blocking. It persists identity, logs, bounded errors, W&B run IDs, and terminal-state monitoring. A run's terminal state wakes the student's controller at once instead of at its next poll tick. A local run whose log stops growing for `SENPAI_TRAINING_LOG_STALL_SECONDS` (default 1800, set per launch with `--training_log_stall_seconds`) is flagged in its record with its last log line, which `get_training_status` returns masked, and raises one informational `log_stalled` monitor signal per stall; the signal says that a quiet measurement session is normal and asks for GPU utilisation and the run's expected duration to be checked before it is cancelled. |
| `get_training_status` | Reads the latest persisted state, exit code, elapsed time, W&B run IDs, and error tail. With `wait_seconds` (up to 600) it waits inside the call until the run reaches a terminal state, polling the record once a second, and returns early when the conversation is interrupted. A repeat call on a run reported running less than 60 s ago waits out the remainder, so a status loop cannot spin faster than once a minute; every running record carries a `status_note` that says to finish the turn or pass `wait_seconds`. Run IDs are read from the run's own output: any W&B host's run page URL and the local `wandb/run-…` directory name. |
| `monitor_training` | Adds a W&B metric, minimize/maximize direction, `lte`, `gte`, `improved_by`, or `regressed_by` gates, a poll interval, and stale-update detection. It cannot disable terminal wakes. |
| `cancel_training` | Stops the local process group through TERM/KILL or deletes the remote workload by its UID, waits for a durable terminal state, and retires its monitor. |

Before each launch, Senpai reads the current GitHub assignment and checks its revision against the conversation identity saved by the controller. A superseded or unbound conversation cannot reserve resources or start training. It can still monitor or cancel its existing runs. If GitHub cannot confirm one current WIP assignment, the launch fails without starting work.

After launch, the student can finish its turn. The deterministic controller polls process state and at most one selected W&B metric without consuming model tokens. A threshold crossing, regression, stale metric, terminal state, or monitor error creates one compact durable event and resumes the same student conversation. One broken monitor cannot block other training, GitHub feedback, or child-agent results.

Before the first metric arrives, an absent W&B run in an accessible project
counts as a missing sample. The monitor keeps polling and emits a stale-metric
signal after `stale_after_seconds`, measured from monitor registration.
Authentication, project-access, and network errors remain hard monitor failures.
A run that disappears after reporting a metric also remains a hard failure.

`improved_by` and `regressed_by` compare with the monitor policy's first observed sample; they do not silently reuse the assignment's documented baseline.

Controller process and container restarts within the same Pod preserve completed
OpenHands events. Local processes are terminated rather than adopted under
unverifiable identity. A local run that ended with its controller is recorded
as `failed` with an unknown exit code, its log tail, and the elapsed time from
its last running record, which is refreshed every 30 seconds. A run still
alive under its verified identity is stopped and recorded as `cancelled`.
Kubernetes workloads are re-adopted only by their
persisted UID and broker-injected ownership; the original student conversation
receives the persisted terminal outcome. Recovery requires retained state and
the same controller Pod UID. Replacing the Pod is not a supported recovery path;
the default state volumes do not survive Pod replacement. With Kubernetes'
[default cascading deletion](https://kubernetes.io/docs/concepts/architecture/garbage-collection/#background-cascading-deletion),
deleting or replacing the controller Pod also deletes its owned MPIJob and
terminates remote training.

Interactive browser operations are progressively disclosed. A fresh root
conversation initially sees only `load_browser`; invoking it adds the fourteen
OpenHands browser operations and records the choice in conversation state so a
resumed conversation restores them. `--no-browser` exposes neither the loader
nor the browser family.

### Remote training launcher contract

With `nodes_per_student > 1` or a configured `training_image`, `run_training`
executes a target-owned submitter. It must submit one `batch/v1` Job for one node
or one `kubeflow.org/v2beta1` MPIJob for multiple nodes through
`kubectl apply -f -`, then exit. A one-node launch does not require the MPIJob API.
The supervisor provides these authoritative environment values:

| Variable | Use in the target launcher |
|---|---|
| `SENPAI_TRAINING_SOURCE_SNAPSHOT` | Absolute Git bundle path on the PVC. Its filename is `<HEAD-SHA>.bundle`; use the full 40-character SHA for `metadata.annotations["senpai.wandb.com/source-commit"]`. |
| `SENPAI_KUBERNETES_WORKLOAD_NAME` | Set `metadata.name`. |
| `SENPAI_KUBERNETES_NAMESPACE` | Set `metadata.namespace`. |
| `SENPAI_WANDB_RUN_ID` | Set `metadata.annotations["senpai.wandb.com/run-id"]` and any framework-specific run-ID arguments. |
| `SENPAI_LAUNCH_SECRET_NAME` | W&B credential source; the broker binds `WANDB_API_KEY` to this Secret's `wandb-api-key` entry. |

The submitter also inherits the launch configuration below. These values do
not automatically become environment variables inside the submitted pods.

| Variables | Manifest requirement |
|---|---|
| `NODES_PER_STUDENT`, `GPUS_PER_STUDENT_NODE` | A one-node Job uses `parallelism: 1`, `completions: 1`, and pod `restartPolicy: Never`. An MPIJob uses one Launcher replica without GPUs, `NODES_PER_STUDENT` Worker replicas, and `slotsPerWorker: GPUS_PER_STUDENT_NODE`. Both MPI roles use `restartPolicy: Never`. |
| `CPU_PER_STUDENT_GPU`, `MEMORY_GI_PER_STUDENT_GPU` | Each worker requests exactly GPUs-per-worker times these CPU and memory amounts, plus the configured GPUs. Launcher CPU and memory may not exceed one GPU's share. Every container declares equal CPU/memory requests and limits; worker GPU requests and limits also match. Only `cpu`, `memory`, and `nvidia.com/gpu` resource keys are supported. |
| `PVC_CLAIM_NAME`, `PVC_MOUNT_PATH` | Each pod template declares exactly one volume for the configured dataset PVC, which supplies the source bundle to the injected checkout. GPU containers also mount that PVC writable. The snapshot resides beneath the configured mount path. |
| `WANDB_ENTITY`, `WANDB_PROJECT` | Pass the configured destination to every container that reports W&B metrics. |
| `SENPAI_TRAINING_IMAGE` | When set, the executor uses this image for every main container, including the MPI launcher. Otherwise the target selects its images. |

Do not include `imagePullSecrets` in submitted pod specifications. The executor
injects only the operator-configured names, including for its source-checkout
init container. Put the training command and working directory in the manifest;
the source checkout is mounted at `/workspace`.

Declare `WANDB_API_KEY` in reporting main containers, including the MPI
launcher when it reports metrics. The broker replaces that entry with the
scoped Secret reference and supplies canonical `WANDB_RUN_ID` to main
containers. It rejects a conflicting explicit run ID and preserves unrelated
target environment variables.

The broker replaces all target `initContainers` with its fixed bundle checkout
at `/workspace` and removes pod-template annotations. Put required target setup
in the image or main command. Target pod labels and scheduling constraints are
preserved, except for Senpai ownership labels and the reserved
`senpai-training-role` label. On GPU worker pods, a configured
`--student_scheduler_name` replaces the target's scheduler and
`--student_node_selector` keys replace the target's values for those keys.
Every pod template's `activeDeadlineSeconds` is capped at the workload deadline;
a shorter target value is kept.
Preserved labels can still affect configured
[admission webhooks](https://kubernetes.io/docs/reference/access-authn-authz/extensible-admission-controllers/#matching-requests-objectselector)
and [network policies](https://kubernetes.io/docs/concepts/services-networking/network-policies/#the-networkpolicy-resource).
Operators must not treat target-controlled labels as a trust boundary.
Use cluster admission policies to enforce node-pool restrictions.
For multi-node runs, the broker adds required hostname anti-affinity
that selects only this run's worker pods. Preserved target affinity rules still
apply and may also constrain launcher placement.

The injected checkout runs as UID/GID 0 and leaves the source tree owned by
root. Target containers that modify the checkout must use a compatible runtime
identity and permissions. Namespaces that enforce Restricted Pod Security
cannot run this checkout.

## Subagents

Use `request_supervisor` for a fresh diagnosis or local repair on an advisor or
student pod. Stop active training and let other helpers finish first. The
[Supervisor](.agents/agents/supervisor.md) also performs final merge reviews.
It receives the research program, failure details and selected PR discussions,
without inherited conversation history, and returns actionable feedback.
Each completed merge review of a current, open PR posts a comment labeled
"Senpai Supervisor — merge review" with its verdict, summary, and reviewed commits. Approval comments
must publish successfully before merging. Review comments do not wake the student.
Each finding names the file it concerns, and a review reports every blocking
finding at once so that one revision can resolve them all.

This LLM agent is separate from the process and training supervisors. A student
can request a Supervisor that executes code on the advisor's checkout. The
target controller pauses its own turns during repair, up to the `smart` task
deadline; other pods continue working. Requests from another role are reports
to verify within the program's constraints.

The model-facing Supervisor has the pod user's local file access and no GitHub
credentials or new Kubernetes permissions. Its merge worker holds GitHub
credentials privately to publish feedback and merge after review. Dead
controllers and Senpai runtime changes still require operational recovery.

`spawn_agents` launches a batch and immediately returns stable task IDs;
`await_agents` collects them with an `all`, `first`, `quorum`, or any-state
`change` join; `change` also surfaces an uncollected terminal result
immediately. A timed-out wait returns current state and suggests non-blocking
next steps; it does not cancel the children. Every child runs in a fresh
OpenHands conversation and separate process group.

Every task must set `model` explicitly to `fast`, `smart`, or `frontier`; there
is no implicit model tier. Read the `delegate-subagents` skill before choosing
the tier, agent specialization, and context policy.

| Agent | Best for | Recommended tier |
|---|---|---|
| [General Purpose](.agents/agents/general-purpose.md) | Bounded work combining terminal investigation, code editing, task tracking, tests, and one controlled level of leaf delegation. | `smart` for ordinary implementation or review; `frontier` for the high-leverage research and technical judgment defined by the delegation skill. |
| [Explore](.agents/agents/explore.md) | Read-only search across code, data, experiment artifacts, papers, or durable conversation history. It returns conclusions with paths and line numbers rather than dumping source. | `fast` for mechanical exploration; `smart` when relationships are subtle. |
| [Search](.agents/agents/search.md) | External research through Exa via the explicit `search_general_web` or `search_research_publications` task form, with primary-source links. | `smart`. |
| [Bash Runner](.agents/agents/bash-runner.md) | Tests, builds, linters, dependency commands, Git inspection, and noisy CLI work. It returns counts and actionable failures rather than raw logs. | `fast`. |

The model tier is independent of the agent specialization. With the default
`agent=general-purpose`, `model=frontier` launches Claude Opus 5.5 at `max`
with the general-purpose terminal and code-editing toolset. Pair `frontier`
with `search_general_web` or `search_research_publications` when the
high-leverage task is external research.

A root spawn batch and its descendants form one delegation tree, which may
create at most eight children total. A role runs at most eight active tasks
concurrently across all trees. Root tasks count toward the tree total, so leave
slots when a General Purpose child needs helpers. Recursion is limited to two
child edges: the root may spawn any agent, and a depth-one General Purpose
child may spawn leaf helpers; Explore, Search, Bash Runner, and all depth-two
children cannot delegate. Each delegated task has an absolute tier deadline,
and descendants inherit the earlier ancestor deadline. A nested child must
await or cancel all of its helpers before returning.
Individual tasks are capped at twenty minutes for `fast`, one hour for `smart`,
and two hours for `frontier`, shortened when an ancestor deadline is nearer.

An await call is capped at five minutes and does not cancel unfinished work.
`agent_status` provides a non-blocking snapshot; with no task IDs, it returns
up to eight direct tasks that are active or have an uncollected terminal result.
`cancel_agents` records terminal cancellation. Atomic records keyed by the
required batch key and each optional task key (or stable list index) make replay
return the original task IDs instead of spawning duplicates.
The deprecated `delegate_agent` name remains visible on root advisor and
student agents only so persisted conversations can resume; it never launches
work and directs callers to `spawn_agents` and `await_agents`.
`include_context=false` sends only the system prompt and task; the child can
still search the supplied parent-history directory. `include_context=true`
also copies the model-visible parent history. The root advisor or student may
leave useful tasks running and receives their terminal results as durable
events; nested children may not detach descendants.

Children share the parent workspace, so their process and conversation are isolated but their filesystem is not. Their model-facing tools receive no GitHub credentials, GitHub workflow tools, or training tools. The merge worker receives a private credential handoff; its reviewer remains token-free and uses an isolated bare repository.

The Exa tool preserves the standalone script's controls: 1–100 results,
publication dates, domains, text filters, freshness, six search types, extra
queries, summaries, and highlight budgets. Both modes default to `deep-reasoning`.
Web searches default to 10 results; publication searches default to 30. The tool
requests full text with no character limit and defaults to a fresh crawl so
Exa's full extraction setting applies. An explicit `max_age_hours` value overrides
freshness; `no_content` requests metadata only. Results retain all text returned
by Exa, including paragraph breaks, alongside summaries, highlights, and metadata.
Missing text is reported. Exa extraction does not download original PDF/HTML files
or guarantee that a publication result contains the entire paper.
Every response saves the complete Markdown under the conversation's observations
directory, outside the target checkout, and returns its file path and character
count. Responses above 30,000 characters return an explicit preview. Agents can
read that file in bounded ranges, including after a search child finishes. This
keeps large searches retrievable without filling one model request with all the evidence.
See the [Exa skill](plugins/senpai/skills/exa-search/SKILL.md) for parameters.

The standalone script retains its original defaults and remains available to
operators outside the agent runtime:
`python plugins/senpai/skills/exa-search/scripts/search_exa.py general-web "query"`.
It uses the operator's `EXA_API_KEY` environment or dotenv configuration. Within
Senpai, agents call `exa_search` because terminals receive no Exa key.

## Task guides

Live advisors and students load Senpai-owned skills only from
`plugins/senpai/skills`; target repositories may also supply project skills.
Guides under `.agents/skills` are for human users and Senpai developers and
are not installed into autoresearch pods.

### Live autoresearch

| Guide | Purpose |
|---|---|
| [Assign an experiment](plugins/senpai/skills/assign-experiment/SKILL.md) | Turn a hypothesis into a typed student branch and draft PR. |
| [Delegate subagents](plugins/senpai/skills/delegate-subagents/SKILL.md) | Launch and coordinate bounded parallel research, review, and implementation help. |
| [Maintain research state](plugins/senpai/skills/maintain-research-state/SKILL.md) | Keep advisor-owned research direction, ideas, and dataset knowledge current and publish them safely. |
| [Submit experiment results](plugins/senpai/skills/submit-experiment-results/SKILL.md) | Commit the tested implementation and publish a structured, evidence-backed result. |
| [Review an experiment](plugins/senpai/skills/review-experiment/SKILL.md) | Merge a reproducible winner, close a useful negative, or request the missing evidence. |
| [Handle human Issues](plugins/senpai/skills/check-human-issues/SKILL.md) | Respond to authenticated human-to-agent messages delivered through GitHub Issues. |
| [Senpai status check](plugins/senpai/skills/senpai-status-check/SKILL.md) | Produce a bounded, read-only GitHub, W&B, and local-controller status report. |
| [Exa search](plugins/senpai/skills/exa-search/SKILL.md) | Search the current web or scholarly publications with mode-specific defaults. |
| [AlphaXiv paper lookup](plugins/senpai/skills/alphaxiv-paper-lookup/SKILL.md) | Get a structured overview before reading a primary paper deeply. |
| [W&B and Weave](plugins/senpai/skills/wandb-primary/SKILL.md) | Inspect runs, metrics, artifacts, evaluations, and agent traces. |

### Human and developer guides

| Guide | Purpose |
|---|---|
| [Bootstrap a target](.agents/skills/bootstrap-target/SKILL.md) | Build `program.md` from a new ML repository. |
| [Experiment report](.agents/skills/experiment-report/SKILL.md) | Create the project-standard `nn_cfd` W&B comparison report; this guide is target-specific rather than part of the generic runtime. |
| [Training code style](literature_and_guidance/TRAINING-CODE-STYLE.md) | Structure expensive ML entrypoints so configuration, artifacts, validation, and failure boundaries stay explicit. |

The repository also contains two reusable optimization case studies:

- [LLM inference optimization](literature_and_guidance/LLM-INFERENCE-OPTIMIZATION-SENPAI-GUIDE.md)
- [LLM training optimization](LLM-TRAINING-OPTIMIZATION-GUIDE.md)

## Architecture and durability

```mermaid
flowchart LR
    GH["GitHub<br/>PR and Issue state"]
    WB["W&B<br/>runs and metrics"]
    A["Advisor<br/>controller + OpenHands"]
    S["Students<br/>controller + OpenHands + GPU"]

    A <--> GH
    S <--> GH
    A --> WB
    S --> WB
```

GitHub PR labels, typed comments, reviews, and human-tagged Issues are the only advisor/student communication protocol; W&B is the shared experiment store. Role-local SQLite stores the ordered delivery inbox and its receipts plus training-monitor policies; it is never shared across nodes.

Each role runs a small Python supervisor around the deterministic controller:

```text
entrypoint
  clone and configure
  exec supervisor

supervisor
  start one controller and discard stored credentials
  terminate descendants and exit when the controller stops or wedges

external process manager
  restart the complete entrypoint to create fresh credential handoffs

controller
  poll -> reconcile -> bounded OpenHands turn -> verify -> acknowledge -> sleep
```

The controller owns cadence, durable events, conversation selection, verified GitHub operations, process supervision, and monitoring. OpenHands owns research judgment, code changes, and evidence interpretation.

- The advisor keeps one conversation UUID across restarts, recovery, and quarantine.
- A student uses one UUID per assignment revision; feedback, monitor events, and child-task results resume that exact conversation. A new assignment revision, or a new assignment PR, takes over active training from the assignment it supersedes, and a superseded conversation's turn is told to finish. A student without local state, such as a replaced pod, starts the current revision directly instead of replaying earlier revisions' feedback.
- Still-actionable GitHub state is re-delivered on the configured reminder cadence, which defaults to at least ten minutes even when GitHub is polled more frequently. Human Issue and PR comment versions are retained across failed or interrupted turns and are never delivered again after successful acknowledgement. New trusted text creates a new version; a changed Human Issue title also creates a new version. `research_base_changed` and student assignment comments are also delivered once per exact event version. Immediate post-turn polls deliver changed state but not timed reminders, so a successful research-only turn cannot enter a no-sleep reminder loop. `research_base_changed` is keyed by assignment, revision, PR head, and the exact required/current base pair; each identity or base movement requires a new decision. Merge repeats the live-base check immediately before its mutation, while external base writers still require strict up-to-date branch protection or a merge queue for an atomic guarantee.
- Each controller model request has a total budget, defaulting to 90 minutes (`SENPAI_LLM_TIMEOUT_SECONDS`). This budget includes OpenHands' five attempts and their 8/16/32/64-second waits (`SENPAI_LLM_NUM_RETRIES`). Neither local inference heartbeats nor other OpenHands activity extend the fixed deadline. The runner discovers new requests within one second and interrupts an expired request. After successful conversation cleanup, the controller preserves the turn behind its provider cooldown without refunding its inference-start or no-progress budgets. This recovery leaves background training and delegated children running. The request watchdog uses the configured budget. It does not diagnose provider silence before that budget expires. The root inactivity timeout can end a request earlier. Set that timeout longer than the request budget if a request must be allowed to use its full budget. A local heartbeat proves that the publisher is running; it does not prove provider progress.
- If request cancellation or conversation cleanup remains stuck for 60 seconds after the request deadline, the supervisor and `/healthz` treat the worker as overdue independently of the root turn's inactivity lease. The supervisor detects expiry on its next poll and applies its existing bounded TERM/KILL cleanup, which also terminates the worker's descendants. Cleanup that raises after request expiry ends the worker instead of starting another inference. Kubernetes, Docker with a restart policy, or another external process manager must restart the complete entrypoint to recreate the consumed credential handoffs. Foreground terminal calls return within ten minutes, delegated children retain hard 20/60/120-minute tier limits, and root turns use a two-hour inactivity lease renewed by OpenHands events. Two consecutive ordinary failed turns end the controller.
- Every input follows one durable `pending -> delivered -> processed` inbox. Authenticated human Issues and PR comments are the interrupt tier: tools get up to 60 seconds to finish before the active run is interrupted and resumed, even when its inbox batch is full. Student assignments and trusted PR feedback share a FIFO queue tier; feedback waits for the next completed agent step without cancelling it. Ordinary events remain FIFO. Turn formation and non-human attachments are bounded to 16 events or 64 KiB; prioritized overflow leads the next turn.
- A completed tool observation renews the three-attempt no-progress budget; timeout, error, interruption, state, and delivery events do not. Thirty-six inference starts on one branch are a separate restart backstop and do not limit one productive run. Either exhausted budget triggers bounded canonical fresh-branch recovery; exhausting recovery quarantines the turn and reports it on every controller start. An authenticated human instruction or a verified `supervisor_recovered` event reopens quarantine and resets both budgets; trusted PR feedback stays pending. A persisted final response is reconciled even if cancellation left the SDK status paused. `SENPAI_INBOX_MAX_STALLED_ATTEMPTS` and `SENPAI_INBOX_MAX_RECOVERY_GENERATIONS` configure recovery.
- Context and history errors trigger bounded recovery on a fresh branch. Transient provider errors pause inference for 30, 60, 120, 240 or 300 seconds, with jitter and any longer `Retry-After` delay. Mailbox polling continues. Permanent provider errors stop the controller.
- The advisor counts exhausted HTTP 500 and 503 retries against the same stored response. After three failed cycles by default, it starts a fresh branch in the same conversation. The branch keeps the original system instructions, latest valid advisor notes and pending messages. A new response starts a new count. Rate limits consume no attempts. If the fresh branch also exhausts its budget, check `SENPAI_TURN_QUARANTINED` and send a new human instruction to resume.
- On restart, an incomplete persisted tool action is rejected rather than replayed implicitly. A checked-out assignment branch that was deliberately rebased or extended locally is preserved and surfaced to its existing student conversation for explicit reconciliation.
- An expired model request consumes its persisted inference-start budget; restarting the container does not refund that attempt. Repeated starts without completed tool progress reach bounded recovery and then quarantine. A persisted final response is reconciled before inference resumes. Terminating the local worker cannot guarantee that the provider cancels an accepted request or stops billing it. These recovery guarantees require the same saved state: a container restart preserves pod-local `emptyDir` data, but replacing the Pod loses it. Back up that state before a Pod replacement.
- The complete OpenHands event log remains locally searchable. Senpai does not prune conversation directories; operators own retention.
- Student state may be ephemeral because the branch, PR, typed result, W&B runs, and Weave trace are the durable handoff.
- Explicit project skills remain available through OpenHands skill context. Repository `AGENTS.md`, `AGENT.md`, and `CLAUDE.md` instruction files are reserved for human-facing development tools and are not loaded as Senpai project context.

The command policy blocks raw GitHub mutations, direct training, `git push`, polling loops, and log streams. Operation-specific typed tools enforce repository, branch, assignment, revision, head-SHA, label, and replay preconditions. This policy keeps routine operations deterministic while leaving high-entropy research work to the agent.

Authenticated Git publication uses `/usr/bin/git` in a temporary bare repository.
It derives the GitHub URL from the configured repository and ignores checkout
remote URLs, hooks, Git configuration, and proxy settings. Assignment creation
fetches only the base commit and tree; replay fetches one generation of parents
to verify the existing assignment. The advisor checkout keeps its shallow boundary.
Publication checks the exact local commit and remote head, then uses a remote
lease. Publication and training both require every tracked file to be
committed; untracked files do not block either. After verified publication, it refreshes
the checkout's local record of the remote branch, so Git status reflects the push.
This also repairs stale records on retry and preserves concurrent updates to that
record. The working branch and files stay in the same checkout. Bootstrap retains
the runner and target pre-push hooks, but no longer installs a Git executable shim
on `PATH`.

When `WANDB_ENTITY` and `WANDB_PROJECT` are configured, [`weave-openhands`](https://github.com/morganmcg1/weave-openhands) traces advisor, student, and child conversations. Each `OPENHANDS_RUN` record includes a direct Weave Agent Observability URL.

## Operations

Useful launch controls:

- `--names frieren,fern` selects stable students; otherwise use `--n_students` and `--student_prefix`.
- `--nodes_per_student` and `--gpus_per_student_node` set the supervised worker topology; `--cpu_per_gpu` and `--memory_gi_per_gpu` bind its worker resources.
- `--controller_node_selector key=value` optionally constrains advisor and multi-node controller placement; the portable default leaves placement unconstrained.
- `--student_node_selector key=value` and `--student_scheduler_name NAME` place the GPU pods students train in, for example `gpu.nvidia.com/class=H200` and `binpack-scheduler`. Single-node students apply them to their own pod. With remote training, the executor applies them to every GPU worker pod, and the CPU controller keeps `--controller_node_selector` and the default scheduler. The capacity observer does not inherit them; set `--capacity_node_selector` to the same values.
- `--agent_pod_labels key=value` adds labels to advisor and student pods, for example to match a NetworkPolicy that admits model-endpoint callers. `--agent_host_aliases ip=hostname` adds `/etc/hosts` entries to the same pods, for example to route a private endpoint's hostname to an in-cluster relay while TLS still verifies that hostname.
- `--autonomous_training true` lets the advisor and students choose training duration and epoch counts. Use it for single-node students that train in their own pod. It overrides `--timeout_minutes` and `--max_epochs`. Omit `spec.timeout_seconds` from `run_training`. The supervisor ignores previously supplied timeout values. Students can still cancel a run and receive stalled-log alerts. Operator cutoffs and pod shutdown still apply.
- By default, `--timeout_minutes` sets the launch-context wall-clock policy and the broker's hard ceiling for remote training. Local training enforces the timeout requested in `run_training`. `--max_epochs` sets the agent-facing epoch policy.
- `--poll_interval_s` and `--poll_jitter_s` control idle GitHub cadence without teaching the model to poll.
- `--training_log_stall_seconds` sets how long a student's local training log may stop growing before the student receives an informational `log_stalled` signal (default 1800). Paired A/B and null measurement sessions are quiet for ten to twenty minutes; raise it for targets whose runs are quieter.
- `--gh_history_scope branch` keeps normal advisor-branch memory, `fresh` creates a shallow ablation checkout, and `repo` exposes full repository history. The launch prompt records this scope; `repo` permits inspecting and learning from other PRs and branches in the target repository. Writes remain limited to the advisor branch and assigned student PR branches. Unrelated experiment runs and historical results still require an explicit human reference.
- `--extra_instructions` accepts optional human operator guidance as a Markdown file or literal user context.
- `human_issues: false` disables GitHub Issue polling for isolated launches.

Senpai uses GitHub's `GET /user` endpoint to identify the owner of its GitHub
credential and mentions that account in issue notifications. It assumes this
account runs the research. An account with GitHub type `User` qualifies, including
a service account registered as an ordinary user. GitHub does not distinguish
those service accounts from personal accounts in this response. No handle
configuration or collaborator lookup is required.
GitHub controls alert delivery through your
[notification settings](https://docs.github.com/en/subscriptions-and-notifications/get-started/configuring-notifications#customizing-your-email-notifications),
including whether to email you about your own activity.

Bot accounts and tokens without a user identity, such as GitHub App installation
tokens and GitHub Actions `GITHUB_TOKEN`, receive no automatic mention. If the
owner lookup fails or returns an invalid identity, Senpai skips the mention and
continues creating the issue or reply.

Senpai identifies its publishing account separately so it can recognize its
own protocol messages. It honors `SENPAI_GITHUB_ACTOR` when configured. Otherwise,
it uses `GET /user`, then GraphQL `viewer { login }` if that request returns
HTTP 403. This supports publishing with installation tokens without using the
publishing bot as a notification recipient.

Advisor and student roots can open an issue with
`create_human_issue(issue_id, title, body)`. The runtime adds the `human` label
and the caller's audience label, then mentions the credential owner, when
available, in the initial issue body. Reusing the same `issue_id` and content
returns the existing issue, even if it is closed; changed content requires a new
ID. Replies to an issue with a trusted Senpai creation marker receive no
automatic mentions.

For human-created issues, the runtime adds mentions only to the earliest saved
Senpai reply. It posts replies first, then selects the lowest comment ID so
concurrent replies from different pods agree. Retrying or editing that first
reply repeats the owner lookup; later replies receive no automatic mentions.

All role images are built from the same source revision. The advisor image excludes CUDA and PyTorch; the student image contains the CUDA/PyTorch runtime; the executor image contains only its Python broker; the cutoff image contains only the minimal job runtime and pinned `kubectl`. Advisor and student builds install Chromium and execute an OpenHands browser smoke test.

The agent runs from the read-only `/opt/senpai-venv`. Both role entrypoints clear inherited `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON`, and `VIRTUAL_ENV` values before starting the controller. Terminals and local supervised training then select the separate writable environment at `$HOME/.venvs/senpai-target` through PATH and uv settings. Install target dependencies there; keep the agent environment unchanged.

For multi-day fleets, [`arm_senpai_cluster_cutoff.sh`](scripts/arm_senpai_cluster_cutoff.sh) creates a cluster-side hard cutoff that does not depend on an operator laptop remaining online. It can also hold a shared start gate until the expected fleet is ready or its readiness deadline expires.

The cutoff Job runs as UID/GID 10001 and deletes only Deployments with the
requested `research-tag` labels. Its Role grants no Secret or ConfigMap
access. The operator fixes the readiness deadline and latest
cutoff time when arming the Job; restarts and failed gate writes cannot extend
that limit. Shared cutoff state is authenticated JSON, never executable shell
input. The shared PVC must support access by UID/GID 10001.

After cutoff, remove retained launch ConfigMaps and Secrets with the existing
label-based cleanup command. Select the context, namespace, and tags used for
the launch:

```bash
kubectl --context "$CONTEXT" -n "$NAMESPACE" delete configmaps,secrets \
  -l "research-tag in ($TAGS_CSV)" --ignore-not-found=true
```

This command leaves PVC data and the cutoff Job, script ConfigMap, and shared
cutoff RBAC resources in place. Operators own their retention and cleanup.

The supervisor serves `/healthz` on all IPv4 interfaces (`0.0.0.0:8080` by
default). It returns HTTP 200 for a live controller lease and HTTP 503 when
the lease is missing, invalid, or expired, or its worker is no longer running.
Kubernetes startup and liveness probes use `httpGet` on fixed port 8080;
repeated failures restart the container without spawning a probe process.
The external process manager restarts the complete entrypoint after the
supervisor exits.
Container restarts resume the advisor or student conversation from pod-local
storage. The supplied manifests also preserve the target checkout and target
Python environment in separate `emptyDir` volumes. Bootstrap keeps the existing
branch, uncommitted files, unpushed commits, and installed target dependencies.
Replacing or rescheduling the Pod starts fresh state, checkout, and target
environment. Store durable outputs on the mounted PVC and publish experiment
work through the supported Git workflow. Stop a container before copying or
snapshotting a live advisor state directory.

`problem_dir` must be a relative child directory outside tracked runner assets
and Git metadata. The dataset PVC mount must not overlap the target checkout or
target Python environment. The launcher rejects these overlaps before reading
credentials.

If the initial clone is interrupted before it records a valid HEAD commit,
bootstrap stops and preserves the retained checkout. Inspect and repair that
checkout before restarting. Bootstrap does not delete it or discard local work
to recover automatically.

### Other deployment environments

GitHub coordination works across Docker, cloud VMs, or local hosts without private networking. The current repository does not yet provide a Compose or direct-host launcher: the Kubernetes manifests perform the source clone, environment assembly, skill installation, token handoff, mounts, and entrypoint selection.

Custom launchers must preserve the target checkout and target environment
alongside role state for equivalent recovery.

To build another launcher, reproduce [entrypoint-advisor.sh](k8s/entrypoint-advisor.sh) or [entrypoint-student.sh](k8s/entrypoint-student.sh), render `SENPAI-LAUNCH-CONTEXT.md` with runtime identity, limits, and isolation through `render_launch_context`, and provide it as base64 in `SENPAI_LAUNCH_CONTEXT_B64`. Pass the built-in role template and its required non-secret values to the Python supervisor, which renders and persists that role snapshot. Keep optional operator guidance in `EXTRA_INSTRUCTIONS_B64`. Persist `/var/lib/senpai/<tag>/advisor` for the advisor. Student execution requires Linux, an NVIDIA runtime, and compatible CUDA hardware; Docker Desktop on macOS cannot run the GPU student image.

The images have no Docker `HEALTHCHECK`. Configure an external monitor to query
`/healthz`, allow startup grace and repeated failures, and restart the container
or repeat host bootstrap when recovery fails. Standalone launchers can set
`SENPAI_HEALTH_PORT`; changing it also requires updating the monitor. Keep port
8080 with the supplied Kubernetes manifests. This listener monitors one
supervisor; GitHub remains the cross-node coordination protocol.

Outside container PID 1, the supervisor cleans up only descendants it observed
before the worker exited. Before restarting the entrypoint, a host process
manager must terminate every descendant process group, including groups created
by detached children, or terminate the workload's cgroup.

## Development and reference

```bash
uv sync --locked --extra dev
uv run pytest -q
bash -n k8s/*.sh scripts/*.sh plugins/senpai/scripts/*.sh
```

Deep references:

- [SPEC.md](SPEC.md): canonical runtime, persistence, safety, and acceptance contract.
- [OpenHands plugin](plugins/senpai/README.md): skills and lifecycle hooks.
- [Harness instructions](system_instructions/SENPAI-HARNESS.md): shared agent/tool contract.
- [Advisor instructions](system_instructions/ADVISOR.md) and [student instructions](system_instructions/STUDENT.md): role workflows.
- [OpenHands fork modifications](https://github.com/morganmcg1/software-agent-sdk/blob/main/FORK_MODS.md): provider continuation, compaction, reasoning, and cache changes.
- [Contributing](CONTRIBUTING.md): development and CLA requirements.
- [W&B dashboard](https://wandb.ai/wandb-applied-ai-team/senpai-v1): the default project's experiment record.
