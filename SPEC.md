# Senpai OpenHands runtime contract

Status: implemented on the OpenHands rewrite branch. [SPEC-CORE.md](SPEC-CORE.md)
holds the agreed design for the small core that will replace this runtime.

## Objective

Senpai is a small deterministic Python control plane around OpenHands.
OpenHands owns research judgment, code changes, evidence interpretation, and
bounded delegation. Python owns operations that should not depend on an LLM
composing fragile tool calls:

- GitHub polling, workflow operations, and verification;
- pushing experiment commits to their existing GitHub PR branches;
- training process supervision and W&B metric monitoring;
- conversation selection and durable local events;
- command policy and stop checks; and
- cadence, retry, deadlines, and shutdown.

The rewrite preserves the advisor/student research workflow while reducing raw
data copied through model history and removing Claude Code runtime
dependencies.

## Invariants

1. Agent commits and PRs land in the target repository, never in this runner.
2. GitHub and W&B are the durable research records.
3. GitHub PRs and Issues are the only cross-node protocol.
4. An LLM does not poll, sleep, tail logs, supervise processes, or assemble a
   multi-call GitHub transaction.
5. GitHub mutations are typed, preconditioned, convergent on replay, and
   verified against remote state.
6. The advisor uses one durable conversation UUID. A student uses one UUID per
   assignment revision, and monitor wakes continue it. A new assignment
   revision takes over active training from the one it supersedes.
7. Conversation and generated artifact state cannot fall back into the target
   checkout.
8. Senpai does not prune conversation history.
9. Among Senpai images, only the student image carries CUDA, PyTorch, and the
   training stack. Operators may supply a separate training image.
10. Secret values are passed at narrow executor boundaries and redacted before
    monitored content is attached. Custom secret names are explicit.
11. Hivemind is disabled, not redesigned, in this change.

## Control loop and remote protocol

```text
entrypoint
  clone/configure
  exec python -m senpai_agent.supervisor advisor|student

Python supervisor
  start one controller worker process group
  forget stored credentials after handoff
  TERM/KILL descendants and exit when the worker stops or its lease expires

Python controller worker
  poll GitHub + local durable monitor/event state
  reconcile the target checkout
  start one bounded OpenHands turn
  verify durable state
  sleep/backoff/jitter
```

The worker publishes an atomic lease containing its PID, current phase, hard
deadline, completed-turn counter, and active LLM request timestamps and deadline. A
non-model-visible heartbeat updates `llm_request_heartbeat_at` while preserving
the request's original `llm_request_started_at` and `llm_request_deadline`.
The latter uses the monotonic clock and spans the complete logical request,
including SDK retries, with `SENPAI_LLM_TIMEOUT_SECONDS` as its total budget.
The heartbeat does not add conversation events or renew either deadline. Local
heartbeat publication is not evidence of provider progress. The conversation
runner checks for a newly active request at least once per second while its
event loop is responsive. Once it observes expiry, it interrupts and cancels
the active inference and raises `ModelRequestDeadlineExceeded`. Cancellation
and conversation cleanup retain the expired lease until cleanup completes. A
request that completes before the watchdog observes its expiry clears normally;
the discovery interval is not a strict instantaneous cutoff. Successful cleanup
allows a controller cooldown without terminating background training or delegated
children. Cleanup that raises ends the worker rather than starting another inference.
The supervisor starts exactly one worker.
A worker crash, clean exit, or expired lease causes descendant cleanup and a
nonzero supervisor exit. An operator stop returns zero. An external process
manager owns restart and backoff. The supervisor is independent of OpenHands
and Kubernetes.
OpenHands events renew the root turn's lease; its configured timeout measures
inactivity rather than total elapsed time. Provider, tool, training, and child
deadlines remain hard. Workspace reconciliation renews its lease before each
Git command for that command's timeout plus 30 seconds, so a slow fetch ends on
its own timeout with a Git error rather than an expired lease. The two hops of
an authenticated fetch share one timeout.
The supervisor serves `/healthz` on all IPv4 interfaces, using port 8080 by
default. Both the supervisor and `/healthz` treat an expired phase as unhealthy.
They allow 60 seconds after the model request deadline for cooperative
cancellation and cleanup. After that grace, an uncleared request deadline is
unhealthy even while the phase deadline and heartbeat remain fresh. This backup
uses the fixed published deadline, so it also covers an unresponsive event loop.
Old leases without a request deadline retain their phase deadline. The supervisor
reports `overdue:llm-request` on its next poll after the grace expires and applies
the existing bounded TERM/KILL cleanup to the worker and its descendants.
Expiry does not imply instantaneous process termination or remote cancellation.
The endpoint returns HTTP 200 for a live worker lease and HTTP 503 otherwise.
Kubernetes startup and liveness probes query this endpoint on fixed port 8080
without creating a process inside the container. Because `/healthz` fails only
after the lease expires, the liveness probe's failure window must exceed the
supervisor's check interval plus its TERM/KILL grace. The kubelet then restarts
the container only when the supervisor could not stop the worker itself. The images have no Docker
`HEALTHCHECK`. Standalone launchers can set `SENPAI_HEALTH_PORT` and configure
an external monitor with startup grace and retries. After persistent failure,
the monitor restarts the container or repeats host bootstrap. Restarting the
complete entrypoint recreates the one-use credential handoffs.

The health listener monitors one supervisor. Advisor/student communication
continues through GitHub. The core controller imports no Kubernetes API.
Cross-node coordination needs no Service, listening port, DNS record,
ServiceAccount, RBAC, cross-node token, or tailnet.

GitHub state is level-triggered:

- `status:wip` plus exactly one `student:<name>` label is an assignment;
- trusted human comments and reviews on one assigned open `status:wip` or
  `status:review` PR wake its exact student assignment conversation;
- authenticated peer comments and broadcasts resume the recipient's assignment
  conversation; broadcasts reach all open peer assignments on the same advisor base;
- `status:review` is a durable advisor wake;
- a configured student with no open assignment labeled `status:wip` or
  `status:review` emits `student_available_for_assignment`. This event describes
  assignment routing, not the student process or GPU state. A later successful
  GitHub poll retracts the event while it is still queued and unclaimed if the
  student now has an open assignment labeled `status:wip` or `status:review`;
- when the configured research base changes from an active assignment's
  recorded base SHA, `research_base_changed` gives the advisor
  `required_base_sha`, `current_base_sha`, and a compare URL without cancelling
  the student;
- `status:blocked`, `status:needs-rebase`, missing or duplicate student labels,
  stale WIP, and duplicate assignments are advisor-action events; and
- an open Issue labeled `human` plus `team`, the advisor branch, or one student
  label is a human message.

Both roles filter PRs before deriving events or student availability. A PR must
have a head in the target repository and an author with current effective write
or admin access, as reported by the collaborator permission API. Repository and
author names are compared without case sensitivity. Fork heads and missing or
malformed PR trust metadata are rejected. Rejected PRs contribute no assignment,
review, or feedback events; unrelated human Issues retain their existing rules.
Each poll checks each distinct same-repository author once and does not reuse
permissions across polls. A failed permission request or invalid permission
response raises `GitHubReadError` and invalidates the whole GitHub snapshot.
Availability reconciliation therefore leaves queued state unchanged, and
`CompositeMailbox` continues serving other sources.

Human Issue events use the exact latest human-authored body/comment ID as their
dedupe key and `human_message_id`. Each controller delivers an exact version
until one turn processes and acknowledges it, then never delivers that version
again. Failed, interrupted, and recovery turns retain the same delivery. New
trusted human text or a changed versioned title creates a new version and wake.
Trusted messages may share the authenticated actor's GitHub identity; an
authoritative Senpai protocol marker distinguishes agent output and prevents it
from creating a new wake. `respond_to_human_issue` reapplies the same
classification to the exact message before writing an idempotent response.
Launches with human-Issue handling disabled skip that GitHub query entirely.

The publishing actor is required to verify Senpai protocol messages. The runtime
uses `SENPAI_GITHUB_ACTOR` when configured; otherwise, it identifies the actor
through `GET /user`. If that request returns HTTP 403, it requests GraphQL
`viewer { login }` to identify the actor for an installation token. Failed actor
resolution still fails clearly. This trust identity is separate from the
optional notification recipient.

Issue notifications use `GET /user` to identify the owner of the runtime's
GitHub credential. A valid login with GitHub account type `User` receives the
mention. This includes service accounts registered as ordinary users; the API
does not identify whether a `User` account is operated by a person or a service.
There is no explicit handle configuration or collaborator lookup.

Bot accounts and tokens without a user identity, including GitHub App
installation tokens and GitHub Actions `GITHUB_TOKEN`, receive no automatic
mention. Failed lookups and invalid identity responses also skip the mention.
This optional lookup must not block issue creation or replies. The workflow
does not use the trusted publishing actor or an app name as a fallback recipient.

`create_human_issue` is available to advisor and student roots. It creates an
issue with `human` and the caller's audience label, adds a trusted creation
marker, and mentions the credential owner, when available, in the initial body.
The `issue_id` identifies one immutable title and body: exact retries reuse the
existing issue, including closed issues, and changed content conflicts. A
trusted creation marker in the issue body suppresses automatic mentions in
subsequent replies.

For human-created issues, the workflow posts new replies without mentions,
then adds mentions only to the trusted Senpai reply with the lowest persisted
comment ID. Concurrent writers therefore select the same first reply. Retrying
or editing that first reply repeats the owner lookup. Subsequent replies
receive no automatic mentions. If the process stops between creation
and the mention edit, retrying the response completes the edit.

Assigned-PR issue comments, submitted reviews, and inline comments each use
their immutable GitHub ID as a level-triggered event key. Senpai accepts GitHub
users associated as repository owners, members, or collaborators. A comment by
the authenticated actor containing a Senpai protocol marker is automation, not
human feedback. Explicit typed advisor feedback and peer comments have their
own authenticated delivery paths.
Every accepted event carries its first-seen assignment and revision identity,
so monitor and feedback events resume one student UUID.
Successful turns atomically acknowledge immutable feedback keys in a small JSON
ledger. Oldest unacknowledged events are delivered in bounded count/byte
batches; immediate post-turn polls drain later batches without dropping them.

While an OpenHands turn is running, `ActiveGitHubWatcher` polls the same GitHub
state. It enqueues newly visible GitHub events except student-assignment
availability, which the foreground poll reconciles before the next turn. For
students, it maps authenticated human Issues and assignment-bound PR feedback
into the active UUID. Authenticated humans are the interrupt tier: tools get up
to 60 seconds to finish before Senpai interrupts and resumes the run, even when
its inbox batch is full. Student assignments and trusted PR feedback share a
FIFO queue tier; feedback waits for the next completed agent step without
cancelling it.
Ordinary events remain FIFO. Turn formation and non-human attachments are
bounded to 16 events or 64 KiB; prioritized overflow remains pending to lead
the next turn.
Successfully injected student feedback is acknowledged in
`github-feedback.json` only when the enclosing student turn succeeds.

Generic child results use a local SQLite WAL event store because parent and
child run on the same advisor or student instance. That is not an inter-node
protocol.

Controller delivery uses `delivery-inbox.sqlite3`. Local staging uses
`advisor-events.sqlite3` for advisor watcher/child events and
`student-events.sqlite3` for student feedback/child events.
`training/monitors.sqlite3` stores student monitor policies, samples, and
signals. OpenHands conversation history is a separate file-backed per-UUID
event log.

### Conflicting notification identities

An event key identifies one immutable message. A changed payload under that key
is a producer error, not an edited notification. The inbox and local event store
retain both bodies in `event_conflicts`, with their conversation, key, first
observation time, and stable conflict identifier. Foreground polling checks
identity before reminder suppression; composite mailboxes retain conflicting
candidates instead of selecting one. Active delivery uses the same inbox check.

An unresolved conflict holds its conversation before another inference turn and
pauses an active turn at the next safe agent-step boundary. It does not interrupt
or cancel an executing tool. It does not count as a failed turn or restart the
controller. A failure in the pause operation remains a runtime error and uses
normal failure handling, including a hard interrupt that can cancel tools.
Valid messages for the held conversation still enter its durable queue. Unrelated conversations,
executor supervision, and monitor polling continue. This cannot undo a tool or
external action already in progress. The progress lease reports
`delivery_conflicts` separately from process liveness; Ready does not mean every
conversation can advance.

An inference attempt that started before the hold still counts toward the
inbox's no-progress and total-attempt budgets. Waiting on a hold starts no new
attempts. Repeated holds after explicit resolution, without intervening tool
progress, can exhaust those budgets and enter the existing recovery process.

Local staging acknowledgement means the inbox accepted custody. It does not
mean the model processed the message. A conflicting candidate gets neither
receipt. Successful turn processing remains a separate durable transition.

Every new metric notification uses a revision-qualified key, including revision
one after an upgrade. Existing signal rows keep their original keys and rendered
text; their slots remain deduplicated. Revision numbering starts with the policy
retained at upgrade, not a reconstructed history of deleted policies. Existing
staleness warnings for inactive monitors are superseded with an explicit upgrade
reason: the previous implementation marked monitors inactive only on completion.
Other contradictory records are retained and held on first inspection, not
rewritten or automatically reissued. An operator must inspect both bodies,
repair or withdraw the producer's invalid candidate, and explicitly reject it:

```bash
python -m senpai_agent.event_conflicts /path/to/delivery-inbox.sqlite3 list
python -m senpai_agent.event_conflicts /path/to/delivery-inbox.sqlite3 reject CONFLICT_ID \
  --reason 'Describe the evidence and the producer repair or withdrawal'
```

A rejected monitor candidate must also be withdrawn from its source before the
inbox hold is released. Withdrawal retains the signal and records the reason;
it does not mark the signal handled or change the training state:

```bash
python -m senpai_agent.event_conflicts /path/to/training/monitors.sqlite3 \
  withdraw-monitor ORIGINAL_EVENT_KEY --reason 'Explain why this notification is obsolete'
```

The commands require existing, upgraded databases. A rejection retains both bodies and
the decision; it never edits a message or acknowledges delivery. Repeating the
same decision is idempotent. A different candidate produces a new conflict. If
the rejected candidate is presented again, it stays rejected without reopening
the hold or incrementing the unresolved-conflict count. This does not repair
its producer; source repair or withdrawal must happen first. If
local staging discovered the conflict first, inspect and resolve its record in
`advisor-events.sqlite3` or `student-events.sqlite3` as well as the inbox record.
Use the conflict ID listed in each store; routing can make the IDs differ.
Resolve staging first and the inbox last. A corrected observation that genuinely
needs delivery must receive a new identity through its producer.

A completed tool observation resets the three-attempt no-progress budget. A
separate 36-inference-start backstop applies to each turn branch across worker
restarts without limiting one productive run. Either exhausted budget enters
bounded fresh-branch recovery and then quarantine. Authenticated human steering
or a verified `supervisor_recovered` event can reopen quarantine; trusted PR
feedback remains pending.

The inference-start counters are persisted before the SDK run. A typed request
deadline uses the controller's transient-provider cooldown but does not refund
those counters. Retry-After guidance observed during that request survives
cancellation as an absolute expiry. Cooldown uses the remaining provider delay.
Completed requests do not carry their retry guidance into later requests.
Ordinary transient provider errors retain their existing refund behavior.
The advisor separately counts exhausted HTTP 500 and 503 cycles for a single
stored response on a turn. A different response or human steering starts a
new count. A rate limit leaves the count unchanged. After the configured
stall limit and cooldown, the next attempt starts a fresh branch with the
original system instructions, the latest valid saved advisor notes and the
pending messages. The original history stays on disk. The same limit applies
to the first request on that recovery branch. Exhausting the recovery budget
quarantines the turn. This does not change routine compaction.
A supervisor termination also leaves the counters intact. Retries and restarts
therefore retain the existing no-progress and recovery limits. Resume first
reconciles a persisted final response and rejects unmatched tool actions; it
does not automatically replay those actions.
Local termination cannot establish whether a provider completed or billed an
unobserved response. These guarantees require retaining the saved controller
state across restarts. Kubernetes container restarts preserve `emptyDir` state;
Pod replacements do not.

## State and conversations

Advisor state:

```text
/var/lib/senpai/<research-tag>/advisor/openhands_state/
├── advisor-conversation-id
├── controller-lease.json
├── advisor-events.sqlite3
├── started-conversations.json
├── github/
└── conversations managed by OpenHands
```

The advisor UUID is created once and reused. Its conversation may cover several
ideas and monitoring threads concurrently.

Student state:

```text
/var/lib/senpai/openhands_state/
├── controller-lease.json
├── github-feedback.json
├── student-conversations.json
├── student-events.sqlite3
├── started-conversations.json
├── training/
│   ├── <training-id>.json
│   ├── <training-id>.log
│   ├── monitors.sqlite3
│   └── monitors/<training-id>.json
├── github/
└── conversations managed by OpenHands
```

`student-conversations.json` maps one `(assignment_id, revision_id)` to one UUID. `started-conversations.json` records the UUIDs that successfully received their initial controller context. A `training_monitor` event carries its original conversation UUID and therefore resumes, rather than replaces, the student conversation.

Routing a `student_assignment` records its revision as the student's current one in `student-conversations-assigned.json`. It also moves every active training monitor that another conversation owns, whether from an earlier revision or from an assignment PR the advisor closed or replaced, to the current revision's conversation, and adds a `training_handover` event naming the run. Only the current revision may launch, and only a run's owner may cancel it or receive its monitor signals, so the run follows the revision that can act on it. A conversation for a superseded assignment revision receives an `assignment_superseded` notice telling it to finish: while its turn is running when the newer assignment appears, and at the start of any later turn, such as one resumed by stale feedback or monitor signals. The notice is discarded when that turn ends.

`github-feedback.json` records every immutable PR feedback key's first-seen
assignment revision, then marks it acknowledged only after its student turn
succeeds. This prevents pending or completed feedback from replaying or
rebinding to a later assignment revision after a restart.
Feedback first seen for an earlier revision that has no conversation in
`student-conversations.json` is recorded as acknowledged (superseded): no
conversation exists to receive it, and opening one would replay a stale
revision before the current one could start.

OpenHands stores base state and individual events beneath that UUID. A killed
worker resumes from the last persisted event. An in-flight response or tool
call without a durable event is retried from the preceding event.

The controller marks a conversation's initial controller context delivered only after the OpenHands turn succeeds. A crash or nonzero first turn therefore retries that context instead of incorrectly continuing from information that was never delivered.

Role state uses pod-local storage and survives controller or container restarts
within the same pod. Replacing or rescheduling a pod starts fresh local state;
the PR, branch, typed result, W&B runs, and Weave trace remain the durable
handoff. A replaced student therefore starts the PR's current assignment
revision directly and records earlier revisions' feedback as superseded.

No default path may be relative to the current workspace. Senpai removes only
its generated PR Markdown artifacts after 24 hours. It does not delete
OpenHands conversations or impose a retention count.

## Prompt and progressive disclosure

The model receives:

1. OpenHands' native base system prompt and tool schemas.
2. One stable system suffix assembled from:
   - `system_instructions/SENPAI-HARNESS.md`; and
   - the rendered advisor or student role charter; and
   - the selected target-repository `program.md` as a research-policy snapshot
     with its path, exact source commit, and content digest; and
   - the rendered `system_instructions/SENPAI-LAUNCH-CONTEXT.md`, containing
     authoritative runtime identity, limits, and isolation rules after
     `program.md`. A blank
     `program_path` searches root
     `program.md` and one-level `*/program.md` paths and requires exactly one
     total match.
3. Explicit project and Senpai skills through OpenHands skill context. Agent Skills bodies are loaded only when invoked. Repository `AGENTS.md`, `AGENT.md`, and `CLAUDE.md` instruction files are not loaded as project context.
4. User turns containing optional human operator instructions, current state, and current UTC time.

Before creating pods, the launcher captures one Git-advertised advisor-branch
head in an isolated clone. It recomputes the commit, tree, and program blob IDs
and stores the policy in a separate immutable, content-addressed Secret. Pods
mount only its program-context key as a read-only file. The ConfigMap supplies
the selected path, commit, and content SHA-256; the supervisor verifies all
three against the mounted snapshot before constructing a worker.

The selected path supports printable UTF-8, including spaces and Unicode,
without backslashes or traversal. The committed program must be a regular file
of at most 256 KiB of UTF-8 data; the encoded Secret value may not exceed 1 MiB.
The prompt content omits the SPDX header and outer whitespace.

The supervisor renders the role's `{{VARIABLE}}` placeholders from an explicit
non-secret allowlist. A missing referenced value fails startup; unrelated
environment variables and credentials are never considered. It persists the
rendered role and complete system snapshot. The snapshot digest covers the
components and the exact rendered suffix, so changed wrapper templates also
invalidate persisted context.

By default, the launcher renders `timeout_minutes` and `max_epochs` as agent
policy. Each training run supplies a positive `timeout_seconds`. The local
supervisor enforces that value. The remote executor also enforces a ceiling
of `SENPAI_MAX_TRAINING_TIMEOUT_SECONDS` derived from `timeout_minutes`.

For local training only, `autonomous_training: true` replaces those limits
with a policy that lets the advisor and students set the duration and epochs.
The launcher sets `SENPAI_AUTONOMOUS_TRAINING=1` in the student pod. The
student can omit `timeout_seconds`. The supervisor ignores legacy timeout
values. Explicit cancellation, stall notifications, shutdown and operator
cutoffs still apply. Remote training requires the default policy.

At process startup, the runner verifies the complete system snapshot against
the digest held by its supervisor or parent. It also checks the configured
program path and commit, harness, rendered role, and launch context against
that snapshot. The resulting `SenpaiSystemInstructions` value stays fixed for
the session. Delegated children inherit that exact value through a file and
an independently supplied digest. Restarts verify persisted context against
trusted launch inputs, without reading the target workspace's current policy.
Runtime identity and `program.md` are not duplicated in
ordinary user messages. Optional operator instructions remain user context;
use GitHub Issues for live human direction. OpenHands includes the system
suffix on every inference, and current time is rendered for every controller
wake. Operators must start fresh role state to apply a changed identity,
program, or role charter. Snapshot integrity does not prohibit publishing
operator-authored `program.md` changes through advisor synchronization.

Every desired role Deployment and live controller Pod under a tag binds the
same program Secret. Terminal Pods do not retain a binding; terminating Pods
retain it until they reach a terminal phase. An advisor-only apply preserves
the original commit and encoded snapshot when normalized policy path and
content match. Launches that include students require an unused tag and cannot
extend an existing launch. Changed policy or legacy roles without a binding
also require a new tag. Advisor-only applies for one cluster, namespace, and
tag must be serialized: the program-binding check and subsequent apply are
not an atomic reservation. A reused program Secret must be immutable, belong
to the tag, and match its content-addressed name. These checks trust
operator-controlled Kubernetes resources; they do not defend against a
Kubernetes administrator replacing the launch inputs.

File-based subagents are discovered from `.agents/agents`. Live advisor and
student skills come only from `plugins/senpai/skills`; `.agents/skills` is for
human operators and Senpai developers and is not installed into pods. Target
repositories may still supply their own project skills. Skill bodies are not
concatenated into agent definitions. The OpenHands fork's `main` branch applies
each agent definition's `reasoning_effort` override after resolving its
inherited LLM or stored model profile.

The images install the runner as a non-editable package and make its Python
environment, built-in agent definitions, and plugin assets root-owned and
read-only. `SENPAI_AGENT_DIR` selects the installed built-in definitions;
`SENPAI_PLUGIN` selects the installed plugin. The supervisor, controller,
delegated children, and plugin hooks use trusted Python with `-P`, so a target
working directory cannot shadow the installed runner. These controls protect
runtime imports and assets; they do not sandbox target code or freeze the
operator's system-instruction files.

`SENPAI_TARGET_PYTHON_ENV` selects a writable target venv for terminals and
training. Its site-packages include the trusted environment through a `.pth`
path entry. Target packages can override those shared packages without writing
to the trusted environment. The image includes pip so additive target installs
can resolve packages on the shared path. uv resolves a separate target package
set and does not inspect that path. The image compiles runtime bytecode before
making the environment read-only. The images copy uv from its versioned,
digest-pinned official image. Bootstrap computes both paths with trusted Python
and uses `uv venv` with that interpreter, without project/config discovery,
Python downloads, or pip bootstrapping. It preserves existing target files and
never executes target Python. Terminal and training environments select the
target through PATH and uv settings. Training and terminal setup remove inherited
`PYTHONSAFEPATH` so project imports work normally. File-defined child terminals
use the same routing.
Each native terminal session receives target settings after shell startup,
including new and recovered tmux panes. Later commands can change that
session's environment. This adapter uses the pinned SDK's environment-export
callback and preserves native parallel terminal execution.

`SENPAI_TARGET_BASE_PYTHON` marks a student image built on a target base image
with `Dockerfile.student-on-base`. There the trusted runtime keeps its own
interpreter, and bootstrap creates the target venv from the base image's
interpreter instead. A `.pth` entry adds that interpreter's site directories,
including those of a base that is itself a virtual environment, and runs their
`.pth` files, so editable installs in the base resolve. Target code then sees
the base image's packages, not the trusted environment's: runtime packages such
as wandb and weave are not shared, and bootstrap writes no `senpai-runtime.pth`
and no shared console scripts. pip comes from the base image, so
`python -m pip` installs into the target venv and resolves packages on the base
path, and bootstrap writes a `pip` launcher into the target venv that runs the
target interpreter with `-m pip`, so a bare `pip` does the same. An existing
`pip` there is kept. Bootstrap runs the base interpreter isolated (`-I`) so
target files cannot load during startup, and it never runs Senpai's interpreter
for target setup.
Bootstrap also creates missing target launchers for the trusted environment's
console scripts. Each launcher executes the original read-only script with
target Python, so shared commands and their Python workers see target packages.
Bootstrap preserves existing target scripts and never executes target Python.

The bundled plugin remains explicitly loaded for root and child conversations.
Its skill helpers run in the target environment with `uv run --no-sync`; they
must not rewrite the read-only installed skill files. Target lock updates and
dependency syncs are explicit experiment changes, not a side effect of reading
experiment results.

OpenHands ambient plugin discovery is disabled before root or child
conversations are created. Only the explicitly supplied trusted plugin loads
through the plugin loader. Explicit target skills, unreserved target/user
agents, and their declared MCP configurations remain supported. This removes
automatic plugin hooks, MCP servers, and skills from writable user/project
plugin directories. The adapter depends on the pinned SDK's discovery call;
SDK upgrades must retain the executable plugin-isolation test.

## Prompt caching

The SDK and tools use the same immutable revision of
[`morganmcg1/software-agent-sdk`](https://github.com/morganmcg1/software-agent-sdk)
and are based on OpenHands SDK 1.73.1. The dependency declarations, `uv.lock`,
and runtime CI pin that revision so tests and image builds use the same fork
code.

Senpai configures the prompt cache by provider.

- Anthropic uses `prompt_cache_ttl="1h"`.
- GPT-5.6, GPT-6 Astra and GPT-6.3 Astra use one explicit cache breakpoint
  on the stable system block, `prompt_cache_options.mode="explicit"`, and
  a 30-minute TTL.
- Older compatible OpenAI models use `prompt_cache_retention="24h"`.
- Other providers receive no provider-specific cache option.

The fork emits an Anthropic cache-control `ttl` only when explicit Anthropic
caching is active. Its tests prove the five-minute wire form remains unchanged,
the one-hour TTL is forwarded, and OpenAI retention continues to work without
receiving an Anthropic TTL parameter. Laminar is an optional SDK extra and is
not part of Senpai's locked runtime; Weave is the agent observability
integration.

Direct `openai/*` models use a stored Responses API chain. The active branch's
latest `resp_*` ID is recovered from the durable OpenHands event log after
every process restart, passed as `previous_response_id`, and paired only with
inputs created after that response. System instructions and tools remain
explicit on every request.

During a stored Responses or Anthropic compaction request, OpenHands queues
incoming messages until it saves the response. This order ensures that the
next request includes every queued message, even when a message arrives on
the final iteration.

Senpai sets `reasoning_context="all_turns"` and `reasoning_summary="auto"` so
supported models can reuse server-side private reasoning and return the most
detailed available summary. The standalone runner and launcher default to
Claude Opus 5.5 at `xhigh` for advisors and `high` for students. GPT-5.6 and
GPT-6 Astra use `reasoning.mode: pro` at `max` effort. GPT-6.3 Astra sends
`reasoning.effort: max` without a mode override. Both Astra profiles reject
`none`.

Senpai sets a 128,000-token output budget for both Astra models, GPT-5.6,
GPT-5.6 Sol, Opus 4.8, Opus 5, Opus 5.5, Sonnet 5, Fable 5 and Fable 5.1.
OpenHands otherwise caps the inferred budget at 16,384 tokens.

OpenAI compacts at the conversation's token trigger, which defaults to
600,000 rendered tokens. The OpenHands condenser is disabled for that provider
chain, but its complete local event log remains durable and is used to recover
the latest response ID after restart.

Each OpenAI compaction item produces a `ResponsesCompactionEvent` with the
provider item ID and response ID. The event carries no encrypted content
and stays out of the model's input. The stored response chain carries the
compacted context forward. The advisor can search its latest saved
`$SENPAI_OPENHANDS_STATE_DIR/research-state.json` on demand. A compaction
does not enqueue a message or reload this file for any provider.

Claude Opus 5.5, Fable 5.1, Fable 5, Opus 5, and Sonnet 5 profiles pass `max`
through as provider-native `output_config.effort: max` with adaptive thinking. Senpai
never adds the OpenAI-only `reasoning.mode: pro` request body to Anthropic
calls.

Direct Anthropic models use native server-side compaction with the same
input-token trigger. OpenHands persists the returned
typed compaction block in the normal event log and replays it first in each
later request, including after a process restart. Anthropic performs the token
count after provider rendering; Senpai does not load a local tokenizer. This
trigger is not a context-size cap. LiteLLM's normalized `prompt_tokens` can
exceed it because that field sums the compaction and post-compaction sampling
iterations; diagnose compaction from the raw iteration usage and returned
compaction block. Senpai supplies `COMPACTION_SUMMARY_PROMPT` to preserve identifiers,
results, decisions, and pending work. The local condenser is
disabled for these conversations.
Other providers retain the high-quality OpenHands condenser. Senpai sizes it
from the launch configuration: it compacts when the counted input exceeds
`compaction_trigger_tokens` (capped at the model's input limit) or when the
conversation view holds more than `compaction_trigger_events` events, 400 by
default. The view holds only LLM-convertible events, so hook executions do not
count. Each condensation keeps the first four events and the most recent
events that fit in half of whichever limit fired, the event window or the
token cap. The same settings apply to agents built from markdown definitions,
replacing the SDK's 240-event default.

Each conversation has one token trigger and one event trigger. The advisor's
and each student's own conversation use `advisor_compaction_trigger_tokens`
and `advisor_compaction_trigger_events`, or the `student_` equivalents, when
set, and the shared `compaction_trigger_tokens` and `compaction_trigger_events`
otherwise. The launcher writes the role's values to
`SENPAI_COMPACTION_TRIGGER_TOKENS` and `SENPAI_COMPACTION_TRIGGER_EVENTS`, and
the shared values to `SENPAI_CHILD_COMPACTION_TRIGGER_TOKENS` and
`SENPAI_CHILD_COMPACTION_TRIGGER_EVENTS`. Conversations on the shared smart,
fast, and frontier profiles use the child values: delegated children at every
depth, the supervisor, and the merge code reviewer. Those profiles run the
same models in every role, so a large trigger sized for the advisor's model
never reaches a smaller helper model. A runner without the child variables
gives its children its own trigger.

The complete durable transcript remains available as plain event JSON under
`$SENPAI_OPENHANDS_STATE_DIR/$SENPAI_CONVERSATION_ID/events/`. The harness
directs the model to use `rg` and bounded reads because the directory can be
large. No dedicated history-search tool duplicates shell capabilities. A
dispatched child receives `$SENPAI_PARENT_CONVERSATION_HISTORY_DIR`, allowing a
main advisor or student to delegate broad history recovery without copying the
full parent context.

## Typed tools

### `get_prs`

One function accepts explicit numbers, an inclusive creation-date range, and/or
a GitHub search expression. Every selected PR contains its full body, all issue
comments, all submitted reviews, and all inline review comments across
pagination.

`max_inline_prs` defaults to five. At or below the limit, Markdown is returned
in context. Above it, the same Markdown is written to one deterministically
named mode-0600 artifact outside the target checkout, and the model receives a
compact manifest and path. Raising the inline limit above five warns about
context pollution. There is no duplicate JSON artifact and no hidden
summarizing subagent.

### GitHub workflow tools

GitHub mutations are separate, operation-specific tools without a union wrapper.
There is no operation discriminator or model-supplied repository. The runtime
binds repository, role, credentials, workspace, and configured branches outside
the model-facing schema. It adds a `**Advisor**`, `**Student: <student_name>**`,
or `**Supervisor**` header followed by a blank line, `---`, and another blank line
to authored PR bodies, comments, and Issue messages. Hidden protocol markers stay
on the first line. The runtime supplies identity and the separator; models supply
the Markdown content below them. Messages omit attribution footers and
automatic `Working PR` links.

Operations on an existing assignment share these fields. The PR number identifies
the experiment PR. The assignment ID and revision ID identify the advisor's
current instructions. The expected PR head is the Git commit identifier (SHA) currently
on GitHub, so the tool can reject a change made after the student read the PR:

```json
{
  "pr_number": 123,
  "assignment_id": "assignment-id",
  "revision_id": "current-revision-id",
  "expected_pr_head_sha": "CURRENT_PR_HEAD_SHA"
}
```

| Tool | Role | Input beyond the shared `assignment` object |
|---|---|---|
| `create_assignment` | advisor | `assignment_id`, `revision_id`, `student`, `expected_base_sha`, `head_branch`, `title`, `body`; the base is the configured advisor branch |
| `sync_advisor_branch` | advisor | none; fetches the configured advisor branch into the checkout and returns its remote head SHA |
| `publish_advisor_branch` | advisor | `remote_branch_sha_before_push`, `local_commit_sha` |
| `repair_assignment_routing` | advisor | `working_state` (`wip` or `review`) and a `blockers` list containing only `blocked`, `hold`, or `needs-rebase` |
| `send_assignment_feedback` | advisor | `feedback_id`, `comment` |
| `push_experiment_commit` | student | `local_commit_sha`, which must identify the current local commit (HEAD), with no uncommitted changes to tracked files |
| `post_assignment_comment` | student | `comment_id`, `comment` |
| `fetch_branch` | student, advisor | `branch`; fetches that branch of the target repository into `refs/remotes/origin/<branch>` of the checkout, read-only, and returns its head SHA |
| `post_peer_comment` | student | `target_pr_number`, `comment_id`, `comment`; `assignment` identifies the sender's own current PR |
| `broadcast_message` | student | `broadcast_id`, `message` (at most 1,500 characters); `assignment` identifies the sender's own current PR |
| `request_assignment_revision` | advisor | `new_revision_id`, `required_base_sha`, `comment` |
| `accept_result_on_current_base` | advisor | `expected_current_base_sha`, `reason` |
| `merge_experiment` | advisor | `expected_current_base_sha`, `merge_method` |
| `close_experiment` | advisor | `reason` |
| `create_human_issue` | advisor or student | `issue_id`, `title`, `body` |
| `respond_to_human_issue` | advisor or student | `issue_number`, `human_message_id`, `response` |
| `request_supervisor` | advisor or student | `request_id`, `target`, `task`, `context_prs`; `assignment` is required for student requests or targets |
| `submit_experiment_result` | student | `branch`, `remote_branch_sha_before_push`, `result` |

`push_experiment_commit` pushes the student's exact current local commit (HEAD) to the
existing GitHub branch for the experiment PR. It checks the assigned student,
branch, base commit, current instructions and expected GitHub head before pushing.
It checks the resulting head and unchanged assignment record afterward. It
refuses to overwrite other commits or push after a final experiment result for the
current assignment revision. Retrying the same push is safe. Pushing does not
remove a hold or authorize training; comments, labels, draft state and result
records stay unchanged.

Interim student communication happens through `post_assignment_comment`. The
runtime binds the configured student identity and validates the exact open WIP
or review assignment, revision, and PR head before posting an immutable typed
comment. Exact replay is a no-op; changed text uses a new `comment_id`. The
operation does not push or change the PR head, draft state, or labels, and its
trusted marker wakes the advisor without entering the student's own feedback
inbox. A comment that races with a revision request retains its original
revision identity and is still delivered.

Students may borrow peer code on the configured advisor branch, including
outside the launch's student list. Record the source PR and commit; write only
to the assigned branch within its file and scientific scope.

`post_peer_comment` authenticates both assignments on the same advisor base,
posts on the recipient's PR, and binds both revisions. The hidden peer marker
records the sender's PR. Exact replay is a no-op; changed text requires a new ID.

`broadcast_message` records `broadcast:<broadcast_id>` on the sender's open WIP
or review PR, then links copies to that discussion on every other current open
assignment. Recipients are independent of the launch's student list, draft state,
and workflow status. The 1,500-character limit excludes runtime headers and links.
Retries preserve the ID's text, discover current peers, and skip existing copies.

Both use `student_pr_feedback`, with `feedback_type=student_peer_comment` or
`student_broadcast`, and the existing durable feedback queue at safe conversation
boundaries. Messages do not change PR state, assignments, holds, or budgets and
grant no training or rebase authority. Broadcasts require no acknowledgement.

Terminal student publication happens only inside `submit_experiment_result`, which
derives the PR and proposed local head from the structured result, then validates
repository, assignment, revision, student, and current remote head before it can
push. Marker comments are trusted only when authored by the authenticated token
actor.

Before posting, `post_assignment_comment` and `submit_experiment_result` check
the identifiers the student quotes. The nearest context word within a few
words of a token, in the same clause or its table column header, gives it a
class, and each class has its own source. A W&B run id (in a run page URL, a
run column, or after `run`, `W&B` or `wandb`) must be in the student's
training records or in the run's W&B project. A commit (after `commit`,
`SHA`, `HEAD` or a similar word) must resolve in the assignment worktree or,
when the worktree has not fetched it, in the repository on GitHub, so a
peer's PR head counts. A file digest (after `SHA-256`, `sha256sum`, `digest`
or `checksum`, or any 64-hex token) must have been printed by a tool
in the conversation, exactly or as a prefix of a printed digest; the `SHA` of
`SHA-256` is not a commit word. A git object id (after `blob`, `hash-object`
or `ls-tree`) must be in that tool output or an object of the worktree. A
training id (after `training`) must be a prefix of a run record's id; a
prefix shared by several records passes, and `training run <run-shaped id>`
is checked as a W&B run. A
run-shaped token within reach of `job`, `check`, `official`, `scored`,
`submission` or `judge` belongs to a judge or job system and is not looked
up. A hexadecimal token of seven or more characters with no label must have
been printed by a tool, start a run record or recorded run id, or resolve as
a commit. The tool output of a conversation is every observation and every
delivered message, minus the tokens of the action an observation answers, so
an echoed command or edited file does not vouch for what the agent typed; a
tool error quoting the agent's call does not count; a new conversation starts
with an empty index; and the system prompt, including `program.md`, is not
tool output. A state word in the same clause
as a run id must match the run's state class (running, finished, or stopped);
a counted outcome such as `0 failed` or `failed=0` is not a state. The record
vouches for the state only of the last W&B run of a terminal process;
otherwise W&B does. A run supervised in the student pod whose launch
declared `expected_exit_codes` (which must include 0) is recorded as finished
when it exits with one of them, keeping its error tail; the record then does
not vouch for the W&B run's state, W&B does. A remote launch refuses the
field. Bare numbers are never
SHAs. Every refusal names the class of the identifier and how to fix it. A
failed W&B or GitHub lookup refuses the call as unchecked, so nothing
unverified is published.
`push_experiment_commit` and `submit_experiment_result` resolve abbreviated
SHAs to the full commit before their other checks, and push and report the
full SHA. `post_peer_comment` and `broadcast_message` are not checked.

Assignment creation checks the remote base SHA, creates an isolated empty
assignment commit with `git commit-tree`, publishes with force-with-lease,
refuses a second active assignment for the student, creates or reconciles one
draft PR, embeds a typed assignment marker, and verifies routing state.

Advisor feedback carries exact assignment, revision, and PR-head preconditions.
It creates one immutable feedback ID without changing the assignment marker,
draft state, or routing labels, so a nudge reaches the current conversation
without creating a new revision UUID. Exact replay converges; changed guidance
uses a new ID and therefore a new durable GitHub comment event.

Routing repair declares the desired working state and blocker set; the tool
computes and verifies the corresponding labels. It cannot restore `review`
without the exact authenticated terminal result for that assignment revision
and head. Revision requests bind the new revision to an exact required
research-base SHA rather than leaving that base implicit.

Student submission verifies the assignment branch and exact local result commit,
publishes that commit with a remote-head lease, upserts the typed result, marks
the PR ready, reconciles `status:review`, and verifies all postconditions.
Uncommitted worktree changes are not published. Training separately requires
every tracked file to be committed. The label itself is the cross-node notification. A schema-valid result is immutable for its assignment
revision and head: canonical-identical duplicates are one idempotent result,
while different evidence must use a new commit or revision. Result records are
append-only across revision/head identities, and gates select only the record
for the live assignment; stale workers therefore cannot rewrite newer evidence.
Distinct valid results at the same identity fail closed.

Research-base movement is a general property of concurrent research, not a
target-specific benchmark rule. A changed base does not cancel an in-flight
assignment. When deciding a terminal result whose required base differs from
the live base, the advisor must either request a new revision on that live SHA
or call `accept_result_on_current_base`. Acceptance records a durable reason
bound to the exact assignment, revision, result head, canonical structured
result, and live base SHA. It becomes stale when any of those identities or the
result payload changes.

Immediately before a first merge mutation, `merge_experiment` reads the live
Git ref for the assignment's base branch and compares it with
`expected_current_base_sha`. The merge proceeds only when the result's required
base equals that live SHA or an exact matching acceptance exists. Replay of an
already verified merge returns before this ref lookup.

The advisor's `merge_experiment` tool queues one background worker through the
existing subagent dispatcher and immediately returns its delegated task state.
The worker starts one fresh code review with the configured smart model and
smart reasoning effort, using an isolated Git snapshot of the exact PR head
and current research base. It receives no advisor conversation history or
parent-history directory. Its prompt includes the PR diff, which starts with a
summary of every changed file, and the PR body with its newest issue comments,
submitted reviews, and inline review comments. The embedded context holds as
many characters as the reviewer's child compaction trigger has tokens, about a
third of the usable window. Discussion gets a quarter of it and the diff the rest; the body
and each entry keep at most a quarter of the discussion share, older entries are
omitted, and the reviewer inspects the rest of the snapshot with Git. Its system
context includes the full target program as research-agent guidance, with a
separate reviewer role.

The review blocks only incorrect or unsafe code, violations of the target
program's rules or file boundaries, generated artifacts or files unrelated to
the task, and dead code, configs, or substantial unnecessary complexity left by
the experiment. Documentation length or wording, naming, CLI flags, formatting,
and minor simplifications are non-blocking notes on an approval. Scientific
validity and experiment selection remain the advisor's responsibility.
Required docs, useful tests, reproducibility artifacts, and justified
complexity remain valid exceptions.

The first review attempt has two thirds of the worker's review time. If it ends
without a verdict, the worker starts one fresh retry with a quarter of the
context and a note that the earlier attempt ran out of time, and gives it the
remaining time. If the retry also ends without a verdict, the merge is blocked
with the elapsed time in its reason.

Only a valid Pydantic verdict submitted through the agent's structured `finish`
tool can approve a merge. The worker checks the assignment, PR context, labels,
mergeability, result evidence, and live base again after review. A rejection or
incomplete review blocks merging. For each completed review of a current, open
PR, the worker posts a comment labeled "Senpai Supervisor — merge review", with
the verdict, summary, reviewed head and base, blocking findings, and non-blocking
notes. It posts only when
the exact assignment and head still match, using a merge-review marker that
does not wake the student. The worker publishes approval after the final checks
and before merging. Publication must succeed. If the PR merged during review,
the worker reports the completed merge without posting another comment.
Review text that exceeds 60,000 characters is shortened with an explicit
truncation notice. Infrastructure failures return only to the advisor through
the delegated completion event. Comment failures are included in that outcome. The advisor can continue
other work and use `agent_status` or `cancel_agents` with the returned task ID.

`request_supervisor` binds a repair Issue to its repository, advisor branch,
recipient and current student assignment, including the exact PR head at
request time. The target controller pauses turns and checkout reconciliation
while one fresh `smart` child runs through the existing delegation registry.
Active children or training, stale assignments and holds block repair. Before
the repair and again before resuming, the PR head may only have moved forward:
GitHub's compare API must show that it contains the requested head, because an
advisor checkout may lack the student's commits. Routing, revision and status
are checked at that live head, and a student checkout must contain the live
head. Any other head change fails the repair. A verified Pydantic
result resumes the original conversation once; failure leaves quarantine
intact. Saved outcomes survive publication retries. Cross-pod result Issues
close after the requester stores the reply locally; inbox processing and
acknowledgement need no GitHub access. Polling covers pending work. Repairs add
no pods, remote execution service or automatic repair loop.

Students may request repairs on their own pod or the advisor's pod, including
code execution on the advisor checkout. The prompt identifies the requester
and treats cross-role requests as reports to verify within the target program.
This uses the existing peer trust model and pod user's file access. The Issue
marker identifies retries; it is not a signature or an integrity check.

All assignment mutations issued by one workflow instance, plus that worker's
advisor-branch publication and the student's complete preflight/push/result
transaction, share one runtime lock. The advisor and its merge workers also
share a file lock. Merge releases that lock during code review and reacquires
it for the final checks and mutation. This closes races among sibling tool
calls and competing merge workers. Separate advisor and student pods still rely on exact
GitHub identities, branch leases, immutable result evidence, and post-mutation
verification; a stale result that loses a revision race restores the current
revision to WIP before failing. GitHub's merge endpoint can precondition the PR
head but not the base SHA, so deployments with external writers need strict
up-to-date branch protection or a merge queue for an atomic cross-process base
guarantee.

Definitive HTTP failures fail clearly. An ambiguous transport failure after a
mutation is resolved by reading and verifying desired state before any retry.

This tool split is a breaking schema change. The removed multi-operation action
has no alias, adapter, or event-log migration. A deployment upgraded across this
boundary must start with fresh OpenHands conversation state; historical GitHub
and W&B records remain durable outside that state.

### Subagent lifecycle

```text
spawn_agents(
  batch_key: str,
  tasks: [{
    key: str | null = null,
    task: str,
    agent: general-purpose | explore | search_general_web |
           search_research_publications | bash-runner = general-purpose,
    model: fast | smart | frontier,
    include_context: bool = false,
  }],
) -> {tasks: [{task_id, key, status, agent, model, result?, error?}]}

await_agents(
  task_ids: [str],
  join: all | first | quorum | change = all,
  quorum: int | null = null,
  timeout_seconds: float,
) -> {join, satisfied, timed_out, changed_task_ids, waited_seconds, guidance,
      tasks: [{task_id, key, status, agent, model, result?, error?}]}

agent_status(
  task_ids: [str] | null = null,
) -> {tasks: [{task_id, key, status, agent, model, result?, error?}]}

cancel_agents(
  task_ids: [str],
) -> {tasks: [{task_id, key, status, agent, model, result?, error?}]}
```

Task status is `queued`, `running`, `finished`, `failed`, or `cancelled`.

Spawning and collection are deliberately separate. `spawn_agents` starts one
batch of Markdown-defined agents in separate process groups and fresh
OpenHands conversations, then returns stable task IDs without waiting for a
model result. `batch_key` is required and stable within the caller
conversation. A task `key` is optional; when omitted, its stable list index is
used. Replaying the same batch and specification returns the same task records;
it never launches duplicate children. Reusing a batch key with a different
task specification fails clearly.

Every task must select `fast`, `smart`, or `frontier` explicitly. There is no
implicit model tier.

`await_agents` is the only blocking delegation operation. `all` waits for every
selected task to reach a terminal state, `first` waits for any one, `quorum`
waits for the requested number, and `change` returns when any selected task
changes state or immediately when one has an uncollected terminal result. Its
timeout is required and capped at 300 seconds; expiry returns
`satisfied=false`, current records, elapsed time, and next-step guidance without
cancelling unfinished work. The guidance of a timed-out wait reports the
wall-clock time, the wait's place in the run of consecutive timeouts on the
same tasks, the total time waited, and each task's state, age, last record
change and last log growth, so no two timeout observations are alike; the SDK
reads a repeated identical action and observation as a stuck agent and ends
the turn. Any terminal results included in that response are
marked collected so a later event does not repeat them. `agent_status` is a
non-blocking snapshot. With no
task IDs, it returns up to eight direct tasks that are active or have an
uncollected terminal result; explicit task IDs can retrieve older history.
`cancel_agents` terminates selected pending or running process groups and
durably records their cancelled outcome. Completed results remain collectable
through status or a later await. All three operations accept only task IDs
owned by the calling conversation.

Root advisor and student conversations may continue unrelated work or finish a
turn while tasks remain active. A terminal child result or error is persisted
and resumes the exact root conversation. A nested child must await or cancel
all of its descendants before returning; it cannot detach background work.

Children are told they can use approximately 1,500 tokens for conclusions and
evidence pointers. If a report exceeds 15,000 tokens, Senpai stores the complete
report under the role state, asks the same child conversation for one concise
summary, and persists only that summary and the local artifact path. A failed
summary returns an error with the artifact path; it never sends the oversized
report to the parent conversation.

One root spawn batch and all descendants form a delegation tree. The tree may
admit at most eight tasks over its lifetime, a single spawn batch is limited to
eight, and the role registry allows at most eight active tasks concurrently
across all trees. Root tasks consume that lifetime budget, so callers must
leave capacity when a General Purpose child needs helpers. A later sequential
root batch forms a new tree. The root is depth zero. It may spawn any registered
agent at depth one, and a depth-one General Purpose agent may spawn leaf helpers
at depth two. Explore, Search, Bash Runner, and every depth-two agent are leaves.
This makes chains such as Explore -> Explore impossible without constraining a
later research phase to the first batch's lifetime budget.

Each task has an absolute tier runtime cap: 1,200 seconds for `fast`, 3,600 for
`smart`, and 7,200 for `frontier`. A descendant's effective deadline is the
earlier of that cap and its inherited ancestor deadline. Reaching it interrupts
the complete process group and records a terminal timeout; no descendant
outlives an ancestor deadline.

Each tier selects one explicit model-and-effort profile. `model=fast` defaults
to `anthropic/claude-sonnet-5` at `medium` for mechanical search, command
execution, and extraction. `model=smart` defaults to
`anthropic/claude-opus-5-5` at `xhigh` for ordinary review, literature research,
synthesis, and failure diagnosis. `model=frontier` defaults to
`anthropic/claude-opus-5-5` at `max` for the hardest quality-first work. The
provider prefix determines the required credential
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `WANDB_API_KEY`, or
`CUSTOM_OPENAI_API_KEY`); model-facing calls never select credential names.

Reasoning effort is validated against the selected model. Provider-specific
request configuration maps GPT-5.6 `max` to Responses Pro mode; invalid
combinations fail clearly. The built-in file agents inherit the selected
profile's effort.

`explore` searches code, data, PR artifacts, and durable history and returns
concise conclusions with paths and line numbers. `search_general_web` uses
Exa's general index with agent-oriented defaults, while
`search_research_publications` uses Exa's publication index and primary papers.
`general-purpose` handles mixed terminal investigation, code editing, task
tracking, tests, and one controlled level of leaf delegation. It is the default
frontier agent, so a frontier task is generalist unless the caller deliberately
selects `explore`, one of the explicit search forms, or `bash-runner`.
`bash-runner` has only the terminal and runs tests, builds, linters, formatters,
dependency commands, Git inspection, or system checks. It normally uses the
fast model and returns counts and actionable failures rather than raw command
output.

With `include_context=false`, the child receives the merged system prompt and
task and may search the parent's durable history path. With
`include_context=true`, it also receives the complete model-visible parent
history, including progressively disclosed skill content.

Each child receives only the tools and progressively disclosed skills declared
by its Markdown definition. Bash Runner is terminal-only. Explore, Search, and
Bash Runner have no delegation tools. A depth-one General Purpose child can use
the lifecycle tools for depth-two leaf work, subject to the same tree budget
and deadline. Children receive neither GitHub credentials nor GitHub
read/write tools; the parent prepares any large PR Markdown artifact and owns
every typed GitHub operation. They do not receive training tools.

When `review_ready` arrives during other advisor work, the harness pauses the
advisor at the next safe agent-step boundary and delivers the event into the
same durable conversation without interrupting an active tool. The advisor can
delegate or defer the review, then resume the displaced work. Every terminal
record includes its root conversation identity, allowing the controller to
resume the exact advisor or student conversation after its turn.

### Training and monitoring

Students receive:

```text
run_training(spec: TrainingSpec) -> TrainingResult
get_training_status(training_id: str, wait_seconds: int = 0) -> TrainingResult
cancel_training(training_id: str) -> TrainingResult
monitor_training(
  training_id,
  metric=None,
  direction=None,
  gates=(),
  poll_interval_seconds=60,
  stale_after_seconds=600,
) -> MonitorTrainingObservation
```

`TrainingSupervisor` owns one process group, each run's requested timeout,
TERM/KILL cleanup, restart identity checks using PID/PGID/create-time, a bounded
8 KiB error tail, streamed 64 KiB log parsing, persisted state, and discovered
W&B run IDs. Run IDs are persisted while training is still running so metric
monitoring can begin immediately.

Multiple Senpai instances may share `WANDB_API_KEY`; no per-student key is required.
Supervised training masks the inherited key before persisting stdout/stderr,
including keys split across reads and incomplete key prefixes at shutdown.
The output reader drains buffered data without waiting for detached descendants
to close the pipe. Training clears `WANDB_SERVICE` to start its own W&B connection.
The Kubernetes executor returns raw diagnostic components over its private socket.
The controller masks each component before formatting or truncating it, including
event messages. The executor does not receive the W&B key.

When a student has more than one configured node or a custom `training_image`,
`KubernetesTrainingSupervisor` keeps the same tool contract while supervising
one remote Job (one node) or MPIJob (multiple nodes). It creates an
atomic Git bundle for the clean `HEAD` on the shared PVC, generates the workload
and W&B identities, launches the target submitter through the local process
path, then persists and polls the broker-created UID. The broker replaces
target-provided init logic with a fixed local-copy and exact-commit checkout, so
bundle mutation fails before training starts. Cancellation, timeout, and restart
recovery remain UID-bound; uncertain deletion retains the broker reservation for
deadline cleanup rather than releasing ownership early.

The remote training path reserves the workload. Its target submitter follows
the [target launcher contract](README.md#remote-training-launcher-contract):
it uses the generated workload name, namespace, snapshot SHA, and W&B identity,
and supplies the matching source/run annotations before submission. Worker
resources must match the configured CPU, memory, and GPU allocation; additional
resource types are rejected. Main containers may receive the scoped W&B key and
receive canonical `WANDB_RUN_ID`; target code uses the configured W&B entity and
project. The broker replaces target init containers with the fixed checkout and
removes pod annotations. The checkout runs as UID/GID 0 and leaves the source
tree owned by root; Restricted Pod Security namespaces are not supported.
Preserved target labels can affect configured admission and network policies
despite annotation removal. They are not a trust boundary.
The broker preserves target scheduling constraints and overwrites ownership and
`senpai-training-role` labels. For multi-node runs, it adds required hostname
anti-affinity between this run's workers. The injected term excludes launcher pods from its selector;
target affinity terms remain unchanged.

Controller shutdown detaches from a running Kubernetes workload. It terminates
the local launcher process. It leaves the remote workload running, keeps the
durable result in the `RUNNING` state, and retains the workload UID and broker
reservation. A restarted controller in the same Pod reserves the same training
identity and re-adopts only that UID before it resumes monitoring. Recovery
requires retained state and the same controller Pod UID; the default state
volumes do not survive Pod replacement. Ordinary controller Pod deletion or
replacement also garbage-collects its owned MPIJob and terminates remote
training. Explicit cancellation and
timeout still delete the remote workload and persist a terminal result before
releasing ownership.

The student commits the exact implementation before an expensive launch;
`run_training` refuses a modified tracked file by name, and records untracked,
not ignored files in a snapshot commit beside `HEAD`
(`refs/senpai/snapshots/<sha>`, up to 1 MiB per file, 2,000 files and 64 MiB
per snapshot, the rest named only) and in the run record (the first twenty
paths and the count), so lane output does not block a launch. The refs
accumulate for the life of the checkout. A remote worker runs from `HEAD`
without those files, and a remote launch whose `argv` names one is refused. Before reserving resources or starting a process, `run_training`
reads the current open WIP assignment from GitHub and checks that its revision
maps to this conversation in `student-conversations.json`. Missing, ambiguous,
unreadable, or superseded assignments prevent a new launch. This admission check
does not affect monitoring, cancellation, or terminal delivery for existing runs.
Every successful `run_training` launch immediately registers
a terminal-state monitor bound to the current conversation. `monitor_training`
is an optional policy upgrade for useful metric gates or staleness detection;
changing it creates a new durable policy revision. Repeating the same policy,
or changing only its polling interval or staleness timeout, retains its revision
and samples. A shorter polling interval advances the next scheduled poll. Changing
A → B → A creates three distinct revisions. Only assignment handover can
change a run's conversation owner. Re-registering a policy cannot change the
owner or reactivate a terminal monitor.

By default, each local timeout includes the shutdown grace period. The
supervisor sends TERM early enough for the grace period to end at the
deadline. It then kills any remaining members of the process group.
For local runs, `cancel_training` follows the same process-group cleanup path.
It does not return until the supervisor has persisted a terminal state. The
student receives that result through the tool, so this explicit cancellation
retires monitoring without an additional terminal wake. Externally observed
cancellations still emit a terminal notification. Target
training code remains responsible for handling SIGTERM and flushing external
services such as W&B before the grace period expires.

The controller samples metrics only for monitors that are due, but evaluates
a run's terminal record as soon as it polls. The training supervisor wakes
the controller from its idle sleep when a run ends, so the student resumes
within seconds of the terminal state instead of at the next poll tick. A
local run whose log stops growing for the supervisor's stall interval
(`SENPAI_TRAINING_LOG_STALL_SECONDS`, 1800 s by default, set per launch with
`--training_log_stall_seconds`) is flagged in its record with its last log
line, wakes the controller the same way, and raises one informational
`log_stalled` signal per stall, which says that a quiet measurement session is
normal and asks the student to check GPU utilisation and the run's expected
duration before cancelling. The
controller fetches one latest selected metric value from W&B, evaluates
deterministic threshold/change/staleness and terminal-state rules, and
persists deduplicated compact signals. Ordinary polls use no LLM tokens.

Metric samples reject NaN and infinities. A failure in one monitor's training
status or W&B lookup advances that monitor's schedule and emits one
deduplicated `monitor_error` hard signal; it cannot block other monitors,
GitHub events, child results, or an already-pending hard-failure wake. A changed
monitor policy resets its derived samples but retains earlier signals. Metric,
staleness, and monitor-error keys include the policy revision; terminal status
keys identify the run and terminal state independently of policy. Poll results
from an obsolete revision cannot update the current policy's samples or signals.
Changing cadence invalidates pending age calculations and preserves hard errors.
Terminal status capture and monitor retirement share one transaction, so a
concurrent policy change cannot lose completion.

Every persisted actionable signal directly creates a compact
`training_monitor` wake for the run's owner. The controller stores the original
payload when it captures the signal. Replaying an alert never recalculates its age.
If an assignment changes, the student selector routes outstanding signals to the
new owner. The signal remains pending until its owner handles it. Terminal status
supersedes outstanding metric-staleness and log-stall warnings. Superseded
warnings retain their content and reason without a delivery receipt.
Supersession applies to the monitor outbox; messages already transferred to the
inbox or conversation history remain unchanged. Unacknowledged metric gates, monitoring errors, and terminal facts remain due.

Controller events are partitioned by their exact conversation UUID before a
turn. Each partition is acknowledged only after its own successful turn, so a
child result for one assignment cannot consume or permanently block a training
event for another.

The Stop hook always verifies the automatic monitor marker and normally
requires every tracked file to be committed, naming the ones that are not;
untracked files may stay. While queued PR feedback waits for a safe boundary,
a role-local marker waives only that check; the pump clears it
before delivery and on entry and exit.
The advisor and advisor children never receive training tools.

## Hooks, deadlines, and shutdown

The native plugin declares OpenHands `PreToolUse`, `Stop`, and `SessionEnd`
hooks. Its pre-tool hook covers both `senpai_terminal` and the raw `terminal`
used by file-defined children, so delegation cannot bypass workflow or training
boundaries. Hooks give early model-visible feedback. `senpai_terminal` also
evaluates the same pure policy in-process and fails closed if policy evaluation
fails.

Recognized denied patterns include raw GitHub mutations, raw `git push`, direct
training launches, sleeps, `watch`, and `tail -f`, including nested shell and
`env` wrappers.

The terminal policy parses Bash syntax before checking nested commands and
recognized command runners. It rejects malformed syntax, startup-file loading,
explicit shell callbacks, aliases, and variable-name reevaluation. Shell startup
and prompt variables are also reserved against custom-secret injection.
These checks enforce workflow boundaries without
prescribing research methods or requiring an allowlist of data formats and
analysis languages. Heredoc input to ordinary programs remains data. The
original Bash syntax still exposes expansions in unquoted input for checking;
input fed to recognized shells receives recursive shell checks. A function
that overrides the actual consumer, or output routed through an opaque `exec`
redirect, retains conservative checking. Unrelated functions and process
substitutions do not disable ordinary program input. Dynamic output paths are
allowed unless recognized shell execution in the same command makes that
stream ambiguous. Shell loops, arithmetic, variable executable names, and
variable timeout durations are allowed. Commands visible inside loop bodies,
conditions, and substitutions remain checked. The policy does not resolve
variable contents or prove loop termination; operations selected indirectly
through variables can fall outside its recognition. Common wrappers inspect
the child command visible in the submitted syntax and preserve its data
arguments. Unsupported wrapper grammars and unclear shell streams can still
reject valid commands. These
checks do not inspect arbitrary executable files or Python code, reconstruct
prior terminal state, or establish a shell sandbox.

Every OpenHands turn has a controller-configured hard deadline. The deadline
interrupts the conversation, produces a non-success result, and leaves durable
events unacknowledged. The controller then retries with bounded exponential
backoff. Controller termination interrupts and closes the current conversation.
It cancels active local training, but detaches from active Kubernetes training
so the next controller can re-adopt the same remote UID. It then closes local
stores and flushes Weave before it exits. Standalone and child runners flush
Weave at runner exit.

## Secrets and Weave

The entrypoint uses the GitHub write token only for bootstrap, writes it to a
private mode-0600 file under the pod-local `/tmp`, removes the askpass helper,
clears all raw token environment variables, and execs the supervisor. The
supervisor consumes and unlinks that bootstrap file into typed in-process
memory. It creates one-use inherited descriptors for one controller, then drops
its stored credentials and copied worker environment. The worker reads and
closes the descriptors before tool initialization. Bootstrap also hands off
W&B and Exa through private files. The controller restores those service keys
at startup before importing the runner so research access and import-time Weave
tracing continue to work. Runner configuration retains Exa in trusted runtime
memory and removes it from the environment before agent tools run. W&B remains
in the environment for research tools and tracing. Standalone launches may omit
services they do not use. When a
service key is set at supervisor startup, its private file handoff is required;
a raw key without that handoff fails startup. No raw token is written to
conversation/dataset storage. The long-lived PID 1 environment, model-facing
tool schemas, and agent terminal contain no GitHub token.

Authenticated Git publication runs `/usr/bin/git` in a disposable bare repository.
The controller supplies the GitHub URL from its configured repository, disables
hooks and credential helpers, ignores global and system Git configuration, and
clears inherited Git and proxy settings. The network process never reads the
checkout's Git configuration. Push staging shares only the checkout's object
directory and shallow boundaries, disables the alternate-refs command so no Git
process starts inside the checkout, then verifies the staged commit SHA.
Assignment creation fetches the base at depth one; idempotent replay fetches the
assignment at depth two to verify its parent, tree, and message. These fetches do
not change the advisor checkout. Pushes retain expected-SHA checks, ancestry
checks, exact ref leases, and post-push verification. After verified publication,
including an idempotent retry, a credential-free local Git command updates
`refs/remotes/<remote>/<branch>` to the published SHA. It compares the ref with
its value before network work and preserves concurrent changes. It does not
follow symbolic refs, run hooks, or move the working branch, HEAD, index, or files.
Other local update failures report that publication succeeded so a retry can
repair the tracking ref.

That post-push update covers only commits the checkout pushed itself. Merges
land through the GitHub API, so a long-lived checkout otherwise never observes
them, and every later lease-checked publication from it fails because its local
history does not descend from the live branch. `sync_advisor_branch` closes
that gap; the advisor runs it, then rebases, before publishing. Publication does
not refresh on its own, because its lease is the remote SHA the advisor read.
The refresh copies refs in two hops: an https-only fetch into a disposable bare
repository that holds the Authorization header, then a file-only fetch from that
repository into the checkout. The checkout's Git receives no credential and
cannot reach the network, so it never becomes a token oracle. The disposable
repository borrows the checkout's objects and shallow boundaries and negotiates
from the current tracking SHA, so only missing history crosses the network; it
does not run Git inside the checkout to list alternate refs. The same two-hop
path hydrates student assignments. The checkout receives the remote head under a
private ref, and a credential-free compare-and-swap then moves
`refs/remotes/<remote>/<branch>`. Like the post-push update, it preserves a
concurrent newer value, does not follow symbolic refs, and does not move the
working branch, HEAD, the index, or files. The bootstrap runner and
target pre-push hooks remain behavioral guards; typed publication bypasses them
and applies its own branch and lease checks. Before creating a remote branch,
the typed assignment tool requires a configured student and a `<student>/`
branch prefix.

Delegated model credentials use a bounded JSON bundle in an unnamed file. The
parent passes its descriptor to the child and closes its copy after spawning.
The child closes the descriptor after reading and resolves configuration from
an in-memory mapping. The same private bundle carries Exa to every delegated
runtime so general-purpose children can delegate to search grandchildren.
Exa stays outside shell environments, tool parameters, and conversation secrets.
The root and search agents expose `exa_search`; all child runtimes retain the
key in trusted process memory, including those that can delegate onward. This
boundary does not protect against compromise of the trusted runtime or a
privileged host process.
W&B conversation secrets remain available to child tools. W&B inference still
shares `WANDB_API_KEY` until the W&B identity
cutover. No per-student W&B key is required by this handoff change.

The supervisor, controller, and runner disable process dumping on Linux,
including standalone runner invocations. This also disables core dumps and
ptrace-based debugging of those processes. After capturing the worker
environment, the supervisor removes current model-provider values and discards
its environment copies. Removing an `os.environ` entry does not erase the
kernel's original startup environment.
Model values can remain there until process exit. A same-UID process can also
race a delegated child's inherited descriptor before Python disables dumping.
These measures reduce exposure; they do not establish complete same-UID secrecy.

The supervisor cleans up the worker and observed descendants under one shared
60-second grace allowance, below the 75-second liveness termination grace.
It reserves the smaller of one second or half that allowance for SIGKILL and
reaping. Worker and adopted-child TERM waits share the earlier cutoff.
When it runs as container PID 1, it also terminates adopted descendants. On a
host where it is not PID 1, detached children can become orphans between polls.
Before restarting the entrypoint, the host process manager must terminate every
descendant process group, including groups created by detached children, or
terminate the workload's cgroup.
Existing post-SIGKILL waits can still depend on kernel process termination.
Kubernetes or another process manager must restart the complete entrypoint;
restarting only the Python supervisor cannot recreate consumed handoff files.
The supplied manifests use separate pod-local `emptyDir` volumes for role state,
the target checkout at `/workspace/senpai/$PROBLEM_DIR`, and the writable target
environment at `/home/senpai/.venvs/senpai-target`. A container restart in the
same Pod retains all three. Bootstrap preserves the existing target branch,
uncommitted files, unpushed commits, and installed dependencies. It does not
checkout, pull, or reset an existing advisor checkout. The runner checkout and
the rest of HOME are recreated. Pod replacement starts fresh role state,
checkout, and target environment; the dataset PVC follows its own lifetime.
An existing target without a valid HEAD commit fails bootstrap with an
operator-repair message. Bootstrap preserves all files and refs instead of
deleting or resetting an incomplete checkout. Isolated Python Git commands trust
only their exact resolved working directory through command-scope configuration;
they continue to ignore global and system Git configuration.

Generic child processes receive no GitHub token and no GitHub tools. Main-role
GitHub operations remain typed and lease/state guarded. Terminal and hook
policies are behavioral guardrails, not a credential-containment boundary.

`custom_secret_env_names` is an explicit, shared list of additional
environment-variable names. Names must be unique and match
`[A-Za-z_][A-Za-z0-9_]*`. Built-in launch credential names and names beginning
with `GH_`, `GITHUB_`, or `SENPAI_` are reserved. Launcher-owned and
process-control environment-variable names are also reserved. The launcher
resolves each value from the shell and then the repository-root `.env`. It
reads `.env` values literally without variable interpolation. A missing listed
value fails the launch. It writes values only to the per-launch Kubernetes
Secret and injects them into every advisor and student environment. The
corresponding names, but not the values, are model-visible so agents can
reference them during tool execution. OpenHands makes the values available at
execution boundaries and propagates them to delegated children. Dry-run
manifests validate names and contain deterministic placeholders instead of
resolved values. Custom secrets receive no service-specific
authentication preflight.

Git operations use a temporary askpass helper rather than a persistent
credential store. The runner repository cannot push, and a target pre-push hook
enforces the exact role/branch matrix. Images run as an unprivileged user, and
the Kubernetes containers drop every Linux capability, disallow privilege
escalation, and use the runtime-default seccomp profile.

Weave content capture applies a longest-first transform over all configured
API keys, tokens, passwords, secrets, credentials, custom secrets, and the
selected custom model credential before content is sent. Custom secrets do not
depend on naming conventions for redaction. The pinned
`weave-openhands` integration is initialized before OpenHands imports. Each
conversation run is an agent trace with child LLM and tool spans, all carrying
the durable OpenHands conversation ID. These OTLP records are stored in Weave
Agent Observability and queried with `get_agent_spans()`, not the legacy Calls
API; `OPENHANDS_RUN.weave_url` links directly to the conversation.

## Images and launch acceptance

Four images are built from the same exact source commit:

- advisor: Python/OpenHands, GitHub CLI, and Chromium; no PyTorch, CUDA, or
  Kubernetes tooling;
- student: the CUDA/PyTorch stack plus the same OpenHands and Chromium runtime;
- executor: a minimal Python broker with no model runtime or `kubectl`;
- cutoff: a minimal shell/Python runtime with one checksum-verified, pinned
  `kubectl`.

Advisor and student build Chromium and run a browser smoke test. The student
image validates CUDA architecture support. The launcher and cutoff arming
script accept only matching full source-SHA tags or immutable digests and check
out that exact revision.

An optional digest-pinned `training_image` selects an independent training
environment from any reachable registry. It requires no Senpai runtime or source
revision. The student controller stays in the Senpai image and uses the existing
executor for one-node Jobs or multi-node MPIJobs. An empty value preserves local
single-node training and target-selected multi-node images. The executor sets
the configured image on every main training container and injects only the
operator's `image_pull_secrets`; agent-supplied pull secrets remain forbidden.
The trusted executor image still provides the source-checkout init container.
Operators build and publish training images before launch.

Launch preflight verifies:

- target-repository push and branch access;
- every model-provider credential referenced by the configured profiles;
- the Exa key with one `type="instant"`, publication-category, one-result
  search;
- the W&B key with a minimal viewer query; and
- the presence of every configured custom secret, without attempting
  a service-specific authentication check.

Exa uses a credential-isolated native `exa_search` tool with progressive skill
guidance. It preserves the standalone script's request controls and web/publication
counts of 10/30 results, with up to 100 per call. Both modes default to
`deep-reasoning`. Unless `no_content` is set, the tool requests
`text={"verbosity": "full"}` without a character limit and defaults to
`max_age_hours=0` so the extraction setting applies to a fresh crawl. Explicit
cache-age values remain supported. Returned text is retained with its original
line breaks; missing text is reported. These are Exa's extracted contents, not
original PDF/HTML files or a guarantee of complete-paper coverage. The legacy
operator script keeps its original defaults. The root tool remains declared when
a standalone runtime has no Exa key so persisted conversations can resume.
Calls without configured credentials or conversation persistence fail
before contacting Exa. Every response persists the complete Markdown in the
conversation's observations directory and returns its file path and character
count. Responses above 30,000 characters return an explicit preview. A failed
write fails the tool call instead of losing evidence. Local conversation cleanup
retains these files, so parents can read results from completed search children.
The preview fits below the pinned SDK's 50,000-character tool-message limit; SDK serializers
and other tools retain their existing limits. The legacy terminal path also
previews at 30,000 characters. Complete evidence is available through bounded
file reads; it is not sent to a model in one unbounded message.

The Kubernetes launcher creates a credential Secret, a separate immutable
program-context Secret, ConfigMaps, and Deployments. A student launch first scans every requested name for an existing Deployment,
controller Pod, or nonterminal labeled Job. It scans MPIJobs only when the API
exists and requires that API for multi-node students. After all scans pass, it
creates the per-tag credential Secret as an atomic, durable, immutable reservation before
any GitHub write. An advisor-only apply cannot change the Secret data after a
student launch wins the reservation race. It then creates each student resource
separately, with the Deployment last. Student resources are new-only; the
launcher never applies over them. A concurrent launch or an orphan from a
failed launch therefore fails closed and requires explicit operator cleanup
before retry.

For multi-node students the launcher also creates a namespaced ServiceAccount,
Role, and RoleBinding that allow creating, getting, patching, and deleting Jobs
or MPIJobs; getting and listing Pods; reading pod logs; and listing Events.
The launcher's operator identity needs get access to Deployments, list access
to Pods and Jobs, API discovery, and create access to the rendered resources.
Creating the Role and RoleBinding also requires every delegated permission in
that namespace, or explicit `escalate` permission for the Role and `bind`
permission on the referenced Role, respectively.
When the MPIJob API is installed,
every launch needs list access to MPIJobs so it can reject orphaned workloads;
multi-node preflight also requires the API to exist. The controller requests
CPU and memory without GPUs and has no Kubernetes token. Controller node
placement is unconstrained unless the operator sets `controller_node_selector`.
A separate executor sidecar alone mounts a projected token and validates the
exact node/GPU and CPU/memory allocation, deadline,
source/W&B evidence, volumes, pod security, and workload ownership across a
Unix socket. Docker and local hosts need no shared network for Senpai
communication.

An opt-in capacity observer is separate from the research controllers and
training executor. It lists Nodes and nonterminal Pods through a dedicated
credentialed process and updates only its named, precreated snapshot ConfigMap.
The advisor and students mount that sanitized snapshot read-only and expose
`get_cluster_capacity` without Kubernetes credentials or mutation inputs.
The observer needs explicit cluster-scoped read RBAC; namespace-only executor
permissions stay unchanged. Observation shape, selectors, tolerations, and any
CoreWeave verification exemption are operator-owned configuration. All three
worker resources must fit on the same eligible node. Missing, incomplete,
malformed, or stale snapshots return unknown. This is timestamped advisory
capacity, never a reservation or assignment transition; scheduling remains
Kubernetes' responsibility. Raw Pod specifications, environments, logs, and
unrelated project identifiers never enter the snapshot. Cluster-scoped observer
RBAC cleanup remains an operator action rather than expanding cutoff authority.

The snapshot includes the complete observation configuration. Optional
`expected_requirements` compares resource shape, node selectors, tolerations,
and preemption policy with that configuration. Toleration order and duplicates
do not affect the comparison. A mismatch returns unknown, preserves the observed
configuration, and removes capacity counts. Matching requirements do not assess
affinity, topology, quotas, or PVC placement. Single-node observation inherits
the generated student pod's GPU toleration by default; multi-node observation
defaults to empty tolerations. Explicit observation settings override defaults
without changing target-owned worker placement.

Hivemind startup remains commented with a clear note. The Python controller
waits for the optional cluster start gate while continuously refreshing a
`start-gate` lease; readiness therefore cannot deadlock gated launch. Cluster
launch and cutoff CLIs accept a gate only when it is an absolute normalized
file path beneath their shared PVC mount. Cluster cutoff arms as soon as all
expected resources are Ready or when its bounded readiness window expires,
whichever comes first, and opens the optional start gate in either case. One
missing or crash-looping pod therefore cannot prevent the runtime budget from
starting. The operator fixes the readiness deadline and latest cutoff time
when arming the Job. The runtime budget begins on readiness or timeout, capped
by that latest cutoff time across restarts. The Job authenticates persisted
JSON state with a per-arm key and never sources shared files. It rejects
symlinks and non-regular state files. State reads and temporary writes use
nonblocking opens to avoid FIFO hangs. The Job keeps an in-memory deadline
when state persistence fails. Failed
start-gate writes retry only until the cutoff deadline.

At the deadline, the Job deletes matching Deployments. It runs as UID/GID
10001 with a read-only root filesystem, no added capabilities, and no privilege
escalation. Its namespace Role permits pod observation and Deployment deletion;
it grants no Secret or ConfigMap access. ConfigMaps, Secrets, PVC data, and
other launch resources remain for explicit operator cleanup. Use the
`research-tag` selector to delete retained launch ConfigMaps and Secrets as
documented in README.md. The cutoff Job, its script ConfigMap, and its shared
RBAC resources are separate from those launch labels. All conversation
harvest/archive code is removed.

## Removed code

Removed:

- Claude Code and its image install;
- `.claude/` runtime resources;
- Claude-named and OpenHands shell watchdog/supervisor loops;
- the Exa MCP configuration;
- the old HTTP advisor service and its bearer token, port, probes, and Kubernetes RBAC;
- shell GitHub polling and pod-process inspection;
- cutoff conversation harvesting;
- obsolete tool-role instructions; and
- full skill-body inlining for subagents.

Retained intentionally:

- runtime skills and their model/effort metadata in the Senpai plugin;
- human and developer guides under `.agents/skills`, outside pod context;
- OpenHands Browser, task tracker, Think, and the high-quality default
  condenser for providers not using stored OpenAI Responses continuation or
  Anthropic native compaction;
- the pinned `weave-openhands` agent, LLM, and tool tracing integration; and
- only a small bootstrap shell path for clone, identity, and Git push guards.

## Acceptance

The change is acceptable when:

- unit and local integration tests pass;
- shell scripts pass `bash -n`;
- manifests render matching immutable source revisions and scoped multi-node RBAC;
- remote workloads remain suspended until their exact created UID is confirmed;
- browser smoke succeeds in both image builds;
- no operational prompt advertises a missing tool or service;
- no runtime role requires Claude Code semantics;
- secret values do not appear in serialized tool specs or captured content;
- every configured custom secret reaches advisor, student, and child tool
  execution with its output and trace content redacted;
- monitor wakes resume the original student UUID;
- cutoff arming completes after a bounded readiness window even when a pod
  never becomes Ready; and
- a live credential preflight plus GitHub read-only smoke succeeds before
  production rollout.
