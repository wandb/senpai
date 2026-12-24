# Senpai small core: design contract

Status: agreed design. Steps 1 to 4 of the build order at the end of this file
are built in `senpai/`; the acceptance run of step 4 is still to pass. `SPEC.md` still describes the runtime that ships today. At cutover this file replaces `SPEC.md`.

## Objective

Rebuild Senpai from scratch as a small Python controller around the `pi`
coding agent. It is a new codebase, not a translation of `senpai_agent`.

- The research workflow stays: one advisor, several students, GitHub pull
  requests as the shared record, W&B as the metrics store.
- pi owns the agent loop, model calls, shell and file tools, sessions,
  compaction and retries.
- Python owns only what an agent should not do by hand: polling GitHub,
  multi-step GitHub transitions, watching a training job, and turn deadlines.

## Size limit

The runtime code is at most **2,000 lines**.

- Counted: every `.py` and `.js` file under `senpai/`, measured with `wc -l`.
- Not counted: tests, prompt and skill markdown, YAML, JSON, Dockerfiles,
  shell entrypoints, and the tracing extension `senpai/pi/extensions/agent-lens.js`.
- CI fails when the count exceeds the limit.

## Invariants

1. Agent commits and pull requests land in the target repository, never here.
2. GitHub and W&B are the durable records. Local state can be deleted and the
   programme continues.
3. GitHub pull requests and issues are the only channel between pods.
4. An agent never sleeps, polls, or tails a log to wait. It ends its turn and
   the controller wakes it.
5. Events are delivered at least once. Agents and tools tolerate a repeat.
6. The runner knows nothing about any particular target repository.

## Decisions

| Area | Decision |
|---|---|
| Harness | Python drives `pi --mode rpc` over JSON lines on stdin and stdout. One pi process per turn. |
| GitHub | Eight typed tools for multi-step transitions. The token is also in the shell, so agents use `gh` and `git` freely for everything else. |
| Trust boundary | The container. Tools exist for correctness, not security. There is no shell policy. |
| Advisor memory | One pi session, resumed forever, with pi's own compaction. |
| Student memory | One pi session per assigned pull request. |
| Advisor continuity | The advisor keeps a research state file on the advisor branch. A fresh advisor starts from that file and GitHub. |
| Protocol | New and minimal. Running programmes on the old protocol do not carry over. |
| Training | A tool starts the command detached. The turn ends. The controller wakes the student when the job exits, stalls, or times out. |
| Topology | Training runs inside the student pod. No worker pods and no multi-node training in the first version. |
| Mid-turn events | Human issues and human comments are steered into a running turn. Everything else waits for the turn to settle. |
| Who can direct agents | People with write access to the target repository. The controller ignores issues, pull requests and comments from anyone else. |
| Delivery state | One JSON cursor file per role. |
| Runtime | The advisor and each student are plain commands that run anywhere. Kubernetes is YAML plus a small launcher. |
| Tracing | A pi extension sends OpenTelemetry traces to W&B. It is an adapted copy of the `agent-lens.js` extension from the triage project. |
| Subagents | None in the first version. |
| Results | `submit_result` takes W&B run IDs and reads the metrics from W&B itself. |
| Guardrails | The controller aborts a turn that passes a wall-clock deadline or stays silent too long. |
| Research tools | The `pi_exa` package (`exa_search`, `web_fetch`) and the alphaxiv skill. No browser tools. |
| Location | A new top-level package `senpai/` next to `senpai_agent/`. One cutover pull request deletes the old package, its tests, `plugins/` and the OpenHands dependencies. |

## Processes

```
advisor pod                          student pod (one per student, has the GPU)
  python -m senpai --role advisor      python -m senpai --role student --student_name <name>
    controller loop                      controller loop
      pi --mode rpc  (per turn)            pi --mode rpc  (per turn)
        tool server (stdio)                  tool server (stdio)
                                           training job (detached)
```

Each controller clones the target repository into its working directory, on the
advisor branch. The advisor creates a missing advisor branch from `base_branch`,
and a student waits for it. The clone uses the login of `gh` as its git credential, so the
agent's pushes work with the same token. A restart keeps the clone as it is.

When a student gets a new experiment, the controller stops the job of the old
one, resets the checkout to the new branch and removes untracked files. Files
that git ignores, such as datasets, stay. The clone remembers the number of its
experiment in `git config senpai.experiment`. In all other cases the controller
leaves git to the agent. It does not pull.

The working and state directories carry the agent's name by default, so an
advisor and its students can run from one folder.

## Turn loop

The controller is one loop, the same for both roles:

1. Poll GitHub and the local training job. Turn what changed into events.
2. If there are no events, sleep `poll_seconds` and repeat.
3. Pick the session: the advisor's single session, or the session of the
   student's current pull request.
4. Start pi with that session ID, send the events as one prompt, and read pi's
   event stream until `agent_settled`.
5. While the turn runs, keep polling. Send new human events with `steer`.
   Hold all other events for the next turn.
6. Abort the turn when it exceeds `turn_deadline_minutes`, or when pi emits
   nothing for `silence_minutes`.
7. After the turn settles, record the delivered events in the cursor file and
   close pi.

A turn also fails when its last model call failed, or when pi reports that the
`senpai` tool server is not connected. pi retries a failed model call for about
six minutes first. A failed turn records nothing, so its events are delivered
again. Three failed turns in a row stop the controller with an error.

The cursor file is `<state_dir>/cursor.json`. It maps each delivered event to
its delivery time. The events of one turn are joined into one prompt. Each
steered event is its own message. A steered event is recorded only when pi's
steering queue released it to the agent. One sent as the turn ends stays in
the queue, is not recorded, and starts the next turn.

The advisor's session ID is derived from the repository, the advisor branch
and the role. A restart resumes the same session with no stored ID.

A poll of GitHub is tried five times, ten seconds apart. When all fail, the
controller stops with an error. Whatever supervises the process restarts it,
and the events are delivered again.

## GitHub protocol

An experiment is one pull request whose base is the advisor branch.

| Marker | Meaning |
|---|---|
| Label `student:<name>` | The student that owns the experiment. |
| Label `status:wip` | The student's move: implement, train, or revise. |
| Label `status:review` | The advisor's move: results are submitted. |
| Merged or closed | The experiment is finished. There are no other status labels. |
| Label `senpai:<advisor_branch>` on an issue | A human message to the advisor. Add `student:<name>` to address one student. |
| Comment first line `<!-- senpai <author> -->` | A comment written by an agent. `author` is `advisor` or `student:<name>`. |

A comment without the marker counts as human. Agents post through the `comment`
tool so their own comments carry it. A student has at most one open experiment.

Experiment branches are named `<student>/<advisor_branch>/<slug>-<random>`. The
random part lets a title be used again. The advisor branch cannot be the
prefix: git has no branch `a/b` while branch `a` exists. Senpai does not delete
experiment branches. The repository setting that deletes merged branches works.

### Events

There are two kinds. A **reminder** says that the agent has the next move. It is
repeated every `nudge_minutes` for as long as that is true, and forgotten when
it is not, so it is due at once the next time. Every other event is delivered
once.

| Role | Event | Source | Kind |
|---|---|---|---|
| Advisor | A student is idle | A student in the roster has no open experiment. | Reminder |
| Advisor | An experiment is under review | A pull request at `status:review`. | Reminder |
| Student | The experiment waits for the student | Its pull request is at `status:wip` and no training job is running. | Reminder |
| Student | Training ended or stalled | The local job directory. | Once |
| Both | Comment | A comment by another agent or a human on an experiment or issue of this agent. | Once; a human's is steered mid-turn |
| Both | Human issue | An open issue with the programme label. One with a `student:` label goes only to that student. | Once; steered mid-turn |

The reminders replace separate events for an assignment, requested changes, a
restart and a turn that ended too early. An experiment that a human reopens or
relabels needs no event of its own either.

When a student's pull request is merged or closed, the controller stops its
training job.

Each poll is one GraphQL query: the open pull requests on the advisor branch
and the open issues with the programme label, each with its labels and its
last 50 comments. It reads at most 50 pull requests and 50 issues.

## Tools

One Python module serves the tools to pi over stdio as an MCP server named
`senpai`. pi declares them to the model as `mcp__senpai__<tool>`. The server
registers only the tools of its role.

| Role | Tool | What it does |
|---|---|---|
| Advisor | `assign_experiment(student, title, hypothesis, instructions)` | Refuses if the student has an open experiment. Creates a new branch with an empty commit, opens the pull request with the two labels and the assignment as its body. |
| Advisor | `request_changes(pr, feedback)` | Posts the feedback and moves the label from `status:review` to `status:wip`. |
| Advisor | `merge_experiment(pr, commit, summary)` | Requires `status:review`. Squash-merges the reviewed commit into the advisor branch and posts the summary. GitHub refuses when the branch has moved since the review, or on a merge conflict. Then nothing changes. |
| Advisor | `close_experiment(pr, reason)` | Closes the pull request and posts the reason. |
| Student | `run_training(command, timeout_minutes)` | Requires an experiment at `status:wip` and no running job. Starts the command detached in its own process group and returns at once. |
| Student | `stop_training()` | Stops the running job's process group. The log stays. |
| Student | `submit_result(wandb_run_ids, summary)` | Requires an experiment at `status:wip`, a clean checkout whose head is pushed and no running job. Reads each run's state, URL and numeric summary metrics from W&B, posts a comment with them, the commit and the summary, and moves the label to `status:review`. |
| Both | `comment(number, body)` | Posts a marked comment on a pull request or issue. |

Every tool returns within pi's 60 second tool timeout. Each tool checks its
precondition first. A refusal is a tool error that says what is wrong.
`assign_experiment` also refuses a student that is not in the roster. An
assignment that failed half way can be repeated, because each one has its own
branch. A pull request that it left without labels shows up as an open
experiment without a student, and `close_experiment` closes it.

Reads have no tools. Agents list experiments with `gh` as the skills show.

## Training job

Each `run_training` writes a directory `<state_dir>/jobs/<number>`: the record
of the job (pull request, command, process ID, start time and limit), its log
and, when it ends, its outcome. The job outlives the pi process and a
controller restart. The directories are kept.

The job holds a file lock on its log. The operating system releases the lock
when the last process of the job has ended, so a process ID that is used again
is never taken for the job.

The controller reports three outcomes, each with the last lines of the log:

- the job ended, with its exit code, or was killed from outside;
- the log has not grown for `stall_minutes` (reported once per stall); or
- the job ran longer than its `timeout_minutes`, in which case the controller
  stops it first.

A job that the student stopped itself is not reported.

## pi integration

The pi command for one turn:

```
pi --mode rpc --model <role model> \
   --session-id <uuid> --session-dir <state_dir>/sessions \
   --append-system-prompt <state_dir>/system.md \
   --skill senpai/skills/<role> --skill senpai/skills/shared \
   [--skill <target skills path>] \
   --no-context-files
```

It runs with `PI_CODING_AGENT_DIR=senpai/pi`, a directory checked into this
repository:

| File | Content |
|---|---|
| `settings.json` | `defaultProjectTrust: "never"`, compaction and retry settings, and `packages` with `pi_exa` pinned to a commit. |
| `mcp.json` | The `senpai` tool server with `exposure: "direct"`. It runs `python -m senpai.tools` with the controller's interpreter. |
| `extensions/agent-lens.js` | Tracing. One trace per turn, with a span per model call and per tool call, sent to W&B with `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT`. The service name is `advisor` or `student-<name>`. |
| `extensions/base-url.js` | Points the Anthropic provider at `ANTHROPIC_BASE_URL` when it is set. |

pi gives a tool server its whole environment, so `mcp.json` has no `env`
block and `GH_TOKEN` and `WANDB_API_KEY` reach the tools. pi expands variables
only in `env` and `headers`, not in `command`, `args` or `cwd`, so the command
is `sh -c` over three variables the controller sets for pi:

| Variable | Content |
|---|---|
| `SENPAI_PYTHON` | The controller's Python interpreter. |
| `SENPAI_ROOT` | This repository. The tool server starts in it, so a training job keeps the `PYTHONPATH` of the controller. |
| `SENPAI_CONFIG` | The launch configuration as JSON. The paths in it are absolute. |

Consequences:

- A target repository's own `.pi/` directory, `AGENTS.md` and `CLAUDE.md` are
  never loaded. Target skills load only from the configured skills path.
- Model credentials come from provider environment variables.
- pi writes `auth.json` and `models-store.json` into `senpai/pi`. Both are
  ignored by git.
- A root `package.json` pins pi (1.5.2 today) and the four OpenTelemetry
  packages. Images and laptops run `npm ci`. The images need Node 24.
- The role skills directory is passed once it holds a skill.

The system suffix file is written once when the controller starts. It joins
`senpai/prompts/ADVISOR.md` or `STUDENT.md`, the target `program.md`, and a
short launch context (role, student name, repository, advisor branch, W&B
project, limits). The rule for finding `program.md` is unchanged.

RPC commands used: `prompt`, `steer` and `abort`. Events used: `agent_settled`
to end a turn, any event as a sign of life, `message_end` for the agent's last
message and its error, `queue_update` to count the steered messages that
reached the agent, and `tool_execution_start` and `tool_execution_end` for the
controller's log. pi waits ten seconds for a tool server and then goes on
without it. It reports that with an `extension_ui_request` that starts with
"MCP", which fails the turn. After an `abort`, pi gets 60 seconds to settle before the controller kills it.

## Package layout and line budget

```
senpai/
  __main__.py     40   parse arguments and start the controller
  config.py      100   one dataclass, read with simple_parsing from flags and a YAML file
  pi.py          180   write the system suffix; run one turn with steering, deadline and abort
  github.py      250   thin wrapper over the gh command
  events.py      250   poll GitHub and the job into events; cursor file
  controller.py  240   the loop: checkout, sessions, events into turns
  training.py    120   start, inspect and stop the detached job
  tools.py       350   the eight tools
  launch.py      200   render the Kubernetes YAML and apply it
  pi/                  settings.json, mcp.json, extensions/
  prompts/             ADVISOR.md, STUDENT.md, LAUNCH.md
  skills/advisor/      assign, review, maintain research state, list experiments, status check
  skills/student/      submit results
  skills/shared/       wandb, alphaxiv
k8s/                   advisor and student deployments, entrypoints
package.json           pinned pi and OpenTelemetry versions
```

The budget adds up to about 1,700 lines and leaves about 300 spare.

## Configuration

Defaults live in the dataclass. A launch passes `--config_path <file>.yaml`,
flags, or both. Secrets come from `.env`.

| Key | Purpose |
|---|---|
| `role`, `student_name` | Which controller this process is. |
| `target_repo`, `base_branch`, `advisor_branch` | The target repository and the programme's integration branch. |
| `students` | The roster the advisor assigns to. |
| `workdir`, `state_dir` | The target checkout, and sessions, cursor and jobs. Blank is `target/<agent>` and `state/<agent>`. |
| `program_path`, `skills_path`, `research_state_path` | Paths inside the target repository. |
| `advisor_model`, `student_model` | pi model strings, with thinking level. |
| `poll_seconds`, `nudge_minutes` | Polling and reminders. |
| `turn_deadline_minutes`, `silence_minutes` | Turn guardrails. |
| `stall_minutes`, `max_training_minutes` | Training guardrails. |
| `wandb_entity`, `wandb_project` | Metrics and traces. |

Environment: `GH_TOKEN`, `WANDB_API_KEY`, `EXA_API_KEY`, and the model
provider's key.

## Not in the first version

- Worker pods, multi-node training, and separate training images.
- Subagents and delegation.
- Shell command policy.
- Browser tools.
- An exactly-once event store.
- Compatibility with the old labels and comment formats.
- Provider-side compaction.

## Verification

Checked by the live tests in `tests_core/test_pi.py` on pi 1.5.2:

- A turn sees the role prompt, `program.md` and the launch context.
- A second pi process with the same session ID and session directory remembers
  the first turn.
- `steer` reaches a turn while a tool call runs.
- `abort` stops a turn that passed its deadline. pi settles within seconds.
- A turn fails when the model refuses the call and when the tool server does not
  start.
- `--skill` given a directory loads the skills in it, and the existing alphaxiv
  skill loads unchanged. Skills in a target's `.pi/skills` and `.agents/skills`
  do not load.

Checked by the live tests in `tests_core/test_tools.py` on a real repository:

- Each advisor tool transition and each refusal: assign, a busy or unknown
  student, request changes, merge, a branch that moved after the review and a
  merge conflict that change nothing, close, and a marked comment for each role.
- GitHub creates the `student:` and `status:` labels when they are first set.
- pi connects the tool server from `senpai/pi/mcp.json` and each role gets
  only its tools.
- A model in an advisor turn calls `assign_experiment` and the pull request
  appears.

Checked by `tests_core/test_events.py`, with plain tests on hand-made data and
one test on a real repository:

- A reminder comes, comes again after `nudge_minutes`, and comes at once when
  it holds again.
- A comment by the other agent or a human is delivered once. Only a human's is
  steered.
- An issue that names a student is not the advisor's.
- What people without write access wrote is left out.
- A failed poll is tried again.
- The cursor is read back from its file.

Checked by `tests_core/test_training.py` with real processes: a job's exit code,
stall, timeout and stop, and a process ID that now belongs to another process.

Checked by the live tests in `tests_core/test_controller.py`:

- `python -m senpai` with a YAML file clones the repository, and the advisor
  assigns an experiment to the idle student. The cursor then holds that event.
- A human issue opened during a turn is steered into it and answered. Both
  issues are recorded.
- Three failed turns stop the controller and record nothing.
- The advisor creates a missing advisor branch, and a student waits for it.

Checked there with a local git remote:

- A student keeps its files, branch and job across a restart. A new experiment
  starts from the remote branch without old files and stops the old job.

Checked with a throwaway script on pi 1.5.2:

- A `steer` during a turn appears in a `queue_update` and leaves the queue when
  the agent receives it. A `steer` after `agent_settled` stays queued and is
  lost when pi exits.

Checked with a throwaway spike on pi 1.3.0:

- A directory selected with `PI_CODING_AGENT_DIR` loads its `extensions/` with
  no extra flags.

Still to check on the pinned pi version before building on it:

- The tracing extension loading its OpenTelemetry packages from the root
  `node_modules`.
- `pi_exa` installing from a pinned git source listed in `settings.json`.
- Compaction on a long advisor session.

Tests are live and unmocked. Pure functions, such as deriving events from pull
request data, get plain unit tests. Each tool transition gets one test against
a real toy repository.

Until the cutover the core's tests live in `tests_core/`, outside the paths CI
runs. They need `npm ci`, `GEMINI_API_KEY` and, in `.env`, `SENPAI_TEST_REPO`:
a throwaway GitHub repository with a `main` branch that `gh` can write to.
Each test works on its own advisor branch and deletes it afterwards.

```
uv run --extra dev python -m pytest tests_core
```

`tests/test_core_line_budget.py` runs in CI and enforces the size limit.

Acceptance for the first version: a toy target repository with a `program.md`,
a CPU training script that runs for seconds and W&B logging. One advisor and
one student run locally and complete assign, train, submit and merge on GitHub.
A cluster run follows.

## Build order

Each step ends with something that runs.

1. `pi.py`: one live turn from Python with the system suffix. Done.
2. `github.py` and the advisor tools, against the toy repository. Done.
3. `events.py`, `controller.py` and `__main__.py`: the advisor assigns an experiment to an idle student. Done.
4. `training.py`, the student tools and the student loop. Done. The local acceptance run still has to pass.
5. Tracing extension, `pi_exa`, prompts and skills.
6. `launch.py`, Kubernetes YAML and Node in the images: a cluster run.
7. Cutover: delete `senpai_agent/`, its tests, `plugins/` and the OpenHands
   dependencies; this file becomes `SPEC.md`; rewrite `README.md`.
