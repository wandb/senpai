"""Typed OpenHands tools for Senpai's reliable control-plane operations."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, Self
from weakref import WeakSet

from openhands.sdk.llm import TextContent
from openhands.sdk.tool import (
    Action,
    DeclaredResources,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
    register_tool,
)
from openhands.tools.browser_use import BrowserToolSet
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.terminal import (
    TerminalAction,
    TerminalObservation,
    TerminalTool,
)
from openhands.tools.terminal.impl import TerminalExecutor
from openhands.tools.terminal.terminal.terminal_session import TerminalSession
from openhands.tools.task_tracker import TaskTrackerTool
from pydantic import Field, model_validator

from senpai_agent.delegation import (
    AgentStatusTool,
    AwaitAgentsTool,
    CancelAgentsTool,
    DelegateAgentTool,
    SpawnAgentsTool,
)
from senpai_agent.capacity_tool import ClusterCapacityTool
from senpai_agent.exa_tool import ExaSearchTool
from senpai_agent.worktree_snapshot import (
    WorktreeSnapshot,
    require_tracked_changes_committed,
    snapshot_training_worktree,
)
from senpai_agent.github.tools import GitHubWorkflowToolSet
from senpai_agent.kubernetes_training import KubernetesTrainingSupervisor
from senpai_agent.monitor import MetricGate, MonitorStore, TrainingMonitorSpec
from senpai_agent.PROMPTS import MONITOR_TRAINING_STARTED_PROMPT, render_prompt
from senpai_agent.research_state import UpdateResearchStateTool
from senpai_agent.schema_help import explaining_validation_errors
from senpai_agent.training_assignment import TrainingAssignmentGuard
from senpai_agent.training import (
    KubernetesResourceRef,
    KubernetesTrainingSpec,
    TrainingResult,
    TrainingSpec,
    TrainingState,
    TrainingSupervisor,
    log_stall_seconds,
    target_python_environment,
)

if TYPE_CHECKING:
    from openhands.sdk.conversation import ConversationState, LocalConversation


class TrainingRuntime(Protocol):
    workspace: Path
    # Set when a run needs the student's attention; the controller waits on it.
    wake: threading.Event

    def run_training(
        self, spec: TrainingSpec, *, worktree: WorktreeSnapshot | None = None
    ) -> TrainingResult: ...

    def get_training_status(self, training_id: str) -> TrainingResult: ...

    def cancel_training(self, training_id: str) -> TrainingResult: ...

    def close(self) -> None: ...


_TRAINING_RUNTIMES: dict[Path, tuple[TrainingRuntime, MonitorStore]] = {}
_BROWSER_ENABLED_STATE_KEY = "senpai.browser_enabled"


class LoadBrowserAction(Action):
    """Enable the browser tool family for this conversation."""


class LoadBrowserObservation(Observation):
    tools: tuple[str, ...]

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [
            TextContent(
                text=(
                    "Browser tools are now available: "
                    + ", ".join(self.tools)
                    + "."
                )
            )
        ]


class _LoadBrowserExecutor(
    ToolExecutor[LoadBrowserAction, LoadBrowserObservation]
):
    def __call__(
        self,
        action: LoadBrowserAction,  # noqa: ARG002
        conversation: LocalConversation | None = None,
    ) -> LoadBrowserObservation:
        if conversation is None:
            raise ValueError("load_browser requires its parent conversation")
        if conversation.state.agent_state.get(_BROWSER_ENABLED_STATE_KEY):
            names = tuple(
                name
                for name in conversation.agent.tools_map
                if name.startswith("browser_")
            )
            return LoadBrowserObservation(tools=names)

        browser_tools = BrowserToolSet.create(conversation.state)
        if not browser_tools:
            raise RuntimeError(
                "Browser tools could not be loaded; try load_browser again."
            )
        conversation.agent.add_runtime_tools(browser_tools)
        conversation.state.agent_state = {
            **conversation.state.agent_state,
            _BROWSER_ENABLED_STATE_KEY: True,
        }
        return LoadBrowserObservation(tools=tuple(tool.name for tool in browser_tools))


class LoadBrowserTool(ToolDefinition[LoadBrowserAction, LoadBrowserObservation]):
    name = "load_browser"

    def declared_resources(self, action: Action) -> DeclaredResources:  # noqa: ARG002
        return DeclaredResources(keys=("browser-tools",), declared=True)

    @classmethod
    def create(
        cls,
        conv_state: ConversationState,
    ) -> Sequence[ToolDefinition]:
        if conv_state.agent_state.get(_BROWSER_ENABLED_STATE_KEY):
            browser_tools = BrowserToolSet.create(conv_state)
            if browser_tools:
                return browser_tools
            conv_state.agent_state = {
                **conv_state.agent_state,
                _BROWSER_ENABLED_STATE_KEY: False,
            }
        return [
            cls(
                description=(
                    "Load the full browser tool family for this conversation. "
                    "Use it when interactive web navigation or page inspection is "
                    "needed; the browser operations become available on the next step."
                ),
                action_type=LoadBrowserAction,
                observation_type=LoadBrowserObservation,
                annotations=ToolAnnotations(
                    title="Load browser tools",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=True,
                ),
                executor=_LoadBrowserExecutor(),
            )
        ]


_TASK_TRACKER_DESCRIPTION = """Maintain an optional persisted task list for complex work.

Use it when a task has several meaningful steps or concurrent workstreams and a
compact todo/in-progress/done record will prevent omissions. Multiple items may
be in progress when the work is genuinely parallel. Skip it for short, atomic,
or purely informational work. View the current list before replacing it, keep
entries concise, and mark work done only when its required evidence is complete."""


class SenpaiTaskTrackerTool(TaskTrackerTool):
    """OpenHands task persistence with a concise, concurrency-safe description."""

    name = "task_tracker"

    @classmethod
    def create(cls, conv_state: ConversationState) -> Sequence[ToolDefinition]:
        return [
            tool.model_copy(update={"description": _TASK_TRACKER_DESCRIPTION})
            for tool in super().create(conv_state)
        ]


def training_runtime(
    workspace: Path,
    state_dir: Path,
    *,
    max_timeout_seconds: int | None = None,
) -> tuple[TrainingRuntime, MonitorStore]:
    key = state_dir.resolve()
    runtime = _TRAINING_RUNTIMES.get(key)
    if runtime is None:
        nodes = int(os.environ.get("NODES_PER_STUDENT", "1"))
        supervisor: TrainingRuntime
        if nodes > 1 or os.environ.get("SENPAI_TRAINING_IMAGE"):
            supervisor = KubernetesTrainingSupervisor(
                workspace=workspace,
                state_dir=key,
                nodes=nodes,
                gpus_per_node=int(os.environ["GPUS_PER_STUDENT_NODE"]),
                max_timeout_seconds=max_timeout_seconds,
            )
        else:
            supervisor = TrainingSupervisor(
                workspace=workspace,
                state_dir=key,
                log_stall_seconds=log_stall_seconds(),
            )
        runtime = (supervisor, MonitorStore(key / "monitors.sqlite3"))
        _TRAINING_RUNTIMES[key] = runtime
    return runtime


def close_training_runtimes() -> None:
    for training, monitors in _TRAINING_RUNTIMES.values():
        training.close()
        monitors.close()
    _TRAINING_RUNTIMES.clear()


class RunTrainingAction(Action):
    spec: TrainingSpec = Field(
        description=(
            "Structured process argv and assignment-workspace directory. Follow the "
            "launch policy for timeouts. Do not pass a shell command string."
        )
    )


# How long one get_training_status call may wait for a running run. Foreground
# terminal calls return within the same ten minutes.
MAX_STATUS_WAIT_SECONDS = 600
# A repeat status call on a run checked this recently waits out the remainder,
# so a status loop cannot spin faster than once a minute.
STATUS_REPEAT_SECONDS = 60
_STATUS_POLL_SECONDS = 1.0


class GetTrainingStatusAction(Action):
    training_id: str = Field(
        min_length=1,
        description="Training ID returned by run_training.",
    )
    wait_seconds: int = Field(
        default=0,
        ge=0,
        le=MAX_STATUS_WAIT_SECONDS,
        description=(
            "Seconds to wait inside this call for the run to reach a terminal "
            "state before returning its record; 0 returns the latest record at "
            "once. Finishing the turn is the fast path: Senpai resumes this "
            "conversation as soon as the run ends or, for a run in this pod, its "
            "log stalls."
        ),
    )


class CancelTrainingAction(Action):
    training_id: str = Field(
        min_length=1,
        description="Running training ID returned by run_training.",
    )


class MonitorTrainingAction(Action):
    training_id: str = Field(
        min_length=1,
        description="Training ID returned by run_training.",
    )
    metric: str | None = Field(
        default=None,
        description="W&B metric to monitor. Omit for terminal process state only.",
    )
    direction: Literal["min", "max"] | None = Field(
        default=None,
        description="Whether lower or higher values are better for change gates.",
    )
    gates: tuple[MetricGate, ...] = Field(
        default=(),
        description=(
            "Metric thresholds or changes that should resume this conversation. "
            "Ordinary polls are programmatic and do not consume model tokens."
        ),
    )
    poll_interval_seconds: float = Field(
        default=60,
        gt=0,
        description="Seconds between programmatic monitor polls.",
    )
    stale_after_seconds: float = Field(
        default=600,
        gt=0,
        description="Notify when the selected metric has not updated this long.",
    )

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_status_filter(cls, value: object) -> object:
        """Resume conversations written before terminal wakes became mandatory."""

        if isinstance(value, dict) and "notify_on_status" in value:
            return {key: item for key, item in value.items() if key != "notify_on_status"}
        return value


class MonitorTrainingObservation(Observation):
    training_id: str
    conversation_id: str
    status: Literal["monitoring", "terminal"] = "monitoring"

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        if self.status == "terminal":
            return [
                TextContent(
                    text=f"Training {self.training_id} is terminal; no new monitoring policy was registered."
                )
            ]
        return [
            TextContent(
                text=render_prompt(
                    MONITOR_TRAINING_STARTED_PROMPT,
                    TRAINING_ID=self.training_id,
                    CONVERSATION_ID=self.conversation_id,
                )
            )
        ]


# Result fields copied from the run's output, which may carry registered secrets.
_TRAINING_OUTPUT_FIELDS = ("error_tail", "kubernetes_diagnostics", "last_log_line")


class TrainingResultObservation(Observation):
    training_id: str
    state: TrainingState
    pid: int | None = None
    process_group_id: int | None = None
    process_start_time: float | None = None
    exit_code: int | None = None
    expected_exit_codes: tuple[int, ...] = (0,)
    elapsed_seconds: float
    log_path: str
    wandb_run_ids: tuple[str, ...] = ()
    error_tail: str = ""
    log_stalled_since: float | None = None
    last_log_line: str = ""
    started_at: float | None = None
    deadline_at: float | None = None
    kubernetes_spec: KubernetesTrainingSpec | None = None
    kubernetes_resource: KubernetesResourceRef | None = None
    kubernetes_released: bool | None = None
    kubernetes_diagnostics: str = ""
    kubernetes_pod_snapshot: dict | None = None
    kubernetes_pod_receipt: dict | None = None
    source_snapshot: str | None = None
    source_commit: str | None = None
    # Set on a running record: how long the call waited and what to do next.
    status_note: str = ""
    worktree_snapshot: str | None = None
    untracked_paths: tuple[str, ...] = ()
    untracked_count: int = 0

    @classmethod
    def from_result(
        cls,
        result: TrainingResult,
        conversation: LocalConversation | None,
    ) -> Self:
        observation = cls.model_validate(result.model_dump())
        if not any(getattr(observation, field) for field in _TRAINING_OUTPUT_FIELDS):
            return observation

        state = getattr(conversation, "state", None)
        secret_registry = getattr(state, "secret_registry", None)
        if secret_registry is None:
            raise RuntimeError(
                "training result redaction requires a conversation secret registry"
            )
        return observation.model_copy(
            update={
                field: secret_registry.mask_secrets_in_output(getattr(observation, field))
                for field in _TRAINING_OUTPUT_FIELDS
            }
        )

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        result = {
            "training_id": self.training_id,
            "state": self.state,
            "pid": self.pid,
            "exit_code": self.exit_code,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "log_path": self.log_path,
            "wandb_run_ids": self.wandb_run_ids,
        }
        if self.expected_exit_codes != (0,):
            result["expected_exit_codes"] = self.expected_exit_codes
        if self.log_stalled_since is not None:
            result["log_stalled_since"] = self.log_stalled_since
        if self.last_log_line:
            result["last_log_line"] = self.last_log_line
        if self.status_note:
            result["status_note"] = self.status_note
        if self.source_commit is not None:
            result["source_commit"] = self.source_commit
        if self.untracked_paths:
            result["untracked_paths"] = self.untracked_paths
            result["untracked_count"] = self.untracked_count
            result["worktree_snapshot"] = self.worktree_snapshot
            if self.kubernetes_spec is not None:
                ran = (
                    "The worker ran from source_commit without them; if the run "
                    "depended on one, commit it and launch again."
                )
            else:
                ran = (
                    "They are not in source_commit; commit any file the result "
                    "depends on before submitting."
                )
            result["worktree_note"] = (
                f"Untracked files were present at launch. {ran} Inspect what the "
                f"worktree held with `git show --stat {self.worktree_snapshot}`."
            )
        if self.kubernetes_resource is not None:
            result["kubernetes_resource"] = self.kubernetes_resource.model_dump()
        if self.kubernetes_released is not None:
            result["kubernetes_released"] = self.kubernetes_released
        if self.error_tail:
            result["error_tail"] = self.error_tail
        if self.kubernetes_diagnostics:
            result["kubernetes_diagnostics"] = self.kubernetes_diagnostics
        if self.kubernetes_pod_snapshot is not None:
            result["kubernetes_pod_snapshot"] = self.kubernetes_pod_snapshot
        if self.kubernetes_pod_receipt is not None:
            result["kubernetes_pod_receipt"] = self.kubernetes_pod_receipt
        text = json.dumps(result, separators=(",", ":"), default=str)
        return [TextContent(text=text)]


class _RunTrainingExecutor(ToolExecutor[RunTrainingAction, TrainingResultObservation]):
    def __init__(
        self,
        training: TrainingRuntime,
        monitor_store: MonitorStore,
        assignment_guard: TrainingAssignmentGuard,
    ):
        self.training = training
        self.monitor_store = monitor_store
        self.assignment_guard = assignment_guard
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._interrupt_generation = 0

    def __call__(
        self,
        action: RunTrainingAction,
        conversation: LocalConversation | None = None,
    ) -> TrainingResultObservation:
        if conversation is None:
            raise ValueError("run_training requires its student conversation")
        # Modified tracked files refuse the launch before anything else is
        # checked; untracked lane output is named in the record and stored in a
        # snapshot commit beside HEAD once the conversation may launch.
        require_tracked_changes_committed(self.training.workspace)
        self.assignment_guard.require_current(conversation.id)
        worktree = snapshot_training_worktree(self.training.workspace)
        with self._lock:
            interrupt_generation = self._interrupt_generation
        result = self.training.run_training(action.spec, worktree=worktree)
        with self._lock:
            self._in_flight.add(result.training_id)
            interrupted = interrupt_generation != self._interrupt_generation
        try:
            if interrupted:
                self.training.cancel_training(result.training_id)
            self.monitor_store.register(
                TrainingMonitorSpec(
                    training_id=result.training_id,
                    conversation_id=conversation.id,
                )
            )
            return TrainingResultObservation.from_result(result, conversation)
        finally:
            with self._lock:
                self._in_flight.discard(result.training_id)

    def close(self) -> None:
        return

    def interrupt(self) -> None:
        with self._lock:
            self._interrupt_generation += 1
            training_ids = tuple(self._in_flight)
        for training_id in training_ids:
            self.training.cancel_training(training_id)


class _GetTrainingStatusExecutor(
    ToolExecutor[GetTrainingStatusAction, TrainingResultObservation]
):
    def __init__(
        self,
        training: TrainingRuntime,
        monitor_store: MonitorStore | None = None,
    ):
        self.training = training
        self.monitor_store = monitor_store
        self._changed = threading.Condition()
        self._interrupt_generation = 0
        # When each still-running run was last reported, for pacing repeats.
        self._reported_running: dict[str, float] = {}

    def __call__(
        self,
        action: GetTrainingStatusAction,
        conversation: LocalConversation | None = None,
    ) -> TrainingResultObservation:
        started = time.monotonic()
        deadline = started + action.wait_seconds
        with self._changed:
            generation = self._interrupt_generation
            reported = self._reported_running.get(action.training_id)
        # A repeat check on a run reported running within the last minute waits
        # out that minute whatever wait_seconds says, so a short wait in a loop
        # cannot check faster than once a minute.
        paced = reported is not None and reported + STATUS_REPEAT_SECONDS > deadline
        if paced:
            deadline = reported + STATUS_REPEAT_SECONDS
        result = self.training.get_training_status(action.training_id)
        stalled_at_start = result.log_stalled_since
        interrupted = False
        # The wait ends with the run, with a change in its log-stall state, at
        # the deadline, or when the conversation is interrupted.
        while (
            result.state is TrainingState.RUNNING
            and result.log_stalled_since == stalled_at_start
            and (remaining := deadline - time.monotonic()) > 0
        ):
            with self._changed:
                interrupted = self._changed.wait_for(
                    lambda: self._interrupt_generation != generation,
                    timeout=min(_STATUS_POLL_SECONDS, remaining),
                )
            if interrupted:
                break
            result = self.training.get_training_status(action.training_id)
        running = result.state is TrainingState.RUNNING
        with self._changed:
            if running:
                self._reported_running[action.training_id] = time.monotonic()
            else:
                self._reported_running.pop(action.training_id, None)
            interrupted = interrupted or self._interrupt_generation != generation
        if (
            not running
            and not interrupted
            and self.monitor_store is not None
            and conversation is not None
        ):
            self.monitor_store.complete(
                action.training_id,
                state=result.state,
                exit_code=result.exit_code,
                delivered_to=conversation.id,
            )
        observation = TrainingResultObservation.from_result(result, conversation)
        if running:
            stalled = (
                result.log_stalled_since is not None
                and result.log_stalled_since != stalled_at_start
            )
            observation = observation.model_copy(
                update={
                    "status_note": _running_status_note(
                        time.monotonic() - started, paced=paced, stalled=stalled
                    )
                }
            )
        return observation

    def interrupt(self) -> None:
        with self._changed:
            self._interrupt_generation += 1
            self._changed.notify_all()


def _running_status_note(waited: float, *, paced: bool, stalled: bool) -> str:
    note = f"Still running after {waited:.0f} s." if waited >= 1 else "Still running."
    if stalled:
        note += (
            " Its log stopped growing during the wait; see log_stalled_since "
            "and last_log_line."
        )
    note += (
        " Senpai resumes this conversation as soon as the run ends or, for a run "
        "in this pod, its log stalls, so finish the turn instead of calling again. "
        "To wait inside this turn, call get_training_status with wait_seconds "
        f"(up to {MAX_STATUS_WAIT_SECONDS})."
    )
    if paced:
        note = (
            "This repeat call waited because the same run was reported running "
            f"less than {STATUS_REPEAT_SECONDS} s ago; it returns the latest "
            "record. " + note
        )
    return note


class _CancelTrainingExecutor(
    ToolExecutor[CancelTrainingAction, TrainingResultObservation]
):
    def __init__(self, training: TrainingRuntime, store: MonitorStore):
        self.training = training
        self.store = store

    def __call__(
        self,
        action: CancelTrainingAction,
        conversation: LocalConversation | None = None,
    ) -> TrainingResultObservation:
        if conversation is None:
            raise ValueError("cancel_training requires its student conversation")
        monitor = self.store.spec(action.training_id)
        if monitor.conversation_id != conversation.id:
            raise PermissionError(
                "training belongs to a different student conversation"
            )
        result = self.training.cancel_training(action.training_id)
        if result.state is TrainingState.RUNNING:
            raise RuntimeError(
                "cancel_training did not reach a terminal state; "
                "the training monitor remains active"
            )
        self.store.complete(
            action.training_id,
            state=result.state,
            exit_code=result.exit_code,
            delivered_to=conversation.id,
        )
        return TrainingResultObservation.from_result(result, conversation)


class RunTrainingTool(ToolDefinition[RunTrainingAction, TrainingResultObservation]):
    @classmethod
    def create(
        cls,
        training: TrainingRuntime,
        monitor_store: MonitorStore,
        assignment_guard: TrainingAssignmentGuard,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Start one supervised training process without blocking and "
                    "automatically monitor its terminal state for this conversation. "
                    "Tracked files must be committed; untracked files such as results "
                    "or scratch scripts (ignored paths excepted) are allowed, named in "
                    "the result and stored in a worktree snapshot commit beside HEAD. "
                    "A remote worker runs from HEAD without them. "
                    "spec.expected_exit_codes declares the exit codes that complete "
                    "the run as designed, such as [0, 3] for a gate that exits 3 on a "
                    "failed check; other codes record the run as failed. It applies "
                    "to runs supervised in this pod; a remote launch refuses it, so "
                    "wrap such a command to exit 0 on its designed code. "
                    "Only the current assignment revision conversation may launch. "
                    "Use monitor_training only to add metric gates or staleness "
                    "policy; use get_training_status for a bounded check or, with "
                    "wait_seconds, a bounded wait for the run to end."
                ),
                action_type=RunTrainingAction,
                observation_type=TrainingResultObservation,
                annotations=ToolAnnotations(
                    title="Run training",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=False,
                    openWorldHint=False,
                ),
                executor=_RunTrainingExecutor(training, monitor_store, assignment_guard),
            )
        ]


class GetTrainingStatusTool(
    ToolDefinition[GetTrainingStatusAction, TrainingResultObservation]
):
    @classmethod
    def create(
        cls,
        training: TrainingRuntime,
        monitor_store: MonitorStore | None = None,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Read the latest persisted record of one supervised training run. "
                    f"With wait_seconds (up to {MAX_STATUS_WAIT_SECONDS}), wait inside "
                    "this call until the run reaches a terminal state or, for a run in "
                    "this pod, its log stalls, then return the record. Finishing the "
                    "turn is the fast path: Senpai resumes this conversation on the "
                    "same events. A repeat call on a run reported running less than "
                    f"{STATUS_REPEAT_SECONDS} s ago waits out the remainder."
                ),
                action_type=GetTrainingStatusAction,
                observation_type=TrainingResultObservation,
                annotations=ToolAnnotations(
                    title="Get training status",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
                executor=_GetTrainingStatusExecutor(training, monitor_store),
            )
        ]


class CancelTrainingTool(
    ToolDefinition[CancelTrainingAction, TrainingResultObservation]
):
    @classmethod
    def create(
        cls,
        training: TrainingRuntime,
        monitor_store: MonitorStore,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Cancel one supervised training process, wait for its durable "
                    "terminal state, and retire its monitor. Use this after a stop "
                    "condition or hard monitor signal instead of killing processes "
                    "through the terminal."
                ),
                action_type=CancelTrainingAction,
                observation_type=TrainingResultObservation,
                annotations=ToolAnnotations(
                    title="Cancel training",
                    readOnlyHint=False,
                    destructiveHint=True,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
                executor=_CancelTrainingExecutor(training, monitor_store),
            )
        ]


class _MonitorTrainingExecutor(
    ToolExecutor[MonitorTrainingAction, MonitorTrainingObservation]
):
    def __init__(self, training: TrainingRuntime, store: MonitorStore):
        self.training = training
        self.store = store

    def __call__(
        self,
        action: MonitorTrainingAction,
        conversation: LocalConversation | None = None,
    ) -> MonitorTrainingObservation:
        if conversation is None:
            raise ValueError("monitor_training requires its student conversation")
        result = self.training.get_training_status(action.training_id)
        monitor = self.store.spec(action.training_id)
        if monitor.conversation_id != conversation.id:
            raise PermissionError(
                "training belongs to a different student conversation"
            )
        if result.state is not TrainingState.RUNNING:
            return MonitorTrainingObservation(
                training_id=action.training_id,
                conversation_id=str(conversation.id),
                status="terminal",
            )
        spec = TrainingMonitorSpec(
            training_id=action.training_id,
            conversation_id=conversation.id,
            metric=action.metric,
            direction=action.direction,
            gates=action.gates,
            poll_interval_seconds=action.poll_interval_seconds,
            stale_after_seconds=action.stale_after_seconds,
        )
        self.store.register(spec)
        return MonitorTrainingObservation(
            training_id=spec.training_id,
            conversation_id=str(spec.conversation_id),
            status="monitoring"
            if any(active.training_id == spec.training_id for active in self.store.active())
            else "terminal",
        )

    def close(self) -> None:
        return


class MonitorTrainingTool(
    ToolDefinition[MonitorTrainingAction, MonitorTrainingObservation]
):
    @classmethod
    def create(
        cls,
        training: TrainingRuntime,
        monitor_store: MonitorStore,
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Upgrade one training process's automatic terminal monitor "
                    "without model polling. Specify an optional W&B metric, "
                    "direction, threshold/change gates, and stale timeout. Senpai "
                    "resumes this same student conversation when the policy emits "
                    "a signal."
                ),
                action_type=MonitorTrainingAction,
                observation_type=MonitorTrainingObservation,
                annotations=ToolAnnotations(
                    title="Monitor training",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
                executor=_MonitorTrainingExecutor(training, monitor_store),
            )
        ]


class TrainingToolSet(ToolDefinition[RunTrainingAction, TrainingResultObservation]):
    """Create the training tools around one process supervisor."""

    @classmethod
    def create(
        cls,
        conv_state: object,
        *,
        state_dir: str | Path,
    ) -> Sequence[ToolDefinition]:
        training, monitor_store = training_runtime(
            Path(conv_state.workspace.working_dir),
            Path(state_dir),
        )
        return (
            *RunTrainingTool.create(
                training=training,
                monitor_store=monitor_store,
                assignment_guard=TrainingAssignmentGuard(
                    Path(state_dir).parent / "student-conversations.json",
                    os.environ.get("STUDENT_NAME", ""),
                ),
            ),
            *GetTrainingStatusTool.create(
                training=training,
                monitor_store=monitor_store,
            ),
            *CancelTrainingTool.create(
                training=training,
                monitor_store=monitor_store,
            ),
            *MonitorTrainingTool.create(
                training=training,
                monitor_store=monitor_store,
            ),
        )


class TargetTerminalExecutor(TerminalExecutor):
    """Set pager defaults and restore target Python after each shell starts."""

    def __init__(
        self,
        *,
        working_dir: str,
        no_change_timeout_seconds: int,
        full_output_save_dir: str | None,
    ):
        self._target_sessions: WeakSet[TerminalSession] = WeakSet()
        super().__init__(
            working_dir=working_dir,
            no_change_timeout_seconds=no_change_timeout_seconds,
            full_output_save_dir=full_output_save_dir,
            env={**target_python_environment(), "GIT_PAGER": "cat", "PAGER": "cat"},
        )

    def _export_envs(
        self,
        action: TerminalAction,
        conversation: LocalConversation | None = None,
        session: TerminalSession | None = None,
    ) -> None:
        # This pinned SDK hook runs after pooled checkout and session reset.
        if self._env and action.command.strip() and not action.is_input:
            target = session or self.session
            if target not in self._target_sessions:
                exports = self._build_env_exports(
                    {key: value for key, value in self._env.items() if key != "PATH"},
                    target,
                )
                command = exports
                if target_env := self._env.get("VIRTUAL_ENV"):
                    target_bin = self._bash_quote(f"{target_env}/bin")
                    command = (
                        "unset PYTHONSAFEPATH && "
                        f'{exports} && export PATH={target_bin}:"$PATH"'
                    )
                result = target.execute(TerminalAction(
                    command=command,
                    timeout=10,
                ))
                if result.is_error or result.exit_code != 0:
                    raise ValueError(
                        "Terminal environment setup failed "
                        f"(exit code {result.exit_code})."
                    )
                self._target_sessions.add(target)
        super()._export_envs(action, conversation, session)


class SenpaiTerminalExecutor(ToolExecutor[TerminalAction, TerminalObservation]):
    """Fail-closed policy wrapper around the native terminal executor."""

    def __init__(
        self,
        delegate: ToolExecutor[TerminalAction, TerminalObservation],
        *,
        role: str,
        workspace: Path,
        child: bool = False,
        foreground_timeout_seconds: int = 600,
    ):
        if foreground_timeout_seconds <= 0:
            raise ValueError("terminal foreground timeout must be positive")
        self.delegate = delegate
        self.role = role
        self.child = child
        self.workspace = Path(workspace)
        self.foreground_timeout_seconds = foreground_timeout_seconds

    @property
    def is_pooled(self) -> bool:
        return bool(getattr(self.delegate, "is_pooled", False))

    def __call__(
        self,
        action: TerminalAction,
        conversation: LocalConversation | None = None,
    ) -> TerminalObservation:
        try:
            from senpai_agent.hooks import terminal_policy

            decision = terminal_policy(
                action.command,
                self.role,
                self.workspace,
                child=self.child,
            )
            if not decision.allowed:
                reason = decision.reason or "No policy reason was provided."
                return _terminal_denial(action, reason)
        except Exception as error:  # noqa: BLE001
            return _terminal_denial(
                action,
                (f"Policy evaluation failed closed ({type(error).__name__})."),
            )
        if (
            action.timeout is not None
            and action.timeout > self.foreground_timeout_seconds
        ):
            action = action.model_copy(
                update={"timeout": float(self.foreground_timeout_seconds)}
            )
        return self.delegate(action, conversation)

    def close(self) -> None:
        self.delegate.close()

    def interrupt(self) -> None:
        self.delegate.interrupt()


def _terminal_denial(
    action: TerminalAction,
    reason: str,
) -> TerminalObservation:
    return TerminalObservation.from_text(
        text=f"Terminal command denied by Senpai policy: {reason}",
        is_error=True,
        command=action.command,
        exit_code=None,
    )


class SenpaiTerminalTool(ToolDefinition[TerminalAction, TerminalObservation]):
    """Create the native terminal behind Senpai's fail-closed policy."""

    @classmethod
    def create(
        cls,
        conv_state: object,
        *,
        role: str | None = None,
        child: bool = False,
    ) -> Sequence[ToolDefinition]:
        role = role or os.environ.get("SENPAI_ROLE")
        if role not in {"advisor", "student"}:
            raise ValueError("role must be advisor or student")
        try:
            no_change_timeout = int(
                os.environ.get("SENPAI_TERMINAL_NO_CHANGE_TIMEOUT_SECONDS", "600")
            )
            foreground_timeout = int(
                os.environ.get("SENPAI_TERMINAL_FOREGROUND_TIMEOUT_SECONDS", "600")
            )
        except ValueError as error:
            raise RuntimeError(
                "Senpai terminal timeout settings must be integers"
            ) from error
        if min(no_change_timeout, foreground_timeout) <= 0:
            raise RuntimeError("Senpai terminal timeout settings must be positive")
        native = TerminalTool.create(
            conv_state,
            executor=TargetTerminalExecutor(
                working_dir=conv_state.workspace.working_dir,
                no_change_timeout_seconds=no_change_timeout,
                full_output_save_dir=conv_state.env_observation_persistence_dir,
            ),
        )[0]
        if native.executor is None:
            raise RuntimeError("native terminal tool has no executor")
        return [
            native.set_executor(
                SenpaiTerminalExecutor(
                    native.executor,
                    role=role,
                    workspace=Path(conv_state.workspace.working_dir),
                    child=child,
                    foreground_timeout_seconds=foreground_timeout,
                )
            )
        ]


_TOOLS_REGISTERED = False


def register_senpai_tools() -> None:
    """Register Senpai's serializable OpenHands tool factories once per process."""

    global _TOOLS_REGISTERED
    if _TOOLS_REGISTERED:
        return
    # Every tool explains a call that fails validation with the failing field,
    # its schema and a valid example; the SDK's file editor is re-registered
    # under its own name so the same holds for it. The SDK registers the
    # editor when openhands.tools.file_editor is imported, which this module's
    # top-level FileEditorTool import guarantees happens first, so the
    # explaining class is the one the registry resolves.
    registrations = (
        ("senpai_training", TrainingToolSet),
        ("get_cluster_capacity", ClusterCapacityTool),
        ("update_research_state", UpdateResearchStateTool),
        ("senpai_github", GitHubWorkflowToolSet),
        ("spawn_agents", SpawnAgentsTool),
        ("await_agents", AwaitAgentsTool),
        ("agent_status", AgentStatusTool),
        ("cancel_agents", CancelAgentsTool),
        ("delegate_agent", DelegateAgentTool),
        ("browser_tool_set", LoadBrowserTool),
        ("load_browser", LoadBrowserTool),
        ("task_tracker", SenpaiTaskTrackerTool),
        ("senpai_terminal", SenpaiTerminalTool),
        ("senpai_exa", ExaSearchTool),
        (FileEditorTool.name, FileEditorTool),
    )
    for name, tool_class in registrations:
        register_tool(name, explaining_validation_errors(tool_class))
    _TOOLS_REGISTERED = True
