import array
import fcntl
import math
import os
import re
import select
import signal
import subprocess
import termios
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Literal

import psutil
from pydantic import BaseModel, ConfigDict, Field, field_validator

from senpai_agent.worktree_snapshot import NAMED_PATHS, WorktreeSnapshot
from senpai_agent.processes import signal_process_group, terminate_process_group

# W&B prints a run's page as <host>/<entity>/<project>/runs/<id>, on wandb.ai
# or a self-hosted instance, so only the path shape is checked; GitHub Actions
# pages also end in /runs/<number>, so the project segment must not be
# "actions". W&B also names the run's local directory
# wandb/run-<date>_<time>-<id>. A redaction marker can truncate an ID, even
# when only its '<' has been read.
_WANDB_RUN_PREFIX_BYTES = (
    rb"(?:https?://[^\s/]+(?:/[^\s/]+)*?/[^\s/]+/(?!actions/)[^\s/]+/runs/"
    rb"|wandb/(?:offline-)?run-[0-9]{8}_[0-9]{6}-)"
)
_WANDB_RUN_URL_BYTES = re.compile(
    _WANDB_RUN_PREFIX_BYTES + rb"([A-Za-z0-9_-]+)(?![A-Za-z0-9_<-])"
)
_WANDB_COMPLETE_RUN_URL_BYTES = re.compile(
    _WANDB_RUN_PREFIX_BYTES + rb"([A-Za-z0-9_-]+)(?=[^A-Za-z0-9_<-])"
)
_LOG_READ_BYTES = 64 * 1024
_WANDB_SCAN_OVERLAP_BYTES = 4096
_ERROR_TAIL_BYTES = 8192
_LAST_LINE_CHARS = 300
# How stale a running record's elapsed time can be when its supervisor dies.
_RUNNING_RECORD_REFRESH_SECONDS = 30


TARGET_PYTHON_ENV = "SENPAI_TARGET_PYTHON_ENV"
# How long a run's log may stop growing before its record flags a stall. A
# paired A/B or null measurement session prints nothing for ten to twenty
# minutes, so the default is half an hour; a launch sets its own value.
LOG_STALL_ENV = "SENPAI_TRAINING_LOG_STALL_SECONDS"
DEFAULT_LOG_STALL_SECONDS = 1800.0


def log_stall_seconds(environment: Mapping[str, str] = os.environ) -> float:
    """Read the watchdog interval after which a quiet log is reported."""

    value = environment.get(LOG_STALL_ENV, "").strip()
    try:
        seconds = float(value) if value else DEFAULT_LOG_STALL_SECONDS
    except ValueError as error:
        raise RuntimeError(f"{LOG_STALL_ENV} must be a number of seconds") from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise RuntimeError(f"{LOG_STALL_ENV} must be a positive number of seconds")
    return seconds


def target_python_environment(
    environment: Mapping[str, str] = os.environ,
) -> dict[str, str]:
    """Point interpreter, PATH, and uv project commands at the target venv."""

    target_env = environment.get(TARGET_PYTHON_ENV, "").strip()
    if not target_env:
        return {}
    return {
        "PATH": f"{target_env}/bin:{environment['PATH']}",
        "UV_PROJECT_ENVIRONMENT": target_env,
        "UV_PYTHON": f"{target_env}/bin/python",
        "VIRTUAL_ENV": target_env,
    }


def _mask_output_chunk(data: bytes, secret: bytes) -> tuple[bytes, bytes]:
    """Emit complete bytes while retaining a possible split secret prefix."""
    if not secret:
        return data, b""
    pieces = []
    start = 0
    while (match := data.find(secret, start)) >= 0:
        pieces.extend((data[start:match], b"<secret-hidden>"))
        start = match + len(secret)
    tail = data[start:]
    overlap = next(
        (
            size
            for size in range(min(len(tail), len(secret) - 1), 0, -1)
            if tail.endswith(secret[:size])
        ),
        0,
    )
    pieces.append(tail[:-overlap] if overlap else tail)
    return b"".join(pieces), tail[-overlap:] if overlap else b""


def record_training_output(
    stream: BinaryIO, log_path: Path, stop: threading.Event, secret: bytes,
) -> None:
    """Mask output before persistence, draining only queued bytes when stopped."""
    pending = b""
    remaining = None
    with stream, log_path.open("wb") as log:
        os.set_blocking(stream.fileno(), False)
        poller = select.poll()
        poller.register(stream, select.POLLIN)
        while True:
            if remaining is None and stop.is_set():
                # Drain the queued backlog, without allowing escaped
                # descendants to extend the training lifecycle.
                queued = array.array("i", [0])
                fcntl.ioctl(stream.fileno(), termios.FIONREAD, queued, True)
                remaining = queued[0]
            if remaining == 0:
                break
            try:
                chunk = os.read(
                    stream.fileno(),
                    _LOG_READ_BYTES
                    if remaining is None
                    else min(_LOG_READ_BYTES, remaining),
                )
            except BlockingIOError:
                poller.poll(50)
                continue
            if not chunk:
                break
            if remaining is not None:
                remaining -= len(chunk)
            sanitized, pending = _mask_output_chunk(pending + chunk, secret)
            log.write(sanitized)
            log.flush()
        if pending:
            log.write(b"<secret-hidden>")


def _read_tail(path: Path, size: int) -> str:
    with path.open("rb") as file:
        file.seek(max(0, os.fstat(file.fileno()).st_size - size))
        return file.read().decode(errors="ignore")


def _last_log_line(tail: bytes) -> str:
    for line in reversed(tail.decode(errors="ignore").splitlines()):
        if line.strip():
            return line.strip()[-_LAST_LINE_CHARS:]
    return ""


class TrainingState(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class KubernetesTrainingSpec(BaseModel):
    """Identity of the Kubernetes workload created by ``argv``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["Job", "MPIJob"]
    name: str = Field(pattern=r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")
    namespace: str = Field(
        default="default",
        pattern=r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$",
    )
    wandb_run_id: str = Field(min_length=1)


class KubernetesResourceRef(BaseModel):
    """Durable identity and verified shape of one remote training workload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["Job", "MPIJob"]
    name: str
    namespace: str
    uid: str
    nodes: int = Field(gt=0)
    gpus_per_node: int = Field(gt=0)


# Each controller builds its tool schema once, using its launch policy.
AUTONOMOUS_TRAINING = os.environ.get("SENPAI_AUTONOMOUS_TRAINING") == "1"
if AUTONOMOUS_TRAINING and (
    os.environ.get("SENPAI_TRAINING_IMAGE")
    or int(os.environ.get("NODES_PER_STUDENT", "1")) != 1
):
    raise RuntimeError("Autonomous training requires local single-node execution")


class TrainingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    argv: tuple[str, ...] = Field(min_length=1)
    cwd: Path
    if AUTONOMOUS_TRAINING:
        timeout_seconds: int | None = Field(
            default=None,
            gt=0,
            description="Omit this field. This launch ignores legacy timeout values.",
        )
    else:
        timeout_seconds: int = Field(gt=0)
    expected_exit_codes: tuple[int, ...] = Field(
        default=(0,),
        min_length=1,
        description=(
            "Exit codes that mean the process completed as designed, for example "
            "[0, 3] for a gate that exits 3 when its check fails. Any other code "
            "records the run as failed. Applies to runs supervised in this pod."
        ),
    )

    @field_validator("expected_exit_codes")
    @classmethod
    def _designed_exit_codes(cls, codes: tuple[int, ...]) -> tuple[int, ...]:
        # A clean exit is always a completed run, and a signal never is.
        if 0 not in codes or any(not 0 <= code <= 255 for code in codes):
            raise ValueError("expected_exit_codes must include 0 and lie within 0..255")
        return codes


class TrainingResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    training_id: str
    state: TrainingState
    pid: int | None = Field(default=None, gt=0)
    process_group_id: int | None = Field(default=None, gt=0)
    process_start_time: float | None = Field(default=None, gt=0)
    exit_code: int | None
    # Exit codes the launch declared as completing the run as designed.
    expected_exit_codes: tuple[int, ...] = (0,)
    elapsed_seconds: float
    log_path: str
    wandb_run_ids: tuple[str, ...] = ()
    error_tail: str = ""
    # Epoch seconds of the log's last growth, set only while a running run's
    # log has stopped growing for the supervisor's stall interval.
    log_stalled_since: float | None = Field(default=None, gt=0)
    last_log_line: str = ""
    started_at: float | None = Field(default=None, gt=0)
    deadline_at: float | None = Field(default=None, gt=0)
    kubernetes_spec: KubernetesTrainingSpec | None = None
    kubernetes_resource: KubernetesResourceRef | None = None
    kubernetes_released: bool | None = None
    kubernetes_diagnostics: str = ""
    kubernetes_pod_snapshot: dict | None = None
    kubernetes_pod_receipt: dict | None = None
    source_snapshot: str | None = None
    source_commit: str | None = None
    # Commit of HEAD plus the untracked files present at launch, kept under
    # refs/senpai/snapshots/<sha> in the assignment worktree; None when the
    # worktree held no untracked files.
    worktree_snapshot: str | None = None
    # The first NAMED_PATHS untracked paths and how many there were; the
    # snapshot commit's message holds them all.
    untracked_paths: tuple[str, ...] = ()
    untracked_count: int = 0


def training_result_paths(state_dir: Path) -> Iterator[Path]:
    """Yield only process records owned by the training supervisor."""

    for path in state_dir.glob("*.json"):
        try:
            training_id = uuid.UUID(path.stem)
        except ValueError:
            continue
        if path.name == f"{training_id}.json":
            yield path


@dataclass
class _ActiveTraining:
    process: subprocess.Popen[bytes]
    process_group_id: int
    process_start_time: float
    started: float
    deadline: float
    log_path: Path
    worktree: dict[str, object]
    expected_exit_codes: tuple[int, ...] = (0,)
    cancelled: bool = False
    thread: threading.Thread | None = None
    output_thread: threading.Thread | None = None
    output_stop: threading.Event = field(default_factory=threading.Event)
    output_error: str | None = None


def worktree_record_fields(worktree: WorktreeSnapshot | None) -> dict[str, object]:
    """Return the result fields that name what the worktree held at launch."""

    if worktree is None:
        return {}
    return {
        "source_commit": worktree.head_sha,
        "worktree_snapshot": worktree.snapshot_sha,
        "untracked_paths": worktree.untracked_paths[:NAMED_PATHS],
        "untracked_count": len(worktree.untracked_paths),
    }


class TrainingSupervisor:
    def __init__(
        self,
        *,
        workspace: Path,
        state_dir: Path,
        terminate_grace_seconds: float = 10,
        log_stall_seconds: float = DEFAULT_LOG_STALL_SECONDS,
    ):
        if log_stall_seconds <= 0:
            raise ValueError("log_stall_seconds must be positive")
        self.workspace = workspace.resolve()
        self.state_dir = state_dir.resolve()
        self.terminate_grace_seconds = terminate_grace_seconds
        self.log_stall_seconds = log_stall_seconds
        self._lock = threading.Lock()
        self._active: dict[str, _ActiveTraining] = {}
        # Set whenever a run's record changes in a way the student should hear
        # about now. The controller waits on it instead of sleeping through its
        # poll interval, and clears it before each poll.
        self.wake = threading.Event()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._recover_orphaned_runs()

    def _recover_orphaned_runs(self) -> None:
        for path in training_result_paths(self.state_dir):
            result = TrainingResult.model_validate_json(path.read_text())
            if result.state is not TrainingState.RUNNING:
                continue
            if self._terminate_recovered_process(result):
                assert result.process_start_time is not None
                state = TrainingState.CANCELLED
                elapsed_seconds = time.time() - result.process_start_time
                note = (
                    "Training was still running after its supervisor "
                    "restarted, so recovery stopped it."
                )
            else:
                # The run ended with its supervisor, usually in a container
                # restart. Its exit status died with it; its last refreshed
                # record says how long it had been running.
                state = TrainingState.FAILED
                elapsed_seconds = result.elapsed_seconds
                note = (
                    "Training stopped when its supervisor restarted. It was "
                    f"last recorded running {elapsed_seconds:.0f} s after it "
                    "started; its exit status is unknown and no signal was sent."
                )
            try:
                log_tail = _read_tail(Path(result.log_path), _ERROR_TAIL_BYTES).rstrip()
            except OSError:
                # A lost log must not keep the supervisor from starting.
                log_tail = ""
            self._write_result(
                result.model_copy(
                    update={
                        "state": state,
                        "elapsed_seconds": elapsed_seconds,
                        "error_tail": f"{log_tail}\n{note}" if log_tail else note,
                    }
                )
            )

    def run_training(
        self,
        spec: TrainingSpec,
        *,
        worktree: WorktreeSnapshot | None = None,
    ) -> TrainingResult:
        if isinstance(spec.argv, str) or not spec.argv:
            raise ValueError("argv must be a non-empty sequence, not a shell string")
        cwd = Path(spec.cwd).resolve()
        if cwd != self.workspace and not cwd.is_relative_to(self.workspace):
            raise ValueError("training cwd must be inside the assignment workspace")

        training_id = str(uuid.uuid4())
        worktree_fields = worktree_record_fields(worktree)
        log_path = self.state_dir / f"{training_id}.log"
        started = time.monotonic()
        deadline = math.inf if AUTONOMOUS_TRAINING else started + spec.timeout_seconds
        log_path.touch()
        environment = dict(os.environ)
        environment.pop("WANDB_SERVICE", None)
        environment.pop("PYTHONSAFEPATH", None)
        environment.update(target_python_environment(environment))
        process = subprocess.Popen(
            list(spec.argv),
            cwd=cwd,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=False,
            start_new_session=True,
        )
        process_start_time = psutil.Process(process.pid).create_time()
        process_group_id = process.pid

        result = TrainingResult(
            training_id=training_id,
            state=TrainingState.RUNNING,
            pid=process.pid,
            process_group_id=process_group_id,
            process_start_time=process_start_time,
            exit_code=None,
            expected_exit_codes=spec.expected_exit_codes,
            elapsed_seconds=0,
            log_path=str(log_path),
            **worktree_fields,
        )
        self._write_result(result)
        active = _ActiveTraining(
            process=process,
            process_group_id=process_group_id,
            process_start_time=process_start_time,
            started=started,
            deadline=deadline,
            log_path=log_path,
            worktree=worktree_fields,
            expected_exit_codes=spec.expected_exit_codes,
        )
        thread = threading.Thread(
            target=self._monitor,
            args=(training_id,),
            name=f"senpai-training-{training_id}",
        )
        active.thread = thread
        active.output_thread = threading.Thread(
            target=self._record_output,
            args=(active, environment.get("WANDB_API_KEY", "").encode()),
            name=f"senpai-training-output-{training_id}",
        )
        with self._lock:
            self._active[training_id] = active
            try:
                active.output_thread.start()
                thread.start()
            except Exception as error:
                self._active.pop(training_id)
                self._terminate_process_group(process, process_group_id)
                active.output_stop.set()
                if active.output_thread.ident is not None:
                    active.output_thread.join()
                else:
                    assert process.stdout is not None
                    process.stdout.close()
                self._write_result(result.model_copy(update={
                    "state": TrainingState.FAILED,
                    "exit_code": process.returncode,
                    "elapsed_seconds": time.monotonic() - started,
                    "error_tail": (
                        "Training supervision failed to start "
                        f"({type(error).__name__})."
                    ),
                }))
                raise
        return result

    def get_training_status(self, training_id: str) -> TrainingResult:
        path = self.state_dir / f"{uuid.UUID(training_id)}.json"
        result = TrainingResult.model_validate_json(path.read_text())
        with self._lock:
            active = self._active.get(training_id)
            if active is not None and result.state is TrainingState.RUNNING:
                result = result.model_copy(
                    update={"elapsed_seconds": time.monotonic() - active.started}
                )
        return result

    def cancel_training(self, training_id: str) -> TrainingResult:
        """Cancel one supervised run and wait for its terminal state."""

        result = self.get_training_status(training_id)
        if result.state is not TrainingState.RUNNING:
            return result

        with self._lock:
            active = self._active.get(training_id)
            if active is not None:
                active.cancelled = True
                thread = active.thread
            else:
                thread = None
        if thread is not None:
            thread.join()
        return self.get_training_status(training_id)

    def _record_output(self, active: _ActiveTraining, secret: bytes) -> None:
        assert active.process.stdout is not None
        try:
            record_training_output(
                active.process.stdout, active.log_path, active.output_stop, secret,
            )
        except Exception as error:  # noqa: BLE001 - thread failures must fail the run
            active.output_error = (
                f"Training output capture failed ({type(error).__name__})."
            )

    def _monitor(self, training_id: str) -> None:
        with self._lock:
            active = self._active[training_id]
        run_ids: dict[str, None] = {}
        published_run_ids: tuple[str, ...] = ()
        published_at = active.started
        published_stalled_since: float | None = None
        last_growth_at = active.started
        last_growth_epoch = time.time()
        error_tail = b""
        scan_overlap = b""
        deadline = active.deadline
        terminate_at = max(
            active.started,
            deadline - self.terminate_grace_seconds,
        )

        def remaining_grace() -> float:
            return min(
                self.terminate_grace_seconds,
                max(0.0, deadline - time.monotonic()),
            )

        with active.log_path.open("rb") as log:
            while True:
                consumed = log.tell()
                error_tail, scan_overlap = self._consume_log(
                    log,
                    error_tail,
                    scan_overlap,
                    run_ids,
                )
                now = time.monotonic()
                if log.tell() != consumed:
                    last_growth_at = now
                    last_growth_epoch = time.time()
                # Watchdog: a log that has stopped growing is reported with its
                # last line, so a hung process is named instead of guessed at.
                stalled_since = (
                    last_growth_epoch
                    if now - last_growth_at >= self.log_stall_seconds
                    else None
                )
                discovered_run_ids = tuple(run_ids)
                if (
                    discovered_run_ids != published_run_ids
                    or stalled_since != published_stalled_since
                    or now - published_at >= _RUNNING_RECORD_REFRESH_SECONDS
                ):
                    self._write_result(
                        TrainingResult(
                            training_id=training_id,
                            state=TrainingState.RUNNING,
                            pid=active.process.pid,
                            process_group_id=active.process_group_id,
                            process_start_time=active.process_start_time,
                            exit_code=None,
                            expected_exit_codes=active.expected_exit_codes,
                            elapsed_seconds=now - active.started,
                            log_path=str(active.log_path),
                            wandb_run_ids=discovered_run_ids,
                            log_stalled_since=stalled_since,
                            last_log_line=_last_log_line(error_tail),
                            **active.worktree,
                        )
                    )
                    if stalled_since is not None and stalled_since != published_stalled_since:
                        self.wake.set()
                    published_run_ids = discovered_run_ids
                    published_stalled_since = stalled_since
                    published_at = now
                if active.cancelled or active.output_error is not None:
                    state = (
                        TrainingState.CANCELLED
                        if active.cancelled
                        else TrainingState.FAILED
                    )
                    self._terminate_process_group(
                        active.process,
                        active.process_group_id,
                        grace_seconds=remaining_grace(),
                    )
                    exit_code = active.process.returncode
                    break
                exit_code = active.process.poll()
                if exit_code is not None:
                    state = (
                        TrainingState.CANCELLED
                        if active.cancelled
                        else (
                            TrainingState.FINISHED
                            if exit_code in active.expected_exit_codes
                            else TrainingState.FAILED
                        )
                    )
                    self._terminate_process_group(
                        active.process,
                        active.process_group_id,
                        grace_seconds=remaining_grace(),
                    )
                    break
                if time.monotonic() >= terminate_at:
                    state = TrainingState.TIMED_OUT
                    self._terminate_process_group(
                        active.process,
                        active.process_group_id,
                        grace_seconds=remaining_grace(),
                    )
                    exit_code = active.process.returncode
                    break
                time.sleep(0.05)
            active.output_stop.set()
            assert active.output_thread is not None
            active.output_thread.join()
            error_tail, scan_overlap = self._consume_log(
                log,
                error_tail,
                scan_overlap,
                run_ids,
            )
            while log.peek(1):
                error_tail, scan_overlap = self._consume_log(
                    log,
                    error_tail,
                    scan_overlap,
                    run_ids,
                )
            for match in _WANDB_RUN_URL_BYTES.findall(scan_overlap):
                run_ids.setdefault(match.decode(), None)
        if active.output_error is not None:
            state = TrainingState.FAILED
            error_tail = active.output_error.encode()

        result = TrainingResult(
            training_id=training_id,
            state=state,
            pid=active.process.pid,
            process_group_id=active.process_group_id,
            process_start_time=active.process_start_time,
            exit_code=exit_code,
            expected_exit_codes=active.expected_exit_codes,
            elapsed_seconds=time.monotonic() - active.started,
            log_path=str(active.log_path),
            wandb_run_ids=tuple(run_ids),
            # A run that finished with a declared non-zero code keeps the tail
            # that says why, as a gate that exits 3 on a failed check does.
            error_tail=(
                error_tail.decode(errors="ignore")
                if state is not TrainingState.FINISHED or exit_code != 0
                else ""
            ),
            last_log_line=_last_log_line(error_tail),
            **active.worktree,
        )
        self._write_result(result)
        with self._lock:
            self._active.pop(training_id, None)

    @staticmethod
    def _consume_log(
        log,
        error_tail: bytes,
        scan_overlap: bytes,
        run_ids: dict[str, None],
    ) -> tuple[bytes, bytes]:
        chunk = log.read(_LOG_READ_BYTES)
        if not chunk:
            return error_tail, scan_overlap
        scan = scan_overlap + chunk
        for match in _WANDB_COMPLETE_RUN_URL_BYTES.findall(scan):
            run_ids.setdefault(match.decode(), None)
        scan_overlap = scan[-_WANDB_SCAN_OVERLAP_BYTES:]
        error_tail = (error_tail + chunk)[-_ERROR_TAIL_BYTES:]
        return error_tail, scan_overlap

    def _terminate_process_group(
        self,
        process: subprocess.Popen[bytes],
        process_group_id: int,
        *,
        grace_seconds: float | None = None,
    ) -> None:
        terminate_process_group(
            process,
            process_group_id=process_group_id,
            grace_seconds=(
                self.terminate_grace_seconds
                if grace_seconds is None
                else grace_seconds
            ),
            wait_full_grace=True,
        )

    def _terminate_recovered_process(self, result: TrainingResult) -> bool:
        if (
            result.pid is None
            or result.process_group_id is None
            or result.process_start_time is None
        ):
            return False
        if not self._process_identity_matches(result):
            return False
        signal_process_group(result.process_group_id, signal.SIGKILL)
        return True

    @staticmethod
    def _process_identity_matches(result: TrainingResult) -> bool:
        assert result.pid is not None
        assert result.process_group_id is not None
        assert result.process_start_time is not None
        try:
            process = psutil.Process(result.pid)
            return (
                process.is_running()
                and process.status() != psutil.STATUS_ZOMBIE
                and os.getpgid(result.pid) == result.process_group_id
                and process.create_time() == result.process_start_time
            )
        except (ProcessLookupError, psutil.NoSuchProcess):
            return False

    def close(self) -> None:
        with self._lock:
            threads = []
            for training in self._active.values():
                training.cancelled = True
                if training.thread is not None:
                    threads.append(training.thread)
        for thread in threads:
            thread.join()

    def drain(self) -> None:
        with self._lock:
            threads = tuple(
                training.thread
                for training in self._active.values()
                if training.thread is not None
            )
        for thread in threads:
            thread.join()

    def _write_result(self, result: TrainingResult) -> None:
        path = self.state_dir / f"{result.training_id}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(result.model_dump_json(indent=2))
        temporary.replace(path)
        if result.state is not TrainingState.RUNNING:
            self.wake.set()
