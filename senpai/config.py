"""Launch configuration for one Senpai controller process."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class Config:
    """One advisor or one student controller."""

    role: Literal["advisor", "student"]  # which controller this process is
    target_repo: str  # GitHub repository of the research problem, as owner/name
    advisor_branch: str  # branch that experiment pull requests merge into
    wandb_entity: str  # W&B entity for metrics and traces
    wandb_project: str  # W&B project for metrics and traces
    student_name: str = ""  # this student's name; the advisor leaves it blank
    students: list[str] = field(default_factory=list)  # students the advisor assigns to
    base_branch: str = "main"  # the advisor creates a missing advisor branch from it

    # paths
    workdir: Path = Path("target")  # checkout of the target repository
    state_dir: Path = Path("state")  # sessions, system prompt, cursor and training job
    program_path: str = ""  # target-relative program.md; blank finds the only one
    skills_path: str = ""  # target-relative directory of skills
    # the advisor's long-term notes, a file on the advisor branch
    research_state_path: str = "RESEARCH_STATE.md"

    # pi model strings: provider/id[:thinking]
    advisor_model: str = "anthropic/claude-opus-5-5:xhigh"
    student_model: str = "anthropic/claude-opus-5-5:high"

    # limits
    poll_seconds: float = 30  # how often the controller looks for new events
    nudge_minutes: float = 30  # how often the advisor hears about an idle student
    turn_deadline_minutes: float = 120  # a turn is aborted after this long
    silence_minutes: float = 20  # a turn is aborted when pi emits nothing for this long
    stall_minutes: float = 20  # a training job is reported stalled after this long with no log growth
    max_training_minutes: float = 240  # a training run is killed after this long

    def __post_init__(self):
        # absolute, because the tool server that pi starts runs in another directory
        self.workdir = Path(self.workdir).resolve()
        self.state_dir = Path(self.state_dir).resolve()

    @property
    def name(self) -> str:
        return self.student_name or self.role

    @property
    def author(self) -> str:
        """How this agent signs its GitHub comments."""
        return self.role if self.role == "advisor" else f"student:{self.student_name}"

    @property
    def model(self) -> str:
        return self.advisor_model if self.role == "advisor" else self.student_model
