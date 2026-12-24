"""The advisor can search its saved research state on demand."""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from openhands.sdk.conversation import ConversationExecutionStatus
from openhands.sdk.event import ActionEvent, MessageEvent, ResponsesCompactionEvent
from openhands.sdk.event.condenser import Condensation
from openhands.sdk.llm import Message, MessageToolCall, TextContent
from openhands.sdk.llm.message import AnthropicCompactionBlock
from openhands.sdk.tool.builtins import FinishAction
from openhands_support import isolate_agent_discovery, runtime_config

import senpai_agent.openhands_runner as runner
from senpai_agent.inbox import DeliveryState, PersistentInbox
from senpai_agent.local_events import LocalEvent, LocalEventStore
from senpai_agent.PROMPTS import COMPACTION_SUMMARY_PROMPT
from senpai_agent.research_state import (
    MAX_RESEARCH_STATE_BYTES,
    CurrentBest,
    LaneInFlight,
    ResearchState,
    ResearchStateContent,
    UpdateResearchStateAction,
    UpdateResearchStateTool,
    render_research_state,
    research_state_path,
    save_research_state,
)

STAMP = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"


def content(**updates) -> ResearchStateContent:
    values = {
        "current_best": [
            CurrentBest(
                what="advisor branch after PR #185",
                metric="primary score 2.4472 on the held-out benchmark",
                identifiers={
                    "pr": "#185",
                    "commit": "f" * 40,
                    "wandb_run": "run-8b7803d1",
                },
            )
        ],
        "lanes_in_flight": [
            LaneInFlight(
                lane="fused-finalize",
                owner="fern",
                pr="#201",
                deadline="2026-11-01T20:00:00Z",
                kill_criterion="step cost above +1.0 us after two builds",
                status="gating",
            )
        ],
        "bars": {"merge": "beats 2.4472 by more than two standard errors"},
        "budget": {"daily evaluation checks": "3 used, 17 remaining"},
        "operator_rules": ["Judge structural lanes on prototypes, not on twins."],
        "open_questions": ["Does the clock gain survive the judge's replays?"],
        "recent_decisions": [
            "2026-11-01T02:03Z: keep fern on fused-finalize until the gate resolves."
        ],
    }
    values.update(updates)
    return ResearchStateContent(**values)


def compaction_action(event_id: str = "evt-1") -> ActionEvent:
    action = FinishAction(message="Continuing.")
    return ActionEvent(
        thought=[TextContent(text="Context was compacted by the server.")],
        action=action,
        tool_name="finish",
        tool_call_id=f"call-{event_id}",
        tool_call=MessageToolCall(
            id=f"call-{event_id}",
            name="finish",
            arguments=json.dumps(action.model_dump(mode="json")),
            origin="completion",
        ),
        llm_response_id=f"response-{event_id}",
        anthropic_compaction_blocks=[AnthropicCompactionBlock(content="summary")],
    )


def test_update_research_state_tool_round_trips_through_a_bounded_private_file(
    tmp_path: Path,
):
    tool = UpdateResearchStateTool.create(state_dir=tmp_path / "state")[0]
    path = research_state_path(tmp_path / "state")

    observation = tool(UpdateResearchStateAction(state=content()))

    assert observation.path == str(path)
    assert re.fullmatch(STAMP, observation.updated_at)
    assert path.stat().st_mode & 0o777 == 0o600
    loaded = ResearchState.model_validate_json(path.read_text())
    assert ResearchStateContent(**loaded.model_dump(exclude={"updated_at"})) == content()
    assert loaded.updated_at == observation.updated_at
    assert observation.bytes == len(path.read_bytes())
    assert json.loads(path.read_text()) == json.loads(render_research_state(loaded))

    tool(UpdateResearchStateAction(state=content(lanes_in_flight=[])))

    assert json.loads(path.read_text())["lanes_in_flight"] == []
    assert tool.name == "update_research_state"
    assert str(path) in tool.description
    assert "re-sends" not in tool.description


def test_advisor_knows_where_to_search_the_state_after_compaction():
    role = Path(__file__).parents[1] / "system_instructions" / "ADVISOR.md"
    instructions = role.read_text()
    assert "$SENPAI_OPENHANDS_STATE_DIR/research-state.json" in instructions
    assert "update_research_state" in instructions
    assert "re-sends" not in instructions


def test_oversized_research_state_is_rejected_and_leaves_the_file_untouched(
    tmp_path: Path,
):
    path = research_state_path(tmp_path)
    saved = save_research_state(path, content())
    bloated = content(recent_decisions=["x" * (MAX_RESEARCH_STATE_BYTES + 1)])

    with pytest.raises(ValueError, match=str(MAX_RESEARCH_STATE_BYTES)):
        save_research_state(path, bloated)

    assert ResearchState.model_validate_json(path.read_text()) == saved
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]


def test_restart_retires_old_compaction_notices_and_preserves_other_events(tmp_path):
    notice = LocalEvent(
        kind="context_compacted",
        dedupe_key="context_compacted:old",
        payload={"research_state": {"operator_rules": ["stale rule"]}},
    )
    work = LocalEvent(kind="human_issue", dedupe_key="issue:1", payload={})
    with LocalEventStore(tmp_path / "events.db") as store:
        store.enqueue(notice)
        store.enqueue(work)
    with LocalEventStore(tmp_path / "events.db") as store:
        assert store.pending_count() == 1
        assert store.pending() == [work]

    path = tmp_path / "inbox.db"
    with PersistentInbox(path) as inbox:
        inbox.enqueue("advisor", work.dedupe_key, "fresh instruction")
        inbox.enqueue("advisor", notice.dedupe_key, "stale rule")
        turn = inbox.next_turn("advisor", "continue")
        for message in turn.messages[:-1]:
            inbox.record_delivered(message.delivery_id, message.body)
    with PersistentInbox(path) as inbox:
        resumed = inbox.turn(turn.turn_id)
        assert resumed.state is DeliveryState.DELIVERED
        assert resumed.event_keys == (work.dedupe_key,)


def test_context_recovery_does_not_copy_a_previously_delivered_state_snapshot():
    with PersistentInbox() as inbox:
        inbox.enqueue("advisor", "context_compacted:old", "stale rule")
        inbox.enqueue("advisor", "issue:1", "fresh instruction")
        turn = inbox.next_turn("advisor", "continue")
        for message in turn.messages:
            inbox.record_delivered(message.delivery_id, message.body)
        recovered = inbox.reset_turn(turn.turn_id, "recover")
        assert recovered.event_keys == ("issue:1",)


def test_compaction_is_logged_without_sending_the_saved_state(
    tmp_path, monkeypatch, capsys
):
    captured = {}
    monkeypatch.setenv("SENPAI_OPENHANDS_STATE_DIR", "/old/state")

    class FakeConversation:
        def __init__(self, **kwargs):
            self.id = kwargs["conversation_id"]
            captured["callbacks"] = kwargs["callbacks"]
            captured["state_dir"] = os.environ["SENPAI_OPENHANDS_STATE_DIR"]
            self.state = SimpleNamespace(
                execution_status=ConversationExecutionStatus.IDLE,
                view=SimpleNamespace(events=[]),
                active_branch=lambda: [],
            )

        def send_message(self, prompt, sender=None):
            pass

        async def arun(self):
            self.state.execution_status = ConversationExecutionStatus.FINISHED

        def close(self):
            pass

    monkeypatch.setattr(runner, "LocalConversation", FakeConversation)
    monkeypatch.setattr(runner.ConversationState, "get_unmatched_actions", lambda _events: [])
    isolate_agent_discovery(monkeypatch, runner)
    config = runtime_config(tmp_path, role="advisor")
    path = research_state_path(config.state_dir)
    save_research_state(path, content())

    assert runner.run_openhands("advise", config) == 0

    assert captured["state_dir"] == str(config.state_dir)
    callback = captured["callbacks"][0]
    compaction = compaction_action("evt-9")
    callback(compaction)
    callback(compaction.model_copy(update={"anthropic_compaction_blocks": []}))
    message = MessageEvent(
        source="agent",
        llm_message=Message(
            role="assistant",
            content=[TextContent(text="Done")],
            anthropic_compaction_blocks=[
                AnthropicCompactionBlock(content="private summary")
            ],
        ),
        llm_response_id="response-3",
    )
    condensation = Condensation(forgotten_event_ids=set(), llm_response_id="response-2")
    responses = ResponsesCompactionEvent(llm_response_id="resp_4", item_id="cmp_4")
    for event in (message, condensation, responses):
        callback(event)
    captured_log = capsys.readouterr()
    assert captured_log.err.count("OPENHANDS_COMPACTION") == 4
    assert "trigger=openai" in captured_log.err
    assert "item_id=cmp_4" in captured_log.err
    assert captured_log.err.count("trigger=anthropic") == 2
    assert "private summary" not in captured_log.err + captured_log.out
    assert "trigger=condenser" in captured_log.err
    assert "run-8b7803d1" not in captured_log.err + captured_log.out
    with LocalEventStore(runner.local_event_db_path(config)) as store:
        assert store.pending() == []
        for event in (compaction, message, condensation, responses):
            assert store.get(f"context_compacted:{event.id}") is None
    assert "run-8b7803d1" in path.read_text()


def test_compaction_summary_keeps_identifiers_and_drops_procedural_reminders():
    assert "re-sends" not in COMPACTION_SUMMARY_PROMPT
    assert "exact identifier" in COMPACTION_SUMMARY_PROMPT
    assert "every decision with its reason" in COMPACTION_SUMMARY_PROMPT
    assert "open questions" in COMPACTION_SUMMARY_PROMPT
    assert "Drop procedural reminders" in COMPACTION_SUMMARY_PROMPT
    assert "when to check the clock" in COMPACTION_SUMMARY_PROMPT
    assert "Do not call tools while writing this summary" in COMPACTION_SUMMARY_PROMPT


def test_only_the_advisor_root_gets_the_state_tool(tmp_path: Path):
    advisor = {tool.name: tool for tool in runner.build_main_tools(
        runtime_config(tmp_path, role="advisor", student_names=("fern",)),
    )}
    student = {tool.name for tool in runner.build_main_tools(
        runtime_config(tmp_path, role="student", student_name="fern"),
    )}
    child = {tool.name for tool in runner.build_main_tools(
        runtime_config(tmp_path, role="advisor", child=True),
    )}

    assert advisor["update_research_state"].params == {
        "state_dir": str(tmp_path / "state"),
    }
    assert "update_research_state" not in student
    assert "update_research_state" not in child
