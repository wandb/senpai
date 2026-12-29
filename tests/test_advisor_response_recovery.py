"""Exercise the controller and persisted SDK conversation at the provider boundary."""

import json
import time
from uuid import uuid4

import httpx
from litellm.exceptions import InternalServerError, RateLimitError, ServiceUnavailableError
from litellm.types.llms.openai import ResponsesAPIResponse

from openhands_support import runtime_config
from senpai_agent.controller import OpenHandsTurnRunner
from senpai_agent.inbox import STEER_PRIORITY, PersistentInbox
from test_controller import Mailbox, controller, review_event


def test_advisor_retries_one_stuck_response_then_flags_a_failed_recovery(
    tmp_path, monkeypatch, capsys,
):
    workspace = tmp_path / "target"
    workspace.mkdir()
    config = runtime_config(
        tmp_path,
        workspace=workspace,
        model="openai/gpt-6.3-astra",
        api_key_env="OPENAI_API_KEY",
        max_turns=20,
        llm_num_retries=1,
        advisor_branch="research",
        student_names=("student-one",),
    )
    path = tmp_path / "inbox.sqlite3"
    mailbox = Mailbox([(review_event(17),)])
    requests = []
    # A new think result must reset the count. A rate limit delays the
    # next attempt without spending or renewing the recovery budget.
    outcomes = iter([
        "resp_first", 503, 500,
        "resp_next", 503, 429, 500, 503,
        503, 500, 503,
    ])

    async def provider(**request):
        requests.append(request.get("previous_response_id"))
        outcome = next(outcomes)
        if isinstance(outcome, str):
            return ResponsesAPIResponse(
                id=outcome, created_at=int(time.time()), status="completed",
                model="gpt-6.3-astra", object="response",
                output=[{
                    "type": "function_call", "name": "think", "call_id": "call_" + outcome,
                    "id": "fc_" + outcome, "status": "completed",
                    "arguments": json.dumps({"thought": "Check the result."}),
                }],
            )
        error = {429: RateLimitError, 500: InternalServerError, 503: ServiceUnavailableError}
        raise error[outcome](
            "rate limit" if outcome == 429 else "server unavailable", "openai", config.model,
            response=httpx.Response(
                outcome, headers={"retry-after": "600"} if outcome == 429 else {},
                request=httpx.Request("POST", "https://example.invalid/v1/responses"),
            ),
        )

    monkeypatch.setattr("openhands.sdk.llm.llm.litellm_aresponses", provider)
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    for attempt in range(10):
        inbox = PersistentInbox(path)
        runtime = controller(
            mailbox, OpenHandsTurnRunner(config, full_prompt="Review the submission."),
            conversation_id=config.conversation_id, inbox=inbox,
        )
        runtime.run(max_cycles=1)
        if attempt < 9:
            cooldown = inbox.provider_cooldown()
            assert cooldown is not None
            if attempt == 3:
                assert cooldown.retry_at >= clock[0] + 600
            clock[0] = cooldown.retry_at + 1
        if attempt == 6:
            assert requests[-1] is None, "The next attempt must start a fresh branch."

    assert requests == [
        None, "resp_first", "resp_first", "resp_first",
        "resp_next", "resp_next", "resp_next", "resp_next",
        None, None, None,
    ]
    (blocked,) = inbox.quarantined_turns()
    assert blocked.recovery_generation == 1
    assert blocked.event_keys == (review_event().dedupe_key,)
    assert mailbox.acknowledged == []
    assert "SENPAI_TURN_QUARANTINED" in capsys.readouterr().err


def test_human_steering_reopens_the_existing_branch_after_provider_stalls(tmp_path):
    inbox = PersistentInbox(tmp_path / "inbox.sqlite3")
    conversation = uuid4()
    inbox.enqueue(conversation, "review_ready:1", "Please review.")
    turn = inbox.next_turn(conversation, "Continue.")
    for message in turn.messages:
        inbox.record_delivered(message.delivery_id, message.body)
    inbox.record_inference_attempt(turn.turn_id)
    inbox.defer_provider_retry(turn.turn_id, time.time(), response_key="resp_prior")
    assert inbox.terminal_recovery_due(
        turn.turn_id, max_attempts=1, response_key="resp_prior"
    )
    inbox.quarantine(turn.turn_id, "recovery budget exhausted")
    inbox.steer(conversation, "human_issue:1", "New instructions.", priority=STEER_PRIORITY)
    for message in inbox.turn(turn.turn_id).messages:
        inbox.record_delivered(message.delivery_id, message.body)
    assert not inbox.terminal_recovery_due(
        turn.turn_id, max_attempts=1, response_key="resp_prior"
    )
