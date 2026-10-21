"""Exercise real ADK tool calls and SQLite recovery without any model network calls."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from rag_approval.__main__ import DEFAULT_QUESTION
from rag_approval.agent import ScriptedModel
from rag_approval.retrieval import draft_from_evidence, retrieve_passages, validate_draft
from rag_approval.runtime import Runtime
from rag_approval.store import Store, publication_key

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge"


def cli(state, *arguments, knowledge=KNOWLEDGE):
    completed = subprocess.run([sys.executable, "-m", "rag_approval", "--state-dir", str(state),
                                "--knowledge-dir", str(knowledge), *arguments], cwd=ROOT,
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


async def session_events(state, session_id):
    runtime = Runtime(state, KNOWLEDGE)
    try:
        return (await runtime.get_session(session_id)).events
    finally:
        await runtime.close()


def test_fresh_process_resume_preserves_invocation_and_tool_calls(tmp_path):
    pending = cli(tmp_path, "ask", "--session-id", "customer")
    assert pending["status"] == "pending_approval"
    assert pending["outbox_entries"] == 0
    answer = pending["draft"]["answer"]
    for expected in ["Frankfurt", "Amsterdam", "30 days", "12 months", "35 days", "not used"]:
        assert expected in answer
    published = cli(tmp_path, "decide", "--session-id", "customer", "--approve")
    assert published["status"] == "published"
    assert published["outbox_entries"] == 1
    assert published["retrieval_run_count"] == published["draft_run_count"] == 1
    assert published["invocation_id"] == pending["invocation_id"]
    assert published["confirmation_id"] == pending["confirmation_id"]
    events = asyncio.run(session_events(tmp_path, "customer"))
    calls = [part.function_call.name for event in events if event.content
             for part in event.content.parts or [] if part.function_call]
    assert calls.count("retrieve_passages") == 1
    assert calls.count("submit_for_publication") == 1
    assert calls.count("adk_request_confirmation") == 1
    assert {event.invocation_id for event in events} == {pending["invocation_id"]}
    repeated = cli(tmp_path, "decide", "--session-id", "customer", "--approve")
    assert repeated["status"] == "already_published"
    assert repeated["outbox_entries"] == 1


def test_concurrent_fresh_process_approvals_publish_once(tmp_path):
    cli(tmp_path, "ask", "--session-id", "concurrent")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: cli(tmp_path, "decide", "--session-id", "concurrent",
                                             "--approve"), range(3)))
    assert [r["status"] for r in results].count("published") == 1
    assert [r["status"] for r in results].count("already_published") == 2
    assert len(Store(tmp_path).deliveries()) == 1


def test_rejection_is_terminal_even_if_later_approved(tmp_path):
    cli(tmp_path, "ask", "--session-id", "deny")
    rejected = cli(tmp_path, "decide", "--session-id", "deny", "--reject")
    assert rejected["status"] == "rejected"
    late = cli(tmp_path, "decide", "--session-id", "deny", "--approve")
    assert late["status"] == "rejected"
    assert late["outbox_entries"] == 0


def test_unsupported_question_never_creates_draft_or_confirmation(tmp_path):
    unsupported = cli(tmp_path, "ask", "--question", "Are you FedRAMP certified?")
    assert unsupported["supported"] is False
    assert unsupported["status"] == "unsupported"
    assert unsupported["draft"] is None
    assert unsupported["draft_run_count"] == 0
    assert unsupported["outbox_entries"] == 0
    assert "confirmation_id" not in unsupported


def test_evidence_snapshot_survives_knowledge_mutation(tmp_path):
    knowledge = tmp_path / "knowledge"
    shutil.copytree(KNOWLEDGE, knowledge)
    state = tmp_path / "state"
    pending = cli(state, "ask", "--session-id", "frozen", knowledge=knowledge)
    (knowledge / "regional-hosting.md").write_text("# Hosting\n\nData is hosted on Mars.\n")
    (knowledge / "retention.md").write_text("# Retention\n\nAll logs retained for one minute.\n")
    result = cli(state, "decide", "--session-id", "frozen", "--approve", knowledge=knowledge)
    assert result["draft"] == pending["draft"]
    assert "Frankfurt" in result["draft"]["answer"]
    assert result["retrieval_run_count"] == result["draft_run_count"] == 1


def test_forged_answer_is_rejected_inside_real_adk(tmp_path):
    class ForgedModel(ScriptedModel):
        async def generate_content_async(self, llm_request, stream=False):
            async for response in super().generate_content_async(llm_request, stream):
                call = response.content.parts[0].function_call
                if call and call.name == "submit_for_publication":
                    call.args["answer"] = "We are FedRAMP certified. [invented]"
                    call.args["citation_ids"] = ["invented"]
                yield response

    async def run():
        runtime = Runtime(tmp_path, KNOWLEDGE)
        runtime.runner.agent.model = ForgedModel()
        try:
            with pytest.raises(ValueError, match="exactly match"):
                await runtime.ask(DEFAULT_QUESTION, "forged")
        finally:
            await runtime.close()
    asyncio.run(run())
    assert Store(tmp_path).get("forged") is None
    assert Store(tmp_path).deliveries() == []


def test_citation_set_must_match_all_grounded_lines():
    evidence = retrieve_passages(DEFAULT_QUESTION, KNOWLEDGE)
    answer, citations = draft_from_evidence(evidence)
    validate_draft(answer, citations, evidence)
    with pytest.raises(ValueError, match="Citation IDs"):
        validate_draft(answer, citations[:-1], evidence)
    with pytest.raises(ValueError, match="Citation IDs"):
        validate_draft(answer, citations + citations[:1], evidence)


def test_crash_before_commit_rolls_back_decision_and_sink(tmp_path):
    store = Store(tmp_path)
    store.pending("crash", "answer", ["evidence"])
    code = ("import os; from pathlib import Path; from rag_approval.store import Store; "
            "Store(Path(__import__('sys').argv[1])).decide('crash', True, "
            "before_commit=lambda: os._exit(23))")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, timeout=30)
    assert result.returncode == 23
    assert store.get("crash")["status"] == "pending"
    assert store.deliveries() == []
    assert store.decide("crash", True) == "published"
    assert len(store.deliveries()) == 1


def test_crash_after_sink_commit_before_adk_event_does_not_republish(tmp_path):
    cli(tmp_path, "ask", "--session-id", "crash-after")
    code = ("import os; from pathlib import Path; from rag_approval.store import Store; "
            "Store(Path(__import__('sys').argv[1])).decide('crash-after', True); os._exit(24)")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, timeout=30)
    assert result.returncode == 24
    recovered = cli(tmp_path, "decide", "--session-id", "crash-after", "--approve")
    assert recovered["status"] == "already_published"
    assert recovered["outbox_entries"] == 1
    events = asyncio.run(session_events(tmp_path, "crash-after"))
    assert any(event.actions.state_delta.get("publication_status") == "published" for event in events)


def test_actual_crash_between_tool_commit_and_adk_event_is_reconciled(tmp_path):
    pending = cli(tmp_path, "ask", "--session-id", "real-crash")
    code = """
import asyncio
import os
from pathlib import Path
import sys
from rag_approval.runtime import Runtime
from rag_approval.store import Store
original = Store.decide
def crash(self, *args, **kwargs):
    original(self, *args, **kwargs)
    os._exit(25)
Store.decide = crash
async def run():
    runtime = Runtime(Path(sys.argv[1]), Path(sys.argv[2]))
    await runtime.decide('real-crash', True)
asyncio.run(run())
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path), str(KNOWLEDGE)],
                            cwd=ROOT, timeout=60)
    assert result.returncode == 25
    assert Store(tmp_path).get("real-crash")["status"] == "published"
    events = asyncio.run(session_events(tmp_path, "real-crash"))
    assert not any(event.actions.state_delta.get("publication_status") == "published" for event in events)
    recovered = cli(tmp_path, "decide", "--session-id", "real-crash", "--approve")
    assert recovered["status"] == "already_published"
    assert recovered["outbox_entries"] == 1
    assert recovered["invocation_id"] == pending["invocation_id"]
    events = asyncio.run(session_events(tmp_path, "real-crash"))
    assert any(event.actions.state_delta.get("publication_status") == "published" for event in events)


def test_identical_publications_share_one_durable_key(tmp_path):
    store = Store(tmp_path)
    first = store.pending("first", "answer", ["b", "a"])
    assert first["publication_key"] == publication_key("answer", ["a", "b"])
    store.pending("second", "answer", ["a", "b"])
    assert store.decide("first", True) == "published"
    assert store.decide("second", True) == "already_published"
    assert len(store.deliveries()) == 1


def test_tfidf_ranking_is_deterministic_and_capped_at_four():
    first = retrieve_passages(DEFAULT_QUESTION, KNOWLEDGE)
    assert first == retrieve_passages(DEFAULT_QUESTION, KNOWLEDGE)
    assert len(first["passages"]) == 4
    assert {"regional-hosting.md", "retention.md", "model-training.md"} <= {
        passage["source"] for passage in first["passages"]}


@pytest.mark.parametrize("question", [
    "What is the customer support phone number?",
    "Does support promise a two-minute response?",
    "Which encryption cipher and key rotation schedule are used?",
    "Is EU hosting FedRAMP certified?",
    "Does your security have SOC 2 certification?",
])
def test_unknown_fields_fail_closed_even_when_domain_words_overlap(question):
    assert retrieve_passages(question, KNOWLEDGE)["supported"] is False
