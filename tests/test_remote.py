"""Remote request contracts tested offline against real ADK session snapshots."""

import asyncio
import copy
import inspect
from pathlib import Path

from google.adk.sessions.session import Session
from google.genai import types
import pytest

from rag_approval.__main__ import DEFAULT_QUESTION
from rag_approval.agent import USER_ID
from rag_approval.remote import RemoteClient, connect, parser
from rag_approval.runtime import Runtime

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    """Generate actual persisted ADK events once; no hand-authored confirmation IDs."""
    async def run():
        runtime = Runtime(tmp_path_factory.mktemp("remote-sessions"), KNOWLEDGE)
        try:
            await runtime.ask(DEFAULT_QUESTION, "approve")
            pending = (await runtime.get_session("approve")).model_dump(mode="json")
            await runtime.decide("approve", True)
            published = (await runtime.get_session("approve")).model_dump(mode="json")
            await runtime.ask(DEFAULT_QUESTION, "reject")
            pending_reject = (await runtime.get_session("reject")).model_dump(mode="json")
            await runtime.decide("reject", False)
            rejected = (await runtime.get_session("reject")).model_dump(mode="json")
            await runtime.ask("Are you FedRAMP certified?", "unsupported")
            unsupported = (await runtime.get_session("unsupported")).model_dump(mode="json")
            return {"pending": pending, "pending_reject": pending_reject,
                    "published": published, "rejected": rejected,
                    "unsupported": unsupported}
        finally:
            await runtime.close()
    return asyncio.run(run())


class FakeRemote:
    """Mock only SDK transport; use real Session/Event/Content objects and serialization."""

    def __init__(self, initial, after=None, fail_stream=False):
        self.saved = copy.deepcopy(initial)
        self.after = copy.deepcopy(after or initial)
        self.calls = []
        self.closed = False
        self.fail_stream = fail_stream

    async def async_create_session(self, *, user_id):
        self.calls.append(("create", {"user_id": user_id}))
        return {"id": self.saved["id"]}

    async def async_get_session(self, *, user_id, session_id):
        self.calls.append(("get", {"user_id": user_id, "session_id": session_id}))
        return copy.deepcopy(self.saved)

    async def async_stream_query(self, *, message, user_id, session_id=None, **kwargs):
        self.calls.append(("query", {"message": message, "user_id": user_id,
                                     "session_id": session_id, **kwargs}))
        try:
            if self.fail_stream:
                raise RuntimeError("Simulated remote transport failure")
            self.saved = copy.deepcopy(self.after)
            yield {"event": "transport event"}
        finally:
            self.closed = True


def queries(remote):
    return [args for name, args in remote.calls if name == "query"]


def test_remote_ask_creates_session_and_reads_saved_confirmation(snapshots):
    remote = FakeRemote(snapshots["pending"])
    result = asyncio.run(RemoteClient(remote, USER_ID).ask(DEFAULT_QUESTION))
    assert remote.calls[0] == ("create", {"user_id": USER_ID})
    assert queries(remote) == [{"message": DEFAULT_QUESTION, "user_id": USER_ID,
                               "session_id": snapshots["pending"]["id"]}]
    actual = RemoteClient.describe(Session.model_validate(snapshots["pending"]))
    assert result["status"] == "pending_approval"
    assert result["confirmation_id"] == actual["confirmation_id"]
    assert result["invocation_id"] == actual["invocation_id"]
    assert remote.closed


def test_remote_approve_binds_real_ids_and_repeat_does_not_start_invocation(snapshots):
    remote = FakeRemote(snapshots["pending"], snapshots["published"])
    client = RemoteClient(remote, USER_ID)
    expected = RemoteClient.describe(Session.model_validate(snapshots["pending"]))
    approved = asyncio.run(client.decide(snapshots["pending"]["id"], True))
    request = queries(remote)[0]
    assert request["invocation_id"] == expected["invocation_id"]
    message = types.Content.model_validate(request["message"])
    response = message.parts[0].function_response
    assert message.role == "user"
    assert response.id == expected["confirmation_id"]
    assert response.name == "adk_request_confirmation"
    assert response.response == {"confirmed": True}
    assert approved["publication_status"] == "published"
    assert approved["retrieval_run_count"] == approved["draft_run_count"] == 1
    repeated = asyncio.run(client.decide(snapshots["pending"]["id"], True))
    assert repeated["status"] == "already_published"
    assert len(queries(remote)) == 1
    assert remote.closed


def test_remote_reject_sends_false_and_terminal_rejection_never_streams(snapshots):
    remote = FakeRemote(snapshots["pending_reject"], snapshots["rejected"])
    client = RemoteClient(remote, USER_ID)
    rejected = asyncio.run(client.decide(snapshots["pending_reject"]["id"], False))
    response = types.Content.model_validate(queries(remote)[0]["message"]).parts[0].function_response
    assert response.response == {"confirmed": False}
    assert rejected["status"] == "rejected"
    assert asyncio.run(client.decide(snapshots["rejected"]["id"], True))["status"] == "rejected"
    assert len(queries(remote)) == 1


def test_remote_unsupported_session_never_sends_a_decision(snapshots):
    remote = FakeRemote(snapshots["unsupported"])
    client = RemoteClient(remote, USER_ID)
    assert asyncio.run(client.status(snapshots["unsupported"]["id"]))["status"] == "unsupported"
    with pytest.raises(ValueError, match="no saved pending"):
        asyncio.run(client.decide(snapshots["unsupported"]["id"], True))
    assert queries(remote) == []


def test_transport_failure_closes_stream_and_does_not_invent_success(snapshots):
    remote = FakeRemote(snapshots["pending"], fail_stream=True)
    with pytest.raises(RuntimeError, match="transport failure"):
        asyncio.run(RemoteClient(remote, USER_ID).decide(snapshots["pending"]["id"], True))
    assert remote.closed
    assert RemoteClient.describe(Session.model_validate(remote.saved))["status"] == "pending_approval"


@pytest.mark.parametrize("field", ["id", "user_id"])
def test_remote_mismatched_session_or_owner_never_sends_decision(snapshots, field):
    remote = FakeRemote(snapshots["pending"])
    remote.saved[field] = "different"
    with pytest.raises(ValueError, match="different session ID or user ID"):
        asyncio.run(RemoteClient(remote, USER_ID).decide(snapshots["pending"]["id"], True))
    assert queries(remote) == []


def test_real_sdk_stream_wrapper_preserves_confirmation_and_invocation(snapshots):
    from types import SimpleNamespace
    from google.api import httpbody_pb2
    from vertexai.agent_engines import _agent_engines

    requests = []

    class Transport:
        async def stream_query_reasoning_engine(self, *, request):
            requests.append(request)

            async def chunks():
                yield httpbody_pb2.HttpBody(content_type="application/json", data=b'{"done": true}')
            return chunks()

    # Execute the pinned SDK's real generated query wrapper over a mocked RPC transport.
    method = _agent_engines._wrap_async_stream_query_operation(method_name="async_stream_query")
    remote = FakeRemote(snapshots["pending"], snapshots["published"])
    proxy = SimpleNamespace(execution_async_client=Transport(),
                            resource_name="projects/demo/locations/us-east1/reasoningEngines/123")
    remote.async_stream_query = lambda **kwargs: method(proxy, **kwargs)
    result = asyncio.run(RemoteClient(remote, USER_ID).decide(snapshots["pending"]["id"], True))
    request = requests[0]
    expected = RemoteClient.describe(Session.model_validate(snapshots["pending"]))
    assert request.class_method == "async_stream_query"
    assert request.input["invocation_id"] == expected["invocation_id"]
    assert request.input["message"]["parts"][0]["function_response"]["id"] == expected["confirmation_id"]
    # The mocked server state was not changed by the transport: no success is invented.
    assert result["status"] == "pending_approval"


def test_installed_official_sdk_accepts_real_client_request_contract():
    from vertexai.agent_engines.templates.adk import AdkApp
    inspect.signature(AdkApp.async_create_session).bind(None, user_id="customer")
    inspect.signature(AdkApp.async_get_session).bind(None, user_id="customer", session_id="session")
    inspect.signature(AdkApp.async_stream_query).bind(
        None, user_id="customer", session_id="session", invocation_id="original",
        message={"role": "user", "parts": [{"function_response": {
            "id": "actual-event-id", "name": "adk_request_confirmation",
            "response": {"confirmed": True}}}]})


def test_sdk_connection_and_cli_environment(monkeypatch):
    import vertexai
    from vertexai import agent_engines
    calls = []
    expected = object()
    monkeypatch.setattr(vertexai, "init", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(agent_engines, "get", lambda resource: expected)
    resource = "projects/demo/locations/us-east1/reasoningEngines/123"
    assert connect(resource, "demo", "us-east1") is expected
    assert calls == [{"project": "demo", "location": "us-east1"}]
    monkeypatch.setenv("AGENT_RESOURCE", resource)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east1")
    monkeypatch.setenv("AGENT_USER_ID", "customer")
    args = parser().parse_args(["decide", "--session-id", "session", "--approve"])
    assert (args.resource, args.project, args.location, args.user_id, args.approve) == (
        resource, "demo", "us-east1", "customer", True)
