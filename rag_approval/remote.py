"""Client for an existing compatible ADK application on Agent Runtime."""

import argparse
import asyncio
import json
import os
import sys

from google.adk.sessions.session import Session
from google.genai import types

from .__main__ import DEFAULT_QUESTION
from .runtime import confirmation_from_session


def connect(resource: str, project: str, location: str):
    """Use the official SDK proxy; this does not create or deploy an agent."""
    import vertexai
    from vertexai import agent_engines

    vertexai.init(project=project, location=location)
    return agent_engines.get(resource)


class RemoteClient:
    """Read saved events, then continue their original invocation and tool call.

    The server must expose the SDK's async session/query methods and maintain
    this application's evidence, draft, and publication_status state contract.
    Server-side durable publication and concurrency control remain required.
    """

    def __init__(self, remote_app, user_id: str):
        self.remote_app = remote_app
        self.user_id = user_id

    async def session(self, session_id: str) -> Session:
        value = await self.remote_app.async_get_session(user_id=self.user_id, session_id=session_id)
        session = value if isinstance(value, Session) else Session.model_validate(value)
        if session.id != session_id or session.user_id != self.user_id:
            raise ValueError("Remote service returned a different session ID or user ID")
        return session

    @staticmethod
    def describe(session: Session) -> dict:
        state = session.state
        pending = confirmation_from_session(session)
        publication_status = state.get("publication_status")
        if publication_status in {"published", "rejected"}:
            status = publication_status
        elif state.get("evidence", {}).get("supported") is False:
            status = "unsupported"
        elif state.get("draft") and pending:
            status = "pending_approval"
        else:
            status = "interrupted"
        return {"session_id": session.id, "status": status,
                "publication_status": publication_status,
                "supported": state.get("evidence", {}).get("supported", False),
                "draft": state.get("draft"),
                "retrieval_run_count": state.get("retrieval_run_count", 0),
                "draft_run_count": state.get("draft_run_count", 0),
                **(pending or {})}

    async def status(self, session_id: str) -> dict:
        return self.describe(await self.session(session_id))

    async def _consume(self, **kwargs):
        # Explicitly close the SDK stream even when transport/model processing fails.
        stream = self.remote_app.async_stream_query(**kwargs)
        try:
            async for _ in stream:
                pass
        finally:
            await stream.aclose()

    async def ask(self, question: str) -> dict:
        created = await self.remote_app.async_create_session(user_id=self.user_id)
        session_id = created.id if isinstance(created, Session) else created["id"]
        await self._consume(user_id=self.user_id, session_id=session_id, message=question)
        # Inspect the saved server session, not a locally invented confirmation ID.
        return await self.status(session_id)

    async def decide(self, session_id: str, approve: bool) -> dict:
        session = await self.session(session_id)
        result = self.describe(session)
        if result["status"] in {"published", "rejected"}:
            if result["status"] == "published":
                result["status"] = "already_published"
            return result
        if result["status"] != "pending_approval":
            raise ValueError("Remote session has no saved pending approval")
        message = types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
            id=result["confirmation_id"], name="adk_request_confirmation",
            response={"confirmed": approve}))])
        await self._consume(user_id=self.user_id, session_id=session_id,
                            invocation_id=result["invocation_id"],
                            message=message.model_dump(mode="json", exclude_none=True))
        return await self.status(session_id)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--resource", default=os.getenv("AGENT_RESOURCE"))
    result.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT"))
    result.add_argument("--location", default=os.getenv("GOOGLE_CLOUD_LOCATION"))
    result.add_argument("--user-id", default=os.getenv("AGENT_USER_ID", "remote_user"))
    commands = result.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("--question", default=DEFAULT_QUESTION)
    decide = commands.add_parser("decide")
    decide.add_argument("--session-id", required=True)
    decision = decide.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--reject", action="store_true")
    status = commands.add_parser("status")
    status.add_argument("--session-id", required=True)
    return result


async def run(args):
    if not all((args.resource, args.project, args.location)):
        raise ValueError("Set AGENT_RESOURCE, GOOGLE_CLOUD_PROJECT, and GOOGLE_CLOUD_LOCATION")
    client = RemoteClient(connect(args.resource, args.project, args.location), args.user_id)
    if args.command == "ask":
        return await client.ask(args.question)
    if args.command == "decide":
        return await client.decide(args.session_id, args.approve)
    return await client.status(args.session_id)


def main():
    try:
        print(json.dumps(asyncio.run(run(parser().parse_args())), indent=2))
    except (ValueError, RuntimeError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
