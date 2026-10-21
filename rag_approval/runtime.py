"""Persist ADK events and reconnect a human decision to the original invocation."""

import json
from pathlib import Path
import uuid

from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from .agent import APP_NAME, USER_ID, make_app
from .store import Store


def confirmation_from_session(session):
    for event in reversed(session.events):
        for part in event.content.parts if event.content else []:
            call = part.function_call
            if call and call.name == "adk_request_confirmation":
                return {"confirmation_id": call.id, "invocation_id": event.invocation_id}
    return None


class Runtime:
    def __init__(self, state_dir: Path, knowledge: Path, model: str = "offline"):
        self.store = Store(state_dir)
        self.sessions = SqliteSessionService(str(state_dir / "sessions.sqlite3"))
        self.runner = Runner(app=make_app(self.store, knowledge, model), session_service=self.sessions)

    async def close(self):
        await self.runner.close()
        await self.sessions.close()

    async def get_session(self, session_id):
        session = await self.sessions.get_session(app_name=APP_NAME, user_id=USER_ID,
                                                  session_id=session_id)
        if session is None:
            raise ValueError(f"Unknown session: {session_id}")
        return session

    async def status(self, session_id):
        session = await self.get_session(session_id)
        row = self.store.get(session_id)
        confirmation = confirmation_from_session(session)
        status = row["status"] if row else (
            "unsupported" if session.state.get("evidence", {}).get("supported") is False
            else "interrupted")
        if status == "pending":
            status = "pending_approval"
        return {"session_id": session_id, "status": status,
                "supported": session.state.get("evidence", {}).get("supported", False),
                "retrieval_run_count": session.state.get("retrieval_run_count", 0),
                "draft_run_count": session.state.get("draft_run_count", 0),
                "draft": json.loads(row["payload"]) if row else None,
                "publication_key": row["publication_key"] if row else None,
                "outbox_entries": len(self.store.deliveries()),
                **(confirmation or {})}

    async def ask(self, question, session_id=None):
        session_id = session_id or uuid.uuid4().hex
        await self.sessions.create_session(app_name=APP_NAME, user_id=USER_ID,
                                           session_id=session_id)
        message = types.Content(role="user", parts=[types.Part(text=question)])
        async for _ in self.runner.run_async(user_id=USER_ID, session_id=session_id,
                                             new_message=message):
            pass
        return await self.status(session_id)

    async def decide(self, session_id, approve):
        # The session lock prevents concurrent ADK event writers as well as duplicate sinks.
        with self.store.decision_lock():
            row = self.store.get(session_id)
            session = await self.get_session(session_id)
            if row and row["status"] != "pending" and session.state.get("publication_status") == row["status"]:
                result = await self.status(session_id)
                result["status"] = "already_published" if row["status"] == "published" else "rejected"
                return result
            pending = confirmation_from_session(session)
            if not row or pending is None:
                raise ValueError("Session has no pending confirmation")
            # A crash can follow the sink commit but precede the ADK tool-result event.
            # Honor the committed decision and finish that same paused invocation.
            terminal_before_resume = row["status"] != "pending"
            decision = (row["status"] == "published") if terminal_before_resume else approve
            confirmation_was_recorded = any(
                part.function_response and part.function_response.id == pending["confirmation_id"]
                for event in session.events if event.content for part in event.content.parts or [])
            message = None if confirmation_was_recorded else types.Content(
                role="user", parts=[types.Part(function_response=types.FunctionResponse(
                    id=pending["confirmation_id"], name="adk_request_confirmation",
                    response={"confirmed": decision}))])
            result_status = None
            async for _ in self.runner.run_async(user_id=USER_ID, session_id=session_id,
                                                 invocation_id=pending["invocation_id"],
                                                 new_message=message):
                for part in _.content.parts if _.content else []:
                    response = part.function_response
                    if response and response.name == "submit_for_publication":
                        result_status = response.response.get("status")
            result = await self.status(session_id)
            if result_status:
                result["status"] = result_status
            return result
