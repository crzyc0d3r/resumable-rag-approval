"""JSON CLI: ask, exit, then decide or inspect from an independent process."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

from .runtime import Runtime

DEFAULT_QUESTION = ("Where is EU customer data hosted, how long are application logs, "
                    "audit logs and backups retained, and is customer data used for model training?")


async def run(args):
    runtime = Runtime(args.state_dir.resolve(), args.knowledge_dir.resolve(), args.model)
    try:
        if args.command == "ask":
            return await runtime.ask(args.question, args.session_id)
        if args.command == "decide":
            return await runtime.decide(args.session_id, args.approve)
        return await runtime.status(args.session_id)
    finally:
        await runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(".state"))
    parser.add_argument("--knowledge-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "knowledge")
    parser.add_argument("--model", default="offline", help="offline, or a Gemini model ID")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("--question", default=DEFAULT_QUESTION)
    ask.add_argument("--session-id")
    decide = commands.add_parser("decide")
    decide.add_argument("--session-id", required=True)
    decision = decide.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--reject", action="store_true")
    status = commands.add_parser("status")
    status.add_argument("--session-id", required=True)
    try:
        print(json.dumps(asyncio.run(run(parser.parse_args())), indent=2))
    except (ValueError, RuntimeError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
