#!/usr/bin/env python3
"""Fetches one call's transcript (concatenated from DynamoDB) and recording
(downloaded from S3), for local review - e.g. checking what a real test
call actually did/said.

Usage:
    cd service
    uv run python -m tools.fetch_call <call_id> [--out-dir DIR]

<call_id> is the Twilio CallSid - visible in the customer portal's Calls
page, or in the voice-ai service's own structured logs.

Requires AWS credentials with dynamodb:GetItem on the sessions table and
s3:GetObject on the recordings bucket - broader read access than the
deployed ECS task role has (compute_stack.py grants it write-only on both,
since the service itself never reads them back), so use your own
admin/dev credentials, not the task role's.

Reads SESSIONS_TABLE_NAME/RECORDINGS_BUCKET_NAME/AWS_REGION directly from
the environment - deliberately NOT voice_ai.config.settings, which is one
big pydantic model requiring Twilio/Cartesia/Shopify/Ship24/knowledge-base
settings this tool has nothing to do with just to import. Defaults target
dev; to fetch a prod call, override them explicitly:
    SESSIONS_TABLE_NAME=voice-ai-sessions-prod \
    RECORDINGS_BUCKET_NAME=voice-ai-recordings-prod-222222222222 \
    AWS_PROFILE=<your prod profile> \
    uv run python -m tools.fetch_call <call_id>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

_AWS_REGION = os.environ.get("AWS_REGION", "eu-west-2")
_SESSIONS_TABLE_NAME = os.environ.get("SESSIONS_TABLE_NAME", "voice-ai-sessions-dev")
_RECORDINGS_BUCKET_NAME = os.environ.get(
    "RECORDINGS_BUCKET_NAME", "voice-ai-recordings-dev-111111111111"
)


def fetch_call(call_id: str, out_dir: Path) -> None:
    import boto3

    table = boto3.resource("dynamodb", region_name=_AWS_REGION).Table(_SESSIONS_TABLE_NAME)
    item: dict[str, Any] | None = table.get_item(Key={"call_id": call_id}).get("Item")
    if item is None:
        raise SystemExit(
            f"No session found for call_id={call_id!r} in {_SESSIONS_TABLE_NAME} "
            f"({_AWS_REGION}) - wrong call_id, wrong environment, or the session's "
            "90-day TTL already expired it (see config.py's session_ttl_seconds)."
        )

    print(f"call_id:       {item['call_id']}")
    print(f"status:        {item.get('status', '-')}")
    print(f"started_at:    {item.get('started_at', '-')}")
    print(f"ended_at:      {item.get('ended_at', '-')}")
    print(f"caller_number: {item.get('caller_number', '-')}")
    print(f"order_number:  {item.get('order_number', '-')}")
    print(f"outcome:       {item.get('outcome', '-')}")
    print()

    turns = item.get("transcript", [])
    transcript_text = "\n".join(f"[{turn['role']}] {turn['text']}" for turn in turns)
    print("---- transcript ----")
    print(transcript_text or "(no turns recorded)")

    out_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = out_dir / f"{call_id}.transcript.txt"
    transcript_path.write_text(transcript_text)
    print(f"\n[fetch_call] wrote transcript to {transcript_path}")

    recording_key = item.get("recording_key")
    if not recording_key:
        print(
            "[fetch_call] no recording_key on this session yet - either the call is still in "
            "progress, Twilio's recording-status callback hasn't landed yet, or (for a call "
            "made before this field existed) it predates recording_key being tracked at all."
        )
        return

    s3 = boto3.client("s3", region_name=_AWS_REGION)
    recording_path = out_dir / f"{call_id}.wav"
    s3.download_file(_RECORDINGS_BUCKET_NAME, recording_key, str(recording_path))
    print(f"[fetch_call] downloaded recording ({recording_key}) to {recording_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("call_id", help="Twilio CallSid")
    parser.add_argument(
        "--out-dir", default=Path("./call_exports"), type=Path, help="Where to write files"
    )
    args = parser.parse_args()
    fetch_call(args.call_id, args.out_dir)


if __name__ == "__main__":
    main()
